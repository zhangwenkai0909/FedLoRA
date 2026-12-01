"""Deterministic per-example ROUGE-1 and global or personalized generation."""

import json
import re
import statistics
from collections import Counter

import torch

from .data import prompt


def rouge1(prediction, reference):
    def unigrams(text):
        return Counter(re.findall(r"[a-z0-9]+", text.lower()))

    p, r = unigrams(prediction), unigrams(reference)
    count = sum(p.values()) + sum(r.values())
    return 2 * sum((p & r).values()) / count if count else 0.0


@torch.inference_mode()
def evaluate(task, splits, folder, metadata, *, activate=None, local_scores=None, own_task_only=False):
    """activate(i) installs personalized model i. local_scores is an aligned local-only control."""
    folder.mkdir(parents=True, exist_ok=True)
    tok, model, cfg = task.tokenizer, task.model, task.cfg
    matrix, records = [], []
    if own_task_only and activate is None:
        raise ValueError("Local evaluation requires a model for each client")
    if local_scores is not None and (activate is None or len(local_scores) != len(splits)):
        raise ValueError("Local comparison needs paired independent scores and personal models")
    tok.padding_side = "left"
    try:
        with (folder / "predictions.jsonl").open("w") as log:
            for owner in range(len(splits)) if activate else [None]:
                mixer = activate(owner) if activate else None
                model.eval()
                scores = []
                for client in ([owner] if own_task_only else range(len(splits))):
                    rows = splits[client]
                    individual = []
                    for begin in range(0, len(rows), cfg.micro_batch):
                        batch = rows[begin : begin + cfg.micro_batch]
                        ids = [
                            tok.encode(prompt(r), add_special_tokens=True)[-cfg.max_length :]
                            for r in batch
                        ]
                        inputs = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(
                            task.device
                        )
                        if mixer is not None:
                            mixer.prepare(batch, client, begin)
                        outputs = model.generate(
                            **inputs,
                            do_sample=False,
                            num_beams=cfg.beams,
                            max_new_tokens=cfg.generation_tokens,
                            use_cache=True,
                            pad_token_id=tok.pad_token_id,
                            eos_token_id=tok.eos_token_id,
                        )
                        texts = tok.batch_decode(
                            outputs[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
                        )
                        for j, (r, text) in enumerate(zip(batch, texts, strict=True)):
                            score = rouge1(text, r["output"])
                            individual.append(score)
                            log.write(
                                json.dumps(
                                    {
                                        **metadata,
                                        "model_client": owner,
                                        "client_id": client,
                                        "task_name": r["task"],
                                        "sample": begin + j,
                                        "prediction": text.strip(),
                                        "reference": r["output"],
                                        "rouge1": score,
                                        "hit_generation_limit": bool(
                                            outputs.shape[1] - inputs.input_ids.shape[1]
                                            >= cfg.generation_tokens
                                            and not (
                                                outputs[j, inputs.input_ids.shape[1] :]
                                                == tok.eos_token_id
                                            )
                                            .any()
                                            .item()
                                        ),
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                    scores.append(statistics.mean(individual))
                    records.append(
                        {
                            **metadata,
                            "model_client": owner,
                            "client_id": client,
                            "task_name": rows[0]["task"],
                            "rouge1": scores[-1],
                        }
                    )
                matrix.append(scores)
    finally:
        tok.padding_side = "right"
    if own_task_only:
        values = [row[0] for row in matrix]
        evaluation, cross_client_matrix, ttp = "local", None, None
    else:
        values = [row[i] for i, row in enumerate(matrix)] if activate else matrix[0]
        evaluation = "personalized" if activate else "global"
        cross_client_matrix = matrix if activate else [matrix[0] for _ in splits]
        ttp = statistics.mean(statistics.mean(row) for row in matrix)
    result = {
        **metadata,
        "evaluation": evaluation,
        "clients": records,
        "P": statistics.mean(values),
        "TTP": ttp,
        "cross_client_matrix": cross_client_matrix,
        "mean_rouge1": statistics.mean(values),
        "worst_rouge1": min(values),
        "std_rouge1": statistics.pstdev(values),
    }
    if activate:
        if local_scores is not None:
            gains = [x - y for x, y in zip(values, local_scores, strict=True)]
            result.update(
                gains=gains,
                mean_gain=statistics.mean(gains),
                negative_transfer_fraction=sum(g < 0 for g in gains) / len(gains),
            )
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2))
    return result
