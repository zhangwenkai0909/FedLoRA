"""Deterministic per-example ROUGE-1 and global or personalized generation."""

import json
import re
import statistics
import time
from collections import Counter

import torch

from .data import prompt


def rouge1(prediction, reference):
    def unigrams(text):
        return Counter(re.findall(r"[a-z0-9]+", text.lower()))

    p, r = unigrams(prediction), unigrams(reference)
    count = sum(p.values()) + sum(r.values())
    return 2 * sum((p & r).values()) / count if count else 0.0


def encode_prompts(task, rows):
    # Slice on the left *after* adding special tokens, just as tokenizer.encode did.
    encoded = task.tokenizer([prompt(r) for r in rows], add_special_tokens=True,
                             padding=False, truncation=False, return_attention_mask=False)
    return [ids[-task.cfg.max_length:] for ids in encoded["input_ids"]]


def jobs_for(mode, clients):
    clients = list(range(clients))
    if mode == "global":
        return [(None, [i]) for i in clients]
    return [(i, [i] if mode == "local" else clients) for i in clients]


@torch.inference_mode()
def predict(task, splits, jobs, metadata, activate, cache, batch_size, sample_limit, profile=False):
    tok, cfg, model = task.tokenizer, task.cfg, task.model
    records = []
    times = dict(tokenization_seconds=0., generation_seconds=0., mixing_seconds=0.,
                 metric_seconds=0., generated_tokens=0)
    total = sum(min(len(splits[c]), sample_limit or len(splits[c])) for _, clients in jobs for c in clients)
    started = last_log = time.perf_counter()
    tok.padding_side = "left"
    try:
        for owner, clients in jobs:
            begin_mix = time.perf_counter()
            mixer = activate(owner) if activate else None
            model.eval()
            if mixer is not None:
                if profile and task.device.type == "cuda":
                    torch.cuda.synchronize(task.device)
                token_time = getattr(mixer, "tokenization_seconds", 0.)
                times["tokenization_seconds"] += token_time
                times["mixing_seconds"] += time.perf_counter() - begin_mix - token_time
            for client in clients:
                rows = splits[client][:sample_limit]
                key = (client, len(rows))
                for begin in range(0, len(rows), batch_size):
                    batch = rows[begin:begin + batch_size]
                    start = time.perf_counter()
                    if key not in cache:
                        cache[key] = encode_prompts(task, rows)
                    inputs = tok.pad({"input_ids": cache[key][begin:begin + len(batch)]},
                                     padding=True, return_tensors="pt").to(task.device)
                    times["tokenization_seconds"] += time.perf_counter() - start
                    if mixer is not None:
                        start = time.perf_counter()
                        before = getattr(mixer, "tokenization_seconds", 0.)
                        mixer.prepare(batch, client, begin)
                        if profile and task.device.type == "cuda":
                            torch.cuda.synchronize(task.device)
                        delta = getattr(mixer, "tokenization_seconds", 0.) - before
                        times["tokenization_seconds"] += delta
                        times["mixing_seconds"] += time.perf_counter() - start - delta
                    start = time.perf_counter()
                    outputs = model.generate(**inputs, do_sample=False, num_beams=cfg.beams,
                                             max_new_tokens=cfg.generation_tokens, use_cache=True,
                                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                    sequences = outputs[:, inputs.input_ids.shape[1]:].cpu().tolist()
                    times["generation_seconds"] += time.perf_counter() - start
                    start = time.perf_counter()
                    texts = tok.batch_decode(sequences, skip_special_tokens=True)
                    for j, (row, text, ids) in enumerate(zip(batch, texts, sequences, strict=True)):
                        ended = tok.eos_token_id in ids
                        times["generated_tokens"] += ids.index(tok.eos_token_id) + 1 if ended else len(ids)
                        records.append(dict(**metadata, model_client=owner, client_id=client,
                                            task_name=row["task"], sample=begin + j, prediction=text.strip(),
                                            reference=row["output"], rouge1=rouge1(text, row["output"]),
                                            hit_generation_limit=len(ids) >= cfg.generation_tokens and not ended))
                    times["metric_seconds"] += time.perf_counter() - start
                    now = time.perf_counter()
                    if begin == 0 or now - last_log >= 10 or len(records) == total:
                        elapsed = now - started
                        print(f"{metadata.get('dataset', '')}/{metadata.get('algorithm', '')} "
                              f"round={metadata.get('round', 0)} eval_owner={owner} "
                              f"task={rows[0]['task']} task_client={client} "
                              f"samples={len(records)}/{total} elapsed_s={elapsed:.1f} "
                              f"eta_s={elapsed * (total - len(records)) / len(records):.1f}", flush=True)
                        last_log = now
    finally:
        tok.padding_side = "right"
    return records, times


def summarize_rows(rows, splits, mode, metadata, sample_limit=None, local_scores=None):
    """Validate the complete, sorted (owner, task, original sample index) ledger before writing."""
    matrix, records = [], []
    pos = 0
    for owner, clients in jobs_for(mode, len(splits)):
        scores = []
        for client in clients:
            expected = splits[client][:sample_limit]
            part = rows[pos:pos + len(expected)]
            for sample, (prediction, source) in enumerate(zip(part, expected, strict=True)):
                if (prediction["model_client"], prediction["client_id"], prediction["sample"],
                    prediction["task_name"], prediction["reference"]) != (
                        owner, client, sample, source["task"], source["output"]):
                    raise ValueError("Missing, duplicate or misaligned evaluation prediction")
            pos += len(part)
            scores.append(statistics.mean(row["rouge1"] for row in part))
            records.append(dict(**metadata, model_client=owner, client_id=client,
                                task_name=expected[0]["task"], rouge1=scores[-1]))
        if mode == "global" and matrix:
            matrix[0].extend(scores)
        else:
            matrix.append(scores)
    if pos != len(rows):
        raise ValueError("Unexpected extra evaluation predictions")
    own_task_only = mode == "local"
    activate = mode != "global"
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
    return result


def finish(parts, splits, mode, folder, metadata, sample_limit=None, local_scores=None):
    rows = sorted((r for batch, _, _ in parts for r in batch),
                  key=lambda r: (r["model_client"] if r["model_client"] is not None else -1,
                                 r["client_id"], r["sample"]))
    started = time.perf_counter()
    result = summarize_rows(rows, splits, mode, metadata, sample_limit, local_scores)
    totals = {k: sum(t[k] for _, t, _ in parts) for k in parts[0][1]}
    totals["metric_seconds"] += time.perf_counter() - started
    started = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "predictions.jsonl").open("w") as log:
        for r in rows:
            log.write(json.dumps(r, ensure_ascii=False) + "\n")
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2))
    totals.update(write_seconds=time.perf_counter() - started, predictions=len(rows))
    (folder / "evaluation_profile.json").write_text(json.dumps(totals, indent=2))
    return result, max(peak for _, _, peak in parts)


def evaluate(task, splits, folder, metadata, *, activate=None, local_scores=None, own_task_only=False):
    if own_task_only and activate is None:
        raise ValueError("Local evaluation requires a model for each client")
    if local_scores is not None and (activate is None or len(local_scores) != len(splits)):
        raise ValueError("Local comparison needs paired independent scores and personal models")
    mode = "local" if own_task_only else "personalized" if activate else "global"
    part = predict(task, splits, jobs_for(mode, len(splits)), metadata, activate, {},
                   getattr(task.cfg, "eval_batch_size", 0) or task.cfg.micro_batch, None)
    return finish([(*part, 0)], splits, mode, folder, metadata, local_scores=local_scores)[0]


def compare_predictions(reference, candidate, splits, mode, sample_limit=None):
    """Compare identical original owner/task/sample keys, also for a benchmark prefix."""
    def selected(path):
        rows = []
        with (path / "predictions.jsonl").open() as stream:
            for line in stream:
                r = json.loads(line)
                if (r["client_id"] < len(splits) and (r["model_client"] is None or r["model_client"] < len(splits))
                        and (sample_limit is None or r["sample"] < sample_limit)):
                    rows.append(r)
        return rows

    old, new = selected(reference), selected(candidate)
    a, b = [summarize_rows(rows, splits, mode, {}, sample_limit) for rows in (old, new)]
    changed = sum(x["prediction"] != y["prediction"] for x, y in zip(old, new, strict=True))
    task_deltas = [dict(model_client=x["model_client"], client_id=x["client_id"],
                        rouge1_delta=y["rouge1"] - x["rouge1"])
                   for x, y in zip(a["clients"], b["clients"], strict=True)]
    return dict(samples=len(old), changed_texts=changed, prediction_agreement=1 - changed / len(old),
                P_delta=b["P"] - a["P"], TTP_delta=None if a["TTP"] is None else b["TTP"] - a["TTP"],
                max_sample_rouge1_delta=max(abs(x["rouge1"] - y["rouge1"]) for x, y in zip(old, new)),
                tasks=task_deltas)
