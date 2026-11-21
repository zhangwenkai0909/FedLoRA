"""CPU two-choice instruction tuning of a frozen TinyStories language model."""
import copy
import json
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..aggregation import initialize


@lru_cache(maxsize=1)
def backbone(root):
    directory = Path(root) / "assets/model"
    model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True)
    return model.cpu().requires_grad_(False).eval()


def projections(model):
    return {name: layer for name, layer in model.named_modules()
            if name.endswith((".q_proj", ".v_proj")) and isinstance(layer, nn.Linear)}


@lru_cache(maxsize=4)
def dataset(root, split, client=None):
    directory = Path(root) / "assets"
    rows = [json.loads(line) for line in (directory / f"{split}.jsonl").read_text().splitlines()]
    if split == "train" and client is not None:
        rows = (rows[:48], rows[48:])[client]
    tokenizer = AutoTokenizer.from_pretrained(directory / "model", local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    candidates = [tokenizer.encode(s, add_special_tokens=False) for s in (" bad", " good")]
    if any(len(c) != 1 for c in candidates):
        raise ValueError("The answer words must each map to one token")
    # Truncate only the review, preserving the instruction and the answer position.
    reviews = tokenizer([r["text"] for r in rows], truncation=True, max_length=40)["input_ids"]
    suffix = tokenizer.encode("\nWas the movie good or bad? It was", add_special_tokens=False)
    batch = tokenizer.pad({"input_ids": [r + suffix for r in reviews]},
                          padding=True, return_tensors="pt")
    return (batch.input_ids, batch.attention_mask, torch.tensor([r["label"] for r in rows]),
            torch.tensor([c[0] for c in candidates]))


class AdaptedLinear(nn.Module):
    def __init__(self, layer, a, b, freeze_a):
        super().__init__()
        self.base = layer
        self.a = nn.Parameter(a.clone(), requires_grad=not freeze_a)
        self.b = nn.Parameter(b.clone())

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b)


def scores(model, ids, mask, candidates):
    hidden = model.transformer(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    last = hidden[torch.arange(len(ids)), mask.sum(dim=1) - 1]
    return F.linear(last, model.lm_head.weight[candidates])


def train(config, inputs, merged):
    return next(train_blocks(config, inputs, merged, 1))


def train_blocks(config, inputs, merged, blocks):
    """Yield metrics after each block, keeping one model and optimizer alive."""
    root, method = config["root"], config["method"]
    client, step = config["client"], config["round"]
    model = copy.deepcopy(backbone(root))
    adapters = {}
    for i, (name, layer) in enumerate(projections(model).items()):
        seed = config["seed"] + i
        if method == "flora":
            if step > 1:
                merged[name] = merged[name] + inputs[name + ".stack_b"] @ inputs[name + ".stack_a"]
            else:
                merged[name] = torch.zeros_like(layer.weight)
            layer.weight.add_(merged[name])
            seed += (step - 1) * 10000
        a, b = initialize(layer.weight.shape, config["rank"], seed)
        adapter = AdaptedLinear(layer, inputs.get(name + ".a", a),
                                inputs.get(name + ".b", b), method == "ffalora")
        model.set_submodule(name, adapter)
        adapters[name] = adapter

    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=config["lr"], weight_decay=0)
    ids, mask, labels, candidates = dataset(root, "train", client)
    generator = torch.Generator().manual_seed(config["seed"] + 100 * step + (client or 0))
    for _block in range(blocks):
        total_loss = 0.0
        for _ in range(config["epochs"]):
            for index in torch.randperm(len(labels), generator=generator).split(config["batch"]):
                logits = scores(model, ids[index], mask[index], candidates)
                loss = F.cross_entropy(logits, labels[index])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(index)
        updates = {}
        for name, adapter in adapters.items():
            if method != "ffalora":
                updates[name + ".a"] = adapter.a.detach()
            updates[name + ".b"] = adapter.b.detach()
        yield updates, len(labels), total_loss / (len(labels) * config["epochs"])


@torch.no_grad()
def evaluate(root, deltas, batch_size):
    model = copy.deepcopy(backbone(root))
    for name, layer in projections(model).items():
        layer.weight.add_(deltas[name])
    ids, mask, labels, candidates = dataset(root, "test")
    total_loss, correct = 0.0, 0
    for index in torch.arange(len(labels)).split(batch_size):
        logits = scores(model, ids[index], mask[index], candidates)
        total_loss += F.cross_entropy(logits, labels[index], reduction="sum").item()
        correct += (logits.argmax(dim=1) == labels[index]).sum().item()
    return {"test_loss": total_loss / len(labels), "test_accuracy": correct / len(labels)}
