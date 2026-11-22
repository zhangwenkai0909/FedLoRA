"""flexlora LoRA aggregation."""
import torch


def aggregate(state, updates, weights):
    state.delta = sum(w * (u["b"] @ u["a"]) for w, u in zip(weights, updates, strict=True))
    left, s, state.a = torch.linalg.svd(state.delta, full_matrices=False)
    state.b = left * s


def dispatch(state, a, b, rank):
    return {"a": a[:rank], "b": b[:, :rank]}
