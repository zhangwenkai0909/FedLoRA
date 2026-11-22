"""flora LoRA aggregation."""
import torch


def aggregate(state, updates, weights):
    state.a = torch.cat([u["a"] for u in updates], dim=0)
    state.b = torch.cat([w * u["b"] for w, u in zip(weights, updates, strict=True)], dim=1)
    state.delta = state.delta + state.b @ state.a


def dispatch(state, a, b, rank):
    return {} if state.a is None else {"stack_a": a, "stack_b": b}
