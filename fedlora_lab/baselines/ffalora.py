"""ffalora LoRA aggregation."""
from ..lora import initialize


def aggregate(state, updates, weights):
    state.b = sum(w * u["b"] for w, u in zip(weights, updates, strict=True))
    state.a, _ = initialize(state.shape, state.b.shape[1], state.seed)
    state.delta = state.b @ state.a


def dispatch(state, a, b, rank):
    return {"b": b}
