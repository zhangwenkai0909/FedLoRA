"""fedit LoRA aggregation."""


def aggregate(state, updates, weights):
    state.a = sum(w * u["a"] for w, u in zip(weights, updates, strict=True))
    state.b = sum(w * u["b"] for w, u in zip(weights, updates, strict=True))
    state.delta = state.b @ state.a


def dispatch(state, a, b, rank):
    return {"a": a[:rank], "b": b[:, :rank]}
