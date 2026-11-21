"""One target matrix, with LoRA scale alpha/r fixed to one at every rank."""
from dataclasses import dataclass

import torch

METHODS = ("centralized", "fedit", "flexlora", "ffalora", "flora")


def initialize(shape, rank, seed):
    out_size, in_size = shape
    if not 1 <= rank <= min(shape):
        raise ValueError(f"Invalid rank {rank} for {shape}")
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(rank, in_size, generator=generator) / in_size**0.5
    return a, torch.zeros(out_size, rank)


@dataclass
class LayerState:
    shape: tuple
    seed: int
    delta: torch.Tensor
    a: torch.Tensor | None = None
    b: torch.Tensor | None = None

    def dispatch(self, method, rank):
        """Produce round inputs. FFA clients regenerate the common fixed A."""
        if self.a is None:
            a, b = initialize(self.shape, rank, self.seed)
        else:
            a, b = self.a, self.b
        if method == "flora":
            # Clients merge the previous round's stack into their local base.
            return {} if self.a is None else {"stack_a": a, "stack_b": b}
        if method == "ffalora":
            return {"b": b}
        return {"a": a[:rank], "b": b[:, :rank]}

    def aggregate(self, method, updates, weights):
        if method == "ffalora":
            self.b = sum(w * u["b"] for w, u in zip(weights, updates, strict=True))
            self.a, _ = initialize(self.shape, self.b.shape[1], self.seed)
            self.delta = self.b @ self.a
        elif method == "fedit":
            self.a = sum(w * u["a"] for w, u in zip(weights, updates, strict=True))
            self.b = sum(w * u["b"] for w, u in zip(weights, updates, strict=True))
            self.delta = self.b @ self.a
        elif method == "flexlora":
            self.delta = sum(w * (u["b"] @ u["a"]) for w, u in zip(weights, updates, strict=True))
            left, s, self.a = torch.linalg.svd(self.delta, full_matrices=False)
            self.b = left * s
        elif method == "flora":
            self.a = torch.cat([u["a"] for u in updates], dim=0)
            self.b = torch.cat([w * u["b"] for w, u in zip(weights, updates, strict=True)], dim=1)
            self.delta = self.delta + self.b @ self.a
        else:
            raise ValueError(method)
