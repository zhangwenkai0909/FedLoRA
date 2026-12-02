"""One target matrix, with LoRA scale alpha/r fixed to one at every rank."""
from dataclasses import dataclass

import torch

from .baselines import BASELINES
from .lora import initialize

METHODS = (*BASELINES, "feddpa", "fedalt", "local", "fedlora_qr")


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
        return BASELINES[method].dispatch(self, a, b, rank)

    def aggregate(self, method, updates, weights):
        BASELINES[method].aggregate(self, updates, weights)
