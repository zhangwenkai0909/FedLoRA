"""Shared LoRA factor initialization."""
import torch


def initialize(shape, rank, seed):
    out_size, in_size = shape
    if not 1 <= rank <= min(shape):
        raise ValueError(f"Invalid rank {rank} for {shape}")
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(rank, in_size, generator=generator) / in_size**0.5
    return a, torch.zeros(out_size, rank)
