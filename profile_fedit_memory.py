"""Measure CUDA allocator peaks for one FedIT client's first local training round."""

import argparse
import json
import tempfile
import tomllib
from pathlib import Path
from types import SimpleNamespace

import torch

from fedlora_lab.flan.data import TASKS, select_splits, validate
from fedlora_lab.flan.model import Task
from fedlora_lab.flan.runner import Experiment


def measure_client(exp, client):
    device = exp.task.device
    exp.round = 1
    exp.val[client] = []  # Isolate training when profiling a config with a validation split.
    payload = {f"{name}.{key}": tensor for name, layer in exp.layers.items()
               for key, tensor in layer.dispatch("fedit", exp.ranks[client]).items()}
    torch.cuda.synchronize(device)
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    _, metrics = exp.train_client(client, payload)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    return dict(
        steps=metrics["steps"], trainable_parameters=metrics["trainable_parameters"],
        before_training_allocated_bytes=allocated, before_training_reserved_bytes=reserved,
        peak_allocated_bytes=peak, peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        extra_peak_allocated_bytes=peak - allocated,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "configs/flan.toml")
    parser.add_argument("--dataset", choices=TASKS)
    parser.add_argument("--client", type=int, default=0, help="Zero-based client index (default: 0)")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path, help="Directory for the profiling JSON")
    args = parser.parse_args()
    with args.config.open("rb") as f:
        cfg = SimpleNamespace(**tomllib.load(f)["experiment"])
    if args.dataset:
        cfg.dataset = args.dataset
    if args.model_path:
        cfg.model_path = str(args.model_path)
    if args.data_root:
        cfg.data_root = str(args.data_root)
    if not 0 <= args.client < min(cfg.clients, len(TASKS[cfg.dataset])):
        parser.error(f"client index outside configured {cfg.dataset} clients")
    if torch.device(cfg.device).type != "cuda" or not torch.cuda.is_available():
        parser.error("This measurement requires a visible CUDA GPU and device=cuda in the config")

    torch.manual_seed(cfg.seed)
    torch.set_num_threads(1)
    splits = select_splits(validate(Path(cfg.data_root) / cfg.dataset, cfg.dataset), cfg)
    task = Task(cfg)
    output = args.output or Path(cfg.output) / "memory-profiles"
    output.mkdir(parents=True, exist_ok=True)
    exp = Experiment(cfg, task, splits, "fedit", output)
    print(f"Profiling FedIT {cfg.dataset} client {args.client}, {exp.local_steps[args.client]} steps", flush=True)
    memory = measure_client(exp, args.client)
    result = dict(method="fedit", dataset=cfg.dataset, client=args.client,
                  task=TASKS[cfg.dataset][args.client], round=1, device=torch.cuda.get_device_name(task.device),
                  torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                  device_total_bytes=torch.cuda.get_device_properties(task.device).total_memory,
                  model_path=cfg.model_path, precision=str(task.dtype), quantization=cfg.quantization,
                  seed=cfg.seed, rank=cfg.rank, gradient_checkpointing=cfg.gradient_checkpointing,
                  train_examples=len(exp.train[args.client]), micro_batch=cfg.micro_batch,
                  accumulation=cfg.accumulation, max_length=cfg.max_length, **memory)
    with tempfile.NamedTemporaryFile(mode="w", dir=output, prefix=f"fedit-{cfg.dataset}-client{args.client}-",
                                     suffix=".json", delete=False) as f:
        json.dump(result, f, indent=2)
    for name, value in memory.items():
        if name.endswith("_bytes"):
            print(f"{name.removesuffix('_bytes')}: {value / 2**30:.3f} GiB")
    print(f"Result: {f.name}")


if __name__ == "__main__":
    main()
