"""Measure one FedIT client or benchmark an identical full client round at multiple concurrency levels."""

import argparse
import gc
import json
import tempfile
import time
import tomllib
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import torch
from flwr.supercore.task_identity import TaskIdentity

from fedlora_lab.flan.data import TASKS, select_splits, validate
from fedlora_lab.flan.model import Task
from fedlora_lab.flan.profiling import sample_device
from fedlora_lab.flan.runner import Experiment, file_hash, identity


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
    worker = exp.grid.worker
    worker.round = 1
    _, metrics = worker.train_client(client, payload)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    return dict(
        steps=metrics["steps"], trainable_parameters=metrics["trainable_parameters"],
        before_training_allocated_bytes=allocated, before_training_reserved_bytes=reserved,
        peak_allocated_bytes=peak, peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        extra_peak_allocated_bytes=peak - allocated,
    )


def benchmark(cfg, splits, levels, output):
    """Time identical FedIT round-one jobs, after model/actor startup, before aggregation."""
    TaskIdentity.run_id, TaskIdentity.task_id, TaskIdentity.node_id = 1, 1, 0
    gpu = torch.cuda.get_device_properties(cfg.device)
    root = Path(tempfile.mkdtemp(dir=output, prefix=f"fedit-{cfg.dataset}-"))
    report = dict(config=vars(cfg).copy(), device=gpu.name, device_total_bytes=gpu.total_memory,
                  torch_version=str(torch.__version__), ray_version=version("ray"),
                  cuda_version=torch.version.cuda, model_files=identity(Path(cfg.model_path)),
                  data_manifest=file_hash(Path(cfg.data_root) / cfg.dataset / "manifest.json"),
                  levels=levels, runs=[])
    budget = baseline = None
    path = root / "benchmark.json"
    print(f"Benchmark: {path}", flush=True)
    for count in levels:
        row = dict(parallel_clients=count)
        report["runs"].append(row)
        try:
            trial = SimpleNamespace(**{**vars(cfg), "parallel_clients": count})
            torch.manual_seed(cfg.seed)
            exp = Experiment(trial, Task(trial), splits, "fedit", root)
            exp.round = 1
            exp.val = [[] for _ in splits]  # Training-only interval for every concurrency level.
            with exp.execution(count > 1, eval_width=1, eval_threads=1):
                with sample_device(gpu.uuid) as device_stats:
                    started = time.perf_counter()
                    _, logs = exp.collect_clients()
                    wall = time.perf_counter() - started
            observed = [(r["client_id"], r["examples"], r["steps"], r["tokens"]) for r in logs]
            if budget is None:
                budget, baseline = observed, wall
            if observed != budget:
                raise RuntimeError("Client workload differs from the serial reference")
            workers = {}
            for r in logs:
                peak = workers.setdefault(r["worker_pid"], dict(peak_allocated_bytes=0, peak_reserved_bytes=0))
                for key in peak:
                    peak[key] = max(peak[key], r[key])
            row.update(device_stats, workers=workers, clients=logs, training_wall_seconds=wall,
                       client_training_seconds_sum=sum(r["training_time"] for r in logs),
                       tokens_per_second=sum(r["tokens"] for r in logs) / wall,
                       steps_per_second=sum(r["steps"] for r in logs) / wall,
                       speedup_vs_serial=baseline / wall, status="complete")
            print(f"parallel={count} wall_s={wall:.2f} tokens/s={row['tokens_per_second']:.2f} "
                  f"speedup={row['speedup_vs_serial']:.3f} "
                  f"device_peak_GiB={row['device_peak_used_bytes'] / 2**30:.3f}", flush=True)
            del exp
            gc.collect()
            torch.cuda.empty_cache()
        except BaseException as exc:
            row.update(status="failed", error=str(exc))
            raise
        finally:
            path.write_text(json.dumps(report, indent=2, allow_nan=False))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "configs/flan.toml")
    parser.add_argument("--dataset", choices=TASKS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--client", type=int, default=0, help="Zero-based client index (default: 0)")
    modes.add_argument("--concurrency", type=int, nargs="+", metavar="N",
                       help="Benchmark all clients at each level, starting with 1 (e.g. 1 2 4 6)")
    parser.add_argument("--worker-cpus", type=int, help="Logical CPUs reserved per Ray actor")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path, help="Directory for the profiling JSON")
    args = parser.parse_args()
    with args.config.open("rb") as f:
        cfg = SimpleNamespace(**tomllib.load(f)["experiment"])
    cfg.worker_cpus = getattr(cfg, "worker_cpus", 2) if args.worker_cpus is None else args.worker_cpus
    if cfg.worker_cpus < 1:
        parser.error("worker-cpus must be positive")
    if args.concurrency and (args.concurrency[0] != 1 or len(set(args.concurrency)) != len(args.concurrency)
                             or any(n < 1 or n > min(8, cfg.clients) for n in args.concurrency)):
        parser.error("concurrency must start at 1 and contain unique levels up to the client count (max 8)")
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
    torch.set_num_threads(getattr(cfg, "train_cpu_threads", 1))
    splits = select_splits(validate(Path(cfg.data_root) / cfg.dataset, cfg.dataset), cfg)
    output = args.output or Path(cfg.output) / "memory-profiles"
    output.mkdir(parents=True, exist_ok=True)
    if args.concurrency:
        benchmark(cfg, splits, args.concurrency, output)
        return
    task = Task(cfg)
    exp = Experiment(cfg, task, splits, "fedit", output)
    print(f"Profiling FedIT {cfg.dataset} client {args.client}, {exp.local_steps[args.client]} steps", flush=True)
    with exp.execution(False, eval_width=1, eval_threads=1):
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
