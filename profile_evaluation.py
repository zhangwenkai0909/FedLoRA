"""Compare checkpoint inference strategies against the archived predictions on the same examples."""

import argparse
import gc
import itertools
import json
import tempfile
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

import torch

from fedlora_lab.flan.evaluation import compare_predictions
from fedlora_lab.flan.profiling import sample_device
from fedlora_lab.flan.protocol import ResourceBudgetError, checkpoint_settings, cpu_capacity
from fedlora_lab.flan.runner import run


def sweep(exp, checkpoint, output, batches, widths, threads, clients, samples):
    clients = exp.cfg.clients if clients is None else clients
    if not 1 <= clients <= exp.cfg.clients or samples is not None and not 1 <= samples <= min(map(len, exp.tests[:clients])):
        raise ValueError("Benchmark client/sample prefix exceeds the checkpoint test population")
    if not (checkpoint.parent / "predictions.jsonl").is_file():
        raise FileNotFoundError("Archived predictions.jsonl is required for the historical reference")
    output.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="evaluation-", dir=output))
    baseline = (exp.cfg.micro_batch, 1, 1)
    combos = dict.fromkeys([baseline, *itertools.product(batches, widths, threads)])
    device = exp.task.device
    cuda = device.type == "cuda"
    remote = exp.method != "centralized" and min(exp.cfg.parallel_clients, exp.cfg.clients) > 1
    uuid = torch.cuda.get_device_properties(device).uuid if cuda else None
    report = dict(checkpoint=str(checkpoint), audit=exp.audit, clients=clients, samples_per_task=samples,
                  baseline=baseline, cpu_capacity=cpu_capacity(), runs=[])
    round_log = checkpoint.parent / "round.json"
    archived_time = json.loads(round_log.read_text()).get("evaluation_time") if round_log.is_file() else None
    report["archived_full_evaluation_seconds"] = archived_time
    full_evaluation = clients == exp.cfg.clients and all(samples in (None, len(rows)) for rows in exp.tests)
    path = folder / "benchmark.json"
    print(f"Evaluation benchmark: {path}", flush=True)
    baseline_wall = None
    for batch, width, nthreads in combos:
        target = folder / f"batch-{batch}_workers-{width}_threads-{nthreads}"
        row = dict(eval_batch_size=batch, parallel_eval_clients=width, eval_cpu_threads=nthreads)
        report["runs"].append(row)
        try:
            if width > clients or width * nthreads > cpu_capacity():
                row.update(status="skipped", reason="exceeds selected clients or CPU quota")
                continue
            # Match training's evaluation placement and start each trial with cold ID caches.
            # Trial-scoped actors also isolate a failed CUDA context from later trials.
            # Keep the training cohort size: parking idle actors is part of a real round.
            with exp.execution(remote, eval_width=width, eval_threads=nthreads):
                with sample_device(uuid) as usage:
                    start = time.perf_counter()
                    result, peak = exp.score(target, clients=clients, samples=samples, batch=batch,
                                             width=width, threads=nthreads, profile=True)
                    wall = time.perf_counter() - start
            stages = json.loads((target / "evaluation_profile.json").read_text())
            comparison = compare_predictions(checkpoint.parent, target, exp.tests[:clients], exp.eval_mode, samples)
            if (batch, width, nthreads) == baseline:
                baseline_wall = wall
            row.update(status="complete", wall_seconds=wall, speedup=baseline_wall / wall if baseline_wall else None,
                       speedup_vs_archived_full_round=archived_time / wall if full_evaluation and archived_time else None,
                       predictions_per_second=stages["predictions"] / wall,
                       generated_tokens_per_second=stages["generated_tokens"] / wall,
                       P=result["P"], TTP=result["TTP"], comparison=comparison,
                       process_peak_allocated_bytes=peak, **usage, **stages)
            print(f"{target.name} wall_s={wall:.2f} changed_texts={comparison['changed_texts']}/"
                  f"{comparison['samples']} P_delta={comparison['P_delta']} TTP_delta={comparison['TTP_delta']}",
                  flush=True)
        except ResourceBudgetError as exc:
            row.update(status="skipped", reason=str(exc))
        except Exception as exc:
            row.update(status="failed", error=str(exc))
            if not (isinstance(exc, (torch.OutOfMemoryError, MemoryError)) or
                    "out of memory" in str(exc).lower() or "outofmemory" in str(exc).lower()):
                raise
            row["status"] = "oom"
            print(f"{target.name} OOM: {exc}", flush=True)
        finally:
            path.write_text(json.dumps(report, indent=2, allow_nan=False))
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
    if not any(row["status"] == "complete" for row in report["runs"]):
        raise RuntimeError(f"No evaluation combination completed; see {path}")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-path")
    p.add_argument("--data-root")
    p.add_argument("--eval-batch-size", nargs="+", type=int, default=[4, 8, 16, 32])
    p.add_argument("--parallel-eval-clients", nargs="+", type=int, default=[1, 2, 4])
    p.add_argument("--eval-cpu-threads", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--clients", type=int, help="First N logical owners and task partitions")
    p.add_argument("--samples-per-task", type=int, help="First N test examples per selected task")
    args = p.parse_args()
    if min(*args.eval_batch_size, *args.parallel_eval_clients, *args.eval_cpu_threads) < 1:
        p.error("All execution parameters must be positive")
    if max(args.parallel_eval_clients) > 8:
        p.error("parallel-eval-clients must be at most eight")
    defaults = tomllib.loads(Path(__file__).with_name("configs").joinpath("flan.toml").read_text())["experiment"]
    method, config = checkpoint_settings(args.checkpoint, defaults)
    config.update({k: v for k, v in vars(args).items() if k in ("model_path", "data_root") and v})
    def benchmark(exp):
        return sweep(exp, args.checkpoint, args.output, args.eval_batch_size, args.parallel_eval_clients,
                     args.eval_cpu_threads, args.clients, args.samples_per_task)
    run(SimpleNamespace(**config), [method], None, args.checkpoint, benchmark=benchmark)


if __name__ == "__main__":
    main()
