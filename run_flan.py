"""Llama Base + FedDPA FLAN experiment."""

import argparse
import hashlib
import json
import math
import tempfile
import tomllib
from pathlib import Path
from types import SimpleNamespace

from fedlora_lab.aggregation import METHODS
from fedlora_lab.flan.data import TASKS
from fedlora_lab.flan.protocol import DEFAULT_EXECUTION, EXECUTION, PATHS, checkpoint_settings, execution_defaults
from fedlora_lab.flan.runner import run

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "configs/flan.toml"
PROJECT = ROOT / "pyproject.toml"


def selection(parser, key, values, choices):
    if not isinstance(values, list) or not values:
        parser.error(f"{key} must be a non-empty list")
    if any(not isinstance(v, str) or v not in choices for v in values):
        parser.error(f"Invalid {key}: {values!r}. Choose from {', '.join(choices)}")
    if len(values) != len(set(values)):
        parser.error(f"Duplicate entries in {key}: {values!r}")
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    p.add_argument("--config", type=Path)
    p.add_argument("--method", choices=["all", *METHODS], nargs="+")
    p.add_argument("--dataset", choices=TASKS, nargs="+")
    p.add_argument("--report", action="store_true", help="Export final tables and figures after formal training")
    p.add_argument("--smoke", action="store_true")
    for key in ("model-path", "model-name", "data-root", "output", "device"):
        p.add_argument("--" + key)
    for key in (
        *(key.replace("_", "-") for key in DEFAULT_EXECUTION),
        "parallel-clients",
        "worker-cpus",
        "rounds",
        "epochs",
        "central-epochs",
        "rank",
        "seed",
        "micro-batch",
        "accumulation",
        "max-length",
        "generation-tokens",
        "beams",
        "keep-checkpoints",
    ):
        p.add_argument("--" + key, type=int)
    for key in ("alpha", "lr", "weight-decay", "clip-norm", "dropout", "validation-ratio",
                "qr-eta", "qr-epsilon"):
        p.add_argument("--" + key, type=float)
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--quantization", choices=["none", "4bit", "8bit"])
    p.add_argument("--budget", choices=["paper_aligned", "compute_matched"])
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction)
    p.add_argument("--qr-ranks", type=int, nargs="+")
    p.add_argument("--flex-ranks", type=int, nargs="+")
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--check",
        action="store_true",
        help="Validate the model, tokenizer, data and answer lengths, then exit",
    )
    g.add_argument("--resume", type=Path, help="Resume a completed round's checkpoint.pt")
    g.add_argument("--evaluate", type=Path, help="Evaluate a checkpoint without any training")
    args = vars(p.parse_args())
    config_path = args.pop("config", None)
    settings = tomllib.loads((config_path or DEFAULT).read_text())
    settings["experiment"].setdefault("parallel_clients", 1)
    settings["experiment"].setdefault("worker_cpus", 2)
    for key, default in DEFAULT_EXECUTION.items():
        settings["experiment"].setdefault(key, default)
    resume, evaluation = args.pop("resume", None), args.pop("evaluate", None)
    inspect = args.pop("check", False)
    report = args.pop("report", False)
    if report and (inspect or resume or evaluation or args.get("smoke")):
        p.error("--report is for a new formal training task; export existing results with python -m fedlora_lab.report")
    checkpoint = resume or evaluation
    method_override = args.pop("method", None)
    if checkpoint:
        method, config = checkpoint_settings(checkpoint, settings["experiment"])
        if method_override not in (None, ["all"], [method]):
            p.error("Checkpoint belongs to another method")
        methods = [method]
        datasets = [config["dataset"]]
        if args.keys() - (PATHS | EXECUTION):
            p.error(
                "Resume/evaluation use the recorded configuration; only execution settings and asset paths may change"
            )
    else:
        plan = tomllib.loads(PROJECT.read_text())["tool"]["fedlora"]["training"]
        datasets = plan.get("datasets")
        if config_path and "dataset" in settings["experiment"]:
            datasets = [settings["experiment"]["dataset"]]
        datasets = selection(p, "datasets", args.pop("dataset", datasets), TASKS)
        methods = method_override or plan.get("methods")
        methods = list(METHODS) if methods == ["all"] else selection(p, "methods", methods, METHODS)
        smoke = args.pop("smoke", False)
        config = {
            **settings["experiment"],
            "smoke": smoke,
            "flex_ranks": [],
            "auto_length": "generation_tokens" not in args,
        }
        if smoke:
            config.update(settings["smoke"])
    config.update(args)
    cfg = SimpleNamespace(**config)
    try:
        execution_defaults(cfg)
    except ValueError as exc:
        p.error(str(exc))
    if (cfg.keep_checkpoints < 0 or not 0 < cfg.dpa_max_weight <= 1
            or not 0 < cfg.dpa_local_weight < 1 or cfg.dpa_references < 1):
        p.error("Invalid checkpoint retention or FedDPA settings")
    if not 0 <= cfg.qr_eta <= 1 or not 0 < cfg.qr_epsilon < float("inf"):
        p.error("QR requires eta in [0, 1] and a finite positive epsilon")
    if cfg.optimizer != "adamw" or cfg.scheduler != "constant":
        p.error("Only AdamW with constant learning rate is implemented")
    if type(cfg.parallel_clients) is not int or not 1 <= cfg.parallel_clients <= 8:
        p.error("parallel_clients must be an integer between 1 and 8")
    if type(cfg.worker_cpus) is not int or cfg.worker_cpus < 1:
        p.error("worker_cpus must be a positive integer")
    if cfg.clients != (2 if cfg.smoke else 8):
        p.error("Full protocol uses eight clients; smoke uses two")
    if not 1 <= cfg.train_cap <= 300 or not 1 <= cfg.test_cap <= 200:
        p.error("Sample cap outside the official split")
    if not cfg.smoke and (cfg.train_cap, cfg.test_cap) != (300, 200):
        p.error("Full protocol requires all official samples")
    positive = (
        cfg.rounds,
        cfg.epochs,
        cfg.central_epochs,
        cfg.rank,
        cfg.alpha,
        cfg.lr,
        cfg.micro_batch,
        cfg.accumulation,
        cfg.generation_tokens,
        cfg.beams,
        cfg.clip_norm,
    )
    if any(not math.isfinite(v) or v <= 0 for v in positive) or cfg.max_length < 3:
        p.error("Training budgets, rank, scale, learning rate and lengths must be positive")
    if (
        not 0 <= cfg.validation_ratio < 1
        or not 0 <= cfg.dropout < 1
        or not 0 <= cfg.weight_decay < float("inf")
    ):
        p.error("Invalid validation ratio, dropout or weight decay")
    if cfg.flex_ranks and (
        len(cfg.flex_ranks) != cfg.clients or min(cfg.flex_ranks) < 1 or methods != ["flexlora"]
    ):
        p.error(
            "Use --method flexlora with one positive rank per client for a separate heterogeneous run"
        )
    if cfg.qr_ranks and (
        len(cfg.qr_ranks) != cfg.clients or min(cfg.qr_ranks) < 1 or methods != ["fedlora_qr"]
    ):
        p.error("Use --method fedlora_qr with one positive rank per client for a separate rank study")
    print(f"Datasets: {', '.join(datasets)} | Methods: {', '.join(methods)}", flush=True)
    if not (cfg.smoke or inspect or checkpoint):
        # Publish the effective plan before the first run, including any CLI overrides.
        directory = Path(cfg.output).expanduser() / "task-plans"
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, suffix=".tmp", delete=False) as f:
            json.dump(dict(datasets=datasets, methods=methods, seed=cfg.seed), f)
        plan_path = Path(f.name)
        digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        plan_path.replace(directory / f"{digest}.json")
    for dataset in datasets:
        run(SimpleNamespace(**{**config, "dataset": dataset}), methods, resume, evaluation, inspect)
    if report:
        from fedlora_lab.report import export
        for path in export(Path(cfg.output).expanduser()):
            print(path)


if __name__ == "__main__":
    main()
