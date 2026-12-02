"""Llama Base + FedDPA FLAN experiment."""

import argparse
import json
import math
import tomllib
from pathlib import Path
from types import SimpleNamespace

from fedlora_lab.aggregation import METHODS
from fedlora_lab.flan.data import TASKS
from fedlora_lab.flan.runner import run

DEFAULT = Path(__file__).resolve().parent / "configs/flan.toml"


def main():
    p = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--method", choices=["all", *METHODS])
    p.add_argument("--dataset", choices=TASKS)
    p.add_argument("--smoke", action="store_true")
    for key in ("model-path", "model-name", "data-root", "output", "device"):
        p.add_argument("--" + key)
    for key in (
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
    settings = tomllib.loads(args.pop("config").read_text())
    resume, evaluation = args.pop("resume", None), args.pop("evaluate", None)
    inspect = args.pop("check", False)
    checkpoint = resume or evaluation
    method = args.pop("method", "all")
    if checkpoint:
        saved = json.loads((checkpoint.parent.parent / "config.json").read_text())
        if method not in ("all", saved["algorithm"]):
            p.error("Checkpoint belongs to another method")
        method = saved["algorithm"]
        config = {
            k: saved.get(k, settings["experiment"].get(k)) for k in (*settings["experiment"], "smoke", "auto_length", "flex_ranks")
        }
        if args.keys() - {"model_path", "data_root", "output"}:
            p.error(
                "Resume/evaluation use the recorded configuration; only asset paths may be relocated"
            )
    else:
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
    if (cfg.keep_checkpoints < 0 or not 0 < cfg.dpa_max_weight <= 1
            or not 0 < cfg.dpa_local_weight < 1 or cfg.dpa_references < 1):
        p.error("Invalid checkpoint retention or FedDPA settings")
    if not 0 <= cfg.qr_eta <= 1 or not 0 < cfg.qr_epsilon < float("inf"):
        p.error("QR requires eta in [0, 1] and a finite positive epsilon")
    if cfg.optimizer != "adamw" or cfg.scheduler != "constant":
        p.error("Only AdamW with constant learning rate is implemented")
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
        len(cfg.flex_ranks) != cfg.clients or min(cfg.flex_ranks) < 1 or method != "flexlora"
    ):
        p.error(
            "Use --method flexlora with one positive rank per client for a separate heterogeneous run"
        )
    if cfg.qr_ranks and (
        len(cfg.qr_ranks) != cfg.clients or min(cfg.qr_ranks) < 1 or method != "fedlora_qr"
    ):
        p.error("Use --method fedlora_qr with one positive rank per client for a separate rank study")
    run(cfg, METHODS if method == "all" else (method,), resume, evaluation, inspect)


if __name__ == "__main__":
    main()
