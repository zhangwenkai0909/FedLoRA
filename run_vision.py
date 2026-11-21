"""Offline personalized federated ViT experiments."""

import argparse
import json
import tempfile
from pathlib import Path

import torch

from fedlora_lab.vision_app import VISION_METHODS, run
from fedlora_lab.vision_data import load_data
from fedlora_lab.vision_model import VisionTask, image_transform


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model-dir",
        default="",
        help="Local Hugging Face ViT backbone and image processor",
    )
    p.add_argument(
        "--data-dir",
        default="",
        help="CIFAR python archive's extracted parent, or DomainNet split root",
    )
    p.add_argument("--output", default="results/vision")
    p.add_argument(
        "--method", nargs="+", choices=["all", *VISION_METHODS], default=["all"]
    )
    p.add_argument("--dataset", choices=["cifar100", "domainnet"], default="cifar100")
    p.add_argument("--partition", choices=["gl", "sc", "patho"], default="gl")
    p.add_argument("--concentration", type=float)
    p.add_argument("--clients", type=int, default=20)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--tiers", type=int, nargs=3, metavar=("ROOT", "CLUSTER", "LEAF"))
    p.add_argument("--kmin", type=int, default=2)
    p.add_argument("--kmax", type=int, default=5)
    p.add_argument("--tolerance", type=float, default=0.03)
    p.add_argument("--epochs", type=int)
    p.add_argument("--adapt-epochs", type=int, default=5)
    p.add_argument("--probe-steps", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument(
        "--accumulation", type=int, default=1, help="Micro-batches per AdamW step"
    )
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float)
    p.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Fix client identities and partitions independently of training",
    )
    p.add_argument(
        "--train-cap",
        type=int,
        default=0,
        help="Maximum training examples per client; zero uses all",
    )
    p.add_argument(
        "--test-cap",
        type=int,
        default=0,
        help="Maximum test examples per client; zero uses all",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument(
        "--save",
        action="store_true",
        help="Save final adapters, classifier and client state",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Small random ViT and synthetic images; no assets needed",
    )
    cfg = p.parse_args()
    if cfg.smoke:
        cfg.clients, cfg.rounds, cfg.rank, cfg.probe_steps = 8, 4, 2, 2
        cfg.batch, cfg.device, cfg.kmin, cfg.kmax = 16, "cpu", 2, 3
        cfg.adapt_epochs, cfg.dataset = 1, "cifar100"
    elif not cfg.model_dir or not cfg.data_dir:
        p.error("--model-dir and --data-dir are required")
    if cfg.concentration is None:
        cfg.concentration = (
            3.0
            if cfg.partition == "sc"
            else (0.6 if cfg.dataset == "domainnet" else 0.3)
        )
    if cfg.lr is None:
        cfg.lr = 3e-4 if cfg.dataset == "domainnet" else 1e-4
    if cfg.epochs is None:
        cfg.epochs = 2 if cfg.dataset == "domainnet" else 1
    if (
        min(
            cfg.epochs,
            cfg.adapt_epochs,
            cfg.probe_steps,
            cfg.batch,
            cfg.accumulation,
            cfg.rounds,
            cfg.rank,
        )
        < 1
    ):
        p.error("Training budgets and rank must be positive")
    if (
        cfg.clients < 4
        or cfg.workers < 0
        or not 0 < cfg.lr < float("inf")
        or not 0 < cfg.concentration < float("inf")
    ):
        p.error(
            "Need at least four clients, nonnegative workers and positive finite lr/concentration"
        )
    if min(cfg.train_cap, cfg.test_cap) < 0:
        p.error("Sample caps must be nonnegative")
    methods = (
        VISION_METHODS if "all" in cfg.method else tuple(dict.fromkeys(cfg.method))
    )
    if "hilora" in methods:
        if cfg.tiers is None:
            root, middle = max(1, cfg.rounds // 2), max(1, cfg.rounds * 3 // 10)
            cfg.tiers = [root, middle, cfg.rounds - root - middle]
        if sum(cfg.tiers) != cfg.rounds or min(cfg.tiers) < 1:
            p.error("HiLoRA needs three positive stage budgets summing to --rounds")
        if not 1 <= cfg.kmin <= cfg.kmax or cfg.tolerance < 0:
            p.error("Invalid cluster limits or stopping tolerance")
    if cfg.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable in this Python environment")
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    data = load_data(cfg, image_transform(cfg))
    model = VisionTask(cfg, data)
    base = Path(cfg.output)
    base.mkdir(exist_ok=True, parents=True)
    folder = Path(tempfile.mkdtemp(prefix="smoke-" if cfg.smoke else "run-", dir=base))
    (folder / "config.json").write_text(json.dumps(vars(cfg), indent=2))
    (folder / "partitions.json").write_text(
        json.dumps(
            {
                "classes": data.classes,
                "seen": data.seen,
                "unseen": data.unseen,
                "parts": data.partitions,
                "domains": data.domains,
            }
        )
    )
    print(f"Results: {folder.resolve()}", flush=True)
    run(cfg, model, methods, folder)


if __name__ == "__main__":
    main()
