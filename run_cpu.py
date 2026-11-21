"""Run the Flower Apps in one process with sequential message delivery."""
import argparse
import tomllib
from pathlib import Path

from fedlora_lab.local_grid import LocalGrid, context
from flwr.supercore.task_identity import TaskIdentity

from fedlora_lab.aggregation import METHODS
from fedlora_lab.language.app import client, server

ROOT = Path(__file__).resolve().parent


if __name__ == "__main__":
    with (ROOT / "pyproject.toml").open("rb") as f:
        cfg = tomllib.load(f)["tool"]["flwr"]["app"]["config"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["all", *METHODS], default=cfg["method"])
    for key in ("rounds", "epochs", "batch", "seed", "lr", "rank", "low-rank", "high-rank"):
        parser.add_argument("--" + key, type=type(cfg[key]), default=cfg[key], dest=key)
    cfg.update(vars(parser.parse_args()), root=str(ROOT))
    TaskIdentity.run_id, TaskIdentity.task_id, TaskIdentity.node_id = 1, 1, 0
    server(LocalGrid(cfg, client, 2), context(0, cfg))
