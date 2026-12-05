"""Summarize independent final-round global results from a single protocol."""

import argparse
import json
import statistics
from pathlib import Path

from .protocol import protocol as experiment_protocol, execution_history


def summarize(folders):
    rows, seen, protocol = [], set(), None
    for folder in folders:
        cfg = json.loads((folder / "config.json").read_text())
        if cfg["smoke"]:
            raise ValueError("Smoke scores do not belong in the formal seed summary")
        execution_history(folder, cfg)
        comparison = {k: v for k, v in experiment_protocol(cfg).items() if k != "seed"}
        if protocol is not None and comparison != protocol:
            raise ValueError("Different method, dataset, budget or environment")
        if cfg["seed"] in seen:
            raise ValueError("Duplicate seed")
        seen.add(cfg["seed"])
        protocol = comparison
        path = folder / f"round-{cfg['rounds']:03d}" / "evaluation.json"
        result = json.loads(path.read_text())
        rows.append({"seed": cfg["seed"], "mean_rouge1": result["mean_rouge1"]})
    values = [r["mean_rouge1"] for r in rows]
    return {
        "algorithm": protocol["algorithm"],
        "dataset": protocol["dataset"],
        "budget": protocol["budget"],
        "runs": rows,
        "mean": statistics.mean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    print(json.dumps(summarize(parser.parse_args().runs), indent=2))
