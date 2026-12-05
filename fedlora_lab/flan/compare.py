"""Compare final checkpoints of the selected baselines under the same protocol and seeds."""

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from ..aggregation import METHODS
from .protocol import protocol as experiment_protocol, execution_history


def selected_runs(root):
    expected = set()
    for path in sorted((root / "task-plans").glob("*.json")):
        plan = json.loads(path.read_text())
        expected.update((dataset, method, plan["seed"])
                        for dataset in plan["datasets"] for method in plan["methods"])
    missing = expected.copy()
    for path in sorted(root.glob("*/config.json")):
        cfg = json.loads(path.read_text())
        if cfg["smoke"]:
            continue
        key = (cfg["dataset"], cfg["algorithm"], cfg["seed"])
        if expected and key not in expected:
            continue
        missing.discard(key)
        yield path, cfg
    if missing:
        details = ", ".join(f"{d}/{m}/seed-{s}" for d, m, s in sorted(missing))
        raise ValueError(f"{root}: missing planned {details}")


def compare(root):
    groups = defaultdict(dict)
    protocols = {}
    for path, cfg in selected_runs(root):
        dataset, method, seed = cfg["dataset"], cfg["algorithm"], cfg["seed"]
        if method not in METHODS:
            raise ValueError(f"{path}: unknown method {method}")
        execution_history(path.parent, cfg)
        protocol = {k: v for k, v in experiment_protocol(cfg).items() if k not in {"algorithm", "seed"}}
        if protocols.setdefault(dataset, protocol) != protocol:
            raise ValueError(f"{path}: inconsistent settings within {dataset}")
        runs = groups[dataset, method]
        if seed in runs:
            raise ValueError(f"{path}: duplicate {dataset}/{method}/seed-{seed}")
        final = path.parent / f"round-{cfg['rounds']:03d}" / "evaluation.json"
        result = json.loads(final.read_text())
        if (result["algorithm"], result["dataset"], result["seed"], result["round"]) != (
                method, dataset, seed, cfg["rounds"]):
            raise ValueError(f"{final}: mismatched evaluation")
        runs[seed] = result
    if not protocols:
        raise ValueError(f"No formal runs in {root}")
    rows = []
    for dataset in sorted(protocols):
        methods = [m for m in METHODS if (dataset, m) in groups]
        seeds = sorted(groups[dataset, methods[0]])
        for method in methods:
            if sorted(groups[dataset, method]) != seeds:
                raise ValueError(f"{dataset}/{method}: unpaired seeds")
        local_runs = groups.get((dataset, "local"))
        central_runs = groups.get((dataset, "centralized"))
        for method in methods:
            runs = groups[dataset, method]
            row = dict(dataset=dataset, method=method, seeds=",".join(map(str, seeds)))
            for metric in ("P", "TTP"):
                if method == "local" and metric == "TTP":
                    row[metric] = row[metric + "_sd"] = None
                    continue
                values = [runs[s][metric] for s in seeds]
                row[metric] = statistics.mean(values)
                row[metric + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
            row["P_minus_local"] = (statistics.mean(runs[s]["P"] - local_runs[s]["P"] for s in seeds)
                                    if local_runs else None)
            row["TTP_minus_centralized"] = (statistics.mean(runs[s]["TTP"] - central_runs[s]["TTP"] for s in seeds)
                                            if central_runs and method != "local" else None)
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    rows = compare(parser.parse_args().root)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
