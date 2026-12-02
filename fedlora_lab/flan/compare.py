"""Compare final checkpoints of all baselines under the same protocol and seeds."""

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from ..aggregation import METHODS


def compare(root):
    groups = defaultdict(dict)
    protocols = {}
    for path in sorted(root.glob("*/config.json")):
        cfg = json.loads(path.read_text())
        if cfg["smoke"]:
            continue
        dataset, method, seed = cfg["dataset"], cfg["algorithm"], cfg["seed"]
        protocol = {k: v for k, v in cfg.items()
                    if k not in {"algorithm", "seed", "model_path", "data_root", "output"}}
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
        seeds = sorted(groups[dataset, METHODS[0]])
        hashes = protocols[dataset].get("code_files")
        legacy = hashes is not None and "baselines/local.py" not in hashes
        methods = tuple(m for m in METHODS if m not in ("local", "fedlora_qr")
                        or hashes is None or f"baselines/{m}.py" in hashes)
        for method in methods:
            runs = groups[dataset, method]
            if not runs or sorted(runs) != seeds:
                raise ValueError(f"{dataset}/{method}: missing method or unpaired seeds")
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
            local_runs = groups[dataset, "local"]
            central_runs = groups[dataset, "centralized"]
            row["P_minus_local"] = (statistics.mean(runs[s]["P"] - local_runs[s]["P"] for s in seeds)
                                    if not legacy else None)
            row["TTP_minus_centralized"] = (statistics.mean(runs[s]["TTP"] - central_runs[s]["TTP"] for s in seeds)
                                            if method != "local" else None)
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    rows = compare(parser.parse_args().root)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
