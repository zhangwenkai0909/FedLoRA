"""Continue the selected formal runs using the saved FedDPA experiment configuration."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REMAINING = ("feddpa", "fedalt", "local", "fedlora_qr")
THREAD_OPTIONS = ("eval_batch_size", "parallel_eval_clients", "train_cpu_threads",
                  "aggregation_cpu_threads", "eval_cpu_threads")


def latest(folder, config, *, require_checkpoint=False):
    rounds = sorted((int(p.name[6:]), p) for p in folder.glob("round-*")
                    if p.is_dir() and p.name[6:].isdigit())
    if not rounds or [n for n, _ in rounds] != list(range(1, rounds[-1][0] + 1)):
        raise ValueError(f"No contiguous completed rounds in {folder}")
    n, path = rounds[-1]
    result = json.loads((path / "evaluation.json").read_text())
    if n > config["rounds"] or result["round"] != n or any(
            result[k] != config[k] for k in ("algorithm", "dataset", "seed")):
        raise ValueError(f"Unexpected round identity in {path}")
    checkpoint = path / "checkpoint.pt"
    if (require_checkpoint or n < config["rounds"]) and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return n, checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path, help="Working copy of the original results tree")
    p.add_argument("--project", default=ROOT, type=Path, help="Checkout containing the target run_flan.py")
    p.add_argument("--dataset", default="dataset1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--methods", nargs="+", choices=REMAINING, default=REMAINING)
    p.add_argument("--print-checkpoint", action="store_true", help="Only print the latest FedDPA checkpoint")
    for key in THREAD_OPTIONS:
        p.add_argument("--" + key.replace("_", "-"), type=int)
    args = p.parse_args()
    root, project = args.root.resolve(), args.project.resolve()
    runs = {}
    for path in root.glob("*/config.json"):
        cfg = json.loads(path.read_text())
        if not cfg["smoke"] and (cfg["dataset"], cfg["seed"]) == (args.dataset, args.seed):
            if cfg["algorithm"] in runs:
                p.error(f"Duplicate {cfg['algorithm']} runs for {args.dataset}/seed-{args.seed}")
            runs[cfg["algorithm"]] = path.parent, cfg
    if "feddpa" not in runs:
        p.error(f"No formal FedDPA run for {args.dataset}/seed-{args.seed} in {root}")
    folder, original = runs["feddpa"]
    if args.print_checkpoint:
        print(latest(folder, original, require_checkpoint=True)[1])
        return
    if len(set(args.methods)) != len(args.methods):
        p.error("Duplicate methods")
    plans = [json.loads(path.read_text()) for path in (root / "task-plans").glob("*.json")]
    planned = {m for plan in plans if args.dataset in plan["datasets"] and args.seed == plan["seed"]
               for m in plan["methods"]}
    if plans and set(args.methods) - planned:
        p.error(f"Methods outside the archived experiment plan: {set(args.methods) - planned}")
    settings = tomllib.loads((project / "configs/flan.toml").read_text())["experiment"]
    options = []
    for key in THREAD_OPTIONS:
        value = getattr(args, key)
        if value is not None:
            if key not in settings:
                p.error(f"{key} is unavailable in the selected checkout")
            options += ["--" + key.replace("_", "-"), str(value)]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(project), env.get("PYTHONPATH"))))
    with tempfile.TemporaryDirectory() as tmp:
        config_file = Path(tmp) / "experiment.toml"
        # Historical model/data paths and the resolved generation budget take precedence
        # over machine-local TOML settings. Only the new execution keys may be absent.
        values = {k: original[k] if k in original else settings[k] for k in settings
                  if k in original or k in THREAD_OPTIONS}
        if missing := set(settings) - values.keys():
            raise ValueError(f"Missing historical settings: {sorted(missing)}")
        config_file.write_text("[experiment]\n" + "".join(
            f"{k} = {json.dumps(v, ensure_ascii=False)}\n" for k, v in values.items()))
        for method in args.methods:
            if method in runs:
                folder, cfg = runs[method]
                n, checkpoint = latest(folder, cfg)
                if n == cfg["rounds"]:
                    print(f"Completed {method}: {folder}", flush=True)
                    continue
                cmd = ["--resume", str(checkpoint)]
            else:
                cmd = ["--config", str(config_file), "--dataset", args.dataset, "--method", method,
                       "--output", str(root)]
                if not original["auto_length"]:
                    cmd += ["--generation-tokens", str(original["generation_tokens"])]
            subprocess.run([sys.executable, str(project / "run_flan.py"), *cmd, *options],
                           cwd=project, env=env, check=True)


if __name__ == "__main__":
    main()
