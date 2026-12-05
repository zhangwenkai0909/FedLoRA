"""Checkpoint signatures bind the full run. Only reviewed sources share a protocol."""

import hashlib
import json
import os
from pathlib import Path

from ..reviewed_sources import SOURCE_FAMILIES

PATHS = {"model_path", "data_root", "output"}
DEFAULT_EXECUTION = dict(eval_batch_size=0, parallel_eval_clients=1, train_cpu_threads=1,
                         aggregation_cpu_threads=1, eval_cpu_threads=1)
EXECUTION = {*DEFAULT_EXECUTION, "parallel_clients", "worker_cpus"}


class ResourceBudgetError(ValueError):
    """A requested phase cannot fit the available logical CPUs or GPUs."""


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def signature(config):
    # Exactly the original v1 serialization, including Python's default JSON separators.
    return digest({k: v for k, v in config.items() if k not in PATHS})


def protocol(config):
    result = {k: v for k, v in config.items() if k not in PATHS | EXECUTION}
    if "code_files" in result:
        source = digest(result["code_files"])
        result["code_files"] = SOURCE_FAMILIES.get(source, source)
    return result


def verify(checkpoint, origin, current):
    previous = checkpoint.get("run_config", origin)
    if signature(previous) != checkpoint["signature"]:
        raise ValueError("Checkpoint signature mismatch with recorded configuration")
    if "run_config" in checkpoint and checkpoint.get("origin_signature") != signature(origin):
        raise ValueError("Checkpoint original run signature mismatch")
    if protocol(origin) != protocol(previous) or protocol(previous) != protocol(current):
        changed = sorted(k for k in protocol(current).keys() | protocol(previous).keys()
                         if protocol(current).get(k) != protocol(previous).get(k))
        raise ValueError(f"Checkpoint protocol, model, environment or source mismatch: {changed}")
    return previous


def cpu_capacity():
    capacity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    limit = Path("/sys/fs/cgroup/cpu.max")
    if limit.is_file():
        quota, period = limit.read_text().split()
        if quota != "max":
            capacity = min(capacity, max(1, int(quota) // int(period)))
    else:
        for folder in ("cpu", "cpu,cpuacct"):
            root = Path("/sys/fs/cgroup") / folder
            if (root / "cpu.cfs_quota_us").is_file():
                quota = int((root / "cpu.cfs_quota_us").read_text())
                if quota > 0:
                    capacity = min(capacity, max(1, quota // int((root / "cpu.cfs_period_us").read_text())))
                break
    return capacity


def execution_defaults(cfg):
    for key, default in DEFAULT_EXECUTION.items():
        value = getattr(cfg, key, default)
        if type(value) != int or value < (0 if key == "eval_batch_size" else 1):
            raise ValueError(f"Invalid {key}: {value}")
        setattr(cfg, key, value)
    if cfg.parallel_eval_clients > 8:
        raise ValueError("parallel_eval_clients must be between 1 and 8")


def read_execution(path, origin):
    record = json.loads(path.read_text())
    config = record["config"]
    if (record.get("origin_signature") != signature(origin) or signature(config) != record["signature"]
            or protocol(config) != protocol(origin)):
        raise ValueError(f"Checkpoint execution record mismatch: {path}")
    return config


def execution_history(folder, origin):
    """Keep each distinct full configuration once, with its effective round numbers."""
    versions = {}
    has_audits = "eval_batch_size" in origin
    for i in range(1, origin["rounds"] + 1):
        path = folder / f"round-{i:03d}" / "execution.json"
        if path.exists():
            config = read_execution(path, origin)
            has_audits = True
        elif has_audits:
            raise ValueError(f"Missing round execution record: {path}")
        else:
            config = origin
        key = signature(config)
        versions.setdefault(key, dict(config=config, rounds=[]))["rounds"].append(i)
    return versions


def checkpoint_settings(path, settings):
    saved = json.loads((path.parent.parent / "config.json").read_text())
    defaults = {**settings, **DEFAULT_EXECUTION}
    config = {k: saved.get(k, defaults.get(k)) for k in (*defaults, "smoke", "auto_length", "flex_ranks")}
    audit = path.parent / "execution.json"
    if audit.is_file():
        last = read_execution(audit, saved)
        config.update({k: last[k] for k in EXECUTION if k in last})
    return saved["algorithm"], config
