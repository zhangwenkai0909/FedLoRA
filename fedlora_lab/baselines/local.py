"""Independent per-client LoRA control, with the same update schedule as FedIT."""

from ..flan.data import TASKS


def train_round(exp):
    logs = []
    for i, rows in enumerate(exp.train):
        factors, metrics = exp.train_client(i, exp.private.get(i, {}))
        exp.private[i] = factors
        logs.append({
            **exp.metadata(), "client_id": i, "task_name": TASKS[exp.cfg.dataset][i],
            "local_epochs": exp.cfg.epochs, "examples": len(rows), "lora_rank": exp.cfg.rank,
            "validation_loss": None, **metrics, "uplink_bytes": 0, "downlink_bytes": 0,
        })
    return logs, 0.0
