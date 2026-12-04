"""Independent per-client LoRA control, with the same update schedule as FedIT."""


def train_round(exp):
    updates, logs = exp.collect_clients()
    exp.private = dict(enumerate(updates))
    return logs, 0.0
