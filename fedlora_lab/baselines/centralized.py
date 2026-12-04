"""Centralized FLAN training with one optimizer over all training partitions."""

import time


def train_round(experiment):
    cfg = experiment.cfg
    factors = {
        n + "." + k: getattr(s, k)
        for n, s in experiment.layers.items()
        for k in ("a", "b")
        if getattr(s, k) is not None
    }
    experiment.task.configure(factors, cfg.rank, cfg.seed)
    optimizer = experiment.task.optimizer()
    scaler = experiment.task.scaler()
    if experiment.opt_state is not None:
        optimizer.load_state_dict(experiment.opt_state)
        scaler.load_state_dict(experiment.scaler_state)
    rows = [r for part in experiment.train for r in part]
    start_step = (experiment.round - 1) * experiment.central_steps // cfg.rounds
    steps = experiment.round * experiment.central_steps // cfg.rounds - start_step
    started = time.perf_counter()
    loss, tokens = None, 0
    experiment.task.begin_progress(f"{experiment.label} client=pooled", steps, start_step)
    if steps:
        loss, tokens = experiment.task.train(
            rows, steps, cfg.seed, optimizer=optimizer, start=start_step, scaler=scaler
        )
    elapsed = time.perf_counter() - started
    experiment.opt_state, experiment.scaler_state = optimizer.state_dict(), scaler.state_dict()
    val = experiment.task.validation([r for part in experiment.val for r in part])
    factors = experiment.task.factors()
    for n, s in experiment.layers.items():
        s.a, s.b = factors[n + ".a"], factors[n + ".b"]
        s.delta = s.b @ s.a
    return [
        {
            **experiment.metadata(),
            "client_id": None,
            "task_name": "pooled",
            "local_epochs": None,
            "examples": len(rows),
            "lora_rank": cfg.rank,
            "trainable_parameters": experiment.count(),
            "train_loss": loss,
            "validation_loss": val,
            "training_time": elapsed,
            "tokens": tokens,
            "steps": steps,
            "uplink_bytes": 0,
            "downlink_bytes": 0,
        }
    ], 0.0
