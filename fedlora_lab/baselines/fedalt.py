"""FedALT: persistent private LoRA + router and a frozen leave-one-out peer."""

import torch


def other_clients(updates):
    return [
        {k: torch.stack([u[k] for j, u in enumerate(updates) if j != i]).mean(0)
         for k in updates[i]}
        for i in range(len(updates))
    ]


def activate(exp, i, peer):
    private = exp.private.get(i, {})
    exp.task.configure_pair(private.get("local", {}), peer, exp.cfg.seed,
                            routers=private.get("routers", {}))


def train(exp, i, peer, steps, seed):
    activate(exp, i, peer)
    loss, tokens = exp.task.train(exp.train[i], steps, seed)
    local = exp.task.factors()
    exp.private[i] = {
        "local": local,
        "routers": {n: layer.router.detach().cpu().clone() for n, layer in exp.task.layers.items()},
    }
    return local, loss, tokens
