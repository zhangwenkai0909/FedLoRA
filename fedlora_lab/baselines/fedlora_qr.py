"""FedLoRA v2.1, exact plaintext direction-level aggregation in a fixed QR basis."""

import hashlib
import json
import time
from pathlib import Path

import torch
from flwr.app import ArrayRecord, Message, MetricRecord, RecordDict
from safetensors import safe_open


def public_basis(weight):
    """Full output-space basis with a canonical QR diagonal sign convention."""
    q, r = torch.linalg.qr(weight.detach().to(device="cpu", dtype=torch.float32),
                           mode="complete")
    diagonal = r.diagonal()
    signs = torch.ones(q.shape[1])
    signs[:len(diagonal)] = torch.where(diagonal < 0, -1.0, 1.0)
    return (q * signs).contiguous()


def build_bases(task):
    # Read the original pretrained weights, including when the runtime base is quantized.
    root = Path(task.cfg.model_path)
    index = root / "model.safetensors.index.json"
    shards = json.loads(index.read_text())["weight_map"] if index.exists() else {}
    bases, fingerprints = {}, {}
    for name, layer in task.layers.items():
        key = name + ".weight"
        path = root / shards.get(key, "model.safetensors")
        if path.exists():
            with safe_open(path, framework="pt", device="cpu") as file:
                weight = file.get_tensor(key)
        else:
            if task.cfg.quantization != "none":
                raise ValueError("QR with a quantized base requires original safetensors weights")
            weight = layer.base.weight
        q = public_basis(weight)
        fingerprints[name] = hashlib.sha256(q.numpy()).hexdigest()
        bases[name] = q
    return bases, fingerprints


def direction_weights(ps, adapters, sample_weights, eta, epsilon):
    """Return [recipient, contributor, QR row], without materializing P @ A."""
    count = len(ps)
    energy = []
    for p, a in zip(ps, adapters, strict=True):
        gram = a @ a.T
        energy.append(((p @ gram) * p).sum(1).clamp_min(0))
    weights = ps[0].new_zeros(count, count, ps[0].shape[0])
    for i in range(count):
        for h in range(i):
            gram = adapters[i] @ adapters[h].T
            inner = ((ps[i] @ gram) * ps[h]).sum(1)
            gamma = (2 * inner.clamp_min(0) / (energy[i] + energy[h] + epsilon)).clamp_max(1)
            weights[i, h] = eta * sample_weights[h] * gamma
            weights[h, i] = eta * sample_weights[i] * gamma
    for i in range(count):
        weights[i, i] = 1 - weights[i].sum(0)
    return weights


def balanced_factors(left, right_q, right_r, rank=None):
    """SVD of left @ (right_q @ right_r).T using an equivalent small core."""
    left_q, left_r = torch.linalg.qr(left, mode="reduced")
    u, s, vh = torch.linalg.svd(left_r @ right_r.T, full_matrices=False)
    scale = s[:rank].sqrt()
    p = (left_q @ u[:, :rank]) * scale
    a = scale[:, None] * (vh[:rank] @ right_q.T)
    return p.contiguous(), a.contiguous()


def aggregate_layer(ps, adapters, sample_weights, eta, epsilon):
    # FP64 accumulator for the small Gram/SVD problems; wire and trainable factors are FP32.
    ps = [p.double() for p in ps]
    adapters = [a.double() for a in adapters]
    weights = direction_weights(ps, adapters, sample_weights, eta, epsilon)
    right_q, right_r = torch.linalg.qr(torch.cat(adapters).T, mode="reduced")
    outputs = []
    for incoming in weights:
        # Multiplying rows of P by their own weights is essential: there is no scalar FedAvg.
        left = torch.cat([w[:, None] * p for w, p in zip(incoming, ps, strict=True)], dim=1)
        l, r = balanced_factors(left, right_q, right_r)
        outputs.append((l.float(), r.float()))
    own_share = [weights[i, i].mean().item() for i in range(len(ps))]
    return outputs, own_share


def configure(exp, i, *, inference=False):
    exp.task.configure(exp.private.get(i, {}), exp.ranks[i], exp.cfg.seed,
                       qr_bases=exp.qr_bases, inference=inference)


def install(exp, msg, ctx):
    """Client receives *all* components and applies its own rank budget."""
    i = ctx.node_config["id"]
    full = msg.content["arrays"].to_torch_state_dict()
    started = time.perf_counter()
    state = {}
    for n in exp.task.layers:
        right_q, right_r = torch.linalg.qr(full[n + ".right"].double().T, mode="reduced")
        p, a = balanced_factors(full[n + ".left"].double(), right_q, right_r, exp.ranks[i])
        state[n + ".p"], state[n + ".a"] = p.float(), a.float()
    exp.private[i] = state
    metrics = MetricRecord({"client_svd_seconds": time.perf_counter() - started})
    return Message(RecordDict({"metrics": metrics}), reply_to=msg)


def aggregate_and_deliver(exp, updates, sample_weights, logs):
    payloads = [{} for _ in updates]
    for n in exp.layers:
        factors, own_share = aggregate_layer(
            [u[n + ".p"] for u in updates], [u[n + ".a"] for u in updates],
            sample_weights, exp.cfg.qr_eta, exp.cfg.qr_epsilon,
        )
        for i, (out, (l, r)) in enumerate(zip(payloads, factors, strict=True)):
            logs[i].setdefault("mean_self_weight_by_layer", {})[n] = own_share[i]
            out[n + ".left"], out[n + ".right"] = l, r
    messages = []
    for i, payload in enumerate(payloads):
        arrays = ArrayRecord(payload)
        logs[i]["downlink_bytes"] += arrays.count_bytes()
        messages.append(Message(RecordDict({"arrays": arrays}), dst_node_id=i + 1,
                                message_type="train.install", group_id=str(exp.round)))
    replies = exp.grid.send_and_receive(messages, {}, None, exp.label + " install")
    for i, (reply, state) in enumerate(replies):
        exp.private[i] = state
        logs[i].update(reply.content["metrics"])
