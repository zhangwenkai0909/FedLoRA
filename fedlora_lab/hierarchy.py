"""Product-space aggregation and HiLoRA equations 7–9."""

import numpy as np
import torch
from sklearn.cluster import KMeans


def weighted_mean(states, weights):
    return {
        k: sum(w * s[k] for w, s in zip(weights, states, strict=True))
        for k in states[0]
    }


def stack(states, weights):
    return {
        k: (
            torch.cat([s[k] for s in states], dim=0)
            if k.endswith(".a")
            else torch.cat(
                [w * s[k] for w, s in zip(weights, states, strict=True)], dim=1
            )
        )
        for k in states[0]
    }


def decompose(stacked, rank, orthogonal_b):
    # Thin QR keeps the SVD in the concatenated rank space when that is smaller.
    result = {}
    for k, a in stacked.items():
        if not k.endswith(".a"):
            continue
        kb = k[:-1] + "b"
        q, r = torch.linalg.qr(stacked[kb])
        v, t = torch.linalg.qr(a.T)
        u, s, vh = torch.linalg.svd(r @ t.T, full_matrices=False)
        b, a = q @ u[:, :rank], vh[:rank] @ v.T
        if orthogonal_b:
            a = s[:rank, None] * a
        else:
            b = b * s[:rank]
        result[k], result[kb] = a.contiguous(), b.contiguous()
    return result


def update_ema(old, state):
    out = {}
    for k, b in state.items():
        if k.endswith(".b"):
            unit = b / b.norm().clamp_min(1e-12)
            value = 0.9 * old[k] + 0.1 * unit if k in old else unit
            out[k] = value / value.norm().clamp_min(1e-12)
    return out


def subspace(state):
    return {
        k: torch.linalg.svd(v, full_matrices=False).U
        for k, v in state.items()
        if k.endswith(".b")
    }


def distance(a, b):
    return max(
        0.0,
        1
        - sum((u.T @ b[k]).square().sum().item() / u.shape[1] for k, u in a.items())
        / len(a),
    )


def cluster(ema, kmin, kmax, seed):
    clients = sorted(ema)
    spaces = [subspace(ema[i]) for i in clients]
    n = len(clients)
    d = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            d[i, j] = d[j, i] = distance(spaces[i], spaces[j])
    scale = max(np.median(d[np.triu_indices(n, 1)]), 1e-8)
    affinity = np.exp(-0.5 * (d / scale) ** 2)
    degree = np.sqrt(affinity.sum(axis=1))
    vals, vecs = np.linalg.eigh(np.eye(n) - affinity / np.outer(degree, degree))
    options = range(min(kmin, n - 1), min(kmax, n - 1) + 1)
    k = max(options, key=lambda size: vals[size] - vals[size - 1])
    embedding = vecs[:, :k]
    embedding /= np.linalg.norm(embedding, axis=1, keepdims=True).clip(1e-12)
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(embedding)
    return {i: int(label) for i, label in zip(clients, labels, strict=True)}


def relative_change(previous, current):
    # Evaluate ||BA - B'A'|| without allocating a dense projection per client.
    change = norm = 0.0
    for k, a in current.items():
        if k.endswith(".a"):
            kb = k[:-1] + "b"
            b, old_b, old_a = (
                current[kb].double(),
                previous[kb].double(),
                previous[k].double(),
            )
            old_norm = ((old_b.T @ old_b) * (old_a @ old_a.T)).sum().item()
            new_norm = ((b.T @ b) * (a.double() @ a.double().T)).sum().item()
            cross = ((b.T @ old_b) * (a.double() @ old_a.T)).sum().item()
            norm += old_norm
            change += max(0.0, new_norm + old_norm - 2 * cross)
    return change**0.5 / (norm**0.5 + 1e-12)
