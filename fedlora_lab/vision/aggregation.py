"""Factor aggregation for the vision baselines."""

import torch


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


def decompose(stacked, rank):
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
        b = b * s[:rank]
        result[k], result[kb] = a.contiguous(), b.contiguous()
    return result
