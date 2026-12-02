import unittest

import torch

from fedlora_lab.baselines.fedlora_qr import (
    aggregate_layer, balanced_factors, direction_weights, public_basis,
)
from fedlora_lab.flan.model import Projection


class PlaintextQRTest(unittest.TestCase):
    def test_public_basis_and_forward_gradients(self):
        rng = torch.Generator().manual_seed(120)
        for d, k in [(6, 6), (4, 9), (8, 5)]:
            w = torch.randn(d, k, generator=rng)
            q = public_basis(w)
            torch.testing.assert_close(q.T @ q, torch.eye(d), atol=1e-5, rtol=1e-5)
            layer = Projection(torch.nn.Linear(k, d, bias=False).requires_grad_(False))
            layer.base.weight.data.copy_(w)
            layer.qr_basis = q
            layer.p = torch.nn.Parameter(torch.randn(d, 2, generator=rng))
            layer.a = torch.nn.Parameter(torch.randn(2, k, generator=rng))
            layer.dropout, layer.scale = 0., 2.
            x = torch.randn(7, k, generator=rng)
            actual = layer(x)
            expected = x @ (w + 2 * q @ layer.p @ layer.a).T
            torch.testing.assert_close(actual, expected)
            parameters = (layer.p, layer.a)
            for g, ref in zip(torch.autograd.grad(actual.sum(), parameters),
                              torch.autograd.grad(expected.sum(), parameters)):
                torch.testing.assert_close(g, ref)
            self.assertFalse(q.requires_grad)

    def test_gram_weights_server_and_client_svd_against_dense_oracle(self):
        rng = torch.Generator().manual_seed(321)
        ranks, fractions, eta, eps = [2, 3, 1], [.2, .3, .5], .8, 1e-12
        ps = [torch.randn(11, r, generator=rng, dtype=torch.float64) for r in ranks]
        adapters = [torch.randn(r, 13, generator=rng, dtype=torch.float64) for r in ranks]
        cs = [p @ a for p, a in zip(ps, adapters)]
        weights = direction_weights(ps, adapters, fractions, eta, eps)
        full, _ = aggregate_layer(ps, adapters, fractions, eta, eps)
        for i, (left, right) in enumerate(full):
            oracle = cs[i].clone()
            for h, ch in enumerate(cs):
                if h != i:
                    inner = (cs[i] * ch).sum(1)
                    energy_sum = (cs[i].square() + ch.square()).sum(1)
                    w = eta * fractions[h] * 2 * inner.relu() / (energy_sum + eps)
                    torch.testing.assert_close(weights[i, h], w)
                    oracle += w[:, None] * (ch - cs[i])
            torch.testing.assert_close(weights[i].sum(0), torch.ones_like(weights[i, i]))
            torch.testing.assert_close(left.double() @ right.double(), oracle, atol=2e-6, rtol=1e-6)
            # All server components cross the wire, including ones beyond this client's rank.
            self.assertEqual(left.shape[1], sum(ranks))
            rq, rr = torch.linalg.qr(right.double().T)
            p, a = balanced_factors(left.double(), rq, rr, ranks[i])
            u, s, vh = torch.linalg.svd(oracle, full_matrices=False)
            best = (u[:, :ranks[i]] * s[:ranks[i]]) @ vh[:ranks[i]]
            torch.testing.assert_close(p @ a, best, atol=4e-6, rtol=2e-5)

    def test_zero_opposite_and_identical_directions(self):
        p = torch.tensor([[0.], [1.], [1.]], dtype=torch.float64)
        other = torch.tensor([[1.], [-1.], [1.]], dtype=torch.float64)
        a = torch.ones(1, 2, dtype=torch.float64)
        w = direction_weights([p, other], [a, a], [.25, .75], 1., 1e-12)
        torch.testing.assert_close(w[0, 1], torch.tensor([0., 0., .75], dtype=w.dtype))
        w = direction_weights([p, other], [a, a], [.25, .75], 0., 1e-12)
        torch.testing.assert_close(w[0, 0], torch.ones(3, dtype=w.dtype))
