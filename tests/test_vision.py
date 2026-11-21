import unittest

import numpy as np
import torch

from fedlora_lab.hierarchy import (
    cluster,
    decompose,
    distance,
    relative_change,
    stack,
    subspace,
)
from fedlora_lab.vision_data import partition_indices


class VisionTest(unittest.TestCase):
    def test_shared_class_support_and_disjoint_splits(self):
        priors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1.0]])
        for copies in (12, 4):
            labels = np.repeat(np.arange(3), copies)
            parts = partition_indices(
                labels,
                ["all"] * len(labels),
                ["all"] * 4,
                priors,
                np.random.default_rng(3),
            )
            self.assertEqual(sorted(i for part in parts for i in part), list(range(len(labels))))
            for i, ids in enumerate(parts):
                self.assertEqual(set(labels[ids]), {min(i, 2)})

    def test_hilora_product_compression_and_basis(self):
        gen = torch.Generator().manual_seed(23)
        states = [
            {
                "q.b": torch.randn(9, 2, generator=gen),
                "q.a": torch.randn(2, 8, generator=gen),
            }
            for _ in range(2)
        ]
        dense = sum(w * (s["q.b"] @ s["q.a"]) for w, s in zip([0.25, 0.75], states))
        comp = decompose(stack(states, [0.25, 0.75]), 2, True)
        torch.testing.assert_close(comp["q.b"].T @ comp["q.b"], torch.eye(2))
        error = (dense - comp["q.b"] @ comp["q.a"]).norm()
        torch.testing.assert_close(error, torch.linalg.svdvals(dense)[2:].norm())
        self.assertLess(relative_change(comp, comp), 1e-6)

    def test_clusters_use_subspaces(self):
        basis = torch.eye(4)
        ema = {i: {"q.b": basis[:, :2] if i < 3 else basis[:, 2:]} for i in range(6)}
        ema[1] = {"q.b": ema[0]["q.b"].flip([1])}
        self.assertAlmostEqual(distance(subspace(ema[0]), subspace(ema[1])), 0)
        labels = cluster(ema, 2, 2, 42)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[3], labels[5])
        self.assertNotEqual(labels[0], labels[3])
