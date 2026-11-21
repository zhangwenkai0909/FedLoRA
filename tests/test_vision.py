import unittest

import numpy as np
import torch

from types import SimpleNamespace

from fedlora_lab.vision.aggregation import decompose, stack
from fedlora_lab.vision.model import VisionTask
from fedlora_lab.vision.data import partition_indices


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

    def test_flexlora_product_compression(self):
        gen = torch.Generator().manual_seed(23)
        states = [
            {
                "q.b": torch.randn(9, 2, generator=gen),
                "q.a": torch.randn(2, 8, generator=gen),
            }
            for _ in range(2)
        ]
        dense = sum(w * (s["q.b"] @ s["q.a"]) for w, s in zip([0.25, 0.75], states))
        comp = decompose(stack(states, [0.25, 0.75]), 2)
        error = (dense - comp["q.b"] @ comp["q.a"]).norm()
        torch.testing.assert_close(error, torch.linalg.svdvals(dense)[2:].norm())

    def test_pooled_loader_uses_every_client_train_split(self):
        data = SimpleNamespace(
            train=list(range(8)),
            partitions=[
                {"train": [0, 1, 2], "val": [3]},
                {"train": [4, 5, 6], "val": [7]},
            ],
            seen=[0], unseen=[1],
        )
        cfg = SimpleNamespace(smoke=True, device="cpu", batch=2, rank=2, workers=0)
        data.classes = ["a", "b"]
        task = VisionTask(cfg, data)
        examples = torch.cat(list(task.loader(None, "train", 42))).tolist()
        self.assertEqual(sorted(examples), [0, 1, 2, 4, 5, 6])
