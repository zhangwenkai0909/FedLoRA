import json
import tempfile
import unittest
from pathlib import Path

import torch

from fedlora_lab.aggregation import METHODS
from fedlora_lab.baselines.fedalt import other_clients
from fedlora_lab.flan.compare import compare
from fedlora_lab.flan.model import Projection


class PersonalizedTest(unittest.TestCase):
    def test_exclude_self_and_mix_per_token(self):
        updates = [{"a": torch.tensor([x])} for x in (1., 3., 9.)]
        self.assertEqual([u["a"].item() for u in other_clients(updates)], [6., 5., 2.])
        layer = Projection(torch.nn.Linear(1, 1, bias=False))
        layer.base.weight.data.zero_()
        layer.a = layer.b = torch.nn.Parameter(torch.ones(1, 1))
        layer.peer_a, layer.peer_b = torch.ones(1, 1), torch.zeros(1, 1)
        layer.router = torch.nn.Parameter(torch.tensor([[-1.], [1.]]))
        layer.scale, layer.dropout = 1., 0.
        x = torch.tensor([[[-1.], [1.]]])
        out = layer(x)
        torch.testing.assert_close(out, x * torch.sigmoid(2 * x))
        out.sum().backward()
        self.assertGreater(layer.router.grad.norm().item(), 0)

    def test_comparison_requires_planned_methods_and_matching_protocols(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plans = root / "task-plans"
            plans.mkdir()
            (plans / "launch.json").write_text(json.dumps(dict(methods=METHODS, datasets=["dataset1"], seed=42)))
            for method in METHODS:
                run = root / method
                final = run / "round-020"
                final.mkdir(parents=True)
                cfg = {"seed": 42, "algorithm": method, "dataset": "dataset1", "rounds": 20,
                       "smoke": False, "lr": 0.0003,
                       "parallel_clients": 1 if method == "centralized" else 4, "worker_cpus": 2}
                (run / "config.json").write_text(json.dumps(cfg))
                (final / "evaluation.json").write_text(json.dumps(dict(cfg, round=20, P=.1 if method == "local" else .3, TTP=None if method == "local" else .2)))
            rows = compare(root)
            self.assertEqual(len(rows), len(METHODS))
            for row in rows:
                self.assertIsNone(row["P_sd"])
                if row["method"] == "local":
                    self.assertIsNone(row["TTP"])
                    self.assertIsNone(row["TTP_minus_centralized"])
                    self.assertEqual(row["P_minus_local"], 0)
                else:
                    self.assertAlmostEqual(row["P_minus_local"], .2)
                    self.assertEqual(row["TTP_minus_centralized"], 0)

            (run / "config.json").write_text(json.dumps(dict(cfg, lr=.02)))
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                compare(root)
            (run / "config.json").unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                compare(root)
