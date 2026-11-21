import unittest

import torch

from fedlora_lab.aggregation import LayerState, initialize


class AggregationTest(unittest.TestCase):
    def setUp(self):
        self.shape = (6, 5)
        self.state = LayerState(self.shape, 7, torch.zeros(self.shape))
        self.weights = [0.25, 0.75]
        self.generator = torch.Generator().manual_seed(18)

    def updates(self, ranks):
        return [{"a": torch.randn(r, 5, generator=self.generator),
                 "b": torch.randn(6, r, generator=self.generator)} for r in ranks]

    def average_products(self, updates):
        return sum(w * (u["b"] @ u["a"]) for w, u in zip(self.weights, updates))

    def test_fedit(self):
        x, y = self.updates([3, 3])
        self.state.aggregate("fedit", [x, y], self.weights)
        expected = ((x["b"] + 3*y["b"]) / 4) @ ((x["a"] + 3*y["a"]) / 4)
        torch.testing.assert_close(self.state.delta, expected)

    def test_ffa_shared_a_and_only_b_on_wire(self):
        updates = [{"b": u["b"]} for u in self.updates([3, 3])]
        a, _ = initialize(self.shape, 3, self.state.seed)
        self.state.aggregate("ffalora", updates, self.weights)
        self.assertEqual(set(self.state.dispatch("ffalora", 3)), {"b"})
        expected = sum(w * u["b"] @ a for w, u in zip(self.weights, updates))
        torch.testing.assert_close(self.state.delta, expected)

    def test_flex_best_rank_approximation(self):
        updates = self.updates([1, 3])
        expected = self.average_products(updates)
        self.state.aggregate("flexlora", updates, self.weights)
        torch.testing.assert_close(self.state.delta, expected)
        for r in (1, 3):
            payload = self.state.dispatch("flexlora", r)
            self.assertEqual(payload["a"].shape, (r, 5))
            residual = torch.linalg.norm(expected - payload["b"] @ payload["a"])
            torch.testing.assert_close(residual, torch.linalg.norm(torch.linalg.svdvals(expected)[r:]),
                                       atol=1e-5, rtol=1e-5)

    def test_flora_adds_each_round_once(self):
        expected = torch.zeros(self.shape)
        for _ in range(3):
            updates = self.updates([1, 3])
            step = self.average_products(updates)
            expected += step
            self.state.aggregate("flora", updates, self.weights)
            payload = self.state.dispatch("flora", 1)
            torch.testing.assert_close(payload["stack_b"] @ payload["stack_a"], step)
            torch.testing.assert_close(self.state.delta, expected)


if __name__ == "__main__":
    unittest.main()
