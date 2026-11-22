import unittest
from types import SimpleNamespace

import torch

from fedlora_lab.flan.data import prompt, select_splits
from fedlora_lab.flan.evaluation import rouge1
from fedlora_lab.flan.model import Projection, collate, encode


class Tokenizer:
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        return ([1] if add_special_tokens else []) + [3] * len(text.split())


class FlanTest(unittest.TestCase):
    def test_response_mask_and_padding_eos(self):
        tok = Tokenizer()
        long = {"instruction": "word " * 40, "input": "", "output": "one two"}
        self.assertNotIn("### Input:", prompt(long))
        self.assertIn("### Input:\ncontext", prompt({**long, "input": "context"}))
        seq, labels = encode(tok, long, 8)
        self.assertEqual(labels, [-100] * 5 + [3, 3, 2])
        _, mask, target = collate([(seq, labels), ([1, 3, 2], [-100, 3, 2])], 2, "cpu")
        self.assertEqual(mask[1].tolist(), [1, 1, 1, 0, 0, 0, 0, 0])
        self.assertEqual(target[1].tolist(), [-100, 3, 2, -100, -100, -100, -100, -100])
        _, clipped = encode(tok, {**long, "output": "answer " * 30}, 8)
        self.assertEqual(clipped, [-100] + [3] * 6 + [2])

    def test_private_validation_split(self):
        cfg = SimpleNamespace(clients=2, train_cap=8, test_cap=4, validation_ratio=0.25, seed=42)
        data = [
            {"train": list(range(i, i + 8)), "test": list(range(30 + i, 34 + i))} for i in [0, 10]
        ]
        result = select_splits(data, cfg)
        for src, new in zip(data, result):
            self.assertEqual(len(new["validation"]), 2)
            self.assertEqual(sorted(new["validation"] + new["train"]), src["train"])
            self.assertEqual(new["test"], src["test"])
        self.assertEqual(result, select_splits(data, cfg))

    def test_scaling_and_ffa_freeze(self):
        base = torch.nn.Linear(3, 2, bias=False).requires_grad_(False)
        layer = Projection(base)
        layer.scale, layer.dropout = 2.0, 0.0
        layer.a = torch.nn.Parameter(torch.ones(1, 3), requires_grad=False)
        layer.b = torch.nn.Parameter(torch.ones(2, 1))
        x = torch.ones(1, 3)
        torch.testing.assert_close(layer(x) - base(x), torch.full((1, 2), 6.0))
        layer(x).sum().backward()
        self.assertIsNone(layer.a.grad)
        self.assertIsNotNone(layer.b.grad)

    def test_rouge1_is_multiset_f1(self):
        self.assertAlmostEqual(rouge1("Yes yes!", "YES"), 2 / 3)
        self.assertEqual(rouge1("", "Yes"), 0)
