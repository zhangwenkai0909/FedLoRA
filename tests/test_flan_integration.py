"""Offline end-to-end regression using prepared official splits and a tiny random Llama."""

import io
import json
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from fedlora_lab.aggregation import METHODS
from fedlora_lab.flan.data import validate
from fedlora_lab.flan.evaluation import evaluate
from fedlora_lab.flan.model import Task
from fedlora_lab.flan.runner import run

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/flan"


@unittest.skipUnless((DATA / "dataset1/manifest.json").is_file(), "prepare Dataset 1 in data/flan")
class IntegrationTest(unittest.TestCase):
    def test_nine_methods_resume_and_personal_matrix(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            tmp = Path(tmp)
            path = tmp / "model"
            words = ["<unk>", "<s>", "</s>", "yes", "no", "the", "it", "is", "a", "?", ":", "#"]
            tok = Tokenizer(
                models.WordLevel({w: i for i, w in enumerate(words)}, unk_token=words[0])
            )
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            tok.post_processor = processors.TemplateProcessing(
                single="<s> $A", special_tokens=[("<s>", 1)]
            )
            PreTrainedTokenizerFast(
                tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>"
            ).save_pretrained(path)
            torch.manual_seed(18)
            LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=len(words),
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    max_position_embeddings=128,
                    bos_token_id=1,
                    eos_token_id=2,
                )
            ).save_pretrained(path)
            settings = tomllib.loads((ROOT / "configs/flan.toml").read_text())
            cfg = {**settings["experiment"], **settings["smoke"]}
            cfg.update(
                smoke=True,
                device="cpu",
                precision="fp32",
                model_path=str(path),
                model_name="test-fixture",
                data_root=str(DATA),
                output=str(tmp / "results"),
                rounds=2,
                max_length=32,
                generation_tokens=2,
                beams=2,
                auto_length=False,
                flex_ranks=[],
                budget="compute_matched",
            )
            run(SimpleNamespace(**cfg), METHODS, None, None)
            for folder in (tmp / "results").iterdir():
                method = json.loads((folder / "config.json").read_text())["algorithm"]
                final = folder / "round-002"
                scores = json.loads((final / "evaluation.json").read_text())
                matrix = scores["cross_client_matrix"]
                if method == "local":
                    self.assertIsNone(matrix)
                    self.assertIsNone(scores["TTP"])
                    self.assertEqual(scores["evaluation"], "local")
                    records = scores["clients"]
                    self.assertEqual([(r["model_client"], r["client_id"]) for r in records],
                                     [(0, 0), (1, 1)])
                    self.assertAlmostEqual(scores["P"], sum(r["rouge1"] for r in records) / 2)
                    logs = json.loads((final / "round.json").read_text())["training"]
                    self.assertTrue(all(r["uplink_bytes"] == r["downlink_bytes"] == 0 for r in logs))
                else:
                    self.assertAlmostEqual(scores["P"], sum(row[i] for i, row in enumerate(matrix)) / 2)
                    self.assertAlmostEqual(scores["TTP"], sum(map(sum, matrix)) / 4)
                    if method in ("fedalt", "feddpa", "fedlora_qr"):
                        self.assertEqual(scores["evaluation"], "personalized")
                    else:
                        self.assertEqual(matrix[0], matrix[1])
                original = folder / "uninterrupted"
                final.rename(original)
                run(SimpleNamespace(**cfg), [method], folder / "round-001/checkpoint.pt", None)
                for filename in ["predictions.jsonl", "evaluation.json"]:
                    self.assertEqual(
                        (final / filename).read_bytes(), (original / filename).read_bytes()
                    )
                state = torch.load(final / "checkpoint.pt", weights_only=True)
                expected = torch.load(original / "checkpoint.pt", weights_only=True)
                if method in ("fedalt", "feddpa", "local", "fedlora_qr"):
                    self.assertEqual(set(state["private"]), {0, 1})
                    torch.testing.assert_close(state["private"], expected["private"], atol=0, rtol=0)
                    torch.testing.assert_close(state["peers"], expected["peers"], atol=0, rtol=0)
                if method == "fedlora_qr":
                    self.assertEqual(len(state["qr_fingerprints"]), 2)
                    logs = json.loads((final / "round.json").read_text())["training"]
                    for i, client_log in enumerate(logs):
                        self.assertGreater(client_log["downlink_bytes"], client_log["uplink_bytes"])
                        self.assertGreater(client_log["uplink_bytes"], 0)
                        for layer in state["qr_fingerprints"]:
                            self.assertIn(layer + ".p", state["private"][i])
                            own = client_log["mean_self_weight_by_layer"][layer]
                            self.assertTrue(0.5 <= own <= 1)
                if method == "fedalt":
                    torch.testing.assert_close(state["peers"][0], state["private"][1]["local"])
                    self.assertTrue(state["private"][0]["routers"])
                for name, triple in state["layers"].items():
                    for actual, wanted in zip(triple, expected["layers"][name], strict=True):
                        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
                run(SimpleNamespace(**cfg), [method], None, final / "checkpoint.pt")
                prediction = next(folder.glob("eval-*/predictions.jsonl"))
                self.assertEqual(
                    prediction.read_bytes(), (final / "predictions.jsonl").read_bytes()
                )
            task = Task(SimpleNamespace(**cfg))
            splits = [[d["test"][0]] for d in validate(DATA / "dataset1", "dataset1")]
            result = evaluate(
                task,
                splits,
                tmp / "matrix",
                {},
                activate=lambda i: task.configure({}, 2, 42 + i),
                local_scores=[1.0] * 8,
            )
            self.assertEqual([len(row) for row in result["cross_client_matrix"]], [8] * 8)
            self.assertEqual(result["evaluation"], "personalized")
            self.assertEqual(len(result["gains"]), 8)
