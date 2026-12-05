"""Cross-check persistent Ray CPU actors against the serial Flower path on real messages."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ray
import torch

from fedlora_lab.aggregation import METHODS
from fedlora_lab.flan.runner import Experiment, run
from test_flan_integration import tiny_config


def final_state(folder):
    return torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)


class ParallelTrainingTest(unittest.TestCase):
    def test_two_rounds_all_methods_and_queued_client(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as stdout:
            cfg = tiny_config(Path(tmp))
            # A third client exercises actor reuse. Nonuniform ranks also exercise wire rescaling.
            cfg.update(clients=3, worker_cpus=1, validation_ratio=.25, flex_ranks=[2, 3, 4],
                       qr_ranks=[2, 3, 4], micro_batch=2, accumulation=2)
            roots = []
            for count in (1, 2):
                out = Path(tmp) / str(count)
                roots.append(out)
                cfg.update(parallel_clients=count, parallel_eval_clients=count,
                           eval_batch_size=1 if count == 1 else 3, output=str(out))
                run(SimpleNamespace(**cfg), METHODS, None, None)
                self.assertFalse(ray.is_initialized())
            self.assertIn("running=[0, 1] queued=[2]", stdout.getvalue())
            for method in METHODS:
                with self.subTest(method=method):
                    serial, parallel = [next(root.glob(method + "-*")) for root in roots]
                    self.assertEqual((serial / "budget.json").read_bytes(),
                                     (parallel / "budget.json").read_bytes())
                    pids = set()
                    for number in (1, 2):
                        a, b = [r / f"round-{number:03d}" for r in (serial, parallel)]
                        ref, actual = final_state(a), final_state(b)
                        for field in ("layers", "private", "peers", "client_base", "optimizer", "scaler",
                                      "client_version"):
                            torch.testing.assert_close(actual[field], ref[field])
                        self.assertEqual(actual["qr_fingerprints"], ref["qr_fingerprints"])
                        metrics, expected = [json.loads((d / "round.json").read_text()) for d in (b, a)]
                        for field in ("P", "TTP", "mean_rouge1", "global_numerical_rank"):
                            self.assertEqual(metrics[field], expected[field])
                        evals = [json.loads((d / "evaluation.json").read_text()) for d in (a, b)]
                        self.assertEqual(evals[0]["cross_client_matrix"], evals[1]["cross_client_matrix"])
                        predictions = [[{k: v for k, v in json.loads(line).items() if k != "experiment_id"}
                                        for line in (d / "predictions.jsonl").read_text().splitlines()]
                                       for d in (a, b)]
                        self.assertEqual(*predictions)
                        logs = metrics["training"]
                        for row, wanted in zip(logs, expected["training"], strict=True):
                            for field in ("steps", "tokens", "examples", "trainable_parameters",
                                          "uplink_bytes", "downlink_bytes", "client_id"):
                                self.assertEqual(row[field], wanted[field])
                            for field in ("train_loss", "validation_loss"):
                                self.assertAlmostEqual(row[field], wanted[field], places=6)
                        if method != "centralized":
                            self.assertEqual([r["client_id"] for r in logs], [0, 1, 2])
                            workers = {r["worker_pid"] for r in logs}
                            self.assertNotIn(os.getpid(), workers)
                            self.assertEqual(len(workers), 2)
                            if pids:
                                self.assertEqual(pids, workers)
                            pids = workers
                        self.assertGreater(metrics["training_wall_seconds"], 0)
                        self.assertAlmostEqual(metrics["client_training_seconds_sum"],
                                               sum(r["training_time"] for r in logs))
            folder = next(roots[1].glob("fedalt-*"))
            final = folder / "round-002"
            original = folder / "uninterrupted"
            final.rename(original)
            checkpoint = folder / "round-001/checkpoint.pt"
            run(SimpleNamespace(**cfg), ["fedalt"], checkpoint, None)
            for field in ("layers", "private", "peers"):
                torch.testing.assert_close(final_state(final)[field], final_state(original)[field])
            self.assertEqual((final / "predictions.jsonl").read_bytes(),
                             (original / "predictions.jsonl").read_bytes())
            state = torch.load(checkpoint, weights_only=True)
            state["signature"] = "invalid"
            torch.save(state, checkpoint)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                run(SimpleNamespace(**cfg), ["fedalt"], None, checkpoint)

    def test_worker_failure_does_not_commit_and_releases_ray(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = tiny_config(Path(tmp))
            cfg.update(clients=3, worker_cpus=1, parallel_clients=2)
            init = Experiment.__init__

            def invalid_tokens(exp, *args):
                init(exp, *args)
                exp.train[2][0][0][0] = 9999

            with patch.object(Experiment, "__init__", invalid_tokens):
                with self.assertRaisesRegex(RuntimeError, r"client 2 failed:.*") as error:
                    run(SimpleNamespace(**cfg), ["fedit"], None, None)
            self.assertIn("index", str(error.exception).lower())
            self.assertFalse(list(Path(cfg["output"]).glob("*/round-*")))
            self.assertFalse(ray.is_initialized())


if __name__ == "__main__":
    unittest.main()
