import csv
import importlib.util
import json
import statistics
import tempfile
import unittest
from pathlib import Path

from fedlora_lab.flan.data import TASKS
from fedlora_lab.report import client_scores, export


def make_fixture(root, dataset, method, seed):
    folder = root / f"{dataset}-{method}-{seed}"
    folder.mkdir()
    cfg = dict(dataset=dataset, algorithm=method, seed=seed, rounds=2, smoke=False)
    (folder / "config.json").write_text(json.dumps(cfg))
    for number in (1, 2):
        matrix = [[(4 * i + j + number + seed) / 100 for j in range(8)] for i in range(8)]
        if method == "fedit":
            matrix = [matrix[0]] * 8
        diagonal = [row[i] for i, row in enumerate(matrix)]
        result = dict(cfg, round=number, P=statistics.mean(diagonal), TTP=None, cross_client_matrix=None)
        if method == "local":
            result["clients"] = [dict(model_client=i, client_id=i, task_name=task, rouge1=diagonal[i])
                                 for i, task in reversed(list(enumerate(TASKS[dataset])))]
        else:
            result.update(cross_client_matrix=matrix, TTP=statistics.mean(map(statistics.mean, matrix)))
        destination = folder / f"round-{number:03d}"
        destination.mkdir()
        (destination / "evaluation.json").write_text(json.dumps(result))


class FinalReportTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Install the plots extra")
    def test_selected_tables_and_paired_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in (1, 2):
                for method in ("fedalt", "fedit", "local"):
                    make_fixture(root, "dataset1", method, seed)
                make_fixture(root, "dataset2", "local", seed)
            files = export(root)
            for ds in TASKS:
                for name in (f"table_{ds}.png", f"convergence_{ds}.png"):
                    self.assertIn(root / name, files)
                    self.assertTrue((root / name).read_bytes().startswith(b"\x89PNG"))
            with (root / "table_dataset1.csv").open() as f:
                rows = {(row["metric"], row["method"]): row for row in csv.DictReader(f)}
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows["P", "local"]["snli"], "8.50")
            self.assertEqual(rows["TTP", "fedalt"]["snli"], "11.00")  # client 1 row mean
            self.assertEqual(rows["TTP", "fedalt"]["Average"], "21.00")
            self.assertEqual(len({rows["TTP", "fedit"][k] for k in TASKS["dataset1"]}), 1)
            with (root / "table_dataset2.csv").open() as f:
                row, = csv.DictReader(f)
                self.assertEqual((row["metric"], row["method"], row["hellaswag"]), ("P", "local", "8.50"))

    def test_reject_inconsistent_recorded_average(self):
        result = dict(algorithm="fedalt", cross_client_matrix=[[0.] * 8 for _ in range(8)],
                      P=0., TTP=0.1)
        with self.assertRaisesRegex(ValueError, "TTP"):
            client_scores(result, "dataset1")
