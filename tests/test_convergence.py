import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fedlora_lab.aggregation import METHODS
from fedlora_lab.convergence import load_history, plot_convergence


class ConvergenceTest(unittest.TestCase):
    def make_runs(self, root):
        for dataset in ("dataset1", "dataset2"):
            for method in METHODS:
                for seed in (1, 2):
                    run = root / f"{dataset}-{method}-{seed}"
                    run.mkdir()
                    meta = {"algorithm": method, "seed": seed, "dataset": dataset}
                    (run / "config.json").write_text(json.dumps(dict(meta, smoke=False, rounds=3)))
                    for n in range(1, 4):
                        folder = run / f"round-{n:03d}"
                        folder.mkdir()
                        p = (n + seed) / 10
                        ttp = p / 2 if method in ("feddpa", "fedalt") else p
                        if method == "local":
                            ttp = None
                        (folder / "evaluation.json").write_text(json.dumps(dict(meta, round=n, P=p, TTP=ttp)))

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Install the plots extra")
    def test_data_and_rendered_figures(self):
        from matplotlib.figure import Figure

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_runs(root)
            figures = []
            savefig = Figure.savefig

            def save(fig, *args, **kwargs):
                figures.append(fig)
                return savefig(fig, *args, **kwargs)

            with patch.object(Figure, "savefig", save):
                files = plot_convergence(root)
            self.assertEqual([p.name for p in files], ["convergence_P.png", "convergence_TTP.png"])
            for p in files:
                self.assertEqual(p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            for fig, count, factor in zip(figures, [9, 8], [1, .5]):
                self.assertEqual(len(fig.axes), 2)
                for ax in fig.axes:
                    self.assertEqual(len(ax.lines), count)
                    self.assertEqual(len(ax.collections), count)
                    self.assertEqual(list(ax.lines[0].get_xdata()), [1, 2, 3])
                    fedalt = next(line for line in ax.lines if line.get_label() == "FedALT")
                    for y, expected in zip(fedalt.get_ydata(), [25, 35, 45]):
                        self.assertAlmostEqual(y, expected * factor)

    def test_invalid_or_missing_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_runs(root)
            p = root / "dataset1-fedit-1/round-002/evaluation.json"
            result = json.loads(p.read_text())
            p.write_text(json.dumps(dict(result, round=1)))
            with self.assertRaisesRegex(ValueError, "mismatched round"):
                load_history(root)
            p.unlink()
            with self.assertRaises(FileNotFoundError):
                load_history(root)
