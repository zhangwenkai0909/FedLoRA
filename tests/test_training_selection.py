import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import run_flan


class TrainingSelectionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name) / "pyproject.toml"
        self.write_plan(["dataset2", "dataset1"], ["fedit", "fedlora_qr"])
        self.enterContext(patch.object(run_flan, "PROJECT", self.project))
        self.enterContext(redirect_stdout(io.StringIO()))

    def write_plan(self, datasets, methods):
        self.project.write_text(
            f"[tool.fedlora.training]\ndatasets = {json.dumps(datasets)}\nmethods = {json.dumps(methods)}\n"
        )

    def calls(self, *args):
        with patch("sys.argv", ["run_flan.py", "--output", str(self.project.parent), *args]), patch.object(run_flan, "run") as run:
            run_flan.main()
            return [(cfg.dataset, methods) for (cfg, methods, *_), _ in run.call_args_list]

    def test_project_plan_and_independent_overrides(self):
        subset = ["fedit", "fedlora_qr"]
        self.assertEqual(self.calls(), [("dataset2", subset), ("dataset1", subset)])
        plan, = (self.project.parent / "task-plans").glob("*.json")
        self.assertEqual(json.loads(plan.read_text()), dict(datasets=["dataset2", "dataset1"],
                                                            methods=subset, seed=42))
        self.assertEqual(self.calls("--dataset", "dataset1"), [("dataset1", subset)])
        self.assertEqual(self.calls("--method", "all", "--config", str(run_flan.DEFAULT)),
                         [("dataset1", list(run_flan.METHODS))])
        self.assertEqual(self.calls("--method", "flora", "local"),
                         [(ds, ["flora", "local"]) for ds in ["dataset2", "dataset1"]])

    def test_parallel_options_preserve_client_count(self):
        defaults = run_flan.tomllib.loads(run_flan.DEFAULT.read_text())["experiment"]
        for flags, expected in [([], (8, defaults["parallel_clients"], defaults["worker_cpus"])), (["--parallel-clients", "4"], (8, 4, 2)),
                                (["--smoke", "--parallel-clients", "8", "--worker-cpus", "1"], (2, 8, 1))]:
            with patch("sys.argv", ["run_flan.py", "--output", str(self.project.parent), *flags]), patch.object(run_flan, "run") as run:
                run_flan.main()
                cfg = run.call_args.args[0]
                self.assertEqual((cfg.clients, cfg.parallel_clients, cfg.worker_cpus), expected)
        with redirect_stderr(io.StringIO()):
            for flags in (["--parallel-clients", "0"], ["--parallel-clients", "9"], ["--worker-cpus", "0"]):
                with self.assertRaises(SystemExit):
                    self.calls(*flags)

    def test_report_exports_once_for_selected_datasets(self):
        with patch("fedlora_lab.report.export", return_value=[]) as export:
            self.assertEqual(len(self.calls("--report")), 2)
            export.assert_called_once_with(self.project.parent)

    def test_invalid_plan_stops_before_training(self):
        for datasets, methods in [([], ["fedit"]), (["dataset3"], ["fedit"]),
                                  (["dataset1"], ["fedit", "fedit"]), (["dataset1"], "local"),
                                  (["dataset1"], ["all", "fedit"])]:
            self.write_plan(datasets, methods)
            with self.subTest(datasets=datasets, methods=methods), redirect_stderr(io.StringIO()):
                with patch("sys.argv", ["run_flan.py"]), patch.object(run_flan, "run") as run:
                    with self.assertRaises(SystemExit):
                        run_flan.main()
                    run.assert_not_called()

    def test_checkpoint_uses_recorded_pair(self):
        settings = run_flan.tomllib.loads(run_flan.DEFAULT.read_text())["experiment"]
        folder = self.project.parent
        (folder / "config.json").write_text(json.dumps({
            **settings, "algorithm": "local", "dataset": "dataset1", "smoke": False,
            "flex_ranks": [], "auto_length": True,
        }))
        for mode in ["--resume", "--evaluate"]:
            self.assertEqual(self.calls(mode, str(folder / "round-002/checkpoint.pt")),
                             [("dataset1", ["local"])])
