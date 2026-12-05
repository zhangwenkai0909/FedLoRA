import hashlib
import importlib.util
import json
import tempfile
import tomllib
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from fedlora_lab.baselines.feddpa import InstanceMixer
from fedlora_lab.flan.evaluation import summarize_rows
from fedlora_lab.flan.protocol import signature, verify
from fedlora_lab.report import export
from test_report import make_fixture
from profile_evaluation import sweep
import continue_flan


ROOT = Path(__file__).resolve().parents[1]


def source_manifests():
    old = json.loads((Path(__file__).parent / "fixtures/legacy-ray-source.json").read_text())
    pkg = ROOT / "fedlora_lab"
    files = [*pkg.glob("flan/*.py"), *pkg.glob("baselines/*.py"), *(pkg / n for n in
             ("local_grid.py", "aggregation.py", "lora.py"))]
    return old, {str(p.relative_to(pkg)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


class ExecutionTest(unittest.TestCase):
    def test_reviewed_migration_is_narrow(self):
        old_src, new_src = source_manifests()
        old = dict(code_files=old_src, seed=42, beams=4, micro_batch=4, model_files={"model": "abc"},
                   data_manifest="123", runtime={"flower": "1.44.0"})
        new = dict(old, code_files=new_src, eval_batch_size=8, parallel_eval_clients=2,
                   eval_cpu_threads=4, aggregation_cpu_threads=8)
        cp = {"signature": signature(old)}
        self.assertEqual(verify(cp, old, new), old)
        migrated = dict(signature=signature(new), run_config=new, origin_signature=signature(old))
        with self.assertRaisesRegex(ValueError, "original run signature"):
            verify(migrated, dict(old, worker_cpus=17), new)
        for key, value in dict(seed=43, beams=3, micro_batch=8, model_files={}, data_manifest="xyz",
                               runtime={}, code_files={**new_src, "flan/model.py": "changed"}).items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "mismatch"):
                verify(cp, old, dict(new, **{key: value}))
        with self.assertRaisesRegex(ValueError, "signature mismatch"):
            verify(cp, dict(old, seed=1), new)

    def test_missing_or_duplicate_sample_rejected(self):
        splits = [[{"task": "a", "output": "a"}] * 2]
        row = dict(model_client=None, client_id=0, sample=0, task_name="a", reference="a", rouge1=1.)
        for records in ([row], [row, row], [row, dict(row, sample=1), row]):
            with self.assertRaises(ValueError):
                summarize_rows(records, splits, "global", {})

    def test_profile_continues_after_oom(self):
        exp = SimpleNamespace(cfg=SimpleNamespace(clients=1, micro_batch=1, parallel_clients=1),
                              tests=[[{}]], task=SimpleNamespace(device=torch.device("cpu")),
                              audit={}, method="fedit", eval_mode="global",
                              execution=Mock(side_effect=lambda *a, **k: nullcontext()))
        def score(path, *, batch, **kwargs):
            if batch == 2:
                raise torch.OutOfMemoryError("injected")
            path.mkdir()
            (path / "evaluation_profile.json").write_text('{"predictions":1,"generated_tokens":2}')
            return {"P": 0, "TTP": 0}, 0
        exp.score = score
        comparison = dict(changed_texts=0, samples=1, P_delta=0, TTP_delta=0)
        with tempfile.TemporaryDirectory() as tmp, patch("profile_evaluation.compare_predictions",
                return_value=comparison), patch("profile_evaluation.sample_device",
                side_effect=lambda _: nullcontext({})):
            root = Path(tmp)
            (root / "predictions.jsonl").touch()
            path = sweep(exp, root/"checkpoint.pt", root, [2, 3], [1], [1], 1, 1)
            self.assertEqual([r["status"] for r in json.loads(path.read_text())["runs"]],
                             ["complete", "oom", "complete"])

    def test_continue_archived_plan_and_skip_completed_method(self):
        settings = tomllib.loads((ROOT / "configs/flan.toml").read_text())["experiment"]
        for key in continue_flan.THREAD_OPTIONS:
            del settings[key]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = dict(settings, seed=42, smoke=False, rounds=2, auto_length=False, generation_tokens=93)
            for method, last in (("feddpa", 1), ("fedalt", 2)):
                original = dict(cfg, algorithm=method)
                folder = root / method
                folder.mkdir()
                (folder / "config.json").write_text(json.dumps(original))
                for n in range(1, last + 1):
                    path = folder / f"round-{n:03d}"
                    path.mkdir()
                    (path / "evaluation.json").write_text(json.dumps(dict(original, round=n)))
                if method == "feddpa":
                    (path / "checkpoint.pt").touch()
            seen = []
            def launch(command, **kwargs):
                if "--config" in command:
                    file = Path(command[command.index("--config") + 1])
                    self.assertEqual(tomllib.loads(file.read_text())["experiment"]["generation_tokens"], 93)
                seen.append(command)
            with patch("sys.argv", ["continue_flan.py", "--root", tmp, "--eval-batch-size", "8"]), \
                    patch("continue_flan.subprocess.run", side_effect=launch):
                continue_flan.main()
            self.assertEqual(len(seen), 3)
            self.assertIn(str(root / "feddpa/round-001/checkpoint.pt"), seen[0])
            self.assertEqual([c[c.index("--method")+1] for c in seen[1:]], ["local", "fedlora_qr"])
            self.assertTrue(all(c[-2:] == ["--eval-batch-size", "8"] for c in seen))
            self.assertTrue(all(c[c.index("--generation-tokens")+1] == "93" for c in seen[1:]))

    def test_dynamic_weights_use_original_indices_and_beam_order(self):
        import random
        mixer = InstanceMixer.__new__(InstanceMixer)
        mixer.seed, mixer.count, mixer.maximum, mixer.size = 43, 2, .5, 2
        mixer.task = SimpleNamespace(dtype=torch.float32, cfg=SimpleNamespace(beams=4))
        mixer.features = torch.tensor([[1., 0], [0, 1.], [-1., 0.]])
        mixer.tests = [[], [None] * 5]
        mixer.queries = {(1, i): torch.tensor([[1., 0.], [0., 1.]])[:min(2, 5-i)] for i in (0, 2, 4)}
        mixer.ids = lambda key, rows: rows
        mixer.set_weight = Mock()
        results = []
        for begin, size in ((0, 3), (3, 2)):
            mixer.prepare([None] * size, 1, begin)
            results.extend(mixer.set_weight.call_args.args[0].flatten().tolist())
        expected = []
        for j in range(5):
            indices = random.Random(f"43/1/{j}").sample(range(3), 2)
            score = .5 * mixer.features[indices, j % 2].mean().clamp(0, 1).item()
            expected.extend([score] * 4)
        self.assertEqual(results, expected)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Install the plots extra")
    def test_unified_report_with_legacy_and_current_sources(self):
        old, new = source_manifests()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method in ("fedit", "fedalt", "local"):
                make_fixture(root, "dataset1", method, 42)
                folder = root / f"dataset1-{method}-42"
                p = folder / "config.json"
                cfg = dict(json.loads(p.read_text()), code_files=new if method == "local" else old)
                p.write_text(json.dumps(cfg))
                if method == "fedalt":
                    migrated = dict(cfg, code_files=new, eval_batch_size=8)
                    (folder/"round-002/execution.json").write_text(json.dumps(
                        dict(config=migrated, signature=signature(migrated), origin_signature=signature(cfg))))
            export(root)
            versions = json.loads((root / "execution_manifest.json").read_text())
            self.assertEqual(len(versions["dataset1-fedalt-42"]), 2)
            self.assertIn("fedalt", (root / "comparison.csv").read_text())
