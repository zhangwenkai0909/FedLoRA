import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from fedlora_lab.flan.data import select_splits, validate
from fedlora_lab.flan.profiling import sample_device
from fedlora_lab.flan.runner import run
from profile_evaluation import sweep
from profile_fedit_memory import benchmark
from test_flan_integration import DATA, tiny_config


class ProfilingTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for parallel evaluation profiling")
    @unittest.skipUnless(importlib.util.find_spec("pynvml"), "install the profile extra for GPU telemetry")
    def test_cuda_evaluation_sweep(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = tiny_config(root)
            cfg.update(device="cuda", precision="auto", parallel_clients=2, worker_cpus=1)
            run(SimpleNamespace(**cfg), ["feddpa"], None, None)
            checkpoint, = root.glob("results/feddpa-*/round-002/checkpoint.pt")
            def benchmark_evaluation(exp):
                return sweep(exp, checkpoint, root, [2, 4], [1, 2], [1], 2, 2)
            path = run(SimpleNamespace(**cfg), ["feddpa"], None, checkpoint, benchmark=benchmark_evaluation)
            for trial in json.loads(path.read_text())["runs"]:
                self.assertEqual(trial["status"], "complete")
                self.assertEqual(trial["comparison"]["samples"], 8)
                self.assertGreater(trial["device_peak_used_bytes"], 0)
                self.assertGreater(trial["generated_tokens_per_second"], 0)

    def test_device_sampler_uses_physical_uuid_and_propagates_failures(self):
        nvml = Mock()
        nvml.nvmlDeviceGetMemoryInfo.return_value.used = 12345
        nvml.nvmlDeviceGetUtilizationRates.return_value.gpu = 43
        psutil = Mock()
        psutil.virtual_memory.return_value = SimpleNamespace(total=32000, available=16000)
        psutil.cpu_percent.return_value = 25.0
        with patch.dict(sys.modules, pynvml=nvml, psutil=psutil):
            with sample_device("test-uuid") as stats:
                pass
            nvml.nvmlDeviceGetHandleByUUID.assert_called_once_with("GPU-test-uuid")
            self.assertEqual(stats["device_peak_used_bytes"], 12345)
            self.assertEqual(stats["device_mean_utilization_pct"], 43)
            self.assertGreaterEqual(stats["sample_count"], 2)
            self.assertEqual(stats["system_mean_cpu_pct"], 25.0)
            self.assertEqual(stats["system_peak_used_bytes"], 16000)
            nvml.nvmlDeviceGetMemoryInfo.side_effect = RuntimeError("NVML sampling failed")
            with self.assertRaisesRegex(RuntimeError, "NVML sampling failed"):
                with sample_device("test-uuid"):
                    self.fail("Sampling must start before the workload")
            self.assertEqual(nvml.nvmlShutdown.call_count, 2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for allocator and device-level profiling")
    @unittest.skipUnless(importlib.util.find_spec("pynvml"), "install the profile extra for GPU telemetry")
    def test_cuda_concurrent_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = tiny_config(Path(tmp))
            cfg.update(device="cuda", precision="auto", worker_cpus=1)
            cfg = SimpleNamespace(**cfg)
            splits = select_splits(validate(DATA / cfg.dataset, cfg.dataset), cfg)
            report = json.loads(benchmark(cfg, splits, [1, 2], Path(tmp)).read_text())
            for row in report["runs"]:
                self.assertEqual(len(row["workers"]), row["parallel_clients"])
                self.assertGreater(row["device_peak_used_bytes"], 0)
                for peak in row["workers"].values():
                    self.assertGreater(peak["peak_allocated_bytes"], 0)
                self.assertGreater(row["speedup_vs_serial"], 0)
