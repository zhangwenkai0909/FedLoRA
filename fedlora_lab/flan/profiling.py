"""Sample the selected physical GPU and the whole host over a training interval."""

import statistics
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event


@contextmanager
def sample_device(uuid, interval=0.2):
    import psutil
    import pynvml as nvml

    stopped = Event()
    measurements = {}
    nvml.nvmlInit()
    try:
        device = nvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")
        first_sample = Event()

        def monitor():
            samples = []
            psutil.cpu_percent()  # Establish the sampler thread's baseline.
            while True:
                memory = psutil.virtual_memory()
                samples.append((nvml.nvmlDeviceGetMemoryInfo(device).used,
                                nvml.nvmlDeviceGetUtilizationRates(device).gpu,
                                psutil.cpu_percent(), memory.total - memory.available))
                if stopped.is_set():
                    break
                first_sample.set()
                stopped.wait(interval)
            return dict(sample_count=len(samples), sample_interval_seconds=interval,
                        device_peak_used_bytes=max(s[0] for s in samples),
                        device_mean_utilization_pct=statistics.mean(s[1] for s in samples),
                        system_mean_cpu_pct=statistics.mean(s[2] for s in samples[1:]),
                        system_peak_used_bytes=max(s[3] for s in samples))

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(monitor)
            try:
                while not first_sample.wait(.05):
                    if future.done():
                        future.result()
                yield measurements
            finally:
                stopped.set()
                measurements.update(future.result())
    finally:
        nvml.nvmlShutdown()
