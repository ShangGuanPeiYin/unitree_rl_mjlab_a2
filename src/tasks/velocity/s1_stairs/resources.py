"""Measured selected-GPU and host limits, including checkpoints and restores."""
import os
import subprocess
import threading

import psutil
import torch


class ResourceMonitor:
    def __init__(self, device='cuda:0'):
        self.device = device
        self.gpu = None
        self.index = torch.device(device).index or 0
        self.samples = 0
        self.peak_gpu = 0
        self.total_gpu = 0
        self.min_available = float('inf')
        self.peak_rss = 0
        self.errors = []
        self.stop = threading.Event()

    def sample(self):
        from src.tasks.velocity.v10.gpu_resources import resolve_gpu, sample_gpu
        if self.gpu is None:
            self.gpu = resolve_gpu(self.device)
        row = sample_gpu(self.gpu)
        used, total = row['gpu_total_mib'], row['gpu_capacity_mib']
        self.peak_gpu = max(self.peak_gpu, used)
        self.total_gpu = total
        self.min_available = min(self.min_available, psutil.virtual_memory().available)
        self.peak_rss = max(self.peak_rss, psutil.Process(os.getpid()).memory_info().rss)
        self.samples += 1

    def _run(self):
        while not self.stop.is_set():
            try:
                self.sample()
            except Exception as e:
                self.errors.append(repr(e))
            self.stop.wait(.5)

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=15)

    def summary(self):
        return dict(**(self.gpu or {}), resource_protocol='selected-gpu-uuid-v1', passed=bool(self.samples and not self.errors and
                               self.peak_gpu <= .9 * self.total_gpu and
                               self.min_available >= 8 * 1024**3),
                    gpu_total_peak_mib=self.peak_gpu, gpu_capacity_mib=self.total_gpu,
                    gpu_limit_fraction=.9, host_available_min_bytes=self.min_available,
                    host_minimum_bytes=8 * 1024**3, process_rss_peak_bytes=self.peak_rss,
                    cuda_allocated_peak_bytes=torch.cuda.max_memory_allocated(self.index),
                    cuda_reserved_peak_bytes=torch.cuda.max_memory_reserved(self.index),
                    samples=self.samples, errors=self.errors)

    def check(self):
        self.sample()
        result = self.summary()
        if not result['passed']:
            raise RuntimeError('resource ceiling/telemetry failure: ' + str(result))
        return result
