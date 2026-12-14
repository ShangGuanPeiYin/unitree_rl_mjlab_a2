"""Physical GPU leases, memory telemetry and the host memory guard."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
import hashlib
import os
import subprocess
import tempfile
import threading

import psutil
import torch

from .gpu_lock import gpu_execution_lock
ROOT = Path(__file__).resolve().parents[5]


def resolve_gpu(device):
    """CUDA-visible numbering is not the numbering accepted by nvidia-smi."""
    logical = torch.device(device)
    if logical.type != 'cuda' or logical.index is None:
        raise ValueError('an explicit CUDA device index is required')
    properties = torch.cuda.get_device_properties(logical)
    uuid = str(getattr(properties, 'uuid', ''))
    rows = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid,name', '--format=csv,noheader'],
        text=True, timeout=15)
    devices = [dict(zip(('index', 'uuid', 'name'), (x.strip() for x in line.split(',', 2))))
               for line in rows.splitlines() if line.strip()]
    normalized = uuid.lower().removeprefix('gpu-').replace('-', '')
    matches = [r for r in devices if normalized and
               r['uuid'].lower().removeprefix('gpu-').replace('-', '') == normalized]
    if len(matches) != 1:
        raise RuntimeError(f'cannot bind logical {device} to one physical UUID: {uuid!r}')
    return dict(matches[0], index=int(matches[0]['index']), logical=str(logical))


def legacy_lock(root=ROOT):
    common = Path(subprocess.check_output([
        'git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
        cwd=root, text=True).strip()).resolve()
    digest = hashlib.sha256(str(common.parent).encode()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f'a2_v10_gpu_{digest}.lock'


@contextmanager
def execution_lease(gpu, root=ROOT):
    """A real worker owns the lease; GPU 0 also honors the existing main job."""
    uuid = gpu['uuid']
    if not uuid.startswith('GPU-') or any(c not in 'GPU-0123456789abcdefABCDEF' for c in uuid):
        raise ValueError('invalid physical GPU UUID')
    lock = Path(tempfile.gettempdir()) / f'a2_physical_{uuid}.lock'
    with ExitStack() as stack:
        if gpu['index'] == 0:
            stack.enter_context(gpu_execution_lock(legacy_lock(root), blocking=False))
        stack.enter_context(gpu_execution_lock(lock, blocking=False))
        yield lock


class ResourceMonitor:
    def __init__(self, device='cuda:1', gpu=None):
        self.device = torch.device(device)
        self.gpu = gpu or resolve_gpu(device)
        self.samples = 0
        self.peak_gpu = self.total_gpu = self.peak_rss = 0
        self.min_available = float('inf')
        self.errors = []
        self.stop_event = threading.Event()
        self.mutex = threading.Lock()

    def sample(self):
        output = subprocess.check_output([
            'nvidia-smi', f"--id={self.gpu['uuid']}",
            '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
            text=True, timeout=15)
        used, total = (int(x.strip()) for x in output.strip().split(','))
        available = psutil.virtual_memory().available
        rss = psutil.Process(os.getpid()).memory_info().rss
        with self.mutex:
            self.peak_gpu = max(self.peak_gpu, used)
            self.total_gpu = total
            self.min_available = min(self.min_available, available)
            self.peak_rss = max(self.peak_rss, rss)
            self.samples += 1

    def _run(self):
        while not self.stop_event.wait(.5):
            try:
                self.sample()
            except Exception as error:
                with self.mutex:
                    self.errors.append(repr(error))

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join(timeout=20)

    def summary(self):
        with self.mutex:
            return dict(passed=bool(self.samples and not self.errors),
                gpu=dict(self.gpu), gpu_total_peak_mib=self.peak_gpu,
                gpu_capacity_mib=self.total_gpu, gpu_limit_fraction=None,
                host_available_min_bytes=self.min_available if self.samples else None,
                host_minimum_bytes=8*1024**3, process_rss_peak_bytes=self.peak_rss,
                cuda_allocated_peak_bytes=torch.cuda.max_memory_allocated(self.device),
                cuda_reserved_peak_bytes=torch.cuda.max_memory_reserved(self.device),
                samples=self.samples, errors=list(self.errors))

    def check(self):
        self.sample()
        result = self.summary()
        if not result['passed']:
            raise RuntimeError('resource telemetry failed: ' + str(result))
        if result['host_available_min_bytes'] < result['host_minimum_bytes'] and not getattr(self,'warned',False):
            import logging
            logging.getLogger(__name__).warning('Low host memory, minimum available %d bytes', result['host_available_min_bytes'])
            self.warned=True
        return result
