from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.tasks.velocity.multiskill.resources import ResourceMonitor


@pytest.fixture
def monitor():
    with patch('subprocess.check_output', return_value='23591, 24564'), \
         patch('torch.cuda.max_memory_allocated', return_value=3437404672), \
         patch('torch.cuda.max_memory_reserved', return_value=5421137920):
        yield ResourceMonitor(gpu={'uuid': 'GPU-test'})


def test_high_gpu_usage_is_recorded_and_passes_at_host_memory_floor(monitor):
    with patch('psutil.virtual_memory', return_value=SimpleNamespace(available=8 * 1024**3)):
        report = monitor.check()
    assert report['passed']
    assert report['gpu_total_peak_mib'] == 23591
    assert report['gpu_capacity_mib'] == 24564
    assert report['gpu_limit_fraction'] is None
    assert report['cuda_allocated_peak_bytes'] == 3437404672
    assert report['cuda_reserved_peak_bytes'] == 5421137920


def test_low_host_memory_blocks_check(monitor):
    with patch('psutil.virtual_memory', return_value=SimpleNamespace(available=8 * 1024**3 - 1)):
        with pytest.raises(RuntimeError, match='host memory below minimum'):
            monitor.check()


def test_earlier_telemetry_error_blocks_check(monitor):
    monitor.errors.append('sampling failed')
    with patch('psutil.virtual_memory', return_value=SimpleNamespace(available=16 * 1024**3)):
        with pytest.raises(RuntimeError, match='sampling failed'):
            monitor.check()
