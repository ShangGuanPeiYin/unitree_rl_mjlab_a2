import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.tasks.velocity.v10.gpu_resources import resolve_gpu, sample_gpu


def test_visible_device_mapping_uses_cuda_uuid_not_logical_index():
    with patch('torch.cuda.get_device_properties',return_value=SimpleNamespace(uuid='GPU-physical-one')), \
         patch('src.tasks.velocity.v10.gpu_resources._query',return_value=[['1','GPU-physical-one']]) as query:
        result=resolve_gpu('cuda:0')
    assert result==dict(logical_device='cuda:0',gpu_uuid='GPU-physical-one',physical_gpu_index=1)
    assert query.call_args.args[0][0]=='--id=GPU-physical-one'


def test_other_gpu_and_other_pids_do_not_count():
    pid=str(os.getpid())
    with patch('src.tasks.velocity.v10.gpu_resources._query',side_effect=[
        [['GPU-zero','900','24564']],
        [['GPU-one',pid,'13544'],['GPU-zero','99999999','200'],['GPU-zero',pid,'568']]]):
        result=sample_gpu(dict(gpu_uuid='GPU-zero'))
    assert result['gpu_total_mib']==900
    assert result['gpu_task_mib']==568


def test_wrong_uuid_and_unknown_target_memory_fail_closed():
    for rows in ([['GPU-wrong','500','24000']],[['GPU-zero','N/A','24000']]):
        with patch('src.tasks.velocity.v10.gpu_resources._query',return_value=rows),pytest.raises((ValueError,RuntimeError)):
            sample_gpu(dict(gpu_uuid='GPU-zero'))


