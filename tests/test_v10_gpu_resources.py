import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.tasks.velocity.v10.gpu_resources import resolve_gpu, sample_gpu
from src.tasks.velocity.v10.resources import ResourceMonitor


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


@pytest.mark.parametrize('total,own,host,reason',[
    (8000,500,8*1024**3,'selected_gpu_total_exceeded'),
    (7600,7300,8*1024**3,'selected_gpu_process_exceeded'),
    (900,568,3*1024**3,'host_available_below_minimum'),
    (900,0,8*1024**3,'selected_gpu_process_not_seen')])
def test_summary_reports_specific_limit(total,own,host,reason):
    monitor=ResourceMonitor('cuda:1')
    monitor.rows=[dict(gpu_total_mib=total,gpu_task_mib=own,host_available_bytes=host,
                       gpu_task_seen=own>0,process_rss_bytes=100)]
    with patch('torch.cuda.max_memory_allocated',return_value=0) as peak, \
         patch('torch.cuda.max_memory_reserved',return_value=0):
        report=monitor.summary()
    assert not report['passed'] and reason in report['failure_reasons']
    peak.assert_called_once_with('cuda:1')
