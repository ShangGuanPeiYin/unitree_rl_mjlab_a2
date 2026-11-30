"""Resolve a CUDA logical device to its physical UUID before sampling NVML."""
import csv
import os
import subprocess

import psutil
import torch


def _query(arguments):
    output = subprocess.check_output(['nvidia-smi', *arguments,
        '--format=csv,noheader,nounits'], text=True, timeout=10)
    return [[cell.strip() for cell in row] for row in csv.reader(output.splitlines()) if row]


def resolve_gpu(device='cuda:0'):
    logical = torch.device(device)
    if logical.type != 'cuda':
        raise ValueError('GPU monitoring requires a CUDA device')
    index = logical.index if logical.index is not None else torch.cuda.current_device()
    uuid = str(torch.cuda.get_device_properties(index).uuid)
    if not uuid.startswith('GPU-'):
        uuid = 'GPU-' + uuid
    rows = _query([f'--id={uuid}', '--query-gpu=index,uuid'])
    if len(rows) != 1 or len(rows[0]) != 2 or rows[0][1] != uuid:
        raise RuntimeError('CUDA UUID could not be matched to exactly one physical GPU')
    return dict(logical_device=f'cuda:{index}', gpu_uuid=uuid, physical_gpu_index=int(rows[0][0]))


def sample_gpu(gpu):
    uuid = gpu['gpu_uuid']
    rows = _query([f'--id={uuid}', '--query-gpu=uuid,memory.used,memory.total'])
    if len(rows) != 1 or len(rows[0]) != 3 or rows[0][0] != uuid:
        raise RuntimeError('selected GPU telemetry identity mismatch')
    used, capacity = map(int, rows[0][1:])
    if not 0 <= used <= capacity or capacity <= 0:
        raise RuntimeError('invalid GPU memory telemetry')
    own = 0
    for row in _query(['--query-compute-apps=gpu_uuid,pid,used_memory']):
        if len(row) != 3:
            raise RuntimeError('invalid compute-process telemetry')
        if row[0] == uuid and row[1] == str(os.getpid()):
            own += int(row[2])
    return dict(gpu_total_mib=used, gpu_capacity_mib=capacity, gpu_task_mib=own,
                gpu_task_seen=own > 0, host_available_bytes=int(psutil.virtual_memory().available),
                process_rss_bytes=psutil.Process().memory_info().rss)
