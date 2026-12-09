#!/usr/bin/env python3
"""Poll an existing P1 controller and start exactly one certified P2 run.

Suitable for invocation once per minute by cron. Locks are inherited by the
training process so a parent crash cannot start an overlapping worker.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def status(path, phase, **fields):
    value = dict(phase=phase, **fields)
    if path.exists() and {k:v for k,v in read(path).items() if k != 'time'} == value:
        return
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        json.dump(dict(value, time=time.time()), f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def lock(stack, path):
    handle = stack.enter_context(path.open('a+'))
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle.fileno()


def select_device(min_free):
    info = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,uuid',
                                    '--format=csv,noheader,nounits'], text=True)
    eligible = []
    for line in info.splitlines():
        index, free, uuid = [s.strip() for s in line.split(',')]
        if int(free) >= min_free:
            eligible.append((int(free), int(index), uuid))
    return max(eligible) if eligible else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--p1-repo', required=True, type=Path)
    parser.add_argument('--p1-run', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--num-envs', type=int, default=8096)
    parser.add_argument('--min-free-mib', type=int, default=12000,
                        help='Scheduling floor; the real full-size preflight checks fit.')
    args = parser.parse_args(argv)
    run = args.p1_run.resolve()
    output = args.output_dir.resolve()
    if output == run or output.is_relative_to(run) or args.p1_repo.resolve() == ROOT:
        raise ValueError('P2 must have an isolated checkout and output directory')
    output.mkdir(parents=True, exist_ok=True)
    record = output/'handoff_status.json'
    with ExitStack() as stack:
        try:
            own = lock(stack, output/'handoff.lock')
        except BlockingIOError:
            return 0
        if (output/'result.json').exists():
            status(record, 'finished', passed=bool(read(output/'result.json')['passed']))
            return 0
        previous = read(record) if record.exists() else {}
        if previous.get('phase') == 'needs_attention':
            return 1
        state = read(run/'controller_state.json')
        if state.get('status') != 'complete' or not state.get('accepted_ppo'):
            status(record, 'awaiting_p1_acceptance', p1_status=state.get('status'))
            return 0
        digest = hashlib.sha256(str(args.p1_repo.resolve()).encode()).hexdigest()[:16]
        try:
            controller = lock(stack, run.parent/'controller.lock')
            child = lock(stack, run/'controller.lock')
            gpu = lock(stack, Path(tempfile.gettempdir())/f'a2_v10_gpu_{digest}.lock')
        except BlockingIOError:
            status(record, 'waiting_for_p1_release')
            return 0
        if previous.get('phase') == 'waiting_after_oom' and time.time() < previous['retry_after']:
            return 0
        try:
            device = select_device(args.min_free_mib)
        except subprocess.SubprocessError:
            status(record, 'waiting_for_gpu_telemetry')
            return 0
        if device is None:
            status(record, 'waiting_for_free_gpu', min_free_mib=args.min_free_mib)
            return 0
        free, index, uuid = device
        state = read(run/'controller_state.json')
        checkpoint = Path(state['accepted_ppo'])
        if checkpoint.resolve().parent != run/'learning/P1':
            status(record, 'needs_attention', error='unexpected checkpoint directory')
            return 1
        # The trainer verifies the acceptance certificate and verdict before any GPU work.
        cmd = [sys.executable, '-u', '-m','src.tasks.velocity.v10.p2_train',
               '--checkpoint',str(checkpoint),'--output-dir',str(output),
               '--num-envs',str(args.num_envs),'--device','cuda:0']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, MUJOCO_GL='egl',
                   MUJOCO_EGL_DEVICE_ID=str(index), OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')
        env.pop('DISPLAY', None)
        status(record, 'training', checkpoint=str(checkpoint), physical_gpu=index, free_mib=free)
        log_path = output/'training.log'
        with log_path.open('ab') as log:
            start = log.tell()
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    pass_fds=(own, controller, child, gpu))
        if (output/'result.json').exists():
            status(record,'finished',passed=bool(read(output/'result.json')['passed']))
            return result.returncode
        with log_path.open('rb') as log:
            log.seek(max(start, log_path.stat().st_size-8192))
            tail = log.read().decode(errors='replace')
        if 'out of memory' in tail.lower() and previous.get('oom_attempts',0) < 3:
            status(record,'waiting_after_oom',oom_attempts=previous.get('oom_attempts',0)+1,
                   retry_after=time.time()+900,physical_gpu=index)
        elif result.returncode in (-15, -2):
            status(record,'interrupted',exit_code=result.returncode)
        else:
            status(record,'needs_attention',exit_code=result.returncode,log=str(log_path))
        return result.returncode


if __name__ == '__main__':
    sys.exit(main())
