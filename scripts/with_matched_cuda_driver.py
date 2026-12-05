#!/usr/bin/env python3
"""Launch A2 with a verified private driver runtime when system libraries mismatch.

The loaded kernel driver is authoritative. No system package, module, training
source, or checkpoint is modified. A new interpreter receives matching libraries
before CUDA, NVML, or EGL is imported, including by nvidia-smi child processes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
SAFE_LAUNCHER = ROOT / 'scripts/with_safe_cuda_capture.py'
PROTOCOL = 'a2-matched-nvidia-runtime-v1'
# Complete manifests are pinned after Ubuntu archive signature and package hash
# verification. A colocated, self-declared hash is not a trust anchor.
APPROVED_BUNDLES = {
    '580.178.04': '8bba21f23485ed8c257633a4bb2c8b89cfa5a903d2cc2ae556d85c0c9e0a076a',
}
LIBRARIES = (
    'libcuda', 'libnvidia-ml', 'libnvidia-nvvm', 'libnvidia-ptxjitcompiler',
    'libnvidia-gpucomp', 'libnvidia-allocator', 'libEGL_nvidia',
    'libGLESv2_nvidia', 'libGLX_nvidia', 'libnvidia-eglcore',
    'libnvidia-glcore', 'libnvidia-glsi', 'libnvidia-tls',
)
ALIASES = ('libcuda.so.1', 'libnvidia-ml.so.1', 'libnvidia-nvvm.so.4',
           'libnvidia-ptxjitcompiler.so.1', 'libnvidia-allocator.so.1',
           'libEGL_nvidia.so.0', 'libGLESv2_nvidia.so.2', 'libGLX_nvidia.so.0')

CUDA_PROBE = r'''
import ctypes, json
from pathlib import Path
cuda = ctypes.CDLL('libcuda.so.1')
result = cuda.cuInit(0)
if result:
    name = ctypes.c_char_p()
    cuda.cuGetErrorName(result, ctypes.byref(name))
    raise RuntimeError('cuInit: %s (%s)' % (result, name.value))
count = ctypes.c_int()
if cuda.cuDeviceGetCount(ctypes.byref(count)) or count.value < 1:
    raise RuntimeError('CUDA reports no usable devices')
nvml = ctypes.CDLL('libnvidia-ml.so.1')
result = nvml.nvmlInit_v2()
if result:
    raise RuntimeError('nvmlInit_v2: %s' % result)
version = ctypes.create_string_buffer(96)
if nvml.nvmlSystemGetDriverVersion(version, len(version)):
    raise RuntimeError('NVML driver version unavailable')
nvml.nvmlShutdown()
ctypes.CDLL('libEGL_nvidia.so.0')
paths = sorted({line.split(None, 5)[5] for line in Path('/proc/self/maps').read_text().splitlines()
                if any(name in line for name in ('libcuda.so.', 'libnvidia-ml.so.', 'libEGL_nvidia.so.'))})
print(json.dumps(dict(device_count=count.value, driver_version=version.value.decode(), libraries=paths)))
'''


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def kernel_version(path='/proc/driver/nvidia/version'):
    text = Path(path).read_text()
    match = re.search(r'Kernel Module\s+(\d+\.\d+\.\d+)\b', text)
    if not match:
        raise RuntimeError('Cannot identify the loaded NVIDIA kernel driver')
    return match.group(1)


def verify_bundle(directory, version):
    directory = Path(directory).resolve(strict=True)
    manifest_path = directory / 'manifest.json'
    if manifest_path.resolve(strict=True).parent != directory:
        raise RuntimeError('Private driver manifest escapes its verified directory')
    expected = APPROVED_BUNDLES.get(version)
    if expected is None:
        raise RuntimeError(f'No reviewed private runtime for loaded driver {version}')
    contents = manifest_path.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    if digest != expected:
        raise RuntimeError('Private driver manifest hash does not match the reviewed Ubuntu bundle')
    manifest = json.loads(contents)
    if manifest.get('schema') != 'a2-nvidia-runtime-v1' or manifest.get('driver_version') != version:
        raise RuntimeError('Private driver bundle version does not match the loaded kernel')
    files = manifest.get('files', {})
    required = {name + '.so.' + version for name in LIBRARIES} | set(ALIASES) | {'egl_vendor.json'}
    if not isinstance(files, dict) or not required.issubset(files):
        raise RuntimeError('Private driver bundle is incomplete')
    for name, expected_sha in files.items():
        if Path(name).name != name or name in ('.', '..', 'manifest.json'):
            raise RuntimeError('Private driver manifest contains an invalid filename')
        path = directory / name
        if path.resolve(strict=True).parent != directory:
            raise RuntimeError('Private driver symlink escapes its verified directory')
        if not path.is_file() or sha256(path) != expected_sha:
            raise RuntimeError(f'Private driver library hash mismatch: {name}')
    extra = {p.name for p in directory.iterdir() if '.so' in p.name} - set(files)
    if extra:
        raise RuntimeError(f'Unreviewed libraries in private driver directory: {sorted(extra)}')
    vendor = json.loads((directory / 'egl_vendor.json').read_text())
    if vendor != {'file_format_version': '1.0.0', 'ICD': {'library_path': 'libEGL_nvidia.so.0'}}:
        raise RuntimeError('Private EGL vendor configuration is not reviewed')
    return dict(manifest, sha256=digest)


def private_environment(base, directory):
    directory = Path(directory).resolve()
    env = dict(base)
    old_paths = [part for part in env.get('LD_LIBRARY_PATH', '').split(':') if part]
    env['LD_LIBRARY_PATH'] = ':'.join([str(directory), *old_paths])
    env['__EGL_VENDOR_LIBRARY_FILENAMES'] = str(directory / 'egl_vendor.json')
    return env


def system_environment(base):
    """Discard only this launcher's stale exports when trying the system again."""
    env = dict(base)
    managed = (ROOT / 'logs/nvidia_runtime').resolve()
    for key in ('LD_LIBRARY_PATH', '__EGL_VENDOR_LIBRARY_FILENAMES'):
        if key not in env:
            continue
        paths = env[key].split(':')
        kept = [path for path in paths if not path or not Path(path).resolve().is_relative_to(managed)]
        if kept != paths:
            if kept:
                env[key] = ':'.join(kept)
            else:
                del env[key]
    return env


def _run(command, env):
    try:
        result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f'Driver preflight timed out: {command[0]}') from error
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()[-2000:]
        raise RuntimeError(f'Driver preflight failed ({result.returncode}): {detail}')
    return result.stdout


def probe_runtime(env):
    rows = _run(['nvidia-smi', '--query-gpu=index,uuid,driver_version,memory.used,memory.total',
                 '--format=csv,noheader,nounits'], env)
    gpus = []
    for row in rows.splitlines():
        index, gpu_uuid, driver, used, total = (part.strip() for part in row.split(','))
        gpu = dict(index=int(index), uuid=gpu_uuid, driver_version=driver,
                   memory_used_mib=int(used), memory_total_mib=int(total))
        if not gpu_uuid.startswith('GPU-') or not 0 <= gpu['memory_used_mib'] <= gpu['memory_total_mib']:
            raise RuntimeError('Invalid GPU telemetry during driver preflight')
        gpus.append(gpu)
    if not gpus:
        raise RuntimeError('No physical GPUs reported during driver preflight')
    cuda = json.loads(_run([sys.executable, '-c', CUDA_PROBE], env))
    if any(gpu['driver_version'] != cuda['driver_version'] for gpu in gpus):
        raise RuntimeError('CUDA probe and nvidia-smi disagree on driver version')
    return dict(gpus=gpus, cuda=cuda)


def select_runtime(env, driver_dir=None):
    version = kernel_version()
    system_failure = None
    env = system_environment(env)
    if driver_dir is None:
        try:
            probe = probe_runtime(dict(env))
            if probe['cuda']['driver_version'] != version:
                raise RuntimeError('System userspace and kernel report different driver versions')
            return dict(env), dict(mode='system', kernel_version=version, probe=probe)
        except (RuntimeError, OSError, ValueError) as error:
            system_failure = str(error)
        driver_dir = ROOT / 'logs/nvidia_runtime' / version
    directory = Path(driver_dir).expanduser().resolve()
    if not directory.is_dir():
        raise RuntimeError(f'CUDA/NVML unavailable and no verified runtime at {directory}. '
                           f'Coordinate a driver repair before training. System error: {system_failure}')
    manifest = verify_bundle(directory, version)
    child_env = private_environment(env, directory)
    probe = probe_runtime(child_env)
    if probe['cuda']['driver_version'] != version:
        raise RuntimeError('Private driver probe does not match the loaded kernel')
    expected_libraries = {name + '.so.' + version for name in ('libcuda', 'libnvidia-ml', 'libEGL_nvidia')}
    if {Path(path).name for path in probe['cuda']['libraries']} != expected_libraries:
        raise RuntimeError('Private driver probe did not load all required libraries')
    for path in probe['cuda']['libraries']:
        if Path(path).resolve().parent != directory:
            raise RuntimeError(f'Private driver probe loaded an unexpected library: {path}')
    return child_env, dict(mode='private', kernel_version=version, directory=str(directory),
                           manifest_sha256=manifest['sha256'], system_failure=system_failure, probe=probe)


def is_cpu_command(argv):
    if '--help' in argv or '-h' in argv:
        return True
    # The original CLI accepts unique argparse abbreviations such as --mod.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--mode', default='check')
    args, _ = parser.parse_known_args(argv)
    return args.mode == 'check'


def write_receipt(argv, metadata):
    now = datetime.now(timezone.utc)
    directory = ROOT / 'logs/cuda_driver_runtime'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (now.strftime('%Y%m%dT%H%M%S.%fZ') + '_' + uuid.uuid4().hex + '.json')
    receipt = dict(protocol=PROTOCOL, time_utc=now.isoformat(), pid=os.getpid(),
                   launcher_sha256=sha256(__file__), argv=list(argv), **metadata)
    with path.open('x') as handle:
        json.dump(receipt, handle, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--driver-dir', type=Path)
    parser.add_argument('--probe-only', action='store_true')
    options, forwarded = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    env = dict(os.environ)
    command = [sys.executable, '-u', str(SAFE_LAUNCHER), *forwarded]
    try:
        if not options.probe_only and is_cpu_command(forwarded):
            os.execve(sys.executable, command, env)
            return 0
        env, metadata = select_runtime(env, options.driver_dir)
        receipt = write_receipt(forwarded, metadata)
        print(json.dumps(dict(event='cuda_driver_runtime', receipt=str(receipt), **metadata)), flush=True)
        if options.probe_only:
            return 0
        # Replace, rather than supervise, the worker so Ctrl-C, process ownership,
        # the GPU lease, and the training program's exit status work as before.
        os.execve(sys.executable, command, env)
        return 0
    except (RuntimeError, OSError, ValueError) as error:
        print(json.dumps(dict(event='cuda_driver_unavailable', error=str(error))), file=sys.stderr, flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
