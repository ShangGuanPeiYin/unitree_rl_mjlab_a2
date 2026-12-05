"""CPU-only checks for the process-local NVIDIA driver launcher."""
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import Mock

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'with_matched_cuda_driver.py'
VERSION = '580.178.04'


@pytest.fixture
def launcher():
    spec = importlib.util.spec_from_file_location('matched_cuda_driver_test', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Executed(BaseException):
    """Emulate a successful execve, which never returns to the launcher."""


def capture_exec(monkeypatch, launcher):
    calls = []

    def execute(program, argv, env):
        calls.append((program, argv, env))
        raise Executed()

    monkeypatch.setattr(launcher.os, 'execve', execute)
    return calls


@pytest.mark.parametrize('argv', [
    [], ['--help'], ['--mode', 'train', '-h'], ['--mode=check'], ['--mode', 'check', '--output', 'a b'],
])
def test_help_and_check_skip_driver_selection(launcher, monkeypatch, argv):
    calls = capture_exec(monkeypatch, launcher)
    monkeypatch.setattr(launcher, 'select_runtime', lambda *a, **k: pytest.fail('GPU probe on CPU command'))
    monkeypatch.setattr(launcher, 'write_receipt', lambda *a, **k: pytest.fail('GPU receipt on CPU command'))
    with pytest.raises(Executed):
        launcher.main(argv)
    assert len(calls) == 1
    program, args, _ = calls[0]
    assert program == sys.executable
    safe = next(i for i, arg in enumerate(args) if Path(arg).name == 'with_safe_cuda_capture.py')
    assert args[safe + 1:] == argv


def test_real_exec_preserves_argument_boundaries_environment_and_downstream_exit(tmp_path):
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    copy = scripts / SCRIPT.name
    shutil.copyfile(SCRIPT, copy)
    (scripts / 'with_safe_cuda_capture.py').write_text(
        "import json, os, sys\n"
        "print(json.dumps([sys.argv[1:], os.environ['EXPERIMENT_MARKER'], os.getpid()]))\n"
        "sys.exit(37)\n")
    args = ['--mode', 'check', '--output', 'contains spaces and $dollars']
    proc = subprocess.Popen([sys.executable, str(copy), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=dict(os.environ, EXPERIMENT_MARKER='preserved'), text=True)
    stdout, stderr = proc.communicate(timeout=15)
    assert proc.returncode == 37, stderr
    assert json.loads(stdout.strip().splitlines()[-1]) == [args, 'preserved', proc.pid]


def test_gpu_launch_selects_once_and_forwards_only_training_arguments(launcher, monkeypatch, tmp_path):
    base_env = dict(os.environ)
    child = dict(base_env, LD_LIBRARY_PATH='/verified/driver')
    selected, receipts = [], []
    private = tmp_path / 'verified drivers'
    metadata = {'mode': 'private', 'driver_version': VERSION}

    def select(env, driver_dir=None):
        selected.append((dict(env), Path(driver_dir)))
        return child, metadata

    def receipt(argv, metadata):
        receipts.append((list(argv), metadata))
        return tmp_path / 'receipt.json'

    monkeypatch.setattr(launcher, 'select_runtime', select)
    monkeypatch.setattr(launcher, 'write_receipt', receipt)
    calls = capture_exec(monkeypatch, launcher)
    args = ['--mode=train', '--output', str(tmp_path / 'run one'), '--device', 'cuda:1']
    with pytest.raises(Executed):
        launcher.main(['--driver-dir', str(private), *args])
    assert selected == [(base_env, private)]
    assert len(receipts) == 1 and receipts[0][1] == metadata
    assert len(calls) == 1 and calls[0][0] == sys.executable and calls[0][2] == child
    passed = calls[0][1]
    safe = next(i for i, arg in enumerate(passed) if Path(arg).name == 'with_safe_cuda_capture.py')
    assert passed[safe + 1:] == args
    assert dict(os.environ) == base_env


def test_probe_only_checks_driver_without_starting_training(launcher, monkeypatch, tmp_path):
    selected = []

    def select(env, driver_dir=None):
        selected.append(driver_dir)
        return dict(env), {'mode': 'system', 'driver_version': VERSION}

    monkeypatch.setattr(launcher, 'select_runtime', select)
    monkeypatch.setattr(launcher, 'write_receipt', lambda *a, **k: tmp_path / 'receipt.json')
    monkeypatch.setattr(launcher.os, 'execve', lambda *a: pytest.fail('probe-only tried to run training'))
    assert launcher.main(['--probe-only']) == 0
    assert len(selected) == 1


def pin_fixture_manifest(launcher, monkeypatch, directory, manifest):
    path = directory / 'manifest.json'
    path.write_text(json.dumps(manifest, sort_keys=True))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setitem(launcher.APPROVED_BUNDLES, VERSION, digest)
    return digest


@pytest.fixture
def bundle(tmp_path, monkeypatch, launcher):
    directory = tmp_path / 'logs' / 'nvidia_runtime' / VERSION
    directory.mkdir(parents=True)
    for library in launcher.LIBRARIES:
        (directory / f'{library}.so.{VERSION}').write_text(library)
    for alias in launcher.ALIASES:
        target = f'{alias.split(".so.")[0]}.so.{VERSION}'
        (directory / alias).symlink_to(target)
    vendor = {'file_format_version': '1.0.0', 'ICD': {'library_path': 'libEGL_nvidia.so.0'}}
    (directory / 'egl_vendor.json').write_text(json.dumps(vendor))
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}
    manifest = dict(schema='a2-nvidia-runtime-v1', driver_version=VERSION, source={'test': True}, files=files)
    digest = pin_fixture_manifest(launcher, monkeypatch, directory, manifest)
    return directory, manifest, digest


def test_version_parsed_from_kernel_module_line(launcher, tmp_path):
    path = tmp_path / 'version'
    path.write_text(f'NVRM version: NVIDIA UNIX x86_64 Kernel Module  {VERSION}  Tue Jul 7\n'
                    'GCC version: gcc version 12.3.0\n')
    assert launcher.kernel_version(path) == VERSION
    path.write_text('GCC version: gcc version 12.3.0\n')
    with pytest.raises(RuntimeError):
        launcher.kernel_version(path)


def test_verified_bundle_records_the_full_manifest_hash(launcher, bundle):
    directory, manifest, digest = bundle
    assert launcher.verify_bundle(directory, VERSION) == dict(manifest, sha256=digest)


def test_only_the_pinned_manifest_is_accepted(launcher, bundle):
    directory, manifest, _ = bundle
    path = directory / 'manifest.json'
    path.unlink()
    with pytest.raises((OSError, RuntimeError)):
        launcher.verify_bundle(directory, VERSION)
    manifest['source'] = {'test': 'changed'}
    path.write_text(json.dumps(manifest, sort_keys=True))
    with pytest.raises(RuntimeError, match='manifest hash'):
        launcher.verify_bundle(directory, VERSION)


def test_reject_reviewed_manifest_for_a_different_driver_version(launcher, monkeypatch, bundle):
    directory, manifest, _ = bundle
    manifest['driver_version'] = '580.196.07'
    pin_fixture_manifest(launcher, monkeypatch, directory, manifest)
    with pytest.raises(RuntimeError, match='version'):
        launcher.verify_bundle(directory, VERSION)


@pytest.mark.parametrize('name', ['libcuda.so.1', 'libEGL_nvidia.so.' + VERSION, 'egl_vendor.json'])
def test_manifest_must_include_core_files(launcher, monkeypatch, bundle, name):
    directory, manifest, _ = bundle
    del manifest['files'][name]
    pin_fixture_manifest(launcher, monkeypatch, directory, manifest)
    with pytest.raises(RuntimeError, match='incomplete'):
        launcher.verify_bundle(directory, VERSION)


@pytest.mark.parametrize('change', ['changed bytes', 'unlisted library', 'external alias'])
def test_check_actual_runtime_files(launcher, bundle, tmp_path, change):
    directory, _, _ = bundle
    if change == 'changed bytes':
        (directory / f'libcuda.so.{VERSION}').write_bytes(b'changed')
        reason = 'hash mismatch'
    elif change == 'unlisted library':
        (directory / 'libextra.so.1').write_bytes(b'extra')
        reason = 'Unreviewed'
    else:
        alias = directory / 'libcuda.so.1'
        outside = tmp_path / 'external-library'
        outside.write_bytes(alias.read_bytes())
        alias.unlink()
        alias.symlink_to(outside)
        reason = 'escapes'
    with pytest.raises(RuntimeError, match=reason):
        launcher.verify_bundle(directory, VERSION)


def probe_result(directory, version=VERSION):
    libraries = [str(directory / f'{name}.so.{VERSION}') for name in ('libcuda', 'libnvidia-ml', 'libEGL_nvidia')]
    return dict(gpus=[dict(index=1, uuid='GPU-test', driver_version=version,
                           memory_used_mib=1, memory_total_mib=24564)],
                cuda=dict(device_count=1, driver_version=version, libraries=libraries))


def test_healthy_system_keeps_original_environment_without_verifying_a_cache(launcher, monkeypatch):
    env = {'CUDA_VISIBLE_DEVICES': '1', 'LD_LIBRARY_PATH': '/existing'}
    probes = []
    report = probe_result(Path('/system'))
    monkeypatch.setattr(launcher, 'kernel_version', lambda: VERSION)

    def probe(received):
        probes.append(dict(received))
        return report

    monkeypatch.setattr(launcher, 'probe_runtime', probe)
    monkeypatch.setattr(launcher, 'verify_bundle', lambda *args: pytest.fail('healthy system used a cache'))
    child, metadata = launcher.select_runtime(env)
    assert probes == [env] and child == env
    assert metadata == {'mode': 'system', 'kernel_version': VERSION, 'probe': report}


@pytest.mark.parametrize('system_issue', ['probe error', 'different version'])
def test_recovery_probes_with_only_child_environment_modified(launcher, monkeypatch, tmp_path, bundle, system_issue):
    directory, _, digest = bundle
    monkeypatch.setattr(launcher, 'ROOT', tmp_path)
    monkeypatch.setattr(launcher, 'kernel_version', lambda: VERSION)
    env = {'CUDA_VISIBLE_DEVICES': '1', 'MUJOCO_GL': 'egl', 'LD_LIBRARY_PATH': '/existing/lib:/last'}
    expected_env = dict(env, LD_LIBRARY_PATH=f'{directory}:/existing/lib:/last',
                        __EGL_VENDOR_LIBRARY_FILENAMES=str(directory / 'egl_vendor.json'))
    probes = []

    def probe(received):
        probes.append(dict(received))
        if received == env:
            if system_issue == 'probe error':
                raise RuntimeError('CUDA unavailable')
            return probe_result(Path('/system'), version='580.196.07')
        return probe_result(directory)

    monkeypatch.setattr(launcher, 'probe_runtime', probe)
    child, metadata = launcher.select_runtime(env)
    assert probes == [env, expected_env]
    assert env['LD_LIBRARY_PATH'] == '/existing/lib:/last' and '__EGL_VENDOR_LIBRARY_FILENAMES' not in env
    assert child == expected_env
    assert metadata['mode'] == 'private' and metadata['directory'] == str(directory)
    assert metadata['manifest_sha256'] == digest and metadata['system_failure']


def test_explicit_runtime_must_verify_before_probing(launcher, monkeypatch, bundle):
    directory, _, _ = bundle
    (directory / 'manifest.json').write_text('{}')
    monkeypatch.setattr(launcher, 'kernel_version', lambda: VERSION)
    monkeypatch.setattr(launcher, 'probe_runtime', lambda *a: pytest.fail('unverified directory probed'))
    with pytest.raises(RuntimeError, match='manifest hash'):
        launcher.select_runtime({}, driver_dir=directory)


@pytest.mark.parametrize('issue', ['different version', 'missing mapping', 'system mapping'])
def test_explicit_runtime_must_load_matching_version_and_libraries(launcher, monkeypatch, bundle, issue):
    directory, _, _ = bundle
    report = probe_result(directory)
    if issue == 'different version':
        report['cuda']['driver_version'] = '580.196.07'
    elif issue == 'missing mapping':
        report['cuda']['libraries'].pop()
    else:
        cuda = Path(report['cuda']['libraries'][0])
        report['cuda']['libraries'][0] = str(directory.parent / cuda.name)

    def probe(env):
        assert env['LD_LIBRARY_PATH'] == str(directory)
        return report

    monkeypatch.setattr(launcher, 'kernel_version', lambda: VERSION)
    monkeypatch.setattr(launcher, 'probe_runtime', probe)
    with pytest.raises(RuntimeError):
        launcher.select_runtime({}, driver_dir=directory)


def test_subprocess_probe_failure_aborts_before_training(launcher, monkeypatch, bundle, capsys):
    directory, _, _ = bundle
    monkeypatch.setattr(launcher, 'kernel_version', lambda: VERSION)
    monkeypatch.setattr(launcher, 'write_receipt', lambda *a: pytest.fail('receipt for failed driver'))
    monkeypatch.setattr(launcher.os, 'execve', lambda *a: pytest.fail('launched after failed probe'))
    calls = []

    def run(args, env, **kwargs):
        assert env['LD_LIBRARY_PATH'].split(':')[0] == str(directory)
        calls.append(args)
        if args[0] == 'nvidia-smi':
            return subprocess.CompletedProcess(args, 0, f'1, GPU-test, {VERSION}, 1, 24564\n', '')
        return subprocess.CompletedProcess(args, 3, '', 'cuInit failed')

    monkeypatch.setattr(launcher.subprocess, 'run', run)
    assert launcher.main(['--driver-dir', str(directory), '--mode=train']) == 2
    assert len(calls) == 2 and calls[0][0] == 'nvidia-smi' and calls[1][:2] == [sys.executable, '-c']
    failure = json.loads(capsys.readouterr().err)
    assert failure['event'] == 'cuda_driver_unavailable' and 'cuInit failed' in failure['error']


def test_external_manifest_symlink_rejected_even_with_approved_bytes(launcher, tmp_path, bundle):
    directory, _, _ = bundle
    manifest = directory / 'manifest.json'
    outside = tmp_path / 'manifest.json'
    manifest.rename(outside)
    manifest.symlink_to(outside)
    with pytest.raises(RuntimeError, match='manifest escapes'):
        launcher.verify_bundle(directory, VERSION)


def test_manifest_identity_and_metadata_are_read_from_one_snapshot(launcher, monkeypatch, bundle):
    directory, _, _ = bundle
    manifest_path = directory / 'manifest.json'
    opened = []
    original_open = Path.open

    def tracked_open(path, *args, **kwargs):
        if path == manifest_path:
            opened.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', tracked_open)
    launcher.verify_bundle(directory, VERSION)
    assert opened == [manifest_path]


def test_cuda_probe_preserves_spaces_in_mapped_library_paths(launcher, monkeypatch, tmp_path, capsys):
    directory = tmp_path / 'runtime with spaces'
    paths = probe_result(directory)['cuda']['libraries']
    maps = ''.join(f'72000000-72001000 r--p 00000000 08:02 21    {path}\n' for path in paths)
    gpu = Mock()
    gpu.cuInit.return_value = gpu.nvmlInit_v2.return_value = 0

    def device_count(ptr):
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int))[0] = 2
        return 0

    def driver_version(buffer, capacity):
        buffer.value = VERSION.encode()
        return 0

    def read_maps(path):
        assert path == Path('/proc/self/maps')
        return maps

    gpu.cuDeviceGetCount.side_effect = device_count
    gpu.nvmlSystemGetDriverVersion.side_effect = driver_version
    monkeypatch.setattr(ctypes, 'CDLL', lambda name: gpu)
    monkeypatch.setattr(Path, 'read_text', read_maps)
    exec(launcher.CUDA_PROBE, {})
    report = json.loads(capsys.readouterr().out)
    assert report == {'device_count': 2, 'driver_version': VERSION, 'libraries': sorted(paths)}


@pytest.mark.parametrize('arg', ['--m', '--mo', '--mod'])
def test_abbreviated_original_mode_selects_the_same_runtime(launcher, monkeypatch, arg):
    selections = []

    def select(env, driver_dir=None):
        selections.append(driver_dir)
        return env, {'mode': 'system'}

    monkeypatch.setattr(launcher, 'select_runtime', select)
    monkeypatch.setattr(launcher, 'write_receipt', lambda *args: Path('receipt.json'))
    calls = capture_exec(monkeypatch, launcher)
    with pytest.raises(Executed):
        launcher.main([arg, 'train'])
    with pytest.raises(Executed):
        launcher.main([arg + '=check'])
    assert selections == [None]
    assert calls[0][1][-2:] == [arg, 'train']
    assert calls[1][1][-1:] == [arg + '=check']


@pytest.mark.parametrize('retain_external', [False, True])
def test_system_retry_removes_only_managed_paths(launcher, monkeypatch, tmp_path, retain_external):
    monkeypatch.setattr(launcher, 'ROOT', tmp_path)
    monkeypatch.setattr(launcher, 'kernel_version', lambda: VERSION)
    stale = tmp_path / 'logs' / 'nvidia_runtime' / 'old'
    stale.mkdir(parents=True)
    alias = tmp_path / 'old-symlink'
    alias.symlink_to(stale, target_is_directory=True)
    # Similar path prefix alone must not make this adjacent directory managed.
    external = tmp_path / 'logs' / 'nvidia_runtime_other'
    base = {'CUDA_VISIBLE_DEVICES': '1'}
    expected = dict(base)
    for key, relative in [('LD_LIBRARY_PATH', ''), ('__EGL_VENDOR_LIBRARY_FILENAMES', 'egl_vendor.json')]:
        paths = [str(stale / relative), str(alias / relative)]
        if retain_external:
            paths.insert(1, str(external / relative))
            expected[key] = str(external / relative)
        base[key] = ':'.join(paths)
    original = dict(base)
    probes = []

    def probe(env):
        probes.append(dict(env))
        return probe_result(Path('/system'))

    monkeypatch.setattr(launcher, 'probe_runtime', probe)
    child, metadata = launcher.select_runtime(base)
    assert probes == [expected] and child == expected and metadata['mode'] == 'system'
    assert base == original
