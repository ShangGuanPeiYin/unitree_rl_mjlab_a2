"""CPU regression checks for the separate CUDA capture bootstrap."""
import gc
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def load_launcher():
    path = Path(__file__).resolve().parents[1] / 'scripts/with_safe_cuda_capture.py'
    spec = importlib.util.spec_from_file_location('safe_cuda_capture_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def launcher():
    return load_launcher()


@pytest.mark.parametrize('initially_enabled', [True, False])
@pytest.mark.parametrize('raises', [True, False])
def test_capture_preserves_gc_state_arguments_and_exception(launcher, initially_enabled, raises):
    previous = gc.isenabled()
    calls = []
    error = RuntimeError('capture failed')

    class Simulation:
        def create_graph(self, value, *, marker):
            calls.append((gc.isenabled(), value, marker))
            if raises:
                raise error
            return marker

    try:
        (gc.enable if initially_enabled else gc.disable)()
        assert launcher.wrap_create_graph(Simulation)
        method = Simulation.create_graph
        assert not launcher.wrap_create_graph(Simulation)
        assert Simulation.create_graph is method
        if raises:
            with pytest.raises(RuntimeError) as caught:
                Simulation().create_graph(12, marker='same-result')
            assert caught.value is error
        else:
            assert Simulation().create_graph(12, marker='same-result') == 'same-result'
        assert calls == [(False, 12, 'same-result')]
        assert gc.isenabled() is initially_enabled
    finally:
        (gc.enable if previous else gc.disable)()


def test_nested_capture_does_not_enable_gc_inside_outer_capture(launcher):
    previous = gc.isenabled()
    seen = []

    class Simulation:
        def create_graph(self, depth):
            seen.append((depth, 'before', gc.isenabled()))
            if depth:
                self.create_graph(depth - 1)
            seen.append((depth, 'after', gc.isenabled()))

    try:
        gc.enable()
        launcher.wrap_create_graph(Simulation)
        Simulation().create_graph(2)
        assert len(seen) == 6 and all(enabled is False for _, _, enabled in seen)
        assert gc.isenabled()
    finally:
        (gc.enable if previous else gc.disable)()


def test_dependency_rejects_modified_source_and_unreviewed_version(launcher, tmp_path, monkeypatch):
    source = tmp_path / 'sim.py'
    source.write_text('reviewed implementation\n')
    digest = launcher.file_sha256(source)
    monkeypatch.setattr(launcher, 'APPROVED_MJLAB_SOURCES', {('1.2.0', digest)})
    assert launcher.verify_dependency(source, '1.2.0')['sha256'] == digest
    with pytest.raises(RuntimeError, match='unreviewed mjlab'):
        launcher.verify_dependency(source, '1.2.1')
    source.write_text('changed implementation\n')
    with pytest.raises(RuntimeError, match='unreviewed mjlab'):
        launcher.verify_dependency(source, '1.2.0')


@pytest.mark.parametrize('argv', [[], ['--mode', 'check']])
def test_cpu_check_forwards_without_importing_guard(launcher, monkeypatch, argv):
    entry = launcher._load_entrypoint()
    received = []
    monkeypatch.setattr(entry, 'main', lambda args: received.append(args) or 7)
    monkeypatch.setattr(launcher, '_load_entrypoint', lambda: entry)
    monkeypatch.setattr(launcher, 'install_capture_guard', lambda: pytest.fail('CPU check installed GPU guard'))
    monkeypatch.setattr(launcher, 'write_runtime_receipt', lambda *a, **kw: pytest.fail('CPU check wrote receipt'))
    assert launcher.main(argv) == 7
    assert received == [argv]


def test_help_exits_before_guard(launcher, monkeypatch):
    monkeypatch.setattr(launcher, 'install_capture_guard', lambda: pytest.fail('help installed GPU guard'))
    with pytest.raises(SystemExit) as caught:
        launcher.main(['--help'])
    assert caught.value.code == 0


def test_gpu_cli_forwards_every_argument_unchanged_after_recording_guard(launcher, monkeypatch, tmp_path):
    entry = launcher._load_entrypoint()
    events = []
    argv = ['--mode', 'pilot', '--skip-teacher-evaluation', '--device', 'cuda:1',
            '--num-envs', '8096', '--rollout', '48', '--seed', '42', '--output', str(tmp_path / 'run')]
    monkeypatch.setattr(entry, 'main', lambda args: events.append(('main', args)) or 2)
    monkeypatch.setattr(launcher, '_load_entrypoint', lambda: entry)
    monkeypatch.setattr(launcher, 'install_capture_guard', lambda: events.append(('install',)) or {'verified': True})

    def record(args, forwarded, dependency):
        assert forwarded == argv and dependency == {'verified': True}
        assert args.output == tmp_path / 'run'
        events.append(('receipt',))
        return tmp_path / 'receipt.json'

    monkeypatch.setattr(launcher, 'write_runtime_receipt', record)
    assert launcher.main(argv) == 2
    assert events == [('install',), ('receipt',), ('main', argv)]


def test_receipts_are_distinct_and_do_not_contaminate_experiment_directory(launcher, monkeypatch, tmp_path):
    project = tmp_path / 'new_project'
    args = SimpleNamespace(output=project)
    monkeypatch.setattr(launcher, 'runtime_metadata', lambda: dict(code_sha256='a' * 64, packages={'mjlab': '1.2.0'}))
    first = launcher.write_runtime_receipt(args, ['--mode', 'pilot'], {'sha256': 'b' * 64}, root=tmp_path)
    original_bytes = first.read_bytes()
    second = launcher.write_runtime_receipt(args, ['--mode', 'pilot'], {'sha256': 'b' * 64}, root=tmp_path)
    assert first != second and first.read_bytes() == original_bytes
    assert not project.exists()
    receipt = json.loads(original_bytes)
    assert receipt['output'] == str(project)
    assert receipt['argv'] == ['--mode', 'pilot']
    assert receipt['code_sha256'] == 'a' * 64
    assert receipt['launcher']['sha256'] == launcher.file_sha256(launcher.__file__)
    assert receipt['dependency']['sha256'] == 'b' * 64
    assert receipt['scope'] == launcher.SCOPE
