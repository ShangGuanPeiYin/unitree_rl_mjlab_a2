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
