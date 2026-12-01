#!/usr/bin/env python3
"""Run the unchanged multiskill CLI with a verified, process-local CUDA capture fix.

Only cyclic garbage collection during mjlab Simulation.create_graph is deferred.
The experiment's existing source/checkpoint identities remain authoritative;
this bootstrap has a separate, immutable runtime provenance receipt.
"""
from __future__ import annotations

from datetime import datetime, timezone
import functools
import gc
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'a2-mjlab-cuda-capture-gc-guard-v1'
APPROVED_MJLAB_SOURCES = frozenset({
    ('1.2.0', 'a7064df06cc51f702a8f45053d1adf7c784d463b5ef35d6be0633a3f53692d94'),
})
SCOPE = ('Suspend cyclic GC only during Simulation.create_graph; '
         'no model, physics, reward, observation, grader, or experiment identity changes')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_dependency(source, package_version):
    source = Path(source).resolve()
    digest = file_sha256(source)
    if (package_version, digest) not in APPROVED_MJLAB_SOURCES:
        raise RuntimeError('CUDA capture guard refuses unreviewed mjlab source: '
                           f'version={package_version}, sha256={digest}, path={source}')
    return dict(path=str(source), sha256=digest, version=package_version)


def wrap_create_graph(simulation_class):
    """Apply the upstream GC suspension pattern once, without changing the method."""
    original = simulation_class.create_graph
    if getattr(original, '_a2_capture_gc_guard', None) == PROTOCOL:
        return False

    @functools.wraps(original)
    def guarded(*args, **kwargs):
        was_enabled = gc.isenabled()
        if was_enabled:
            gc.disable()
        try:
            return original(*args, **kwargs)
        finally:
            if was_enabled:
                gc.enable()

    guarded._a2_capture_gc_guard = PROTOCOL
    simulation_class.create_graph = guarded
    return True


def install_capture_guard():
    distribution = importlib.metadata.distribution('mjlab')
    source = Path(distribution.locate_file('mjlab/sim/sim.py')).resolve()
    verified = verify_dependency(source, distribution.version)
    from mjlab.sim.sim import Simulation
    original = inspect.unwrap(Simulation.create_graph)
    if Path(inspect.getsourcefile(original) or '').resolve() != source:
        raise RuntimeError('CUDA capture guard found a different Simulation.create_graph implementation')
    verified['installed_this_invocation'] = wrap_create_graph(Simulation)
    return verified


def _load_entrypoint():
    path = ROOT / 'scripts/train_a2_multiskill.py'
    spec = importlib.util.spec_from_file_location('_a2_original_multiskill_cli', path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'cannot load original training CLI: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runtime_metadata():
    # Importing the fingerprint implementation is CPU-only. The original CLI
    # retains responsibility for selecting and leasing the requested CUDA GPU.
    from src.tasks.velocity.multiskill.state import code_fingerprint
    return dict(code_sha256=code_fingerprint(), packages={
        name: importlib.metadata.version(name)
        for name in ('torch', 'mjlab', 'mujoco', 'mujoco-warp', 'warp-lang')})


def write_runtime_receipt(args, argv, dependency, *, root=ROOT):
    now = datetime.now(timezone.utc)
    directory = Path(root) / 'logs/cuda_capture_guard'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (now.strftime('%Y%m%dT%H%M%S.%fZ') + '_' + uuid.uuid4().hex + '.json')
    launcher = Path(__file__).resolve()
    entrypoint = ROOT / 'scripts/train_a2_multiskill.py'
    receipt = dict(protocol=PROTOCOL, time_utc=now.isoformat(), pid=os.getpid(),
        scope=SCOPE, launcher=dict(path=str(launcher), sha256=file_sha256(launcher)),
        entrypoint=dict(path=str(entrypoint), sha256=file_sha256(entrypoint)),
        dependency=dependency, output=str(args.output.expanduser().resolve()),
        argv=list(argv), **runtime_metadata())
    # Exclusive creation gives each launch its own record without touching the
    # project's identity, checkpoints, qualification receipt, caches, or costs.
    with path.open('x') as handle:
        json.dump(receipt, handle, indent=2, ensure_ascii=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    return path


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    entrypoint = _load_entrypoint()
    args = entrypoint.validate_arguments(entrypoint.parser().parse_args(argv))
    # --help exits in the original parser above. Check mode never imports mjlab
    # or installs a GPU runtime modification.
    if args.mode == 'check':
        return entrypoint.main(argv)
    os.environ.pop('DISPLAY', None)
    os.environ.setdefault('MUJOCO_GL', 'egl')
    dependency = install_capture_guard()
    receipt = write_runtime_receipt(args, argv, dependency)
    print(json.dumps(dict(event='cuda_capture_gc_guard', receipt=str(receipt),
                          scope=SCOPE)), flush=True)
    return entrypoint.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
