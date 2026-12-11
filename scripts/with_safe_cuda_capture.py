#!/usr/bin/env python3
"""Verified process-local CUDA capture fix used by the Watch Your Step CLI.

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
