"""Immutable experiment identity, recoverable snapshots and external accounting."""
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import hashlib
import json
import os
import random
import tempfile

import numpy as np
import torch

from src.tasks.velocity.v10.checkpoint import (
    atomic_json, sha256, verify_checkpoint_file,
)
from .spec import ROOT, RECIPE, SCHEMA, S1_PATH, S1_SHA256, ETH_PATH, ETH_SHA256


def seed_selected(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    with torch.cuda.device(device):
        torch.cuda.manual_seed(seed)


def rng_state(device=None):
    """A CPU-only snapshot must not initialize unrelated CUDA contexts."""
    cuda_device, cuda_state = None, None
    if torch.cuda.is_initialized():
        selected = torch.device(device) if device is not None else torch.device('cuda', torch.cuda.current_device())
        if selected.type != 'cuda' or selected.index is None:
            raise ValueError('R4 RNG requires an explicit selected CUDA index')
        cuda_device = selected.index
        cuda_state = torch.cuda.get_rng_state(cuda_device)
    return dict(schema='a2-r4-selected-rng-v1', python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda_device=cuda_device, cuda_state=cuda_state)


def restore_rng(state, device=None):
    if state.get('schema') != 'a2-r4-selected-rng-v1':
        raise ValueError('R4 selected-device RNG snapshot required')
    selected = state.get('cuda_device')
    if selected is not None:
        expected = torch.device(device) if device is not None else torch.device('cuda', torch.cuda.current_device())
        if expected.type != 'cuda' or expected.index != selected:
            raise ValueError('saved RNG belongs to a different CUDA device')
    elif state.get('cuda_state') is not None:
        raise ValueError('CUDA RNG state is missing its device identity')
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if selected is not None:
        torch.cuda.set_rng_state(state['cuda_state'], selected)


def code_fingerprint(root=ROOT):
    root = Path(root)
    paths = set((root / 'src').rglob('*.py'))
    paths.update((root / 'scripts').glob('*a2_multiskill*.py'))
    paths.update((root / 'tests').glob('test_multiskill*.py'))
    paths.update(p for p in (root / 'src/assets/robots/unitree_a2').rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts)
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode() + b'\0')
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def identity(config, *, gpu=None):
    config.validate()
    sources = {'s1': (S1_PATH, S1_SHA256), 'eth': (ETH_PATH, ETH_SHA256)}
    for name, (path, expected) in sources.items():
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'{name} source missing or changed: {path}')
    return dict(schema=SCHEMA, recipe=RECIPE, config=asdict(config),
                teachers={name: value[1] for name, value in sources.items()},
                code_sha256=code_fingerprint(),
                gpu_uuid=gpu['uuid'] if gpu else None,
                packages={name: version(name) for name in ('torch', 'mjlab', 'mujoco', 'mujoco-warp')})


def bind_run(output, expected):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'identity.json'
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError('run identity changed; use a separate output directory')
    else:
        # The V2 launcher opens its console before it waits for the GPU lease.
        console_only = (expected.get('kind') == 'r4-checkpoint-continuation-project'
                        and expected['config'].get('training_profile') in ('recovery-v2', 'recovery-v3'))
        if any(not (console_only and p.name == 'train.log' and p.is_file() and not p.is_symlink())
               for p in output.iterdir()):
            raise ValueError('nonempty output directory has no experiment identity')
        atomic_json(path, expected)
        atomic_json(output / 'sources.json', dict(
            s1=dict(path=str(S1_PATH), sha256=S1_SHA256),
            eth=dict(path=str(ETH_PATH), sha256=ETH_SHA256)))


def point_checkpoint(link, target):
    link, target = Path(link), Path(target)
    temporary = link.with_name('.' + link.name + '.tmp')
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(os.path.relpath(target, link.parent))
    os.replace(temporary, link)


def save_checkpoint(output, *, model, learner, env, curriculum, identity, ledger,
                    qualification=None, note='round', env_state=None):
    output = Path(output)
    completed = curriculum.completed_rounds
    existing = sorted(output.glob(f'round_{completed:06d}_*.pt'))
    serial = int(existing[-1].stem.rsplit('_', 1)[1]) + 1 if existing else 0
    destination = output / f'round_{completed:06d}_{serial:03d}.pt'
    environment = env.state_dict() if env is not None else env_state
    if environment is None:
        raise ValueError('checkpoint requires a live environment or its saved sampler state')
    state = dict(**identity, model=model.state_dict(), learner=learner.state_dict(),
        env=environment, curriculum=curriculum.state_dict(), completed_rounds=completed,
        rng=rng_state(identity.get('config', {}).get('device')), accounting=ledger.report(), qualification=qualification,
        note=note, resume_mode='new_physical_episodes_preserve_sampler_and_cost')
    if hasattr(model, 'checkpoint_metadata'):
        state['perception'] = model.checkpoint_metadata()
    state['supervision_resume'] = 'discard_pending_ring_and_shadow_recollect_new_episode'
    fd, temporary = tempfile.mkstemp(dir=output, prefix='.checkpoint_')
    try:
        with os.fdopen(fd, 'wb') as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if destination.exists():
            raise FileExistsError(destination)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    digest = sha256(destination)
    verify_checkpoint_file(destination, digest)
    atomic_json(destination.with_suffix('.sha256.json'), dict(sha256=digest))
    point_checkpoint(output / 'latest.pt', destination)
    atomic_json(output / 'latest.json', dict(path=destination.name, sha256=digest,
                                            completed_rounds=completed, note=note))
    return destination


def load_checkpoint(path, expected, ledger):
    path = Path(path).resolve()
    receipt = path.with_suffix('.sha256.json')
    if not receipt.exists():
        raise ValueError('checkpoint digest receipt missing')
    verify_checkpoint_file(path, json.loads(receipt.read_text())['sha256'])
    state = torch.load(path, map_location='cpu', weights_only=False)
    if any(state.get(key) != value for key, value in expected.items()):
        raise ValueError('checkpoint experiment identity mismatch')
    ledger.assert_checkpoint_not_ahead(state['accounting']['charged'])
    if any(not torch.isfinite(t).all() for t in state['model'].values()):
        raise ValueError('nonfinite model state')
    return state


def recover_latest(output, expected, ledger):
    output = Path(output)
    paths = sorted(output.glob('round_*_*.pt'), reverse=True)
    if not paths:
        return None, None
    path = paths[0]
    receipt = path.with_suffix('.sha256.json')
    if not receipt.exists():
        digest = sha256(path)
        verify_checkpoint_file(path, digest)
        state = torch.load(path, map_location='cpu', weights_only=False)
        if any(state.get(key) != value for key, value in expected.items()):
            raise ValueError('orphan checkpoint identity mismatch')
        ledger.assert_checkpoint_not_ahead(state['accounting']['charged'])
        atomic_json(receipt, dict(sha256=digest))
    state = load_checkpoint(path, expected, ledger)
    point_checkpoint(output / 'latest.pt', path)
    atomic_json(output / 'latest.json', dict(path=path.name, sha256=sha256(path),
                                            completed_rounds=state['completed_rounds']))
    return path, state
