"""Identity, atomic checkpoints and a lease shared with the original checkout."""
from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import tempfile

import torch

from src.tasks.velocity.v10.checkpoint import (
    atomic_json, rng_state, sha256, verify_checkpoint_file,
)

ROOT = Path(__file__).resolve().parents[4]
S1_SHA256 = 'efa9caa8ce99e2cdff967212063e198b7ae68a6415727083b1db027f615ead24'
SCHEMA = 'a2-s1-stairs-state-v1'
RECIPE = 's1-grounded-continuous-width-contact-ppo-v1'


@dataclass(frozen=True)
class TrainConfig:
    num_envs: int = 8096
    rollout: int = 48
    seed: int = 42
    rounds: int = 2000
    device: str = 'cuda:0'
    microbatch: int = 256
    diagnostic: bool = False

    def validate(self):
        if self.num_envs < 10 or self.rollout != 48 or self.rounds < 1:
            raise ValueError('N >= 10, rollout=48 and positive rounds required')
        if self.microbatch != 256 or self.device != 'cuda:0' or self.seed != 42:
            raise ValueError('recipe requires microbatch=256, cuda:0, seed=42')
        if not self.diagnostic and (self.num_envs != 8096 or self.rounds != 2000):
            raise ValueError('formal recipe requires 8096 environments and 2000 rounds')
        return self

    @property
    def sample_cap(self):
        return self.num_envs * self.rollout * self.rounds


def code_fingerprint(root=ROOT):
    root = Path(root)
    files = set((root / 'src').rglob('*.py'))
    files.update((root / 'scripts').glob('*a2_s1_stairs*.py'))
    files.update((root / 'tests').glob('test_s1_stairs*.py'))
    h = hashlib.sha256()
    for p in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        h.update(p.relative_to(root).as_posix().encode() + b'\0')
        h.update(p.read_bytes() + b'\0')
    return h.hexdigest()


def identity(config, source, *, root=ROOT):
    if sha256(source) != S1_SHA256:
        raise ValueError('source must be the approved, unchanged S1-latest')
    return dict(schema=SCHEMA, recipe=RECIPE, source_sha256=S1_SHA256,
                config=asdict(config), code_sha256=code_fingerprint(root),
                packages={name: version(name) for name in ('torch', 'mjlab', 'mujoco', 'mujoco-warp')})


def shared_gpu_lock(root=ROOT):
    # .git/worktrees/<name> resolves to the SAME common directory as main.
    common = subprocess.check_output(
        ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
        cwd=root, text=True).strip()
    main_root = Path(common).resolve().parent
    digest = hashlib.sha256(str(main_root).encode()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f'a2_v10_gpu_{digest}.lock'


def bind_run(output, expected):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'identity.json'
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError('run identity changed; use a separate output directory')
    else:
        if any(output.iterdir()):
            raise ValueError('unidentified nonempty run directory')
        atomic_json(path, expected)


def save_checkpoint(output, *, model, learner, env, completed_rounds, identity, ledger):
    output = Path(output)
    state = dict(**identity, model=model.state_dict(), learner=learner.state_dict(),
                 env=env.state_dict(), completed_rounds=completed_rounds,
                 rng=rng_state(), accounting=ledger.report(),
                 resume_mode='new_physical_episodes_preserve_sampler_and_cost')
    destination = output / f'round_{completed_rounds:06d}.pt'
    if destination.exists():
        raise FileExistsError('immutable completed-round checkpoint already exists: ' + str(destination))
    fd, name = tempfile.mkstemp(dir=output, prefix='.checkpoint_')
    try:
        with os.fdopen(fd, 'wb') as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, destination)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    digest = sha256(destination)
    verify_checkpoint_file(destination, digest)
    atomic_json(destination.with_suffix('.sha256.json'), dict(sha256=digest))
    # Pointer changes only after full disk validation; latest is never a half file.
    point_checkpoint(output / 'latest.pt', destination)
    atomic_json(output / 'latest.json', dict(path=destination.name, sha256=digest,
                                           completed_rounds=completed_rounds))
    return destination


def point_checkpoint(link, target):
    link, target = Path(link), Path(target)
    temporary = link.with_name('.' + link.name + '.tmp')
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(os.path.relpath(target, link.parent))
    os.replace(temporary, link)


def load_checkpoint(path, expected, ledger):
    path = Path(path).resolve()
    receipt = path.with_suffix('.sha256.json')
    if not receipt.exists():
        raise ValueError('checkpoint digest receipt missing')
    verify_checkpoint_file(path, json.loads(receipt.read_text())['sha256'])
    state = torch.load(path, map_location='cpu', weights_only=False)
    if any(state.get(k) != v for k, v in expected.items()):
        raise ValueError('checkpoint source/config/code/recipe identity mismatch')
    ledger.assert_checkpoint_not_ahead(state['accounting']['charged'])
    if any(not torch.isfinite(t).all() for t in state['model'].values()):
        raise ValueError('checkpoint contains nonfinite model state')
    return state


def recover_latest(output, expected, ledger):
    """Recover an atomically saved checkpoint even if pointer publication crashed."""
    output = Path(output)
    candidates = sorted(output.glob('round_*.pt'), reverse=True)
    if not candidates:
        return None, None
    path = candidates[0]
    receipt = path.with_suffix('.sha256.json')
    if not receipt.exists():
        # The atomic rename completed before receipt publication. A full ZIP
        # CRC and identity validation below precedes accepting this local file.
        digest = sha256(path)
        verify_checkpoint_file(path, digest)
        state = torch.load(path, map_location='cpu', weights_only=False)
        if any(state.get(k) != v for k, v in expected.items()):
            raise ValueError('unpublished checkpoint identity mismatch')
        ledger.assert_checkpoint_not_ahead(state['accounting']['charged'])
        atomic_json(receipt, dict(sha256=digest))
    state = load_checkpoint(path, expected, ledger)
    point_checkpoint(output / 'latest.pt', path)
    atomic_json(output / 'latest.json', dict(path=path.name, sha256=sha256(path),
                                           completed_rounds=state['completed_rounds']))
    return path, state
