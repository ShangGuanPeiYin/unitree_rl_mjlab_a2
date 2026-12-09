"""Continue the accepted 8,096-environment P0 run after the HOLD grading change.

The input profile, frozen plan, checkpoints and their receipts stay immutable.
Selection requires the operator to name the destination source fingerprint.
"""
import json
import os
from pathlib import Path

from .checkpoint import atomic_json, sha256
from .identity import code_fingerprint

OLD_SOURCE = '5d3d0e27c76f507a8e0389d95c902ad3bebf68dab1fec52f0857bd7c710ba8e1'
SCHEMA = 'a2-v10-p1-hold-grading-v1'
PROFILE = 'hold_grading_N8096.json'
ORIGINS = {
    'original_profile': ('execution_profile_N8096.json', '2efa733c7bf47363b0b129b13f10eb08634700dfbcc65b3f546aeb6f0e2378aa'),
    'prior_controller': ('grading_migration/controller_before_p1.json', '014ef958b144fb54ecb1b2264e58f0c6cbd6efd0045e40115cbf5de9d069f2a5'),
    'prior_plan': ('dynamic_N8096/frozen/execution_plan.json', '391f947b4bcd177559bba4d6c70358273865479444024389d382b72938b65b10'),
    'checkpoint_manifest': ('dynamic_N8096/learning/P0/worker_checkpoint_manifest.json','0afdc81b3329619e648f5af28c850fb612dd643d8a74cfe6928233296c6e3cf4'),
    'checkpoint': ('dynamic_N8096/learning/P0/P0_000100_boundary.pt','6376a9d87aac89e3a77c821e7e1da1c4e7de4ec37d5b4e5612505767e0a3e64c'),
    'dagger_checkpoint': ('dynamic_N8096/learning/D3/D3_001200_boundary.pt','3edb9e39786d6295d061f536e018133df2bbb0abcae5a1c81fca5f67455cbeb6'),
}


def origin_ref(root, name):
    relative, digest = ORIGINS[name]
    return dict(path=str(root / relative), sha256=digest)


def immutable_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'grading migration artifact conflict: {path}')
    else:
        atomic_json(path, value)


def validate_ref(ref):
    path = Path(ref['path'])
    if not path.is_absolute() or path.name != 'receipt.json' or path.parent.name != 'grading_migration' or sha256(path) != ref['sha256']:
        raise ValueError('grading migration receipt path or digest differs')
    root = path.parent.parent
    row = json.loads(path.read_text())
    if (row.get('schema') != SCHEMA or row.get('from_code_sha256') != OLD_SOURCE
            or row.get('to_code_sha256') != code_fingerprint()):
        raise ValueError('grading migration source differs')
    for name in ORIGINS:
        if row.get(name) != origin_ref(root, name):
            raise ValueError(f'grading migration origin differs: {name}')
    for name in ('original_profile', 'prior_controller', 'prior_plan', 'checkpoint_manifest'):
        if sha256(row[name]['path']) != row[name]['sha256']:
            raise ValueError(f'historical grading migration evidence changed: {name}')
    return row


def prepare(root, *, check_only=False):
    from .dynamic_execution import validate_execution_profile
    profile = root / PROFILE
    if profile.exists():
        return validate_execution_profile(profile, num_envs=8096)
    current = code_fingerprint()
    if os.environ.get('A2_P1_HOLD_GRADING_SOURCE') != current:
        raise ValueError('set A2_P1_HOLD_GRADING_SOURCE to the intended destination fingerprint')
    live = root / 'dynamic_N8096/controller_state.json'
    for name, (relative, digest) in ORIGINS.items():
        path = live if name == 'prior_controller' else root / relative
        if sha256(path) != digest:
            raise ValueError(f'grading migration requires the recorded P0 stop: {name}')
    prior = json.loads(live.read_text())
    if (prior['status'] != 'stopped' or prior['operations']['entry_P1']['status'] != 'failed'
            or prior['p0_checkpoint'] != origin_ref(root, 'checkpoint')['path']
            or prior.get('ppo_checked') or prior.get('ppo_resume')):
        raise ValueError('grading migration requires completed P0 and unstarted P1')
    if check_only:
        return dict(migration_required=True)
    archive = root / 'grading_migration'
    immutable_json(archive / 'controller_before_p1.json', prior)
    receipt = dict(schema=SCHEMA, from_code_sha256=OLD_SOURCE, to_code_sha256=current,
                   **{name: origin_ref(root, name) for name in ORIGINS})
    path = archive / 'receipt.json'
    immutable_json(path, receipt)
    ref = dict(path=str(path), sha256=sha256(path))
    validate_ref(ref)
    document = json.loads(Path(receipt['original_profile']['path']).read_text())
    document['code_sha256'] = current
    document['transition']['grading_migration'] = ref
    immutable_json(profile, document)
    return validate_execution_profile(profile, num_envs=8096)
