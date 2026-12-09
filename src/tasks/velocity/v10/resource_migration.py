"""Narrow source bridge for the zero-sample setup stopped by old resource caps.

Weights, optimizer, RNG, elapsed time and ledgers stay byte-for-byte unchanged.
The next normal save acquires the new source identity. This is not an admission
certificate and cannot approve another model or an already learned old run.
"""
import json
import os
from pathlib import Path
import shutil

from .checkpoint import atomic_json,sha256
from .identity import code_fingerprint

ORIGIN_SOURCE='d67c02fd704f21487b8230e0aa16a19f1fe105f4075347f08e918a20433fb486'
ORIGIN_AUTH='db860ebc8dc4268c9f038476d031ad23d586fef41df3ecfcef74eecc3527beec'
SCHEMA='a2-v10-resource-gates-removed-v1'


def read(path):return json.loads(Path(path).read_text())
def bound(path):return dict(path=str(Path(path).resolve()),sha256=sha256(path))


def verify(ref):
    path=Path(ref['path'])
    if not path.is_absolute() or sha256(path)!=ref['sha256']:raise ValueError('resource migration evidence changed')
    return path


def validate_bridge(path,*,grading_migration=None):
    row=read(path)
    target_source = code_fingerprint()
    if grading_migration is not None:
        from .grading_migration import validate_ref
        migration = validate_ref(grading_migration)
        profile = read(verify(migration['original_profile']))
        if bound(path) != profile['transition']['resource_source_bridge']:
            raise ValueError('grading migration resource bridge differs from original profile')
        target_source = migration['from_code_sha256']
    if (row.get('schema')!=SCHEMA or row.get('from_code_sha256')!=ORIGIN_SOURCE
        or row.get('to_code_sha256')!=target_source or row.get('resource_enforcement')!='observe_only'):
        raise ValueError('resource source bridge identity changed')
    for key in ('original_profile','checkpoint','checkpoint_metadata','time_budget'):verify(row[key])
    return row


def check_recovery_identity(root,checkpoint,saved,expected):
    if saved==expected:return
    bridge=validate_bridge(Path(root)/'resource_source_bridge.json')
    expected_old=dict(expected,code_sha256=ORIGIN_SOURCE)
    if (saved!=expected_old or saved!=read(verify(bridge['checkpoint_metadata']))['identity']
        or sha256(checkpoint)!=bridge['checkpoint']['sha256']
        or Path(checkpoint).resolve()!=Path(root).resolve()/'latest.pt'):
        raise ValueError('setup recovery does not match the preserved zero-sample checkpoint')


def migrate(root,num_envs,*,check_only=False):
    """Caller holds controller/GPU leases for writes; check_only only reads."""
    from .dynamic_execution import build_execution_profile,fresh_sources
    from .setup_execution import AUTHORIZATION,validate_extension
    from .setup_policy import identity,PROTOCOL
    import torch

    root=Path(root).resolve();profile=root/f'execution_profile_N{num_envs}.json'
    setup=root/f'dynamic_N{num_envs}'/'setup';old=read(profile)
    if old.get('code_sha256')!=ORIGIN_SOURCE or old.get('num_envs')!=num_envs:
        raise ValueError('only the original zero-sample resource stop can migrate')
    ext=old.get('transition',{})
    if (ext.get('protocol')!=PROTOCOL or ext.get('original_teacher_sampling')!='disabled'
        or ext.get('authorization')!=dict(path=str(AUTHORIZATION.resolve()),sha256=ORIGIN_AUTH)):
        raise ValueError('original setup authorization differs')
    for path in (root/'learning_costs.jsonl',setup/'setup_costs.jsonl'):
        if not path.is_file() or path.stat().st_size:raise ValueError('resource migration requires zero learning and setup samples')
    if (root/f'dynamic_N{num_envs}'/'controller_state.json').exists() or (setup/'certificate.json').exists() or (setup/'B_opened.json').exists():
        raise ValueError('resource migration cannot discard student or acceptance progress')
    budget=read(setup/'time_budget.json')
    if budget['active_since'] is not None or budget['limit_seconds']!=7200:raise ValueError('setup time ledger must be inactive and unchanged')
    metadata=read(setup/'latest.json');checkpoint=setup/'latest.pt'
    if sha256(checkpoint)!=metadata['sha256'] or metadata['round']!=0:raise ValueError('original zero-round checkpoint changed')
    sources,physical=fresh_sources();expected=identity(num_envs,physical)
    if metadata['identity']!=dict(expected,code_sha256=ORIGIN_SOURCE):raise ValueError('setup recipe or teachers differ')
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if (state['identity']!=metadata['identity'] or state['round']!=0 or state['optimizer']['state']
        or any(state['cost'].values()) or state['consumed_seconds']>budget['consumed_seconds']):
        raise ValueError('resource migration requires a complete untrained checkpoint')
    del state
    base=build_execution_profile(profile,num_envs=num_envs,learning_ledger_path=root/'learning_costs.jsonl',
        evaluation_ledger_path=root/'evaluation_costs.jsonl',fresh=True,write=False)
    if {k:v for k,v in old.items() if k not in ('code_sha256','transition')}!={k:v for k,v in base.items() if k!='code_sha256'}:
        raise ValueError('old execution configuration differs beyond source identity')
    # Validate all unchanged teacher evidence under the current explicit authorization.
    candidate=dict(base,transition=dict(ext,authorization=bound(AUTHORIZATION),resource_enforcement='observe_only'),resource_status='monitoring_only')
    validate_extension(candidate)
    if check_only:
        return dict(migration_required=True,resource_status='monitoring_only',checkpoint=bound(checkpoint),
                    consumed_seconds=budget['consumed_seconds'],physical_samples_executed=0)
    archive=root/'resource_migrations'/f'{SCHEMA}_N{num_envs}';archive.mkdir(parents=True,exist_ok=True)
    for source,name in ((profile,'profile.json'),(setup/'latest.json','checkpoint_metadata.json'),
                        (setup/'time_budget.json','time_budget.json'),(checkpoint,'checkpoint.pt')):
        target=archive/name
        if target.exists():
            if sha256(target)!=sha256(source):raise ValueError('resource migration archive conflict')
        elif source==checkpoint:os.link(source,target)
        else:shutil.copy2(source,target)
    for name in ('result.json','resource_report.json'):
        if (setup/name).exists() and not (archive/name).exists():shutil.copy2(setup/name,archive/name)
    bridge=dict(schema=SCHEMA,from_code_sha256=ORIGIN_SOURCE,to_code_sha256=code_fingerprint(),
        resource_enforcement='observe_only',original_profile=bound(archive/'profile.json'),
        checkpoint=bound(archive/'checkpoint.pt'),checkpoint_metadata=bound(archive/'checkpoint_metadata.json'),
        time_budget=bound(archive/'time_budget.json'),historical_costs_refunded=0)
    path=setup/'resource_source_bridge.json'
    if path.exists() and read(path)!=bridge:raise ValueError('resource migration receipt conflict')
    atomic_json(path,bridge)
    candidate['transition']['resource_source_bridge']=bound(path)
    atomic_json(profile,candidate)
    return candidate
