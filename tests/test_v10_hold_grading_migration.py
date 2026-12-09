import json

import pytest

from src.tasks.velocity.v10 import dynamic_execution, grading_migration
from src.tasks.velocity.v10.checkpoint import atomic_json, sha256


def test_hold_grading_migration_is_explicit_repeatable_and_exact(tmp_path, monkeypatch):
    migration = grading_migration
    paths = {name: tmp_path / relative for name, (relative, _) in migration.ORIGINS.items()}
    controller = tmp_path / 'dynamic_N8096/controller_state.json'
    prior = dict(status='stopped', operations={'entry_P1': {'status': 'failed'}},
                 p0_checkpoint=str(paths['checkpoint']), ppo_checked=[])
    atomic_json(controller, prior)
    for name, path in paths.items():
        if name == 'prior_controller':
            continue
        atomic_json(path, {'code_sha256': migration.OLD_SOURCE, 'transition': {}})
    origins = {name: (str(path.relative_to(tmp_path)), sha256(controller if name == 'prior_controller' else path))
               for name, path in paths.items()}
    monkeypatch.setattr(migration, 'ORIGINS', origins)
    monkeypatch.setattr(migration, 'code_fingerprint', lambda: 'new-source')
    monkeypatch.setattr(dynamic_execution, 'validate_execution_profile',
                        lambda path, **kwargs: json.loads(path.read_text()))
    monkeypatch.delenv('A2_P1_HOLD_GRADING_SOURCE', raising=False)
    with pytest.raises(ValueError, match='intended destination'):
        migration.prepare(tmp_path)
    monkeypatch.setenv('A2_P1_HOLD_GRADING_SOURCE', 'new-source')
    assert migration.prepare(tmp_path, check_only=True)['migration_required']
    assert not paths['prior_controller'].exists()
    profile = migration.prepare(tmp_path)
    assert migration.prepare(tmp_path) == profile
    assert sha256(controller) == sha256(paths['prior_controller'])
    ref = profile['transition']['grading_migration']
    assert migration.validate_ref(ref)['checkpoint']['sha256'] == origins['checkpoint'][1]
    atomic_json(paths['prior_controller'], {})
    with pytest.raises(ValueError, match='evidence changed: prior_controller'):
        migration.validate_ref(ref)
