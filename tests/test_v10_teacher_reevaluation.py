"""Teacher reruns exercise real dispatch/files/accounting with CPU-only children."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.tasks.velocity.v10 import dynamic_execution as d
from src.tasks.velocity.v10 import teacher_reevaluation as reeval
from src.tasks.velocity.v10.checkpoint import BudgetLedger


def tree(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}


@pytest.fixture
def failed_run(tmp_path):
    root = tmp_path / 'fresh'
    root.mkdir()
    (root / 'controller.lock').touch()  # A previous manual invocation created it.
    learning = root / 'learning_costs.jsonl'
    learning.touch()
    evaluation = root / 'evaluation_costs.jsonl'
    BudgetLedger(evaluation).charge('ALL', 20, limit=1000, kind='evaluation')
    path = root / 'execution_profile_N8096.json'
    d.build_execution_profile(path, num_envs=8096, learning_ledger_path=learning,
                              evaluation_ledger_path=evaluation, fresh=True)
    o = d.DynamicOrchestrator(root / 'dynamic_N8096', d.validate_execution_profile(path))
    key = 'teacher_admission_D1_A'
    out = o._evaluation_root() / key
    out.mkdir(parents=True)
    report = out / 'resource_report.json'
    d.atomic_json(report, {'passed': True})
    result = dict(aborted_for_teacher_failure=True, complete=False, resource_admitted=True,
                  resource_report_path=str(report), resource_report_sha256=d.file_sha(report))
    d.atomic_json(out / 'result.json', result)
    durable = o._operation_dir(key) / 'result.json'
    d.atomic_json(durable, result)
    cache = o._evaluation_root() / 'cache' / 'old_group.json'
    d.atomic_json(cache, result)
    o.state.update(status='stopped', stop_reason='teacher_capability_gap:' + key,
                   operations={key: dict(status='succeeded', attempts=1, result_sha256=d.file_sha(durable))},
                   teacher_admission={key: dict(passed=False)})
    o.persist()
    return root, path, o


def dispatch(root, path, **kwargs):
    return d.run_dynamic_execution(run_dir=root, profile_path=path, num_envs=8096,
                                    fresh=True, resume_reason='explicit CPU test rerun', **kwargs)


def test_cached_failure_is_reported_without_rerunning(failed_run, capsys):
    root, path, o = failed_run
    o.runner = lambda *a, **kw: pytest.fail('cached operation must not run a child')
    result = o._launch('teacher_admission_D1_A', ['cpu-only'],
                       o._evaluation_root() / 'teacher_admission_D1_A/result.json')
    event = json.loads(capsys.readouterr().out)
    assert event['phase'] == 'operation_result_reused'
    assert event['physical_samples_executed'] == 0
    assert event['teacher_admission_passed'] is False
    assert '--reevaluate-teachers' in event['hint']
    assert result['aborted_for_teacher_failure'] is True


def test_changed_identity_rerun_archives_every_cache_and_preserves_costs(failed_run, monkeypatch):
    root, path, o = failed_run
    for target in (path, o.state_path):
        row = d.read_json(target)
        row['code_sha256'] = 'previous-source'
        if target == path:
            row['recipe'] = 'v10-dual-teacher-dagger-ppo-v1.1'
            row.pop('scenario_encodings')
        d.atomic_json(target, row)
    old_profile = path.read_bytes()
    old_tree = tree(o.root)
    learning_before = (root / 'learning_costs.jsonl').read_bytes()
    evaluation_before = (root / 'evaluation_costs.jsonl').read_bytes()
    with pytest.raises(ValueError, match='identity/recipe mismatch'):
        dispatch(root, path, check_only=True)
    calls = []

    def run(controller, teachers_only=False):
        controller.prepare()
        assert controller.frozen['evaluation_plan']['scenario_encodings'] == ['G']
        assert controller.frozen['evaluation_plan']['max_samples'] == 855631980
        assert controller.state['evaluation_max_samples'] == 1685390840
        for suite in controller.frozen['suites'].values():
            assert all(c.get('encoding', 'G') == 'G' for c in d.read_json(suite['path'])['cases'])
        out = controller._evaluation_root() / 'teacher_admission_D1_A'
        assert not (controller._evaluation_root() / 'cache').exists()
        assert not controller.state['operations']

        def child(command, **kwargs):
            calls.append(command)
            BudgetLedger(root / 'evaluation_costs.jsonl').charge('ALL', 20, limit=1000, kind='evaluation')
            report = out / 'resource_report.json'
            d.atomic_json(report, {'passed': True})
            d.atomic_json(out / 'result.json', dict(aborted_for_teacher_failure=True,
                resource_admitted=True, resource_report_path=str(report), resource_report_sha256=d.file_sha(report)))
            return SimpleNamespace(returncode=0)

        controller.runner = child
        result = controller._launch('teacher_admission_D1_A', ['cpu-only-new-sampling'], out / 'result.json')
        return dict(passed=not result['aborted_for_teacher_failure'])

    monkeypatch.setattr(d.DynamicOrchestrator, 'run', run)
    assert dispatch(root, path, reevaluate_teachers=True)['passed'] is False
    assert calls == [['cpu-only-new-sampling']]
    archive, = (root / 'teacher_reevaluations').iterdir()
    assert (archive / path.name).read_bytes() == old_profile
    assert tree(archive / o.root.name) == old_tree
    assert (root / 'learning_costs.jsonl').read_bytes() == learning_before
    assert (root / 'evaluation_costs.jsonl').read_bytes().startswith(evaluation_before)
    assert BudgetLedger(root / 'evaluation_costs.jsonl').report()['charged'] == {'evaluation:ALL': 40}
    assert d.validate_execution_profile(path)['document']['code_sha256'] == d.code_fingerprint()
    assert d.validate_execution_profile(path)['document']['scenario_encodings'] == ['G']
    assert not (root / reeval.PENDING).exists()


def test_reevaluation_preview_is_readonly_even_with_old_identity(failed_run):
    root, path, o = failed_run
    row = d.read_json(path)
    row['code_sha256'] = 'old-source'
    d.atomic_json(path, row)
    before = tree(root)
    result = dispatch(root, path, reevaluate_teachers=True, check_only=True)
    assert result['passed'] and result['executed'] is False
    assert result['teacher_reevaluation_plan']['historical_evaluation_charged'] == {'evaluation:ALL': 20}
    assert tree(root) == before
    assert not (root / 'teacher_reevaluations').exists()


def test_reevaluation_preview_does_not_create_missing_run(tmp_path):
    root = tmp_path / 'not-created'
    result = dispatch(root, root / 'execution_profile_N8096.json', reevaluate_teachers=True, check_only=True)
    assert result['passed'] and not root.exists()


@pytest.mark.parametrize('evidence', ['charged', 'checkpoint', 'operation', 'artifact', 'pending_evaluation', 'active_capacity'])
def test_unsafe_reevaluation_is_rejected_without_archive(failed_run, evidence):
    root, path, o = failed_run
    if evidence == 'charged':
        BudgetLedger(root / 'learning_costs.jsonl').charge('D1', 1, limit=10, kind='learning')
    elif evidence == 'checkpoint':
        o.state['learning_checkpoint'] = 'D1_000000.pt'
        o.persist()
    elif evidence == 'operation':
        o.state['operations']['entry_D1'] = {'status': 'failed'}
        o.persist()
    elif evidence == 'artifact':
        d.atomic_json(o.root / 'learning/D1/checkpoint.json', {'round': 0})
    elif evidence == 'pending_evaluation':
        BudgetLedger(root / 'evaluation_costs.jsonl').reserve('unfinished', 'ALL', 20, limit=1000, kind='evaluation')
    else:
        d.atomic_json(root / 'evaluation_costs.jsonl.capacity.json', {'status': 'active'})
    before = tree(root)
    with pytest.raises(d.StopTraining, match='teacher_reevaluation_requires'):
        dispatch(root, path, reevaluate_teachers=True)
    assert tree(root) == before
    assert not (root / 'teacher_reevaluations').exists()


def test_archive_interruption_resumes_without_losing_old_evidence(failed_run, monkeypatch):
    root, path, o = failed_run
    before = tree(o.root)
    plan = reeval.plan_reevaluation(root, path, 8096)
    original = Path.rename

    def interrupted(source, target):
        if source == o.root:
            raise OSError('simulated interruption after profile move')
        return original(source, target)

    monkeypatch.setattr(Path, 'rename', interrupted)
    with pytest.raises(OSError, match='simulated interruption'):
        reeval.archive_reevaluation(root, plan, 'CPU fault injection')
    assert not path.exists() and (root / reeval.PENDING).exists()
    with pytest.raises(d.StopTraining, match='reevaluation_incomplete'):
        dispatch(root, path, check_only=True)
    monkeypatch.setattr(Path, 'rename', original)
    archive = reeval.archive_reevaluation(root, reeval.plan_reevaluation(root, path, 8096), 'continue')
    assert tree(archive / o.root.name) == before
    assert not (root / reeval.PENDING).exists()
    assert len(list((root / 'teacher_reevaluations').iterdir())) == 1


def test_active_controller_cannot_be_archived(failed_run):
    import fcntl
    root, path, o = failed_run
    with (root / 'controller.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = tree(root)
        with pytest.raises(d.StopTraining, match='another_original_or_dynamic_controller'):
            dispatch(root, path, reevaluate_teachers=True)
        assert tree(root) == before


def test_bad_new_teacher_source_does_not_archive_old_run(failed_run, monkeypatch):
    root, path, o = failed_run
    before = tree(root)

    def bad_source():
        raise ValueError('fresh teacher identity differs')

    monkeypatch.setattr(d, 'fresh_sources', bad_source)
    with pytest.raises(ValueError, match='teacher identity differs'):
        dispatch(root, path, reevaluate_teachers=True)
    assert tree(root) == before
