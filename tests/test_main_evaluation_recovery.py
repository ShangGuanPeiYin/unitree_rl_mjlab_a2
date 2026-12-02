"""Recovery must preserve actual failed traces, identities, and existing files."""
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('main_recovery_test', ROOT / 'scripts/recover_main_evaluation.py')
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(recovery.encoded(value))


def trace(path, case, *, failed=False):
    n = 1000
    rows = np.zeros((n, 20))
    rows[:, 1] = case['speed']
    rows[:, 2] = case['spawn_x'] + case['speed'] * .02 * np.arange(1, n+1)
    rows[:, 4] = rows[:, 6] = case['speed']
    rows[:, 10] = .4
    rows[:, 11:16] = 1
    rows[:, 19] = 1
    rows[-1, 17] = failed
    shapes = dict(requested_command=(3,), teacher_command=(3,), action_yaw=(),
        teacher_is_stairs=(), teacher_command_valid=(), action_route_error=(3,),
        yaw_next=(), foot_position_local=(4, 3), contact_raw=(4,), top_upward_force=(4,))
    shapes.update({f'failure_{name}': () for name in
        ('body_hit', 'long_hit', 'attitude', 'route_fall', 'bounds', 'timeout')})
    values = {key: np.zeros((n, *shape)) for key, shape in shapes.items()}
    np.savez_compressed(path, rows=rows, schema_version=np.asarray(2),
        schema_name=np.asarray('a2-v10-trace-v2'),
        timing=np.asarray('action=pre-step observation; measurement=post-step; first-terminal-inclusive'),
        **values)


@pytest.fixture
def run(tmp_path, monkeypatch):
    root = tmp_path / 'run'
    out = root / 'evaluation' / recovery.OPERATION
    op = root / 'operations' / recovery.OPERATION
    manifest = recovery.cases.suite('D1', 'B', 20)[:40]
    monkeypatch.setattr(recovery.cases, 'suite', lambda *_: manifest)
    monkeypatch.setattr(recovery, 'COMPLETED_GROUPS', 1)
    identity = dict(code_sha256='code', sds_sha256=recovery.spec.SDS_SHA256, rulings_sha256='rulings')
    monkeypatch.setattr(recovery, 'source_identity', lambda: identity)
    monkeypatch.setattr(recovery, 'validate_certificate', lambda _: None)
    from src.tasks.velocity.v10 import gpu_lock
    monkeypatch.setattr(gpu_lock, 'gpu_execution_lock', lambda **_: nullcontext())
    root.mkdir()
    (root / 'controller.lock').touch()
    (root.parent / 'controller.lock').touch()
    checkpoint = root / 'D1_000200_boundary.pt'
    checkpoint.write_bytes(b'original immutable checkpoint bytes')
    certificate = root / 'setup.json'
    write(certificate, {'original': 'certificate'})
    physics = {'contract': {'physics': 'same'}}
    physics['sha256'] = recovery.cases.digest(physics['contract'])
    learned = dict(checkpoint=str(checkpoint), checkpoint_sha256=recovery.sha256(checkpoint),
                   course='D1', round=200, gate_reached=True, physical_sha256=physics['sha256'])
    learning_path = root / 'operations' / recovery.LEARNING / 'result.json'
    write(learning_path, learned)
    arguments = dict(course='D1', suite='B', replicas='20', reference='candidate',
        **{'output-dir': str(out), 'device': 'cuda:0', 'model-path': str(checkpoint),
           'setup-certificate': str(certificate)})
    command = ['python', '-m', 'src.tasks.velocity.v10.eval_worker']
    for key, value in arguments.items(): command += ['--'+key, value]
    snapshot = dict(identity, worker_operation_id=recovery.OPERATION, learning_checkpoint=str(checkpoint),
        physical_sha256=physics['sha256'], setup_certificate=dict(path=str(certificate), sha256=recovery.sha256(certificate)),
        operations={recovery.OPERATION: dict(status='running', attempts=1, command=command),
                    recovery.LEARNING: dict(status='succeeded', result_sha256=recovery.sha256(learning_path))})
    write(op / 'controller_snapshot.json', snapshot)
    write(out / 'cases.json', dict(cases=manifest, sds_sha256=recovery.spec.SDS_SHA256,
                                  sha256=recovery.cases.digest(manifest)))
    write(out / 'physical_contract.json', physics)
    write(out / 'progress.json', dict(completed_groups=1, physical_samples=20000,
                                    effective_samples=20000, padding_samples=0))
    (out / 'memory_groups.jsonl').write_text(json.dumps(dict(stage='after_collection', group_offset=0,
        process_rss_bytes=100, process_peak_rss_bytes=120, host_available_bytes=1000))+'\n')
    for i, case in enumerate(manifest[:20]):
        trace(out / f'trace_{case["case_sha256"]}.npz', case, failed=i == 0)
    return root


def test_dry_run_is_read_only_and_failed_terminal_is_preserved(run):
    before = {str(p): recovery.sha256(p) for p in run.rglob('*') if p.is_file()}
    documents, summary = recovery.prepare(run)
    assert summary['successes'] == 19
    assert summary['recovered_groups'] == 1 and summary['new_physical_samples'] == 0
    caches = [v for p, v in documents.items() if p.parent.name == 'cache']
    assert len(caches) == 1 and caches[0]['results'][0]['passed'] is False
    assert 'terminal_failure' in caches[0]['results'][0]['reasons']
    assert recovery.recover(run)['applied'] is False
    assert before == {str(p): recovery.sha256(p) for p in run.rglob('*') if p.is_file()}


def test_apply_is_idempotent_preserves_original_files_and_has_honest_telemetry(run):
    original = {p: p.read_bytes() for p in run.rglob('*') if p.is_file()}
    result = recovery.recover(run, apply=True)
    assert result['applied'] and result['artifacts'] == 3
    assert all(p.read_bytes() == contents for p, contents in original.items())
    receipt = recovery.read(result['recovery_receipt'])
    assert receipt['costs_refunded'] == 0 and len(receipt['traces']) == 20
    report = recovery.read(Path(result['recovery_receipt']).with_name('resource_report.json'))
    assert report['enforcement'] == 'observe_only' and report['telemetry_complete'] is False
    assert report['gpu_total_peak_mib'] is None and 'passed' not in report
    assert recovery.recover(run, apply=True) == result


@pytest.mark.parametrize('mutation', ['checkpoint', 'manifest', 'snapshot', 'progress', 'physics', 'setup', 'learning', 'partial'])
def test_invalid_evidence_rejects_without_writes(run, mutation):
    out = run / 'evaluation' / recovery.OPERATION
    if mutation == 'checkpoint':
        (run / 'D1_000200_boundary.pt').write_bytes(b'changed model')
    elif mutation == 'setup':
        write(run / 'setup.json', {'changed': True})
    elif mutation == 'partial':
        next(out.glob('trace_*.npz')).unlink()
    else:
        paths = dict(manifest=out/'cases.json', progress=out/'progress.json', physics=out/'physical_contract.json',
                     snapshot=run/'operations'/recovery.OPERATION/'controller_snapshot.json',
                     learning=run/'operations'/recovery.LEARNING/'result.json')
        path = paths[mutation]; data = recovery.read(path)
        if mutation == 'manifest': data['cases'][0]['speed'] += .1
        elif mutation == 'progress': data['effective_samples'] -= 1
        elif mutation == 'physics': data['contract']['physics'] = 'different'
        elif mutation == 'snapshot': data['code_sha256'] = 'different'
        else: data['round'] = 199
        write(path, data)
    with pytest.raises(ValueError): recovery.recover(run, apply=True)
    assert not (out.parent/'cache').exists()
    assert not (run/'operations'/recovery.OPERATION/'trace_recovery').exists()


def test_existing_cache_conflict_rejects_before_receipt_creation(run):
    documents, _ = recovery.prepare(run)
    cache = next(path for path in documents if path.parent.name == 'cache')
    write(cache, {'unrelated': 'existing evidence'})
    with pytest.raises(ValueError, match='conflicts'): recovery.recover(run, apply=True)
    assert recovery.read(cache) == {'unrelated': 'existing evidence'}
    assert not (run/'operations'/recovery.OPERATION/'trace_recovery').exists()


def test_trace_cannot_continue_after_a_terminal(run):
    out = run/'evaluation'/recovery.OPERATION
    path = next(out.glob('trace_*.npz'))
    with np.load(path, allow_pickle=False) as data: values = dict(data)
    values['rows'][10,17] = 1
    np.savez_compressed(path, **values)
    case_id = path.stem.removeprefix('trace_')
    case = next(c for c in recovery.read(out/'cases.json')['cases'] if c['case_sha256'] == case_id)
    with pytest.raises(ValueError, match='continues after'): recovery.grade_trace(path, case)
