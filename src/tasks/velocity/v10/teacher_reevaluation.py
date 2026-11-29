"""Explicit pre-learning teacher reruns; preserve evidence and charged samples."""
from datetime import datetime, timezone
from pathlib import Path
import uuid

from .checkpoint import BudgetLedger
from .orchestration import StopTraining, atomic_json, read_json

PENDING = 'teacher_reevaluation_pending.json'


def _report(path):
    # BudgetLedger.report opens with a+, so do not instantiate it for a missing
    # ledger during a --mode check preview.
    if path.exists():
        return BudgetLedger(path).report()
    return dict(charged={}, executed={}, uncertain={}, pending=[], updated={})


def plan_reevaluation(root, profile_path, num_envs):
    """Read-only eligibility check, also used before archiving under both locks."""
    root = Path(root).resolve()
    profile_path = Path(profile_path).resolve()
    if profile_path != root / f'execution_profile_N{num_envs}.json':
        raise ValueError('teacher reevaluation requires the standard fresh profile path')
    learning = root / 'learning_costs.jsonl'
    report = _report(learning)
    if any(report.values()) or Path(str(learning) + '.dynamic_latest.json').exists():
        raise StopTraining('teacher_reevaluation_requires_no_learning_progress')
    evaluation = root / 'evaluation_costs.jsonl'
    costs = _report(evaluation)
    if costs['pending']:
        raise StopTraining('teacher_reevaluation_requires_evaluation_accounting_recovery')
    lease_path = Path(str(evaluation) + '.capacity.json')
    if lease_path.exists() and read_json(lease_path).get('status') == 'active':
        raise StopTraining('teacher_reevaluation_requires_released_evaluation_capacity')
    if profile_path.exists():
        profile = read_json(profile_path)
        if (profile.get('start_mode') != 'fresh' or profile.get('origin_checkpoint') is not None
                or any(profile.get('origin_rounds', {}).values())
                or any(profile.get('accounting_origin', {}).values())):
            raise StopTraining('teacher_reevaluation_requires_fresh_prelearning_profile')
    run = root / f'dynamic_N{num_envs}'
    state_path = run / 'controller_state.json'
    if state_path.exists():
        state = read_json(state_path)
        learned = ('learning_checkpoint', 'accepted_dagger', 'p0_checkpoint', 'last_passed_ppo',
                   'gates', 'finals', 'certificates', 'courses')
        if (any(state.get(k) for k in learned)
                or any(not k.startswith('teacher_admission_') for k in state.get('operations', {}))):
            raise StopTraining('teacher_reevaluation_requires_no_learning_progress')
    if (run / 'learning').exists() and any((run / 'learning').rglob('*')):
        raise StopTraining('teacher_reevaluation_requires_no_learning_artifacts')
    pending = root / PENDING
    if pending.exists() and read_json(pending).get('num_envs') != num_envs:
        raise StopTraining('finish_pending_teacher_reevaluation_with_original_num_envs')
    return dict(num_envs=num_envs, entries=[p.name for p in (profile_path, run) if p.exists()],
                evaluation_ledger=str(evaluation), learning_ledger=str(learning),
                historical_evaluation_charged=costs['charged'], historical_costs_refunded=0)


def archive_reevaluation(root, plan, reason):
    """Caller holds parent-controller and GPU locks. Renames are crash-resumable.

    Move the entire evaluation directory, including per-group caches, so a new
    invocation performs physics rather than merely reusing a lower-level cache.
    The shared ledgers and capacity record stay at their original paths.
    """
    root = Path(root).resolve()
    pending = root / PENDING
    if pending.exists():
        record = read_json(pending)
    else:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        record = dict(plan, schema='a2-v10-teacher-reevaluation-v1', reason=reason,
                      archive=f'teacher_reevaluations/{stamp}_{uuid.uuid4().hex[:12]}')
        atomic_json(pending, record)
    archive = root / record['archive']
    expected = {f'execution_profile_N{plan["num_envs"]}.json', f'dynamic_N{plan["num_envs"]}'}
    if (record.get('schema') != 'a2-v10-teacher-reevaluation-v1'
            or record['num_envs'] != plan['num_envs']
            or archive.resolve().parent != root / 'teacher_reevaluations'
            or not set(record['entries']) <= expected):
        raise StopTraining('invalid_pending_teacher_reevaluation')
    archive.mkdir(parents=True, exist_ok=True)
    for name in record['entries']:
        source, target = root / name, archive / name
        if target.exists():
            if source.exists():
                raise StopTraining('teacher_reevaluation_archive_conflict:' + name)
        elif source.exists():
            source.rename(target)
        else:
            raise StopTraining('teacher_reevaluation_archive_source_missing:' + name)
    atomic_json(archive / 'manifest.json', dict(record, status='archived'))
    pending.unlink()
    return archive
