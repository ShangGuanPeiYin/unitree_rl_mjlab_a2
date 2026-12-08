"""Recovery V3 budget boundaries and optional read-only integration with the real V2 arm."""
from dataclasses import replace
import json
import os

import pytest
import torch

from src.tasks.velocity.multiskill import continuation, migration_v3, state
from src.tasks.velocity.multiskill.accounting import LearningBudget
from src.tasks.velocity.multiskill.evaluation import EvaluationCosts
from src.tasks.velocity.multiskill.experiments import recovery_evaluation_budget_plan
from src.tasks.velocity.multiskill.learning import MultiskillLearner, create_models
from src.tasks.velocity.multiskill.spec import Curriculum, PROJECT_SAMPLE_CAP, ROOT, TrainConfig
from src.tasks.velocity.v10.checkpoint import atomic_json, sha256

CONFIG = TrainConfig(rounds=5000, perception='heuristic', skip_teacher_evaluation=True,
                     training_profile='recovery-v3')
GPU = dict(uuid=migration_v3.GPU)
SOURCE = ROOT / 'logs/a2_multiskill/recovery_v2_N4096_heuristic_from800/arms/heuristic/round_000900_002.pt'


def test_budget(tmp_path):
    with pytest.raises(ValueError):
        replace(CONFIG, num_envs=4096).validate()
    plan = recovery_evaluation_budget_plan(34_955_252, training_profile=CONFIG.training_profile)
    assert plan['max_physical_samples'] == 384_544_652
    atomic_json(tmp_path/'continuation.json', dict(kind=continuation.KIND, arm='heuristic',
        config=vars(CONFIG), budget_offsets=migration_v3.OFFSETS))
    ledger = LearningBudget(tmp_path, CONFIG)
    assert ledger.stage_limits['A'] == 467_712_000
    assert divmod(PROJECT_SAMPLE_CAP - 351_326_208, ledger.per_round) == (3695, 364032)
    assert (ledger.stage_limits['A'] - 234_743_808) // ledger.per_round == 599
    assert 'C_reserve' not in ledger.limits({}, 'C')
    ledger.charge('full/A', PROJECT_SAMPLE_CAP - 2001 * ledger.per_round,
                  limit=PROJECT_SAMPLE_CAP, kind='learning')
    assert ledger.can_reserve(ledger.per_round, 'B')
    ledger.reserve_step('interrupted', 8096, 'B')
    ledger.reconcile_uncertain()
    assert not ledger.can_reserve(ledger.per_round, 'B')
    assert ledger.can_reserve(ledger.per_round, 'C')
    with pytest.raises(RuntimeError, match='C_reserve'):
        ledger.reserve_step('blocked', ledger.per_round, 'B')


def test_guard_and_cursor():
    c = Curriculum(training_profile='recovery-v3', completed_rounds=925, stage_rounds=925,
                   last_evaluation_round=900, last_diagnostic_round=900,
                   mastered_groups=list(map(str, range(29))), guard_stop=True)
    c.assess_diagnostic(dict.fromkeys(c.skill_levels, 16), 925)
    assert Curriculum.from_state(c.state_dict(), CONFIG.training_profile).guard_stop
    with pytest.raises(ValueError):
        c.assess_diagnostic(dict.fromkeys(c.skill_levels, 16), 925)
    bad = c.state_dict()
    del bad['guard_stop']
    with pytest.raises(ValueError):
        Curriculum.from_state(bad, CONFIG.training_profile)


@pytest.mark.skipif(os.getenv('A2_REAL_V3_IMPORT') != '1', reason='requires pinned V2 evidence and journals')
def test_real_cpu_import(tmp_path, monkeypatch):
    assert not torch.cuda.is_initialized()
    with pytest.raises(ValueError, match='pinned'):
        continuation.load_continuation(SOURCE.with_name('round_000900_000.pt'), CONFIG, GPU)
    imported = continuation.prepare_continuation(tmp_path, CONFIG, SOURCE, GPU)
    receipt = json.loads((tmp_path/'continuation.json').read_text())
    assert receipt['historical_learning'] == {'learning:full/A':116582400, 'learning:heuristic/A':234743808}
    costs = EvaluationCosts(tmp_path/'evaluation_costs.jsonl').report()
    assert (costs['charged_samples'], costs['uncertain_samples'], costs['engineering_charged_samples']) == (
        34955252, 40, 456576)
    course = Curriculum.from_state(imported['curriculum'], CONFIG.training_profile)
    assert not course.guard_stop and course.last_evaluation_round == course.last_diagnostic_round == 900
    model, _ = create_models(device='cpu', perception_arm='heuristic', training_profile=CONFIG.training_profile)
    model.load_state_dict(imported['model'])
    learner = MultiskillLearner(model)
    learner.load_state_dict(imported['learner'])
    restored = dict(imported, model=model.state_dict(), learner=learner.state_dict(), perception=model.checkpoint_metadata())
    assert migration_v3.migration_proof(restored, receipt)['passed']
    assert not migration_v3.migration_proof(dict(restored, env=dict(restored['env'], episode_ids=[0]*8096)), receipt)['passed']
    arm = tmp_path/'arms/heuristic'
    arm.mkdir(parents=True)
    local = arm/SOURCE.name
    torch.save(restored, local)
    atomic_json(local.with_suffix('.sha256.json'), dict(sha256=sha256(local)))
    monkeypatch.setattr(continuation, 'load_continuation', lambda *a: pytest.fail('accessed archived arm'))
    assert continuation.prepare_continuation(tmp_path, CONFIG, SOURCE, GPU) is None
    _, recovered = state.recover_latest(arm, state.identity(CONFIG, gpu=GPU), LearningBudget(tmp_path, CONFIG))
    assert migration_v3.migration_proof(recovered, receipt)['passed']
    with (tmp_path/'learning_costs.jsonl').open('r+b') as f:
        f.write(b'!')
    with pytest.raises(ValueError, match='prefix'):
        continuation.prepare_continuation(tmp_path, CONFIG, SOURCE, GPU)
    assert not torch.cuda.is_initialized()


def test_segment_measurements_and_bootstrap(tmp_path):
    from types import SimpleNamespace
    from scripts.verify_a2_multiskill_v3 import next_stage
    from src.tasks.velocity.multiskill import cases
    from src.tasks.velocity.multiskill.skill_metrics import SkillMeasurements
    from src.tasks.velocity.multiskill.tasks import TaskState
    assert next_stage(tmp_path) == 'run 901'
    atomic_json(tmp_path/'arms/heuristic/latest.json', dict(completed_rounds=901))
    assert next_stage(tmp_path) == 'check 901'
    lessons = [cases.training_case(role, index=i, training_profile='recovery-v3')
               for role, i in [('BACKWARD', 1), ('TRANSITION', 0), ('LATERAL', 8)]]
    env = SimpleNamespace(num_envs=3, training_profile='recovery-v3', states=list(map(TaskState, lessons)))
    metrics = SkillMeasurements(env, 6)
    info = dict(frame=dict(safe_support=torch.ones(3, 4), foot_tangent_speed=torch.zeros(3, 4),
                           in_ramp=torch.zeros(3), stable=torch.ones(3), valid_support=torch.ones(3)),
                metadata=dict(control_step=[0]*3), terminal_observation=dict(privileged=torch.ones(3, 7)))
    for step in range(2):
        env.states[1].in_ramp = bool(step)
        snapshot = metrics.snapshot(step*3, lessons)
        values = torch.zeros(3, 10, dtype=torch.double)
        values[:, :3] = torch.tensor([s.command for s in env.states])
        metrics.add(snapshot, info, values, ('start_event',))
    rollout = {}
    records = metrics.publish(rollout)
    assert sum(r['physical_samples'] for r in records.values()) == 6
    assert sum(r['completed'] + r['physical_failure'] for r in records.values()) == 0
    assert {r['segment'] for r in records.values() if r['role'] == 'TRANSITION'} == {'hold0', 'ramp'}
    assert {r['variant'] for r in records.values()} == {'pure', 'transition', 'assisted'}
