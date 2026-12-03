"""Recovery motor lessons, checkpoint-bound progression and fixed physical acceptance."""
from dataclasses import asdict, replace
import json
import random

import pytest

from src.tasks.velocity.multiskill import cases, experiments
from src.tasks.velocity.multiskill import train as controller
from src.tasks.velocity.multiskill.evaluation import EpisodeMetrics, EvaluationCosts
from src.tasks.velocity.multiskill.spec import Curriculum, EVALUATION_SAMPLE_CAP, TrainConfig, stage_limits
from src.tasks.velocity.multiskill.tasks import TaskState
from test_multiskill_evaluation import frame

# Frozen artifact hashes and actual charged count from the legacy round-500 run.
A0_MANIFEST_SHA = '90f7b50a1ef05b33a17acae8bccdea7c01f493357c185fd21e7a7cb9960b982f'
FINAL_MANIFEST_SHA = 'a6730e8b8451b0689ec209f0652b171fd297793d3acea4fbe22de10ea6e46b05'
HISTORICAL_EVALUATION_SAMPLES = 23_472_247
MOTOR_COMMANDS = {(-.15, 0., 0.), (-.5, 0., 0.), (0., .25, 0.), (0., -.25, 0.),
                  (0., 0., .5), (0., 0., -.5)}


def foundation_report():
    groups = cases.groups('dev', 'A', 0)
    summaries = {}
    targets = []
    for g in groups:
        target = g['task'] == 'FLAT' and tuple(g['command']) in MOTOR_COMMANDS
        if target:
            targets.append(g['group_id'])
        summaries[g['group_id']] = dict(task=g['task'], denominator=20, successes=18 if target else 0,
            passed=target, invalid_count=0, threshold=.95 if g['task']=='UP' else .9)
    assert len(targets) == 6
    return dict(suite='dev', stage='A', level=0, complete_suite=True, invalid_count=0, passed=False,
                manifest_sha256=A0_MANIFEST_SHA, denominator=2400, summaries=summaries), targets


def test_motor_promotion_uses_six_real_groups_in_complete_dev_then_persists():
    report, _ = foundation_report()
    course = Curriculum(stage_rounds=600, completed_rounds=600, training_profile='recovery-v1')
    assert course.assess_motor(report)
    assert course.environment_config() == dict(stage='A', level=0, motor_level=1)
    restored = Curriculum.from_state(course.state_dict(), training_profile='recovery-v1')
    assert not restored.assess_motor(report)
    assert restored.motor_level == 1
    assert not Curriculum().assess_motor(report)


@pytest.mark.parametrize('defect', [
    'partial', 'missing_direction', 'missing_other_group', 'invalid_case', 'invalid_group',
    'short_denominator', 'failed_direction', 'inconsistent_success_count', 'different_manifest',
])
def test_motor_gate_rejects_incomplete_or_inconsistent_evidence(defect):
    report, targets = foundation_report()
    rows = report['summaries']
    row = rows[targets[0]]
    if defect == 'partial':
        report['complete_suite'] = False
    elif defect == 'missing_direction':
        del rows[targets[0]]
    elif defect == 'missing_other_group':
        del rows[next(g for g in rows if g not in targets)]
    elif defect == 'invalid_case':
        report['invalid_count'] = 1
    elif defect == 'invalid_group':
        row['invalid_count'] = 1
    elif defect == 'short_denominator':
        row['denominator'] = 19
    elif defect == 'failed_direction':
        row.update(passed=False, successes=17)
    elif defect == 'inconsistent_success_count':
        row['successes'] = 1
    elif defect == 'different_manifest':
        report['manifest_sha256'] = '0' * 64
    course = Curriculum(training_profile='recovery-v1')
    assert not course.assess_motor(report)
    assert course.motor_level == 0


def lesson(role, index, *, motor_level=0, stage='A', level=0):
    return cases.training_case(role, stage, level, random.Random(42+index), index,
        training_profile='recovery-v1', training_round=501, motor_level=motor_level)


def test_foundation_commands_and_episode_lengths_are_independent_per_lane():
    lengths = set()
    observed = {}
    for role in ('FLAT', 'ROUGH', 'DOWN'):
        commands = set()
        for i in range(32):
            c = lesson(role, i)
            commands.add(tuple(c['command']))
            lengths.add(c['training_episode_steps'])
            assert c['task'] == 'FLAT' and c['terrain']['kind'] == 'flat'
            assert not c['resample_commands'] and 'command_schedule' not in c
            assert c['max_steps'] == TaskState(c).episode_steps == c['training_episode_steps']
            assert c['case_sha256'] == cases.digest({k:v for k,v in c.items() if k != 'case_sha256'})
        observed[role] = commands
    assert 240 <= min(lengths) < max(lengths) <= 400
    assert len(lengths) > 1
    assert observed['FLAT'] == observed['ROUGH'] == set(cases.COMMANDS[:8])
    assert observed['DOWN'] == {(-.15, 0., 0.), (-.5, 0., 0.)}


def test_foundation_keeps_up_cases_and_unlocked_descent_uses_original_geometries():
    near = 0
    for i in range(32):
        legacy_up = cases.training_case('UP', 'A', 0, random.Random(42+i), i)
        up = lesson('UP', i)
        assert {k:v for k,v in up.items() if k not in ('training_profile','motor_level','case_sha256')} == {
            k:v for k,v in legacy_up.items() if k != 'case_sha256'}
        baseline = cases.training_case('DOWN', 'A', 0, random.Random(42+i), i)
        down = lesson('DOWN', i, motor_level=1)
        assert down['task'] == 'DOWN' and down['terrain'] == baseline['terrain']
        assert down['command'] == baseline['command'] == [-.15, 0., 0.]
        distance = down['spawn_x'] - down['terrain']['N'] * down['terrain']['run']
        if i % 2 == 0:
            assert .15 - 1e-9 <= distance <= .25 + 1e-9
            near += 1
        else:
            assert down['spawn_x'] == baseline['spawn_x']
        assert lesson('ROUGH', i, motor_level=1)['task'] == 'ROUGH'
    assert near == 16
    for role in ('DOWN', 'ROUGH'):
        assert lesson(role, 8, stage='B', level=1)['task'] == role


@pytest.mark.parametrize(('role', 'motor_level'), [('FLAT',0), ('ROUGH',1), ('STAND',0)])
def test_perfect_short_training_trace_completes_and_passes(role, motor_level):
    c = lesson(role, 0, motor_level=motor_level)
    clock = TaskState(c)
    metrics = EpisodeMetrics(c)
    n = c['training_episode_steps']
    # index=0 is a straight walk or stand. Construct an exact body-frame trace.
    x = c['spawn_x']
    for step in range(n):
        command = clock.command
        x += .02 * command[0]
        row = frame(clock.phase, command, position=(x, c['spawn_y'], .4))
        outcome = clock.advance(row)
        metrics.update(dict(row, physical_failure=False, task_completed=outcome['success'], timeout=outcome['timeout']))
        assert outcome['done'] == (step == n-1)
    grade = metrics.finish(completed=outcome['success'])
    assert grade['valid'] and grade['passed'], grade['reasons']


def test_formal_round_limits_and_frozen_acceptance_budget():
    legacy = TrainConfig().validate()
    recovery = replace(legacy, training_profile='recovery-v1', rounds=5000).validate()
    assert legacy.rounds == 4000 and stage_limits(legacy.training_profile)['A'] == 500
    assert recovery.rounds == 5000 and stage_limits(recovery.training_profile)['A'] == 1500
    with pytest.raises(ValueError):
        replace(recovery, rounds=4000).validate()
    plan = experiments.recovery_evaluation_budget_plan(HISTORICAL_EVALUATION_SAMPLES)
    assert plan['plans']['recovery_A']['manifest_sha256'] == A0_MANIFEST_SHA
    assert plan['plans']['final']['manifest_sha256'] == FINAL_MANIFEST_SHA
    assert plan['plans']['recovery_A']['calls'] == 10
    assert plan['max_physical_samples'] == HISTORICAL_EVALUATION_SAMPLES + plan['max_future_physical_samples']
    assert plan['passed'] and plan['max_physical_samples'] < EVALUATION_SAMPLE_CAP


def test_rebind_freezes_historical_charge_without_counting_new_evaluations_twice(tmp_path, monkeypatch):
    # Use the real durable project binding and cost journal. The full physical
    # plan and frozen manifests are covered separately above.
    monkeypatch.setattr(controller, 'identity', lambda cfg,gpu: dict(config=asdict(cfg), gpu_uuid='test'))
    def small_plan(historical):
        report = dict(historical_charged=historical, max_future_physical_samples=10000,
            max_physical_samples=10000+historical, passed=True)
        report['plan_sha256'] = cases.digest(report)
        return report
    monkeypatch.setattr(experiments, 'recovery_evaluation_budget_plan', small_plan)
    cfg = TrainConfig(training_profile='recovery-v1', rounds=5000, perception='heuristic')
    controller.bind_project(cfg, tmp_path, None, continuation=True)
    journal = EvaluationCosts(tmp_path/'evaluation_costs.jsonl')
    historical = journal.reserve(23, {})
    journal.commit(historical)
    controller.bind_project(cfg, tmp_path, None, continuation=True)
    bound = json.loads((tmp_path/'evaluation_budget.json').read_text())
    assert bound['historical_bound'] and bound['historical_charged'] == 23
    assert cases.digest({k:v for k,v in bound.items() if k != 'plan_sha256'}) == bound['plan_sha256']
    journal.reserve(41, {})
    controller.bind_project(cfg, tmp_path, None, continuation=True)
    again = json.loads((tmp_path/'evaluation_budget.json').read_text())
    assert again == bound and again['max_physical_samples'] == 10023
    assert journal.report()['charged_samples'] == 64
