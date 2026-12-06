"""Directional training, grading and independent recovery-v2 progression."""
from collections import Counter, defaultdict
from copy import deepcopy
import random

import pytest

from src.tasks.velocity.multiskill import cases, curriculum_v2 as v2
from src.tasks.velocity.multiskill.evaluation import EpisodeMetrics
from src.tasks.velocity.multiskill.spec import Curriculum, TrainConfig, role_counts
from src.tasks.velocity.multiskill.tasks import TaskState
from test_multiskill_evaluation import frame


PROFILE = 'recovery-v2'


def lesson(role, index, level=0, unlocks=None, stage='A', terrain_level=0):
    return cases.training_case(role, stage, terrain_level, random.Random(164+index), index,
                               training_profile=PROFILE, skill_levels=dict.fromkeys(v2.DIRECTIONS, level),
                               unlocks=unlocks)


def test_lane_allocation_and_independent_standing():
    TrainConfig(training_profile=PROFILE, rounds=5000, num_envs=4096).validate()
    counts = role_counts(4096, training_profile=PROFILE)
    assert {k:v for k,v in counts.items() if v} == dict(
        UP=819, FORWARD=328, BACKWARD=819, LATERAL=614, TURN=614, TRANSITION=492, STOP=287, STAND=123)
    unlocks = dict(v2.initial_unlocks(), DOWN=True, FORWARD=True, LATERAL=True, TURN=True)
    allocated = role_counts(4096, training_profile=PROFILE, unlocks=unlocks)
    assert allocated['DOWN'] == 410 and allocated['BACKWARD'] == 409
    assert (allocated['FORWARD'], allocated['ROUGH_FORWARD']) == (230, 98)
    assert (allocated['TURN'], allocated['ROUGH_TURN']) == (430, 184)
    assert (allocated['LATERAL'], allocated['ROUGH_LATERAL']) == (430, 184)
    for n in (6, 24, 4096, 8096):
        for stage in ('A', 'B', 'C'):
            assert sum(role_counts(n, stage, training_profile=PROFILE, unlocks=unlocks).values()) == n
    for role in ('STOP', 'STAND'):
        for i in range(35):
            c = lesson(role, i)
            assert c['task'] == c['skill'] == role
            assert c['max_steps'] == cases.max_steps(c) if role=='STOP' else 300 <= c['max_steps'] <= 400


def test_directional_commands_balance_and_replay():
    for role, pair in [('LATERAL', ('LEFT','RIGHT')), ('TURN', ('TURN_LEFT','TURN_RIGHT'))]:
        rows = [lesson(role, i, level=2) for i in range(100)]
        assert Counter(c['skill'] for c in rows) == dict.fromkeys(pair, 50)
        for skill in pair:
            selected = [c for c in rows if c['skill']==skill]
            assert sum(c['skill_level']==2 for c in selected) == 30
            assert sum(c['skill_level']<2 for c in selected) == 10
            assert sum(c['skill_level']==4 for c in selected) == 10
            for c in selected:
                assert c['command'] == v2.command_for(c['skill'], c['skill_level'])
                assert c['case_sha256'] == cases.digest({k:v for k,v in c.items() if k != 'case_sha256'})
                assert 300 <= c['max_steps'] <= 400
    rows = [lesson('BACKWARD', i, level=1) for i in range(100)]
    assert Counter(c['command'][0] for c in rows) == {.30:40, -.15:40, -.50:20}
    for c in rows:
        if 'motion_segments' in c:
            s0, s1 = c['motion_segments']
            assert s0['end'] == 50 and s1['hold_start'] == 100
            assert s1['command'][0] == -.15 and 300 <= s1['end'] <= 400


def test_v2_rough_seed_rotation_covers_every_command_without_parity_alias():
    by_command = defaultdict(set)
    for i in range(8 * 12 * 4):
        c = lesson('ROUGH', i, stage='B', terrain_level=1)
        t = c['terrain']
        if t['kind'] == 'rough':
            by_command[(tuple(c['command']),t['amplitude'])].add(t['terrain_seed'])
    assert len(by_command) == 24 and all(len(seeds) == 8 for seeds in by_command.values())
    with pytest.raises(ValueError, match='locked'):
        lesson('ROUGH_TURN', 0)
    with pytest.raises(ValueError, match='locked'):
        lesson('DOWN', 0)


def test_five_unique_diagnostics_promote_independently_and_persist():
    course = Curriculum(training_profile=PROFILE, completed_rounds=825, stage_rounds=825)
    before = course.environment_config()
    manifest = v2.diagnostic_manifest(course.skill_levels)
    assert manifest == v2.diagnostic_manifest(course.skill_levels)
    assert len(manifest) == len({c['case_sha256'] for c in manifest}) == 100
    assert Counter(c['skill'] for c in manifest) == dict.fromkeys(v2.DIRECTIONS, 20)
    assert all(c['suite']=='diagnostic' and c['max_steps']==1000 and c['task']=='FLAT' for c in manifest)
    assert not ({g['group_id'] for g in cases.groups('dev','A',0)} & {c['group_id'] for c in manifest})
    successes = dict.fromkeys(v2.DIRECTIONS, 15)
    successes.update(BACKWARD=16, LEFT=20)
    with pytest.raises(ValueError):
        course.assess_diagnostic(dict(successes, RIGHT=21), 825)
    assert course.assess_diagnostic(successes, 825) == ['BACKWARD','LEFT']
    assert before['skill_levels'] == v2.initial_levels()
    course = Curriculum.from_state(course.state_dict(), PROFILE)
    assert course.skill_levels == dict(v2.initial_levels(), BACKWARD=1, LEFT=1)
    assert course.qualifying_streak == 0 and course.last_evaluation_round == -1
    with pytest.raises(ValueError):
        course.assess_diagnostic(successes, 825)
    for n in (850,875,900,925):
        course.completed_rounds = n
        course.assess_diagnostic(successes, n)
    assert course.skill_levels['BACKWARD'] == 4 and course.skill_levels['RIGHT'] == 0
    assert not {'skill_levels','unlocks','mastered_groups','guard_stop'} & set(Curriculum().state_dict())
    with pytest.raises(ValueError):
        Curriculum.from_state(dict(course.state_dict(), skill_levels={}), PROFILE)


def dev_report():
    summaries = {}
    for g in cases.groups('dev','A',0):
        n = 0
        if g['task']=='FLAT':
            n = [18,18,16,0,16,15,16,16,0,0,0,0][cases.COMMANDS.index(tuple(g['command']))]
        summaries[g['group_id']] = dict(task=g['task'], successes=n, denominator=20,
                                       invalid_count=0, passed=n>=18)
    return dict(stage='A', level=0, suite='dev', complete_suite=True, summaries=summaries,
                manifest_sha256='90f7b50a1ef05b33a17acae8bccdea7c01f493357c185fd21e7a7cb9960b982f',
                invalid_count=0, denominator=2400)


def test_complete_development_unlocks_only_eligible_terrains():
    course = Curriculum(training_profile=PROFILE)
    report = dev_report()
    invalid = deepcopy(report)
    invalid['summaries'].pop(next(iter(invalid['summaries'])))
    assert not course.assess_motor(invalid)
    assert not course.assess_motor(dict(report, complete_suite=False))
    assert not course.assess_motor(dict(report, manifest_sha256='bad'))
    assert not course.assess_motor(dict(report, invalid_count=1))
    assert course.unlocks == v2.initial_unlocks()
    assert course.assess_motor(report)
    assert course.unlocks == dict(v2.initial_unlocks(), FORWARD=True, DOWN=True, TURN=True)
    assert not course.assess_motor(report)
    for row in report['summaries'].values():
        if row['task']=='DOWN':
            row.update(successes=18, passed=True)
    assert course.assess_motor(report)
    assert course.unlocks['DOWN_LEVEL'] == 1
    assert not course.assess_motor(report)
    rises = [lesson('DOWN', i, unlocks=course.unlocks)['terrain']['rise'] for i in range(20)]
    assert Counter(rises) == {.08:10, .12:10}
    assert course.qualifying_streak == 0


def simulate(case, damaged_segment=None, corrupt_ramp=False):
    state = TaskState(case)
    metric = EpisodeMetrics(case)
    x, y = case['spawn_x'], case['spawn_y']
    for step in range(case['max_steps']):
        cmd = state.command.copy()
        if corrupt_ramp and state.in_ramp:
            cmd[0] += .01
        actual = [0.,0.,0.] if state.segment_index == damaged_segment else cmd
        x += .02*actual[0]
        y += .02*actual[1]
        sample = frame(state.phase, actual, position=[x,y,.4])
        sample.update(command=cmd,request=cmd)
        outcome = state.advance(sample)
        metric.update(sample)
        assert outcome['done'] == (step+1==case['max_steps'])
    return metric.finish(completed=outcome['success'])


@pytest.mark.parametrize('role,index', [('TRANSITION',i) for i in range(12)] + [('BACKWARD',0),('BACKWARD',2)])
def test_training_only_independent_motion_segments(role, index):
    case = lesson(role, index)
    result = simulate(case)
    assert result['passed'] and result['valid'], result['reasons']
    assert result['grading_scope'] == 'recovery-v2-training-lesson'
    if 'motion_segments' in case:
        assert len(result['segments']) == len(case['motion_segments'])
        for segment, schedule in zip(result['segments'], case['motion_segments'], strict=True):
            assert segment['scored'] == schedule['end'] - schedule['hold_start'] - 25


def test_transition_cannot_hide_missing_direction_or_incorrect_ramp():
    case = lesson('TRANSITION', 4)
    result = simulate(case, damaged_segment=1)
    assert not result['passed'] and 'missing_directional_motion:WALK' in result['reasons']
    assert result['segments'][0]['actual'][1] > 0 and result['segments'][1]['actual'][1] == 0
    assert 'command_timing:WALK' in simulate(case, corrupt_ramp=True)['reasons']
    # Training-only metadata cannot shorten the frozen evaluation clock.
    fake = dict(case, suite='dev')
    assert TaskState(fake).episode_steps == EpisodeMetrics(fake).expected_steps == 1000
    assert TaskState(fake).motion_segments is EpisodeMetrics(fake).motion_segments is None
