"""CPU checks for the fixed V3 course, including asynchronous changes of plan."""
from collections import Counter, defaultdict
from copy import deepcopy
import random

import pytest

from src.tasks.velocity.multiskill import cases, curriculum_v2 as v2, curriculum_v3 as v3
from src.tasks.velocity.multiskill.env import MultiskillEnv
from src.tasks.velocity.multiskill.spec import Curriculum, role_counts
from src.tasks.velocity.multiskill.tasks import TaskState
from test_multiskill_v2_curriculum import dev_report, simulate


PROFILE = 'recovery-v3'


def lesson(role, i, **kwargs):
    return cases.training_case(role, rng=random.Random(i), index=i, training_profile=PROFILE, **kwargs)


def ground(c):
    t = c['terrain']
    return t['kind'], t['slope_deg']


def test_role_allocation_and_long_running_episodes():
    closed = role_counts(8096, training_profile=PROFILE)
    opened = dict(v3.initial_unlocks(), DOWN=True)
    assert closed == dict(UP=1216, FORWARD=640, BACKWARD=2432, LATERAL=1024, TURN=1024,
                          TRANSITION=480, COMPOUND=512, STOP=512, STAND=256, DOWN=0)
    assert role_counts(8096, training_profile=PROFILE, unlocks=opened) == dict(closed, BACKWARD=1824, DOWN=608)
    for n in (6, 24, 4096, 8096):
        for unlocks in (None, opened):
            assert sum(role_counts(n, training_profile=PROFILE, unlocks=unlocks).values()) == n
        for stage in ('B', 'C'):
            assert role_counts(n, stage, training_profile=PROFILE) == role_counts(n, stage, training_profile='recovery-v2')
    env = MultiskillEnv.__new__(MultiskillEnv)
    env.training_profile, env.num_envs, env.fixed_cases = PROFILE, 8096, None
    env.role_cursors, env.rng, env.training_round = {}, random.Random(42), 924
    env.curriculum = Curriculum(training_profile=PROFILE).environment_config()
    env._allocate_roles()
    old_plan = env.roles.copy()
    index = old_plan.index('LATERAL')
    for _ in range(4):
        assert env._new_case(index)['direction'] == 'LEFT'
    assert env._new_case(index+1)['direction'] == 'RIGHT'
    state = TaskState(lesson('STOP', 4))
    assert state.case['stop_mode'] == 'ramp_2s'
    for _ in range(1200):
        assert not state.advance({'position':[0.,0.,.4]})['done']
    env.states = [state]
    env.reset = lambda: pytest.fail('must not interrupt running episodes')
    levels = v3.initial_levels()
    levels['LEFT'].update(streak=2, rough_percent=50)
    env.set_next_lesson_levels(levels)
    env.set_curriculum('A', skill_levels=levels, unlocks=opened)
    assert Counter((a,b) for a,b in zip(old_plan, env.roles) if a!=b) == {('BACKWARD','DOWN'):608}
    assert env.states[0] is state and state.step == 1200 and state.phase == 'HOLD'
    for _ in range(650):
        out = state.advance({'position':[0.,0.,.4]})
    assert state.step == 1850 and state.phase == 'RESTART' and out['success']


def test_standalone_ratios_and_adaptation():
    for role in ('LATERAL', 'TURN'):
        rows = [lesson(role, i) for i in range(100)]
        for parity in (0, 1):
            selected = rows[parity::2]
            sign = 1 if parity == 0 else -1
            pure = [c for c in selected if c['variant'] == 'pure']
            aux = [c for c in selected if c['variant'] == 'assisted']
            assert len(pure) == 40 and len(aux) == 10
            assert all(c['command'] == ([0., .25*sign, 0.] if role == 'LATERAL' else [0., 0., .50*sign]) for c in pure)
            assert all(c['command'] == ([.2, .20*sign, 0.] if role == 'LATERAL' else [.2, 0., .50*sign]) for c in aux)
            assert sum(c['task']=='ROUGH' for c in pure) == 8
    rows = [lesson('BACKWARD', i) for i in range(100)]
    assert Counter(c['command'][0] for c in rows) == {-.15:50, -.3:20, -.5:30}
    assert all(c['command'][0] < 0 and 'motion_segments' not in c and not c['resample_commands'] for c in rows)
    assert all(300 <= c['max_steps'] <= 400 and c['case_sha256']==cases.digest(
        {k:v for k,v in c.items() if k!='case_sha256'}) for c in rows)
    rows = [lesson('FORWARD', i) for i in range(20)]
    assert Counter(c['command'][0] for c in rows) == {.3:10, .6:10}
    assert sum(c['task']=='ROUGH' for c in rows) == 6
    course = Curriculum(training_profile=PROFILE, last_diagnostic_round=900, completed_rounds=925,
                        stage_rounds=925, last_evaluation_round=900, mastered_groups=[str(i) for i in range(29)])
    valid = dict.fromkeys(v3.DIRECTIONS, 15)
    valid.update(BACKWARD_SLOW=16, LEFT=20)
    before = course.environment_config()
    with pytest.raises(ValueError):
        course.assess_diagnostic(dict(valid, RIGHT=True), 925)
    assert not course.assess_diagnostic(valid, 925)
    assert before['skill_levels'] == v3.initial_levels()
    with pytest.raises(ValueError):
        course.assess_diagnostic(valid, 925)
    course.completed_rounds = course.stage_rounds = 950
    assert course.assess_diagnostic(valid, 950) == ['BACKWARD_SLOW', 'LEFT']
    restored = Curriculum.from_state(course.state_dict(), PROFILE)
    assert restored == course
    rows = [lesson('BACKWARD', i, skill_levels=restored.skill_levels) for i in range(100)]
    assert Counter(c['command'][0] for c in rows if c['task']=='ROUGH') == {-.15:25, -.3:10, -.5:6}
    assert v3.update_levels(restored.skill_levels, dict(valid, LEFT=11, BACKWARD_SLOW=12)) == ['LEFT']
    assert restored.skill_levels['BACKWARD_SLOW'] == dict(streak=0, rough_percent=50)
    assert restored.skill_levels['LEFT'] == dict(streak=0, rough_percent=20)
    with pytest.raises(ValueError):
        Curriculum.from_state(dict(course.state_dict(), skill_levels=v2.initial_levels()), PROFILE)


@pytest.mark.parametrize('role,n,expected', [('COMPOUND',128,16), ('LATERAL',300,10), ('TURN',300,10),
                                              ('BACKWARD',600,12), ('FORWARD',160,8)])
def test_full_cross_product_for_all_training_seeds(role, n, expected):
    seeds = defaultdict(set)
    for i in range(n):
        row = lesson(role, i)
        t = row['terrain']
        assert t['terrain_seed'] in cases.training_seed_pool(t)
        assert t['terrain_seed'] >> 56 == cases.STREAMS['train']
        seeds[(tuple(row['command']),ground(row))].add(t['terrain_seed'])
    assert len(seeds) == expected and all(len(x) == 8 for x in seeds.values())
    if role == 'COMPOUND':
        assert {cmd for cmd, _ in seeds} == set(cases.COMMANDS[8:])


def test_stationary_coverage_and_stop_clocks():
    rows = [lesson('STOP', i) for i in range(1152)]
    platform = [c for c in rows if c['terrain']['kind']=='platform']
    free = [c for c in rows if c['terrain']['kind']!='platform']
    assert len(platform) == 288 and len(free) == 864
    assert {tuple(c['command']) for c in platform} == set(cases.COMMANDS[:2])
    assert {tuple(c['command']) for c in free} == set(cases.FREE_STOP_COMMANDS)
    seeds = defaultdict(set)
    for c in rows:
        assert c['max_steps'] == (1750 if c['stop_mode']=='instant' else 1850)
        t = c['terrain']
        seeds[(ground(c), t['width'], t['height'], tuple(c['command']),c['stop_mode'])].add(t['terrain_seed'])
    assert len(seeds)==68 and all(len(s)==8 for s in seeds.values())
    stands = [lesson('STAND', i) for i in range(20)]
    assert Counter(map(ground, stands)) == {('slope',3.):8, ('slope',-3.):3, ('flat',0.):3,
                                           ('rough',0.):3, ('platform',0.):3}
    for i in (0, 1, 2, 4):
        state = TaskState(rows[i])
        phases = Counter()
        for step in range(state.max_steps):
            phases[state.phase] += 1
            out = state.advance({'position':[0.,0.,.4]})
            assert out['done'] == (step+1 == state.max_steps)
        assert out['success'] and phases['WALK']==500 and phases['HOLD']==1000 and phases['RESTART']==250
        assert phases['DECEL'] == (100 if rows[i]['stop_mode']=='ramp_2s' else 0)


def test_complete_dev_descents_and_unchanged_manifest():
    course = Curriculum(training_profile=PROFILE)
    with pytest.raises(ValueError, match='locked'):
        lesson('DOWN', 0)
    report = dev_report()
    assert cases.digest(cases.build_manifest('dev', stage='A', level=0)) == report['manifest_sha256']
    assert not course.assess_motor(dict(report,complete_suite=False))
    assert course.assess_motor(report)
    assert course.unlocks == dict(v3.initial_unlocks(), DOWN=True)
    rows = [lesson('DOWN', i, unlocks=course.unlocks) for i in range(12)]
    for n in (2,4):
        starts = [c['spawn_x']-n*.2 for c in rows if c['terrain']['N']==n]
        assert sum(x<.3 for x in starts) == sum(x>.9 for x in starts) == 3
    for row in report['summaries'].values():
        if row['task']=='DOWN':
            row.update(successes=18, passed=True)
    assert course.assess_motor(report) and course.unlocks['DOWN_LEVEL']==1
    rows = [lesson('DOWN', i, unlocks=course.unlocks) for i in range(48)]
    assert Counter(c['terrain']['rise'] for c in rows) == {.08:24, .12:24}
    assert {c['command'][0] for c in rows if c['terrain']['rise']==.12} == {-.15,-.30}


def test_plateau_timing_and_grading():
    reverse = set()
    for i in range(12):
        row = lesson('TRANSITION', i)
        for s in row['motion_segments']:
            if s['command'][0] < 0:
                reverse.add(s['command'][0])
            assert 100 <= s['end']-s['hold_start'] <= 200
            assert s['start']==0 or 25 <= s['hold_start']-s['start'] <= 50
        result = simulate(row)
        assert result['passed'] and result['valid'] and result['grading_scope']=='recovery-v3-training-lesson'
    assert reverse == {-.15,-.50}


def test_sampler_expansion_and_rejection():
    state = dict(schema='a2-multiskill-environment-v1', training_profile='recovery-v2', perception='heuristic',
                 training_round=900, curriculum=Curriculum(training_profile='recovery-v2').environment_config(),
                 episode_ids=list(range(4096)), role_cursors={k:i for i,k in enumerate(sorted(v3.OLD_CURSORS))},
                 rng=random.Random(42).getstate())
    saved = deepcopy(state)
    config = Curriculum(training_profile=PROFILE).environment_config()
    expanded = v3.migrate_sampler(state,config)
    assert state==saved and expanded['rng']==state['rng']
    assert expanded['episode_ids']==state['episode_ids'] + [-1]*4000
    assert expanded['role_cursors']==dict(state['role_cursors'], **dict.fromkeys(v3.NEW_CURSORS,0))
    for change in (dict(training_round=899),dict(training_profile='legacy'),dict(episode_ids=[0]*8096)):
        with pytest.raises(ValueError):
            v3.migrate_sampler(dict(state,**change),config)
    for key in ('LEFT','UP','COMPOUND'):
        invalid = deepcopy(expanded)
        del invalid['role_cursors'][key]
        with pytest.raises(ValueError):
            v3.validate_sampler(invalid,8096)
