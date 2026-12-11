from collections import Counter

import pytest

from src.tasks.velocity.v10 import cases
from src.tasks.velocity.v10.env import V10Env
from src.tasks.velocity.v10.geometry import primitives, terrain_from_case
from src.tasks.velocity.v10.tasks import (
    P1_STAIRS_FOCUS, SHORT_STAIRS, TaskState, allocate_roles, short_stair_routes,
)


def test_focus_roles_and_short_routes():
    assert list(allocate_roles(8096, P1_STAIRS_FOCUS).values()) == [971, 243, 810, 486, 729, 4857]
    original = cases.groups('PPO')
    short = short_stair_routes(original)
    assert {r['stairs'] for r in original if r['task'] == 'S_ROUTE'} == {10, 20, 40}
    assert {r['stairs'] for r in short} == {1, 2, 3}
    assert {r['stop_mode'] for r in short} == {'walk'}
    assert len({r['group_id'] for r in short}) == len(short) == 27
    assert not {r['group_id'] for r in short}.intersection(r['group_id'] for r in original)
    for row in short:
        terrain = primitives(terrain_from_case(row))
        assert len([p for p in terrain if p.name.startswith('tread_')]) == row['stairs']
        assert next(p for p in terrain if p.name == 'platform').top == pytest.approx(.2 * row['stairs'])
        assert row['group_id'] == cases.digest({k: v for k, v in row.items() if k != 'group_id'})


def test_dedicated_slots_keep_full_route_samples_and_restore_cursors(monkeypatch):
    # Stop at the physics boundary after the real sampler and collision atlas were configured.
    from src.tasks.velocity.v10 import env as env_module

    class AtlasReady(Exception):
        pass

    def capture_atlas(terrains, origins, seed):
        assert {t.N for t in terrains if t.kind == 'stairs'} == {1, 2, 3, 10, 20, 40}
        raise AtlasReady()

    monkeypatch.setattr(env_module, '_generator', capture_atlas)
    env = V10Env.__new__(V10Env)
    with pytest.raises(AtlasReady):
        env.__init__(8096, 'P1', device='cpu', setup_enabled=True, p1_training_profile=P1_STAIRS_FOCUS)
    assert Counter(env.slot_pools)['S_ROUTE'] == 3238
    assert Counter(env.slot_pools)[SHORT_STAIRS] == 1619
    assert env.roles[-1] == 'S_ROUTE'
    full_id = env.slot_pools.index('S_ROUTE')
    expected = env._new_case(full_id)
    for _ in range(108):
        row = env._new_case(-1)
        assert row['stairs'] in (1, 2, 3) and -1.1 <= row['spawn_x'] <= -.9
        assert row['max_steps'] == cases.max_steps(row, short_stair_practice=True)
        assert row['max_steps'] < cases.max_steps(row)
    assert env.role_cursors['S_ROUTE'] == 1 and expected['stairs'] == 10
    env.control_steps = 0
    env.reset = lambda: None
    state = env.state_dict()
    next_case = env._new_case(-1)
    env.load_state_dict(state)
    assert env._new_case(-1) == next_case
    env.p1_training_profile = None
    with pytest.raises(ValueError, match='profiles'):
        env.load_state_dict(state)


def test_short_route_ends_two_meters_after_actual_handoff():
    row = short_stair_routes(cases.groups('D3'))[0]
    s = TaskState(row, 'P1', -1, setup_enabled=True, short_stair_practice=True)
    front = .2 * row['stairs']
    assert s.phase == 'CLIMB' and not s.top_latched
    s.advance(front, True, False)
    assert s.advance(front, True, False)['top'] and s.phase == 'SETUP'
    for _ in range(4):
        assert not s.advance(front+.05, True, False, setup_ready=True)['handoff']
    assert s.advance(front+.05, True, False, setup_ready=True)['handoff']
    assert not s.advance(front+2.01, False, False)['finished']
    assert s.advance(front+2.06, False, False)['finished']


def test_both_meters_graded_and_short_endpoint_cannot_leak_to_formal_suite():
    from src.tasks.velocity.v10.evaluation import EpisodeMetrics, grade_case
    from src.tasks.velocity.v10.setup_policy import PROTOCOL
    case = dict(short_stair_routes(cases.groups('D3'))[0], case_sha256='practice', max_steps=400,
                transition_protocol=PROTOCOL)
    def frame(phase, x, **events):
        return dict(phase=phase, command=.3, position=[x,0.], v_body=[.3,0.], v_world=[.3,0.],
                    roll_deg=0., pitch_deg=0., clearance=.4, safe_support=[True]*4,
                    stable=False, **events)
    trace = [frame('CLIMB', .2, top_event=True)]
    trace += [frame('SETUP', .2+i*.05, setup_ready=True, handoff_event=i==4) for i in range(5)]
    trace += [frame('POST_WALK', .4+.006*i) for i in range(1, 335)]
    metrics = EpisodeMetrics(case, short_stair_practice=True)
    for row in trace:
        metrics.update(row)
    score = metrics.finish()
    assert score['passed'] and set(score['windows']) == {'first_meter','post_meter'}
    assert 'missing_net_distance' in grade_case(case,trace[:-2],completed=True,short_stair_practice=True)['reasons']
    for row in trace[-150:]:
        row['v_body'][0] = .8
    assert grade_case(case,trace,completed=True,short_stair_practice=True)['reasons'] == ['walk_quality:post_meter']
    # Formal grading takes its distance from the protocol even for a row carrying an extra flag.
    formal = dict(case, stairs=10, short_stair_practice=True)
    assert 'missing_net_distance' in grade_case(formal,trace,completed=True)['reasons']


@pytest.mark.parametrize('options', [
    dict(course='D3'), dict(course='P1', cases=[]), dict(course='P1', case_pool=[]),
    dict(course='P1', setup_tail_only=True), dict(course='P1', domain=object()),
])
def test_training_profile_excludes_evaluations_and_other_courses(options):
    with pytest.raises(ValueError, match='full setup handoff'):
        V10Env(setup_enabled=True, p1_training_profile=P1_STAIRS_FOCUS, **options)
