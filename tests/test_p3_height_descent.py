import copy
import json

import pytest
import torch

from src.tasks.velocity.p3.course import DEFAULT, ROLES, load_course
from src.tasks.velocity.p3.rewards import height_reward, reward
from src.tasks.velocity.p3.train import descent_gate
from src.tasks.velocity.v10.geometry import primitives, terrain_from_case, query_local

CFG = load_course(DEFAULT.with_name('height_descent.json'))


def test_fixed_lengths_progressive_height_and_budget(tmp_path):
    stages = CFG['stages']
    assert sum(s['rounds'] for s in stages) == 5000
    assert [s['rise'] for s in stages] == [.10, .12, .14, .16, .18, .20, .20, .20]
    assert [s['delay_ms'] for s in stages] == [0]*6 + [5, 10]
    assert all(s['levels'] == [5, 10, 20] for s in stages)
    path = tmp_path/'bad.json'
    path.write_text(json.dumps(dict(CFG, solid_stairs=False)))
    with pytest.raises(ValueError):
        load_course(path)


def test_solid_preserves_exposed_heightmap_and_old_default():
    case = dict(task='S_ROUTE', stairs=10, rise=.12, width=1.2)
    old = terrain_from_case(case)
    new = terrain_from_case(dict(case, solid_stairs=True))
    assert all(p.thickness == .01 for p in primitives(old) if p.top > 0)
    assert all(p.thickness == p.top for p in primitives(new) if p.top > 0)
    xy = torch.tensor([[.1, 0], [.3, 0], [1.9, 0], [2.2, 0]])
    assert torch.equal(query_local(xy, old)[0], query_local(xy, new)[0])


def test_flat_reward_keeps_failure_event():
    z = torch.zeros(2)
    zz = torch.zeros(2, 3)
    b = z.bool()
    args = (zz, b, zz[:, :2], zz, zz, zz, zz, z, z, z, z, z, b, torch.tensor([True, False]))
    old = load_course(DEFAULT.with_name('long_descent.json'))
    for a, c in zip(reward(old['rewards'], *args), reward(CFG['rewards'], *args)):
        assert torch.equal(a, c)


def test_six_terms_and_no_completion_bonus_for_sliding():
    z = torch.zeros(1)
    def score(v=.3, ticks=0, contact=True, passed=False, failed=False, steps=0, slip=0.):
        return height_reward(CFG['height_reward'], torch.tensor([[-.3, 0., 0.]]),
                             torch.tensor([[-v, 0.]]), z, .1, z,
                             torch.full((1, 4), steps), torch.full((1, 4), contact),
                             z+ticks, torch.full((1, 4), slip), z+passed, (z+failed).bool()).item()
    baseline = score()
    assert baseline > score(.7)
    assert score(steps=1) - baseline == pytest.approx(1.)
    assert score(passed=True) - baseline == pytest.approx(8.)
    assert score(failed=True, steps=1) - baseline == pytest.approx(-10.)
    assert score(ticks=2, contact=False) == baseline
    assert score(ticks=3, contact=False) < baseline
    assert score(slip=.4) < baseline


def test_delayed_gate_rejects_bad_cohort_and_false_completions():
    tasks = {k: dict(episodes=100, success=100, promotion_success=100) for k in ROLES}
    groups = {str(n): dict(episodes=100, success=100, completed=100, penetration=0)
              for n in (5, 10, 20)}
    tasks['descend']['by_level'] = groups
    report = dict(tasks=tasks, by_delay=dict(nominal=copy.deepcopy(tasks), delayed=tasks))
    def gate():
        return descent_gate(report, CFG['transfer'], CFG['stages'][-1], final=True)
    assert gate()['passed']
    groups['20']['success'] = 84
    assert not gate()['passed']
    groups['20']['success'] = 85
    assert gate()['passed']
    groups['10']['penetration'] = 1
    assert not gate()['passed']


def test_replay_matches_async_slot_and_excludes_reset(tmp_path):
    from src.tasks.velocity.p3.train import save_replay

    slots = torch.tensor([5, 11])
    commands = torch.tensor([[-.25, 0., 0.], [-.35, 0., 0.]])
    frames = [torch.tensor([[50+t], [110+t]]) for t in range(5)]
    def report(slot, length, duration):
        return dict(ids=torch.tensor([slot]), levels=torch.tensor([length]),
                    steps=torch.ones(1, 4), under=torch.tensor([.1]),
                    duration=torch.tensor([duration]), completed=torch.tensor([True]),
                    success=torch.tensor([True]))
    path = tmp_path/'replay.pt'
    save_replay(path, [report(11, 10, 2), report(5, 5, 5)], slots, commands, frames)
    clips = torch.load(path, weights_only=True)
    assert clips[10]['trajectory'].flatten().tolist() == [110, 111]
    assert torch.equal(clips[10]['command'], commands[1])
    assert clips[5]['trajectory'].flatten().tolist() == list(range(50, 55))
