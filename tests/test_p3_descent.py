import torch
import pytest

from src.tasks.velocity.p3.course import DEFAULT, ROLES, load_course
from src.tasks.velocity.p3.rewards import descent_credit, motion_window, descent_rate, tracking
from src.tasks.velocity.p3.train import descent_gate

CFG = load_course(DEFAULT.with_name('descent.json'))


def test_pair_progression_and_harder_levels():
    stages = CFG['stages']
    assert [round(s['rise']*1000) for s in stages if s['name'].startswith('pair')] == list(range(130, 201, 5))
    assert all(max(s['levels']) >= 2 for s in stages)
    assert max(stages[-1]['levels']) == 20
    assert all(s['minimum'] % CFG['eval_interval'] == 0 for s in stages)


def test_support_credit_requires_front_follow_and_real_contact():
    levels = torch.tensor([2])
    prior = torch.zeros(1,4,dtype=torch.long)
    feet = torch.zeros(1,4,3)
    feet[:,:,2] = .232
    z = torch.full((1,4), .2)
    rear = torch.tensor([[False,False,True,True]])
    best, gain = descent_credit(feet, rear, z, levels, .2, prior)
    assert gain.item() == pytest.approx(.30)
    assert best.min() == 0
    # No reward for repeated hits or a swinging foot above the contact surface.
    feet[:,:2,2] = .432
    all_feet = torch.ones_like(rear)
    assert descent_credit(feet, all_feet, z, levels, .2, best)[1].item() == 0
    feet[:,:2,2] = .232
    best, gain = descent_credit(feet, all_feet, z, levels, .2, best)
    assert gain.item() == pytest.approx(.70)
    assert best.min() == 1


def test_stall_window_ignores_rocking_and_flat_motion():
    marker = torch.ones(2)
    ticks = torch.zeros(2,dtype=torch.long)
    for x in [.94, 1., .94, .91]:
        marker, ticks, stalled = motion_window(torch.full((2,),x), marker, ticks,
                                               torch.tensor([True,False]),3)
    assert stalled.tolist() == [True, False]
    assert ticks.tolist() == [3,0]


def test_zero_motion_is_negative_and_reach_and_impact_cost_reward():
    cfg = CFG['rewards']
    c = torch.tensor([[-.32,0.,0.]]).repeat(4,1)
    v = c[:,:2].clone()
    v[0] = 0
    base, _, _ = tracking(c, v, torch.zeros(4), cfg)
    feet = torch.zeros(4,4,3)
    feet[2,:2,0] = .5
    feet[2,:2,2] = .2
    rate = base + descent_rate(cfg,c,v[:,0]*.02,torch.zeros(4,3),torch.zeros(4),
                               feet,torch.zeros(4,3),torch.tensor([0,0,0,1]))
    assert rate[0] < 0 < rate[1]
    assert rate[1] > rate[2] and rate[1] > rate[3]


def test_hard_group_failure_blocks_promotion_even_with_good_average():
    row = dict(episodes=100, success=100)
    tasks = {k:row.copy() for k in ROLES}
    d = tasks['descend']
    d.update(progress=1., stalled=0, success=95,
             by_level={'1':row, '2':dict(episodes=10, success=5)})
    def gate():
        return descent_gate(dict(tasks=tasks), CFG['transfer'], dict(levels=[1,2],delay_ms=0))
    assert not gate()['passed']
    d['by_level']['2']['success'] = 8
    assert gate()['passed']
    tasks['reverse']['success'] = 0
    assert not gate()['passed']
