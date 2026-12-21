import copy
import json
from types import SimpleNamespace

import pytest
import torch

from src.tasks.velocity.p3.course import DEFAULT, DESCEND, ROLES, load_course
from src.tasks.velocity.p3.env import monitor_rear
from src.tasks.velocity.p3.rewards import descent_rate
from src.tasks.velocity.p3.train import descent_gate, summarize

CFG = load_course(DEFAULT.with_name('long_descent.json'))


def test_long_course():
    stages = CFG['stages']
    assert [s['levels'] for s in stages] == [
        [5, 7], [5, 7, 8], [5, 8, 10], [5, 10, 15], [5, 10, 15, 20],
        [5, 10, 20], [5, 10, 20]]
    assert [s['rounds'] for s in stages] == [500, 500, 800, 800, 1000, 600, 800]
    assert [s['delay_ms'] for s in stages] == [0]*5 + [5, 10]
    assert all(s['rise'] == .2 for s in stages)
    assert CFG['transfer']['promotion_velocity_rmse'] == .15
    assert CFG['flat_limits']['velocity_rmse'] == .1
    assert 'down_overspeed' not in load_course(DEFAULT.with_name('descent.json'))['rewards']


@pytest.mark.parametrize('bad', ['tau', 'five', 'missing'])
def test_invalid_course(tmp_path, bad):
    cfg = copy.deepcopy(CFG)
    if bad == 'tau':
        cfg['rewards']['vertical_tau'] = 0.
    elif bad == 'five':
        cfg['stages'][0]['levels'] = [7]
    else:
        del cfg['rewards']['vertical_peak']
    path = tmp_path/'bad.json'
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        load_course(path)


def rate(speed=.3, filtered=-.3, vz=-.3, rear=False, rise=.2):
    return descent_rate(
        CFG['rewards'], torch.tensor([[-.3, 0., 0.]]), torch.tensor([-.02*speed]),
        torch.zeros(1, 3), torch.tensor([vz]), torch.zeros(1, 4, 3), torch.zeros(1, 3),
        torch.tensor([False]), speed=torch.tensor([speed]), filtered_vz=torch.tensor([filtered]),
        rear_contact=torch.tensor([rear]), rise=rise).item()


def test_downhill_costs_are_rates_with_no_double_vertical_charge():
    base = rate()
    assert rate(speed=0.) < base
    assert rate(speed=.38) == pytest.approx(base)
    assert base - rate(speed=.58) == pytest.approx(6*.2**2)
    assert base - rate(filtered=-.62) == pytest.approx(3*.2**2)
    assert base - rate(filtered=-.47, rise=.10) == pytest.approx(3*.2**2)
    assert rate(vz=-1.) == pytest.approx(base)
    assert base - rate(vz=-1.5, filtered=-.62) == pytest.approx(3*.3**2)
    assert base - rate(rear=True) == pytest.approx(3.)


def test_substep_calf_signal_survives_release_and_ignores_other_links():
    c = SimpleNamespace(nonfoot_duration=torch.tensor([[.1, 0., 0.], [0., .005, 0.], [0., 0., .1]]))
    hit = torch.zeros(3, dtype=torch.bool)
    sustained = hit.clone()
    sample = monitor_rear(lambda **kw: 42, c, [1, 2], hit, sustained)
    assert sample(physics_dt=.005) == 42
    c.nonfoot_duration.zero_()
    sample(physics_dt=.005)
    assert hit.tolist() == [False, True, True]
    assert sustained.tolist() == [False, False, True]


def test_five_and_other_lengths_have_independent_floors():
    tasks = {k: dict(episodes=100, success=100, promotion_success=100) for k in ROLES}
    groups = {'5': dict(episodes=100, success=94), '7': dict(episodes=100, success=70)}
    tasks['descend'].update(by_level=groups, progress=.9, stalled=0)
    args = dict(tasks=tasks), CFG['transfer'], CFG['stages'][0]
    assert not descent_gate(*args)['passed']
    groups['5']['success'] = 95
    assert descent_gate(*args)['passed']
    tasks['reverse']['success'] = 80
    assert not descent_gate(*args, final=True)['passed']
    groups['7']['success'] = 69
    assert not descent_gate(*args)['passed']


def test_depth_and_duration_weighted_motion():
    row = {k: torch.zeros(2, dtype=torch.bool) for k in (
        'timeout', 'stalled', 'body', 'bounds', 'fell', 'front_contact')}
    row.update({k: torch.tensor([False, True]) for k in (
        'physical', 'nonfoot', 'rear_contact', 'rear_nonfoot')})
    row.update({k: torch.zeros(2) for k in ('rmse', 'yaw_rmse', 'duration', 'drift')})
    row.update(role=torch.full((2,), DESCEND), levels=torch.tensor([7, 7]),
               steps_down=torch.tensor([7, 1]), base_depth=torch.tensor([7, 6]),
               success=torch.tensor([True, False]),
               flight_stats=torch.tensor([[3., .9, .9, 1.], [1., .7, .7, 0.]]))
    group = summarize([row])['descend']['by_level']['7']
    assert group['failure_depth'] == {'6': 1}
    assert group['rear_nonfoot'] == 1
    assert group['backward_mps'] == pytest.approx(.4)
    assert group['under_supported'] == .25


def test_delay_groups_partition_each_task():
    from src.tasks.velocity.p3.train import evaluate

    n = len(ROLES)*2
    row = {k: torch.zeros(n) for k in ('rmse', 'yaw_rmse', 'duration', 'drift')}
    row.update(ids=torch.arange(n), role=torch.arange(n) % len(ROLES),
               delayed=torch.arange(n) >= len(ROLES), success=torch.arange(n) < len(ROLES),
               timeout=torch.zeros(n, dtype=torch.bool), physical=torch.arange(n) >= len(ROLES),
               levels=torch.full((n,), 5), steps_down=torch.full((n,), 5))
    done = torch.ones(n, dtype=torch.bool)
    env = SimpleNamespace(generator=torch.Generator(), num_envs=n, device='cpu',
                          deadline=torch.ones(n), reset=lambda: None,
                          step=lambda _: (None, None, done, row))
    report = evaluate(env, lambda _: None)
    for name in ROLES:
        a, b = [report['by_delay'][k][name] for k in ('nominal', 'delayed')]
        assert a['episodes'] + b['episodes'] == report['tasks'][name]['episodes'] == 2
        assert a['success'] == 1 and b['success'] == 0
