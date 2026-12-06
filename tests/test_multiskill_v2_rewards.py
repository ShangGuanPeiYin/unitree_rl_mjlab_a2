"""Deterministic controls for V2 rolling rewards, resets and legacy compatibility."""
import math

import pytest
import torch

from src.tasks.velocity.multiskill.rewards import DT, V2RewardState, compute_reward, yaw_to_world
from test_multiskill_environment import recovery_reward_input


def sample(cmd=(0., -.25, 0.), fraction=1., *, yaw=0.):
    t = recovery_reward_input()
    t.update(phase=['WALK', 'WALK'], skill_level=torch.tensor([0, 4]), segment_index=torch.zeros(2, dtype=torch.long),
             in_ramp=torch.zeros(2, dtype=torch.bool), safe_support=torch.ones(2, 4, dtype=torch.bool),
             foot_tangent_speed=torch.zeros(2, 4), position=torch.zeros(2, 3))
    for key in ('done', 'task_completed', 'failure', 'top', 'climb_phase', 'stable', 'route_enabled'):
        t[key].fill_(False)
    t['recovery_training'].fill_(True)
    t['command'][:] = torch.tensor(cmd)
    t['request'] = t['command'].clone()
    t['action_yaw'].fill_(yaw)
    t['world_velocity'].zero_()
    t['world_velocity'][:, :2] = yaw_to_world(t['command'][:, :2], t['action_yaw']) * fraction
    t['delta_world'] = t['world_velocity'] * DT
    t['yaw_rate'] = t['command'][:, 2] * fraction
    return t


def step(state, t, times=1):
    for _ in range(times):
        t['position'] += t['delta_world']
        state.update(t)
    reward, terms = compute_reward(t)
    assert torch.isfinite(reward).all()
    assert torch.equal(reward, sum(terms['weighted'].values()))
    return terms['weighted']


@pytest.mark.parametrize('cmd,weight', [
    ((-.15, 0., 0.), 1.), ((.3, 0., 0.), 1.), ((0., -.25, 0.), 1.2),
    ((0., .25, 0.), 1.2), ((0., 0., .5), 1.), ((0., 0., -.5), 1.),
    ((.25, -.15, .3), (1. + 1.2 + 1.) / 3),
])
def test_progress_yaw_frame_sign_and_clipping(cmd, weight):
    for fraction in (1., .5, 0., -1., 4.):
        t = sample(cmd, fraction, yaw=math.pi / 2)
        got = step(V2RewardState(2), t, 15)
        assert got['direction_progress'][0] == pytest.approx(weight * min(fraction, 1.) * DT, abs=1e-7)
        assert not got['displacement'].any()
        assert got['start_event'][0] == pytest.approx(.3 if fraction >= .3 else 0.)
        assert got['direction_motion'][0] == pytest.approx(.5 * DT if fraction >= .6 else 0.)
        assert got['reverse_motion'][0] == pytest.approx(-.5 * DT if fraction < 0. else 0.)
        for key, coeff, error, penalty in (
                ('velocity', 2., sum((v * (fraction - 1))**2 for v in cmd[:2]) / .25**2, .5),
                ('yaw_velocity', 1.2, (cmd[2] * (fraction - 1))**2 / .35**2, .3)):
            assert got[key][0] == pytest.approx(coeff * math.exp(-error) * DT, abs=1e-7)
            assert got[key+'_error'][0] == pytest.approx(-penalty * min(4., error) * DT, abs=1e-7)


def test_window_duration_start_deduplication_asynchronous_reset_and_phase_change():
    t, state = sample(), V2RewardState(2)
    assert not step(state, t, 14)['start_event'].any()
    assert torch.allclose(step(state, t)['start_event'], torch.tensor([.3, .3]))
    assert not step(state, t, 17)['start_event'].any()
    state.reset(torch.tensor([1]))
    assert torch.allclose(step(state, t, 15)['start_event'], torch.tensor([0., .3]))
    t['segment_index'][0] += 1
    t['phase'][1] = 'RESTART'
    assert not step(state, t, 14)['start_event'].any()
    assert torch.allclose(step(state, t)['start_event'], torch.tensor([.3, .3]))
    # A change of direction cannot inherit progress. Reversal alone also
    # cannot pay another start unless this is an independent command segment.
    t['command'].neg_()
    assert (step(state, t)['direction_progress'] < 0).all()
    t['delta_world'].neg_()
    assert not step(state, t, 16)['start_event'].any()


def test_progress_uses_fifteen_displacements_and_invalid_support_cannot_earn_motion():
    state, t = V2RewardState(2), sample((-.5, 0., 0.))
    step(state, t, 15)
    t['delta_world'].zero_()
    assert step(state, t)['direction_progress'][0] == pytest.approx(14 / 15 * DT)
    assert not step(state, t, 14)['direction_progress'].any()
    state.reset([0, 1])
    t = sample()
    t['safe_support'][0] = False
    t['foot_tangent_speed'][1].fill_(.5)
    got = step(state, t, 20)
    for name in ('start_event', 'direction_progress', 'direction_motion'):
        assert not got[name].any()
    t['safe_support'].fill_(True)
    t['foot_tangent_speed'].zero_()
    assert step(state, t)['direction_progress'][0] == pytest.approx(1.2 * DT / 15)


def test_ramp_and_physical_failure_cannot_pay_start():
    t = sample()
    state = V2RewardState(2)
    t['in_ramp'].fill_(True)
    assert not step(state, t, 15)['start_event'].any()
    t['in_ramp'].fill_(False)
    assert not step(state, t, 14)['start_event'].any()
    t['done'].fill_(True)
    t['failure'].fill_(True)
    t['task_completed'][1] = True  # Quality-only failure, no physical fall.
    got = step(state, t)
    assert got['failure'].tolist() == [-10., 0.]
    assert got['start_event'].tolist() == pytest.approx([0., .3])
    assert not got['success'].any()


def test_turn_radius_depends_on_level_and_resets_at_new_segment():
    t = sample((0., 0., -.5))
    state = V2RewardState(2)
    step(state, t)
    t['position'][:, 1] = .25
    got = step(state, t)
    assert got['turn_drift'].tolist() == pytest.approx([0., -DT * (.05 / .2)**2])
    t['position'][:, 1] = .95
    assert (step(state, t)['turn_drift'] == -4 * DT).all()
    t['segment_index'] += 1
    assert not step(state, t)['turn_drift'].any()


def test_hold_requires_zero_command_and_request_and_pays_once_at_25_frames():
    t = sample((0., 0., 0.))
    t['stable'].fill_(True)
    t['hold_phase'].fill_(True)
    t['phase'] = ['HOLD', 'STAND']
    state = V2RewardState(2)
    t['command'][0, 1] = .1
    t['request'][1, 0] = .1
    got = step(state, t, 25)
    assert not got['stable_duration'].any() and not got['stable_event'].any()
    t['command'].zero_()
    t['request'].zero_()
    got = step(state, t, 24)
    assert not got['stable_event'].any()
    assert got['stable_duration'][0] == pytest.approx(.5 * DT * 24 / 25)
    got = step(state, t)
    assert (got['stable_event'] == .5).all()
    assert (got['stable_duration'] == .5 * DT).all()
    t['position'][:, 1] = .1
    t['stable'].fill_(False)
    got = step(state, t)
    assert not got['stable_duration'].any() and (got['hold_drift'] == -DT).all()
    t['stable'].fill_(True)
    assert not step(state, t, 25)['stable_event'].any()
    state.reset([1])
    assert step(state, t, 25)['stable_event'].tolist() == [0., .5]


def test_up_and_non_training_lanes_bitwise_equal_and_endpoint_bonuses_preserved():
    t = sample()
    t['up_task'][0] = True
    t['recovery_training'][1] = False
    t['top'][0] = True
    t['success'][0] = True
    expected, v1 = compute_reward(t)
    state = V2RewardState(2)
    step(state, t, 25)
    actual, v2 = compute_reward(t)
    assert torch.equal(actual, expected)
    for group, terms in v1.items():
        for name, value in terms.items():
            assert torch.equal(v2[group][name], value), name
    t = sample((-.15, 0., 0.))
    t['endpoint_task'].fill_(True)
    t['phase'] = ['DOWN', 'DOWN']
    t['chain_task'][1] = True
    t['descent_band_reward'].fill_(.5)
    t['bottom'].fill_(True)
    t['task_completed'][0] = True
    t['done'][0] = True
    before = compute_reward(t)[1]['weighted']
    got = step(state, t, 15)
    for name in ('displacement', 'descent_band', 'success', 'subgoal'):
        assert torch.equal(got[name], before[name])
    assert not got['direction_progress'].any() and not got['start_event'].any()


def test_braking_command_does_not_pay_a_second_movement_bonus():
    t, state = sample((.3, 0., 0.)), V2RewardState(2)
    assert (step(state, t, 15)['start_event'] > 0).all()
    t['phase'] = ['DECEL', 'DECEL']
    t['cruise'].fill_(False)
    t['request'].zero_()
    got = step(state, t, 15)
    for name in ('start_event', 'direction_progress', 'direction_motion', 'stable_event'):
        assert not got[name].any()
