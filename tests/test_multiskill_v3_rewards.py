"""V3 direction shaping and preservation of the other training lanes."""
import copy
import math

import pytest
import torch

from src.tasks.velocity.multiskill.rewards import DT, V2RewardState, V3RewardState, compute_reward
from test_multiskill_v2_rewards import sample, step

PURE = ((-.15, 0., 0.), (-.30, 0., 0.), (-.5, 0., 0.), (0., .25, 0.),
        (0., -.25, 0.), (0., 0., .5), (0., 0., -.5))
RATES = ('direction_tracking', 'direction_progress', 'direction_motion', 'direction_stall',
         'direction_overspeed', 'off_axis_error')
REPLACED = ('velocity', 'yaw_velocity', 'velocity_error', 'yaw_velocity_error', 'overspeed',
            'displacement', 'reverse_motion')


def frame(q=1., cmd=PURE[0], *, yaw=0.):
    t = sample(cmd, q, yaw=yaw)
    t['motion_task'] = torch.ones(2, dtype=torch.bool)
    return t


def rate(got):
    return float(sum(got[key] for key in RATES)[0]) / DT


@pytest.mark.parametrize('cmd', PURE)
def test_signed_progress_and_single_tracking_payment(cmd):
    for q in (-1., 0., .1, .3, .6, 1., 1.35, 2., 5.):
        state = V3RewardState(2)
        t = frame(q, cmd, yaw=math.pi / 2)
        before = step(state, t, 14)
        assert not t['direction_mature'].any()
        assert rate(before) == pytest.approx(0., abs=1e-6)
        assert not before['start_event'].any()
        got = step(state, t)
        assert t['direction_mature'].all()
        assert t['direction_q'].tolist() == pytest.approx([q, q], abs=1e-6)
        for key in REPLACED:
            assert not got[key].any(), key
        baseline = math.exp(-(1 / .65)**2)
        k = (math.exp(-((q - 1) / .65)**2) - baseline) / (1 - baseline)
        expected = (2.5*k + .8*min(1., max(-1., q)) + .5*(.6 <= q <= 1.35)
                    - .25*(q < .1) - min(2., max(q - 1.2, 0.)**2))
        assert rate(got) == pytest.approx(expected, abs=2e-6)
        assert got['start_event'][0] == pytest.approx(.3 if q >= .3 else 0.)
        assert not step(state, t)['start_event'].any()


def test_stationary_target_overspeed_and_monotonicity():
    rates = [rate(step(V3RewardState(2), frame(i / 20), 15)) for i in range(51)]
    assert rates[0] == pytest.approx(-.25, abs=1e-6)
    assert rates[20] == pytest.approx(3.8)
    assert all(a < b for a, b in zip(rates[:20], rates[1:21]))
    assert all(a > b for a, b in zip(rates[20:], rates[21:]))


def test_off_axis_penalty_uses_instantaneous_non_target_axes_only():
    t = frame()
    t['world_velocity'][:] = torch.tensor([10., -.5, 0.])
    t['yaw_rate'].fill_(.35)
    got = step(V3RewardState(2), t)
    assert rate(got) == pytest.approx(-.3 * (4. + 1.))
    t = frame(cmd=PURE[-1])
    t['world_velocity'][:] = torch.tensor([.25, .75, 0.])
    assert rate(step(V3RewardState(2), t)) == pytest.approx(-1.5)


def test_no_support_or_slip_cannot_earn_or_bank_progress():
    state, t = V3RewardState(2), frame()
    t['safe_support'][0] = False
    t['foot_tangent_speed'][1] = .11
    assert rate(step(state, t, 15)) == pytest.approx(-.25, abs=1e-6)
    assert not t['valid_support'].any()
    assert not t['direction_q'].any()
    t['delta_world'].neg_()
    step(state, t)
    assert t['direction_q'].tolist() == pytest.approx([-1 / 15]*2)
    t['safe_support'][:, 0] = True
    t['safe_support'][:, 1:] = False
    t['foot_tangent_speed'][:, 0] = .1
    t['delta_world'].neg_()
    assert not step(state, t, 11)['start_event'].any()
    assert t['direction_q'].tolist() == pytest.approx([10 / 15]*2)
    assert step(state, t)['start_event'].tolist() == pytest.approx([.3, .3])
    t['safe_support'].fill_(False)
    got = step(state, t)
    assert (t['direction_q'] > .6).all()
    assert rate(got) == 0.


def test_oscillation_and_action_time_yaw_not_absolute_distance():
    t, state = frame(yaw=1.7), V3RewardState(2)
    step(state, t, 7)
    t['delta_world'].neg_()
    step(state, t, 7)
    t['delta_world'].zero_()
    got = step(state, t)
    assert rate(got) == pytest.approx(-.25, abs=1e-6)
    assert not got['start_event'].any()


def test_cross_rollout_and_reset_segment_phase_direction_ramp_boundaries():
    t, state = frame(cmd=PURE[3]), V3RewardState(2)
    step(state, t, 48)
    assert state.age.tolist() == [48, 48]
    state.reset([0])
    got = step(state, t)
    assert t['direction_mature'].tolist() == [False, True]
    assert not got['start_event'].any()
    assert step(state, t, 14)['start_event'].tolist() == pytest.approx([.3, 0.])
    t['command'].neg_()
    t['delta_world'].neg_()
    assert not step(state, t, 14)['direction_motion'].any()
    assert not step(state, t)['start_event'].any()
    t['segment_index'][0] += 1
    t['phase'][1] = 'RESTART'
    assert not step(state, t, 14)['direction_motion'].any()
    assert step(state, t)['start_event'].tolist() == pytest.approx([.3, .3])
    t['in_ramp'].fill_(True)
    assert not step(state, t, 15)['start_event'].any()
    assert not t['direction_active'].any()
    t['in_ramp'].fill_(False)
    assert not step(state, t, 14)['direction_motion'].any()
    assert not step(state, t)['start_event'].any()


def test_failed_endpoint_and_padding_cannot_earn_start():
    t, state = frame(), V3RewardState(2)
    step(state, t, 14)
    t['padding'][0] = True
    t['done'][1] = t['failure'][1] = True
    got = step(state, t)
    assert not got['start_event'].any()
    assert not got['direction_motion'].any()
    assert got['failure'][1] == -10.


def test_invalid_and_failed_quality_endpoints_do_not_grant_start():
    t, state = frame(), V3RewardState(2)
    step(state, t, 14)
    t['valid'] = torch.tensor([False, True])
    t['done'][1] = t['failure'][1] = t['task_completed'][1] = True
    assert not step(state, t)['start_event'].any()
    assert not state.started.any()


@pytest.mark.parametrize('cmd,flag,value', [
    ((.3, 0., 0.), None, None), ((.2, .2, 0.), None, None), ((.2, 0., -.5), None, None),
    ((.2, .15, -.3), None, None), ((0., 0., 0.), None, None),
    (PURE[0], 'motion_task', False), (PURE[1], 'endpoint_task', True),
    (PURE[2], 'in_ramp', True), (PURE[3], 'recovery_training', False),
    (PURE[4], 'up_task', True), (PURE[5], 'padding', True),
])
def test_unaffected_commands_match_v2_bitwise(cmd, flag, value):
    t = frame(cmd=cmd)
    if flag:
        t[flag].fill_(value)
    ref = copy.deepcopy(t)
    step(V2RewardState(2), ref, 16)
    step(V3RewardState(2), t, 16)
    assert not t['direction_active'].any()
    old, terms = compute_reward(ref)
    new, updated = compute_reward(t)
    assert torch.equal(old, new)
    for group in terms:
        for key in terms[group]:
            assert torch.equal(terms[group][key], updated[group][key]), key
