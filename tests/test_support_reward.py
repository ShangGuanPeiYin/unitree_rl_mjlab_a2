"""50 Hz controlled-support accounting, exercised through LandingTransfer."""
import pytest
import torch

from test_unified_rewards import Trace


@pytest.mark.parametrize('rise', (.15, .20))
def test_low_clearance_counts_for_both_hind_and_contiguous_coverage(rise):
    t = Trace('support', rise=rise)
    m = t.step(2, 3.70, height=.002)
    assert m['passive'] == m['controlled_low'] == m['controlled_step'] == 1
    assert m['unsafe_transfer'] == m['landing_reward'] == 0
    assert m['event_reward'].item() == pytest.approx(.15)
    m = t.step(3, 3.70)
    assert m['controlled_low'] == 0 and m['landing_reward'] > 0
    assert m['rear_pair_reward'].item() == pytest.approx(.30)
    assert m['event_reward'].item() == pytest.approx(.15)
    for leg, x in ((0, 3.70), (2, 3.50), (0, 3.50)):
        m = t.step(leg, x, height=.002)
        assert m['controlled_paired'] == int(leg == 0)
        assert m['event_reward'].item() == pytest.approx(.45 if leg == 0 else .15)
    assert t.tick(5)['event_reward'] == 0


@pytest.mark.parametrize('fault', ('bounce', 'slide', 'pitch', 'unloaded_once',
                                   'no_unload', 'skip', 'foot_peak', 'nonfoot'))
def test_bad_landing_still_costs_and_cannot_refresh_speed(fault):
    t = Trace('support')
    if fault in ('foot_peak', 'nonfoot'):
        reward = t.tr.reward

        def hit(*args):
            if t.feet[0, 2, 0] < 3.80 and t.tr.stance[0, 2] == 1:
                args[5][:, int(fault == 'foot_peak')] = 1000.
            return reward(*args)
        t.tr.reward = hit
    if fault == 'unloaded_once':
        t.load[:, 2] = 0
        t.tick()
    elif fault != 'no_unload':
        t.lift(2)
    if fault == 'bounce':
        t.drop(2, 3.74, frames=1)
        t.lift(2)
    if fault == 'slide':
        t.drop(2, 3.73, frames=1)
        m = t.drop(2, 3.70, frames=2)
    elif fault == 'pitch':
        t.drop(2, 3.70, frames=1, pitch=1.1)
        m = t.tick(2)
    elif fault == 'no_unload':
        # A new landing without unloading, not a continuous loaded drag.
        t.load[:, 2] = 10.
        t.tick(2)
        m = t.drop(2, 3.70)
    else:
        m = t.drop(2, 3.50 if fault == 'skip' else 3.70)
    assert m['unsafe_transfer'] == 1 and m['event_reward'] == -.50
    assert m['controlled_step'] == m['support_reward'] == m['landing_reward'] == 0
    assert m['speed_gate'] == m['track_reward'] == 0


def test_no_repeat_advance_credit_or_coverage_on_backstep():
    t = Trace('support')
    t.step(2, 3.70)
    for x in (3.90, 3.70):
        m = t.step(2, x)
        assert m['unsafe_transfer'] == 1
        assert m['support_reward'] == m['event_reward'] + .50 == 0
        assert m['landing_reward'] == m['controlled_paired'] == 0


def test_front_platform_progress_before_hind_uses_only_new_swing_once():
    t = Trace('support')
    m = t.step(0, 4.32, height=.002)
    assert m['front_step'] == 1 and m['support_reward'] == 0
    assert m['front_step_reward'].item() == pytest.approx(.20, abs=1e-6)
    assert m['support_progress_m'].item() == pytest.approx(.025, abs=1e-6)
    assert t.tick(10)['front_step_reward'] == 0
    for x in (4.42, 4.32):
        assert t.step(0, x)['front_step_reward'] == 0
    t.feet[:, 0, 0] = 4.30
    assert t.tick()['front_step_reward'] == 0
    assert t.step(0, 4.26)['front_step_reward'].item() == pytest.approx(.08, abs=1e-6)
    assert t.step(0, 3.90)['front_step_reward'].item() == pytest.approx(.40)
    assert t.step(0, 3.83)['front_step_reward'] == 0


def test_speed_credit_only_shortly_after_real_support_while_negative_preserved():
    t = Trace('support')
    m = t.tick()
    assert m['moving_reward'] == m['track_reward'] == 0
    m = t.step(2, 3.70)
    assert m['track_reward'].item() == pytest.approx(.006)
    assert m['support_reward'].item() == pytest.approx(.20, abs=1e-6)
    assert 0 < t.tick(20)['track_reward'] < .006
    assert t.tick(10)['track_reward'] == 0
    assert t.tick(track=-.03)['track_reward'].item() == pytest.approx(-.03)
    assert t.tick(near=False)['track_reward'].item() == pytest.approx(.03)


def test_no_new_positive_terms_on_failure_and_reset_is_per_world():
    t = Trace('support', n=2)
    t.step(2, 3.70)
    t.lift(3)
    t.drop(3, 3.70, frames=2)
    m = t.tick(failed=True)
    for key in ('track_reward', 'moving_reward', 'rear_pair_reward', 'front_step_reward',
                'landing_reward', 'support_reward', 'controlled_step'):
        assert (m[key] == 0).all()
    assert (m['event_reward'] <= 0).all() and (m['terminal_cost'] == -2).all()
    ids = torch.tensor([0])
    t.shaping.reset(ids)
    t.tr.reset(ids)
    for state in vars(t.shaping.support).values():
        if torch.is_tensor(state):
            assert not state[0].any()
    assert t.shaping.support.credit[1, 2, -1]
    assert t.shaping.support.gate_ticks[1] > 0


def test_posture_and_holding_penalties_allow_normal_swing_and_one_tread():
    t = Trace('support')
    t.step(2, 3.70)
    assert t.step(3, 3.70)['span_cost'].item() == pytest.approx(0, abs=1e-6)
    t.step(2, 3.50)
    m = t.tick(pitch=1.05)
    assert -.008 <= m['span_cost'] < 0 and m['pitch_cost'] < 0
    t.lift(0)
    assert t.tick(28)['hang_cost'] == 0
    assert -.002 < t.tick()['hang_cost'] < 0
    assert t.tick(50)['hang_cost'].item() == pytest.approx(-.002)
    assert t.drop(0, 4.32)['hang_cost'] == 0


@pytest.mark.parametrize('before', (True, False))
def test_drag_under_partial_load_never_counts_as_swing(before):
    t = Trace('support')
    if not before:
        t.lift(0)
    t.load[:, 0] = 10.
    t.feet[:, 0, 0] -= .08
    t.tick()
    if before:
        t.lift(0)
    m = t.drop(0, 4.34)
    assert m['support_progress_m'] == m['front_step_reward'] == 0


@pytest.mark.parametrize('double,air,valid', ((False, 3, True), (False, 4, False), (True, 1, False)))
def test_one_short_local_rebound_still_requires_three_new_stable_ticks(double, air, valid):
    t = Trace('support')
    t.lift(2, .002)
    for _ in range(1+int(double)):
        assert t.drop(2, 3.705, frames=1)['support_reward'] == 0
        t.load[:, 2] = 0
        t.tick(air)
    assert t.drop(2, 3.70, frames=2)['event_reward'] == 0
    m = t.tick()
    assert bool(m['controlled_step']) == valid
    assert m['support_reward'].item() == pytest.approx(.195 if valid else 0., abs=1e-6)
