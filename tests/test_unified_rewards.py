"""Deterministic 50 Hz traces exercise the actual landing and new reward logic."""
from contextlib import closing
import math

import pytest
import torch

from src.tasks.stairs.audit import Route
from src.tasks.stairs.env import surface
from src.tasks.unified.descent_rewards import DescentRewards, REWARD_PROFILES, REWARD_TERMS
from src.tasks.unified.env import LandingTransfer, make_env


class Trace:
    def __init__(self, profile='D', n=1, rise=.15):
        self.n = n
        self.route = Route(-1, 20, rise)
        self.tr = LandingTransfer(self.route, n, 'cpu')
        self.shaping = DescentRewards(self.route, n, 'cpu', profile)
        self.feet = torch.zeros(n, 4, 3)
        self.feet[:, :, 0] = torch.tensor([4.42, 4.42, 3.90, 3.90])
        self.feet[:, :, 2] = .032 + rise*20
        self.load = torch.full((n, 4), 30.)
        self.tick(3)

    def tick(self, count=1, *, track=.03, near=True, pitch=0., failed=False, timeout=False):
        n = self.n
        velocity = torch.tensor([[-.25, 0., 0.]]).expand(n, 3)
        near = torch.full((n,), near)
        failed = torch.full((n,), failed)
        track = torch.full((n,), track)
        base = track - .003
        for _ in range(count):
            height, _ = surface(self.feet[:, :, :2], self.route)
            extra, m = self.tr.reward(self.feet, self.load, velocity, near, torch.zeros(n),
                                      torch.zeros(n, 2), velocity, height, torch.zeros(n), 'support')
            raw = base + extra - 2*failed.float()
            self.baseline = raw - m['landing_reward']*failed
            self.reward = self.shaping.adjust(
                self.tr, raw, m, feet=self.feet, load=self.load, velocity=velocity,
                near=near, pitch=torch.full((n,), pitch), track=track, base=base,
                failed=failed, done=failed | timeout)
        assert all(v.shape == (n,) and torch.isfinite(v).all() for v in m.values())
        torch.testing.assert_close(sum(m[k] for k in REWARD_TERMS), self.reward)
        return m

    def lift(self, leg, height=.02):
        self.feet[:, leg, 2] += height
        self.load[:, leg] = 0
        self.tick(2)

    def drop(self, leg, x, frames=3, **kw):
        self.feet[:, leg, 0] = x
        self.feet[:, leg, 2] = .032 + self.route.rise*min(20, math.floor(x/.2)+1)
        self.load[:, leg] = 30.
        return self.tick(frames, **kw)

    def step(self, leg, x, height=.02, **kw):
        self.lift(leg, height)
        return self.drop(leg, x, **kw)


@pytest.mark.parametrize('profile', REWARD_PROFILES)
def test_ablation_terms_are_disjoint_and_baseline_is_exact(profile):
    t = Trace(profile)
    gated = profile[0] in 'BD'
    extra = profile[0] in 'CD'
    m = t.tick()
    assert m['moving_reward'].item() == pytest.approx(0 if gated else .01)
    t.step(3, 3.70)
    m = t.tick(40, pitch=1.)
    assert m['track_reward'].item() == pytest.approx(0 if gated else .03)
    assert m['pitch_cost'].item() == pytest.approx(-.04 if profile.endswith('+pitch') else 0)
    if profile == 'A':
        assert torch.equal(t.reward, t.baseline)
    m = t.step(2, 3.70)
    assert m['rear_pair_reward'].item() == pytest.approx(.30 if extra else 0)
    assert m['landing_reward'] > 0
    m = t.step(0, 4.30)
    assert m['front_step_reward'].item() == pytest.approx(.08 if extra else 0)
    if profile == 'A':
        assert torch.equal(t.reward, t.baseline)
    t.tick(100, near=False, pitch=1.)
    assert torch.equal(t.reward, t.baseline)


@pytest.mark.parametrize('lead', (2, 3))
def test_clock_survives_rollout_and_only_joint_progress_refreshes(lead):
    t = Trace()
    follow = 5 - lead
    assert t.tick(45)['speed_gate'] == 1
    assert t.step(lead, 3.70)['speed_gate'] == 1
    assert t.tick(20)['speed_gate'] == 1
    assert t.tick(4)['speed_gate'].item() == pytest.approx(.80)
    assert t.tick(6)['speed_gate'].item() == pytest.approx(.50)
    assert t.tick(10)['track_reward'] == 0
    assert t.tick(track=-.01)['track_reward'].item() == pytest.approx(-.01)
    assert t.step(lead, 3.50)['speed_gate'] == 0
    # Both feet can maintain a one-level gap and still reset the clock.
    m = t.step(follow, 3.70)
    assert m['rear_pair'] == m['rear_progress'] == m['speed_gate'] == 1
    assert t.tick(40)['speed_gate'] == 1
    assert t.tick(10)['speed_gate'].item() == pytest.approx(.50)
    assert t.step(follow, 3.50)['speed_gate'] == 1
    assert t.tick(60)['speed_gate'] == 0  # Same level, stalled.
    assert t.step(follow, 3.50)['rear_pair'] == 0
    t.step(follow, 3.70)
    m = t.step(follow, 3.50)
    assert m['speed_gate'] == m['rear_progress'] == m['rear_pair'] == 0


def test_low_clearance_refreshes_progress_without_retroactive_credit():
    t = Trace()
    t.step(3, 3.70)
    t.tick(42)
    m = t.step(2, 3.70, height=.005)
    assert m['rear_progress'] == m['speed_gate'] == m['passive'] == 1
    assert m['rear_pair'] == 0
    t.step(2, 3.90)
    assert t.step(2, 3.70)['rear_pair'] == 0
    t.step(2, 3.50)
    assert t.step(3, 3.50)['rear_pair'] == 1
    t.step(3, 3.10)  # skipped 3.30
    assert t.step(2, 3.10)['rear_progress'] == 0
    assert t.shaping.depth.tolist() == [[2, 2]]


def test_simultaneous_contacts_and_flat_exit():
    t = Trace(rise=.20)
    for depth in range(1, 21):
        m = t.step([2, 3], (20-depth-.5)*.20)
        assert m['rear_pair'] == m['rear_progress'] == 1
        assert m['rear_pair_reward'].item() == pytest.approx(.3)
    assert t.tick(70)['speed_gate'] == 1


def test_front_requires_real_swing_new_high_water_and_edge_clearance():
    t = Trace()
    assert t.step(0, 4.32)['front_step'] == 0
    t.step(3, 3.70)
    # A 3.5 cm loaded slide followed by a vertical swing earns nothing.
    t.feet[:, 0, 0] -= .035
    t.tick(4)
    assert t.step(0, 4.285)['front_step'] == 0
    assert t.step(0, 4.245, height=.004)['front_step'] == 0
    assert t.step(0, 4.225)['front_step'] == 0
    assert t.step(0, 4.175)['front_step_reward'].item() == pytest.approx(.04, abs=5e-7)
    assert t.step(0, 4.30)['front_step'] == t.step(0, 4.175)['front_step'] == 0
    assert t.step(0, 3.90)['front_step_reward'].item() == pytest.approx(.08)
    assert t.step(0, 3.90)['front_step'] == 0
    assert t.step(0, 3.83)['front_step'] == 0
    assert t.step(0, 3.70)['front_step'] == 0
    t.step(0, 4.20)
    assert t.step(0, 3.92)['front_step'] == 0


@pytest.mark.parametrize('frames', [1, 2])
def test_interrupted_swing_cannot_reuse_lift_after_toe_brush(frames):
    t = Trace()
    t.step(2, 3.70)
    t.step(1, 4.31, frames=frames)
    t.load[:, 1] = 0
    t.tick(2)
    assert t.drop(1, 4.25)['front_step'] == 0
    assert t.step(1, 4.16)['front_step'] == 1


@pytest.mark.parametrize('end', ['failed', 'timeout'])
def test_no_new_positive_credit_on_terminal_frame(end):
    t = Trace()
    t.step(3, 3.70)
    t.lift([0, 2])
    t.feet[:, 0, 0] = 4.25
    t.feet[:, 0, 2] = 3.032
    t.load[:, 0] = 25.
    m = t.drop(2, 3.70, **{end: True})
    assert m['rear_pair_reward'] == m['front_step_reward'] == 0
    if end == 'failed':
        assert m['landing_reward'] == 0
        assert m['terminal_cost'] == -2


def test_pitch_tracks_support_holds_then_decays_and_resets_only_selected_rows():
    t = Trace('D+pitch', n=2)
    assert (t.tick(pitch=1.)['pitch_cost'] == 0).all()
    t.step([2, 3], 3.70)
    t.tick(50)
    ideal = math.atan2(.15, 4.42-3.70)
    m = t.tick(pitch=ideal+.15)
    assert not m['pitch_cost'].any()
    assert m['pitch_ref'].tolist() == pytest.approx([ideal]*2, abs=1e-4)
    t.load[:, :2] = 0
    hold = t.tick(10, pitch=1.)
    torch.testing.assert_close(hold['pitch_ref'], m['pitch_ref'])
    assert (hold['pitch_cost'] < 0).all()
    assert (t.tick(pitch=1.)['pitch_ref'] < hold['pitch_ref']).all()
    ids = torch.tensor([0])
    t.shaping.reset(ids)
    t.tr.reset(ids)
    assert t.shaping.depth.tolist() == [[0, 0], [1, 1]]
    assert t.shaping.front_known.tolist() == [[False, False], [True, True]]
    assert t.shaping.wait[0] == 0 < t.shaping.wait[1]
    assert t.shaping.pitch_ref[0] == 0 < t.shaping.pitch_ref[1]
    assert hold['pitch_ref'][0] > 0  # terminal logging does not alias cleared state


def test_live_disjoint_terms_and_local_expiration():
    with pytest.raises(ValueError, match='profile'):
        make_env('down15', 2, 42, 'cpu', evaluation=False, reward_profile='Z')
    with closing(make_env('down15', 2, 42, 'cpu', evaluation=False, reward_profile='D+pitch')) as env:
        env.age[0] = env.route.deadline - 1
        env.shaping.depth[:, 1] = 1
        env.shaping.wait[:] = 25
        _, reward, done, info = env.step(torch.zeros(2, 12))
        assert done.tolist() == [True, False]
        torch.testing.assert_close(sum(info['descent'][k] for k in REWARD_TERMS), reward)
        assert env.shaping.wait.tolist() == [0, 26]
        assert env.shaping.depth.tolist() == [[0, 0], [0, 1]]
