"""Training-only ablations on 50 Hz unified descent control steps.

The original LandingTransfer is the sole owner of contact classification.  The
state here tracks *new* stable supports, not time spent on a rewarding pose.
"""
import math

import torch

from ..stairs.audit import Route


REWARD_PROFILES = ('A', 'B', 'C', 'D', 'A+pitch', 'B+pitch', 'C+pitch', 'D+pitch')
# Disjoint contributions. The legacy quality_reward includes moving_reward.
REWARD_TERMS = ('base_other', 'track_reward', 'moving_reward', 'quality_other',
                'event_reward', 'landing_reward', 'rear_pair_reward', 'front_step_reward',
                'pitch_cost', 'terminal_cost')

_DT = .02
_TREAD = .20
_NOMINAL_SPAN = 2 * .25944  # A2 front/rear hip positions at the default joint angles.


class DescentRewards:
    """Account for one episode per row, including frames that trigger a reset."""

    def __init__(self, route: Route, n: int, device, profile: str):
        if profile not in REWARD_PROFILES or route.direction != -1:
            raise ValueError('unknown descent reward profile or direction')
        self.route = route
        self.gate_speed = profile[0] in 'BD'
        self.reward_steps = profile[0] in 'CD'
        self.pitch_penalty = profile.endswith('+pitch')
        self.edge = (route.levels - 1)*_TREAD
        self.max_pitch = math.atan2(route.rise, _TREAD)
        self.prev_low = torch.zeros(n, 2, dtype=torch.bool, device=device)
        self.unloaded = torch.zeros_like(self.prev_low)
        self.depth = torch.zeros(n, 2, dtype=torch.long, device=device)
        self.hind_active = torch.zeros(n, 2, route.levels, dtype=torch.bool, device=device)
        self.wait = torch.zeros(n, dtype=torch.long, device=device)
        self.front_known = torch.zeros_like(self.prev_low)
        self.front_closed = torch.zeros_like(self.prev_low)
        self.front_x = torch.zeros(n, 2, device=device)
        self.takeoff_x = torch.zeros_like(self.front_x)
        self.touch_sum = torch.zeros_like(self.front_x)
        self.swing_distance = torch.zeros_like(self.front_x)
        self.span = torch.zeros(n, device=device)
        self.pitch_ref = torch.zeros_like(self.span)
        self.missing = torch.zeros_like(self.wait)

    def reset(self, ids):
        for state in (self.prev_low, self.unloaded, self.depth, self.hind_active, self.wait,
                      self.front_known, self.front_closed, self.front_x, self.takeoff_x,
                      self.touch_sum, self.swing_distance, self.span, self.pitch_ref, self.missing):
            state[ids] = 0

    def _hind(self, tr, load, landing):
        # Two actual unloading ticks also allow a low-clearance, controlled
        # adjacent step to advance the timer. It earns no active step credit.
        low = load[:, 2:] < 5
        self.unloaded |= low & self.prev_low
        self.prev_low = low
        new_depth = self.route.levels - tr.last[:, 2:]
        advance = (landing[:, 2:] & self.unloaded
                   & (tr.previous_level[:, 2:] == tr.last[:, 2:] + 1)
                   & (new_depth == self.depth + 1))
        self.unloaded &= tr.stance[:, 2:] < 3
        before = self.depth.amin(1)
        first = (self.depth == 0).all(1) & advance.any(1)
        self.depth += advance.long()
        common = self.depth.amin(1)
        started = self.depth.amax(1) > 0
        # Only *joint* physical progress restarts the clock after the first step.
        waiting = started & (common < self.route.levels)
        self.wait = (self.wait + 1)*(waiting & ~first & (common == before))
        grace = torch.where(common == 0, 20, 40)
        gate = ((grace + 20 - self.wait).float()/20).clamp(0., 1.)

        # Restrict the original active bitmap to first, adjacent advances.
        # A backstep cannot retroactively convert a passive landing to a bonus.
        idx = tr.last[:, 2:].clamp(0, self.route.levels-1).unsqueeze(-1)
        seen = self.hind_active.gather(2, idx)
        credit = (advance & tr.active_landing[:, 2:]).unsqueeze(-1)
        both = self.hind_active.all(1)
        self.hind_active.scatter_(2, idx, seen | credit)
        pair = (self.hind_active.all(1) & ~both).sum(1)
        return started, common - before, pair, gate

    def _front(self, tr, x, landing, started):
        top = self.route.levels
        x = x[:, :2]
        stance = tr.stance[:, :2]
        stable = tr.stable[:, :2]
        self.touch_sum = torch.where(stance == 1, x, self.touch_sum + x*(stance == 2))
        center = (self.touch_sum + x)/3
        contact = landing[:, :2]
        on_top = contact & (tr.last[:, :2] == top)
        self.front_closed |= contact & ~on_top
        touch = tr.anchor[:, :2, 0]
        # World -x points downhill. Never give credit for stance drift, or for
        # revisiting a support that was already reached before a backstep.
        # Consume each takeoff at the first contact, even if it lasts only one
        # tick. A subsequent touchdown needs a new confirmed stance to earn credit.
        self.swing_distance = torch.where(stance == 1, self.takeoff_x - touch,
                                          self.swing_distance)
        distance = torch.minimum(self.front_x - center, self.swing_distance)
        distance = torch.minimum(distance, self.front_x - self.edge)
        safe = torch.minimum(torch.minimum(touch, center), x) >= self.edge + .04
        valid = (on_top & started[:, None] & ~self.front_closed & self.front_known
                 & (tr.previous_level[:, :2] == top) & tr.previous_lifted[:, :2]
                 & safe & (distance >= .03))
        # Before the first hind step the latest support initializes the window.
        # High water includes unrewarded and capped steps after the window opens.
        replace = ~started[:, None] | ~self.front_known | (center < self.front_x)
        self.front_x = torch.where(on_top & replace, center, self.front_x)
        self.front_known |= on_top
        # An unstable stance is not a verified takeoff. Re-establish a stable
        # position before another swing can earn credit.
        self.takeoff_x = torch.where((stance >= 3) & stable, x, self.takeoff_x)
        self.takeoff_x.masked_fill_((stance == 1) | ((stance > 0) & ~stable), 0.)
        return valid.sum(1), (distance.clamp(0., .10)*valid).sum(1)

    def _posture(self, tr, x, pitch, active, failed):
        support = (tr.stance >= 3) & tr.stable & ~failed[:, None]
        groups = support.view(-1, 2, 2)
        count = groups.sum(2)
        divisor = count.clamp_min(1)
        sx = (x.view(-1, 2, 2)*groups).sum(2)/divisor
        sz = (tr.last.view(-1, 2, 2)*groups).sum(2)*self.route.rise/divisor
        length = sx[:, 0] - sx[:, 1]
        initial = support.all(1) & (tr.last == self.route.levels).all(1)
        self.span = torch.where(initial & (self.span == 0) & (length > 0), length, self.span)
        nominal = torch.where(self.span > 0, self.span, _NOMINAL_SPAN)
        ref = torch.atan2(sz[:, 0]-sz[:, 1], torch.maximum(length, .7*nominal))
        ref = ref.clamp(0., self.max_pitch)
        valid = (count > 0).all(1)
        self.missing = (self.missing + 1)*~valid
        # Hold through a brief loss of contacts, then decay smoothly to zero.
        target = torch.where(valid, ref, self.pitch_ref*(self.missing <= 10))
        self.pitch_ref = torch.lerp(self.pitch_ref, target, 1-math.exp(-_DT/.10))
        error = (pitch - self.pitch_ref - math.radians(12)).relu()/math.radians(20)
        return -_DT*2.*error.square().clamp_max(1.)*active

    def adjust(self, tr, reward, metrics, *, feet, load, velocity, near, pitch,
               track, base, failed, done):
        """Modify an already computed baseline return exactly once, before reset."""
        # Preserve the baseline's clearance cancellation on failed frames.
        landing_bonus = metrics['landing_reward']
        reward = reward - landing_bonus*failed
        landing_bonus.masked_fill_(failed, 0.)
        landing = (tr.stance == 3) & tr.stable & ~done[:, None]
        started, advance, pair, gate = self._hind(tr, load, landing)
        steps, distance = self._front(tr, feet[..., 0], landing, started)
        zeros = torch.zeros_like(track)
        moving = _DT*.5*(-velocity[:, 0]/self.route.speed).clamp(0., 1.)
        moving = moving*near*(metrics['short_support'] == 0)
        base_other = base - track
        quality_other = metrics['quality_reward'] - moving
        if self.gate_speed:
            gate = torch.where(near, gate, 1.)
            removed = (1. - gate)*track.relu()
            reward = reward - moving - removed
            track = track - removed
            moving = zeros
            metrics['quality_reward'] = quality_other
        else:
            gate = torch.ones_like(track)

        pair_reward = .30*pair if self.reward_steps else zeros
        front_reward = .08*(distance/.10) if self.reward_steps else zeros
        if self.reward_steps:
            reward = reward + pair_reward + front_reward
        pitch_cost = zeros
        if self.pitch_penalty:
            pitch_cost = self._posture(tr, feet[..., 0], pitch, started & near, failed)
            reward = reward + pitch_cost

        metrics.update(speed_gate=gate, rear_progress=advance, rear_pair=pair,
                       front_step=steps, front_step_m=distance, pitch_ref=self.pitch_ref.clone(),
                       track_reward=track, moving_reward=moving, quality_other=quality_other,
                       rear_pair_reward=pair_reward, front_step_reward=front_reward,
                       pitch_cost=pitch_cost, base_other=base_other, terminal_cost=-2.*failed.float())
        return reward
