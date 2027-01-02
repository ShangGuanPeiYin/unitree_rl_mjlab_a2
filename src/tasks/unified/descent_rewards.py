"""Training-only ablations on 50 Hz unified descent control steps.

The original LandingTransfer is the sole owner of contact classification.  The
state here tracks *new* stable supports, not time spent on a rewarding pose.
"""
import math

import torch

from ..stairs.audit import Route


REWARD_PROFILES = ('A', 'B', 'C', 'D', 'A+pitch', 'B+pitch', 'C+pitch', 'D+pitch')
ALL_REWARD_PROFILES = (*REWARD_PROFILES, 'support')
# Disjoint contributions. The legacy quality_reward includes moving_reward.
REWARD_TERMS = ('base_other', 'track_reward', 'moving_reward', 'quality_other',
                'event_reward', 'landing_reward', 'rear_pair_reward', 'front_step_reward',
                'pitch_cost', 'terminal_cost', 'support_reward', 'span_cost', 'hang_cost')

_DT = .02
_TREAD = .20
_NOMINAL_SPAN = 2 * .25944  # A2 front/rear hip positions at the default joint angles.


class DescentRewards:
    """Account for one episode per row, including frames that trigger a reset."""

    def __init__(self, route: Route, n: int, device, profile: str):
        if profile not in ALL_REWARD_PROFILES or route.direction != -1:
            raise ValueError('unknown descent reward profile or direction')
        self.route = route
        self.support = _SupportAdvance(route, n, device) if profile == 'support' else None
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
        if self.support is not None:
            self.support.reset(ids)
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
               track, base, failed, done, roll=None):
        """Modify an already computed baseline return exactly once, before reset."""
        if self.support is not None:
            return self.support.adjust(self, tr, metrics, feet, load, velocity, near, pitch,
                                       track, base, failed, done, roll)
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

        metrics.update(support_reward=zeros, span_cost=zeros, hang_cost=zeros,
                       speed_gate=gate, rear_progress=advance, rear_pair=pair,
                       front_step=steps, front_step_m=distance, pitch_ref=self.pitch_ref.clone(),
                       track_reward=track, moving_reward=moving, quality_other=quality_other,
                       rear_pair_reward=pair_reward, front_step_reward=front_reward,
                       pitch_cost=pitch_cost, base_other=base_other, terminal_cost=-2.*failed.float())
        return reward


class _SupportAdvance:
    """Separate accounting for controlled transfers and actual new support positions."""

    def __init__(self, route, n, device):
        self.route = route
        self.known = torch.zeros(n, 4, dtype=torch.bool, device=device)
        self.armed = torch.zeros_like(self.known)
        self.low = torch.zeros_like(self.known)
        self.unloaded = torch.zeros_like(self.known)
        self.clean = torch.zeros_like(self.known)
        self.takeoff = torch.zeros(n, 4, device=device)
        self.touch_sum = torch.zeros_like(self.takeoff)
        self.swing = torch.zeros_like(self.takeoff)
        self.best = torch.zeros_like(self.takeoff)
        self.support_x = torch.zeros_like(self.takeoff)
        self.absent = torch.zeros(n, 4, device=device, dtype=torch.long)
        self.rebound = torch.zeros_like(self.absent)
        self.touch_xy = torch.zeros(n, 4, 2, device=device)
        self.deepest = torch.zeros_like(self.absent)
        self.credit = torch.zeros(n, 4, route.levels, device=device, dtype=torch.bool)
        self.gate_ticks = torch.zeros(n, device=device, dtype=torch.long)

    def reset(self, ids):
        for state in (self.known, self.armed, self.low, self.unloaded, self.clean, self.takeoff,
                      self.touch_sum, self.swing, self.best, self.support_x, self.absent,
                      self.rebound, self.touch_xy, self.deepest, self.credit, self.gate_ticks):
            state[ids] = 0

    def _contacts(self, tr, feet, load, velocity, pitch, roll, done):
        x = feet[..., 0]
        start = tr.stance == 1
        low = load < 5
        self.unloaded |= low & self.low & self.armed
        self.low = low
        # A partial load interrupts the unloaded interval. Drag before unloading
        # must not extend the distance between liftoff and first contact.
        touch = tr.anchor[..., 0]
        self.touch_sum = torch.where(start, x, self.touch_sum + x*(tr.stance == 2))
        center = (self.touch_sum + x)/3
        drift = (feet[..., :2] - tr.anchor).norm(dim=-1)
        safe = ((tr.contact_peak[:, 0] < 30) & (tr.contact_peak[:, 1] <= 900)
                & (velocity[:, 2].abs() <= .8) & (pitch.abs() <= 1.) & ~done)
        if roll is not None:
            safe &= roll.abs() <= .5
        stable = tr.stable & (drift <= .025)
        # A single clean one-tick touch can rebound briefly at the same place.
        # Require three *fresh* stable samples and credit the shorter distance.
        # A second bounce, a partial load, an impact or another tread cancels it.
        first = start & self.armed & self.unloaded
        same_tread = torch.floor((touch+1e-7)/_TREAD) == torch.floor((self.touch_xy[..., 0]+1e-7)/_TREAD)
        nearby = (feet[..., :2] - self.touch_xy).norm(dim=-1) <= .01
        rebound = start & (self.rebound > 0) & nearby & same_tread
        self.clean = torch.where(start, first | rebound, self.clean)
        self.clean &= stable & safe[:, None]
        self.rebound = torch.where(first & self.clean, 4,
                                   (self.rebound-1).clamp_min(0)*low*safe[:, None])
        self.touch_xy = torch.where(first[..., None], feet[..., :2], self.touch_xy)
        self.swing = torch.where(first, self.takeoff - touch, self.swing)
        self.swing = torch.where(rebound, torch.minimum(self.swing, self.takeoff-touch), self.swing)
        self.unloaded &= low
        stance = (tr.stance >= 3) & stable
        self.armed = torch.where(tr.stance > 0, stance, self.armed)
        self.takeoff = torch.where(stance | (~low & (tr.stance == 0)), x, self.takeoff)
        self.absent = (self.absent + 1)*~stance
        self.support_x = torch.where(stance, x, self.support_x)

        landing = (tr.stance == 3) & tr.stable
        valid = landing & self.clean & (self.swing >= .015)
        # Update the frontier even for unpaid or clipped landings. Retracing an
        # earlier support, or sliding back and swinging forward, earns nothing.
        distance = torch.minimum(self.best - center, self.swing).clamp(0, _TREAD)
        distance = distance*self.known
        self.best = torch.where(landing & (~self.known | (center < self.best)), center, self.best)
        self.known |= landing
        return landing, valid, distance

    def _coverage(self):
        front = self.credit[:, :2].any(1)
        rear = self.credit[:, 2:]
        covered = (front & rear.any(1)).flip(1).long().cumprod(1).sum(1)
        return covered, rear.all(1).sum(1)

    def _events(self, tr, landing, valid, m):
        # Keep the original active/passive/paired diagnostics for comparison.
        # Only this ledger pays events, including low-clearance controlled steps.
        depth = self.route.levels - tr.last
        changed = landing & (tr.previous_level >= 0) & (tr.previous_level != tr.last)
        step = valid & (tr.previous_level == tr.last + 1) & (depth > self.deepest)
        unsafe = changed & ~step
        self.deepest = torch.where(landing, torch.maximum(depth, self.deepest), self.deepest)
        before, pairs = self._coverage()
        idx = tr.last.clamp(0, self.route.levels-1).unsqueeze(-1)
        self.credit.scatter_(2, idx, self.credit.gather(2, idx) | step.unsqueeze(-1))
        covered, both = self._coverage()
        pair = both - pairs
        progress = covered - before
        m.update(controlled_step=step.sum(1), controlled_low=(step & ~tr.previous_lifted).sum(1),
                 unsafe_transfer=unsafe.sum(1), controlled_paired=progress,
                 event_reward=.15*step.sum(1) + .30*progress - .50*unsafe.sum(1),
                 landing_reward=.04*(tr.clearance_score*step).sum(1),
                 rear_progress=pair, rear_pair=pair, rear_pair_reward=.30*pair)
        return step

    def adjust(self, shaping, tr, m, feet, load, velocity, near, pitch,
               track, base, failed, done, roll):
        landing, valid, distance = self._contacts(tr, feet, load, velocity, pitch, roll, done | failed)
        step = self._events(tr, landing, valid, m)
        top = self.route.levels
        same = (tr.previous_level == tr.last) & ((top-tr.last) == self.deepest)
        # On the approach the forefeet can help even before the first hind
        # landing. Each cm goes to exactly one of the two displacement terms.
        platform = tr.last == top
        safe_top = ~platform | (torch.minimum(tr.anchor[..., 0], feet[..., 0]) >= shaping.edge+.04)
        gain = distance*valid*near[:, None]*(step | (same & safe_top & (distance >= .02)))
        front = gain[:, :2]*platform[:, :2]
        front_m = front.sum(1)
        total = gain.sum(1)
        progress = total/4
        m.update(support_progress_m=progress, front_step=(front > 0).sum(1), front_step_m=front_m,
                 front_step_reward=2.*front_m, support_reward=total-front_m)

        # Retain negative tracking. Within the stairs a genuine advance unlocks
        # at most 20% of positive tracking for 0.3 s, then fades over 0.3 s.
        self.gate_ticks = torch.where(total > 0, 30, (self.gate_ticks-1).clamp_min(0))
        gate = torch.where(near, .2*(self.gate_ticks/15).clamp_max(1.), 1.)*~failed
        moving = _DT*.5*(-velocity[:, 0]/self.route.speed).clamp(0., 1.)
        quality = m['quality_reward'] - moving*near*(m['short_support'] == 0)
        quality -= m['swing_reward']*failed
        m['swing_reward'] = m['swing_reward']*~failed
        started = self.credit[:, 2:].any((1, 2))
        pitch_cost = shaping._posture(tr, feet[..., 0], pitch, started & near, failed)
        # Last stable contacts keep a normal swing from temporarily widening the
        # measured span. Allow a full extra tread and 0.6 s of swing for free.
        nominal = torch.where(shaping.span > 0, shaping.span, _NOMINAL_SPAN)
        span = self.support_x[:, :2].mean(1) - self.support_x[:, 2:].mean(1)
        stretch = ((span - nominal - _TREAD)/_TREAD).clamp(0., 1.)
        hang = ((self.absent - 30)/20).clamp(0., 1.)*self.known
        m.update(speed_gate=gate, track_reward=track.clamp_max(0) + gate*track.relu(),
                 moving_reward=torch.zeros_like(track), quality_reward=quality, quality_other=quality,
                 base_other=base-track, terminal_cost=-2.*failed.float(),
                 pitch_cost=pitch_cost, pitch_ref=shaping.pitch_ref.clone(),
                 span_cost=-_DT*.4*stretch*near*self.known.all(1),
                 hang_cost=-_DT*.10*hang.sum(1)*near)
        return sum(m[key] for key in REWARD_TERMS)
