"""Training-only movement and settling rewards for the V2 motor curriculum."""
from __future__ import annotations

import torch

from .spec import DT
from .tasks import PHASES

_PHASE_ID = {phase: i for i, phase in enumerate(PHASES)}
_WINDOW = round(.30 / DT)


class V2RewardState:
    """One causal 300 ms window per lane. A physical resume begins new episodes."""

    def __init__(self, num_envs, device='cpu'):
        self.phase = torch.full((num_envs,), -1, device=device, dtype=torch.long)
        self.segment = torch.full_like(self.phase, -1)
        self.sign = torch.zeros(num_envs, 3, device=device)
        self.ramp = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.axis_weight = torch.tensor([1., 1.2, 1.], device=device)
        # Each entry carries signed actual and requested displacement. The
        # shared circular index advances once for each vectorized env.step.
        self.history = torch.zeros(_WINDOW, num_envs, 6, device=device)
        self.cursor = 0
        self.age = torch.zeros_like(self.phase)
        self.forward_streak = torch.zeros_like(self.phase)
        self.started = torch.zeros_like(self.ramp)
        self.turn_origin = torch.zeros(num_envs, 2, device=device)
        self.stable_streak = torch.zeros_like(self.phase)
        self.established = torch.zeros_like(self.ramp)
        self.hold_origin = torch.zeros_like(self.turn_origin)

    def reset(self, ids):
        self.phase[ids] = -1
        self.segment[ids] = -1
        self.history[:, ids] = 0
        for state in (self.sign, self.ramp, self.age, self.forward_streak, self.started,
                      self.turn_origin, self.stable_streak, self.established, self.hold_origin):
            state[ids] = 0

    @torch.no_grad()
    def update(self, t):
        """Consume a pre-reset, post-physics reward frame exactly once."""
        from .rewards import world_to_yaw

        cmd = t['command']
        axes = cmd.abs() > 1e-7
        sign = cmd.sign() * axes
        phase = torch.tensor([_PHASE_ID[p] for p in t['phase']], device=cmd.device)
        segment, ramp = t['segment_index'], t['in_ramp']
        boundary = (phase != self.phase) | (segment != self.segment)
        changed = boundary | (sign != self.sign).any(-1) | (ramp != self.ramp)
        self.phase, self.segment, self.sign, self.ramp = phase, segment.clone(), sign, ramp.clone()

        active = t['recovery_training'] & ~t['up_task'] & ~t['padding']
        live = active & ~(t['done'] & ~t['task_completed'])
        # End-point tasks retain their own displacement and support-band terms.
        walking = live & ~t['endpoint_task'] & t['cruise'] & axes.any(-1)
        support = t['safe_support']
        tangential = (t['foot_tangent_speed'] * support).sum(-1)
        grounded = support.any(-1) & (tangential <= .10 * support.sum(-1))
        delta_xy = world_to_yaw(t['delta_world'], t['action_yaw'])
        actual = torch.cat((delta_xy, t['yaw_rate'][:, None] * DT), -1) * sign
        # Unsupported or sliding progress cannot be cashed in on the next stance.
        actual = torch.where(grounded[:, None], actual, actual.clamp_max(0))
        target = self._target(t, axes)
        self.history.masked_fill_(changed[None, :, None], 0.)
        self.history[self.cursor] = torch.cat((actual, target), -1)
        self.cursor = (self.cursor + 1) % _WINDOW
        self.age = torch.where(changed, 1, self.age + 1)
        distance, request = self.history.sum(0).chunk(2, -1)
        self.started &= ~boundary
        progress, start, sustained, reverse = self._movement(
            t, distance / request.clamp_min(1e-9), axes, actual, walking, grounded, changed, ramp)
        self.started |= start

        position = t['position'][:, :2]
        self.turn_origin = torch.where(changed[:, None], position - t['delta_world'][:, :2], self.turn_origin)
        pure_turn = walking & axes[:, 2] & ~axes[:, :2].any(-1)
        radius = torch.where(t['skill_level'] >= 4, .20, .30)
        excess = ((position - self.turn_origin).norm(dim=-1) - radius).clamp_min(0.)
        turn_drift = (excess / radius).square().clamp_max(4.) * pure_turn

        hold = live & t['hold_phase'] & ~axes.any(-1) & (t['request'].abs().amax(-1) <= 1e-7)
        stable = hold & t['stable']
        self.stable_streak = torch.where(stable, torch.where(boundary, 1, self.stable_streak + 1), 0)
        self.established &= ~boundary
        establish = (self.stable_streak == 25) & ~self.established
        self.hold_origin = torch.where(establish[:, None], position, self.hold_origin)
        self.established |= establish
        hold_drift = ((position - self.hold_origin).norm(dim=-1) / .10).square().clamp_max(4.)
        t['v2_terms'] = dict(
            direction_progress=progress * walking,
            start_event=start.float(), direction_motion=sustained.float(), reverse_motion=reverse.float(),
            turn_drift=turn_drift, stable_duration=self.stable_streak.clamp_max(25) / 25.,
            stable_event=establish.float(), hold_drift=hold_drift * hold * self.established,
        )

    def _target(self, t, axes):
        return t['command'].abs().clamp_min(.05) * axes * DT

    def _movement(self, t, net, axes, actual, walking, grounded, changed, ramp):
        ratio = net.clamp(-1., 1.)
        progress = (ratio * self.axis_weight).sum(-1) / axes.sum(-1).clamp_min(1)
        progress = torch.where(grounded, progress, progress.clamp_max(0))
        # A composite command needs progress on every requested axis.
        weakest = ratio.masked_fill(~axes, 1.).amin(-1)
        forward = walking & ~ramp & grounded & ((actual > 0) | ~axes).all(-1)
        self.forward_streak = torch.where(forward, torch.where(changed, 1, self.forward_streak + 1), 0)
        start = (self.forward_streak >= _WINDOW) & (weakest >= .30 - 1e-6) & ~self.started
        mature = walking & ~ramp & (self.age >= _WINDOW)
        sustained = mature & grounded & (weakest >= .60 - 1e-6)
        reverse = mature & (weakest <= -.20)
        return progress, start, sustained, reverse


def apply_v2_terms(t, velocity, raw, weighted):
    """Override moving V1 tracking only on V2 training lanes, preserving UP."""
    cmd = t['command']
    active = t['recovery_training'] & ~t['up_task'] & ~t['padding']
    moving = active & (cmd.abs().amax(-1) > 1e-7)
    xy = (velocity - cmd[:, :2]).square().sum(-1) / .25**2
    yaw = (t['yaw_rate'] - cmd[:, 2]).square() / .35**2
    for key, error, gain, penalty in (('velocity', xy, 2., .5), ('yaw_velocity', yaw, 1.2, .3)):
        bonus = torch.exp(-error)
        raw[key] = torch.where(moving, bonus, raw[key])
        weighted[key] = torch.where(moving, bonus * gain * DT, weighted[key])
        raw[key+'_error'] = error.clamp_max(4.) * moving
        weighted[key+'_error'] = -penalty * DT * raw[key+'_error']
    weighted['displacement'] = torch.where(active & ~t['endpoint_task'], 0., weighted['displacement'])
    # Event gains are paid once. All other gains are rates per second.
    scales = dict(direction_progress=DT, start_event=.3, direction_motion=.5*DT, reverse_motion=-.5*DT,
                  turn_drift=-DT, stable_duration=.5*DT, stable_event=.5, hold_drift=-DT)
    for key, value in t['v2_terms'].items():
        raw[key] = value
        weighted[key] = scales[key] * value
