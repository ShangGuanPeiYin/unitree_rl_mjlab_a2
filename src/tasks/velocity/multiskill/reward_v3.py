"""Signed, support-gated progress for pure V3 movement segments."""
from __future__ import annotations

import math

import torch

from .reward_v2 import V2RewardState, _WINDOW
from .spec import DT

_STATIC = math.exp(-(1 / .65)**2)


class V3RewardState(V2RewardState):
    """Share the V2 displacement ring, reset boundaries and event latch."""

    def __init__(self, num_envs, device='cpu', *, include_forward=False):
        super().__init__(num_envs, device)
        self.include_forward = include_forward
        self.support = torch.zeros(_WINDOW, num_envs, dtype=torch.bool, device=device)

    def reset(self, ids):
        super().reset(ids)
        self.support[:, ids] = False

    def _target(self, t, axes):
        cmd = t['command']
        pure = (axes.sum(-1) == 1) & ((cmd[:, 0] <= 0) | self.include_forward)
        active = (t['recovery_training'] & t['motion_task'] & ~t['endpoint_task'] &
                  ~t['up_task'] & ~t['padding'] & t['cruise'] & ~t['in_ramp'] & pure)
        t['direction_active'] = active
        return torch.where(active[:, None], cmd.abs() * DT, super()._target(t, axes))

    def _movement(self, t, net, axes, actual, walking, grounded, changed, ramp):
        active = t['direction_active']
        old_progress, old_start, old_motion, reverse = super()._movement(
            t, net, axes, actual, walking & ~active, grounded, changed, ramp)
        # This index is the displacement slot just written by the shared update.
        self.support.masked_fill_(changed[None, :], False)
        self.support[self.cursor - 1] = grounded
        q = (net * axes).sum(-1)
        mature = active & (self.age >= _WINDOW)
        payable = mature & grounded & walking & ~t['failure']
        if 'valid' in t:
            payable &= t['valid']
        start = payable & (q >= .30 - 1e-6) & (self.support.sum(0) >= 12) & ~self.started
        sustained = payable & (q >= .60 - 1e-6) & (q <= 1.35 + 1e-6)
        kernel = (torch.exp(-((q - 1.) / .65).square()) - _STATIC) / (1. - _STATIC)

        def gated(value):
            return torch.where(payable, value, value.clamp_max(0.)) * mature

        t.update(direction_q=torch.where(active, q, 0.), valid_support=grounded,
                 direction_mature=mature, v3_terms=dict(
                     direction_tracking=gated(kernel),
                     direction_stall=(mature & (q < .10 - 1e-6)).float(),
                     direction_overspeed=(q - 1.2).clamp_min(0.).square().clamp_max(2.) * mature))
        return (torch.where(active, gated(q.clamp(-1., 1.)), old_progress),
                start | old_start, sustained | old_motion, reverse)


def apply_v3_terms(t, velocity, raw, weighted):
    """Replace the V2 movement terms only. V2 already scales start and sustain."""
    active = t['direction_active']
    for key in ('velocity', 'yaw_velocity', 'velocity_error', 'yaw_velocity_error',
                'overspeed', 'displacement', 'reverse_motion'):
        if key in raw:
            raw[key] = raw[key].masked_fill(active, 0.)
        weighted[key] = weighted[key].masked_fill(active, 0.)
    weighted['direction_progress'] = torch.where(active, .8 * DT * raw['direction_progress'],
                                                 weighted['direction_progress'])
    cmd = t['command']
    xy_error = ((velocity - cmd[:, :2]) / .25).square().clamp_max(4.)
    yaw_error = ((t['yaw_rate'] - cmd[:, 2]) / .35).square().clamp_max(4.)
    error = torch.cat((xy_error, yaw_error[:, None]), dim=1)
    raw['off_axis_error'] = error.masked_fill(cmd.abs() > 1e-7, 0.).sum(-1) * active
    raw.update(t['v3_terms'])
    for key, scale in (('off_axis_error', -.3), ('direction_tracking', 2.5),
                       ('direction_stall', -.25), ('direction_overspeed', -1.)):
        weighted[key] = raw[key] * scale * DT
