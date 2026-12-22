"""Descent safety and gait quality. The control period is 20 ms."""
import math
import torch
from ..v10.spec import DT


def qualified(completed, steps, levels, frames, under, speed, command, slip, penetration,
              *, final=False):
    fraction, max_under, margin, max_slip = ((.65, .20, .10, .12) if final
                                             else (.50, .30, .15, .18))
    return (completed & (frames > 0) & (steps.amin(1) >= (levels * fraction).ceil())
            & (under <= max_under) & (speed <= command + margin)
            & (slip <= max_slip) & ~penetration)


def through_tread(feet, levels, rise):
    # Foot center below the underside of a legacy 1 cm tread. Exclude
    # mere compression of the 32 mm sphere and contact outside the width.
    x, y, z = feet.unbind(2)
    h = rise * (x / .2).floor().add(1)
    inside = (x >= 0) & (x < .2 * levels[:, None]) & (y.abs() < .4)
    platform = (x >= .2 * levels[:, None]) & (y.abs() < .6)
    top = torch.where(platform, rise * levels[:, None], h)
    return ((inside | platform) & (z < top - .01)).any(1)


class DescentQuality:
    def __init__(self, n, device):
        self.ticks = torch.zeros(n, 6, device=device, dtype=torch.long)
        self.totals = torch.zeros(n, 5, device=device)
        self.penetrated = torch.zeros(n, device=device, dtype=torch.bool)
        self.vz = torch.zeros(n, device=device)
        self.alpha = -math.expm1(-DT / .10)

    def reset(self, ids):
        self.ticks[ids] = 0
        self.totals[ids] = 0
        self.penetrated[ids] = False
        self.vz[ids] = 0.

    def step(self, down, flight, roll, pitch, clearance, speed, vz, support, slip_speed,
             penetration):
        count = support.sum(1)
        flags = torch.stack((roll.abs() > .8, pitch.abs() > 1.1, clearance < .20,
                             count == 0, speed > 1., count < 2), 1)
        self.ticks = (self.ticks + 1) * (flags & down[:, None])
        unsafe = ((self.ticks[:, :3] >= 3).any(1) | (self.ticks[:, 3] > 10)
                  | (self.ticks[:, 4] >= 10))
        self.penetrated |= down & penetration
        self.vz.lerp_(vz, self.alpha)
        self.totals += flight[:, None] * torch.stack((
            torch.ones_like(speed), (count < 2).float(), speed,
            (slip_speed * support).sum(1), count.float()), 1)
        return unsafe

    def metrics(self):
        frames, under, speed, slip, contacts = self.totals.unbind(1)
        return dict(frames=frames, under=under/frames.clamp_min(1),
                    speed=speed/frames.clamp_min(1), slip=slip/contacts.clamp_min(1),
                    penetration=self.penetrated)
