"""Stair quality terms. The MPC path is visible only to the reward."""
import math

import torch

from ..p3.rewards import tracking
from ..v10.spec import DT


def support_pattern(loaded):
    """Exactly two diagonal contacts in FL, FR, RL, RR order."""
    count = loaded.sum(1)
    first = loaded[:, 0] & loaded[:, 3]
    other = loaded[:, 1] & loaded[:, 2]
    pair = torch.where(count == 2, first.long() - other.long(), 0)
    return pair, count < 2


def step_events(feet, support, surface, levels, rise, down, previous):
    """A skipped level cannot be reclaimed by rocking backwards."""
    height = (surface / rise).round().long().clamp_min(0)
    height = torch.minimum(height, levels[:, None])
    depth = torch.where(down[:, None], levels[:, None] - height, height)
    x, y, z = feet.unbind(2)
    valid = support & ((z - .032 - surface).abs() < .03) & ((height > 0) | (x < 0))
    best = torch.maximum(previous, torch.where(valid, depth, 0))
    delta = best - previous
    # The last tread and the platform share a top. Ignore their internal seam.
    left = x - .2*(height-1)
    right = torch.where(height == levels[:, None], .2*height + 14 - x, .2*height - x)
    margin = torch.minimum(torch.minimum(left, right), .4 - y.abs())
    margin = torch.where(height == 0, -x, margin)
    margin = torch.where(delta > 0, margin, .10).amin(1).clamp(0., .10)
    return best, (delta == 1).sum(1), (delta-1).relu().sum(1), margin


def similarity(target, pitch, joints, loaded, relative_feet):
    # A different leading diagonal is legitimate. Mirror joint signs at the hips.
    q = target[:, 1:13].reshape(-1, 4, 3)
    stance = target[:, 13:17]
    mirror = q.reshape(-1, 2, 2, 3).flip(2).reshape_as(q).clone()
    mirror[:, :, 0].neg_()
    direct = (joints - q.flatten(1)).square().mean(1)
    reverse = (joints - mirror.flatten(1)).square().mean(1)
    a = (loaded.float() - stance).abs().mean(1)
    b = (loaded.float() - stance.reshape(-1, 2, 2).flip(2).flatten(1)).abs().mean(1)
    # Mirror the entire pose together, including swing-foot height and reach.
    feet = target[:, 17:].reshape(-1, 4, 3)
    reflected = feet.reshape(-1, 2, 2, 3).flip(2).reshape_as(feet).clone()
    reflected[:, :, 1].neg_()
    dist_a = (relative_feet - feet).square().sum(2).mean(1)
    dist_b = (relative_feet - reflected).square().sum(2).mean(1)
    swap = reverse + .05*b + 5*dist_b < direct + .05*a + 5*dist_a
    return (torch.exp(-torch.where(swap, reverse, direct) / .10),
            1 - torch.where(swap, b, a), torch.exp(-(pitch-target[:, 0]).square() / .06),
            torch.exp(-torch.where(swap, dist_b, dist_a) / .012))


def crest_penalty(cfg, vx, command, pitch, pitch_rate):
    excess = (vx - 1.10*command).relu()
    dip = (-pitch - math.radians(2)).relu()
    return (cfg['crest_speed']*excess.square() + cfg['crest_pitch']*dip.square()
            + cfg['crest_rate']*(pitch_rate.abs() - .65).relu().square().clamp_max(9))


def refinement_rate(cfg, command, forward_speed, mid, crest, diagonal, under):
    # Reward controlled travel locally. Do not pay for standing at the lip.
    speed = command[:, 0].abs()
    moving = (forward_speed / .18).clamp(0., 1.)
    error = (forward_speed - speed).square()
    smooth = cfg['braking'] * (torch.exp(-error / .012) * moving - .5)
    # Backing down at twice the requested speed should lose the gait bonus.
    descending = mid & (command[:, 0] < 0)
    excess = (forward_speed - speed - .08).relu().clamp_max(1.)
    gait = cfg['gait'] * (moving * diagonal * (1-under) - 3*excess.square())
    return crest * smooth + descending * gait


def reward(cfg, command, stair, mid, flight, crest, velocity, angular, gravity, pitch, vz,
           delta_action, qdot, slip, y, yaw, forward_speed, match, diagonal, under,
           hit, new_hit, switched, good, skipped, margin, landed, quality, failed):
    rate, error, yaw_error = tracking(command, velocity, angular[:, 2], cfg)
    rate -= 4 * gravity[:, 1].square() + torch.where(flight, .15, 4.)*gravity[:, 0].square()
    rate -= .04 * angular[:, :2].square().sum(1) + .10*slip
    rate -= .008 * delta_action.square().sum(1) + .0003*qdot.square().sum(1)
    speed = command[:, 0].abs()
    rest = cfg['velocity'] * torch.exp(-speed.square() / cfg['velocity_variance'])
    fraction = (forward_speed / speed.clamp_min(.1)).clamp(-1., 1.)
    # Remove reward obtainable at rest. Positive imitation requires motion.
    moving = fraction.relu()
    route = cfg['motion']*(fraction-.65) - cfg['yaw'] - rest
    route -= 1.5*(y/.2).square().clamp_max(4) + 2*(1-yaw.cos())
    pose, load, tilt, foot = match
    imitation = cfg['pose']*(pose-.5) + cfg['contact']*(load-.5) + cfg['pitch']*(tilt-.5)
    imitation += cfg['feet']*(foot-.5)
    route += flight * moving * imitation + mid * moving * cfg['diagonal']*diagonal
    route -= flight * (cfg['unsupported']*under + cfg['vertical']*(vz.abs()-.5).relu().square().clamp_max(4))
    route -= hit * cfg['impact']
    route -= crest * crest_penalty(cfg, velocity[:, 0], command[:, 0], pitch, angular[:, 1])
    events = (cfg['step']*good/4 - cfg['skip']*skipped/4 - cfg['edge']*(1-margin/.04).relu()
              + cfg['switch']*switched*moving - cfg['collision']*new_hit
              + cfg['finish']*landed + cfg['quality']*quality)
    if 'braking' in cfg:
        route += refinement_rate(cfg, command, forward_speed, mid, crest, diagonal, under)
        events += cfg['touchdown'] * good * (margin / .04).clamp(0, 1) * (1-under)
    total = DT * (rate + stair*route) + torch.where(failed, -cfg['failure'], stair*events)
    return total, error, yaw_error


class FootCadence:
    """Count complete same-foot strides. Confirm both edges for two ticks."""
    def __init__(self, n, device):
        self.previous = torch.zeros(n, 4, dtype=torch.bool, device=device)
        self.loaded = torch.zeros_like(self.previous)
        self.landing = torch.full((n, 4), -1, dtype=torch.long, device=device)
        self.lift = torch.full_like(self.landing, -1)
        self.stats = {k: torch.zeros(n, device=device) for k in
                      ('cycles', 'stride_s', 'swing_s', 'short_cycles', 'cadence_cost')}

    def reset(self, ids):
        self.previous[ids] = self.loaded[ids] = False
        self.landing[ids] = self.lift[ids] = -1
        for counter in self.stats.values():
            counter[ids] = 0

    def update(self, raw, active, age, speed, cfg):
        now = age[:, None]
        confirmed = raw == self.previous
        touch = confirmed & raw & ~self.loaded
        leave = confirmed & ~raw & self.loaded
        self.previous.copy_(raw)
        self.loaded = torch.where(confirmed, raw, self.loaded)
        self.lift = torch.where(leave, now, self.lift)
        cycle = touch & (self.landing >= 0) & (self.lift > self.landing) & active[:, None]
        duration = (now - self.landing) * DT
        swing = (now - self.lift) * DT
        stance = (self.lift - self.landing) * DT
        self.landing = torch.where(touch, now, self.landing)
        # One-sided soft limits adapt to speed. No credit for waiting or extra steps.
        limit = (cfg['stride_m'] / speed.abs().clamp_min(.1)).clamp(
            cfg['min_s'], cfg['max_s'])[:, None]
        short = (limit - duration - 1e-6).relu() / limit
        brief = (1 - swing / (limit * .38)).relu() + (1 - stance / (limit * .42)).relu()
        cost = cfg['weight'] * ((short + .5 * brief) * cycle).sum(1) / 4
        self.stats['cycles'] += cycle.sum(1)
        self.stats['stride_s'] += (duration * cycle).sum(1)
        self.stats['swing_s'] += (swing * cycle).sum(1)
        self.stats['short_cycles'] += ((short > 0) & cycle).sum(1)
        self.stats['cadence_cost'] += cost
        return cost
