"""Rates integrated at the control period. Events are paid once."""
import torch
from ..v10.spec import DT


def tracking(command, velocity, yaw_rate, cfg):
    error = (velocity - command[:, :2]).square().sum(1)
    yaw_error = (yaw_rate - command[:, 2]).square()
    excess = (velocity.norm(dim=1) - command[:, :2].norm(dim=1)
              - cfg['overspeed_margin']).relu()
    rate = (cfg['velocity'] * torch.exp(-error / cfg['velocity_variance'])
            + cfg['yaw'] * torch.exp(-yaw_error / cfg['yaw_variance'])
            - cfg['overspeed'] * excess.square())
    return rate, error, yaw_error


def reward(cfg, command, down, velocity, angular, gravity, delta_action, qdot,
           slip, lateral, yaw, dx, steps_gained, landed, failed):
    rate, error, yaw_error = tracking(command, velocity, angular[:, 2], cfg)
    # The body pitches on a flight. Free motion has no fixed heading or world-y target.
    rate -= 4 * gravity[:, 1].square() + torch.where(down, .6, 4.) * gravity[:, 0].square()
    rate -= .04 * angular[:, :2].square().sum(1) + .10 * slip
    rate -= .008 * delta_action.square().sum(1) + .0003 * qdot.square().sum(1)
    rate -= down * (1.5 * (lateral / .2).square().clamp_max(4) + 2 * (1 - yaw.cos()))
    if 'descent_progress' not in cfg:
        return DT * rate - cfg['failure'] * failed, error, yaw_error
    progress = -cfg['descent_progress'] * dx * down
    events = cfg['step'] * steps_gained + cfg['bottom'] * landed
    total = DT * rate + progress + torch.where(failed, -cfg['failure'], events)
    return total, error, yaw_error


def landing(position, feet, support, vel, angular, gravity, yaw):
    # Require all four feet beyond the bottom edge and settled ground contacts.
    return ((position[:, 0] < -.45) & (position[:, 2] > .28) & (position[:, 2] < .55)
            & (feet[:, :, 0] < -.04).all(1) & (support.sum(1) >= 2)
            & (gravity[:, 2] < -.94) & (angular.norm(dim=1) < 1.5)
            & (vel[:, 0] < -.05) & (vel[:, 0] > -.65) & (vel[:, 1].abs() < .15)
            & (yaw.abs() < .30))


def step_credit(feet, support, levels, best, rise=.2):
    # Validate a *pair* of load-bearing feet on lower treads. A dangling leg,
    # a repeated visit, or reaching below the staircase cannot earn progress.
    lower = (levels[:, None] - ((feet[:, :, 2] - .032) / rise).round().long()).clamp_min(0)
    lower = torch.minimum(lower, levels[:, None])
    current = (lower * support).topk(2, dim=1).values[:, 1]
    new = torch.maximum(best, current)
    return new, new - best


def descent_credit(feet, support, surface_z, levels, rise, previous):
    """Track confirmed landings by foot, including the trailing (front) pair."""
    depth = (levels[:, None] - (surface_z / rise).round().long()).clamp_min(0)
    depth = torch.minimum(depth, levels[:, None])
    supported = support & ((feet[:, :, 2] - .032 - surface_z).abs() < .03)
    best = torch.maximum(previous, torch.where(supported, depth, 0))
    # A skipped tread cannot collect several bonuses in a single landing.
    advanced = (best > previous).float()
    credit = .35 * advanced[:, :2].sum(1) + .15 * advanced[:, 2:].sum(1)
    return best, credit


def motion_window(x, marker, ticks, down, limit):
    """A new 5 cm high-water mark resets the timer. Rocking cannot reset it."""
    advanced = (marker - x) >= .05
    marker = torch.where(advanced, x, marker)
    ticks = torch.where(down & ~advanced, ticks + 1, 0)
    return marker, ticks, down & (ticks >= limit)


def descent_rate(cfg, command, dx, angular, vertical_speed, feet, position, touching, *,
                 speed=None, filtered_vz=None, rear_contact=None, rise=.2):
    # Subtract the yaw/velocity reward attainable at rest. Use signed motion
    # up to target speed, so simply standing at the lip loses reward.
    rest = cfg['velocity'] * torch.exp(-command[:, 0].square() / cfg['velocity_variance'])
    fraction = (-dx / DT / command[:, 0].abs().clamp_min(.1)).clamp(-1., 1.)
    rate = -cfg['yaw'] - rest + cfg['motion'] * (fraction - .65)
    # Penalize sustained overreach before a thigh hits the upper edge. Do not
    # impose a level body or demand that front and rear feet share a tread.
    reach = feet[:, :2, 0].mean(1) - position[:, 0]
    split = feet[:, :2, 2].mean(1) - feet[:, 2:, 2].mean(1)
    rate -= cfg['reach'] * (reach - .34).relu().clamp_max(.25) * (split > .07)
    rate -= cfg['impact'] * touching.float()
    rate -= .35 * (angular[:, 1].abs() - 1.).relu().square().clamp_max(9)
    if 'down_overspeed' in cfg:
        target = command[:, 0].abs()
        excess = (speed - target - cfg['down_margin']).relu()
        limit = target * (rise / .20) + cfg['vertical_margin']
        sustained = (-filtered_vz - limit).relu()
        # Keep an instantaneous guard for drops faster than the filtered signal.
        peak = (-vertical_speed - cfg['vertical_peak']).relu()
        rate -= cfg['down_overspeed'] * excess.square()
        rate -= cfg['vertical'] * torch.maximum(sustained, peak).square().clamp_max(4)
        rate -= cfg['rear_calf'] * rear_contact.float()
    else:
        rate -= 2. * (-vertical_speed - .65).relu().square().clamp_max(4)
    return rate


def height_reward(cfg, command, velocity, yaw_rate, rise, vz, valid_steps,
                  support, support_ticks, slip_speed, success, failed, shaping=None):
    """Six descent terms. All rates integrate over DT, events pay once."""
    target = command[:, 0].abs()
    error = (velocity - command[:, :2]).square().sum(1)
    rest = torch.exp(-target.square() / .04)
    tracking_rate = cfg['tracking'] * (torch.exp(-error / .04) - rest)
    # Do not reward spinning or waiting at the edge.
    tracking_rate -= .25 * yaw_rate.square()
    slip = (support * slip_speed.square()).sum(1)
    count = support.sum(1)
    under = (2 - count).clamp_min(0) * (support_ticks >= 3)
    excess = (velocity.norm(dim=1) - target - .08).relu()
    drop = (-vz - target * (rise / .20) - .12).relu()
    rate = (tracking_rate - cfg['slip'] * slip - cfg['support'] * under
            - cfg['excess'] * (excess.square() + drop.square()))
    events = cfg['step'] * valid_steps.sum(1) + cfg['bottom'] * success
    if shaping is not None:
        from .active import components
        terms = components(cfg, tracking_rate, slip_speed, under, excess, drop, shaping)
        return sum(terms.values()) + torch.where(failed, -cfg['failure'], events)
    return DT * rate + torch.where(failed, -cfg['failure'], events)
