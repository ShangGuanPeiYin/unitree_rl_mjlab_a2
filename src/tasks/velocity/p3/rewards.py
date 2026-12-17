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
