"""P3 body-frame commands, finite training budget and deterministic probes."""
import json
import math
from pathlib import Path

import torch

DEFAULT = Path(__file__).with_name('curriculum.json')
ROLES = ('reverse', 'strafe', 'diagonal', 'spin', 'turn', 'descend')
REVERSE, STRAFE, DIAGONAL, SPIN, TURN, DESCEND = range(len(ROLES))


def load_course(path=DEFAULT):
    cfg = json.loads(Path(path).read_text())
    if not 3 <= cfg['flat_seconds'] <= 6 or cfg['eval_interval'] < 1:
        raise ValueError('invalid episode or evaluation interval')
    if set(cfg['flat_limits']) != {'velocity_rmse', 'yaw_rmse', 'spin_drift'}:
        raise ValueError('invalid P3 flat limits')
    rewards = cfg['rewards']
    transfer = cfg.get('transfer')
    height = cfg.get('height_reward')
    if cfg.get('active_gait') and height is None:
        raise ValueError('active gait needs height rewards')
    if height is not None:
        if not transfer or cfg.get('solid_stairs') is not True:
            raise ValueError('quality course requires solid stairs and transfer')
        if set(height) != {'tracking', 'step', 'slip', 'support', 'excess', 'bottom', 'failure'} or not all(
                math.isfinite(x) and x > 0 for x in height.values()):
            raise ValueError('invalid height rewards')
        for key in ('quality_levels', 'final_levels'):
            rates = transfer.get(key, [])
            if len(rates) != 3 or not all(0 < v <= 1 for v in rates):
                raise ValueError('expected three quality thresholds')
    extra = set()
    if transfer is not None:
        strict = cfg['flat_limits']['velocity_rmse']
        promotion = transfer.get('promotion_velocity_rmse', strict)
        if not math.isfinite(promotion) or not 0 < strict <= promotion:
            raise ValueError('invalid promotion velocity RMSE')
        extra = {'motion', 'reach', 'impact'}
        if 'min_five' in transfer:
            if not transfer['min_descent'] <= transfer['min_five'] <= 1:
                raise ValueError('invalid five-step retention floor')
            extra.update({'down_overspeed', 'down_margin', 'vertical', 'vertical_margin',
                          'vertical_tau', 'vertical_peak', 'rear_calf'})
        if (not 1 <= transfer['stall_seconds'] <= 3 or
                not 0 < transfer['min_descent'] <= 1 or
                not 0 < transfer['min_flat'] <= 1 or
                not 0 < transfer['min_delayed_flat'] <= 1):
            raise ValueError('invalid descent thresholds')
    keys = {'velocity', 'yaw', 'velocity_variance', 'yaw_variance', 'overspeed', 'overspeed_margin'}
    if height is not None:
        keys.add('failure')
    if height is None:
        keys |= extra | {'step', 'descent_progress', 'bottom', 'failure'}
    if set(rewards) != keys:
        raise ValueError('invalid P3 reward keys')
    if any(not math.isfinite(v) or v <= 0 for v in (*rewards.values(), *cfg['flat_limits'].values())):
        raise ValueError('invalid P3 reward parameters')
    if not cfg['stages'] or len({s['name'] for s in cfg['stages']}) != len(cfg['stages']):
        raise ValueError('need distinct P3 stages')
    for s in cfg['stages']:
        if not s['name'].isidentifier() or len(set(s['levels'])) != len(s['levels']):
            raise ValueError('invalid stage name or duplicate stair levels')
        if transfer and (max(s['levels'], default=0) < 2 or
                         not 0 < s['minimum'] <= s['rounds']):
            raise ValueError('expected multi-step practice and positive round limits')
        if transfer and 'min_five' in transfer and 5 not in s['levels']:
            raise ValueError('five-step retention requires a five-step tile')
        if height is not None and s['levels'] != [5, 10, 20]:
            raise ValueError('height course requires all three stair lengths')
        lo, hi = s['speed']
        left, right = s['turn']
        if not (0 < s['reverse'] < 1 and 0 <= s['down'] < 1 - s['reverse']
                and 0 < lo <= hi <= .65 and 0 < left <= right <= 1.5
                and type(s['rounds']) is int and s['rounds'] > 0
                and type(s['delay_ms']) is int and 0 <= s['delay_ms'] <= 10
                and (.04 if cfg.get('active_gait') else .08) <= s.get('rise', .2) <= .2
                and bool(s['levels']) == bool(s['down'])
                and all(type(n) is int and 1 <= n <= 20 for n in s['levels'])):
            raise ValueError(f"invalid P3 stage {s['name']}")
    return cfg


def sample(stage, u):
    """Independent uniform draws, one row per new episode. Return role, tile, command."""
    flat = 1 - stage['down'] - stage['reverse']
    mix = (u[:, 0] - stage['down'] - stage['reverse']) / flat
    role = (1 + (4 * mix).floor().long()).clamp(1, 4)
    role[mix < 0] = REVERSE
    role[u[:, 0] < stage['down']] = DESCEND
    down = role == DESCEND
    tile = torch.where(down, 1 + (u[:, 1] * len(stage['levels'])).long(), 0)
    v = torch.lerp(*[u.new_tensor(x) for x in stage['speed']], u[:, 2])
    turn = torch.lerp(*[u.new_tensor(x) for x in stage['turn']], u[:, 3])
    sign = torch.where(u[:, 4] < .5, -1., 1.)
    angle = 2 * math.pi * u[:, 5]
    xy = torch.stack((angle.cos(), angle.sin()), 1) * v[:, None]
    # Exact cardinal directions as well as the entire circle and curved paths.
    xy[role == SPIN] = 0.
    xy[role == STRAFE, 0] = 0.
    xy[role == STRAFE, 1] = (sign * v)[role == STRAFE]
    longitudinal = (role == REVERSE) | down
    xy[longitudinal, 0] = -v[longitudinal]
    xy[longitudinal, 1] = 0.
    xy[down, 0] = -(.25 + .15 * u[down, 2])
    # Include forward and backward steering as well as arbitrary-direction arcs.
    axial = (role == TURN) & (u[:, 6] < .5)
    xy[axial, 0] = torch.where(u[axial, 5] < .5, -v[axial], v[axial])
    xy[axial, 1] = 0.
    omega = torch.where((role == SPIN) | (role == TURN), sign * turn, 0.)
    return role, tile, torch.cat((xy, omega[:, None]), 1)


def probe_draws(stage, n, device):
    """Balanced groups including both signs. No overlap with the training RNG."""
    g = torch.Generator(device=device).manual_seed(30191)
    u = torch.rand((n, 8), generator=g, device=device)
    count = 6 if stage['levels'] else 5
    i = torch.arange(n, device=device)
    role, replica = i % count, i // count
    start = stage['down'] + stage['reverse']
    u[:, 0] = start + (role.float() - .5) * (1 - start) / 4
    u[role == REVERSE, 0] = stage['down'] + stage['reverse'] / 2
    u[role == DESCEND, 0] = 0.
    if stage['levels']:
        u[:, 1] = ((replica % len(stage['levels'])) + .5) / len(stage['levels'])
    u[:, 4] = torch.where(replica % 2 == 0, .25, .75)
    u[role == DIAGONAL, 5] = ((replica[role == DIAGONAL] % 4) + .5) / 4
    return u
