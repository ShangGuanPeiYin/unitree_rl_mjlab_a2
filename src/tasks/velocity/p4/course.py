"""Balanced probes and independently gated stair lengths in each direction."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from ..p3 import course as p3
from ..v10.checkpoint import sha256
from ..v10.spec import ROOT

DEFAULT = Path(__file__).with_name('curriculum.json')
ROLES = (*p3.ROLES[:-1], 'forward', 'descend', 'ascend')
FORWARD, DESCEND, ASCEND = range(5, 8)


def load_course(path=DEFAULT):
    cfg = json.loads(Path(path).read_text())
    stages = cfg['stages']
    if not stages or len(set(s['name'] for s in stages)) != len(stages):
        raise ValueError('empty or duplicate stages')
    if not (0 < cfg['flat_limits']['velocity_rmse'] <= cfg['transfer']['promotion_velocity_rmse']
            and 3 <= cfg['flat_seconds'] <= 6 and cfg['eval_interval'] > 0):
        raise ValueError('invalid P4 flat limits')
    if 'cadence' in cfg:
        c = cfg['cadence']
        if (set(c) != {'stride_m', 'min_s', 'max_s', 'weight'}
                or any(not math.isfinite(v) or v <= 0 for v in c.values())
                or c['min_s'] > c['max_s'] or cfg['rewards']['switch'] != 0):
            raise ValueError('invalid cadence settings or per-switch bonus')
    if any(not math.isfinite(v) or v < 0 or (v == 0 and k != 'switch')
           for k, v in cfg['rewards'].items()):
        raise ValueError('invalid reward weight')
    for gate in cfg['gates'].values():
        if (not 0 < gate['clean'] <= gate['complete'] <= 1 or
                not 0 <= gate['diagonal'] <= 1 - gate['under'] <= 1 or
                not 0 <= gate['margin'] <= .10 or not 0 < gate['sequence'] <= 1 or
                gate['ratio'] < 1 or min(gate['hits'], gate['exit_rmse'], gate['dip']) < 0):
            raise ValueError('invalid stair quality gate')
    for low, high in cfg['commands'].values():
        if not 0 < low <= high <= 1.5:
            raise ValueError('invalid command range')
    for s in stages:
        if not (s['name'].isidentifier() and 0 < s['minimum'] <= s['rounds']
                and 1 <= s['post'] <= 12 and s['gate'] in cfg['gates']
                and type(s['delay_ms']) is int and 0 <= s['delay_ms'] <= 10
                and s['levels'] and len(set(s['levels'])) == len(s['levels'])
                and all(type(n) is int and 1 <= n <= 20 for n in s['levels'])
                and .08 <= s['rise'] <= .2):
            raise ValueError(f'invalid P4 stage {s}')
    path = ROOT / cfg['references']
    cfg['reference_sha256'] = sha256(path)
    with np.load(path, allow_pickle=False) as bank:
        for s in stages:
            for key in keys(s):
                if bank[key].shape != (1001, 29) or not np.isfinite(bank[key]).all():
                    raise ValueError(f'invalid reference {key}')
    return cfg


def keys(stage):
    return [f"{mode}_{round(stage['rise'] * 1000)}_{n}"
            for mode in ('down', 'up') for n in stage['levels']]


def references(cfg, stage, device):
    path = ROOT / cfg['references']
    if sha256(path) != cfg['reference_sha256']:
        raise ValueError('reference bank changed during training')
    with np.load(path, allow_pickle=False) as bank:
        data = np.stack([bank[key] for key in keys(stage)])
    return torch.as_tensor(data, device=device).reshape(2, -1, 1001, 29)


def sample(cfg, stage, u, probe=False):
    # 40% reverse descent, 30% ascent and 30% flat at reset.
    role = (u[:, 0] * 20).long().clamp_max(DESCEND)
    role[u[:, 0] >= .70] = ASCEND
    if probe:
        i = torch.arange(len(u), device=u.device)
        role, replica = i % len(ROLES), i // len(ROLES)
        count = len(stage['levels'])
        u[:, 1] = ((replica % count) + .5) / count
        u[:, 4] = torch.where(replica % 2 == 0, .25, .75)
        u[:, 5] = torch.where(role == p3.DIAGONAL, ((replica % 4) + .5) / 4, u[:, 5])
        u[(role == ASCEND) & ((replica // count) % 2 == 0), 2] = 1.
    down, up = role == DESCEND, role == ASCEND
    tile = torch.where(down | up, 1 + (u[:, 1] * len(stage['levels'])).long(), 0)
    commands = cfg['commands']
    # Reuse the P3 flat direction distribution, including reverse curvature.
    draws = u.clone()
    draws[:, 0] = .2 + (role.clamp_max(4).float() - .5) * .2
    flat = dict(speed=commands['flat'], turn=commands['turn'], down=0., reverse=.2, levels=[])
    _, _, cmd = p3.sample(flat, draws)
    for index, key, sign in ((FORWARD, 'flat', 1), (DESCEND, 'down', -1), (ASCEND, 'up', 1)):
        lo, hi = commands[key]
        mask = role == index
        cmd[mask, 0] = sign * (lo + (hi-lo)*u[mask, 2])
        cmd[mask, 1:] = 0
    return role, tile, cmd


def summarize(reports):
    if not reports:
        return {}
    table = {k: torch.cat([r[k] for r in reports]).cpu() for k in reports[0]}
    result = {}
    for idx, name in enumerate(ROLES):
        mask = table['role'] == idx
        if not mask.any():
            continue
        row = dict(episodes=int(mask.sum()))
        for key in ('success', 'promotion_success', 'timeout', 'physical', 'stalled'):
            row[key] = int(table[key][mask].sum())
        for key in ('rmse', 'yaw_rmse', 'duration', 'drift'):
            row[key] = float(table[key][mask].float().mean())
        if idx >= DESCEND:
            row['by_level'] = {}
            for n in table['levels'][mask].unique():
                selected = mask & (table['levels'] == n)
                group = dict(episodes=int(selected.sum()))
                for key in ('success', 'quality'):
                    group[key] = int(table[key][selected].sum())
                for key in ('progress', 'sequence', 'diagonal', 'under', 'hits', 'switches',
                            'margin', 'peak_vz', 'similarity'):
                    group[key] = float(table[key][selected].float().mean())
                if 'cycles' in table:
                    cycles = int(table['cycles'][selected].sum())
                    group['cycles'] = cycles
                    group['cadence_cost'] = float(table['cadence_cost'][selected].mean())
                    if cycles:
                        duration = float(table['stride_s'][selected].sum())
                        group['stride_hz'] = cycles / duration
                        group['swing_s'] = float(table['swing_s'][selected].sum()) / cycles
                        group['stance_s'] = duration / cycles - group['swing_s']
                        group['short_fraction'] = float(table['short_cycles'][selected].sum()) / cycles
                if idx == ASCEND:
                    crossed = selected & table['crossed']
                    group['crossed'] = int(crossed.sum())
                    if crossed.any():
                        for key in ('peak_ratio', 'dip', 'exit_rmse'):
                            group[key] = float(table[key][crossed].mean())
                row['by_level'][str(int(n))] = group
        result[name] = row
    return result


def assess(report, cfg, stage, *, final):
    tasks = report['tasks']
    flat = [tasks[name] for name in ROLES[:DESCEND]]
    strict = min(r['success']/r['episodes'] for r in flat)
    promotion = min(r['promotion_success']/r['episodes'] for r in flat)
    floor = cfg['transfer']['min_delayed_flat' if stage['delay_ms'] else 'min_flat']
    groups = [tasks[name]['by_level'][str(n)] for name in ROLES[DESCEND:] for n in stage['levels']]
    complete = min(g['success']/g['episodes'] for g in groups)
    quality = min(g['quality']/g['episodes'] for g in groups)
    limits = cfg['gates'][stage['gate']]
    stairs = complete >= limits['complete'] and quality >= limits['clean']
    # Dense tie-breaker while one of the hard flights still has no successes.
    def merit(g):
        smoothness = 0.
        if g.get('crossed'):
            excess = max(0., g['peak_ratio'] - 1.1)
            dip = max(0., g['dip'] - 2.)
            smoothness = (g['crossed']/g['episodes']
                          * math.exp(-excess - dip/10 - 4*g['exit_rmse']))
        return (.35*g['success']/g['episodes'] + .20*g['quality']/g['episodes']
                + .15*g['progress'] + .10*g['sequence'] + .10*g['similarity']
                + .05*g['diagonal'] + .05*(1-g['under']) - .05*min(g['hits'], 5)/5
                + .2*smoothness)
    score = (.25*complete + .25*quality + .4*sum(map(merit, groups))/len(groups)
             + .10*(strict if final else promotion))
    ascent = min(g['success']/g['episodes'] for g in tasks['ascend']['by_level'].values())
    return dict(score=score, ascent_min=ascent, flat_min=strict, promotion_flat_min=promotion,
                complete_min=complete, quality_min=quality, strict_passed=stairs and strict >= floor,
                passed=stairs and (strict if final else promotion) >= floor,
                gate='final' if final else 'promotion')
