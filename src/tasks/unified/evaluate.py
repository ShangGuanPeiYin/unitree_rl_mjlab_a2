"""Paired, deterministic first episodes for old skills and continuous descent."""
import hashlib
import json
import math
import os
import random
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..stairs.audit import evaluate as audit
from ..velocity.v10.checkpoint import state_fingerprint
from .env import DESCENTS, FLAT_SKILLS, make_env


ASCENTS = ('up15', 'up20')
GROUPS = (*FLAT_SKILLS, *ASCENTS)
QUALITY = frozenset({'surge', 'overspeed', 'slide', 'nonfoot', 'support_loss',
                     'under_supported', 'passive_transfer'})


def stair_grade(route, cases):
    """Keep the original audit intact. Only explicitly listed quality flags are advisory."""
    accepted = [_covered(route, r) and not set(r['failures']).difference(QUALITY)
                for r in cases]
    diagnostic = Counter(k for r in cases for k in
                         (set(r['failures']) | set(r['diagnostics'])) & QUALITY)
    return dict(accepted=sum(accepted), accepted_success=accepted,
                quality={k: diagnostic[k] for k in sorted(QUALITY)})


def _rollout(env, policy, student, flat):
    obs = env.reset()
    # Preserve the actual command, spawn offsets, yaw and joint perturbations
    # in row order. The privileged route is never an input to the student.
    initial = torch.cat((obs['proprio'], obs['route_error']), 1).cpu().numpy()
    n = env.num_envs
    lengths = torch.zeros(n, device=env.device, dtype=torch.long)
    over_limit = torch.zeros_like(lengths)
    peak = torch.zeros(n, device=env.device)
    if flat:
        horizon = env.flat_steps
        reports = []
    else:
        horizon = env.route.deadline
        frames = torch.empty(horizon, n, 31, device=env.device)
        reached = torch.zeros_like(lengths, dtype=torch.bool)
        failed = torch.zeros_like(reached)
    for step in range(horizon):
        actions = (policy(obs['proprio'], obs['history'], obs['student_map'])
                   if student else policy(obs))
        # Report the raw policy output before any downstream actuator limits.
        pending = lengths == 0
        magnitude = actions.abs().amax(1) * pending
        over_limit += (magnitude > 3)
        peak = torch.maximum(peak, magnitude)
        obs, _, done, info = env.step(actions)
        first = pending & done
        if flat:
            ids = info['ids']
            if len(ids):
                take = first[ids]
                reports.append({k: info[k][take] for k in (
                    'ids', 'skill', 'physical', 'success', 'rmse', 'yaw_rmse', 'duration', 'drift')})
        else:
            # No poses from subsequent episodes, even in the padding.
            frames[step] = torch.where(pending[:, None], info['frame'], 0.)
            reached |= first & info['reached']
            failed |= first & info['failed']
        lengths[first] = step + 1
        if lengths.all():
            break
    if not lengths.all():
        raise RuntimeError('incomplete first-episode evaluation')
    actions = lengths.cpu().numpy(), over_limit.cpu().numpy(), peak.cpu().numpy()
    if not flat:
        return initial, actions, (frames[:step+1].cpu().numpy(), actions[0],
                                  reached.cpu().numpy(), failed.cpu().numpy())
    rows = {k: torch.cat([r[k] for r in reports]).cpu().numpy() for k in reports[0]}
    order = rows['ids'].argsort()
    if (not np.array_equal(rows['ids'][order], np.arange(n))
            or not np.array_equal(rows['skill'][order], np.arange(n) % len(FLAT_SKILLS))
            or not np.array_equal(rows['duration'][order], lengths.cpu().numpy())):
        raise RuntimeError('misaligned flat episode reports')
    return initial, actions, {k: v[order] for k, v in rows.items()}


def _flat(rows, initial, limits):
    groups = {}
    for i, skill in enumerate(FLAT_SKILLS):
        mask = rows['skill'] == i
        flags = rows['success'][mask]
        reasons = dict(physical=int(rows['physical'][mask].sum()),
                       velocity_rmse=int((rows['rmse'][mask] > limits['velocity_rmse']).sum()),
                       yaw_rmse=int((rows['yaw_rmse'][mask] > limits['yaw_rmse']).sum()))
        if skill in ('spin', 'stop'):
            reasons['drift'] = int((rows['drift'][mask] > limits['spin_drift']).sum())
        groups[skill] = dict(
            passed=int(flags.sum()), success=flags.tolist(), physical=reasons['physical'], reasons=reasons,
            **{k: float(rows[k][mask].mean()) for k in ('rmse', 'yaw_rmse', 'drift')})
    cases = {k: v.tolist() for k, v in rows.items()}
    cases['command'] = initial[:, 6:9].tolist()
    return groups, cases


def _covered(route, result):
    # audit records a level only after three consecutive loaded samples.
    # Require both foot pairs to visit all levels in order and all feet to
    # finish on top, independently of its additional gait quality checks.
    invalid = {'short_approach', 'short_exit', 'missing_transfer', 'incomplete_foot',
               'skip_or_backstep', 'discontinuity', 'foot_discontinuity', 'inconsistent_motion'}
    return (result['reached'] and result['coverage'] == [route.levels+1]*2
            and invalid.isdisjoint(result['failures']))


def descent_progress(route, trace):
    """Count successive stable contacts for each pair, never infer footfalls from base x."""
    feet = trace[:, 9:21].reshape(-1, 4, 3).astype(float)
    level = np.clip(np.floor((feet[..., 0]+1e-7)/.20)+1, 0, route.levels)
    loaded = (trace[:, 21:25] >= 15) & (abs(feet[..., 2]-.032-route.rise*level) <= .012)
    k = np.where(loaded, level, -1).astype(int)
    stable = (k[2:] >= 0) & (k[2:] == k[1:-1]) & (k[2:] == k[:-2])
    counts = []
    for pair in (slice(0, 2), slice(2, 4)):
        first = np.full(route.levels+1, len(trace))
        ticks, legs = np.nonzero(stable[:, pair])
        np.minimum.at(first, k[2:, pair][ticks, legs], ticks)
        ordered = first[::-1]
        counts.append(int(np.cumprod((np.diff(ordered) > 0) & (ordered[1:] < len(trace))).sum()))
    return dict(front=counts[0], rear=counts[1], common=min(counts),
                edge_progress_m=float(route.length-.20-trace[:, 0].min()))


def _stairs(route, rollout, output):
    frames, lengths, reached, failed = rollout
    np.savez_compressed(output / 'traces.npz', frames=frames, lengths=lengths)
    cases, exit_errors = [], []
    for i, length in enumerate(lengths):
        trace = frames[:length, i]
        result = audit(route, trace)
        if (failed[i] != bool(trace[:, 30].any())
                or reached[i] != (result['exit_m'] >= 3 and not failed[i])
                or (not reached[i] and not failed[i] and length != route.deadline)):
            raise RuntimeError('inconsistent stair termination')
        # Project the signed body-frame command into world coordinates even on exit.
        yaw, vx, vy = trace[:, 5], trace[:, 6], trace[:, 7]
        speed = route.direction*route.speed
        error2 = (vx - speed*np.cos(yaw))**2 + (vy - speed*np.sin(yaw))**2
        exiting = trace[:, 0] >= route.length + .5 if route.direction > 0 else trace[:, 0] <= -.5
        if exiting.any():
            exit_errors.append(float(np.sqrt(error2[exiting].mean())))
        result.update(rmse=float(np.sqrt(error2.mean())), reached=bool(reached[i]))
        result['covered'] = _covered(route, result)
        if route.direction < 0:
            result['progress'] = descent_progress(route, trace)
        cases.append(result)
    strict = [r['passed'] for r in cases]
    covered = [r['covered'] for r in cases]
    row = dict(passed=int(reached.sum()), success=reached.tolist(), physical=int(failed.sum()),
               covered=sum(covered), covered_success=covered,
               coverage_mean=np.mean([r['coverage'] for r in cases], axis=0).tolist(),
               timeout=int((~failed & ~reached).sum()), strict_passed=sum(strict),
               strict_success=strict, reasons=dict(Counter(k for r in cases for k in r['failures'])),
               rmse=float(np.mean([r['rmse'] for r in cases])), exit_count=len(exit_errors),
               exit_rmse=float(np.mean(exit_errors)) if exit_errors else None,
               **stair_grade(route, cases))
    if route.direction < 0:
        row['common_mean'] = float(np.mean([r['progress']['common'] for r in cases]))
        for pair in ('front', 'rear'):
            row[pair+'_first'] = sum(r['progress'][pair] > 0 for r in cases)
    return row, cases


@contextmanager
def _preserve_rng(device):
    # Constructing an mjlab environment calls seed_rng, including global RNGs.
    state = random.getstate(), np.random.get_state(), os.environ.get('PYTHONHASHSEED')
    devices = [device] if torch.device(device).type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        try:
            yield
        finally:
            random.setstate(state[0])
            np.random.set_state(state[1])
            if state[2] is None:
                os.environ.pop('PYTHONHASHSEED', None)
            else:
                os.environ['PYTHONHASHSEED'] = state[2]


@torch.no_grad()
def evaluate(task, policy, *, student: bool, count: int, seed: int, device: str, output: Path):
    """Return groups keyed by skill. Count is per group, not the flat batch size."""
    if task not in ('flat', *ASCENTS, *DESCENTS) or type(count) is not int or count < 1:
        raise ValueError('invalid unified evaluation')
    flat = task == 'flat'
    output.mkdir(parents=True)
    n = count * len(FLAT_SKILLS) if flat else count
    training = policy.training
    fingerprint = state_fingerprint(policy.state_dict())
    with _preserve_rng(device):
        env = make_env(task, n, seed, device, evaluation=True)
        try:
            policy.eval()
            initial, action_stats, rollout = _rollout(env, policy, student, flat)
        finally:
            env.close()
            if training:
                policy.train()
    summary = dict(task=task, student=student, count=count, seed=seed,
                   physics_hz=env.physics_hz, control_hz=50)
    if flat:
        summary['flat_limits'] = env.config['flat_limits']
        groups, cases = _flat(rollout, initial, summary['flat_limits'])
    else:
        row, cases = _stairs(env.route, rollout, output)
        groups = {task: row}
        summary.update(route=asdict(env.route), passed=row['strict_passed'], accepted=row['accepted'],
                       reached=row['passed'], covered=row['covered'])
    for i, (skill, row) in enumerate(groups.items()):
        starts = initial[i::len(groups)]
        lengths, over, peak = (x[i::len(groups)] for x in action_stats)
        row.update(skill=skill, count=count, seed=seed, student=student,
                   control_steps=int(lengths.sum()), over_limit_steps=int(over.sum()),
                   over_limit_rate=float(over.sum()/lengths.sum()), action_abs_max=float(peak.max()),
                   policy_sha256=fingerprint, initial_sha256=hashlib.sha256(starts.tobytes()).hexdigest())
    payload = dict(summary=summary, groups=groups, cases=cases)
    (output / 'results.json').write_text(json.dumps(payload, allow_nan=False))
    return groups


def _valid(row, skill, student, count):
    if (not isinstance(row, dict) or row.get('skill') != skill or row.get('student') is not student
            or type(row.get('count')) is not int or row['count'] != count
            or type(row.get('seed')) is not int):
        return False
    for k in ('initial_sha256', 'policy_sha256'):
        if (not isinstance(row.get(k), str) or len(row[k]) != 64
                or not set(row[k]) <= set('0123456789abcdef')):
            return False
    ascent = skill in ASCENTS
    measures = [('passed', 'success')]
    if ascent:
        measures.extend([('covered', 'covered_success'), ('strict_passed', 'strict_success'),
                         ('accepted', 'accepted_success')])
    for metric, flags in measures:
        successes = row.get(flags)
        passed = row.get(metric)
        if (not isinstance(successes, list) or len(successes) != count
                or not all(type(flag) is bool for flag in successes)
                or type(passed) is not int or passed != sum(successes)):
            return False
    for k in (('rmse',) if ascent else ('rmse', 'yaw_rmse', 'drift')):
        if type(row.get(k)) not in (int, float) or not math.isfinite(row[k]) or row[k] < 0:
            return False
    if type(row.get('physical')) is not int or not 0 <= row['physical'] <= count-row['passed']:
        return False
    if ascent:
        return (type(row.get('timeout')) is int
                and row['timeout'] == count - row['passed'] - row['physical']
                and all(strict <= accepted <= covered <= ok for strict, accepted, covered, ok in zip(
                    row['strict_success'], row['accepted_success'], row['covered_success'], row['success'])))
    return True


def _paired(a, b):
    lost = sum(x and not y for x, y in zip(a, b))
    gained = sum(y and not x for x, y in zip(a, b))
    return dict(lost=lost, gained=gained, both_passed=sum(a)-lost, both_failed=len(a)-sum(a)-gained,
                delta=gained-lost, delta_rate=(gained-lost)/len(a))


def retention(baseline, student, count=128):
    """Compare matched worlds only. A short probe is diagnostic, never approval."""
    groups, reasons, policies = {}, [], set()
    if type(count) is not int or count < 1:
        raise ValueError('count must be positive')
    if count < 128:
        reasons.append('insufficient_sample')
    for skill in GROUPS:
        a, b = (table.get(skill) if isinstance(table, dict) else None for table in (baseline, student))
        if not _valid(a, skill, False, count) or not _valid(b, skill, True, count):
            reasons.append(f'{skill}:invalid_or_missing')
            continue
        if a['seed'] != b['seed'] or a['initial_sha256'] != b['initial_sha256']:
            reasons.append(f'{skill}:unpaired')
            continue
        policies.add(b['policy_sha256'])
        row = _paired(a['success'], b['success'])
        groups[skill] = row
        if 100*b['passed'] < 95*count:
            reasons.append(f'{skill}:low_success')
        if skill not in ASCENTS and 100*row['delta'] < -3*count:
            reasons.append(f'{skill}:regression')
        if b['physical'] > a['physical']:
            reasons.append(f'{skill}:physical')
        if skill in ASCENTS:
            row['covered'] = _paired(a['covered_success'], b['covered_success'])
            row['strict'] = _paired(a['strict_success'], b['strict_success'])
            row['accepted'] = _paired(a['accepted_success'], b['accepted_success'])
            if 100*b['accepted'] < 95*count:
                reasons.append(f'{skill}:low_safe_coverage')
    if len(policies) > 1:
        reasons.append('mixed_student_weights')
    return dict(eligible=not reasons, reasons=reasons, groups=groups)
