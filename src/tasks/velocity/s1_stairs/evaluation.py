"""Paired S1 stair/retention evaluation and first-terminal evidence videos.

The original v10 physical endpoint and quality grader remain authoritative.
Failures and timeouts remain in the frozen denominator. Evaluation uses mean
policy actions; no old teacher routing, optimizer, or training ledger is loaded.
"""
from __future__ import annotations

from collections import Counter
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import random
import time
import uuid

import numpy as np
import torch

from ..v10 import cases as original_cases
from ..v10.checkpoint import atomic_json, release_host_memory, sha256
from ..v10.evaluation import EpisodeMetrics
from ..v10.trace import FAILURES, TraceBatchV2, action_snapshot

PROTOCOL = 'a2-s1-stairs-evaluation-v1'
WIDTHS = {'dev': (.8, 1.2, 4.), 'final': (.8, 1., 1.2, 1.6, 2.4, 3.2, 4.)}
REPLICAS = {'dev': 20, 'final': 100, 'keep': 100}


def evaluation_groups(kind='dev'):
    """27 development, 63 held-out final, or 37 preservation groups."""
    rows = []
    if kind in WIDTHS:
        rows = [dict(task='S_ROUTE', speed=v, stop_mode='top', width=w,
                     encoding='G', stairs=n)
                for w in WIDTHS[kind] for n in (10, 20, 40) for v in (.3, .5, .6)]
    elif kind == 'keep':
        rows.extend(dict(task='F_WALK', speed=v, stop_mode='none') for v in (.3, .5, .6))
        rows.append(dict(task='F_STAND', speed=0., stop_mode='none'))
        rows.extend(dict(task='F_STOP', speed=v, stop_mode=m)
                    for v in (.3, .5, .6) for m in ('instant', 'ramp_2s'))
        for h in (2., 4., 8.):
            for w in (.8, 1.2, 4.):
                rows.append(dict(task='P_WALK', height=h, width=w, encoding='G', speed=.5, stop_mode='none'))
                rows.extend(dict(task='P_STOP', height=h, width=w, encoding='G', speed=.5, stop_mode=m)
                            for m in ('instant', 'ramp_2s'))
    else:
        raise ValueError(f'unknown evaluation kind: {kind}')
    return [dict(row, group_id=original_cases.digest(row)) for row in rows]


def build_manifest(kind='dev', seed=42, replicas=None):
    """Case states use the v10 jitter contract and independent suite seed streams."""
    replicas = REPLICAS[kind] if replicas is None else int(replicas)
    if replicas <= 0:
        raise ValueError('replicas must be positive')
    result = []
    for group in evaluation_groups(kind):
        for index in range(replicas):
            identity = dict(protocol=PROTOCOL, suite=kind, evaluation_seed=int(seed),
                            group=group['group_id'], index=index)
            case_seed = int(original_cases.digest(identity)[:16], 16)
            rng = random.Random(case_seed)
            row = dict(group, **identity, seed=case_seed, course='D2',
                       spawn_x=(-1. + rng.uniform(-.1, .1) if group['task'] == 'S_ROUTE'
                                else 1. + rng.uniform(-.05, .05)),
                       initial_joint_offsets=[rng.uniform(-.01, .01) for _ in range(12)],
                       spawn_y=0., yaw=0., roll=0., pitch=0., clearance=.4,
                       initial_linear_velocity=[0.] * 3, initial_angular_velocity=[0.] * 3,
                       initial_joint_velocity=[0.] * 12)
            row['max_steps'] = original_cases.max_steps(row)
            row['case_sha256'] = original_cases.digest(row)
            result.append(row)
    return result


def wilson_interval(successes, denominator, z=1.959963984540054):
    if not 0 <= successes <= denominator or denominator <= 0:
        raise ValueError('invalid binomial denominator')
    p = successes / denominator
    d = 1 + z * z / denominator
    center = (p + z * z / (2 * denominator)) / d
    radius = z * math.sqrt(p * (1 - p) / denominator + z * z / (4 * denominator ** 2)) / d
    return [0. if successes == 0 else max(0., center - radius),
            1. if successes == denominator else min(1., center + radius)]


def summarize_group(results):
    n = len(results)
    if not n or len({r['case_sha256'] for r in results}) != n:
        raise ValueError('empty or duplicate evaluation cases')
    successes = sum(bool(r['passed']) for r in results)
    reasons = Counter(reason for r in results for reason in r['reasons'])
    failures = Counter(reason for r in results for reason in r.get('failure_tags', []))
    return dict(successes=successes, denominator=n, success_rate=successes / n,
                wilson_95=wilson_interval(successes, n), reasons=dict(reasons), failure_tags=dict(failures))


def _versions():
    result = {}
    for name in ('torch', 'mujoco', 'mujoco-warp', 'mjlab'):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = 'unavailable'
    return result


def _identity(checkpoint, manifest, code_sha256, device):
    if not isinstance(code_sha256, str) or len(code_sha256) != 64:
        raise ValueError('a complete code SHA256 is required for evaluation/cache identity')
    return dict(protocol=PROTOCOL, checkpoint_sha256=sha256(checkpoint),
                manifest_sha256=original_cases.digest(manifest), code_sha256=code_sha256,
                packages=_versions(), device=str(device), action_mode='deterministic_mean',
                control_dt=.02, physics_dt=.005, first_terminal=True)


def _load_policy(checkpoint, device):
    from ..v10.model import V10ActorCritic
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if not isinstance(state, dict) or 'model' not in state:
        raise ValueError('checkpoint has no complete model state')
    model = V10ActorCritic()
    model.load_state_dict(state['model'], strict=True)
    del state
    return model.to(device).eval().requires_grad_(False)


class EvaluationCosts:
    """Append-only reservations: a crash can overcharge one step, never refund it."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.reserved = {}
        self.executed = set()
        if self.path.exists():
            with self.path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    uid = row['id']
                    if row['event'] == 'reserve':
                        if uid in self.reserved or row['samples'] <= 0:
                            raise ValueError('invalid evaluation reservation')
                        self.reserved[uid] = row['samples']
                    elif row['event'] == 'executed':
                        if uid not in self.reserved or uid in self.executed:
                            raise ValueError('invalid evaluation execution receipt')
                        self.executed.add(uid)
                    else:
                        raise ValueError('unknown evaluation ledger event')

    def _append(self, row):
        with self.path.open('a') as stream:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
            stream.flush()
            os.fsync(stream.fileno())

    def reserve(self, samples, details):
        uid = uuid.uuid4().hex
        self._append(dict(event='reserve', id=uid, samples=int(samples), details=details, time=time.time()))
        self.reserved[uid] = int(samples)
        return uid

    def commit(self, uid):
        if uid not in self.reserved or uid in self.executed:
            raise ValueError('unknown/already executed evaluation reservation')
        self._append(dict(event='executed', id=uid, time=time.time()))
        self.executed.add(uid)

    def report(self):
        return dict(charged_samples=sum(self.reserved.values()),
                    executed_samples=sum(self.reserved[i] for i in self.executed),
                    uncertain_samples=sum(n for i, n in self.reserved.items() if i not in self.executed))


def _frame_rows(frame, n):
    fields = ('command', 'position', 'v_body', 'v_world', 'roll_deg', 'pitch_deg',
              'clearance', 'safe_support', 'stable', 'top_event', 'failure', 'timeout')
    values = {key: frame[key].detach().cpu().numpy() for key in fields}
    return [dict({key: values[key][i] for key in fields}, phase=frame['phase'][i]) for i in range(n)]


def _cache_read(path, identity):
    if not path.exists():
        return None
    entry = json.loads(path.read_text())
    report = entry['report']
    if (entry.get('identity') != identity or entry.get('report_sha256') != original_cases.digest(report)
            or not report.get('complete')):
        raise ValueError('invalid evaluation cache identity or contents')
    return report


def run_suite(checkpoint, output_dir, *, kind='dev', device='cuda:0', seed=42,
              code_sha256, replicas=None, cache_dir=None, before_step=None, on_step=None,
              save_traces=False):
    """Evaluate every group, with no early stopping or dropped failures.

    ``before_step(samples, details) -> token`` and ``on_step(samples, token)``
    let the caller additionally journal costs. A local durable ledger always
    records reservations and completed physical steps. Caller owns the GPU lock.
    """
    from .env import S1StairsEnv
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = REPLICAS[kind] if replicas is None else int(replicas)
    manifest = build_manifest(kind, seed, n)
    identity = _identity(checkpoint, manifest, code_sha256, device)
    key = original_cases.digest(identity)
    cache_path = Path(cache_dir) / f'{key}.json' if cache_dir is not None else None
    if cache_path is not None:
        cached = _cache_read(cache_path, identity)
        if cached is not None:
            result = dict(cached, cache_hit=True, physical_samples=0, effective_samples=0,
                          padding_samples=0, cached_physical_samples=cached['physical_samples'],
                          cached_costs=cached['costs'], costs=EvaluationCosts(out / 'evaluation_costs.jsonl').report(),
                          cached_elapsed_seconds=cached['elapsed_seconds'], elapsed_seconds=0.)
            atomic_json(out / 'result.json', result)
            return result
    atomic_json(out / 'cases.json', dict(identity=identity, cases=manifest))
    costs = EvaluationCosts(out / 'evaluation_costs.jsonl')
    model = _load_policy(checkpoint, device)
    group_results = {}
    physical = effective = padding = 0
    started = time.monotonic()
    try:
        for offset in range(0, len(manifest), n):
            batch = manifest[offset:offset + n]
            if len({case['max_steps'] for case in batch}) != 1:
                raise ValueError('evaluation group must share its physical step bound')
            gid = batch[0]['group_id']
            env = traces = obs = info = action = metrics = None
            try:
                env = S1StairsEnv(num_envs=n, seed=int(seed), device=device, cases=batch, auto_reset=False)
                metrics = [EpisodeMetrics(case) for case in batch]
                traces = TraceBatchV2(n, [case['max_steps'] for case in batch]) if save_traces else None
                active = set(range(n))
                first = {}
                tags = [set() for _ in batch]
                obs = env.observe()
                for step in range(batch[0]['max_steps']):
                    with torch.no_grad():
                        action = model(obs)
                        if len(active) != n:
                            inactive = sorted(set(range(n)) - active)
                            action[inactive] = 0.
                    snapshot = action_snapshot(obs) if traces is not None else None
                    details = dict(kind=kind, group_id=gid, step=step, identity=key)
                    reservation = costs.reserve(n, details)
                    token = before_step(n, details) if before_step is not None else None
                    obs, _, done, info = env.step(action)
                    costs.commit(reservation)
                    if on_step is not None:
                        on_step(n, token)
                    physical += n
                    effective += len(active)
                    padding += n - len(active)
                    rows = _frame_rows(info['frame'], n)
                    if traces is not None:
                        traces.append(snapshot, info['frame'], active)
                    masks = {name: info['frame']['failure_masks'][name].detach().cpu().tolist() for name in FAILURES}
                    for i in active:
                        metrics[i].update(rows[i])
                        tags[i].update(name for name in FAILURES if masks[name][i])
                    terminals = {int(ep['env_id']) for ep in info['episodes']} & active
                    for i in terminals:
                        result = metrics[i].finish(completed=True)
                        result['failure_tags'] = sorted(tags[i])
                        first[i] = result
                        if traces is not None:
                            traces.save(i, out / f'trace_{batch[i]["case_sha256"]}.npz', metrics[i].rows[:metrics[i].count])
                    active -= terminals
                    if not active:
                        break
                # A buggy environment failing to emit its terminal cannot erase cases.
                for i in sorted(active):
                    result = metrics[i].finish(completed=False)
                    result['failure_tags'] = sorted(tags[i] | {'missing_terminal'})
                    first[i] = result
                ordered = [first[i] for i in range(n)]
                group_results[gid] = ordered
                atomic_json(out / f'group_{offset // n:03d}.json', dict(group=batch[0], results=ordered, summary=summarize_group(ordered)))
                progress = dict(completed_groups=len(group_results), planned_groups=len(manifest) // n,
                                physical_samples=physical, effective_samples=effective, padding_samples=padding,
                                costs=costs.report())
                atomic_json(out / 'progress.json', progress)
                print('[s1_evaluation] ' + json.dumps(dict(kind=kind, **progress)), flush=True)
            finally:
                if env is not None:
                    env.close()
                env = traces = obs = info = action = metrics = None
                release_host_memory()
                if str(device).startswith('cuda'):
                    torch.cuda.empty_cache()
        result = dict(identity=identity, kind=kind, seed=int(seed), replicas=n, groups=group_results,
                      summaries={gid: summarize_group(rows) for gid, rows in group_results.items()},
                      complete=len(group_results) == len(evaluation_groups(kind)),
                      diagnostic_only=n != REPLICAS[kind], tested_case_count=sum(map(len, group_results.values())),
                      planned_case_count=len(manifest), physical_samples=physical, effective_samples=effective,
                      padding_samples=padding, costs=costs.report(), elapsed_seconds=time.monotonic() - started,
                      checkpoint_sha256=identity['checkpoint_sha256'], manifest_sha256=identity['manifest_sha256'],
                      code_sha256=code_sha256, protocol=PROTOCOL, cache_hit=False)
        atomic_json(out / 'result.json', result)
        if cache_path is not None:
            atomic_json(cache_path, dict(identity=identity, report_sha256=original_cases.digest(result), report=result))
        return result
    finally:
        del model
        release_host_memory()
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()


def compare_reports(candidate, baseline, *, final=False, retention=False):
    """Strict paired denominators; final stair requirement is >=98/100 per group."""
    for name in ('manifest_sha256', 'kind', 'replicas', 'code_sha256', 'protocol'):
        if candidate[name] != baseline[name]:
            raise ValueError(f'paired evaluation identity mismatch: {name}')
    if not candidate['complete'] or not baseline['complete']:
        raise ValueError('paired evaluation must include all planned cases')
    kind = candidate['kind']
    if retention != (kind == 'keep') or final != (kind == 'final'):
        raise ValueError('acceptance mode disagrees with suite')
    expected_groups = {row['group_id'] for row in evaluation_groups(kind)}
    if set(candidate['groups']) != expected_groups or set(baseline['groups']) != expected_groups:
        raise ValueError('paired evaluation group coverage mismatch')
    n = REPLICAS[kind]
    reasons = []
    if candidate.get('diagnostic_only') or baseline.get('diagnostic_only') or candidate['replicas'] != n:
        reasons.append('diagnostic_denominator')
    groups = {}
    ctotal = btotal = 0
    for gid in sorted(expected_groups):
        c, b = candidate['groups'][gid], baseline['groups'][gid]
        cids, bids = [r['case_sha256'] for r in c], [r['case_sha256'] for r in b]
        if len(c) != n or len(b) != n or len(set(cids)) != n or set(cids) != set(bids) or len(set(bids)) != n:
            reasons.append('invalid_denominator:' + gid)
        cs, bs = summarize_group(c), summarize_group(b)
        ctotal += cs['successes']
        btotal += bs['successes']
        if retention:
            passed = cs['success_rate'] + 1e-12 >= bs['success_rate'] - .05
        elif final:
            passed = cs['successes'] >= 98 and cs['denominator'] == 100
        else:
            # Development measures ranking; it is not a held-out final pass.
            passed = True
        if not passed:
            reasons.append(('retention_group_drop:' if retention else 'stairs_below_98:') + gid)
        groups[gid] = dict(candidate=cs, baseline=bs, passed=passed,
                           success_rate_delta=cs['success_rate'] - bs['success_rate'])
    denominator = len(expected_groups) * n
    aggregate_delta = (ctotal - btotal) / denominator
    if retention and aggregate_delta < -.02 - 1e-12:
        reasons.append('retention_aggregate_drop')
    rates = [row['candidate']['success_rate'] for row in groups.values()]
    return dict(passed=not reasons, reasons=reasons, kind=kind, final_acceptance=final,
                retention_acceptance=retention, groups=groups, successes=ctotal,
                baseline_successes=btotal, denominator=denominator,
                aggregate_success_rate_delta=aggregate_delta, worst_group_success_rate=min(rates),
                mean_group_success_rate=sum(rates) / len(rates),
                candidate_sha256=candidate['checkpoint_sha256'], baseline_sha256=baseline['checkpoint_sha256'])


def candidate_rank(stairs_comparison, retention_comparison):
    """Only preservation-eligible candidates may replace best; lexicographic rank."""
    if not retention_comparison['passed'] or not stairs_comparison['passed']:
        return None
    if stairs_comparison['candidate_sha256'] != retention_comparison['candidate_sha256']:
        raise ValueError('stair and retention candidate identities differ')
    return (stairs_comparison['worst_group_success_rate'], stairs_comparison['mean_group_success_rate'])


def run_paired_evaluation(candidate_checkpoint, baseline_checkpoint, output_dir, *, kind='dev',
                          device='cuda:0', seed=42, code_sha256, replicas=None, cache_dir=None,
                          before_step=None, on_step=None, save_traces=False):
    out = Path(output_dir)
    common = dict(kind=kind, device=device, seed=seed, code_sha256=code_sha256, replicas=replicas,
                  before_step=before_step, on_step=on_step, save_traces=save_traces)
    baseline = run_suite(baseline_checkpoint, out / 'baseline', cache_dir=cache_dir, **common)
    candidate = run_suite(candidate_checkpoint, out / 'candidate', **common)
    comparison = compare_reports(candidate, baseline, final=kind == 'final', retention=kind == 'keep')
    result = dict(comparison=comparison, candidate=candidate, baseline=baseline,
                  physical_samples=candidate['physical_samples'] + baseline['physical_samples'])
    atomic_json(out / 'paired_result.json', result)
    return result


def configure_follow_camera(camera, target):
    # Follow from the approach side (negative x): a forward camera intersects
    # the wide platform before the robot reaches the upper steps.
    camera.distance, camera.azimuth, camera.elevation = 3., 45., -25.
    camera.lookat[:] = target
    return camera


def play_case(checkpoint, output_path, *, case=None, device='cuda:0', seed=42,
              code_sha256, width=1280, height=720, before_step=None, on_step=None,
              terminal_hold_seconds=3.):
    """Record exactly one full case to its first terminal and freeze the last pose."""
    import mujoco
    from PIL import Image, ImageDraw
    from .env import S1StairsEnv
    from ..v09.video import FFmpegWriter
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    if case is None:
        case = next(row for row in build_manifest('dev', seed)
                    if row['width'] == 4. and row['stairs'] == 10 and row['speed'] == .3)
    case = dict(case)
    identity = _identity(checkpoint, [case], code_sha256, device)
    costs = EvaluationCosts(path.with_suffix('.costs.jsonl'))
    model = _load_policy(checkpoint, device)
    env = renderer = writer = None
    try:
        env = S1StairsEnv(num_envs=1, seed=int(seed), device=device, cases=[case], auto_reset=False)
        cpu_model = env.model_for_render(0)
        data = mujoco.MjData(cpu_model)
        cpu_model.vis.global_.offwidth = max(width, cpu_model.vis.global_.offwidth)
        cpu_model.vis.global_.offheight = max(height, cpu_model.vis.global_.offheight)
        renderer = mujoco.Renderer(cpu_model, height=height, width=width)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        configure_follow_camera(camera, env.robot.data.root_link_pos_w[0].detach().cpu().numpy())
        writer = FFmpegWriter(path, width=width, height=height, fps=25)
        metrics = EpisodeMetrics(case)
        traces = TraceBatchV2(1, [case['max_steps']])
        poses, velocities, audit = [], [], []
        tags = set()

        def capture(step, frame=None, terminal=False):
            data.qpos[:] = env.sim.data.qpos[0].detach().cpu().numpy()
            data.qvel[:] = env.sim.data.qvel[0].detach().cpu().numpy()
            data.time = step * .02
            mujoco.mj_forward(cpu_model, data)
            camera.lookat[:] = env.robot.data.root_link_pos_w[0].detach().cpu().numpy()
            renderer.update_scene(data, camera=camera)
            picture = Image.fromarray(renderer.render()).convert('RGB')
            draw = ImageDraw.Draw(picture)
            phase = frame['phase'][0] if frame is not None else env.states[0].phase
            draw.rectangle((0, 0, width, 52), fill=(12, 15, 19))
            draw.text((8, 7), f"S1 G | {case['task']} N={case.get('stairs', '-')} W={case.get('width', '-')}m v={case['speed']}m/s", fill='white')
            draw.text((8, 28), f"t={data.time:.2f}s phase={phase} terminal={terminal} failures={','.join(sorted(tags)) or 'none'}", fill='white')
            image = np.asarray(picture).copy()
            writer.write(image)
            audit.append(dict(step=step, terminal=terminal, simulation_time=data.time))
            return image

        capture(0)
        obs = env.observe()
        terminal = False
        last_image = None
        for step in range(1, case['max_steps'] + 1):
            snapshot = action_snapshot(obs)
            with torch.no_grad():
                action = model(obs)
            details = dict(kind='play', case_sha256=case['case_sha256'], step=step)
            reservation = costs.reserve(1, details)
            token = before_step(1, details) if before_step is not None else None
            obs, _, done, info = env.step(action)
            costs.commit(reservation)
            if on_step is not None:
                on_step(1, token)
            poses.append(env.sim.data.qpos[0].detach().cpu().numpy().copy())
            velocities.append(env.sim.data.qvel[0].detach().cpu().numpy().copy())
            metrics.update(_frame_rows(info['frame'], 1)[0])
            traces.append(snapshot, info['frame'], {0})
            tags.update(name for name in FAILURES if bool(info['frame']['failure_masks'][name][0]))
            terminal = bool(info['episodes'])
            if step % 2 == 0 or terminal:
                last_image = capture(step, info['frame'], terminal)
            if terminal:
                break
        if not terminal:
            raise RuntimeError('play case reached hard bound without a first terminal')
        result = metrics.finish(completed=True)
        result['failure_tags'] = sorted(tags)
        for _ in range(max(0, int(round(terminal_hold_seconds * 25)))):
            writer.write(last_image)
        verification = writer.finish()
        traces.save(0, path.with_suffix('.trace.npz'), metrics.rows[:metrics.count])
        np.savez_compressed(path.with_suffix('.poses.npz'), qpos=np.asarray(poses), qvel=np.asarray(velocities))
        mujoco.mj_saveModel(cpu_model, str(path.with_suffix('.model.mjb')))
        report = dict(identity=identity, case=case, result=result, video_path=str(path.resolve()),
                      video_sha256=sha256(path), verification=verification, frame_audit=audit,
                      first_terminal_step=step, first_terminal_pre_reset=True, physical_samples=step,
                      costs=costs.report(), terminal_hold_seconds=terminal_hold_seconds,
                      width=width, height=height, fps=25, model_geometry_width=case.get('width'),
                      camera=dict(distance=3., azimuth=45., elevation=-25., follows='robot_base_from_approach_side'))
        atomic_json(path.with_suffix('.json'), report)
        return report
    finally:
        if writer is not None and not writer.finished:
            writer.abort()
        if renderer is not None:
            renderer.close()
        if env is not None:
            env.close()
        del model
        release_host_memory()
