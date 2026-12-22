"""P3 long run. Resume at episode boundaries, with a separate best per stage."""
import argparse
import copy
import fcntl
import gc
import json
import math
from pathlib import Path
import time

import torch

from ..v10.checkpoint import atomic_json, restore_rng, rng_state, sha256
from ..v10.gpu_lock import gpu_execution_lock
from ..v10.identity import code_fingerprint
from ..v10.p2_train import SCHEMA as P2_SCHEMA, _load, _save
from ..v10.ppo import PPOLearner, gae
from ..v10.replay import index_batch
from ..v10.runtime import allocate_rollout, seed_all, store_rollout_frame
from ..v10.spec import ROLLOUT
from .course import DEFAULT, DESCEND, ROLES, load_course
from .env import MobilityEnv
from .model import P3Model, SCHEMA


class FlatReplay:
    """Anchor only the free-space gait. Never imitate blind steps on a flight."""
    def __init__(self, batch, roles, generator):
        self.batch = batch
        self.pools = [torch.where(roles == k)[0] for k in range(DESCEND)]
        self.generator = generator

    def sample_per_task(self, n):
        pieces = [ids[torch.randint(len(ids), (n,), generator=self.generator)]
                  for ids in self.pools if len(ids)]
        if not pieces:
            raise RuntimeError('no flat samples for gait retention')
        return index_batch(self.batch, torch.cat(pieces))


def flight_metrics(table, mask):
    row = {key: int(table[key][mask].sum()) for key in
           ('physical', 'timeout', 'stalled', 'body', 'nonfoot', 'bounds', 'fell',
            'front_contact', 'rear_contact', 'rear_nonfoot')}
    depth = table['base_depth'][mask & ~table['success']]
    bins, counts = depth.unique(return_counts=True)
    row['failure_depth'] = {str(int(k)): int(v) for k, v in zip(bins, counts)}
    frames, backward, downward, under = table['flight_stats'][mask].sum(0).tolist()
    row['flight_frames'] = int(frames)
    if frames:
        row.update(backward_mps=backward/frames, downward_mps=downward/frames,
                   under_supported=under/frames)
    return row


def quality_metrics(table, mask):
    row = dict(completed=int(table['completed'][mask].sum()),
               completion_rate=float(table['completed'][mask].float().mean()),
               quality_success_rate=float(table['success'][mask].float().mean()),
               steps_mean=table['steps'][mask].float().mean(0).tolist())
    for key in ('penetration', 'unsafe', 'nonfoot', 'body', 'bounds', 'timeout', 'physical'):
        row[key] = int(table[key][mask].sum())
    if 'unsafe_flags' in table:
        names = ('roll', 'pitch', 'clearance', 'no_support', 'overspeed')
        row['unsafe_counts'] = dict(zip(names, table['unsafe_flags'][mask].sum(0).tolist()))
        row['four_down'] = float(table['four_ticks'][mask].sum()/table['zone_ticks'][mask].sum().clamp_min(1))
        row['distance_m'] = table['same_distance'][mask].mean(0).tolist()
        row['lift_mean'] = table['lifts'][mask].mean(0).tolist()
        row['lift_height_m'] = (table['lift_sum'][mask].sum(0)/table['lifts'][mask].sum(0).clamp_min(1)).tolist()
    active = mask & (table['frames'] > 0)
    if active.any():
        for key in ('under', 'speed', 'slip'):
            row[key] = float(table[key][active].mean())
    return row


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
        for field in ('success', 'timeout', 'physical'):
            row[field] = int(table[field][mask].sum())
        for field in ('rmse', 'yaw_rmse', 'duration', 'drift'):
            row[field] = float(table[field][mask].float().mean())
        if idx != DESCEND and 'promotion_success' in table:
            row['promotion_success'] = int(table['promotion_success'][mask].sum())
        if idx == DESCEND:
            for key in ('front_contact', 'stalled'):
                if key in table:
                    row[key] = int(table[key][mask].sum())
            row['progress'] = float((table['steps_down'][mask] / table['levels'][mask]).mean())
            if 'completed' in table:
                row.update(quality_metrics(table, mask))
            row['by_level'] = {}
            for n in table['levels'][mask].unique():
                selected = mask & (table['levels'] == n)
                row['by_level'][str(int(n))] = dict(episodes=int(selected.sum()),
                                                     success=int(table['success'][selected].sum()))
                if 'completed' in table:
                    row['by_level'][str(int(n))].update(quality_metrics(table, selected))
                if 'flight_stats' in table:
                    row['by_level'][str(int(n))].update(flight_metrics(table, selected))
        result[name] = row
    return result


def score(report):
    # Macro average keeps rotations and diagonals visible even in the final stage.
    flat = []
    for name in ROLES[:-1]:
        r = report[name]
        flat.append(.8 * r['success'] / r['episodes'] +
                    .2 * math.exp(-4*r['rmse'] - 2*r['yaw_rmse']))
    result = sum(flat) / len(flat)
    if 'descend' in report:
        r = report['descend']
        descent = .8 * r['success'] / r['episodes'] + .2 * r['progress']
        result = .35 * result + .65 * descent
    return result


def quality_gate(report, transfer, stage, final):
    # No credit for mere arrival. Each length and delay cohort must pass.
    cohorts = ([report['by_delay'][key] for key in ('nominal', 'delayed')]
               if stage['delay_ms'] else [report['tasks']])
    thresholds = transfer['final_levels' if final else 'quality_levels']
    floor = transfer['min_delayed_flat' if stage['delay_ms'] else 'min_flat']
    strict, promotion, rates = [], [], []
    cleared = True
    for tasks in cohorts:
        for role in ROLES[:-1]:
            row = tasks.get(role, {})
            n = row.get('episodes', 0)
            strict.append(row['success']/n if n else 0.)
            promotion.append(row['promotion_success']/n if n else 0.)
        groups = tasks.get('descend', {}).get('by_level', {})
        for length, threshold in zip(stage['levels'], thresholds, strict=True):
            row = groups.get(str(length), {})
            rate = row['success']/row['episodes'] if row.get('episodes') else 0.
            cleared &= rate >= threshold and row.get('penetration', 0) == 0
            rates.append(rate)
    flat = min(strict if final else promotion)
    return dict(score=sum(rates)/len(rates), descent_min=min(rates),
                flat_min=min(strict), promotion_flat_min=min(promotion),
                gate='final' if final else 'promotion',
                strict_passed=cleared and min(strict) >= floor,
                passed=cleared and flat >= floor)


def descent_gate(report, transfer, stage, *, final=False):
    """Require every stair length, including the hardest, to pass independently."""
    if 'quality_levels' in transfer:
        return quality_gate(report, transfer, stage, final)
    tasks = report['tasks']
    flight = tasks['descend']
    rows = [tasks[k] for k in ROLES[:-1]]
    strict = min(r['success'] / r['episodes'] for r in rows)
    promotion = min(r.get('promotion_success', r['success']) / r['episodes'] for r in rows)
    flat = strict if final else promotion
    groups = flight['by_level']
    worst = min(groups[str(n)]['success'] / groups[str(n)]['episodes'] for n in stage['levels'])
    floor = transfer['min_delayed_flat' if stage['delay_ms'] else 'min_flat']
    # No progress credit for a rear-only landing. Stalling cannot replace
    # a failed descent just because the physical failure counter went down.
    score = (.60 * worst + .20 * flight['success']/flight['episodes']
             + .10 * flight['progress'] + .10 * flat
             - .15 * flight['stalled']/flight['episodes'])
    cleared = worst >= transfer['min_descent']
    if 'min_five' in transfer:
        five = groups['5']
        cleared = cleared and five['success'] / five['episodes'] >= transfer['min_five']
    return dict(score=score, flat_min=strict, promotion_flat_min=promotion, descent_min=worst,
                gate='final' if final else 'promotion',
                strict_passed=strict >= floor and cleared,
                passed=flat >= floor and cleared)


def save_replay(path, reports, slots, commands, frames):
    """One quality pass per length, or a clearly flagged diagnostic if none passed."""
    rows = {k: torch.cat([r[k] for r in reports]).cpu() for k in reports[0]}
    clips = {}
    for n in (5, 10, 20):
        ids = (rows['levels'] == n).nonzero().flatten().tolist()
        if not ids:
            continue
        i = max(ids, key=lambda j: (bool(rows['success'][j]), int(rows['steps'][j].min()),
                                    bool(rows['completed'][j]), -float(rows['under'][j])))
        slot = int(rows['ids'][i])
        index = int((slots == slot).nonzero().item())
        end = int(rows['duration'][i])
        clips[n] = dict(slot=slot, command=commands[index].cpu(),
                        trajectory=torch.stack([frame[index] for frame in frames[:end]]).cpu(),
                        report={k: v[i].tolist() for k, v in rows.items()})
    _save(path, clips)


@torch.no_grad()
def evaluate(env, model, *, replay=None):
    """Score exactly the first deterministic episode per slot, even with async resets."""
    state = env.generator.get_state()
    env.generator.manual_seed(92461)
    env.probing = True
    reports = []
    try:
        obs = env.reset()
        if replay is not None:
            slots = (env.role == DESCEND).nonzero().flatten()
            commands = env.command[slots].clone()
            frames = []
        pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        for _ in range(int(env.deadline.max())):
            if replay is not None:
                # Pre-step only. Never splice an automatically reset pose into a clip.
                frames.append(torch.cat((env.sim.data.qpos[slots], env.gait.count[slots]), 1))
            obs, _, done, report = env.step(model(obs))
            first = pending[report['ids']]
            if first.any():
                reports.append({k: v[first] for k, v in report.items()})
            pending &= ~done
            if not pending.any():
                break
        if pending.any():
            raise RuntimeError('incomplete P3 probe')
        if replay is not None:
            save_replay(replay, reports, slots, commands, frames)
        result = summarize(reports)
        report = dict(score=score(result), tasks=result)
        if 'delayed' in reports[0]:
            report['by_delay'] = {}
            for value, label in ((False, 'nominal'), (True, 'delayed')):
                subset = [{k: v[r['delayed'] == value] for k, v in r.items()} for r in reports]
                report['by_delay'][label] = summarize(subset)
        return report
    finally:
        env.probing = False
        env.generator.set_state(state)
        env.reset()


@torch.no_grad()
def collect(env, learner):
    n = env.num_envs
    batch = None
    roles, reports, rewards, values, dones = [], [], [], [], []
    obs = env.observe()
    for i in range(ROLLOUT):
        dist = learner.action_distribution(obs)
        actions = dist.sample()
        values.append(learner.model.evaluate(obs).flatten())
        roles.append(env.role.clone())
        row = dict(obs=obs, actions=actions, log_prob=dist.log_prob(actions).sum(-1))
        if batch is None:
            batch = allocate_rollout(row, n * ROLLOUT)
        store_rollout_frame(batch, row, i*n, n)
        obs, reward, done, report = env.step(actions)
        rewards.append(reward)
        dones.append(done)
        if len(report['ids']):
            reports.append(report)
    rewards, values = torch.stack(rewards), torch.stack(values)
    adv, returns = gae(rewards, values, torch.stack(dones), learner.model.evaluate(obs).flatten())
    batch.update(values=values.flatten().cpu(), advantages=adv.flatten().cpu(),
                 returns=returns.flatten().cpu())
    roles = torch.cat(roles).cpu()
    counts = dict(zip(ROLES, roles.bincount(minlength=len(ROLES)).tolist()))
    stats = dict(reward_mean=float(rewards.mean()), samples=counts, tasks=summarize(reports))
    return batch, FlatReplay(batch, roles, learner.rng), stats


def update(env, learner):
    start = time.monotonic()
    batch, replay, stats = collect(env, learner)
    target = getattr(learner, 'anchor', learner.model.flat_target)
    losses = learner.update(batch, target, replay, 'P1')
    if not all(math.isfinite(v) for v in losses.values()):
        raise FloatingPointError('nonfinite P3 update')
    std = learner.model.std.detach()
    return dict(**stats, losses=losses, lr=learner.lr, std_mean=float(std.mean()),
                std_max=float(std.max()), seconds=time.monotonic()-start,
                peak_reserved_mib=torch.cuda.max_memory_reserved() // 2**20)


def reverse_guard(report, progress):
    groups = report.get('by_delay', {'all': report['tasks']})
    ok = all('reverse' in tasks and tasks['reverse']['episodes'] > 0 and
             tasks['reverse']['success']/tasks['reverse']['episodes'] >= .95 and
             tasks['reverse']['rmse'] <= .08 for tasks in groups.values())
    progress['bad_reverse'] = 0 if ok else progress.get('bad_reverse', 0) + 1
    report['reverse_ok'] = ok
    if not ok:
        report.update(passed=False, strict_passed=False)
    return ok


def train(args):
    cfg = load_course(args.config)
    out = args.output_dir
    seed_all(args.seed)
    source = _load(args.checkpoint)
    warm = source['schema'] == SCHEMA
    transfer = cfg.get('transfer')
    quality = 'height_reward' in cfg
    if source['schema'] != P2_SCHEMA and not warm:
        raise ValueError('expected a P2 or P3 training checkpoint')
    if transfer and not warm:
        raise ValueError('descent transfer requires an existing P3 gait')
    parent = source.get('progress', source)
    manifest = dict(schema=SCHEMA, curriculum=cfg, source=code_fingerprint(),
                    checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=sha256(args.checkpoint),
                    parent_stage=parent['stage'], parent_round=parent['round'],
                    parent_total=parent.get('total'), parent_schema=source['schema'],
                    seed=args.seed, num_envs=args.num_envs, lr=args.lr, keep_coef=args.keep_coef,
                    max_std=args.max_std, microbatch=args.microbatch, rollout=ROLLOUT)
    probe = getattr(args, 'h040_probe', False)
    if probe:
        if not cfg.get('active_gait') or cfg['stages'][0]['name'] != 'H040':
            raise ValueError('expected H040 gait course')
        manifest['probe_limit'] = 100
    latest = out/'latest.pt'
    if args.resume:
        if json.loads((out/'manifest.json').read_text()) != manifest:
            raise ValueError('P3 resume manifest mismatch')
    else:
        if (out/'manifest.json').exists() or latest.exists():
            raise FileExistsError('use a new directory or --resume')
        atomic_json(out/'manifest.json', manifest)
    run_id = sha256(out/'manifest.json')
    model = P3Model(None if warm else source['model']).cuda()
    if warm:
        model.load_state_dict(source['model'], strict=True)
    model.constrain_std(args.max_std)
    learner = PPOLearner(model, args.seed, lr=args.lr, entropy_coef=0, keep_coef=args.keep_coef,
                         max_std=args.max_std, microbatch=args.microbatch)
    if warm:
        learner.anchor = copy.deepcopy(model).eval().requires_grad_(False)
    progress = dict(stage=0, round=0, total=0, best=None, rollbacks=0)
    resume = None
    if args.resume:
        resume = _load(latest)
        if resume['run_id'] != run_id:
            raise ValueError('wrong P3 checkpoint')
        model.load_state_dict(resume['model'])
        learner.load_state_dict(resume['learner'])
        progress = resume['progress']
    print('P3 start', json.dumps(manifest, ensure_ascii=False), flush=True)
    while progress['stage'] < len(cfg['stages']):
        idx = progress['stage']
        stage = cfg['stages'][idx]
        name = stage['name']
        best = out/name/'best.pt'
        # Ungated checkpoints can support diagnostics/recovery, never promotion.
        candidate = out/name/'candidate.pt' if quality else best
        env = MobilityEnv(stage, cfg, args.num_envs, args.seed + idx)
        try:
            if resume is not None:
                restore_rng(resume['rng'])
                if resume['episodes'] is not None:
                    env.generator.set_state(resume['episodes'])
                    env.reset()
                resume = None

            def snapshot(next_stage=False):
                _save(latest, dict(schema=SCHEMA, run_id=run_id, progress=progress,
                                   model=model.state_dict(), learner=learner.state_dict(),
                                   rng=rng_state(), episodes=None if next_stage else env.generator.get_state()))

            def gate():
                number = progress['round']
                print(f'P3 {name} R{number} probe', flush=True)
                replay = None
                if quality and idx == 0:
                    import mujoco
                    replay = out/name/f'replay_{number:06d}.pt'
                    replay.parent.mkdir(parents=True, exist_ok=True)
                    if not (replay.parent/'scene.mjb').exists():
                        mujoco.mj_saveModel(env.sim.mj_model, str(replay.parent/'scene.mjb'))
                report = evaluate(env, model, replay=replay) if replay else evaluate(env, model)
                if transfer:
                    report.update(descent_gate(report, transfer, stage,
                                               final=idx == len(cfg['stages']) - 1))
                if quality and idx == 0:
                    _save(out/name/f'review_{number:06d}.pt', dict(schema=SCHEMA, run_id=run_id,
                          stage=name, round=number, model=model.state_dict()))
                metric = report['score']
                best_so_far = progress['best']
                healthy = not cfg.get('active_gait') or reverse_guard(report, progress)
                if best_so_far is None and not healthy:
                    raise RuntimeError('unsafe initial reverse baseline')
                passed = report.get('passed', False)
                if quality:
                    progress['consecutive'] = progress.get('consecutive', 0) + 1 if passed else 0
                if not healthy:
                    if progress['bad_reverse'] >= 2:
                        restore = best if best_so_far['passed'] else candidate
                        model.load_state_dict(_load(restore)['model'])
                        learner.reset_optimizer(learner.lr * .5)
                        progress['bad_reverse'] = 0
                        progress['reverse_rollbacks'] = progress.get('reverse_rollbacks', 0) + 1
                        report['rollback'] = dict(reason='reverse', to=best_so_far['round'], lr=learner.lr)
                elif best_so_far is None or (passed, metric) > (best_so_far['passed'], best_so_far['score']):
                    progress['best'] = dict(round=number, score=metric, passed=passed)
                    _save(best if passed else candidate, dict(schema=SCHEMA, run_id=run_id, stage=name, round=number,
                                     score=metric, model=model.state_dict()))
                elif (metric < best_so_far['score'] - .08 or (best_so_far['passed'] and not passed)) and progress['rollbacks'] < 2:
                    restore = best if best_so_far['passed'] else candidate
                    model.load_state_dict(_load(restore)['model'])
                    learner.reset_optimizer(learner.lr * .5)
                    progress['rollbacks'] += 1
                    report['rollback'] = dict(to=progress['best']['round'], lr=learner.lr)
                atomic_json(out/name/f'eval_{number:06d}.json', report)
                print('P3 probe', name, number, json.dumps(report), flush=True)

            def promoted():
                return progress['best']['passed'] and (not quality or progress['consecutive'] >= 2)

            if progress['best'] is None:
                gate()
                snapshot()
            while progress['round'] < (100 if probe else stage['rounds']):
                if not probe and transfer and progress['round'] >= stage['minimum'] and promoted():
                    break
                row = update(env, learner)
                progress['round'] += 1
                progress['total'] += 1
                number = progress['round']
                row.update(stage=name, round=number, total=progress['total'])
                atomic_json(out/'updates'/f"{progress['total']:06d}.json", row)
                print(json.dumps(row), flush=True)
                if number % cfg['eval_interval'] == 0 or number == stage['rounds']:
                    gate()
                snapshot()
            if probe:
                print('H040 probe complete', progress, flush=True)
                return
            restore = best if progress['best']['passed'] else candidate
            model.load_state_dict(_load(restore)['model'])
            if transfer and not promoted():
                progress['blocked'] = name
                learner.reset_optimizer(learner.lr)
                snapshot()
                print('P3 held at', name, 'stage budget exhausted, restored', restore.name, progress, flush=True)
                return
            learner.reset_optimizer(args.lr)
            progress.pop('consecutive', None)
            progress.update(stage=idx+1, round=0, best=None, rollbacks=0)
            snapshot(next_stage=True)
        finally:
            env.close()
        del env
        gc.collect()
        torch.cuda.empty_cache()
    print('P3 finished', progress['total'], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--config', type=Path, default=DEFAULT)
    p.add_argument('--num-envs', type=int, default=4096)
    p.add_argument('--lr', type=float, default=1.5e-5)
    p.add_argument('--keep-coef', type=float, default=2.)
    p.add_argument('--max-std', type=float, default=.15)
    p.add_argument('--microbatch', type=int, default=2048)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--h040-probe', action='store_true')
    args = p.parse_args()
    if args.num_envs < 64 or not math.isfinite(args.lr) or args.lr <= 0:
        p.error('need at least 64 environments and positive finite lr')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/'train.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with gpu_execution_lock():
            from scripts.run_main_with_watchdog import install_capture_guard
            install_capture_guard()
            train(args)


if __name__ == '__main__':
    main()
