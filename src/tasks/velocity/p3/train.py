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
    def __init__(self, batch, roles, generator, flat_count=DESCEND):
        self.batch = batch
        self.pools = [torch.where(roles == k)[0] for k in range(flat_count)]
        self.generator = generator

    def sample_per_task(self, n):
        pieces = [ids[torch.randint(len(ids), (n,), generator=self.generator)]
                  for ids in self.pools if len(ids)]
        if not pieces:
            raise RuntimeError('no flat samples for gait retention')
        return index_batch(self.batch, torch.cat(pieces))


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
            row['by_level'] = {}
            for n in table['levels'][mask].unique():
                selected = table['levels'] == n
                row['by_level'][str(int(n))] = dict(episodes=int(selected.sum()),
                                                     success=int(table['success'][selected].sum()))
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


def descent_gate(report, transfer, stage, *, final=False):
    """Require every stair length, including the hardest, to pass independently."""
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
    return dict(score=score, flat_min=strict, promotion_flat_min=promotion, descent_min=worst,
                gate='final' if final else 'promotion',
                strict_passed=strict >= floor and worst >= transfer['min_descent'],
                passed=flat >= floor and worst >= transfer['min_descent'])


@torch.no_grad()
def evaluate(env, model):
    """Score exactly the first deterministic episode per slot, even with async resets."""
    state = env.generator.get_state()
    env.generator.manual_seed(92461)
    env.probing = True
    reports = []
    try:
        obs = env.reset()
        pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        for _ in range(int(env.deadline.max())):
            obs, _, done, report = env.step(model(obs))
            first = pending[report['ids']]
            if first.any():
                reports.append({k: v[first] for k, v in report.items()})
            pending &= ~done
            if not pending.any():
                break
        if pending.any():
            raise RuntimeError('incomplete deterministic probe')
        if hasattr(env, 'summarize'):
            return dict(tasks=env.summarize(reports))
        result = summarize(reports)
        return dict(score=score(result), tasks=result)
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
    names = getattr(env, 'task_names', ROLES)
    counts = dict(zip(names, roles.bincount(minlength=len(names)).tolist()))
    stats = dict(reward_mean=float(rewards.mean()), samples=counts, tasks=getattr(env, 'summarize', summarize)(reports))
    return batch, FlatReplay(batch, roles, learner.rng, env.stair_start), stats


def update(env, learner):
    start = time.monotonic()
    batch, replay, stats = collect(env, learner)
    target = getattr(learner, 'anchor', learner.model.flat_target)
    losses = learner.update(batch, target, replay, 'P1')
    if not all(math.isfinite(v) for v in losses.values()):
        raise FloatingPointError('nonfinite PPO update')
    std = learner.model.std.detach()
    return dict(**stats, losses=losses, lr=learner.lr, std_mean=float(std.mean()),
                std_max=float(std.max()), seconds=time.monotonic()-start,
                peak_reserved_mib=torch.cuda.max_memory_reserved() // 2**20)


def train(args, profile=None):
    cfg = (profile.load_course if profile else load_course)(args.config)
    schema = profile.SCHEMA if profile else SCHEMA
    label = 'P4' if profile else 'P3'
    env_class = profile.P4Env if profile else MobilityEnv
    out = args.output_dir
    seed_all(args.seed)
    source = _load(args.checkpoint)
    warm = source['schema'] == SCHEMA
    transfer = cfg.get('transfer')
    refine = bool(profile and cfg.get('refine'))
    if refine:
        warm = source['schema'] == schema
        if not warm:
            raise ValueError('refinement requires an existing P4 checkpoint')
    if profile and not warm:
        raise ValueError('P4 requires a P3 parent')
    if source['schema'] != P2_SCHEMA and not warm:
        raise ValueError('expected a P2 or P3 training checkpoint')
    if transfer and not warm:
        raise ValueError('descent transfer requires an existing P3 gait')
    parent = source.get('progress', source)
    manifest = dict(schema=schema, curriculum=cfg, source=code_fingerprint(),
                    checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=sha256(args.checkpoint),
                    parent_stage=parent['stage'], parent_round=parent['round'],
                    parent_total=parent.get('total'), parent_schema=source['schema'],
                    seed=args.seed, num_envs=args.num_envs, lr=args.lr, keep_coef=args.keep_coef,
                    max_std=args.max_std, microbatch=args.microbatch, rollout=ROLLOUT)
    latest = out/'latest.pt'
    if args.resume:
        if json.loads((out/'manifest.json').read_text()) != manifest:
            raise ValueError(f'{label} resume manifest mismatch')
    else:
        if (out/'manifest.json').exists() or latest.exists():
            raise FileExistsError('use a new directory or --resume')
        atomic_json(out/'manifest.json', manifest)
    run_id = sha256(out/'manifest.json')
    if refine:
        model = profile.P4Model(None)
        model.load_state_dict(source['model'], strict=True)
        model.freeze_output = True
        model.set_phase('P1')
        model.cuda()
    elif profile:
        model = profile.P4Model(source['model']).cuda()
    else:
        model = P3Model(None if warm else source['model']).cuda()
    if warm and not profile:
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
            raise ValueError(f'wrong {label} checkpoint')
        model.load_state_dict(resume['model'])
        learner.load_state_dict(resume['learner'])
        progress = resume['progress']
    print(label, 'start', json.dumps(manifest, ensure_ascii=False), flush=True)
    while progress['stage'] < len(cfg['stages']):
        idx = progress['stage']
        stage = cfg['stages'][idx]
        name = stage['name']
        best = out/name/'best.pt'
        env = env_class(stage, cfg, args.num_envs, args.seed + idx)
        try:
            if resume is not None:
                restore_rng(resume['rng'])
                if resume['episodes'] is not None:
                    env.generator.set_state(resume['episodes'])
                    env.reset()
                resume = None

            def snapshot(next_stage=False):
                _save(latest, dict(schema=schema, run_id=run_id, progress=progress,
                                   model=model.state_dict(), learner=learner.state_dict(),
                                   rng=rng_state(), episodes=None if next_stage else env.generator.get_state()))

            def gate():
                number = progress['round']
                print(f'{label} {name} R{number} probe', flush=True)
                report = evaluate(env, model)
                if profile:
                    report.update(profile.assess(report, cfg, stage, final=idx == len(cfg['stages']) - 1))
                elif transfer:
                    report.update(descent_gate(report, transfer, stage,
                                               final=idx == len(cfg['stages']) - 1))
                metric = report['score']
                best_so_far = progress['best']
                passed = report.get('passed', False)
                regression = (refine and best_so_far is not None and
                              (report['ascent_min'] < best_so_far['ascent_min'] - .08
                               or report['promotion_flat_min'] < best_so_far['promotion_flat_min'] - .08))
                if not regression and (best_so_far is None or (passed, metric) > (best_so_far['passed'], best_so_far['score'])):
                    progress['best'] = dict(round=number, score=metric, passed=passed)
                    _save(best, dict(schema=schema, run_id=run_id, stage=name, round=number,
                                     score=metric, model=model.state_dict()))
                    if refine:
                        for key in ('ascent_min', 'promotion_flat_min'):
                            progress['best'][key] = report[key]
                elif (regression or metric < best_so_far['score'] - .08 or (best_so_far['passed'] and not passed)) and progress['rollbacks'] < 2:
                    model.load_state_dict(_load(best)['model'])
                    learner.reset_optimizer(learner.lr * .5)
                    progress['rollbacks'] += 1
                    report['rollback'] = dict(to=progress['best']['round'], lr=learner.lr)
                atomic_json(out/name/f'eval_{number:06d}.json', report)
                print(label, 'probe', name, number, json.dumps(report), flush=True)

            if progress['best'] is None:
                gate()
                snapshot()
            while progress['round'] < stage['rounds']:
                if transfer and progress['round'] >= stage['minimum'] and progress['best']['passed']:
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
            model.load_state_dict(_load(best)['model'])
            if transfer and not progress['best']['passed']:
                progress['blocked'] = name
                learner.reset_optimizer(learner.lr)
                snapshot()
                print(label, 'held at', name, 'stage budget exhausted, restored best', progress, flush=True)
                return
            learner.reset_optimizer(args.lr)
            progress.update(stage=idx+1, round=0, best=None, rollbacks=0)
            snapshot(next_stage=True)
        finally:
            env.close()
        del env
        gc.collect()
        torch.cuda.empty_cache()
    print(label, 'finished', progress['total'], flush=True)


def main(profile=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--config', type=Path, default=profile.DEFAULT if profile else DEFAULT)
    p.add_argument('--num-envs', type=int, default=4096)
    p.add_argument('--lr', type=float, default=1.5e-5)
    p.add_argument('--keep-coef', type=float, default=2.)
    p.add_argument('--max-std', type=float, default=.15)
    p.add_argument('--microbatch', type=int, default=2048)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.num_envs < 64 or not math.isfinite(args.lr) or args.lr <= 0:
        p.error('need at least 64 environments and positive finite lr')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/'train.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with gpu_execution_lock():
            from scripts.run_main_with_watchdog import install_capture_guard
            install_capture_guard()
            train(args, profile)


if __name__ == '__main__':
    main()
