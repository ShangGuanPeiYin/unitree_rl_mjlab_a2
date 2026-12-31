"""Bounded, single-student PPO for omni motion and both stair directions."""
import argparse
import copy
import gc
import os
from pathlib import Path
import re
import subprocess
import time
from contextlib import ExitStack, closing

from scripts.train_unified import TASKS as OLD_TASKS, device_for, event, save

SCHEMA = 'a2-unified-joint-1'


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--source', required=True, type=Path, help='verified distillation checkpoint')
    init = p.add_mutually_exclusive_group()
    init.add_argument('--warm-start', type=Path, help='verified R5000 trainable actor only')
    init.add_argument('--resume', type=Path, help='complete post-probe training boundary')
    p.add_argument('--reward-profile', choices=tuple(x + y for x in 'ABCD' for y in ('', '+pitch')),
                   default='A')
    p.add_argument('--screen', action='store_true', help='fixed budget on 15 cm, never promote')
    p.add_argument('--gpu-uuid')
    p.add_argument('--memory-fraction', type=float)
    p.add_argument('--worlds', type=int, default=1400)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lr', type=float, default=3e-6)
    p.add_argument('--steps', type=int, default=24)
    p.add_argument('--stage-budget', type=int, help='cumulative low-stage rounds, including resumed rounds')
    p.add_argument('--high-stage-budget', type=int, help='20 cm rounds, defaults to --stage-budget')
    p.add_argument('--probe-every', type=int, default=100)
    p.add_argument('--smoke', action='store_true', help='one update and reload, no promotion')
    args = p.parse_args(argv)
    if args.stage_budget is None:
        args.stage_budget = 300 if args.screen else 5000
    if args.high_stage_budget is None:
        args.high_stage_budget = args.stage_budget
    if args.resume and args.smoke:
        p.error('a probe boundary cannot be resumed for a smoke test')
    if any(path and not path.is_file() for path in (args.warm_start, args.resume)):
        p.error('missing joint checkpoint')
    if args.output.exists() or not args.source.is_file():
        p.error('a new output directory and an existing source are required')
    if (args.worlds < 30 or args.worlds % 10 or min(args.steps, args.probe_every, args.stage_budget) < 1
            or not 1 <= args.high_stage_budget <= 5000 or args.stage_budget > 5000
            or args.seed < 0 or not 0 < args.lr <= .001):
        p.error('invalid budget, seed or learning rate')
    if (args.gpu_uuid is None) != (args.memory_fraction is None):
        p.error('pass both GPU UUID and memory fraction')
    if args.gpu_uuid is not None and (not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}', args.gpu_uuid)
                                      or not 0 < args.memory_fraction <= .9):
        p.error('invalid shared GPU settings')
    return args


def decision(report, descents, streak):
    from src.tasks.unified.joint_checkpoint import decision as assess
    return assess(report, descents, streak)


def verify(policy, source, stage, folder, device):
    from src.tasks.unified.evaluate import FLAT_SKILLS, evaluate, retention
    from src.tasks.velocity.v10.checkpoint import atomic_json
    old, descents = {}, {}
    root = folder.parent
    tasks = (*OLD_TASKS, 'down15') + (('down20',) if stage else ())
    for task in tasks:
        event(root, phase='probe_start', probe=folder.name, task=task)
        result = evaluate(task, policy, student=True, count=source['count'], seed=source['eval_seed'],
                          device=device, output=folder/task)
        if set(result) != (set(FLAT_SKILLS) if task == 'flat' else {task}):
            raise RuntimeError(f'missing probe results for {task}')
        (old if task in OLD_TASKS else descents).update(result)
        event(root, phase='probe_task', probe=folder.name, task=task,
              progress={k: result[task][k] for k in ('rear_first', 'front_first', 'timely', 'common_1',
                                                        'common_3', 'timeout') if task.startswith('down')},
              passed={k: r.get('accepted', r['passed']) for k, r in result.items()},
              physical={k: r['physical'] for k, r in result.items()})
        gc.collect()
    report = retention(source['baseline'], old, source['count'])
    report.update(student=old, descents=descents, source_sha256=source['sha256'])
    atomic_json(folder/'retention.json', report)
    return report, descents


def train_block(args, device, learner, stage, start, stop, attempt, manifest):
    import torch
    from src.tasks.unified.env import make_env
    from src.tasks.unified.joint import quotas
    from src.tasks.velocity.v10.gpu_resources import sample_gpu
    sizes = quotas(args.worlds, stage)
    seed = args.seed + attempt*5
    with ExitStack() as stack:
        envs = {}
        for i, (task, n) in enumerate(sizes.items()):
            env = stack.enter_context(closing(make_env(
                task, n, seed+i, device, evaluation=False, reward_profile=args.reward_profile)))
            envs[task] = env
            x = env.robot.data.root_link_pos_w[:, 0]
            near = None if task == 'flat' else int((x.abs() < 1.01).sum())
            if task.startswith('down'):
                near = int((x < env.route.length+1.01).sum())
            event(args.output, phase='ready', task=task, worlds=n, near=near, seed=seed+i)
        for iteration in range(start+1, stop+1):
            t0 = time.monotonic()
            batches, stats = [], {}
            for task, env in envs.items():
                batch, stats[task] = learner.collect(env, task, args.steps)
                batches.append(batch)
            values = learner.update(batches)
            del batches, batch
            for task, metrics in values.pop('tasks').items():
                stats[task].update(metrics)
            gpu = {}
            if device != 'cpu' and (iteration == start+1 or iteration % 25 == 0):
                gpu = sample_gpu(manifest['admission'])
                gpu['torch_peak_mib'] = torch.cuda.max_memory_allocated()/2**20
            event(args.output, phase='ppo', stage=stage, iteration=iteration, tasks=stats,
                  profile=args.reward_profile, steps=args.worlds*args.steps, block=attempt,
                  seconds=time.monotonic()-t0, **values, **gpu)
            if iteration in (1, stop) or iteration % 25 == 0:
                dest = args.output/f's{stage}_{iteration:05d}.pt'
                save(dest, dict(schema=SCHEMA, manifest=manifest, stage=stage, iteration=iteration,
                                seed=seed, quotas=sizes, smoke=args.smoke, **learner.state()))
    return dest


def initial_probe(args, learner, source, manifest, device):
    from src.tasks.velocity.v10.checkpoint import state_fingerprint
    folder = args.output / 'probe_s0_00000'
    report, descents = verify(learner.student, source, 0, folder, device)
    rows = {**report['student'], **descents}
    actor = state_fingerprint(learner.student.state_dict())
    differences = {}
    if manifest['warm']:
        for k, expected in manifest['warm']['groups'].items():
            row = rows[k]
            if row['initial_sha256'] != expected['initial_sha256'] or row['policy_sha256'] != actor:
                raise ValueError(f'unpaired initial probe: {k}')
            for name, value in expected.items():
                if row[name] != value:
                    differences[f'{k}.{name}'] = [value, row[name]]
    event(args.output, phase='initial_probe', eligible=report['eligible'], reasons=report['reasons'],
          policy_sha256=actor, archived_differences=differences)
    if not report['eligible']:
        raise ValueError('zero-step policy failed old-skill retention')


def run(args, device, gpu):
    from dataclasses import asdict

    import torch
    from src.tasks.unified.admission import admit
    from src.tasks.unified.descent_rewards import REWARD_TERMS
    from src.tasks.unified.joint import JointPPO, STD, quotas
    from src.tasks.unified.joint_checkpoint import Progress, boundary, resume, sufficient, warm_start
    from src.tasks.velocity.v10.checkpoint import atomic_json, sha256, state_fingerprint
    root = args.output
    student, source = admit(args.source)
    atomic_json(root/'admission.json', source)
    event(root, phase='admission', eligible=source['eligible'], reasons=source['reasons'],
          source_sha256=source['sha256'], counts={k: v.get('accepted', v['passed'])
                                                 for k, v in source['student'].items()})
    if not source['eligible']:
        raise ValueError('old skills failed admission')
    budgets = (args.stage_budget, args.high_stage_budget)
    torch.manual_seed(args.seed)
    # Instantiate the frozen anchor BEFORE loading a different trainable actor.
    learner = JointPPO(student.to(device), args.lr, args.seed)
    sources = [Path('scripts/train_joint.py'), Path('scripts/train_unified.py'),
               Path('src/tasks/velocity/v10/ppo.py'), *sorted(Path('src/tasks/unified').glob('*.py')),
               *sorted(Path('src/tasks/stairs').glob('*.py'))]
    manifest = dict(schema=SCHEMA, pid=os.getpid(), device=device, admission=gpu,
                    commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    source_sha={str(p): sha256(p) for p in sources}, anchor_sha256=source['sha256'],
                    anchor_actor=state_fingerprint(learner.anchor.state_dict()),
                    source_report=source['source_report'], warm=None,
                    args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    physics_hz=500, control_hz=50, eval_seed=source['eval_seed'], count=source['count'],
                    std=STD, action_clip=None, reward_terms=list(REWARD_TERMS),
                    quotas=[quotas(args.worlds, s) for s in range(2)])
    if args.resume:
        progress, last_good, last_low = resume(learner, args.resume, manifest)
    else:
        progress = Progress()
        if args.warm_start:
            manifest['warm'] = warm_start(learner, args.warm_start, source)
        last_good = copy.deepcopy(learner.state())
        last_low = None

    # Handle partial last blocks without accidentally reusing the evaluation seed on resume.
    blocks = sum((budgets[s]-progress.used[s]+args.probe_every-1)//args.probe_every
                 for s in range(progress.stage, 1 if args.screen else 2))
    if args.seed <= source['eval_seed'] < args.seed + 5*(progress.attempt + blocks):
        raise ValueError('training and evaluation seeds overlap')
    manifest.update(initial_progress=asdict(progress), initial_lr=learner.optimizer.param_groups[0]['lr'],
                    initial_keep=learner.keep, initial_actor=state_fingerprint(learner.student.state_dict()))
    atomic_json(root/'manifest.json', manifest)
    event(root, phase='initial_state', profile=args.reward_profile, screen=args.screen,
          actor=manifest['initial_actor'], anchor=manifest['anchor_actor'], progress=asdict(progress),
          lr=manifest['initial_lr'], keep=learner.keep)
    if not args.smoke and not args.resume:
        initial_probe(args, learner, source, manifest, device)
        save(root/'resume.pt', boundary(learner, manifest, progress, last_good, last_low))

    qualified = None
    while progress.stage < 2:
        stage = progress.stage
        start = progress.used[stage]
        if start >= budgets[stage]:
            return 'screen_complete' if args.screen else f'stage_{stage}_budget_exhausted'
        stop = 1 if args.smoke else min(start+args.probe_every, budgets[stage])
        checkpoint = train_block(args, device, learner, stage, start, stop, progress.attempt, manifest)
        progress.attempt += 1
        progress.used[stage] = stop
        gc.collect()
        if device != 'cpu':
            torch.cuda.empty_cache()
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state_fingerprint(state['student']) != state_fingerprint(learner.student.state_dict()):
            raise RuntimeError('saved student does not match evaluated parameters')
        if args.smoke:
            learner.restore(state)
            return 'smoke_reloaded'
        folder = root/('probe_'+checkpoint.stem)
        report, descents = verify(learner.student, source, stage, folder, device)
        action = progress.action(report['eligible'], descents, args.screen)
        row = descents['down20' if stage else 'down15']
        evidence = dict(checkpoint=checkpoint.name, sha256=sha256(checkpoint), probe=folder.name,
                        accepted=row['accepted'], count=row['count'], stage=stage, iteration=stop)
        stopped = None
        if action == 'rollback':
            learner.rollback(last_good)
            if progress.bad >= 3:
                stopped = 'stopped_old_skill_regression'
        elif action == 'rollback_low':
            learner.rollback(last_low, old_regression=False)
            last_good = last_low
            if progress.low_rollbacks >= 3:
                stopped = 'stopped_low_stage_regression'
        else:
            last_good = state
            if sufficient(descents['down15']):
                last_low = state
            rank = tuple(row[k] for k in ('accepted', 'common_3', 'common_1', 'front_first', 'timely'))
            if any(rank) and rank > progress.best_rank:
                progress.best_rank = rank
                atomic_json(root/f'diagnostic_{stage}.json', dict(**evidence, rank=rank))
            if not args.screen:
                progress.record_progress(row)
                if progress.stale >= 5:
                    stopped = 'stopped_no_progress'

        event(root, phase=action, stage=stage, iteration=stop, streak=progress.streak,
              reasons=report['reasons'], checkpoint=checkpoint.name, used=progress.used,
              lr=learner.optimizer.param_groups[0]['lr'], keep=learner.keep, stale=progress.stale,
              bad=progress.bad, low_rollbacks=progress.low_rollbacks, failures=row['reasons'])
        if action in ('promote', 'qualified'):
            qualified = evidence, state
        if qualified is not None:
            # Refresh the promotion boundary even when the final screen probe regresses.
            # The selected iteration is distinct from the number of rounds charged.
            record, selected = qualified
            promoted = copy.deepcopy(progress)
            promoted.advance()
            ready = root/f'qualified_{stage}.pt'
            save(ready, boundary(learner, manifest, promoted, selected, selected, promote=True))
            atomic_json(root/f'qualified_{stage}.json',
                        dict(**record, boundary=ready.name, boundary_sha256=sha256(ready),
                             used=promoted.used, attempt=promoted.attempt))
            if action == 'promote':
                progress = promoted
                qualified = None
        save(root/'resume.pt', boundary(learner, manifest, progress, last_good, last_low, stopped))
        if stopped:
            return stopped
    return 'both_stages_passed'


def main():
    args = parse()
    args.output.mkdir(parents=True)
    with device_for(args) as (device, gpu):
        result = run(args, device, gpu)
        event(args.output, phase='done', result=result)


if __name__ == '__main__':
    main()
