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
    p.add_argument('--gpu-uuid')
    p.add_argument('--memory-fraction', type=float)
    p.add_argument('--worlds', type=int, default=1400)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lr', type=float, default=3e-6)
    p.add_argument('--steps', type=int, default=24)
    p.add_argument('--stage-budget', type=int, default=5000)
    p.add_argument('--probe-every', type=int, default=100)
    p.add_argument('--smoke', action='store_true', help='one update and reload, no promotion')
    args = p.parse_args(argv)
    if args.output.exists() or not args.source.is_file():
        p.error('a new output directory and an existing source are required')
    if (args.worlds < 30 or args.worlds % 10 or min(args.steps, args.probe_every, args.stage_budget) < 1
            or args.seed < 0 or not 0 < args.lr <= .001):
        p.error('invalid budget, seed or learning rate')
    if (args.gpu_uuid is None) != (args.memory_fraction is None):
        p.error('pass both GPU UUID and memory fraction')
    if args.gpu_uuid is not None and (not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}', args.gpu_uuid)
                                      or not 0 < args.memory_fraction <= .9):
        p.error('invalid shared GPU settings')
    return args


def decision(report, descents, streak):
    if not report['eligible']:
        return 'rollback', 0
    # The higher course keeps checking the lower course on complete routes.
    sufficient = all(r['count'] >= 128 and 100*r['accepted'] >= 90*r['count'] for r in descents.values())
    streak = streak+1 if descents and sufficient else 0
    return ('promote' if streak >= 2 else 'continue'), streak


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
            env = stack.enter_context(closing(make_env(task, n, seed+i, device, evaluation=False)))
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
                  seconds=time.monotonic()-t0, **values, **gpu)
            if iteration in (1, stop) or iteration % 25 == 0:
                dest = args.output/f's{stage}_{iteration:05d}.pt'
                save(dest, dict(schema=SCHEMA, manifest=manifest, stage=stage, iteration=iteration,
                                seed=seed, quotas=sizes, smoke=args.smoke, **learner.state()))
    return dest


def run(args, device, gpu):
    import torch
    from src.tasks.unified.admission import admit
    from src.tasks.unified.joint import JointPPO, STD, quotas
    from src.tasks.velocity.v10.checkpoint import atomic_json, sha256, state_fingerprint
    root = args.output
    student, source = admit(args.source)
    atomic_json(root/'admission.json', source)
    event(root, phase='admission', eligible=source['eligible'], reasons=source['reasons'],
          source_sha256=source['sha256'], counts={k: v.get('accepted', v['passed'])
                                                 for k, v in source['student'].items()})
    if not source['eligible']:
        raise ValueError('old skills failed admission')
    blocks = (args.stage_budget+args.probe_every-1)//args.probe_every
    if args.seed <= source['eval_seed'] < args.seed + 10*blocks:
        raise ValueError('training and evaluation seeds overlap')
    torch.manual_seed(args.seed)
    learner = JointPPO(student.to(device), args.lr, args.seed)
    sources = [Path(__file__), *sorted(Path('src/tasks/unified').glob('*.py')),
               *sorted(Path('src/tasks/stairs').glob('*.py'))]
    manifest = dict(schema=SCHEMA, pid=os.getpid(), device=device, admission=gpu,
                    commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    source_sha={str(p): sha256(p) for p in sources}, anchor_sha256=source['sha256'],
                    args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    physics_hz=500, control_hz=50, eval_seed=source['eval_seed'], count=source['count'],
                    std=STD, action_clip=None, quotas=[quotas(args.worlds, s) for s in range(2)])
    atomic_json(root/'manifest.json', manifest)
    initial = copy.deepcopy(learner.state())
    last_good, attempt = None, 0
    for stage in (0, 1):
        streak = bad = 0
        best = None
        for start in range(0, args.stage_budget, args.probe_every):
            stop = 1 if args.smoke else min(start+args.probe_every, args.stage_budget)
            checkpoint = train_block(args, device, learner, stage, start, stop, attempt, manifest)
            attempt += 1
            gc.collect()
            if device != 'cpu':
                torch.cuda.empty_cache()
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if state_fingerprint(state['student']) != state_fingerprint(learner.student.state_dict()):
                raise RuntimeError('saved student does not match evaluated parameters')
            if args.smoke:
                learner.student.load_state_dict(state['student'])
                learner.critic.load_state_dict(state['critic'])
                learner.optimizer.load_state_dict(state['optimizer'])
                return 'smoke_reloaded'
            folder = root/('probe_'+checkpoint.stem)
            report, descents = verify(learner.student, source, stage, folder, device)
            action, streak = decision(report, descents, streak)
            event(root, phase=action, stage=stage, iteration=stop, streak=streak,
                  reasons=report['reasons'], checkpoint=checkpoint.name)
            if action == 'rollback':
                bad += 1
                if last_good is None:
                    learner.rollback(initial)
                else:
                    learner.rollback(torch.load(last_good, map_location='cpu', weights_only=True))
                if bad >= 3:
                    return 'stopped_old_skill_regression'
                continue
            last_good, bad = checkpoint, 0
            r = descents['down20' if stage else 'down15']
            rank = (r['accepted'], r['common_mean'], r['front_first'], -r['physical'])
            if best is None or rank > best:
                best = rank
                atomic_json(root/f'candidate_{stage}.json', dict(checkpoint=checkpoint.name,
                            sha256=sha256(checkpoint), probe=folder.name, rank=rank))
            if action == 'promote':
                break
        else:
            return f'stage_{stage}_budget_exhausted'
    return 'both_stages_passed'


def main():
    args = parse()
    args.output.mkdir(parents=True)
    with device_for(args) as (device, gpu):
        result = run(args, device, gpu)
        event(args.output, phase='done', result=result)


if __name__ == '__main__':
    main()
