"""Distil and verify one old-skill A2 policy. Never starts descent training."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
from contextlib import contextmanager

from scripts.train_stairs import shared_memory_gate

SCHEMA = 'a2-unified-old-skills-1'
TASKS = ('flat', 'up15', 'up20')


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new run directory')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eval-seed', type=int, default=96187)
    parser.add_argument('--count', type=int, default=128, help='per held-out skill')
    parser.add_argument('--worlds', type=int, default=16, help='per skill or teacher candidate')
    parser.add_argument('--bc-updates', type=int, default=1200)
    parser.add_argument('--dagger-rounds', type=int, default=3)
    parser.add_argument('--dagger-steps', type=int, default=640)
    parser.add_argument('--final-ascent-steps', type=int, default=2000)
    parser.add_argument('--dagger-updates', type=int, default=400)
    parser.add_argument('--batch-unit', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--gpu-uuid')
    parser.add_argument('--memory-fraction', type=float)
    for task in TASKS:
        parser.add_argument(f'--{task}-demo', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--smoke', action='store_true')
    group.add_argument('--bc-only', action='store_true')
    group.add_argument('--from-bc', type=Path, help='continue from completed BC with the same demos')
    group.add_argument('--evaluate-only', type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('output must be a new directory')
    if not (0 < args.lr < 1 and min(args.count, args.worlds, args.bc_updates, args.batch_unit,
                                     args.dagger_rounds, args.dagger_steps, args.dagger_updates, args.final_ascent_steps) > 0):
        parser.error('invalid training budget')
    if args.seed < 0 or args.eval_seed < 0 or args.seed <= args.eval_seed < args.seed+3*(1+args.dagger_rounds):
        parser.error('use independent nonnegative training and evaluation seeds')
    if (args.gpu_uuid is None) != (args.memory_fraction is None):
        parser.error('specify both GPU UUID and memory fraction')
    if args.gpu_uuid is not None and (not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}', args.gpu_uuid)
                                      or not 0 < args.memory_fraction <= .9):
        parser.error('invalid GPU settings')
    if args.from_bc and not all(getattr(args, task+'_demo') for task in TASKS):
        parser.error('provide all three demonstration archives with --from-bc')
    if args.smoke:
        args.worlds, args.batch_unit, args.final_ascent_steps = 2, 2, 3
        args.bc_updates, args.dagger_rounds, args.dagger_steps, args.dagger_updates = 3, 1, 3, 3
    return args


@contextmanager
def device_for(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_uuid or ''
    if not args.gpu_uuid:
        yield 'cpu', {}
        return
    with Path(f'/tmp/a2_physical_{args.gpu_uuid}.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        admission = shared_memory_gate(args.gpu_uuid, args.memory_fraction)
        import torch
        torch.cuda.init()
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
        from src.tasks.velocity.v10.gpu_resources import resolve_gpu
        gpu = resolve_gpu()
        if gpu['gpu_uuid'] != args.gpu_uuid:
            raise RuntimeError('physical GPU mismatch')
        yield 'cuda:0', dict(**gpu, **admission)


def event(root, **data):
    line = json.dumps(data, ensure_ascii=False, allow_nan=False)
    print(line, flush=True)
    with (root/'metrics.jsonl').open('a') as stream:
        print(line, file=stream)


def save(path, data):
    import torch
    partial = path.with_suffix('.partial')
    torch.save(data, partial)
    partial.replace(path)


def read_demo(path, task):
    import torch
    from src.tasks.unified.distill import CANDIDATES, FLAT_SKILLS
    from src.tasks.unified.model import TEACHER_SHA
    from src.tasks.velocity.v10.checkpoint import sha256
    data = torch.load(path, map_location='cpu', weights_only=True)
    if 'bank' in data:
        bank, stats = data['bank'], data['stats']
        if (stats['task'] != task or stats.get('smoke', True)
                or stats['teacher_sha'] != TEACHER_SHA or stats['physics_hz'] != 500
                or stats['control_hz'] != 50
                or (stats.get('action_clip', 3) is not None and
                    not (task == 'flat' and stats.get('clipped_labels') == 0))):
            raise ValueError('incompatible demonstration metadata')
    else:
        if (task == 'flat' or data['task'] != task or not data.get('success')
                or data.get('teacher_sha') != TEACHER_SHA or data['physics_hz'] != 500
                or data['control_hz'] != 50 or data['action_clip'] is not None
                or data['speed'] != .25 or data.get('clip', False)):
            raise ValueError('expected a successful native ascent')
        bank = {task: data['rows']}
        stats = {k: data[k] for k in ('task', 'teacher', 'physics_hz', 'speed', 'seed', 'action_clip')}
        stats.update(source='native_mujoco', episodes=data['episodes'], samples={task: len(data['rows'])})
    if task != 'flat' and stats.get('teacher') not in CANDIDATES:
        raise ValueError('unknown teacher')
    if (set(bank) != (set(FLAT_SKILLS) if task == 'flat' else {task})
            or any(x.ndim != 2 or x.shape[1] != 3882 or x.dtype != torch.float32 or not len(x)
                   or not torch.isfinite(x).all() for x in bank.values())):
        raise ValueError('malformed or empty demonstration')
    return bank, dict(stats, path=str(path), sha256=sha256(path))


def demonstrations(args, teachers, device):
    from src.tasks.unified.distill import collect
    from src.tasks.unified.model import TEACHER_SHA
    demos, chosen, seeds, hashes = {}, {}, set(), {}
    for index, task in enumerate(TASKS):
        path = getattr(args, task+'_demo')
        if path:
            bank, stats = read_demo(path, task)
            if stats.get('seed') == args.eval_seed:
                raise ValueError('held-out evaluation seed reused by demonstrations')
        else:
            for speed in ((.25,) if task == 'flat' or args.smoke else (.25, .30)):
                bank, stats = collect(task, teachers, args.worlds, args.seed+index, device,
                                      smoke=args.smoke, steps=args.dagger_steps, speed=speed)
                stats.update(teacher_sha=TEACHER_SHA, physics_hz=500, control_hz=50, smoke=args.smoke,
                             action_clip=None)
                if all(map(len, bank.values())):
                    save(args.output/f'{task}.pt', dict(bank=bank, stats=stats))
                    break
                event(args.output, phase='no_usable_teacher', **stats)
        event(args.output, phase='demonstrations', **stats)
        if path:
            hashes[task] = stats['sha256']
        else:
            from src.tasks.velocity.v10.checkpoint import sha256
            if all(map(len, bank.values())):
                hashes[task] = sha256(args.output/f'{task}.pt')
        seeds.add(stats['seed'])
        demos.update(bank)
        chosen[task] = stats.get('teacher', 'omni')
    missing = [key for key, rows in demos.items() if not len(rows)]
    if missing:
        raise RuntimeError(f'missing successful demonstrations: {missing}')
    return demos, chosen, seeds, hashes


def train(args, teachers, device):
    import torch
    from src.tasks.unified.distill import collect, fit
    from src.tasks.unified.model import Student, TEACHER_SHA
    demos, chosen, seeds, hashes = demonstrations(args, teachers, device)
    student = Student.from_teacher(teachers[chosen['up20'].removesuffix('_floor')])
    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)
    prior = {}
    total = 0
    if args.from_bc:
        state = torch.load(args.from_bc, map_location='cpu', weights_only=True)
        if (state['schema'] != SCHEMA or state['round_id'] != 0 or state['smoke']
                or state['teachers'] != TEACHER_SHA or state['chosen'] != chosen
                or state['hashes'] != hashes or state['action_clip'] is not None
                or state['seed'] != args.seed or args.eval_seed in state['seeds']):
            raise ValueError('incompatible BC continuation')
        student.load_state_dict(state['student'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        student.eval()
        seeds.update(state['seeds'])
        total = state['updates']
        event(args.output, phase='restored_bc', updates=total, lr=optimizer.param_groups[0]['lr'])
    last_round = 0 if args.bc_only else args.dagger_rounds
    for round_id in range(int(bool(args.from_bc)), last_round+1):
        phase = f'dagger_{round_id}' if round_id else 'bc'
        seed = args.seed + 3*round_id
        seeds.update(range(seed, seed+3))
        if round_id:
            fresh = {}
            for index, task in enumerate(TASKS):
                horizon = (max(args.dagger_steps, args.final_ascent_steps)
                           if task != 'flat' and round_id == args.dagger_rounds else args.dagger_steps)
                bank, stats = collect(task, teachers, args.worlds, seed+index, device, student=student,
                                      selected=chosen[task], steps=horizon, smoke=args.smoke)
                event(args.output, phase=phase, **stats)
                fresh.update(bank)
            # Keep demonstrations immutable. Revisit earlier student mistakes
            # with a bounded, per-skill sample alongside the new labels.
            rng = torch.Generator().manual_seed(seed)
            for key, rows in fresh.items():
                if key in prior:
                    old = prior[key]
                    take = torch.randperm(len(old), generator=rng)[:len(rows)]
                    rows = torch.cat((rows, old[take]))
                prior[key] = rows
        updates = args.dagger_updates if round_id else args.bc_updates
        fit(student, optimizer, demos, prior, updates=updates, per_skill=args.batch_unit,
            seed=seed, log=lambda metrics: event(args.output, phase=phase, **metrics))
        total += updates
        path = args.output/f'{phase}.pt'
        save(path, dict(schema=SCHEMA, student=student.state_dict(), optimizer=optimizer.state_dict(),
                        chosen=chosen, teachers=TEACHER_SHA, seed=args.seed, updates=total,
                        round_id=round_id, smoke=args.smoke, seeds=sorted(seeds), action_clip=None,
                        hashes=hashes))
        event(args.output, phase='saved', file=path.name, updates=total)
    return path


def verify(args, path, teachers, device):
    import torch
    from src.tasks.unified.distill import AscentTeacher
    from src.tasks.unified.evaluate import evaluate, retention
    from src.tasks.unified.model import Student, TEACHER_SHA
    from src.tasks.velocity.v10.checkpoint import sha256
    state = torch.load(path, weights_only=True, map_location='cpu')
    if (state['schema'] != SCHEMA or state['teachers'] != TEACHER_SHA
            or state['smoke'] != args.smoke or state['action_clip'] is not None
            or args.eval_seed in state['seeds']):
        raise ValueError('invalid checkpoint or smoke checkpoint used as a release')
    student = Student()
    student.load_state_dict(state['student'], strict=True)
    student.to(device).eval()
    if not all(torch.isfinite(p).all() for p in student.parameters()):
        raise FloatingPointError('non-finite student')
    if args.smoke or args.bc_only:
        reason = 'smoke_only' if args.smoke else 'bc_only'
        return dict(eligible=False, reasons=[reason], updates=state['updates'])
    baseline, measured = {}, {}
    for task in TASKS:
        expert = teachers['omni'] if task == 'flat' else AscentTeacher(teachers, state['chosen'][task])
        for is_student, policy, table in ((False, expert, baseline), (True, student, measured)):
            label = 'student' if is_student else 'teacher'
            result = evaluate(task, policy, student=is_student, count=args.count, seed=args.eval_seed,
                              device=device, output=args.output/label/task)
            table.update(result)
            event(args.output, phase='evaluation', policy=label, task=task,
                  passed={k: v['passed'] for k, v in result.items()}, count=args.count)
    report = retention(baseline, measured, args.count)
    report.update(checkpoint=str(path), sha256=sha256(path), teachers=state['chosen'],
                  student=measured, baseline=baseline, updates=state['updates'])
    return report


def main():
    args = parse()
    args.output.mkdir(parents=True)
    with device_for(args) as (device, admission):
        import torch
        from src.tasks.unified.model import load_teachers, TEACHER_SHA
        from src.tasks.velocity.v10.checkpoint import atomic_json, sha256
        torch.manual_seed(args.seed)
        sources = [Path(__file__), *sorted(Path('src/tasks/unified').glob('*.py'))]
        atomic_json(args.output/'manifest.json', dict(
            schema=SCHEMA, commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            source_sha={str(p): sha256(p) for p in sources}, teacher_sha=TEACHER_SHA,
            args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            device=device, admission=admission, pid=os.getpid(), physics_hz=500, control_hz=50,
            training_tasks=TASKS, descent=False, action_clip=None))
        teachers = load_teachers(device)
        path = args.evaluate_only or train(args, teachers, device)
        report = verify(args, path, teachers, device)
        atomic_json(args.output/'retention.json', report)
        event(args.output, phase='done', eligible=report['eligible'], reasons=report['reasons'],
              updates=report['updates'])


if __name__ == '__main__':
    main()
