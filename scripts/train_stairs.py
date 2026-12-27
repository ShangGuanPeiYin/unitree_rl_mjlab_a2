"""Bounded single-GPU descent expert. Run from the repository root as a module."""
import argparse
import fcntl
import gc
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import os
import re
from pathlib import Path
import subprocess
import time
import math


def candidates():
    def rows(query):
        data = subprocess.check_output(['nvidia-smi', query, '--format=csv,noheader,nounits'],
                                       text=True, timeout=15)
        return [[s.strip() for s in line.split(',')] for line in data.splitlines() if line]
    busy = {row[0] for row in rows('--query-compute-apps=gpu_uuid')}
    return [uuid for uuid, used, total, util in rows(
        '--query-gpu=uuid,memory.used,memory.total,utilization.gpu')
        if uuid not in busy and int(total)-int(used) >= 22000 and int(util) < 5]


def shared_memory_gate(uuid, fraction):
    if not 0 < fraction <= .90:
        raise ValueError('invalid memory fraction')
    raw = subprocess.check_output(
        ['nvidia-smi', '-i', uuid, '--query-gpu=uuid,memory.free,memory.total',
         '--format=csv,noheader,nounits'], text=True, timeout=15)
    identity, free, total = (part.strip() for part in raw.strip().split(','))
    free, total = int(free), int(total)
    if identity != uuid or not 0 <= free <= total or total <= 0:
        raise RuntimeError('invalid GPU memory telemetry or UUID mismatch')
    required = int(total*fraction)+2048
    if free < required:
        raise RuntimeError(f'insufficient GPU memory: {free} MiB free, {required} MiB required')
    return dict(free_mib=free, total_mib=total, required_mib=required)


def next_stage_optimizer(model):
    import torch
    lr, max_std = 3e-5, .20
    model.constrain_std(max_std)
    return torch.optim.Adam(model.parameters(), lr=lr), lr, max_std


def save(torch, path, payload):
    tmp = path.with_suffix('.partial')
    torch.save(payload, tmp)
    tmp.replace(path)


@dataclass
class StageGuard:
    best: int
    bad: int = 0
    rollbacks: int = 0
    streak: int = 0

    def observe(self, route, result):
        from src.tasks.stairs.descent import advance_streak
        passed = result['passed']
        self.streak = advance_streak(route, passed, result['count'], self.streak)
        if passed > self.best:
            self.best, self.bad, self.rollbacks = passed, 0, 0
            return 'best'
        threshold = min(self.best-15, int(.85*self.best))
        self.bad = self.bad+1 if self.best >= 32 and passed < threshold else 0
        if self.bad >= 2:
            self.bad = self.streak = 0
            self.rollbacks += 1
            return 'rollback'
        return 'keep'


def restore(model, path, digest=None):
    import torch
    raw = path.read_bytes()
    if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('resume checkpoint changed while queued')
    state = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    model.load_state_dict(state['model'], strict=True)
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError('nonfinite checkpoint')
    return state


def rollback(model, path, lr, max_std):
    import torch
    restore(model, path)
    lr = max(5e-6, .5*lr)
    max_std = .14 if max_std > .14 else .10
    model.constrain_std(max_std)
    return torch.optim.Adam(model.parameters(), lr=lr), lr, max_std


def stage_limit(completed, start, rounds, stage_budget):
    if completed-start >= stage_budget:
        return 'stage_budget'
    if completed >= rounds:
        return 'total_budget'
    return None


def warm_start(model, resume, resume_sha, reset_optimizer):
    """Start a new budget with the supplied model and optionally its Adam state."""
    import torch
    source = None
    lr, max_std = 3e-5, .20
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    if resume:
        state = restore(model, resume, resume_sha)
        if not reset_optimizer:
            optimizer.load_state_dict(state['optimizer'])
            lr = optimizer.param_groups[0]['lr']
            max_std = state.get('max_std', .20)
        model.constrain_std(max_std)
        source = dict(stage=state.get('stage'), update=state.get('update'),
                      stages=state.get('manifest', {}).get('stages'),
                      revision=state.get('manifest', {}).get('revision'))
    return optimizer, lr, max_std, source


def run_stage(env, validation, model, optimizer, out, manifest, stage, completed, lr, max_std):
    import torch
    from src.tasks.stairs.learn import collect, update, probe
    route, start = env.route, completed
    if stage == 0 and manifest.get("continue_stage_zero"):
        start = 0
    rounds, stage_budget = manifest['max_updates'], manifest['stage_budget']
    end_stage = manifest['end_stage']
    promoted, stop = False, None
    candidate = out/f'candidate_{stage}.pt'

    def checkpoint():
        return dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    stage=stage, update=completed, manifest=manifest,
                    lr=lr, max_std=max_std)

    result = probe(validation, model, out/f'initial_{stage}')
    print(json.dumps(result), flush=True)
    # Protect the incoming policy even if every subsequent probe regresses.
    guard = StageGuard(result['passed'])
    save(torch, candidate, dict(checkpoint(), probe=result))
    while True:
        storage, batch, metrics = collect(env, model)
        metrics.update(update(model, optimizer, storage, batch, max_std=max_std))
        del storage, batch
        completed += 1
        elapsed = completed-start
        print(json.dumps(dict(stage=stage, update=completed, lr=lr,
                              max_std=max_std, **metrics)), flush=True)
        interval = 25 if elapsed <= 100 else 100
        limit = stage_limit(completed, start, rounds, stage_budget)
        if elapsed == 1 or elapsed % 25 == 0 or limit:
            save(torch, out/'latest.pt', checkpoint())
        if elapsed % interval and not limit:
            continue
        result = probe(validation, model, out/f'probe_{completed:05d}')
        print(json.dumps(result), flush=True)
        action = guard.observe(route, result)
        if action == 'best':
            save(torch, candidate, dict(checkpoint(), probe=result))
        if guard.streak >= 2:
            save(torch, out/f'promoted_{stage}.pt', dict(checkpoint(), probe=result))
            promoted = True
            if completed >= rounds and stage < end_stage:
                stop = 'total_budget'
            break
        if action == 'rollback':
            optimizer, lr, max_std = rollback(model, candidate, lr, max_std)
            env.reset()
            event = dict(event='rollback', stage=stage, update=completed,
                         passed=result['passed'], lr=lr, max_std=max_std, **asdict(guard))
            print(json.dumps(event), flush=True)
            save(torch, out/'latest.pt', dict(checkpoint(), rollback=event))
            if guard.rollbacks >= 3:
                stop = 'rollback_limit'
        stop = stop or limit
        if stop:
            break
    report = dict(stage=stage, updates=elapsed, **asdict(guard),
                        last_passed=result['passed'], reasons=result['reasons'])
    return completed, optimizer, lr, max_std, promoted, stop, report


def train(out, uuid, rounds, worlds, seed, hz, profile, *, resume=None, resume_sha=None,
          reset_optimizer=False, start_stage=0, end_stage=1, stage_budget=5000,
          memory_fraction=None, admission=None, continue_stage_zero=False):
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    import torch
    if memory_fraction is not None:
        torch.cuda.init()
        torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
    from scripts.check_stairs import check
    from src.tasks.stairs.descent import curriculum
    from src.tasks.stairs.env import StairsEnv
    from src.tasks.stairs.policy import initialize
    from src.tasks.velocity.v10.gpu_resources import resolve_gpu
    from src.tasks.velocity.v10.teachers import BLIND_SHA

    if resolve_gpu()['gpu_uuid'] != uuid:
        raise RuntimeError('GPU selection mismatch')
    check('cuda:0')
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    model = initialize().to('cuda:0')
    optimizer, lr, max_std, source = warm_start(model, resume, resume_sha, reset_optimizer)
    stages = curriculum()
    manifest = dict(seed=seed, stage_seeds=[seed+i for i in range(len(stages))], probe_seed=4711, worlds=worlds, max_updates=rounds, steps=24,
                    shared_gpu=memory_fraction is not None, memory_fraction=memory_fraction,
                    admission=admission, stage_entries=[], continue_stage_zero=continue_stage_zero,
                    physics_hz=hz, control_hz=50, gpu=uuid, gait_sha256=BLIND_SHA,
                    acceptance='descent_v2', stages=list(map(asdict, stages)), lr=lr, max_std=max_std, profile=profile, evaluation_interval=[25, 100],
                    start_stage=start_stage, end_stage=end_stage, stage_budget=stage_budget,
                    resume=str(resume) if resume else None, resume_sha=resume_sha,
                    warm_start=source, reset_optimizer=reset_optimizer, consecutive_passes=2, validation_count=128,
                    revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    completed = promoted = 0
    if continue_stage_zero:
        if source['stages'] != manifest['stages']:
            raise ValueError("course changed, use a fresh budget with --resume")
        if source["stage"] != 0 or not 0 <= source["update"] < min(rounds, stage_budget):
            raise ValueError("expected stage 0 checkpoint with remaining budget")
        completed = source["update"]
    stop = None
    reports = []
    for stage in range(start_stage, end_stage+1):
        route = stages[stage]
        entry = dict(stage=stage, update=completed, lr=lr, max_std=max_std,
                     fresh_adam=not optimizer.state)
        manifest['stage_entries'].append(entry)
        manifest.update(lr=lr, max_std=max_std)
        temp = out/'manifest.partial'
        temp.write_text(json.dumps(manifest, indent=2))
        temp.replace(out/'manifest.json')
        print(json.dumps(dict(event='stage_start', **entry)), flush=True)
        env = StairsEnv(route, worlds, seed=seed+stage, physics_hz=hz, profile=profile, training=True)
        validation = None
        try:
            if env.num_envs != worlds or not math.isclose(env.sim.mj_model.opt.timestep*hz, 1., rel_tol=1e-6):
                raise RuntimeError('simulation configuration mismatch')
            # Full-size dry run before any update. No terminal success required.
            with torch.no_grad():
                obs = env.observe()
                early = 0
                for _ in range(12):
                    obs, _, done, info = env.step(model.actor(obs), record=True)
                    early += int(done.sum())
                    if not torch.isfinite(info['frame']).all() or done.all():
                        raise RuntimeError('invalid start')
            print(json.dumps(dict(event='dry_run_passed', stage=stage, worlds=env.num_envs,
                                  steps=12, terminations=early)), flush=True)
            del obs, done, info
            env.reset()
            validation = StairsEnv(route, 128, seed=4711, physics_hz=hz)
            # MJLab reseeds global torch RNG while constructing each scene.
            torch.manual_seed(seed+stage)
            completed, optimizer, lr, max_std, passed, stop, report = run_stage(
                env, validation, model, optimizer, out, manifest, stage, completed, lr, max_std)
            promoted += int(passed)
            reports.append(report)
        finally:
            env.close()
            if validation is not None:
                validation.close()
            del env, validation
            gc.collect()
            torch.cuda.empty_cache()
            print("stage released", torch.cuda.mem_get_info(), flush=True)
        if stop:
            break
        if passed and stage < end_stage:
            optimizer, lr, max_std = next_stage_optimizer(model)
            print(json.dumps(dict(event='reset_adam', stage=stage+1, lr=lr,
                                  max_std=max_std)), flush=True)
    summary = dict(updates=completed, promoted=promoted, complete=promoted == end_stage-start_stage+1,
                   stop=stop or 'promoted', stages=reports)
    (out/'finished.json').write_text(json.dumps(summary))
    print(json.dumps(summary), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--continue-stage-zero", action="store_true",
                        help="count prior stage 0 updates against both budgets")
    parser.add_argument('--rounds', type=int, default=10000, choices=range(1, 10001), metavar='N')
    parser.add_argument('--hz', type=int, required=True, choices=(200, 500, 1000))
    parser.add_argument('--profile', choices=('baseline', 'transfer', 'support', 'specialist'),
                        default='specialist')
    parser.add_argument('--resume', type=Path, help='warm start a fresh stage range and budget from checkpoint')
    parser.add_argument('--reset-optimizer', action='store_true')
    parser.add_argument('--start-stage', type=int, default=0, choices=range(2))
    parser.add_argument('--end-stage', type=int, default=1, choices=range(2))
    parser.add_argument('--stage-budget', type=int, default=5000)
    parser.add_argument('--gpu-uuid')
    parser.add_argument('--memory-fraction', type=float)
    args = parser.parse_args(argv)
    if args.num_envs < 1:
        parser.error("positive --num-envs required")
    if args.continue_stage_zero and (not args.resume or args.reset_optimizer or args.start_stage):
        parser.error("--continue-stage-zero requires --resume, stage 0 and retained optimizer")
    if (args.gpu_uuid is None) != (args.memory_fraction is None):
        parser.error('--gpu-uuid and --memory-fraction must be supplied together')
    if args.gpu_uuid is not None:
        if not re.fullmatch(r'GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', args.gpu_uuid):
            parser.error('expected a full lowercase NVIDIA GPU UUID')
        if not 0 < args.memory_fraction <= .90:
            parser.error('expected 0 < memory fraction <= 0.90')
    if args.start_stage > args.end_stage or args.stage_budget < 1:
        parser.error('invalid stage range or budget')
    if args.reset_optimizer and not args.resume:
        parser.error('--reset-optimizer requires --resume')
    if args.resume and not args.resume.is_file():
        parser.error('missing resume checkpoint')
    return args


def main():
    args = parse_args()
    resume = args.resume.resolve() if args.resume else None
    options = dict(memory_fraction=args.memory_fraction, start_stage=args.start_stage, end_stage=args.end_stage,
                   continue_stage_zero=args.continue_stage_zero,
                   stage_budget=args.stage_budget, reset_optimizer=args.reset_optimizer,
                   resume_sha=hashlib.sha256(resume.read_bytes()).hexdigest() if resume else None)
    args.output.mkdir(parents=True, exist_ok=False)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    (args.output/'queue.json').write_text(json.dumps(dict(
        revision=revision, gpu=args.gpu_uuid, worlds=args.num_envs, seed=42, max_updates=args.rounds,
        hz=args.hz, profile=args.profile, pid=os.getpid(), direction=-1, resume=str(resume) if resume else None, **options)))
    previous = []
    while True:
        if args.gpu_uuid:
            ready = [args.gpu_uuid]
        else:
            free = candidates()
            ready = [x for x in free if x in previous]
            print(time.ctime(), 'idle', free, flush=True)
        if ready:
            uuid = ready[0]
            with Path(f'/tmp/a2_physical_{uuid}.lock').open('a+') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if args.gpu_uuid:
                        raise RuntimeError(f'physical GPU lock busy: {uuid}')
                    previous = []
                    time.sleep(60)
                    continue
                if args.gpu_uuid or uuid in candidates():
                    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() != revision:
                        raise RuntimeError('revision changed while queued')
                    subprocess.run(['git', 'diff', '--exit-code', 'HEAD', '--', 'src',
                                    'scripts/check_stairs.py', 'scripts/train_stairs.py'], check=True)
                    if args.gpu_uuid:
                        options['admission'] = shared_memory_gate(uuid, args.memory_fraction)
                        print('shared GPU admission', options['admission'], flush=True)
                    print('selected', uuid, flush=True)
                    train(args.output, uuid, args.rounds, args.num_envs, 42, args.hz, args.profile,
                          resume=resume, **options)
                    return
        previous = free
        time.sleep(60)


if __name__ == '__main__':
    main()
