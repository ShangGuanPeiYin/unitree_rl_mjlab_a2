"""Bounded single-GPU descent expert. Run from the repository root as a module."""
import argparse
import fcntl
import gc
from dataclasses import asdict
import json
import os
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


def save(torch, path, payload):
    tmp = path.with_suffix('.partial')
    torch.save(payload, tmp)
    tmp.replace(path)


def train(out, uuid, rounds, worlds, seed, hz):
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    import torch
    from scripts.check_stairs import check
    from src.tasks.stairs.audit import Route
    from src.tasks.stairs.env import StairsEnv
    from src.tasks.stairs.learn import collect, update, probe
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
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    stages = [Route(-1, 5, h) for h in (.04, .08, .12, .16, .20)]
    stages += [Route(-1, n) for n in (10, 15, 20)]
    manifest = dict(seed=seed, stage_seeds=[seed+i for i in range(len(stages))], probe_seed=4711, worlds=worlds, max_updates=rounds, steps=24,
                    physics_hz=hz, control_hz=50, gpu=uuid, gait_sha256=BLIND_SHA,
                    stages=list(map(asdict, stages)), lr=3e-5, evaluation_interval=100,
                    revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    completed = 0
    for stage, route in enumerate(stages):
        env = StairsEnv(route, worlds, seed=seed+stage, physics_hz=hz)
        validation = None
        best = -1
        try:
            if env.num_envs != worlds or not math.isclose(env.sim.mj_model.opt.timestep*hz, 1., rel_tol=1e-6):
                raise RuntimeError('simulation configuration mismatch')
            # Full-size dry run before any update. No terminal success required.
            with torch.no_grad():
                obs = env.observe()
                for _ in range(12):
                    obs, _, done, info = env.step(model.actor(obs), record=True)
                    if not torch.isfinite(info['frame']).all() or done.all():
                        raise RuntimeError('invalid start')
            del obs, done, info
            env.reset()
            validation = StairsEnv(route, 128, seed=4711, physics_hz=hz)
            # MJLab reseeds global torch RNG while constructing each scene.
            torch.manual_seed(seed+stage)
            while completed < rounds:
                storage, batch, metrics = collect(env, model)
                metrics.update(update(model, optimizer, storage, batch))
                del storage, batch
                completed += 1
                print(json.dumps(dict(stage=stage, update=completed, **metrics)), flush=True)
                if completed == 1 or completed % 25 == 0 or completed == rounds:
                    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                 stage=stage, update=completed, manifest=manifest)
                    save(torch, out/'latest.pt', state)
                if completed % 100 == 0 or completed == rounds:
                    result = probe(validation, model, out/f'probe_{completed:05d}')
                    print(json.dumps(result), flush=True)
                    if result['passed'] > best:
                        best = result['passed']
                        save(torch, out/f'candidate_{stage}.pt', dict(state, probe=result))
                    target = .90 if route.levels == 20 else .95
                    if result['passed']/result['count'] >= target:
                        break
        finally:
            env.close()
            if validation is not None:
                validation.close()
            del env, validation
            gc.collect()
            torch.cuda.empty_cache()
            print("stage released", torch.cuda.mem_get_info(), flush=True)
        if completed >= rounds:
            break
    print('finished', completed, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--rounds', type=int, default=5000, choices=range(1, 5001), metavar='N')
    parser.add_argument('--hz', type=int, required=True, choices=(200, 500, 1000))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    (args.output/'queue.json').write_text(json.dumps(dict(
        revision=revision, worlds=8196, seed=42, max_updates=args.rounds,
        hz=args.hz, pid=os.getpid(), direction=-1)))
    previous = []
    while True:
        free = candidates()
        ready = [x for x in free if x in previous]
        print(time.ctime(), 'idle', free, flush=True)
        if ready:
            uuid = ready[0]
            with Path(f'/tmp/a2_physical_{uuid}.lock').open('a+') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    previous = []
                    time.sleep(60)
                    continue
                if uuid in candidates():
                    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() != revision:
                        raise RuntimeError('revision changed while queued')
                    subprocess.run(['git', 'diff', '--exit-code', 'HEAD', '--', 'src',
                                    'scripts/check_stairs.py', 'scripts/train_stairs.py'], check=True)
                    print('selected', uuid, flush=True)
                    train(args.output, uuid, args.rounds, 8196, 42, args.hz)
                    return
        previous = free
        time.sleep(60)


if __name__ == '__main__':
    main()
