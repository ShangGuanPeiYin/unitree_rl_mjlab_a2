#!/usr/bin/env python3
"""Train, resume, evaluate or record the independent grounded S1 stair policy."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('check', 'train', 'eval', 'play'), default='check')
    p.add_argument('--device', default='cuda:0', choices=('cuda:0',))
    p.add_argument('--num-envs', type=int, default=8096)
    p.add_argument('--rollout', type=int, default=48)
    p.add_argument('--rounds', type=int, default=2000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--source', type=Path, default=ROOT / 'logs/good/s1_latest.pt')
    p.add_argument('--output', type=Path, default=ROOT / 'logs/s1_stairs/s1_width_8096')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--stop-after', type=int, help='Pause after this complete round; default runs entire budget')
    p.add_argument('--diagnostic', action='store_true', help='Allow a separate small test run; cannot qualify as formal training')
    p.add_argument('--suite', choices=('dev', 'final', 'keep'), default='dev')
    p.add_argument('--case-json', type=Path, help='JSON case to replay; defaults to a 4 m top, N=10, v=0.3')
    p.add_argument('--video', type=Path)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    os.environ.pop('DISPLAY', None)
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import torch
    torch.set_num_threads(args.threads)
    from src.tasks.velocity.s1_stairs.state import TrainConfig, identity, shared_gpu_lock
    from src.tasks.velocity.v10.gpu_lock import gpu_execution_lock
    config = TrainConfig(args.num_envs, args.rollout, args.seed, args.rounds,
                         args.device, diagnostic=args.diagnostic).validate()
    expected = identity(config, args.source)
    lock = shared_gpu_lock()
    if args.mode == 'check':
        from src.tasks.velocity.s1_stairs.learning import create_models
        create_models(args.source, 'cpu')
        print(json.dumps(dict(passed=True, identity=expected, source=str(args.source),
            output=str(args.output), shared_gpu_lock=str(lock), sample_cap=config.sample_cap,
            resource_status='requires_measured_first_5_rounds'), indent=2))
        return 0
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in this process; use the a2 environment on the server')
    # All worktrees and the original V10 pipeline must share this lease.
    with gpu_execution_lock(lock, blocking=False):
        if args.mode == 'train':
            from src.tasks.velocity.s1_stairs.train import train
            train(config, args.source, args.output, stop_after=args.stop_after)
        elif args.mode == 'eval':
            from src.tasks.velocity.s1_stairs.evaluation import run_paired_evaluation
            checkpoint = args.checkpoint or args.output / 'best.pt'
            result = run_paired_evaluation(checkpoint, args.source, args.output / ('manual_' + args.suite),
                kind=args.suite, device=args.device, seed=args.seed,
                code_sha256=expected['code_sha256'], cache_dir=args.output / 'baseline_cache')
            print(json.dumps(result, ensure_ascii=False, default=str))
        else:
            from src.tasks.velocity.s1_stairs.evaluation import play_case
            checkpoint = args.checkpoint or args.output / 'best.pt'
            case = json.loads(args.case_json.read_text()) if args.case_json else None
            result = play_case(checkpoint, args.video or args.output / 'play.mp4',
                               case=case, device=args.device, seed=args.seed,
                               code_sha256=expected['code_sha256'])
            print(json.dumps(result, ensure_ascii=False, default=str))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
