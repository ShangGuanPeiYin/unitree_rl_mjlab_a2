#!/usr/bin/env python3
"""Check, train/resume, evaluate, or record the reviewed grounded A2 R3 policy."""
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
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--num-envs', type=int, default=8096)
    p.add_argument('--rollout', type=int, default=48)
    p.add_argument('--rounds', type=int, default=4000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--output', type=Path, default=ROOT / 'logs/a2_multiskill/r3_N8096')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--stop-after', type=int, help='Stop at this completed global round; resume with the same output')
    p.add_argument('--diagnostic', action='store_true', help='Separate small engineering run, never formal admission')
    p.add_argument('--diagnostic-stage', choices=('A', 'B', 'C'), default='A')
    p.add_argument('--diagnostic-level', type=int, choices=range(4), default=0)
    p.add_argument('--suite', choices=('dev', 'final'), default='dev')
    p.add_argument('--stage', choices=('A', 'B', 'C'), default='C', help='Evaluation curriculum stage')
    p.add_argument('--level', type=int, choices=range(4), default=3, help='Evaluation difficulty')
    p.add_argument('--evaluation-output', type=Path)
    p.add_argument('--case-json', type=Path)
    p.add_argument('--video', type=Path)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.threads < 1 or args.stop_after is not None and args.stop_after < 0:
        raise ValueError('positive thread count and nonnegative stop-after required')
    os.environ.pop('DISPLAY', None)
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import torch
    torch.set_num_threads(args.threads)
    from src.tasks.velocity.multiskill.spec import TrainConfig
    from src.tasks.velocity.multiskill.state import identity
    config = TrainConfig(num_envs=args.num_envs, rollout=args.rollout, seed=args.seed,
                         rounds=args.rounds, device=args.device, diagnostic=args.diagnostic).validate()
    if args.mode == 'check':
        from src.tasks.velocity.multiskill.model import create_models
        from src.tasks.velocity.multiskill.cases import build_manifest, manifest_summary
        from src.tasks.velocity.multiskill.spec import role_counts
        expected = identity(config)
        create_models(device='cpu')
        final = manifest_summary(build_manifest('final'))
        development = manifest_summary(build_manifest('dev', stage='C', level=3))
        print(json.dumps(dict(passed=True, executed_training=False, identity=expected,
            output=str(args.output), sample_cap=config.sample_cap,
            roles={s: role_counts(config.num_envs, s) for s in 'ABC'},
            final=final, development=development,
            resource_status='unverified_requires_8096_joint_PPO_and_restore_measurements'), indent=2))
        return 0
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run with the server a2 environment')
    torch.cuda.set_device(args.device)
    from src.tasks.velocity.multiskill.resources import resolve_gpu, execution_lease
    gpu = resolve_gpu(args.device)
    os.environ.setdefault('MUJOCO_EGL_DEVICE_ID', str(gpu['index']))
    expected = identity(config, gpu=gpu)
    with execution_lease(gpu):
        if args.mode == 'train':
            from src.tasks.velocity.multiskill.train import train
            result = train(config, args.output, gpu=gpu, stop_after=args.stop_after,
                           diagnostic_stage=args.diagnostic_stage, diagnostic_level=args.diagnostic_level)
            if result.get('reason') in ('stage_budget_exhausted', 'physical_budget_exhausted'):
                return 2
            final_path = args.output / 'final_acceptance.json'
            if final_path.exists() and not json.loads(final_path.read_text()).get('passed', False):
                return 2
        elif args.mode == 'eval':
            from src.tasks.velocity.multiskill.evaluation import run_evaluation
            checkpoint = args.checkpoint or args.output / 'best.pt'
            if args.suite == 'final':
                selection_path = args.output / 'best.json'
                if not selection_path.exists():
                    raise ValueError('final suite requires a development-selected best checkpoint')
                from src.tasks.velocity.v10.checkpoint import sha256
                selection = json.loads(selection_path.read_text())
                if not selection.get('eligible') or sha256(checkpoint) != selection['checkpoint_sha256']:
                    raise ValueError('final checkpoint is not the frozen development selection')
            destination = args.evaluation_output or args.output / ('final' if args.suite == 'final' else 'manual_dev')
            result = run_evaluation(checkpoint, destination, suite=args.suite, stage=args.stage,
                level=args.level, device=args.device, code_sha256=expected['code_sha256'], seed=args.seed,
                ledger_path=args.output / 'evaluation_costs.jsonl',
                progress=lambda row: print(json.dumps(row, default=str), flush=True))
            print(json.dumps(result, ensure_ascii=False, default=str))
            return 0 if result['passed'] else 2
        else:
            from src.tasks.velocity.multiskill.video import play_case
            checkpoint = args.checkpoint or args.output / 'best.pt'
            case = json.loads(args.case_json.read_text()) if args.case_json else None
            result = play_case(checkpoint, args.video or args.output / 'play.mp4',
                case=case, device=args.device, seed=args.seed, code_sha256=expected['code_sha256'])
            print(json.dumps(result, ensure_ascii=False, default=str))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
