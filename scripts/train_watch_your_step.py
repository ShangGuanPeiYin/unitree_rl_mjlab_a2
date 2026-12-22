#!/usr/bin/env python3
"""The sole A2 Watch Your Step initialization, training and evaluation entry."""
import argparse
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('check','train','evaluate','play','export'),default='train')
    parser.add_argument('--output',type=Path,default=ROOT/'logs/watch_your_step/run')
    parser.add_argument('--checkpoint',type=Path)
    start=parser.add_mutually_exclusive_group()
    start.add_argument('--continue-from',type=Path,help='Import a PPO checkpoint into a fresh output directory')
    start.add_argument('--ppo-from',type=Path,help='Start PPO from the evaluated round 100 WYS student')
    parser.add_argument('--start-level',type=int,choices=range(12),
                        help='New curriculum stage on a cross-version PPO import')
    parser.add_argument('--device',default='cuda:1')
    parser.add_argument('--num-envs',type=int,default=8096)
    parser.add_argument('--stop-after',type=int)
    parser.add_argument('--level',type=int,default=0)
    parser.add_argument('--case-index',type=int,default=0)
    parser.add_argument('--final',action='store_true')
    parser.add_argument('--runtime-ready',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.start_level is not None and not args.continue_from:
        parser.error('--start-level requires --continue-from')
    if args.continue_from and (args.mode!='train' or args.output.resolve()==(ROOT/'logs/watch_your_step/run').resolve()):
        parser.error('--continue-from requires train mode and a new --output')
    if args.ppo_from and args.mode!='train':parser.error('--ppo-from requires train mode')
    if args.ppo_from and args.output==ROOT/'logs/watch_your_step/run':
        args.output=ROOT/'logs/watch_your_step/ppo_reward_v2_from100'
    if args.num_envs<1:parser.error('--num-envs must be positive')
    if args.mode=='check':
        from src.tasks.velocity.watch_your_step.conversion import initialize
        _,_,report=initialize(ROOT/'weights/watch_your_step/full175.pt')
        from src.tasks.velocity.watch_your_step.budget import plan
        import json
        print(json.dumps(dict(conversion=report,budget=plan(ROOT/'weights/watch_your_step/source_evidence',args.num_envs)),indent=2));return
    if not args.runtime_ready and args.device.startswith('cuda'):
        from with_matched_cuda_driver import select_runtime
        env,_=select_runtime(os.environ)
        os.execve(sys.executable,[sys.executable,'-u',__file__,'--runtime-ready',*sys.argv[1:]],env)
    import torch
    if args.device.startswith('cuda'):
        from with_safe_cuda_capture import install_capture_guard
        dependency=install_capture_guard()
        print('CUDA capture guard:',dependency,flush=True)
    from src.tasks.velocity.watch_your_step.runtime import load_checkpoint
    if args.mode=='train':
        import fcntl
        args.output.mkdir(parents=True,exist_ok=True)
        with (args.output/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            from src.tasks.velocity.watch_your_step.common.resources import execution_lease,resolve_gpu,ResourceMonitor
            from src.tasks.velocity.watch_your_step.training import train
            gpu=resolve_gpu(args.device)
            if gpu['index'] not in (0,1) or args.device != f"cuda:{gpu['index']}":
                raise ValueError('training requires matching logical and physical GPU 0 or 1')
            with execution_lease(gpu),ResourceMonitor(args.device,gpu) as monitor:
                train(args,monitor)
        return
    if args.checkpoint is None:parser.error('--checkpoint is required for this mode')
    from contextlib import ExitStack
    with ExitStack() as stack:
        if args.device.startswith('cuda'):
            from src.tasks.velocity.watch_your_step.common.resources import execution_lease,resolve_gpu
            stack.enter_context(execution_lease(resolve_gpu(args.device)))
        checkpoint_mode(args)


def checkpoint_mode(args):
    from src.tasks.velocity.watch_your_step.runtime import load_checkpoint
    policy,predictor,_=load_checkpoint(args.checkpoint,args.device)
    policy.eval()
    if args.mode=='evaluate':
        from src.tasks.velocity.watch_your_step.evaluation import evaluate
        from src.tasks.velocity.watch_your_step.curriculum import manifest
        report=evaluate(args.checkpoint,args.output,policy,predictor,manifest(args.level,args.final),
                        device=args.device,ledger_path=args.output.parent/'evaluation_costs.jsonl',final=args.final,level=args.level)
        print(report['passed'])
    elif args.mode=='play':
        from src.tasks.velocity.watch_your_step.playback import play
        play(args,policy,predictor)
    else:
        from src.tasks.velocity.watch_your_step.playback import export
        export(args,policy,predictor)


if __name__=='__main__':
    main()
