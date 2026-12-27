"""Fresh held-out rollouts or offline regrading from raw first episodes."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from src.tasks.stairs.audit import Route, evaluate
from src.tasks.stairs.env import StairsEnv
from src.tasks.stairs.learn import probe
from src.tasks.velocity.v10.model import V10ActorCritic


def regrade(directory):
    summary = json.loads((directory/'results.json').read_text())['summary']
    route = Route(**summary['route'])
    with np.load(directory/'traces.npz', allow_pickle=False) as data:
        frames, lengths = data['frames'], data['lengths']
    if (lengths.shape != (summary['count'],) or frames.shape[1:] != (len(lengths), 31)
            or not (0 < lengths.min() <= lengths.max() <= len(frames))):
        raise ValueError("incomplete evidence")
    return [evaluate(route, frames[:n, i]) for i, n in enumerate(lengths)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--p3', type=Path, help='trusted original P3 checkpoint for combined evaluation')
    parser.add_argument('--map-only', action='store_true', help='use reactive P3 entry without a planned approach')
    parser.add_argument('--rise', type=float, default=.20)
    parser.add_argument('--speed', type=float, default=.25)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--count', type=int, default=500)
    parser.add_argument('--seed', type=int, default=93517)
    parser.add_argument('--levels', type=int, default=Route.levels)
    parser.add_argument('--direction', type=int, choices=(-1, 1), default=-1)
    args = parser.parse_args()
    if args.map_only and not args.p3:
        parser.error('--map-only requires --p3')
    if args.p3 and not args.checkpoint:
        parser.error('--p3 requires --checkpoint')
    if args.checkpoint:
        raw = args.checkpoint.read_bytes()
        state = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
        model = V10ActorCritic()
        model.load_state_dict(state['model'], strict=True)
        model.to(args.device).eval()
        controller = None
        if args.p3:
            from src.tasks.velocity.p3.model import P3Model
            from src.tasks.stairs.controller import StairController
            p3_raw = args.p3.read_bytes()
            controller = StairController(P3Model.from_checkpoint(io.BytesIO(p3_raw), args.device),
                                         model.actor, args.count, args.device,
                                         planned_descent=args.direction == -1 and not args.map_only)
        route = Route(args.direction, args.levels, args.rise, args.speed)
        env = StairsEnv(route, args.count, args.seed, args.device, state['manifest']['physics_hz'],
                        paired=controller is not None)
        try:
            result = probe(env, model, args.output, args.seed, args.count, controller)
            if args.p3:
                (args.output/'p3.sha256').write_text(hashlib.sha256(p3_raw).hexdigest()+'\n')
            digest = hashlib.sha256(raw).hexdigest()
            (args.output/'checkpoint.sha256').write_text(digest+'\n')
            print(json.dumps(result))
        finally:
            env.close()
    results = regrade(args.output)
    print(json.dumps(dict(count=len(results), passed=sum(x['passed'] for x in results))))


if __name__ == '__main__':
    main()
