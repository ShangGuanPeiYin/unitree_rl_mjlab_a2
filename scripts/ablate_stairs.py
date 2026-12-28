"""Paired R2700 actor sensitivity and closed-loop evaluation. No training."""
import argparse
import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from src.tasks.stairs.audit import Route, evaluate
from src.tasks.stairs.env import StairsEnv, surface
from src.tasks.velocity.v09.map import HEIGHT_SCALE
from src.tasks.velocity.v10.model import V10ActorCritic

GROUPS = ('normal', 'rear_flat', 'front_flat', 'all_flat', 'rear_5cm')
SHA = 'fb920a11a1f927cc803320f256e1cee3b97149e74f1cd40763c53aa372ca64e2'


def intervene(packet, position, points, route):
    """Five contiguous groups. Anchor all edits at ground below the sample origin."""
    result = packet.clone()
    heights = result[:, 0]
    valid = packet[:, 1].bool()
    ground, _ = surface(position[:, :2], route)
    z, _ = surface(points, route)
    base = ground[:, None, None]
    flat = ((base-position[:, 2, None, None])/HEIGHT_SCALE).clamp(-1, 1)
    shallow = ((base+(z-base)*(.05/route.rise)-position[:, 2, None, None])/HEIGHT_SCALE).clamp(-1, 1)
    n = len(packet)//5
    for g, region, target in [(1, slice(0, 20), flat), (2, slice(20, 40), flat),
                              (3, slice(None), flat), (4, slice(0, 20), shallow)]:
        rows = slice(g*n, (g+1)*n)
        dst = heights[rows, region]
        dst.copy_(torch.where(valid[rows, region], target[rows].expand_as(heights[rows])[:, region], dst))
    return result


@torch.inference_mode()
def run(args):
    raw = args.checkpoint.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    state = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    assert (state['stage'], state['update']) == (0, 2700)
    route = Route(-1, 20, .15)
    assert state['manifest']['stages'][0] == asdict(route)
    model = V10ActorCritic()
    model.load_state_dict(state['model'], strict=True)
    n, seed, device = args.count, 4711, args.device
    if device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(.09, 0)
    model.to(device).eval()
    out = args.output
    out.mkdir()
    config = dict(sha256=SHA, seed=seed, route=asdict(route), groups=GROUPS,
                  count=n, device=device, hz=500, control_hz=50)
    (out/'config.json').write_text(json.dumps(config, indent=2))
    env = StairsEnv(route, 5*n, seed, device, 500)
    try:
        for ids in torch.arange(5*n, device=device).split(n):
            env.gen.manual_seed(seed)
            env._reset_ids(ids)
        env._build_observation(False)
        obs = env.observe()
        q = env.sim.data.qpos.clone()
        assert torch.equal(q, q[:n].repeat(5, 1))
        for v in obs.values():
            torch.testing.assert_close(v, v[:n].repeat((5,)+(1,)*(v.ndim-1)))
        lengths = torch.zeros(5*n, device=device, dtype=torch.long)
        frames, actions, same = [], [], []
        cache = env.map_cache
        for t in range(route.deadline):
            inputs = {k: obs[k] for k in ('proprio', 'history', 'heightmap', 'route_error')}
            pos, pts = cache.sample_position, cache.sample_points_world
            altered = intervene(inputs['heightmap'], pos, pts, route)
            action = model.actor(dict(inputs, heightmap=altered))
            if (lengths[:n] == 0).any():
                fixed = {k: v[:n].repeat((5,)+(1,)*(v.ndim-1)) for k, v in inputs.items()}
                fixed['heightmap'] = intervene(fixed['heightmap'], pos[:n].repeat(5, 1),
                                               pts[:n].repeat(5, 1, 1, 1), route)
                same.append(model.actor(fixed).clamp(-3, 3).cpu().numpy())
            actions.append(action.clamp(-3, 3).cpu().numpy())
            obs, _, done, info = env.step(action, record=True)
            frames.append(info['frame'].cpu().numpy())
            lengths[(lengths == 0) & done] = t+1
            if t % 100 == 0:
                print(t, (lengths.view(5, n)>0).sum(1).tolist(), flush=True)
            if lengths.all():
                break
        assert lengths.all()
        lengths = lengths.cpu().numpy()
        frames = np.array(frames)
        np.savez(out/'data.npz', frames=frames, lengths=lengths, actions=actions,
                 same=same, q0=q.cpu().numpy())
        cases = [evaluate(route, frames[:k, i]) for i, k in enumerate(lengths)]
        (out/'cases.json').write_text(json.dumps(cases))
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--count', type=int, default=128)
    run(parser.parse_args())
