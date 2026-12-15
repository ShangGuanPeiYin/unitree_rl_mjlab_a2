"""Opt-in physical benchmark against the original one-scene-per-group loop."""
import os
import time

import pytest
import torch

from src.tasks.velocity.v10 import cases, spec
from src.tasks.velocity.v10.checkpoint import release_host_memory
from src.tasks.velocity.v10.env import V10Env
from src.tasks.velocity.v10.model import V10ActorCritic
from src.tasks.velocity.v10.p2_eval import BatchRunner


def original(model, batch, device):
    env = V10Env(num_envs=len(batch), course='PPO', setup_enabled=True, cases=batch,
                 seed=spec.SEED, device=device, capture_metrics=True, auto_reset=False)
    try:
        obs = env.observe()
        results = {}
        for _ in range(max(c['max_steps'] for c in batch)):
            obs, _, _, info = env.step(model(obs))
            for e in info['episodes']:
                i = e['env_id']
                frame = info['frame']
                results[i] = dict(e['quality'], terminal_phase=frame['phase'][i],
                                  physical_failures=[k for k,v in frame['failure_masks'].items() if bool(v[i])])
            if len(results) == len(batch):
                break
        return [results[i] for i in range(len(batch))]
    finally:
        env.close()
        release_host_memory()


@pytest.mark.skipif(not os.getenv('P2_BENCH_CHECKPOINT'), reason='requires P1 weights and Warp physics')
@pytest.mark.parametrize('full', [False, True])
@torch.no_grad()
def test_batch_physics(full):
    from scripts.run_main_with_watchdog import install_capture_guard
    install_capture_guard()
    device = os.getenv('P2_BENCH_DEVICE', 'cpu')
    state = torch.load(os.environ['P2_BENCH_CHECKPOINT'], mmap=True, map_location='cpu', weights_only=False)
    models = []
    for key in ('model','keep'):
        model = V10ActorCritic()
        model.load_state_dict(state[key])
        models.append(model.eval().requires_grad_(False).to(device))
    manifest = cases.suite('PPO', 'B', 20)
    if full:
        # One complete walking group, including real terminal quality windows.
        batches = [manifest[:20]]
    else:
        # Stress mixed terrain and policy switches; deliberately truncate for timing.
        batches = [[dict(c,max_steps=12) for c in manifest if c['task']==role][:20] for role in spec.ROLES]
    combined = [c for batch in batches for c in batch]
    start = time.monotonic()
    reference = [r for model in models for batch in batches for r in original(model, batch, device)]
    middle = time.monotonic()
    with BatchRunner(len(combined), None, 'nominal', device, None) as runner:
        rows = [r for model in models for r in runner.run(model, combined)]
    end = time.monotonic()
    print(dict(full=full, rows=len(rows), original_seconds=middle-start, batched_seconds=end-middle,
               speedup=(middle-start)/(end-middle), builds=runner.builds))
    assert runner.builds == 1 and len(rows) == len(reference)
    for old, new in zip(reference, rows, strict=True):
        if device == 'cpu':
            assert old == new
        else:
            for key in ('case_sha256','group_id','passed','reasons','terminal_phase','physical_failures'):
                assert old[key] == new[key]
    if full:
        assert all('walk_0' in r['windows'] for r in rows)
