"""Warm-start a separate stair-focused P1 experiment from the approved round-250 policy."""
import argparse
import copy
import fcntl
import json
import math
from pathlib import Path

import torch

from . import spec
from .checkpoint import BudgetLedger, atomic_json, checkpoint_validate, release_host_memory, restore_rng, sha256
from .identity import code_fingerprint
from .model import V10ActorCritic
from .ppo import PPOLearner
from .replay import TaskReservoir
from .runtime import append_json, collect_rollout, physical_contract, save_worker, seed_all
from .tasks import P1_STAIRS_FOCUS, allocate_roles

PROFILE = P1_STAIRS_FOCUS
MAX_ROUNDS = 250
SAVE_EVERY = 25
EARLY_CHECKPOINTS = (5, 10)


def _read(path):
    return json.loads(path.read_text())


def _load(path):
    return torch.load(path, map_location='cpu', weights_only=False, mmap=True)


def origin_manifest(checkpoint, approval, num_envs):
    receipt = _read(approval)
    source = Path(receipt['source'])
    checkpoint_sha = sha256(checkpoint)
    if checkpoint_sha != receipt['checkpoint_sha256'] or sha256(source) != receipt['result_sha256']:
        raise ValueError('P1 approval does not match the checkpoint and evaluation')
    result = _read(source)
    rows = result['results']
    if (not result['complete'] or result['model_sha256'] != checkpoint_sha
            or result['reference'] != 'candidate' or result['course'] != 'PPO' or result['suite'] != 'A'
            or not rows or len(rows) != result['planned_case_count'] or len(rows) != receipt['cases']
            or sum(row['passed'] for row in rows) != receipt['passed']):
        raise ValueError('P1 aggregate approval evidence differs')
    state = _load(checkpoint)
    if (state['course'] != 'P1' or state['rounds']['PPO'] != 250 or not state.get('keep')
            or not state['extra'].get('dagger_acceptance') or state['physical_sha256'] != result['physical_sha256']):
        raise ValueError('stair-focused warm-start requires the approved full P1 round 250')
    checkpoint_validate(state, num_envs=state['num_envs'], physical_sha256=result['physical_sha256'],
                        expected_code_sha256=result.get('model_code_sha256') or result['code_sha256'])
    return dict(schema='p1-focus-v1', profile=PROFILE, source=code_fingerprint(),
                base_checkpoint=str(checkpoint), base_checkpoint_sha256=checkpoint_sha,
                approval=str(approval), approval_sha256=sha256(approval), physical_sha256=state['physical_sha256'],
                num_envs=num_envs, allocated_roles=allocate_roles(num_envs, PROFILE),
                max_rounds=MAX_ROUNDS, save_every=SAVE_EVERY, early_checkpoints=list(EARLY_CHECKPOINTS),
                rollout=spec.ROLLOUT, seed=spec.SEED)


def _check_output(output, manifest):
    path = output/'manifest.json'
    if path.exists():
        if _read(path) != manifest:
            raise ValueError('P1 focus run manifest differs; use a separate output directory')
    elif output.exists() and any(p.name != 'focus.lock' for p in output.iterdir()):
        raise ValueError('P1 focus requires a new or matching output directory')


def _resume(output, manifest, run_id, ledger):
    latest = output/'latest.json'
    if not latest.exists():
        state = _load(Path(manifest['base_checkpoint']))
        if 'initial_weights' in manifest:
            path = Path(manifest['initial_weights'])
            if sha256(path) != manifest['initial_weights_sha256']:
                raise ValueError('imported weights changed')
            state['model'] = _load(path)['model']
            state['rounds'] = dict(state['rounds'], PPO=0)
        return state, 0
    receipt = _read(latest)
    n = receipt['round']
    path = output/f'P1_focus_{n:06d}.pt'
    if not 1 <= n <= MAX_ROUNDS or sha256(path) != receipt['sha256']:
        raise ValueError('invalid P1 focus recovery checkpoint')
    state = _load(path)
    checkpoint_validate(state, num_envs=manifest['num_envs'], physical_sha256=manifest['physical_sha256'])
    if (state['course'] != 'P1' or state['rounds']['PPO'] != manifest.get('ppo_offset', 250)+n
            or state['extra']['p1_focus'] != dict(manifest_sha256=run_id, round=n)):
        raise ValueError('P1 focus checkpoint belongs to another run or round')
    ledger.assert_checkpoint_not_ahead(state['budgets'])
    return state, n


def _train(output, manifest, stop_round, device, on_checkpoint=None):
    from .env import V10Env
    run_id = sha256(output/'manifest.json')
    ledger = BudgetLedger(output/'learning_costs.jsonl')
    ledger.reconcile_uncertain()
    state, start = _resume(output, manifest, run_id, ledger)
    if stop_round < start:
        raise ValueError('requested stop precedes the saved round')
    if stop_round == start:
        return dict(round=start, checkpoint=str(output/f'P1_focus_{start:06d}.pt'))
    seed_all(spec.SEED)
    env = V10Env(num_envs=manifest['num_envs'], course='P1', seed=spec.SEED, device=device,
                 setup_enabled=True, p1_training_profile=PROFILE)
    try:
        physics = physical_contract(env)['sha256']
        if physics != manifest['physical_sha256']:
            raise ValueError('live P1 physical contract differs from the approved start')
        model = V10ActorCritic().to(device)
        model.load_state_dict(state['model'])
        model.set_phase('P1')
        keep = copy.deepcopy(model).eval().requires_grad_(False)
        keep.load_state_dict(state['keep'])
        learner = PPOLearner(model)
        if start or 'initial_weights' not in manifest:
            learner.load_state_dict(state['learner'])
        bank = TaskReservoir(state['reservoir']['capacity'])
        bank.take_state_dict(state.pop('reservoir'))
        if start:
            env.load_state_dict(state['env'])
        restore_rng(state['rng'])
        rounds = dict(state['rounds'])
        extra = dict(dagger_acceptance=state['extra']['dagger_acceptance'])
        del state
        release_host_memory()
        samples = env.num_envs * spec.ROLLOUT
        cap = MAX_ROUNDS * samples
        for n in range(start+1, stop_round+1):
            if ledger.totals().get('learning:PPO', 0) + samples > cap:
                raise RuntimeError('focus training sample budget exhausted, including interrupted rollouts')
            batch, stats = collect_rollout(env, model, None, phase='P1', ledger=ledger, budget_limit=cap)
            losses = learner.update(batch, keep, bank, 'P1')
            if not all(math.isfinite(value) for value in losses.values()):
                raise FloatingPointError('nonfinite focus PPO update')
            ledger.record_update(stats['rollout_id']+':update', 'PPO', stats['samples'])
            charged = ledger.totals()['learning:PPO']
            append_json(output/'updates.jsonl', dict(round=n, resumed_from=start, rollout_id=stats['rollout_id'],
                        total_samples_charged=charged, losses=losses,
                        focus_sampling=stats['focus_sampling'], per_task=stats['per_task']))
            del batch, stats
            release_host_memory()
            if n in EARLY_CHECKPOINTS or n % SAVE_EVERY == 0 or n == stop_round or charged + samples > cap:
                path = output/f'P1_focus_{n:06d}.pt'
                rounds['PPO'] = manifest.get('ppo_offset', 250)+n
                extra['p1_focus'] = dict(manifest_sha256=run_id, round=n)
                digest = save_worker(path, model, learner, bank, env, ledger, rounds, physics, keep, extra)
                atomic_json(output/'latest.json', dict(round=n, sha256=digest))
                # Synchronous child grading pauses this live environment without resetting it.
                if on_checkpoint is not None and on_checkpoint(n, path):
                    return dict(round=n, checkpoint=str(path))
        return dict(round=stop_round, checkpoint=str(path))
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--initial-weights', type=Path, help='Initialize actor and critic from a compatible external model with fresh Adam state')
    parser.add_argument('--approval', type=Path, required=True, help='Existing P2 aggregate_approval.json')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--num-envs', type=int, default=8096)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--stop-round', type=int, default=50, help='New PPO rounds relative to the approved start')
    parser.add_argument('--check', action='store_true', help='Validate inputs and plan without starting physics or writing')
    args = parser.parse_args(argv)
    if min(allocate_roles(args.num_envs, PROFILE).values()) < 1 or not 1 <= args.stop_round <= MAX_ROUNDS:
        parser.error(f'each task needs at least one environment and the new round must be in 1..{MAX_ROUNDS}')
    output = args.output_dir.resolve()
    manifest = origin_manifest(args.checkpoint.resolve(), args.approval.resolve(), args.num_envs)
    if args.initial_weights:
        path = args.initial_weights.resolve(strict=True)
        weights = _load(path)['model']
        V10ActorCritic().load_state_dict(weights, strict=True)
        if not all(torch.isfinite(t).all() for t in weights.values()):
            raise ValueError('nonfinite imported model')
        manifest.update(initial_weights=str(path), initial_weights_sha256=sha256(path), ppo_offset=0)
    _check_output(output, manifest)
    if args.check:
        print(json.dumps(dict(manifest=manifest, stop_round=args.stop_round, executed=False), indent=2))
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output/'focus.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _check_output(output, manifest)
        if not (output/'manifest.json').exists():
            atomic_json(output/'manifest.json', manifest)
        from scripts.run_main_with_watchdog import install_capture_guard
        install_capture_guard()
        print(json.dumps(_train(output, manifest, args.stop_round, args.device)), flush=True)


if __name__ == '__main__':
    main()
