"""Train the three robustness courses from a certified P1 checkpoint."""
import argparse
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import tempfile
import time
from dataclasses import asdict

import torch

from . import spec
from .checkpoint import BudgetLedger, atomic_json, release_host_memory, restore_rng, rng_state, sha256
from .identity import code_fingerprint
from .model import V10ActorCritic
from .ppo import PPOLearner
from .replay import TASKS, TaskReservoir
from .runtime import collect_rollout, seed_all

STAGE_LIMITS = {'A': 400, 'B': 500, 'C': 600}
GATE_INTERVAL = 100
DIAGNOSTIC_ROUNDS = (0, 5, 10, 25)
SCHEMA = 'a2-p2-ppo-v1'


def _save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _read(path):
    return json.loads(path.read_text())


def _write_once(path, row):
    if path.exists():
        if _read(path) != row:
            raise ValueError(f'P2 run provenance changed: {path}')
    else:
        atomic_json(path, row)


def _load(path):
    return torch.load(path, weights_only=False, map_location='cpu', mmap=True)


def _start_models(path, device, seed):
    p1 = _load(path)
    if p1['course'] != 'P1' or not p1['rounds'].get('PPO'):
        raise ValueError('P2 warm-start requires completed P1 learning state')
    model = V10ActorCritic().to(device)
    model.load_state_dict(p1['model'], strict=True)
    baseline = copy.deepcopy(model).eval().requires_grad_(False)
    model.set_phase('P1')
    learner = PPOLearner(model, seed=seed)
    # The accepted run owns the immutable, balanced replay observations. Only
    # our sampler RNG changes, so P2 checkpoints reference the certified source.
    bank = TaskReservoir(capacity=p1['reservoir']['capacity'], seed=seed)
    bank.take_state_dict(p1['reservoir'])
    if any(bank.seen[role] < 1 for role in TASKS):
        raise ValueError('P1 retention replay lacks a task')
    bank.rng.manual_seed(seed)
    return model, baseline, learner, bank


def _export(model, checkpoint, directory, p1, final_gate):
    directory.mkdir(parents=True, exist_ok=True)
    actor = copy.deepcopy(model.actor).to('cpu').eval().requires_grad_(False)
    example = dict(proprio=torch.zeros(1, 45), history=torch.zeros(1, 5, 45),
                   heightmap=torch.zeros(1, 3, 40, 30), route_error=torch.zeros(1, 3))
    traced = torch.jit.trace(actor, (example,), strict=True)
    with tempfile.NamedTemporaryFile(dir=directory, suffix='.pt', delete=False) as f:
        temp = Path(f.name)
    try:
        traced.save(str(temp))
        restored = torch.jit.load(str(temp))
        generator = torch.Generator().manual_seed(217)
        batch = {key: torch.randn((3, *x.shape[1:]), generator=generator) for key, x in example.items()}
        torch.testing.assert_close(restored(batch), actor(batch))
        os.replace(temp, directory/'student_actor.pt')
    finally:
        temp.unlink(missing_ok=True)
    contract = dict(schema=SCHEMA, architecture=model.architecture_version,
                    checkpoint_sha256=sha256(checkpoint), actor_sha256=sha256(directory/'student_actor.pt'),
                    p1_checkpoint_sha256=p1, final_gate_sha256=sha256(final_gate),
                    control_dt=.02, physics_dt=.005, map_refresh_steps=5, history_frames=5,
                    inputs={key: list(x.shape[1:]) for key, x in example.items()},
                    action=dict(dimension=12, scale=.25, target='q0 + .25 * action', clip=None),
                    joint_order=[f'{leg}_{joint}' for leg in ('FL','FR','RL','RR') for joint in ('hip','thigh','calf')],
                    proprio_order='angular_velocity3 projected_gravity3 command3 relative_joint_pos12 joint_velocity12 previous_issued_action12',
                    proprio_timing='most recent delivered sensor sample; command and previous issued target use control time',
                    history='five consecutive delivered proprio observations, oldest first',
                    heightmap='capture-frame height, validity, age since capture divided by 0.5s and clipped to [0,1]; invalid cell [0,0,1]',
                    route='clip(local_y/.20,-4,4), sin(yaw_error), cos(yaw_error)',
                    deployment_delay='consume timestamped hardware observations; do not add simulated delays at deployment',
                    teacher_runtime=False)
    atomic_json(directory/'contract.json', contract)
    return contract


def _next_after_gate(stage, rounds, passed):
    if passed:
        if stage == 'C':
            return stage, rounds, 'final'
        return {'A':'B', 'B':'C'}[stage], 0, 'train'
    if rounds == STAGE_LIMITS[stage]:
        return stage, rounds, 'exhausted'
    return stage, rounds, 'train'


def _sample_update(env, model, baseline, learner, bank, *, ledger=None, stage='C', cap=None):
    batch, stats = collect_rollout(env, model, None, phase='P1', ledger=ledger,
                                   kind=f'P2-{stage}', budget_limit=cap)
    losses = learner.update(batch, baseline, bank, 'P1')
    if not all(math.isfinite(value) for value in losses.values()):
        raise FloatingPointError('P2 optimizer reported nonfinite metrics')
    return dict(losses=losses, rollout_id=stats['rollout_id'], samples=stats['samples'],
                per_task={task: {key: row[key] for key in ('collected_samples', 'completed_episodes', 'failures')}
                          for task, row in stats['per_task'].items()})


def _preflight(path, manifest, device, output, config):
    from .p2_env import P2Env
    from .resources import ResourceMonitor
    destination = output/'preflight.json'
    if destination.exists():
        report = _read(destination)
        if report.get('manifest_sha256') != sha256(output/'manifest.json') or not report.get('passed'):
            raise ValueError('P2 preflight belongs to another configuration')
        return
    seed_all(manifest['seed'])
    start = time.monotonic()
    free_before, total = torch.cuda.mem_get_info(device)
    with ResourceMonitor(device) as monitor:
        model, baseline, learner, bank = _start_models(path, device, manifest['seed'])
        env = P2Env(num_envs=manifest['num_envs'], seed=manifest['seed'], stage='C', mode='train', device=device, config=config)
        try:
            t = time.monotonic()
            update = _sample_update(env, model, baseline, learner, bank)
            torch.cuda.synchronize(device)
            duration = time.monotonic() - t
            free_after, _ = torch.cuda.mem_get_info(device)
        finally:
            env.close()
    del env, model, baseline, learner, bank
    release_host_memory()
    torch.cuda.empty_cache()
    atomic_json(destination, dict(passed=True, manifest_sha256=sha256(output/'manifest.json'),
                                  stage='C', samples=update['samples'], losses=update['losses'],
                                  total_seconds=time.monotonic()-start, rollout_and_update_seconds=duration,
                                  samples_per_second=update['samples']/duration, gpu_total_bytes=total,
                                  free_bytes_before=free_before, free_bytes_after=free_after,
                                  resource_report=monitor.summary()))


def _publish_update(output, progress, ledger):
    row = progress['last_update']
    if row is not None:
        ledger.record_update(row['rollout_id']+':update', 'PPO', row['samples'], kind='P2-'+row['stage'])
        _write_once(output/'updates'/f'{row["total_round"]:06d}.json', row)


def _snapshot(path, run_id, model, learner, bank, progress):
    _save(path, dict(schema=SCHEMA, manifest_sha256=run_id, model=model.state_dict(),
                     optimizer=learner.state_dict(), sampler_rng=bank.rng.get_state(), rng=rng_state(),
                     progress=progress))


def _diagnostic(output, run_id, latest, rounds, model, baseline, config, device, eval_n):
    from .p2_eval import evaluate_diagnostic
    path = output/'diagnostics'/f'{rounds:06d}.json'
    checkpoint_sha = sha256(latest)
    if path.exists():
        report = _read(path)
        if report['checkpoint_sha256'] != checkpoint_sha or report['manifest_sha256'] != run_id:
            raise ValueError('cached P2 diagnostic differs from the committed round')
        return
    state = rng_state()
    try:
        report = evaluate_diagnostic(model, baseline, config, device, eval_n, output/'eval_cache', rounds)
    finally:
        restore_rng(state)
    atomic_json(path, dict(report, checkpoint_sha256=checkpoint_sha, manifest_sha256=run_id))


def _evaluate(output, stage, final, model, baseline, context, device, eval_n, gate_dir, config):
    from .p2_eval import evaluate_gate
    # Camera, randomization and evaluation seeds are independent of the next training update.
    generator_state = rng_state()
    try:
        result = evaluate_gate(actor=model, baseline=baseline, stage=stage, final=final, device=device,
                               num_envs=eval_n, output_dir=gate_dir/('final' if final else 'development'), config=config,
                               p1_root=context['p1_root'], cache_dir=output/'eval_cache')
    finally:
        restore_rng(generator_state)
    if not isinstance(result['passed'], bool) or not math.isfinite(result['score']):
        raise ValueError('invalid P2 gate verdict')
    return result


def _terminal(output, manifest_sha, progress, model, context):
    passed = progress['phase'] == 'passed'
    report = dict(passed=passed, manifest_sha256=manifest_sha, stage=progress['stage'],
                  total_round=progress['total_round'], status=progress['phase'], best=progress['best'],
                  last_gate=progress.get('last_gate'), reason=progress.get('reason'))
    if passed:
        candidate = Path(progress['last_gate']['checkpoint'])
        final = Path(progress['last_gate']['report'])
        if sha256(candidate) != progress['last_gate']['sha256'] or not _read(final)['passed']:
            raise ValueError('P2 final acceptance or checkpoint differs')
        contract = _export(model, candidate, output/'deployment', context['checkpoint_sha256'], final)
        report.update(actor_sha256=contract['actor_sha256'], checkpoint=str(candidate))
    atomic_json(output/'result.json', report)
    return passed


def train(checkpoint, output, context, *, device='cuda:0', num_envs=8096, eval_n=100, seed=42, config_path=None):
    from .p2_env import P2Env, STAGES
    curriculum = STAGES
    if config_path is not None:
        from .p2_env import load_stages
        curriculum = load_stages(config_path)
    checkpoint = Path(checkpoint).resolve()
    output = Path(output).resolve()
    if num_envs < 10 or eval_n < 1:
        raise ValueError('P2 needs at least ten training environments and a positive evaluation batch size')
    manifest = dict(schema=SCHEMA, source=code_fingerprint(), p1_checkpoint=str(checkpoint),
                    p1_sha256=context['checkpoint_sha256'], certificate_sha256=context['certificate_sha256'],
                    acceptance_event=context['acceptance_event'], seed=seed, num_envs=num_envs,
                    eval_batch=eval_n, rollout=spec.ROLLOUT, round_limits=STAGE_LIMITS,
                    gate_interval=GATE_INTERVAL, diagnostic_rounds=DIAGNOSTIC_ROUNDS, curriculum={k:asdict(v) for k,v in curriculum.items()})
    # Normalize tuples from dataclasses to their persisted JSON form.
    _write_once(output/'manifest.json', json.loads(json.dumps(manifest)))
    run_id = sha256(output/'manifest.json')
    if (output/'result.json').exists():
        result = _read(output/'result.json')
        if result.get('manifest_sha256') != run_id:
            raise ValueError('existing P2 result belongs to a different run')
        return result['passed']

    _preflight(checkpoint, manifest, device, output, curriculum['C'])
    seed_all(seed)
    model, baseline, learner, bank = _start_models(checkpoint, device, seed)
    ledger = BudgetLedger(output/'training_costs.jsonl')
    ledger.reconcile_uncertain()
    latest = output/'latest.pt'
    if latest.exists():
        payload = _load(latest)
        if payload['manifest_sha256'] != run_id or payload['schema'] != SCHEMA:
            raise ValueError('P2 resume identity changed')
        model.load_state_dict(payload['model'], strict=True)
        learner.load_state_dict(payload['optimizer'])
        bank.rng.set_state(payload['sampler_rng'])
        progress = payload['progress']
        restore_rng(payload['rng'])
        del payload
    else:
        progress = dict(stage='A', phase='train', round=0, total_round=0, best={},
                        last_update=None, env_state=None)
        _snapshot(latest, run_id, model, learner, bank, progress)
    _publish_update(output, progress, ledger)
    env = None
    try:
        while progress['phase'] in ('train','gate','final'):
            stage, phase = progress['stage'], progress['phase']
            if phase == 'train':
                if stage == 'A' and progress['round'] in DIAGNOSTIC_ROUNDS:
                    _diagnostic(output, run_id, latest, progress['round'], model, baseline,
                                curriculum[stage], device, eval_n)
                cap = STAGE_LIMITS[stage] * num_envs * spec.ROLLOUT
                charged = ledger.totals().get('P2-'+stage+':PPO', 0)
                if charged + num_envs * spec.ROLLOUT > cap:
                    progress.update(phase='exhausted', reason='stage physical budget exhausted')
                    _snapshot(latest, run_id, model, learner, bank, progress)
                    continue
                if env is None:
                    # Resume at a fresh episode. Role cursors, episode counters and
                    # random streams continue; delayed observations never cross resets.
                    previous_rng = rng_state()
                    env = P2Env(stage=stage, mode='train', num_envs=num_envs, device=device, seed=seed,
                                config=curriculum[stage])
                    if progress['env_state'] is not None:
                        env.load_state_dict(progress['env_state'])
                    restore_rng(previous_rng)
                row = _sample_update(env, model, baseline, learner, bank, ledger=ledger, stage=stage, cap=cap)
                progress['round'] += 1
                progress['total_round'] += 1
                row.update(stage=stage, round=progress['round'], total_round=progress['total_round'])
                progress.update(last_update=row, env_state=env.state_dict())
                if progress['round'] % GATE_INTERVAL == 0:
                    progress['phase'] = 'gate'
                _snapshot(latest, run_id, model, learner, bank, progress)
                _publish_update(output, progress, ledger)
                print(json.dumps(row), flush=True)
                continue

            if env is not None:
                env.close()
                env = None
                release_host_memory()
                torch.cuda.empty_cache()
            gate_dir = output/'gates'/stage/f'{progress["round"]:06d}'
            gate_dir.mkdir(parents=True, exist_ok=True)
            candidate = gate_dir/'candidate.pt'
            if not candidate.exists():
                os.link(latest, candidate)
            digest = sha256(candidate)
            # The candidate is linked from the committed gate boundary; final
            # grading uses the same candidate that qualified at the C gate.
            if phase == 'gate' and digest != sha256(latest):
                raise ValueError('gate candidate differs from latest committed round')
            if phase == 'final' and digest != progress['last_gate']['sha256']:
                raise ValueError('final candidate changed since qualifying gate')
            report_path = gate_dir/(phase+'_result.json')
            if report_path.exists():
                result = _read(report_path)
                if result['checkpoint_sha256'] != digest or result['manifest_sha256'] != run_id:
                    raise ValueError('cached gate does not match candidate and curriculum')
            else:
                result = _evaluate(output, stage, phase=='final', model, baseline, context, device, eval_n,
                                   gate_dir, curriculum[stage])
                result = dict(result, checkpoint_sha256=digest, manifest_sha256=run_id)
                atomic_json(report_path, result)
            record = dict(checkpoint=str(candidate), sha256=digest, report=str(report_path), score=result['score'])
            progress['last_gate'] = record
            if phase == 'final':
                progress['phase'] = 'passed' if result['passed'] else 'final_failed'
            else:
                if stage not in progress['best'] or record['score'] > progress['best'][stage]['score']:
                    progress['best'][stage] = record
                next_stage, stage_round, next_phase = _next_after_gate(stage, progress['round'], result['passed'])
                if next_stage != stage:
                    progress['env_state'] = None
                progress.update(stage=next_stage, round=stage_round, phase=next_phase)
            _snapshot(latest, run_id, model, learner, bank, progress)
        return _terminal(output, run_id, progress, model, context)
    finally:
        if env is not None:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-envs', type=int, default=8096)
    parser.add_argument('--eval-batch', type=int, default=100)
    parser.add_argument('--config', type=Path, help='JSON dynamics, latency and map error profiles keyed by A, B and C')
    parser.add_argument('--approved-aggregate-result', type=Path,
                        help='Operator-approved completed P1 evaluation for this checkpoint')
    args = parser.parse_args()
    from .p2_handoff import verify_accepted
    from scripts.run_main_with_watchdog import install_capture_guard
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/'train.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checkpoint = args.checkpoint.resolve()
        if args.approved_aggregate_result:
            result_path = args.approved_aggregate_result.resolve()
            result = _read(result_path)
            digest = sha256(checkpoint)
            rows = result['results']
            if (not result['complete'] or result['model_sha256'] != digest
                    or result['reference'] != 'candidate' or not rows
                    or len(rows) != result['planned_case_count']):
                raise ValueError('Incomplete or mismatched P1 evaluation')
            receipt = args.output_dir / 'aggregate_approval.json'
            _write_once(receipt, dict(source=str(result_path), result_sha256=sha256(result_path),
                                      checkpoint_sha256=digest, cases=len(rows),
                                      passed=sum(row['passed'] for row in rows)))
            context = dict(p1_root=str(checkpoint.parents[2]), checkpoint_sha256=digest,
                           certificate_sha256=None, acceptance_event='operator_aggregate:' + sha256(receipt))
        else:
            context = verify_accepted(checkpoint)
        install_capture_guard()
        passed = train(args.checkpoint, args.output_dir, context, device=args.device,
                       num_envs=args.num_envs, eval_n=args.eval_batch, config_path=args.config)
    return 0 if passed else 2


if __name__ == '__main__':
    raise SystemExit(main())
