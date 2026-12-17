"""Train the three robustness courses from a certified P1 checkpoint."""
import argparse
from collections import Counter
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass

import torch

from . import spec
from .checkpoint import BudgetLedger, atomic_json, release_host_memory, restore_rng, rng_state, sha256
from .identity import code_fingerprint
from .model import V10ActorCritic
from .ppo import PPOLearner
from .p2_replay import RetentionSampler
from .replay import TASKS, TaskReservoir
from .runtime import collect_rollout, seed_all

STAGE_LIMITS = {'A': 400, 'B': 500, 'C': 600}
GATE_INTERVAL = 100
NARROW_INTERVAL = 25
DIAGNOSTIC_ROUNDS = (0, 5, 10, 25)
SCHEMA = 'a2-p2-ppo-v2'
REFERENCE_ENVS = 8096
DEFAULT_ENVS = 4096
ROLLBACK_LIMIT = 2
MAX_SCORE_DROP = .08
MIN_RETENTION = .92


@dataclass(frozen=True)
class P2Tuning:
    lr: float = 7.5e-6
    entropy_coef: float = 0.
    init_std: float = .10
    max_std: float = .15
    keep_coef: float = 2.

    def __post_init__(self):
        if (not all(math.isfinite(x) for x in asdict(self).values()) or self.lr <= 0
                or min(self.entropy_coef, self.keep_coef) < 0 or not .05 <= self.init_std <= self.max_std):
            raise ValueError('require finite PPO settings, lr > 0, nonnegative coefficients and .05 <= init_std <= max_std')


def schedule(num_envs):
    # Round cumulative sample thresholds up, but never exceed the physical cap.
    def aligned(n):
        return math.ceil(n * REFERENCE_ENVS / num_envs)
    limits = {s: n * REFERENCE_ENVS // num_envs for s, n in STAGE_LIMITS.items()}
    if min(limits.values()) < 1:
        raise ValueError('not enough physical budget for a full rollout')
    gates = {s: list(range(GATE_INTERVAL, limit, GATE_INTERVAL)) + [limit] for s, limit in limits.items()}
    return limits, gates, sorted({aligned(n) for n in DIAGNOSTIC_ROUNDS})


def _worker(output, device, kind, *args):
    cmd = [sys.executable, '-u', '-m', 'src.tasks.velocity.v10.p2_worker',
           str(output), str(device), sha256(output/'manifest.json'), kind, *map(str, args)]
    print(f'P2 {kind} {args} starting', flush=True)
    # Training and diagnostics stay on their original snapshot. Gate upgrades
    # require an explicit release bound to this run and a frozen code digest.
    release = output/'eval_release.json'
    if kind in ('gate', 'final') and release.exists():
        record = _read(release)
        root = output/'evaluator'
        if record['manifest_sha256'] != sha256(output/'manifest.json') or record['source'] != code_fingerprint(root):
            raise ValueError('unverified P2 evaluator release')
        subprocess.run(cmd, check=True, cwd=root)
    else:
        subprocess.run(cmd, check=True)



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


def _warm_source(candidate, p1_sha256):
    """Only import a graded candidate bound to this P1. Never inherit the old run budget."""
    path = Path(candidate).resolve()
    if path.name != 'candidate.pt' or path.parents[2].name != 'gates':
        raise ValueError('expected a P2 gates/<stage>/<round>/candidate.pt')
    manifest = path.parents[3] / 'manifest.json'
    receipt = _read(path.with_name('gate_result.json'))
    run_id, digest = sha256(manifest), sha256(path)
    if (_read(manifest)['p1_sha256'] != p1_sha256 or receipt['manifest_sha256'] != run_id
            or receipt['checkpoint_sha256'] != digest or receipt['stage'] != path.parent.parent.name):
        raise ValueError('P2 warm start differs from P1 or gate receipt')
    return dict(path=str(path), sha256=digest, manifest_sha256=run_id,
                stage=receipt['stage'], round=int(path.parent.name))


def _start_models(path, device, seed, tuning=P2Tuning(), warm=None):
    p1 = _load(path)
    if p1['course'] != 'P1' or not p1['rounds'].get('PPO'):
        raise ValueError('P2 warm-start requires completed P1 learning state')
    model = V10ActorCritic().to(device)
    model.load_state_dict(p1['model'], strict=True)
    baseline = copy.deepcopy(model).eval().requires_grad_(False)
    if warm:
        source = Path(warm['path'])
        if sha256(source) != warm['sha256']:
            raise ValueError('P2 warm start checkpoint changed')
        state = _load(source)
        if (state['schema'] != SCHEMA or state['manifest_sha256'] != warm['manifest_sha256']
                or state['progress']['stage'] != warm['stage'] or state['progress']['round'] != warm['round']):
            raise ValueError('incompatible P2 warm start')
        model.load_state_dict(state['model'], strict=True)
    model.set_phase('P1')
    with torch.no_grad():
        model.std.fill_(tuning.init_std)
    learner = PPOLearner(model, seed=seed, lr=tuning.lr, entropy_coef=tuning.entropy_coef,
                         keep_coef=tuning.keep_coef, max_std=tuning.max_std)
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


def _next_after_gate(stage, rounds, passed, limits=None):
    if passed:
        if stage == 'C':
            return stage, rounds, 'final'
        return {'A':'B', 'B':'C'}[stage], 0, 'train'
    if rounds == (limits or STAGE_LIMITS)[stage]:
        return stage, rounds, 'exhausted'
    return stage, rounds, 'train'


def _sample_update(env, model, baseline, learner, bank, *, ledger=None, stage='C', cap=None):
    retention = RetentionSampler(bank)
    batch, stats = collect_rollout(env, model, None, phase='P1', ledger=ledger,
                                   kind=f'P2-{stage}', budget_limit=cap, action_distribution=learner.action_distribution,
                                   before_step=retention.before_step)
    pools = retention.bind(batch)
    losses = learner.update(batch, baseline, retention, 'P1')
    if not all(math.isfinite(value) for value in losses.values()):
        raise FloatingPointError('P2 optimizer reported nonfinite metrics')
    # A completed episode can fail a quality window without a physical timeout.
    timeouts = Counter(e['task'] for e in stats['episodes'] if e['timeout'])
    std = model.std.detach()
    if not torch.isfinite(std).all() or (std < .05).any() or (std > learner.max_std).any():
        raise FloatingPointError('P2 action std outside configured bounds')
    return dict(losses=losses, retention_pools=pools, lr=learner.lr, std_min=std.min().item(), std_mean=std.mean().item(),
                std_max=std.max().item(), focus_sampling=stats['focus_sampling'], rollout_id=stats['rollout_id'], samples=stats['samples'],
                per_task={task: dict(collected_samples=row['collected_samples'], completed_episodes=row['completed_episodes'],
                                     failures=row['failures'], timeouts=timeouts[task])
                          for task, row in stats['per_task'].items()})


def _preflight(output, device):
    path = output/'preflight.json'
    if not path.exists():
        _worker(output, device, 'preflight')
    report = _read(path)
    if (report['manifest_sha256'] != sha256(output/'manifest.json') or not report['passed']
            or len(report['cycles']) != 3):
        raise ValueError('incomplete or mismatched P2 preflight')


def _publish_update(output, progress, ledger):
    row = progress['last_update']
    if row is not None:
        ledger.record_update(row['rollout_id']+':update', 'PPO', row['samples'], kind='P2-'+row['stage'])
        _write_once(output/'updates'/f'{row["total_round"]:06d}.json', row)


def _snapshot(path, run_id, model, learner, bank, progress):
    _save(path, dict(schema=SCHEMA, manifest_sha256=run_id, model=model.state_dict(),
                     optimizer=learner.state_dict(), sampler_rng=bank.rng.get_state(), rng=rng_state(),
                     progress=progress))


def _diagnostic(output, run_id, latest, rounds, device):
    path = output/'diagnostics'/f'{rounds:06d}.json'
    digest = sha256(latest)
    if not path.exists():
        _worker(output, device, 'diagnostic', rounds, digest)
    report = _read(path)
    if report['checkpoint_sha256'] != digest or report['manifest_sha256'] != run_id:
        raise ValueError('cached P2 diagnostic differs from the committed round')


def _narrow_check(output, run_id, latest, stage, rounds, device):
    path = output/'diagnostics'/'narrow'/stage/f'{rounds:06d}.json'
    digest = sha256(latest)
    if not path.exists():
        _worker(output, device, 'narrow', stage, rounds, digest)
    report = _read(path)
    if (report['checkpoint_sha256'] != digest or report['manifest_sha256'] != run_id
            or report['stage'] != stage or report['round'] != rounds):
        raise ValueError('cached narrow diagnostic differs from the committed round')


def _evaluate(output, stage, final, device, gate_dir, digest):
    _worker(output, device, 'final' if final else 'gate', stage, gate_dir, digest)
    result = _read(gate_dir/('final' if final else 'development')/'evaluation.json')
    if not isinstance(result['passed'], bool) or not math.isfinite(result['score']):
        raise ValueError('invalid P2 gate verdict')
    return result


def _record_gate(progress, record, passed, model, learner, run_id):
    """Only rewind weights. Keep RNG streams, episode state and charged rounds current."""
    stage = progress['stage']
    best = progress['best'].get(stage)
    rate = record['nominal_retention_rate']
    if not 0 <= rate <= 1 or not 0 <= record['score'] <= 1:
        raise ValueError('invalid gate score or nominal retention')
    reasons = []
    if best and not passed:
        if best['score'] - record['score'] > MAX_SCORE_DROP + 1e-12:
            reasons.append('score_drop')
        if rate < MIN_RETENTION:
            reasons.append('nominal_retention')
    if not reasons:
        if best is None or record['score'] > best['score']:
            progress['best'][stage] = record
        return None
    events = progress['rollbacks']
    if sum(e['stage'] == stage and e['best_round'] == best['round'] for e in events) >= ROLLBACK_LIMIT:
        return None
    source = Path(best['checkpoint'])
    if sha256(source) != best['sha256']:
        raise ValueError('rollback checkpoint digest changed')
    state = _load(source)
    if (state['schema'] != SCHEMA or state['manifest_sha256'] != run_id
            or state['progress']['stage'] != stage or state['progress']['round'] != best['round']):
        raise ValueError('rollback checkpoint does not match stage or run')
    model.load_state_dict(state['model'], strict=True)
    old_lr = learner.lr
    learner.reset_optimizer(old_lr * .5)
    event = dict(stage=stage, round=progress['round'], total_round=progress['total_round'],
                 reasons=reasons, score=record['score'], nominal_retention_rate=rate,
                 best_round=best['round'], best_score=best['score'], best_sha256=best['sha256'],
                 candidate_sha256=record['sha256'], old_lr=old_lr, lr=learner.lr)
    events.append(event)
    return event


def _terminal(output, manifest_sha, progress, model, context):
    passed = progress['phase'] == 'passed'
    report = dict(passed=passed, manifest_sha256=manifest_sha, stage=progress['stage'],
                  total_round=progress['total_round'], status=progress['phase'], best=progress['best'], rollbacks=progress['rollbacks'],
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


def train(checkpoint, output, context, *, device='cuda:0', num_envs=DEFAULT_ENVS, eval_n=1024, seed=42, config_path=None,
          tuning=P2Tuning(), warm_start_p2=None, evaluate_only=False):
    from .p2_env import P2Env, STAGES
    curriculum = STAGES
    if config_path is not None:
        from .p2_env import load_stages
        curriculum = load_stages(config_path)
    checkpoint = Path(checkpoint).resolve()
    output = Path(output).resolve()
    if num_envs < 10 or eval_n < 1:
        raise ValueError('P2 needs at least ten training environments and a positive evaluation batch size')
    limits, gates, diagnostics = schedule(num_envs)
    warm = _warm_source(warm_start_p2, context['checkpoint_sha256']) if warm_start_p2 else None
    if evaluate_only and not warm:
        raise ValueError('paired zero-update evaluation requires a P2 candidate')
    focus = context.get('focus')
    manifest = dict(p1_root=str(context['p1_root']), focus=focus, schema=SCHEMA, source=code_fingerprint(), p1_checkpoint=str(checkpoint),
                    p1_sha256=context['checkpoint_sha256'], warm_start_p2=warm, certificate_sha256=context['certificate_sha256'],
                    acceptance_event=context['acceptance_event'], seed=seed, num_envs=num_envs,
                    tuning=asdict(tuning), rollback=dict(max_per_best=ROLLBACK_LIMIT, lr_factor=.5,
                                                        max_score_drop=MAX_SCORE_DROP, min_retention=MIN_RETENTION),
                    eval_batch=eval_n, rollout=spec.ROLLOUT, round_limits=limits,
                    gate_rounds=gates, diagnostic_rounds=diagnostics, narrow_interval=NARROW_INTERVAL,
                    curriculum={k:asdict(v) for k,v in curriculum.items()})
    # Normalize tuples from dataclasses to their persisted JSON form.
    _write_once(output/'manifest.json', json.loads(json.dumps(manifest)))
    run_id = sha256(output/'manifest.json')
    if evaluate_only and (output/'gates/A/000000/gate_result.json').exists():
        gate = output/'gates/A/000000'
        report = _read(gate/'gate_result.json')
        if report['manifest_sha256'] != run_id or report['checkpoint_sha256'] != sha256(gate/'candidate.pt'):
            raise ValueError('cached round-zero gate has a different run or candidate')
        print(f"Paired round-zero gate passed={report['passed']} score={report['score']}", flush=True)
        return True
    if (output/'result.json').exists():
        result = _read(output/'result.json')
        if result.get('manifest_sha256') != run_id:
            raise ValueError('existing P2 result belongs to a different run')
        return result['passed']

    if not evaluate_only:
        _preflight(output, device)
    seed_all(seed)
    model, baseline, learner, bank = _start_models(checkpoint, device, seed, tuning, warm)
    ledger = BudgetLedger(output/'training_costs.jsonl')
    if not evaluate_only:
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
        progress = dict(stage='A', phase='gate' if warm else 'train', round=0, total_round=0, best={}, rollbacks=[],
                        last_update=None, env_state=None)
        _snapshot(latest, run_id, model, learner, bank, progress)
    _publish_update(output, progress, ledger)
    env = None
    try:
        while progress['phase'] in ('train','gate','final'):
            stage, phase = progress['stage'], progress['phase']
            if evaluate_only and (stage != 'A' or phase != 'gate' or progress['round'] != 0):
                raise ValueError('missing round-zero gate for an existing run')
            rounds = progress['round']
            # At a gate, measure the candidate before any rollback or transition.
            if rounds and rounds % NARROW_INTERVAL == 0 and (
                    phase == 'gate' or (phase == 'train' and rounds not in gates[stage])):
                _narrow_check(output, run_id, latest, stage, rounds, device)
            if phase == 'train':
                if stage == 'A' and progress['round'] in diagnostics:
                    _diagnostic(output, run_id, latest, progress['round'], device)
                cap = limits[stage] * num_envs * spec.ROLLOUT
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
                                config=curriculum[stage], max_stairs=focus and focus['max_stairs'])
                    if progress['env_state'] is not None:
                        env.load_state_dict(progress['env_state'])
                    restore_rng(previous_rng)
                row = _sample_update(env, model, baseline, learner, bank, ledger=ledger, stage=stage, cap=cap)
                progress['round'] += 1
                progress['total_round'] += 1
                row.update(stage=stage, round=progress['round'], total_round=progress['total_round'])
                progress.update(last_update=row, env_state=env.state_dict())
                if progress['round'] in gates[stage]:
                    progress['phase'] = 'gate'
                _snapshot(latest, run_id, model, learner, bank, progress)
                _publish_update(output, progress, ledger)
                print(json.dumps(row), flush=True)
                continue

            # Pause the resident trainer. Each evaluator owns a disposable CUDA context.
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
                result = _evaluate(output, stage, phase=='final', device, gate_dir, digest)
                result = dict(result, checkpoint_sha256=digest, manifest_sha256=run_id)
                atomic_json(report_path, result)
            record = dict(checkpoint=str(candidate), sha256=digest, report=str(report_path), score=result['score'],
                          round=progress['round'], nominal_retention_rate=result['nominal_retention_rate'])
            rollback = None
            progress['last_gate'] = record
            if phase == 'final':
                progress['phase'] = 'passed' if result['passed'] else 'final_failed'
            else:
                rollback = _record_gate(progress, record, result['passed'], model, learner, run_id)
                next_stage, stage_round, next_phase = _next_after_gate(stage, progress['round'], result['passed'], limits)
                if next_stage != stage:
                    if env is not None:
                        env.close()
                        env = None
                        release_host_memory()
                        torch.cuda.empty_cache()
                    progress['env_state'] = None
                progress.update(stage=next_stage, round=stage_round, phase=next_phase)
            _snapshot(latest, run_id, model, learner, bank, progress)
            if evaluate_only:
                return True  # Successful comparison. Gate verdict is in the report.
            if rollback:
                print(json.dumps(dict(event='rollback', **rollback)), flush=True)
        return _terminal(output, run_id, progress, model, context)
    finally:
        if env is not None:
            env.close()


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--warm-start-p2', type=Path,
                        help='Graded candidate.pt from the same P1, evaluated at A round zero before any training')
    parser.add_argument('--evaluate-only', action='store_true',
                        help='Stop after the paired P1/P2 round-zero gate. Omit on resume to train.')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-envs', type=int, default=DEFAULT_ENVS)
    parser.add_argument('--eval-num-envs', '--eval-batch', dest='eval_batch', type=int, default=1024)
    parser.add_argument('--config', type=Path, help='JSON dynamics, latency and map error profiles keyed by A, B and C')
    parser.add_argument('--lr', type=float, default=P2Tuning.lr)
    parser.add_argument('--entropy-coef', type=float, default=P2Tuning.entropy_coef)
    parser.add_argument('--init-std', type=float, default=P2Tuning.init_std)
    parser.add_argument('--max-std', type=float, default=P2Tuning.max_std)
    parser.add_argument('--keep-coef', type=float, default=P2Tuning.keep_coef)
    acceptance = parser.add_mutually_exclusive_group()
    acceptance.add_argument('--approved-focus-ab', type=Path,
                            help='Explicitly waive P1 FINAL using complete focused A and B reports under this run')
    acceptance.add_argument('--focus-certificate', type=Path)
    acceptance.add_argument('--approved-aggregate-result', type=Path,
                        help='Operator-approved completed P1 evaluation for this checkpoint')
    args = parser.parse_args(argv)
    if args.evaluate_only and not args.warm_start_p2:
        parser.error('--evaluate-only requires --warm-start-p2')
    try:
        tuning = P2Tuning(**{key: getattr(args, key) for key in asdict(P2Tuning())})
    except ValueError as error:
        parser.error(str(error))
    return args, tuning


def main():
    args, tuning = _parse_args()
    from .p2_handoff import verify_accepted, verify_focus
    from scripts.run_main_with_watchdog import install_capture_guard
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/'train.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checkpoint = args.checkpoint.resolve()
        if args.approved_focus_ab:
            from .p2_handoff import approve_focus_ab
            context = approve_focus_ab(checkpoint, args.approved_focus_ab, args.output_dir)
        elif args.focus_certificate:
            context = verify_focus(checkpoint, args.focus_certificate)
        elif args.approved_aggregate_result:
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
                       num_envs=args.num_envs, eval_n=args.eval_batch, config_path=args.config, tuning=tuning,
                       warm_start_p2=args.warm_start_p2, evaluate_only=args.evaluate_only)
    return 0 if passed else 2


if __name__ == '__main__':
    raise SystemExit(main())
