"""Independent S1 run orchestration; every executed sample remains charged."""
import json
from pathlib import Path
import time
import uuid

import torch

from src.tasks.velocity.v10.checkpoint import (
    BudgetLedger, atomic_json, release_host_memory, restore_rng, rng_state,
    state_fingerprint, sha256,
)
from src.tasks.velocity.v10.runtime import seed_all
from .resources import ResourceMonitor
from .state import (
    bind_run, identity, load_checkpoint, point_checkpoint, save_checkpoint, recover_latest,
)


def emit(event, **values):
    row = dict(event=event, time=time.time(), **values)
    print(json.dumps(row, ensure_ascii=False, default=str), flush=True)
    return row


def _restore(state, model, learner, env):
    model.load_state_dict(state['model'], strict=True)
    learner.load_state_dict(state['learner'])
    env.load_state_dict(state['env'])
    # Environment restoration intentionally starts new physical episodes.
    restore_rng(state['rng'])


def _check_restore(path, expected, ledger, model, learner, env):
    before_model = state_fingerprint(model.state_dict())
    before_learner = state_fingerprint(learner.state_dict())
    before_rng = state_fingerprint(rng_state())
    state = load_checkpoint(path, expected, ledger)
    _restore(state, model, learner, env)
    if (state_fingerprint(model.state_dict()) != before_model or
            state_fingerprint(learner.state_dict()) != before_learner or
            state_fingerprint(rng_state()) != before_rng):
        raise RuntimeError('checkpoint restore changed model/Adam/RNG')
    return dict(passed=True, model_equal=True, optimizer_equal=True, rng_equal=True,
                physical_resume='new_episodes', completed_rounds=state['completed_rounds'])


def admit_resources(output, checkpoint, completed, expected, ledger, model, learner, env, monitor):
    """Finish admission before any next rollout, including after publication crashes."""
    history = [json.loads(line) for line in (Path(output) / 'metrics.jsonl').read_text().splitlines()]
    required = min(5, expected['config']['rounds'])
    covered = {row['completed_rounds'] for row in history}
    if not set(range(1, required + 1)).issubset(covered):
        raise ValueError('missing measured rounds for resource admission')
    if any(not row['resources']['passed'] for row in history):
        raise ValueError('historical resource ceiling exceeded')
    restored = _check_restore(checkpoint, expected, ledger, model, learner, env)
    current = monitor.check()
    rows = [current] + [row['resources'] for row in history]
    result = dict(current)
    for key in ('gpu_total_peak_mib', 'process_rss_peak_bytes', 'cuda_allocated_peak_bytes',
                'cuda_reserved_peak_bytes'):
        result[key] = max(row[key] for row in rows)
    result['host_available_min_bytes'] = min(row['host_available_min_bytes'] for row in rows)
    result.update(restore=restored, checkpoint=str(checkpoint), rounds_included=completed,
                  identity=expected, diagnostic_only=expected['config']['diagnostic'])
    atomic_json(Path(output) / 'resource_admission.json', result)
    emit('resource_admitted', **result)
    return True


def train(config, source, output, *, stop_after=None):
    from .env import S1StairsEnv
    from .learning import create_models, S1PPOLearner, collect_rollout
    from .evaluation import run_paired_evaluation

    config.validate()
    output = Path(output)
    expected = identity(config, source)
    bind_run(output, expected)
    ledger = BudgetLedger(output / 'learning_costs.jsonl')
    ledger.reconcile_uncertain()
    seed_all(config.seed)
    model, teacher = create_models(source, config.device)
    learner = S1PPOLearner(model, seed=config.seed, microbatch=config.microbatch)
    completed, env, last_path = 0, None, None
    checkpoint = output / 'latest.pt'
    recovered_path, state = recover_latest(output, expected, ledger)
    if state is not None:
        completed = state['completed_rounds']
    stop = min(config.rounds, stop_after) if stop_after is not None else config.rounds
    if stop < completed:
        raise ValueError('--stop-after is below the completed checkpoint round')
    gate_round = min(5, config.rounds)
    resource_file = output / 'resource_admission.json'
    admission = json.loads(resource_file.read_text()) if resource_file.exists() else {}
    admitted = admission.get('passed', False) and admission.get('identity') == expected
    monitor = ResourceMonitor(config.device)
    status = dict(status='starting', completed_rounds=completed, config=expected['config'])
    try:
        with monitor:
            if (completed and completed % 200 == 0 and not config.diagnostic and
                    not (output / 'evaluations' / f'round_{completed:06d}' / 'selection.json').exists()):
                evaluate_candidate(recovered_path, source, output, completed,
                                   expected['code_sha256'], config.device)
            env = S1StairsEnv(config.num_envs, config.seed, config.device,
                              round_number=max(1, completed + 1))
            if state is not None:
                _restore(state, model, learner, env)
                del state
                release_host_memory()
                last_path = checkpoint.resolve()
            else:
                last_path = save_checkpoint(output, model=model, learner=learner, env=env,
                    completed_rounds=0, identity=expected, ledger=ledger)
            monitor.check()
            if completed >= gate_round and not admitted:
                admitted = admit_resources(output, last_path, completed, expected, ledger,
                                           model, learner, env, monitor)
            while completed < stop:
                charged = ledger.totals().get('learning:S1', 0)
                if charged + config.num_envs * config.rollout > config.sample_cap:
                    status = emit('budget_exhausted', completed_rounds=completed,
                                  charged_samples=charged, cap=config.sample_cap)
                    break
                number = completed + 1
                env.set_round(number)
                attempt = uuid.uuid4().hex

                def reserve(step, samples):
                    ledger.reserve(f'{attempt}:{step}', 'S1', samples,
                        limit=config.sample_cap, kind='learning',
                        details=dict(round=number, control_step=step))

                def executed(step, samples):
                    ledger.mark_executed(f'{attempt}:{step}')

                begin = time.monotonic()
                emit('round_begin', round=number, charged_samples=charged)
                rollout, collection = collect_rollout(env, model, teacher,
                    horizon=config.rollout, microbatch=config.microbatch,
                    before_step=reserve, on_step=executed)
                monitor.check()
                metrics = learner.update(rollout, number)
                if metrics['updates']:
                    ledger.record_update(attempt + ':update', 'S1', config.num_envs * config.rollout)
                completed = number
                del rollout
                release_host_memory()
                resources = monitor.check()
                status = emit('round_complete', completed_rounds=completed,
                    seconds=time.monotonic()-begin, metrics=metrics, collection=collection,
                    accounting=ledger.report(), resources=resources)
                with (output / 'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(status, default=str) + '\n')
                atomic_json(output / 'progress.json', status)
                save = (completed % 50 == 0 or completed in (gate_round, 200, 500)
                        or completed == stop)
                if save:
                    last_path = save_checkpoint(output, model=model, learner=learner, env=env,
                        completed_rounds=completed, identity=expected, ledger=ledger)
                if not admitted and completed >= gate_round:
                    admitted = admit_resources(output, last_path, completed, expected, ledger,
                                               model, learner, env, monitor)
                if completed % 200 == 0 and not config.diagnostic:
                    # Release the large simulator before the smaller paired suite.
                    env_state, random_state = env.state_dict(), rng_state()
                    env.close()
                    del env
                    env = None
                    release_host_memory()
                    torch.cuda.empty_cache()
                    evaluate_candidate(last_path, source, output, completed,
                                       expected['code_sha256'], config.device)
                    env = S1StairsEnv(config.num_envs, config.seed, config.device,
                                     round_number=completed+1)
                    env.load_state_dict(env_state)
                    restore_rng(random_state)
            if (env is not None and last_path is not None and completed and
                    last_path.name != f'round_{completed:06d}.pt'):
                # Also retain progress when nonrefundable crash costs exhaust the budget.
                last_path = save_checkpoint(output, model=model, learner=learner, env=env,
                    completed_rounds=completed, identity=expected, ledger=ledger)
            status = emit('training_stopped', completed_rounds=completed,
                requested_rounds=config.rounds, checkpoint=str(last_path),
                reason='completed' if completed == config.rounds else (
                    'stop_after' if completed == stop else 'physical_budget_exhausted'),
                accounting=ledger.report(), resources=monitor.check())
    except BaseException as error:
        ledger.reconcile_uncertain()
        status = emit('training_error', error=repr(error), completed_rounds=completed,
                      latest_checkpoint=str(checkpoint), accounting=ledger.report(),
                      resources=monitor.summary())
        atomic_json(output / 'status.json', status)
        raise
    finally:
        if env is not None:
            env.close()
        atomic_json(output / 'status.json', status)
    if completed == config.rounds and not config.diagnostic:
        del model, teacher, learner, env
        release_host_memory()
        torch.cuda.empty_cache()
        best = output / 'best.pt'
        if best.exists():
            selection = json.loads((output / 'best.json').read_text())
            best_sha = sha256(best)
            if (best_sha != selection['checkpoint_sha256'] or
                    best_sha != selection['keep']['candidate_sha256'] or
                    best_sha != selection['dev']['candidate_sha256']):
                raise ValueError('best checkpoint differs from the qualified candidate')
            report = run_paired_evaluation(best, source, output / 'final', kind='final',
                device=config.device, code_sha256=expected['code_sha256'])
            report['passed'] = bool(report['comparison']['passed'] and selection['keep']['passed'])
            report['retention'] = selection['keep']
            atomic_json(output / 'final_acceptance.json', report)
        else:
            atomic_json(output / 'final_acceptance.json', dict(passed=False,
                reason='no_retention_eligible_candidate'))
    return status


def evaluate_candidate(checkpoint, source, output, number, code_sha, device):
    from .evaluation import run_paired_evaluation
    output = Path(output)
    directory = output / 'evaluations' / f'round_{number:06d}'
    kwargs = dict(device=device, code_sha256=code_sha, cache_dir=output / 'baseline_cache')
    dev = run_paired_evaluation(checkpoint, source, directory / 'dev', kind='dev', **kwargs)
    keep = run_paired_evaluation(checkpoint, source, directory / 'keep', kind='keep', **kwargs)
    # Report APIs expose explicit eligibility/rank, never compare average return.
    eligible = keep['comparison']['passed']
    candidate_sha = sha256(checkpoint)
    if (candidate_sha != dev['comparison']['candidate_sha256'] or
            candidate_sha != keep['comparison']['candidate_sha256']):
        raise ValueError('candidate changed between development and retention evaluation')
    rates = [g['success_rate'] for g in dev['candidate']['summaries'].values()]
    rank = [min(rates), sum(rates) / len(rates)]
    record = dict(round=number, checkpoint=str(checkpoint), checkpoint_sha256=candidate_sha,
                  eligible=eligible, rank=rank,
                  dev=dev['comparison'], keep=keep['comparison'])
    atomic_json(directory / 'selection.json', record)
    previous_file = output / 'best.json'
    previous = json.loads(previous_file.read_text()) if previous_file.exists() else None
    if eligible and (previous is None or rank > previous['rank']):
        point_checkpoint(output / 'best.pt', checkpoint)
        atomic_json(previous_file, record)
    emit('candidate_evaluated', **record)
    return record
