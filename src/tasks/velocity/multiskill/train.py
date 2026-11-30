"""R3 training controller with measured admission and conservative recovery."""
from pathlib import Path
import json
import time
import uuid

import torch

from src.tasks.velocity.v10.checkpoint import (
    BudgetLedger, atomic_json, release_host_memory, restore_rng, rng_state,
    sha256, state_fingerprint,
)
from src.tasks.velocity.v10.runtime import seed_all
from .spec import Curriculum, STAGE_LIMITS
from .resources import ResourceMonitor
from .state import bind_run, identity, load_checkpoint, recover_latest, save_checkpoint, point_checkpoint


def emit(event, **values):
    row = dict(event=event, time=time.time(), **values)
    print(json.dumps(row, ensure_ascii=False, default=str), flush=True)
    return row


def _restore(saved, model, learner, env):
    model.load_state_dict(saved['model'], strict=True)
    learner.load_state_dict(saved['learner'])
    env.load_state_dict(saved['env'])
    restore_rng(saved['rng'])


def _restore_check(path, expected, ledger, model, learner, env):
    before = [state_fingerprint(x) for x in (model.state_dict(), learner.state_dict(), rng_state())]
    _restore(load_checkpoint(path, expected, ledger), model, learner, env)
    after = [state_fingerprint(x) for x in (model.state_dict(), learner.state_dict(), rng_state())]
    if before != after:
        raise RuntimeError('saved model/optimizer/RNG did not restore exactly')
    return dict(passed=True, model_equal=True, optimizer_equal=True, rng_equal=True,
                physical_resume='new_episodes')


def resource_admission(output, checkpoint, expected, ledger, model, learner, env, monitor, curriculum):
    """Calibration and value-only updates cannot certify complete PPO memory."""
    rows = [json.loads(x) for x in (Path(output) / 'metrics.jsonl').read_text().splitlines()]
    rows = [x for x in rows if x['curriculum']['stage'] == curriculum.stage and
            x['curriculum']['level'] == curriculum.level and x['metrics']['phase'] == 'PPO'
            and x['metrics'].get('policy_updates', 0) > 0]
    measured = {r['completed_rounds']: r for r in rows}
    if len(measured) < 5:
        return None
    if not all(r['resources']['passed'] for r in measured.values()):
        raise RuntimeError('historical resource ceiling exceeded')
    restored = _restore_check(checkpoint, expected, ledger, model, learner, env)
    result = dict(monitor.check(), restore=restored, identity=expected,
                  curriculum=curriculum.environment_config(), checkpoint=str(checkpoint),
                  measured_joint_rounds=sorted(measured), diagnostic_only=expected['config']['diagnostic'],
                  scope='current_difficulty', final_complexity=curriculum.stage == 'C')
    atomic_json(Path(output) / f'resource_admission_{curriculum.stage}_{curriculum.level}.json', result)
    atomic_json(Path(output) / 'resource_admission.json', result)
    emit('resource_admitted', **result)
    return result


def _evaluate(output, checkpoint, expected, curriculum, device):
    from .evaluation import run_evaluation
    directory = Path(output) / 'evaluations' / f'round_{curriculum.completed_rounds:06d}'
    report = run_evaluation(checkpoint, directory, suite='dev', stage=curriculum.stage,
        level=curriculum.level, device=device, code_sha256=expected['code_sha256'],
        ledger_path=Path(output) / 'evaluation_costs.jsonl',
        progress=lambda row: emit('development_progress', **row))
    if report.get('invalid_count', 0):
        raise RuntimeError('invalid development evidence cannot advance curriculum')
    before_stage = curriculum.stage
    decision = curriculum.assess(report['passed'])
    rank = report.get('rank') or [min(r['success_rate'] for r in report['summaries'].values()),
                                 sum(r['success_rate'] for r in report['summaries'].values())/len(report['summaries'])]
    record = dict(checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                  round=curriculum.completed_rounds, eligible=before_stage == 'C' and decision['eligible'],
                  rank=rank, report=str(directory / 'result.json'), curriculum=curriculum.state_dict())
    if record['eligible']:
        best_path = Path(output) / 'best.json'
        best = json.loads(best_path.read_text()) if best_path.exists() else None
        if best is None or rank > best['rank']:
            point_checkpoint(Path(output) / 'best.pt', checkpoint)
            atomic_json(best_path, record)
    atomic_json(directory / 'selection.json', record)
    emit('development_complete', **record, decision=decision)
    return decision


def train(config, output, *, gpu=None, stop_after=None, diagnostic_stage='A', diagnostic_level=0):
    from .env import MultiskillEnv
    from .learning import MultiskillLearner, collect_rollout, create_models
    from .teachers import TeacherBank, qualify_teachers

    config.validate()
    if not config.diagnostic and (diagnostic_stage, diagnostic_level) != ('A', 0):
        raise ValueError('formal training always starts from A/0')
    output = Path(output)
    expected = identity(config, gpu=gpu)
    expected['initial_curriculum'] = dict(stage=diagnostic_stage, level=diagnostic_level)
    bind_run(output, expected)
    ledger = BudgetLedger(output / 'learning_costs.jsonl')
    ledger.reconcile_uncertain()
    status = emit('starting', identity=expected, sample_cap=config.sample_cap)
    atomic_json(output / 'status.json', status)
    qualification = None
    env = model = learner = teachers = None
    monitor = ResourceMonitor(config.device, gpu=gpu)
    curriculum = Curriculum(stage=diagnostic_stage, level=diagnostic_level)
    checkpoint = None
    reason = 'not_started'

    def save(note):
        return save_checkpoint(output, model=model, learner=learner, env=env,
            curriculum=curriculum, identity=expected, ledger=ledger,
            qualification=qualification, note=note)

    try:
        with monitor:
            if not config.diagnostic:
                def qualification_progress(row):
                    progress = emit('teacher_qualification_progress', **row)
                    atomic_json(output / 'status.json', progress)
                    monitor.check()
                qualification = qualify_teachers(output / 'teacher_qualification', device=config.device,
                    code_sha256=expected['code_sha256'], seed=config.seed,
                    ledger_path=output / 'evaluation_costs.jsonl', progress=qualification_progress)
                if not qualification.get('s1_passed', False):
                    raise RuntimeError('S1 regression failed in the new environment; training is blocked')
            seed_all(config.seed)
            model, frozen_s1 = create_models(device=config.device)
            learner = MultiskillLearner(model, seed=config.seed, microbatch=config.microbatch)
            teachers = TeacherBank(s1=frozen_s1, qualification=qualification, device=config.device,
                                   identity=qualification['binding'] if qualification else None)
            checkpoint, saved = recover_latest(output, expected, ledger)
            if saved:
                if saved.get('qualification') != qualification:
                    raise ValueError('teacher qualifications changed since checkpoint; refusing changed BC domains')
                curriculum = Curriculum.from_state(saved['curriculum'])
            stop = min(config.rounds, stop_after) if stop_after is not None else config.rounds
            if stop < curriculum.completed_rounds:
                raise ValueError('stop-after precedes the latest checkpoint')
            env = MultiskillEnv(num_envs=config.num_envs, seed=config.seed, device=config.device,
                               curriculum=curriculum.environment_config())
            if saved:
                _restore(saved, model, learner, env)
                del saved
                release_host_memory()
            else:
                checkpoint = save('initial')
            monitor.check()
            admitted = set()
            for path in output.glob('resource_admission_*_*.json'):
                row = json.loads(path.read_text())
                if row.get('passed') and row.get('identity') == expected:
                    admitted.add((row['curriculum']['stage'], row['curriculum']['level']))

            while curriculum.completed_rounds < stop:
                # Finish a due gate after interrupted evaluation before sampling again.
                completed = curriculum.completed_rounds
                if not config.diagnostic and completed and completed % 100 == 0 and curriculum.last_evaluation_round < completed:
                    env_state, random_state = env.state_dict(), rng_state()
                    env.close()
                    env = None
                    release_host_memory()
                    torch.cuda.empty_cache()
                    _evaluate(output, checkpoint, expected, curriculum, config.device)
                    env = MultiskillEnv(num_envs=config.num_envs, seed=config.seed, device=config.device,
                                       curriculum=env_state.get('curriculum', curriculum.environment_config()))
                    env.load_state_dict(env_state)
                    env.set_curriculum(curriculum.environment_config())
                    restore_rng(random_state)
                    checkpoint = save('after_evaluation')
                if curriculum.stage_rounds >= STAGE_LIMITS[curriculum.stage]:
                    reason = 'completed_curriculum' if curriculum.stage == 'C' else 'stage_budget_exhausted'
                    break
                if ledger.totals().get('learning:MULTISKILL', 0) + config.num_envs*config.rollout > config.sample_cap:
                    reason = 'physical_budget_exhausted'
                    break
                number = curriculum.completed_rounds + 1
                learner.prepare_round(number)
                attempt = uuid.uuid4().hex

                def reserve(step, count):
                    ledger.reserve(f'{attempt}:{step}', 'MULTISKILL', count,
                        limit=config.sample_cap, kind='learning',
                        details=dict(round=number, step=step, curriculum=curriculum.environment_config()))

                def executed(step, count):
                    ledger.mark_executed(f'{attempt}:{step}')

                begin = time.monotonic()
                emit('round_begin', round=number, curriculum=curriculum.environment_config())
                rollout, collection = collect_rollout(env, model, teachers, horizon=config.rollout,
                    microbatch=config.microbatch, before_step=reserve, on_step=executed, round_number=number)
                monitor.check()
                metrics = learner.update(rollout, number)
                if metrics.get('updates', 0):
                    ledger.record_update(attempt + ':update', 'MULTISKILL', config.num_envs*config.rollout)
                del rollout
                release_host_memory()
                curriculum.advance_round()
                status = emit('round_complete', completed_rounds=number,
                    curriculum=curriculum.state_dict(), seconds=time.monotonic()-begin,
                    collection=collection, metrics=metrics, resources=monitor.check(), accounting=ledger.report())
                with (output / 'metrics.jsonl').open('a') as handle:
                    handle.write(json.dumps(status, default=str) + '\n')
                    handle.flush()
                atomic_json(output / 'progress.json', status)
                key = (curriculum.stage, curriculum.level)
                gate_due = number >= 55 and key not in admitted
                if number % 50 == 0 or number in (5, 55) or number == stop or gate_due:
                    checkpoint = save('round')
                if gate_due:
                    result = resource_admission(output, checkpoint, expected, ledger, model, learner,
                                                env, monitor, curriculum)
                    if result:
                        admitted.add(key)
                atomic_json(output / 'status.json', status)
            else:
                reason = 'stop_after' if stop_after is not None and stop_after < config.rounds else 'round_ceiling'

            # A last round exactly at a stage boundary still gets its due gate.
            if (not config.diagnostic and curriculum.completed_rounds and
                    curriculum.completed_rounds % 100 == 0 and
                    curriculum.last_evaluation_round < curriculum.completed_rounds):
                env_state, random_state = env.state_dict(), rng_state()
                env.close()
                env = None
                release_host_memory()
                torch.cuda.empty_cache()
                _evaluate(output, checkpoint, expected, curriculum, config.device)
                env = MultiskillEnv(num_envs=config.num_envs, seed=config.seed, device=config.device,
                                   curriculum=env_state.get('curriculum', curriculum.environment_config()))
                env.load_state_dict(env_state)
                env.set_curriculum(curriculum.environment_config())
                restore_rng(random_state)
            checkpoint = save('stopped')
            status = emit('training_stopped', reason=reason, completed_rounds=curriculum.completed_rounds,
                curriculum=curriculum.state_dict(), checkpoint=str(checkpoint), accounting=ledger.report(),
                resources=monitor.check(), diagnostic_only=config.diagnostic)
    except BaseException as error:
        ledger.reconcile_uncertain()
        status = emit('training_error', error=repr(error), completed_rounds=curriculum.completed_rounds,
                      latest_checkpoint=str(checkpoint), accounting=ledger.report())
        atomic_json(output / 'status.json', status)
        raise
    finally:
        if env is not None:
            env.close()
        atomic_json(output / 'status.json', status)

    complete = (curriculum.stage == 'C' and curriculum.stage_rounds >= STAGE_LIMITS['C'])
    if complete and not config.diagnostic:
        from .evaluation import run_evaluation
        best_path = output / 'best.json'
        if not best_path.exists():
            atomic_json(output / 'final_acceptance.json', dict(passed=False, reason='no_development_eligible_candidate'))
        else:
            selection = json.loads(best_path.read_text())
            best = output / 'best.pt'
            if sha256(best) != selection['checkpoint_sha256']:
                raise RuntimeError('best checkpoint changed after selection')
            del model, learner, teachers, frozen_s1
            release_host_memory()
            torch.cuda.empty_cache()
            final = run_evaluation(best, output / 'final', suite='final', stage='C', level=3,
                device=config.device, code_sha256=expected['code_sha256'], ledger_path=output / 'evaluation_costs.jsonl',
                progress=lambda row: emit('final_progress', **row))
            atomic_json(output / 'final_acceptance.json', final)
    return status
