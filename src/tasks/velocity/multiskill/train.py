"""R4 sequential comparison, conservative accounting and paired recovery."""
from dataclasses import replace
from pathlib import Path
import json
import os
import time
import uuid

import torch

from src.tasks.velocity.v10.checkpoint import (
    atomic_json, release_host_memory, sha256, state_fingerprint,
)
from .accounting import LearningBudget
from .spec import Curriculum, STAGE_LIMITS, PILOT_ROUNDS, EVALUATION_SAMPLE_CAP, stage_limits
from .resources import ResourceMonitor
from .state import (bind_run, identity, load_checkpoint, recover_latest, save_checkpoint,
                    point_checkpoint, rng_state, restore_rng, seed_selected)


def emit(event, **values):
    row = dict(event=event, time=time.time(), **values)
    print(json.dumps(row, ensure_ascii=False, default=str), flush=True)
    return row


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def metric_rows(path):
    """Only the latest attempt of a round is eligible, including failed attempts."""
    path = Path(path)
    lines = path.read_text().splitlines(keepends=True) if path.exists() else []
    rows = {}
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines)-1 and not line.endswith('\n'):
                break
            raise
        rows[row['completed_rounds']] = row
    return list(rows.values())


def append_metric(path, row):
    path = Path(path)
    with path.open('a+b') as handle:
        # V3 records include every terrain and command. Read only a torn tail.
        end = handle.seek(0, os.SEEK_END)
        while end:
            start = max(0, end - 8192)
            handle.seek(start)
            chunk = handle.read(end - start)
            if b'\n' in chunk or not start:
                handle.truncate(start + chunk.rfind(b'\n') + 1)
                break
            end = start
        handle.seek(0, os.SEEK_END)
        handle.write((json.dumps(row, default=str)+'\n').encode())
        handle.flush()
        os.fsync(handle.fileno())


def publish_skills(output, status):
    number = status['completed_rounds']
    metrics, collection = status['metrics'], status['collection']
    row = dict(completed_rounds=number, time=status['time'], seconds=status['seconds'],
               checkpoint_sha256=status['checkpoint_sha256'], curriculum=status['curriculum'],
               per_skill=collection['per_skill'], optimizer_by_skill=metrics['per_skill'],
               **{k: metrics[k] for k in ('action_std', 'kl', 'entropy', 'value',
                                        'policy_clip_fraction', 'value_clip_fraction')})
    append_metric(output / 'skill_metrics.jsonl', row)
    speeds = []
    for skill, axis in [('BACKWARD', 'vx'), ('LEFT', 'vy'), ('RIGHT', 'vy'),
                        ('TURN_LEFT', 'yaw_rate'), ('TURN_RIGHT', 'yaw_rate')]:
        if skill in row['per_skill']:
            values = row['per_skill'][skill]
            speed = values['target_mean_vx'] if skill == 'BACKWARD' else values['mean_actual_velocity'][axis]
            speeds.append(f"{skill}={speed:+.3f}" if speed is not None else f"{skill}=待采样")
    version = 'V3' if status['curriculum'].get('training_profile') == 'recovery-v3' else 'V2'
    if version == 'V3':
        from .curriculum_v3 import DIRECTIONS
        for name, axis in zip(DIRECTIONS, ('vx', 'vx', 'vy', 'vy', 'yaw_rate', 'yaw_rate'), strict=True):
            samples = [r for r in row['per_skill'].values() if r['direction'] == name and r['variant'] == 'pure']
            count = sum(r['physical_samples'] for r in samples)
            if count:
                speed = sum(r['physical_samples'] * r['mean_actual_velocity'][axis] for r in samples) / count
                speeds.append(f'{name}={speed:+.4f}')
    print(f"[{version}] 第{number}轮 {status['curriculum']['stage']}{status['curriculum']['level']} "
          f"{status['seconds']:.1f}秒 KL={metrics['kl']:.5f} "
          f"完成{collection['completed_episodes']}回合 " + ' '.join(speeds), flush=True)


def verify_metric_checkpoint(row, expected, ledger):
    path = Path(row['checkpoint'])
    if sha256(path) != row['checkpoint_sha256']:
        raise ValueError('resource metric checkpoint digest changed')
    saved = load_checkpoint(path, expected, ledger)
    if (saved['completed_rounds'] != row['completed_rounds']
        or saved['curriculum'] != row['curriculum']
        or saved['learner']['perception_supervisor']['last_report'] != row['perception']):
        raise ValueError('resource metric does not describe the committed checkpoint')


def bind_project(config, project, gpu, *, continuation=False):
    from .experiments import evaluation_budget_plan, recovery_evaluation_budget_plan
    expected = identity(config, gpu=gpu)
    expected['config'] = {k: v for k, v in expected['config'].items() if k != 'perception'}
    expected['kind'] = 'r4-checkpoint-continuation-project' if continuation else 'r4-three-arm-project'
    bind_run(project, expected)
    if config.training_profile != 'legacy':
        existing = read_json(Path(project) / 'evaluation_budget.json', {})
        historical = existing.get('historical_charged', 0)
        bound = existing.get('historical_bound', False)
        if not bound and (Path(project) / 'evaluation_costs.jsonl').exists():
            from .evaluation import EvaluationCosts
            historical = EvaluationCosts(Path(project) / 'evaluation_costs.jsonl').report()['charged_samples']
            bound = True
        budget = (recovery_evaluation_budget_plan(historical, training_profile=config.training_profile)
                  if config.training_profile in ('recovery-v2', 'recovery-v3') else recovery_evaluation_budget_plan(historical))
        budget['historical_bound'] = bound
        from .cases import digest
        budget['plan_sha256'] = digest({k:v for k,v in budget.items() if k != 'plan_sha256'})
    else:
        budget = evaluation_budget_plan()
    if not budget['passed']:
        raise ValueError('planned evaluation cost exceeds its frozen ceiling')
    atomic_json(Path(project) / 'evaluation_budget.json', budget)
    return expected


def _restore(saved, model, learner, env):
    model.load_state_dict(saved['model'], strict=True)
    if model.perception_arm != saved['config']['perception']:
        raise ValueError('checkpoint model arm differs from run configuration')
    if model.checkpoint_metadata() != saved.get('perception'):
        raise ValueError('checkpoint policy/FPM/alpha metadata differs from model state')
    learner.load_state_dict(saved['learner'])
    if env is not None:
        env.load_state_dict(saved['env'])
        env.configure_perception(model.perception_state())
    restore_rng(saved['rng'], saved['config']['device'])


def _restore_check(path, expected, ledger, model, learner, env):
    # Pending future labels are deliberately not restored across physical reset.
    def fingerprint():
        states = [model.state_dict(), learner.optimizer.state_dict(), rng_state(expected['config']['device']), learner.rng.get_state()]
        if learner.supervisor is not None:
            states.append(learner.supervisor.rng.get_state())
        return [state_fingerprint(x) for x in states]
    before = fingerprint()
    _restore(load_checkpoint(path, expected, ledger), model, learner, env)
    after = fingerprint()
    if before != after:
        raise RuntimeError('saved model/optimizer/RNG did not restore exactly')
    return dict(passed=True, model_equal=True, optimizer_equal=True, rng_equal=True,
                physical_resume='new_episodes', supervision_resume='recollect')


def resource_admission(output, checkpoint, expected, ledger, model, learner, env, monitor, curriculum):
    if expected['config'].get('training_profile') == 'recovery-v3':
        # Each V3 row contains all motion segments. Bound host memory even in C.
        from collections import deque
        with (Path(output) / 'metrics.jsonl').open() as stream:
            rows = [json.loads(line) for line in deque(stream, maxlen=5)]
    else:
        rows = metric_rows(Path(output) / 'metrics.jsonl')
    scope = [x for x in rows if x['curriculum']['stage'] == curriculum.stage
             and x['curriculum']['level'] == curriculum.level]
    joint = {x['completed_rounds']: x for x in scope
             if x['metrics']['phase'] == 'PPO' and x['metrics'].get('policy_updates', 0) > 0
             and x.get('perception', {}).get('executed_alpha', 0) >= 1. - 1e-8}
    rounds = sorted(joint)
    if len(rounds) < 5 or rounds[-5:] != list(range(rounds[-1]-4, rounds[-1]+1)):
        return None
    fpm = expected['config']['perception'] == 'fpm'
    full_ring_path = [x['completed_rounds'] for x in scope
        if x.get('perception', {}).get('fit_executed')
        and x.get('perception', {}).get('fit_ring_steps', 0) >= 16*48
        and x.get('perception', {}).get('shadow_checked')]
    extra = dict(fit=any(x.get('perception', {}).get('fit_executed') for x in scope),
                 shadow=any(x.get('perception', {}).get('shadow_checked') for x in scope),
                 full_ring_fit_shadow_rounds=full_ring_path,
                 ring_peak_steps=max((x.get('perception', {}).get('ring_peak_steps', 0) for x in scope), default=0))
    if fpm and (not full_ring_path
                or not scope[-1].get('perception', {}).get('evidence_ready')):
        return None
    if not all(x['resources']['passed'] for x in scope):
        raise RuntimeError('historical resource ceiling exceeded')
    required = set(rounds[-5:] + (full_ring_path[:1] if fpm else []))
    for row in scope:
        if row['completed_rounds'] in required:
            verify_metric_checkpoint(row, expected, ledger)
    restored = _restore_check(checkpoint, expected, ledger, model, learner, env)
    result = dict(monitor.check(), restore=restored, identity=expected,
        curriculum=curriculum.environment_config(), checkpoint=str(checkpoint),
        measured_joint_rounds=rounds[-5:], diagnostic_only=expected['config']['diagnostic'],
        fpm_obligations=extra if fpm else 'not_applicable', scope='current_difficulty',
        final_complexity=curriculum.stage == 'C')
    atomic_json(Path(output) / f'resource_admission_{curriculum.stage}_{curriculum.level}.json', result)
    atomic_json(Path(output) / 'resource_admission.json', result)
    emit('resource_admitted', **result)
    return result


def inference_timing(model, env):
    obs = {k: v[:1] for k, v in env.observe().items()}
    snapshot = env.shadow_snapshot(torch.tensor([0], device=env.device))
    samples = []
    with torch.inference_mode():
        for i in range(60):
            torch.cuda.synchronize(env.device)
            start = time.perf_counter()
            if model.perception_arm != 'full':
                obs.update(env.local_perception_for(snapshot,
                    fpm=model.fpm if int(model.perception_version)>0 else None, arm=model.perception_arm))
            model(obs)
            torch.cuda.synchronize(env.device)
            if i >= 10:
                samples.append(time.perf_counter()-start)
    return dict(batch_size=1, samples=len(samples), p95_seconds=sorted(samples)[47],
                scope='policy_predictor_and_patch_sampling_excludes_physics_and_map_provider')


def promote_pilot(curriculum, selection, arm):
    if not selection.get('passed') or selection.get('winner', {}).get('arm') != arm:
        raise ValueError('a frozen eligible winner is required')
    if curriculum.stage != 'A' or curriculum.completed_rounds != PILOT_ROUNDS:
        raise ValueError('winner must resume its exact round-300 A checkpoint')
    return Curriculum(stage='B', level=1, stage_rounds=0, completed_rounds=PILOT_ROUNDS,
        last_evaluation_round=PILOT_ROUNDS, history=curriculum.history + [dict(
            round=PILOT_ROUNDS, before=dict(stage='A', level=0), after=dict(stage='B', level=1),
            passed=True, source='frozen_pilot_250_and_300', selection=selection,
            expired_A_rounds=200)])


def _bound_checkpoint(directory, checkpoint, curriculum):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'checkpoint.json'
    row = read_json(path)
    if row is None:
        row = dict(checkpoint=str(Path(checkpoint).resolve()), checkpoint_sha256=sha256(checkpoint),
                   round=curriculum.completed_rounds, curriculum=curriculum.state_dict())
        atomic_json(path, row)
    if row['round'] != curriculum.completed_rounds or sha256(row['checkpoint']) != row['checkpoint_sha256']:
        raise ValueError('evaluation checkpoint binding changed')
    return Path(row['checkpoint'])


def train(config, output, *, project=None, gpu=None, stop_after=None, pilot=False,
          selection=None, diagnostic_stage='A', diagnostic_level=0, continue_from=None):
    from .env import MultiskillEnv
    from .learning import MultiskillLearner, collect_rollout, create_models
    from .teachers import TeacherBank, qualify_teachers, trust_teachers
    from .evaluation import run_evaluation, EvaluationCosts
    from .experiments import pilot_schedule, pressure_due, candidate_eligible, pilot_rank

    config.validate()
    if config.training_profile == 'recovery-v3' and not config.diagnostic:
        from .migration_v3 import GPU
        if not gpu or gpu['uuid'] != GPU or gpu['index'] != 1 or not config.skip_teacher_evaluation:
            raise ValueError('V3 requires the approved physical GPU 1 and trusted teachers')
    if not config.diagnostic and (diagnostic_stage, diagnostic_level) != ('A', 0):
        raise ValueError('formal training starts at A/0')
    if continue_from is not None and (pilot or selection or config.diagnostic):
        raise ValueError('checkpoint continuation is a separate single-arm training run')
    if not config.diagnostic and not pilot and not selection and continue_from is None:
        raise ValueError('formal training requires the frozen pilot winner')
    if selection:
        verify_selection(selection)
        if selection['winner']['arm'] != config.perception:
            raise ValueError('requested training arm differs from frozen winner')
    output = Path(output)
    project = Path(project) if project is not None else output.parent.parent
    bind_project(config, project, gpu, continuation=continue_from is not None)
    continuation_state = None
    if config.training_profile != 'legacy' and (pilot or selection or continue_from is None) and not config.diagnostic:
        raise ValueError('recovery profile requires an explicit single-arm continuation')
    if continue_from is not None:
        from .continuation import prepare_continuation
        continuation_state = prepare_continuation(project, config, continue_from, gpu=gpu)
        if config.training_profile != 'legacy':
            # Bind the new plan after the immutable source journals are copied.
            from .experiments import recovery_evaluation_budget_plan
            budget = read_json(project / 'evaluation_budget.json', {})
            if not budget.get('historical_bound', False):
                historical = EvaluationCosts(project / 'evaluation_costs.jsonl').report()['charged_samples']
                budget = recovery_evaluation_budget_plan(historical, training_profile=config.training_profile)
                if not budget['passed']:
                    raise ValueError('inherited evaluation cost plus recovery plan exceeds the project cap')
                budget['historical_bound'] = True
                from .cases import digest
                budget['plan_sha256'] = digest({k:v for k,v in budget.items() if k != 'plan_sha256'})
                atomic_json(project / 'evaluation_budget.json', budget)
    continuation_round = (read_json(project / 'continuation.json')['completed_rounds']
                          if continue_from is not None else None)
    expected = identity(config, gpu=gpu)
    expected['initial_curriculum'] = dict(stage=diagnostic_stage, level=diagnostic_level)
    bind_run(output, expected)
    ledger = LearningBudget(project, config, pilot=pilot)
    ledger.reconcile_uncertain()
    engineering = EvaluationCosts(project / 'evaluation_costs.jsonl') if config.diagnostic else None
    status = emit('starting', identity=expected, pilot=pilot, arm_cap=ledger.arm_limit)
    atomic_json(output / 'status.json', status)
    env = model = learner = teachers = frozen_s1 = None
    pending_env_state = None
    qualification = None
    curriculum = Curriculum(stage=diagnostic_stage, level=diagnostic_level, training_profile=config.training_profile)
    v3 = config.training_profile == 'recovery-v3'
    directional = v3 or config.training_profile == 'recovery-v2'
    checkpoint, reason = None, 'not_started'
    last_audit = {}
    previous_seconds = read_json(output / 'active_time.json', {}).get('seconds', 0.)
    started = time.monotonic()
    excluded_qualification_seconds = 0.
    monitor = ResourceMonitor(config.device, gpu=gpu)

    def active_time():
        return dict(seconds=previous_seconds+time.monotonic()-started-excluded_qualification_seconds,
                    excluded_shared_qualification_seconds_this_invocation=excluded_qualification_seconds,
                    scope='arm_training_and_evaluation_excludes_shared_teacher_qualification')

    def save(note):
        path = save_checkpoint(output, model=model, learner=learner, env=env,
            curriculum=curriculum, identity=expected, ledger=ledger,
            qualification=qualification, note=note, env_state=pending_env_state)
        if v3:
            n = curriculum.completed_rounds
            guard = read_json(output / 'evaluations' / f'round_{curriculum.last_evaluation_round:06d}' / 'protection.json', {})
            atomic_json(output / 'curriculum_v3.json', dict(curriculum.state_dict(),
                remaining_samples=ledger.remaining(curriculum.stage),
                protection_reasons=guard.get('reasons', []),
                next_diagnostic=(n // 25 + 1) * 25 if curriculum.stage == 'A' else None,
                next_development=(n // 100 + 1) * 100))
        elif directional:
            atomic_json(output / 'curriculum_v2.json', curriculum.state_dict())
        return path

    def make_env(state=None):
        random_state = rng_state(config.device) if state is not None else None
        result = MultiskillEnv(num_envs=config.num_envs, seed=config.seed, device=config.device,
            curriculum=state.get('curriculum', curriculum.environment_config()) if state else curriculum.environment_config(),
            perception=config.perception,
            **({'training_profile': config.training_profile} if config.training_profile != 'legacy' else {}))
        if state:
            result.load_state_dict(state)
        result.set_curriculum(**curriculum.environment_config())
        result.configure_perception(model.perception_state())
        result.set_training_round(curriculum.completed_rounds)
        if random_state is not None:
            restore_rng(random_state, config.device)
        return result

    def evaluate_due():
        nonlocal env, checkpoint, pending_env_state
        number = curriculum.completed_rounds
        if config.diagnostic or not number:
            return
        if number == continuation_round:
            # The inherited policy begins a new run at its next learning round.
            # Its first development evaluation follows the normal 100-round schedule.
            return
        suites = pilot_schedule(number) if pilot else (
            ['dev'] if number % 100 == 0 and curriculum.last_evaluation_round < number else [])
        diagnostic_due = (directional and curriculum.stage == 'A' and number % 25 == 0
                          and curriculum.last_diagnostic_round < number)
        if not suites and not diagnostic_due:
            return
        parent = 'evaluations' if suites else 'diagnostics'
        directory = output / parent / f'round_{number:06d}'
        # Complete receipt follows the saved curriculum, so a crash replays cached evidence once.
        if pilot and (directory / 'complete.json').exists():
            return
        bound = _bound_checkpoint(directory, checkpoint, curriculum)
        if v3 and (bound.resolve() != Path(checkpoint).resolve()
                   or read_json(directory / 'checkpoint.json')['curriculum'] != curriculum.state_dict()):
            raise ValueError('V3 pending evaluation belongs to another checkpoint')
        random_state = rng_state(config.device)
        # A 25-round interval is just 1200 steps. Closing the live training
        # worlds here would truncate every STOP restart and slow 40-step UP.
        if suites and not v3:
            if env is not None:
                pending_env_state = env.state_dict()
                env.close()
                env = None
            learner.clear_perception_evidence('evaluation_reset')
        release_host_memory()
        torch.cuda.empty_cache()
        before = curriculum.environment_config()

        def progress(row):
            atomic_json(output / 'status.json', emit('evaluation_progress', arm=config.perception,
                        round=number, **row))
            monitor.check()

        if diagnostic_due:
            if v3:
                from .diagnostics_v3 import run_diagnostics
            else:
                from .diagnostics_v2 import run_diagnostics
            diagnostic = run_diagnostics(bound, output / 'diagnostics' / f'round_{number:06d}' / 'motor',
                curriculum, device=config.device, seed=config.seed, code_sha256=expected['code_sha256'],
                ledger_path=project / 'evaluation_costs.jsonl', budget_limit=EVALUATION_SAMPLE_CAP,
                progress=progress)
            emit('motor_diagnostic', **diagnostic)

        def evaluate(suite):
            result = run_evaluation(bound, directory / suite, suite='dev' if suite == 'a0' else suite,
                stage=before['stage'], level=before['level'], device=config.device,
                code_sha256=expected['code_sha256'], seed=config.seed,
                ledger_path=project / 'evaluation_costs.jsonl', budget_limit=EVALUATION_SAMPLE_CAP,
                progress=progress)
            if result.get('invalid_count', 0):
                raise RuntimeError('invalid evaluation evidence cannot advance training')
            return result

        for suite in suites:
            report = evaluate(suite)
            if suite != 'dev':
                continue
            if directional:
                guard_args = {}
                if v3:
                    from .diagnostics_v3 import protection_gate
                    guard_args = dict(number=number, checkpoint_sha256=sha256(bound),
                                      code_sha256=expected['code_sha256'])
                else:
                    from .diagnostics_v2 import protection_gate
                if (report['checkpoint_sha256'] != sha256(bound)
                        or report['identity']['code_sha256'] != expected['code_sha256']
                        or (report['stage'], report['level']) != (before['stage'], before['level'])):
                    raise ValueError('V2 protection evidence does not match the scheduled checkpoint')
                guard = protection_gate(report, directory / 'dev', curriculum.mastered_groups, **guard_args)
                curriculum.mastered_groups = guard['passed_groups']
                curriculum.guard_stop = not guard['passed']
                guard.update(round=number, checkpoint_sha256=report['checkpoint_sha256'])
                atomic_json(directory / 'protection.json', guard)
                emit('protection_checked', **guard)
            if curriculum.assess_motor(report):
                emit('motor_curriculum_unlocked', round=number, motor_level=curriculum.motor_level,
                    curriculum=curriculum.environment_config(), evidence=str(directory / 'dev/result.json'))
            gate = (not curriculum.guard_stop and report['passed']
                    and last_audit.get('evidence_ready', config.perception != 'fpm'))
            decision = curriculum.assess(gate)
            if decision['changed']:
                learner.clear_perception_evidence('curriculum')
            record = dict(checkpoint=str(bound), checkpoint_sha256=sha256(bound), round=number,
                report=str(directory / 'dev/result.json'), decision=decision,
                curriculum=curriculum.state_dict(), eligible=False)
            if pressure_due(curriculum.stage_rounds, curriculum.qualifying_streak, before['stage']):
                pressure = evaluate('pressure_dev')
                eligibility = candidate_eligible(report, pressure,
                    stage_rounds=curriculum.stage_rounds, consecutive_core_passes=curriculum.qualifying_streak)
                resource = read_json(output / 'resource_admission_C_3.json', {})
                if not resource.get('passed') or resource.get('identity') != expected:
                    eligibility['eligible'] = False
                    eligibility['reasons'].append('missing_current_C_resource_admission')
                record.update(eligibility)
                if record['eligible']:
                    record['rank'] = pilot_rank(report, pressure, 0., 0.)
                    record['pressure_report'] = str(directory / 'pressure_dev/result.json')
                    best = read_json(output / 'best.json')
                    if best is None or record['rank'] > best['rank']:
                        point_checkpoint(output / 'best.pt', bound)
                        atomic_json(output / 'best.json', record)
            atomic_json(directory / 'selection.json', record)
            emit('development_complete', **record)
        if env is None:
            pending_env_state = dict(pending_env_state,
                curriculum=curriculum.environment_config(), training_round=curriculum.completed_rounds)
        elif v3:
            env.set_curriculum(**curriculum.environment_config())
        else:
            env.set_next_lesson_levels(curriculum.skill_levels)
        restore_rng(random_state, config.device)
        checkpoint = save('after_evaluation')
        atomic_json(directory / 'complete.json', dict(checkpoint=str(bound), suites=suites))

    try:
        with monitor:
            if config.skip_teacher_evaluation:
                qualification = trust_teachers(project / 'teacher_qualification',
                    code_sha256=expected['code_sha256'], seed=config.seed)
                atomic_json(output / 'status.json', emit('teacher_evaluation_skipped',
                    source='user_assertion', evaluated=False,
                    enabled_domains=qualification['enabled_domains'], physical_samples=0))
            elif not config.diagnostic:
                def progress(row):
                    atomic_json(output / 'status.json', emit('teacher_qualification_progress', **row))
                    monitor.check()
                qualification_begin = time.monotonic()
                try:
                    qualification = qualify_teachers(project / 'teacher_qualification', device=config.device,
                        code_sha256=expected['code_sha256'], seed=config.seed,
                        ledger_path=project / 'evaluation_costs.jsonl', progress=progress)
                finally:
                    excluded_qualification_seconds += time.monotonic()-qualification_begin
                emit('teacher_auxiliary_domains', qualification=qualification)
            seed_selected(config.seed, config.device)
            model, frozen_s1 = create_models(device=config.device, perception_arm=config.perception,
                **({'training_profile': config.training_profile} if config.training_profile != 'legacy' else {}))
            learner = MultiskillLearner(model, seed=config.seed, microbatch=config.microbatch)
            teachers = TeacherBank(s1=frozen_s1, qualification=qualification, device=config.device,
                identity=qualification['binding'] if qualification else None)
            checkpoint, saved = recover_latest(output, expected, ledger)
            resume_path = str(checkpoint) if checkpoint else None
            if saved is None and continuation_state is not None:
                saved = continuation_state
                saved['qualification'] = qualification
                if saved.get('training_upgrade') == 'legacy-to-recovery-v1':
                    from .learning import upgrade_legacy_checkpoint
                    saved = upgrade_legacy_checkpoint(saved, model)
            continuation_state = None
            if saved and selection and saved['curriculum']['stage'] == 'A':
                selected = selection['winner']
                checkpoint = Path(selected['checkpoint'])
                if sha256(checkpoint) != selected['checkpoint_sha256']:
                    raise ValueError('selected pilot checkpoint changed')
                saved = load_checkpoint(checkpoint, expected, ledger)
            if saved:
                if saved.get('qualification') != qualification:
                    raise ValueError('teacher qualification changed since checkpoint')
                curriculum = Curriculum.from_state(saved['curriculum'], training_profile=config.training_profile)
                if v3:
                    from .curriculum_v3 import validate_sampler
                    validate_sampler(saved['env'], config.num_envs)
                    if (saved['completed_rounds'] != curriculum.completed_rounds
                            or saved['learner']['last_round'] != curriculum.completed_rounds
                            or saved['env']['curriculum'] != curriculum.environment_config()):
                        raise ValueError('V3 sampler and learner disagree with the curriculum')
            elif selection:
                raise ValueError('winner checkpoint is missing')
            stop = min(config.rounds, PILOT_ROUNDS if pilot else config.rounds,
                       stop_after if stop_after is not None else config.rounds)
            if stop < curriculum.completed_rounds:
                raise ValueError('stop-after precedes the latest checkpoint')
            if saved:
                _restore(saved, model, learner, None)
                if v3 and checkpoint is not None:
                    emit('resume_verified', checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                         completed_rounds=curriculum.completed_rounds, pid=os.getpid())
                pending_env_state = dict(saved['env'])
                last_audit = dict(learner.supervisor.last_report) if learner.supervisor is not None else {}
                del saved
                release_host_memory()
            else:
                env = make_env()
            if selection and curriculum.stage == 'A':
                curriculum = promote_pilot(curriculum, selection, config.perception)
                pending_env_state = dict(pending_env_state,
                    curriculum=curriculum.environment_config(), training_round=curriculum.completed_rounds)
                learner.clear_perception_evidence('curriculum')
                checkpoint = save('pilot_promotion')
            elif checkpoint is None:
                checkpoint = save('continued_checkpoint' if continue_from is not None else 'initial')
            monitor.check()
            if v3 and not config.diagnostic and curriculum.completed_rounds == 900:
                from .migration_v3 import migration_proof
                proof = migration_proof(load_checkpoint(checkpoint, expected, ledger),
                                        read_json(project / 'continuation.json'))
                proof.update(checkpoint_sha256=sha256(checkpoint), checkpoint=str(checkpoint))
                atomic_json(project / 'migration_check.json', proof)
                if not proof['passed']:
                    raise RuntimeError('V3 sampler expansion or learning state mismatch')
            if config.training_profile == 'recovery-v2' and not config.diagnostic and curriculum.completed_rounds == 800:
                from .continuation import migration_fingerprints
                actual = migration_fingerprints(load_checkpoint(checkpoint, expected, ledger))
                original = read_json(project / 'continuation.json')['baseline']['source_fingerprints']
                proof = dict(passed=actual == original, source=original, restored=actual,
                             checkpoint_sha256=sha256(checkpoint))
                atomic_json(project / 'migration_check.json', proof)
                if not proof['passed']:
                    raise RuntimeError('V2 import changed model, Adam, counters, sampler or RNG')
            admitted = set()
            for path in output.glob('resource_admission_*_*.json'):
                receipt = read_json(path)
                if receipt.get('passed') and receipt.get('identity') == expected:
                    admitted.add((receipt['curriculum']['stage'], receipt['curriculum']['level']))

            while curriculum.completed_rounds < stop:
                evaluate_due()
                if curriculum.guard_stop:
                    reason = 'protection_stopped'
                    break
                if curriculum.stage_rounds >= stage_limits(config.training_profile)[curriculum.stage]:
                    reason = 'completed_curriculum' if curriculum.stage == 'C' else 'stage_budget_exhausted'
                    break
                if not ledger.can_reserve(config.num_envs*config.rollout, curriculum.stage):
                    if v3:
                        emit('budget_exhausted', stage=curriculum.stage, required=ledger.per_round,
                             remaining=ledger.remaining(curriculum.stage),
                             limiting=[k for k, v in ledger.remaining(curriculum.stage).items() if v < ledger.per_round])
                    reason = 'physical_budget_exhausted'
                    break
                if env is None:
                    env = make_env(pending_env_state)
                    pending_env_state = None
                number = curriculum.completed_rounds + 1
                learner.prepare_round(number)
                env.set_training_round(number)
                learner.before_rollout(env, number)
                attempt = uuid.uuid4().hex
                executed_alpha = model.alpha
                engineering_ids = {}

                def reserve(step, count):
                    uid = f'{attempt}:{step}'
                    details = dict(round=number, step=step, curriculum=curriculum.environment_config())
                    ledger.reserve_step(uid, count, curriculum.stage, details=details)
                    if engineering:
                        engineering_ids[step] = engineering.reserve(count, dict(details, kind='engineering', arm=config.perception))

                def executed(step, count):
                    ledger.mark_executed(f'{attempt}:{step}')
                    if engineering:
                        engineering.commit(engineering_ids.pop(step))

                begin = time.monotonic()
                emit('round_begin', arm=config.perception, round=number, curriculum=curriculum.environment_config())
                rollout, collection = collect_rollout(env, model, teachers, horizon=config.rollout,
                    microbatch=config.microbatch, before_step=reserve, on_step=executed,
                    round_number=number, fpm_collector=learner)
                monitor.check()
                metrics = learner.update(rollout, number)
                if metrics.get('updates', 0):
                    ledger.record_round_update(attempt+':update', curriculum.stage, config.num_envs*config.rollout)
                del rollout
                last_audit = learner.after_round(env, number)
                last_audit['executed_alpha'] = executed_alpha
                release_host_memory()
                curriculum.advance_round()
                if v3:
                    counts = {k: v['physical_samples'] for k, v in collection['per_skill'].items()}
                    if (sum(counts.values()) != ledger.per_round or
                            counts != {k: v['samples'] for k, v in metrics['per_skill'].items()}):
                        raise RuntimeError('V3 physical/optimizer skill samples differ')
                status = emit('round_complete', completed_rounds=number, arm=config.perception,
                    curriculum=curriculum.state_dict(), seconds=time.monotonic()-begin,
                    collection=collection, metrics=metrics, perception=last_audit,
                    resources=monitor.check(), arm_charged=ledger.charged(), accounting=ledger.report())
                checkpoint = save('round')
                if v3:
                    status.update(worker_pid=os.getpid(), resumed_from=resume_path)
                status.update(checkpoint=str(checkpoint.resolve()), checkpoint_sha256=sha256(checkpoint))
                append_metric(output / 'metrics.jsonl', status)
                if directional and not config.diagnostic:
                    publish_skills(output, status)
                atomic_json(output / 'progress.json', status)
                key = (curriculum.stage, curriculum.level)
                if last_audit.get('alpha', 0) >= 1.-1e-8 and key not in admitted:
                    if resource_admission(output, checkpoint, expected, ledger, model, learner, env, monitor, curriculum):
                        admitted.add(key)
                        checkpoint = save('after_resource_restore')
                atomic_json(output / 'status.json', status)
                atomic_json(output / 'active_time.json', active_time())
            else:
                reason = 'pilot_complete' if pilot and stop == PILOT_ROUNDS else (
                    'stop_after' if stop < config.rounds else 'round_ceiling')
            evaluate_due()
            if curriculum.guard_stop:
                reason = 'protection_stopped'
            checkpoint = save('stopped')
            if pilot and curriculum.completed_rounds == PILOT_ROUNDS:
                timing_env = MultiskillEnv(num_envs=1, seed=config.seed, device=config.device,
                    curriculum=curriculum.environment_config(), perception=config.perception)
                try:
                    timing_env.configure_perception(model.perception_state())
                    timing_env.set_training_round(curriculum.completed_rounds)
                    atomic_json(output / 'inference_timing.json', inference_timing(model, timing_env))
                finally:
                    timing_env.close()
                    del timing_env
            status = emit('training_stopped', reason=reason, completed_rounds=curriculum.completed_rounds,
                curriculum=curriculum.state_dict(), checkpoint=str(checkpoint), arm_charged=ledger.charged(),
                accounting=ledger.report(), resources=monitor.check(), diagnostic_only=config.diagnostic)
    except BaseException as error:
        ledger.reconcile_uncertain()
        status = emit('training_error', error=repr(error), completed_rounds=curriculum.completed_rounds,
                      latest_checkpoint=str(checkpoint), accounting=ledger.report())
        raise
    finally:
        if env is not None:
            env.close()
        atomic_json(output / 'status.json', status)
        atomic_json(output / 'active_time.json', active_time())

    complete = curriculum.stage == 'C' and curriculum.stage_rounds >= STAGE_LIMITS['C']
    del model, learner, teachers, frozen_s1, env
    release_host_memory()
    torch.cuda.empty_cache()
    if complete and not config.diagnostic and not curriculum.guard_stop:
        best_record = read_json(output / 'best.json')
        if not best_record:
            final = dict(passed=False, reason='no_development_and_pressure_eligible_candidate')
        else:
            best = output / 'best.pt'
            if sha256(best) != best_record['checkpoint_sha256']:
                raise RuntimeError('best checkpoint changed after selection')
            with ResourceMonitor(config.device, gpu=gpu) as final_monitor:
                reports = {}
                for suite in ('final', 'pressure_final'):
                    def progress(row):
                        emit('final_progress', **row)
                        final_monitor.check()
                    reports[suite] = run_evaluation(best, output / suite, suite=suite, stage='C', level=3,
                        device=config.device, code_sha256=expected['code_sha256'],
                        ledger_path=project / 'evaluation_costs.jsonl', progress=progress)
                final = dict(passed=all(r['passed'] for r in reports.values()),
                             checkpoint_sha256=sha256(best), reports=reports, resources=final_monitor.check())
        atomic_json(output / 'final_acceptance.json', final)
        status.update(passed=final['passed'], final_acceptance=str(output / 'final_acceptance.json'))
        atomic_json(output / 'status.json', status)
    return status


def verify_selection(selection):
    from .cases import digest
    if not isinstance(selection, dict) or selection.get('selection_sha256') != digest(
            {k: v for k, v in selection.items() if k != 'selection_sha256'}):
        raise ValueError('frozen pilot selection digest mismatch')
    if selection.get('passed'):
        winner = selection.get('winner') or {}
        if not winner.get('eligible') or winner.get('arm') not in ('full', 'heuristic', 'fpm'):
            raise ValueError('invalid pilot winner')
        if sha256(winner['checkpoint']) != winner['checkpoint_sha256']:
            raise ValueError('selected checkpoint changed')
    return selection


def _pilot_candidate(project, arm, config):
    output = Path(project) / 'arms' / arm
    evaluations = output / 'evaluations'
    bound250 = read_json(evaluations / 'round_000250/checkpoint.json', {})
    bound300 = read_json(evaluations / 'round_000300/checkpoint.json', {})
    alpha, first = 0., None
    for number, bound in ((250, bound250), (300, bound300)):
        if not bound:
            continue
        path = Path(bound['checkpoint'])
        if sha256(path) != bound['checkpoint_sha256']:
            raise ValueError('pilot bound checkpoint changed')
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state['completed_rounds'] != number or state['config']['perception'] != arm:
            raise ValueError('pilot checkpoint has incorrect identity')
        if number == 300:
            alpha = state['perception']['alpha']
            first = state['learner']['perception_supervisor'].get('first_alpha_one_round')
        del state
    status = read_json(output / 'status.json', {})
    timing = read_json(output / 'inference_timing.json', {})
    return dict(arm=arm, alpha=alpha,
        resource_receipt=read_json(output / 'resource_admission_A_0.json'),
        report250=read_json(evaluations / 'round_000250/a0/result.json'),
        report300=read_json(evaluations / 'round_000300/a0/result.json'),
        pressure_report=read_json(evaluations / 'round_000300/pressure_dev/result.json'),
        wall_seconds=read_json(output / 'active_time.json', {}).get('seconds', float('inf')),
        inference_p95=timing.get('p95_seconds', float('inf')),
        completed_rounds=status.get('completed_rounds', 0),
        charged_samples=LearningBudget(project, replace(config, perception=arm), pilot=True).charged(),
        checkpoint=bound300.get('checkpoint'), checkpoint_sha256=bound300.get('checkpoint_sha256'),
        checkpoint250_sha256=bound250.get('checkpoint_sha256'),
        checkpoint300_sha256=bound300.get('checkpoint_sha256'), first_alpha_one_round=first)


def pilot(config, project, *, gpu=None, continue_winner=True):
    from .experiments import ARMS, select_pilot
    config.validate()
    if config.diagnostic:
        raise ValueError('formal comparison cannot use diagnostic environments')
    project = Path(project)
    bind_project(config, project, gpu)
    selection = read_json(project / 'pilot_selection.json')
    if selection is None:
        for arm in ARMS:
            output = project / 'arms' / arm
            prior = read_json(output / 'status.json', {})
            if prior.get('reason') != 'pilot_complete' or prior.get('completed_rounds') != PILOT_ROUNDS:
                train(replace(config, perception=arm), output, project=project, gpu=gpu,
                      stop_after=PILOT_ROUNDS, pilot=True)
            release_host_memory()
            torch.cuda.empty_cache()
        candidates = [_pilot_candidate(project, arm, config) for arm in ARMS]
        atomic_json(project / 'pilot_candidates.json', candidates)
        selection = select_pilot(candidates)
        atomic_json(project / 'pilot_selection.json', selection)
    verify_selection(selection)
    emit('pilot_selection', **selection)
    if selection['passed'] and continue_winner:
        arm = selection['winner']['arm']
        return train(replace(config, perception=arm), project / 'arms' / arm,
                     project=project, gpu=gpu, selection=selection)
    return selection
