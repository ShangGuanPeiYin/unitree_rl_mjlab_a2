#!/usr/bin/env python3
"""Check, compare, resume, evaluate, or record the reviewed A2 R4 experiment."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ARMS = ('full', 'heuristic', 'fpm')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('check', 'pilot', 'train', 'eval', 'play'), default='check')
    p.add_argument('--perception', choices=ARMS, help='Diagnostic arm, or assert the frozen selected/checkpoint arm')
    p.add_argument('--pilot-only', action='store_true', help='Finish the three-arm pilot and selection without continuing the winner')
    p.add_argument('--skip-teacher-evaluation', action='store_true',
        help='Trust the fixed teachers as requested by the user; enable their existing auxiliary domains without qualification sampling')
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--num-envs', type=int, default=8096)
    p.add_argument('--rollout', type=int, default=48)
    p.add_argument('--rounds', type=int, default=None, help='Default: 4000 legacy, 5000 recovery-v1/v2/v3')
    p.add_argument('--training-profile', choices=('legacy', 'recovery-v1', 'recovery-v2', 'recovery-v3'), default='legacy',
        help='Explicit training objective/curriculum revision; recovery-v1 imports round 500, recovery-v2 imports evaluated V1 round 800, recovery-v3 imports stopped V2 round 900')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--output', type=Path, default=ROOT / 'logs/a2_multiskill/r4_N8096', help='Shared project root; arm runs live under arms/<arm>')
    p.add_argument('--checkpoint', type=Path, help='A paired R4 checkpoint for eval/play; its stored arm and FPM are authoritative')
    p.add_argument('--continue-from', type=Path,
        help='Continue one checkpoint in a new project, preserving learning state while changing environment count')
    p.add_argument('--stop-after', type=int, help='Stop training at this completed global round without changing the run identity')
    p.add_argument('--diagnostic', action='store_true', help='Separate engineering run, never formal resource or skill admission')
    p.add_argument('--diagnostic-stage', choices=('A', 'B', 'C'), default='A')
    p.add_argument('--diagnostic-level', type=int, choices=range(4), default=0)
    p.add_argument('--suite', choices=('dev', 'final', 'quick', 'sentinel', 'pressure_dev', 'pressure_final'), default='dev')
    p.add_argument('--stage', choices=('A', 'B', 'C'), default='C')
    p.add_argument('--level', type=int, choices=range(4), default=3)
    p.add_argument('--evaluation-output', type=Path)
    p.add_argument('--case-json', type=Path)
    p.add_argument('--video', type=Path)
    return p


def validate_arguments(args):
    if args.rounds is None:
        args.rounds = 5000 if args.training_profile != 'legacy' else 4000
    if args.training_profile != 'legacy' and args.mode == 'pilot':
        raise ValueError(f'{args.training_profile} is a checkpoint continuation, not a new pilot')
    if args.threads < 1 or args.stop_after is not None and args.stop_after < 0:
        raise ValueError('positive thread count and nonnegative stop-after required')
    if args.pilot_only and args.mode != 'pilot':
        raise ValueError('--pilot-only requires --mode pilot')
    if args.skip_teacher_evaluation and args.mode not in ('check', 'pilot', 'train'):
        raise ValueError('--skip-teacher-evaluation belongs to check/pilot/train')
    if args.mode == 'pilot' and (args.diagnostic or args.perception is not None or args.stop_after is not None):
        raise ValueError('the formal pilot always runs full/heuristic/fpm in order to round 300')
    if args.checkpoint is not None and args.mode not in ('eval', 'play'):
        raise ValueError('--checkpoint belongs to eval/play; training resumes the bound arm state')
    if args.continue_from is not None and (args.mode != 'train' or args.diagnostic):
        raise ValueError('--continue-from requires non-diagnostic --mode train')
    if args.stop_after is not None and args.mode != 'train':
        raise ValueError('--stop-after belongs to --mode train')
    if args.case_json is not None and args.mode != 'play':
        raise ValueError('--case-json belongs to --mode play')
    if args.mode == 'train' and not args.diagnostic and (args.diagnostic_stage, args.diagnostic_level) != ('A', 0):
        raise ValueError('formal training resumes its saved curriculum; diagnostic stage overrides are forbidden')
    return args


def read_selection(project):
    """Resolve only the frozen, hash-bound winner; never rank again at resume."""
    from src.tasks.velocity.multiskill.cases import digest
    from src.tasks.velocity.multiskill.experiments import PROTOCOL
    from src.tasks.velocity.v10.checkpoint import sha256
    project = Path(project).resolve()
    path = project / 'pilot_selection.json'
    if not path.is_file():
        raise ValueError('formal training requires pilot_selection.json; first run --mode pilot')
    selection = json.loads(path.read_text())
    fingerprint = selection.get('selection_sha256')
    if selection.get('protocol') != PROTOCOL or fingerprint != digest({k: v for k, v in selection.items() if k != 'selection_sha256'}):
        raise ValueError('frozen pilot selection identity is invalid')
    winner = selection.get('winner')
    if not selection.get('passed') or not isinstance(winner, dict) or not winner.get('eligible') or winner.get('arm') not in ARMS:
        raise ValueError('the pilot has no qualified winner; training cannot choose another arm')
    checkpoint = Path(winner.get('checkpoint', ''))
    checkpoint = (checkpoint if checkpoint.is_absolute() else project / checkpoint).resolve()
    arm_dir = project / 'arms' / winner['arm']
    if not checkpoint.is_relative_to(arm_dir.resolve()) or not checkpoint.is_file():
        raise ValueError('selected checkpoint is outside its bound arm or missing')
    if sha256(checkpoint) != winner.get('checkpoint_sha256'):
        raise ValueError('selected pilot checkpoint SHA256 changed')
    return selection


def training_target(args, config):
    project = args.output.expanduser().resolve()
    from src.tasks.velocity.multiskill.continuation import continuation_source
    source = continuation_source(project, args.continue_from)
    if source is not None:
        if (project / 'pilot_selection.json').exists() or args.diagnostic:
            raise ValueError('checkpoint continuation requires its own project')
        local = sorted((project / 'arms' / source.parent.name).glob('round_*_*.pt'))
        arm = checkpoint_metadata(local[-1] if local else source)['arm']
        if args.perception is not None and args.perception != arm:
            raise ValueError('--perception disagrees with the continuation checkpoint')
        args.continue_from = source
        return replace(config, perception=arm).validate(), project / 'arms' / arm, None
    if args.diagnostic:
        if (project / 'pilot_selection.json').exists():
            raise ValueError('diagnostic training needs a separate project from the frozen formal selection')
        arm = args.perception or config.perception
        return replace(config, perception=arm).validate(), project / 'arms' / arm, None
    selection = read_selection(project)
    arm = selection['winner']['arm']
    if args.perception is not None and args.perception != arm:
        raise ValueError('--perception disagrees with the frozen pilot winner')
    return replace(config, perception=arm).validate(), project / 'arms' / arm, selection


def frozen_best(project, checkpoint=None):
    from src.tasks.velocity.v10.checkpoint import sha256
    from src.tasks.velocity.multiskill.continuation import continuation_source
    source = continuation_source(project)
    arm = source.parent.name if source is not None else read_selection(project)['winner']['arm']
    if arm not in ARMS:
        raise ValueError('invalid checkpoint continuation arm')
    arm_dir = Path(project).resolve() / 'arms' / arm
    receipt = arm_dir / 'best.json'
    if not receipt.is_file():
        raise ValueError('final acceptance requires a frozen development-and-pressure-selected best.json')
    best = json.loads(receipt.read_text())
    selected = Path(best.get('checkpoint', arm_dir / 'best.pt'))
    selected = selected if selected.is_absolute() else arm_dir / selected
    selected = selected.resolve()
    actual = selected if checkpoint is None else Path(checkpoint).expanduser().resolve()
    if (not best.get('eligible') or not selected.is_file() or not actual.is_file() or not actual.is_relative_to(arm_dir.resolve())
            or sha256(actual) != best.get('checkpoint_sha256') or sha256(selected) != best.get('checkpoint_sha256')):
        raise ValueError('final checkpoint is not the frozen qualified best checkpoint')
    return actual, arm_dir


def checkpoint_metadata(checkpoint):
    """Validate the policy/FPM/alpha pair on CPU before selecting its output arm."""
    import torch
    from src.tasks.velocity.multiskill.model import load_inference_policy
    from src.tasks.velocity.multiskill.spec import SCHEMA, RECIPE
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if state.get('schema') != SCHEMA or state.get('recipe') != RECIPE:
        raise ValueError('eval/play requires a paired R4 experiment checkpoint')
    model = load_inference_policy(state, device='cpu')
    metadata = model.checkpoint_metadata()
    del model, state
    return metadata


def check_report(config, project):
    import torch
    from src.tasks.velocity.multiskill.model import create_models
    from src.tasks.velocity.multiskill.cases import build_manifest, manifest_summary
    from src.tasks.velocity.multiskill.experiments import (
        evaluation_budget_plan, recovery_evaluation_budget_plan, build_manifest as experiment_manifest)
    from src.tasks.velocity.multiskill.spec import role_counts, PROJECT_SAMPLE_CAP
    from src.tasks.velocity.multiskill.state import identity
    expected = identity(config)
    models = {}
    obs = dict(proprio=torch.zeros(1,45), history=torch.zeros(1,5,45),
        heightmap=torch.zeros(1,3,40,30), full_heightmap=torch.zeros(1,3,48,30),
        published_heightmap=torch.zeros(1,3,48,30), route_error=torch.tensor([[0.,0.,1.]]),
        privileged=torch.zeros(1,35), future_patches=torch.zeros(1,4,3,7,7),
        support_patches=torch.zeros(1,4,3,5,5), future_xy=torch.zeros(1,4,2),
        support_xy=torch.zeros(1,4,2), event_score=torch.ones(1,4))
    for arm in ARMS:
        model, teacher = create_models(device='cpu', perception_arm=arm,
            **({'training_profile': config.training_profile} if config.training_profile != 'legacy' else {}))
        if config.training_profile != 'legacy':
            obs['task_context'] = torch.zeros(1,16)
        with torch.no_grad():
            if not torch.equal(model(obs), teacher(obs)):
                raise RuntimeError(f'{arm}: alpha0 is not exactly the immutable S1 policy')
            if torch.count_nonzero(model.evaluate(obs)):
                raise RuntimeError(f'{arm}: initial critic output must be zero')
            model.publish_perception(alpha=1.)
            actor_obs = obs if arm == 'full' else {k:v for k,v in obs.items()
                if k not in ('heightmap','full_heightmap','published_heightmap')}
            if not torch.isfinite(model(actor_obs)).all():
                raise RuntimeError(f'{arm}: nonfinite final perception path')
        models[arm] = dict(source_exact=True, initial_value_zero=True, alpha_one_forward_finite=True,
                           parameters=sum(p.numel() for p in model.parameters()))
        del model, teacher
    if config.training_profile != 'legacy':
        bound = Path(project) / 'evaluation_budget.json'
        prior = json.loads(bound.read_text()) if bound.exists() else {}
        budget = recovery_evaluation_budget_plan(prior.get('historical_charged', 34_955_252 if config.training_profile == 'recovery-v3' else 0), training_profile=config.training_profile)
    else:
        budget = evaluation_budget_plan()
    if not budget['passed']:
        raise RuntimeError('frozen physical evaluation plan exceeds the project cap')
    suites = dict(final=manifest_summary(build_manifest('final')),
        development=manifest_summary(build_manifest('dev', stage='C', level=3)))
    suites.update({name:manifest_summary(experiment_manifest(name)) for name in ('quick','sentinel','pressure')})
    return dict(passed=True, executed_training=False, executed_physical_samples=0,
        identity=expected, output=str(project), models=models, sample_cap=config.sample_cap,
        project_learning_cap=PROJECT_SAMPLE_CAP, evaluation_budget=budget,
        roles={s:role_counts(config.num_envs,s,training_profile=config.training_profile) for s in 'ABC'}, suites=suites,
        resource_status='unverified_requires_actual_arm_alpha1_joint_PPO_restore_and_FPM_path_measurements')


def _failed(result):
    if result.get('passed') is False:
        return True
    return result.get('reason') in ('stage_budget_exhausted','physical_budget_exhausted',
                                    'project_budget_exhausted','no_qualified_pilot_winner')


def evaluate(args, project, checkpoint, arm_dir, code_sha256, monitor):
    from src.tasks.velocity.multiskill.evaluation import run_evaluation
    from src.tasks.velocity.v10.checkpoint import atomic_json, sha256
    if args.suite in ('final', 'pressure_final'):
        # Automatic and manual acceptance share one immutable cache.  A new
        # output path must not silently turn the final suite into a new trial.
        destination = arm_dir / args.suite
        if args.evaluation_output is not None and args.evaluation_output.expanduser().resolve() != destination.resolve():
            raise ValueError('final acceptance uses the frozen arm final/pressure_final directories')
    else:
        destination = args.evaluation_output or arm_dir / ('manual_'+args.suite)
    def progress(row):
        monitor.check()
        print(json.dumps(row, default=str), flush=True)
    stage, level = ('C', 3) if args.suite in ('final', 'pressure_final') else (args.stage, args.level)
    shared = dict(stage=stage, level=level, device=args.device,
                  code_sha256=code_sha256, seed=args.seed,
                  ledger_path=project / 'evaluation_costs.jsonl', progress=progress)
    result = run_evaluation(checkpoint, destination, suite=args.suite, **shared)
    if args.suite == 'final':
        pressure_output = Path(destination).parent / 'pressure_final'
        pressure = run_evaluation(checkpoint, pressure_output, suite='pressure_final', **shared)
        acceptance = dict(passed=bool(result['passed'] and pressure['passed']),
            checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
            core=str(Path(destination)/'result.json'), pressure=str(pressure_output/'result.json'),
            core_passed=result['passed'], pressure_passed=pressure['passed'])
        atomic_json(arm_dir / 'final_acceptance.json', acceptance)
        return acceptance
    return result


def main(argv=None):
    args = validate_arguments(parser().parse_args(argv))
    project = args.output.expanduser().resolve()
    os.environ.pop('DISPLAY', None)
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import torch
    torch.set_num_threads(args.threads)
    from src.tasks.velocity.multiskill.spec import TrainConfig
    from src.tasks.velocity.multiskill.state import identity
    config = TrainConfig(num_envs=args.num_envs, rollout=args.rollout, seed=args.seed,
        rounds=args.rounds, device=args.device, diagnostic=args.diagnostic,
        perception=args.perception or ('heuristic' if args.training_profile == 'recovery-v3' else 'fpm'), skip_teacher_evaluation=args.skip_teacher_evaluation,
        training_profile=args.training_profile).validate()
    if args.mode == 'check':
        print(json.dumps(check_report(config, project), indent=2))
        return 0
    selection = None
    if args.mode == 'train':
        config, arm_dir, selection = training_target(args, config)
    elif args.mode in ('eval','play'):
        if args.mode == 'eval' and args.suite in ('final','pressure_final'):
            checkpoint, arm_dir = frozen_best(project, args.checkpoint)
        elif args.checkpoint is not None:
            checkpoint = args.checkpoint.expanduser().resolve()
        else:
            receipt = read_selection(project)
            checkpoint = project / 'arms' / receipt['winner']['arm'] / 'best.pt'
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run with the server a2 environment')
    torch.cuda.set_device(args.device)
    from src.tasks.velocity.multiskill.resources import resolve_gpu, execution_lease, ResourceMonitor
    gpu = resolve_gpu(args.device)
    os.environ.setdefault('MUJOCO_EGL_DEVICE_ID', str(gpu['index']))
    expected = identity(config, gpu=gpu)
    with execution_lease(gpu), ResourceMonitor(args.device, gpu=gpu) as monitor:
        if args.mode == 'pilot':
            from src.tasks.velocity.multiskill.train import pilot
            result = pilot(config, project, gpu=gpu, continue_winner=not args.pilot_only)
        elif args.mode == 'train':
            from src.tasks.velocity.multiskill.train import train
            result = train(config, arm_dir, project=project, gpu=gpu, stop_after=args.stop_after,
                pilot=False, selection=selection, diagnostic_stage=args.diagnostic_stage,
                diagnostic_level=args.diagnostic_level, continue_from=args.continue_from)
        else:
            metadata = checkpoint_metadata(checkpoint)
            arm = metadata['arm']
            if args.mode == 'eval' and args.suite in ('final', 'pressure_final') and arm != arm_dir.name:
                raise ValueError('frozen best receipt and checkpoint perception arm disagree')
            if args.perception is not None and args.perception != arm:
                raise ValueError('--perception cannot override the arm stored in a checkpoint')
            arm_dir = project / 'arms' / arm
            if args.mode == 'eval':
                result = evaluate(args, project, checkpoint, arm_dir, expected['code_sha256'], monitor)
            else:
                from src.tasks.velocity.multiskill.video import play_case
                case = json.loads(args.case_json.read_text()) if args.case_json else None
                result = play_case(checkpoint, args.video or arm_dir/'play.mp4', case=case,
                    device=args.device, seed=args.seed, code_sha256=expected['code_sha256'],
                    ledger_path=project/'evaluation_costs.jsonl')
        resources = monitor.check()
        print(json.dumps(dict(result=result,resources=resources), ensure_ascii=False, default=str))
        return 2 if _failed(result) else 0


if __name__ == '__main__':
    raise SystemExit(main())
