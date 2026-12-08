"""Start a separately identified training run from a verified R4 checkpoint."""
import fcntl
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
import tempfile

from src.tasks.velocity.v10.checkpoint import BudgetLedger, atomic_json, sha256, state_fingerprint
from .spec import Curriculum, FORMAL_ENV_COUNTS, stage_limits
from .state import identity, load_checkpoint

KIND = 'r4-checkpoint-continuation'
JOURNALS = ('learning_costs.jsonl', 'evaluation_costs.jsonl')


def continuation_source(project, requested=None):
    path = Path(project) / 'continuation.json'
    receipt = json.loads(path.read_text()) if path.exists() else {}
    source = Path(requested).expanduser().resolve() if requested is not None else None
    if receipt.get('kind') != KIND:
        return source
    recorded = Path(receipt['source_checkpoint'])
    if source is not None and source != recorded:
        raise ValueError('continuation output belongs to a different checkpoint')
    return recorded


def _v2_baseline(arm, state, old, ledger):
    """The post-evaluation checkpoint must contain the very policy graded at 800."""
    from .diagnostics_v2 import protection_gate
    directory = arm / 'evaluations' / 'round_000800'
    binding = json.loads((directory / 'checkpoint.json').read_text())
    completed = json.loads((directory / 'complete.json').read_text())
    report = json.loads((directory / 'dev' / 'result.json').read_text())
    path = Path(binding['checkpoint']).resolve()
    if (path.parent != arm or binding['round'] != 800 or completed['suites'] != ['dev']
            or completed['checkpoint'] != str(path) or binding['checkpoint_sha256'] != sha256(path)
            or report['checkpoint_sha256'] != binding['checkpoint_sha256']
            or report['identity']['code_sha256'] != old['code_sha256']
            or (report['stage'], report['level']) != ('A', 0)):
        raise ValueError('evaluated V1 baseline identity mismatch')
    evaluated = load_checkpoint(path, old, ledger)
    if (evaluated['completed_rounds'] != 800 or evaluated['perception'] != state['perception']
            or state_fingerprint(evaluated['model']) != state_fingerprint(state['model'])):
        raise ValueError('source weights differ from evaluated V1 policy')
    guard = protection_gate(report, directory / 'dev')
    course = Curriculum.from_state(state['curriculum'], training_profile='recovery-v1')
    course.training_profile = 'recovery-v2'
    course.motor_level = 0
    course.mastered_groups = guard['passed_groups']
    course.last_diagnostic_round = 800
    course.assess_motor(report)
    return dict(evaluated_sha256=binding['checkpoint_sha256'], result_sha256=sha256(directory / 'dev' / 'result.json'),
                manifest_sha256=report['manifest_sha256'], initial_course=course.state_dict(),
                source_fingerprints=migration_fingerprints(state))


def migration_fingerprints(state):
    """Compare model and all training data that must survive the profile change."""
    learner = state['learner']
    return {key: state_fingerprint(value) for key, value in (
        ('model', state['model']), ('optimizer', learner['optimizer']), ('learner_rng', learner['rng']),
        ('global_rng', state['rng']), ('perception', state['perception']),
        ('counters', (learner['last_round'], learner['policy_updates'], learner['value_updates'])),
        ('sampler', (state['env']['rng'], state['env']['episode_ids'], state['env']['role_cursors'])))}


def load_continuation(path, config, gpu=None):
    source = Path(path).expanduser().resolve(strict=True)
    arm_dir = source.parent
    old = json.loads((arm_dir / 'identity.json').read_text())
    new = identity(config, gpu=gpu)
    old_count = old['config']['num_envs']
    v3 = config.training_profile == 'recovery-v3'
    if v3:
        from .migration_v3 import SOURCE
        if (source.name != 'round_000900_002.pt' or sha256(source) != SOURCE
                or old_count != 4096 or config.num_envs != 8096
                or old['config'].get('training_profile') != 'recovery-v2'):
            raise ValueError('only the pinned V2 round 900 source may expand to 8096')
    if (not config.skip_teacher_evaluation or config.diagnostic or arm_dir.name != config.perception
            or arm_dir.parent.name != 'arms' or old_count not in FORMAL_ENV_COUNTS
            or (config.num_envs > old_count and not v3)):
        raise ValueError('checkpoint continuation needs a compatible trusted formal arm and environment count')
    source_profile = old['config'].get('training_profile', 'legacy')
    target_profile = config.training_profile
    upgrade = source_profile != target_profile
    target = dict(new['config'], training_profile=target_profile)
    compatible = dict(old['config'], training_profile=source_profile, num_envs=config.num_envs)
    if upgrade:
        if (source_profile, target_profile, compatible['rounds'], config.rounds) not in (
                ('recovery-v2', 'recovery-v3', 5000, 5000),
                ('legacy', 'recovery-v1', 4000, 5000), ('recovery-v1', 'recovery-v2', 5000, 5000)):
            raise ValueError('unsupported checkpoint training profile transition')
        compatible.update(training_profile=target_profile, rounds=config.rounds)
    if compatible != target:
        raise ValueError('only num_envs may change outside the explicit training profile transition')
    for key in ('schema', 'recipe', 'gpu_uuid', 'teachers', 'packages'):
        if old[key] != new[key]:
            raise ValueError(f'checkpoint continuation identity mismatch: {key}')
    source_project = arm_dir.parent.parent
    for name in JOURNALS:
        if not (source_project / name).is_file():
            raise ValueError(f'missing source journal: {name}')
    source_ledger = BudgetLedger(source_project / JOURNALS[0])
    state = load_checkpoint(source, old, source_ledger)
    curriculum = Curriculum.from_state(state['curriculum'], training_profile=source_profile)
    if state['env'].get('training_profile', 'legacy') != source_profile:
        raise ValueError('source environment and checkpoint training profiles differ')
    if upgrade and target_profile == 'recovery-v1' and (curriculum.stage, curriculum.level, curriculum.completed_rounds,
                    curriculum.stage_rounds, curriculum.last_evaluation_round) != ('A', 0, 500, 500, 500):
        raise ValueError('recovery-v1 import requires an evaluated legacy A/0 round-500 checkpoint')
    if (not 0 <= state['completed_rounds'] <= config.rounds
            or state['completed_rounds'] != curriculum.completed_rounds
            or len(state['env']['episode_ids']) != old_count):
        raise ValueError('invalid source checkpoint round or environment counters')
    if target_profile == 'recovery-v2':
        if (not upgrade or config.perception != 'heuristic' or old_count != 4096 or config.num_envs != 4096
                or (curriculum.stage, curriculum.level, curriculum.completed_rounds,
                    curriculum.stage_rounds, curriculum.last_evaluation_round) != ('A', 0, 800, 800, 800)
                or state['learner']['last_round'] != 800 or state['learner']['training_profile'] != source_profile
                or state['perception']['alpha'] != 1. or state['perception']['arm'] != 'heuristic'):
            raise ValueError('recovery-v2 requires evaluated V1 A/0 round 800, heuristic, 4096 environments')
        baseline = _v2_baseline(arm_dir, state, old, source_ledger)
    if v3:
        from .migration_v3 import baseline as verify_baseline
        baseline = verify_baseline(source, state, old, source_ledger)
    previous = source_project / 'continuation.json'
    prior = json.loads(previous.read_text()) if previous.is_file() else {}
    delta = (old_count - config.num_envs) * config.rollout
    offsets = dict(arm=0, stage={})
    if prior.get('kind') == KIND:
        offsets = dict(arm=prior['budget_offsets']['arm'], stage=dict(prior['budget_offsets']['stage']))
    offsets['arm'] += curriculum.completed_rounds * delta
    offsets['stage'][curriculum.stage] = offsets['stage'].get(curriculum.stage, 0) + curriculum.stage_rounds * delta
    receipt = dict(kind=KIND, arm=config.perception, source_checkpoint=str(source),
        source_sha256=json.loads(source.with_suffix('.sha256.json').read_text())['sha256'],
        source_code_sha256=old['code_sha256'], target_code_sha256=new['code_sha256'],
        source_num_envs=old_count, config=new['config'], completed_rounds=curriculum.completed_rounds,
        curriculum=state['curriculum'], budget_offsets=offsets)
    if upgrade:
        prior_a = stage_limits(source_profile)['A']
        new_a = stage_limits(target_profile)['A']
        if target_profile in ('recovery-v2', 'recovery-v3'):
            receipt['baseline'] = baseline
        receipt.update(training_upgrade=f'{source_profile}-to-{target_profile}',
            source_training_profile=source_profile, target_training_profile=target_profile,
            training_objective_change=dict(
                source_total_round_limit=old['config']['rounds'], target_total_round_limit=config.rounds,
                source_a_round_limit=prior_a, target_a_round_limit=new_a,
                additional_a_rounds=new_a - prior_a,
                additional_a_samples=(new_a - prior_a) * config.num_envs * config.rollout))
    return state, receipt


def _prefix_digest(handle, size):
    digest = hashlib.sha256()
    remaining = size
    while remaining:
        chunk = handle.read(min(remaining, 8 << 20))
        if not chunk:
            raise ValueError('continuation journal is shorter than its inherited prefix')
        digest.update(chunk)
        remaining -= len(chunk)
    return digest.hexdigest()


def _copy_journal(handle, destination, entry):
    size, digest = entry['bytes'], entry['sha256']
    if destination.exists():
        if destination.is_symlink() or destination.stat().st_nlink != 1 or destination.stat().st_size != size:
            raise ValueError('existing continuation journal size or type differs')
        with destination.open('rb') as existing:
            if _prefix_digest(existing, size) != digest:
                raise ValueError('existing journal differs from the checkpoint continuation source')
        return
    handle.seek(0)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        temp = Path(output.name)
        try:
            remaining = size
            result = hashlib.sha256()
            while remaining:
                chunk = handle.read(min(remaining, 8 << 20))
                if not chunk:
                    raise ValueError('source journal truncated during continuation')
                result.update(chunk)
                output.write(chunk)
                remaining -= len(chunk)
            if result.hexdigest() != digest:
                raise ValueError('source journal changed since continuation began')
            output.flush()
            os.fsync(output.fileno())
            os.replace(temp, destination)
        finally:
            temp.unlink(missing_ok=True)


def prepare_continuation(project, config, source, gpu=None):
    project = Path(project).resolve()
    source = Path(source).expanduser().resolve()
    source_project = source.parents[2]
    if project.is_relative_to(source_project):
        raise ValueError('checkpoint continuation requires a separate output project')
    receipt_path = project / 'continuation.json'
    # Training starts only after the journal copies and provenance are durable.
    # Serialize initializers and allow a retry after either journal was copied.
    with ExitStack() as stack:
        fd = os.open(project, os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX)
        existing = None
        if receipt_path.exists():
            existing = json.loads(receipt_path.read_text())
            expected = identity(config, gpu=gpu)
            if (existing.get('kind') != KIND or existing['source_checkpoint'] != str(source)
                    or existing['config'] != expected['config']
                    or existing['target_code_sha256'] != expected['code_sha256']):
                raise ValueError('continuation provenance differs from existing output')
            if config.training_profile == 'recovery-v3':
                from .migration_v3 import validate_receipt
                validate_receipt(existing)
            for name in JOURNALS:
                entry = existing['journals'][name]
                path = project / name
                if path.is_symlink() or path.stat().st_nlink != 1:
                    raise ValueError('continuation journal must be a private copy')
                with path.open('rb') as journal:
                    if _prefix_digest(journal, entry['bytes']) != entry['sha256']:
                        raise ValueError('inherited journal prefix changed')
            arm = project / 'arms' / config.perception
            if any(arm.glob('round_*_*.pt')):
                # recover_latest verifies the committed local state and its ledger.
                return None
            if config.training_profile == 'recovery-v3' and any(
                    (project / name).stat().st_size != existing['journals'][name]['bytes'] for name in JOURNALS):
                raise ValueError('V3 local checkpoints missing after new physical charges')
        state, receipt = load_continuation(source, config, gpu)
        if existing:
            if any(existing.get(k) != v for k, v in receipt.items()):
                raise ValueError('continuation source changed before its first local checkpoint')
        else:
            if (project / 'arms').exists():
                raise ValueError('checkpoint continuation needs an unused output project')
            pending = project / 'continuation.pending.json'
            handles = [stack.enter_context((source_project / name).open('rb')) for name in JOURNALS]
            for handle in handles:
                fcntl.flock(handle, fcntl.LOCK_SH)
            if pending.exists():
                plan = json.loads(pending.read_text())
                if any(plan.get(k) != v for k, v in receipt.items()):
                    raise ValueError('pending continuation belongs to a different checkpoint')
                receipt = plan
            else:
                entries = {}
                for name, handle in zip(JOURNALS, handles, strict=True):
                    size = os.fstat(handle.fileno()).st_size
                    entries[name] = dict(bytes=size, sha256=_prefix_digest(handle, size))
                receipt['journals'] = entries
                atomic_json(pending, receipt)
                os.fsync(fd)
            if config.training_profile == 'recovery-v3':
                from .migration_v3 import validate_receipt
                validate_receipt(receipt)
            for name, handle in zip(JOURNALS, handles, strict=True):
                _copy_journal(handle, project / name, receipt['journals'][name])
            ledger = BudgetLedger(project / JOURNALS[0])
            ledger.assert_checkpoint_not_ahead(state['accounting']['charged'])
            receipt['historical_learning'] = ledger.totals()
            atomic_json(receipt_path, receipt)
            os.fsync(fd)
            pending.unlink(missing_ok=True)
    state['config'] = receipt['config']
    state['code_sha256'] = receipt['target_code_sha256']
    state['env']['episode_ids'] = state['env']['episode_ids'][:config.num_envs]
    if receipt.get('training_upgrade'):
        state['training_upgrade'] = receipt['training_upgrade']
        if config.training_profile == 'recovery-v3':
            from .curriculum_v3 import migrate_sampler
            course = Curriculum.from_state(receipt['baseline']['initial_course'], config.training_profile)
            state['env'] = migrate_sampler(state['env'], course.environment_config())
        state['env']['training_profile'] = config.training_profile
        curriculum = Curriculum.from_state(state['curriculum'])
        if config.training_profile in ('recovery-v2', 'recovery-v3'):
            curriculum = Curriculum.from_state(receipt['baseline']['initial_course'], training_profile=config.training_profile)
            state['learner']['training_profile'] = config.training_profile
        curriculum.training_profile = config.training_profile
        curriculum.motor_level = 0
        curriculum.exhausted = curriculum.stage_rounds >= stage_limits(config.training_profile)[curriculum.stage]
        state['curriculum'] = curriculum.state_dict()
        state['env']['curriculum'] = curriculum.environment_config()
    return state
