"""Checkpoint migration keeps model state and prior physical costs in a separate project."""
from dataclasses import asdict, replace

import pytest
import torch

from src.tasks.velocity.multiskill import continuation
from src.tasks.velocity.multiskill.accounting import LearningBudget
from src.tasks.velocity.multiskill.evaluation import EvaluationCosts
from src.tasks.velocity.multiskill.spec import Curriculum, TrainConfig
from src.tasks.velocity.v10.checkpoint import atomic_json, sha256


@pytest.fixture
def branch(tmp_path, monkeypatch):
    old = TrainConfig(perception='heuristic', skip_teacher_evaluation=True)
    new = replace(old, num_envs=4096)
    project = tmp_path / 'parent'
    target = tmp_path / 'child'
    target.mkdir()
    arm = project / 'arms' / 'heuristic'
    arm.mkdir(parents=True)
    cost = old.num_envs * old.rollout * 300
    learning = LearningBudget(project, old)
    assert learning.reserve_step('first-300', cost, 'A')
    learning.mark_executed('first-300')
    learning.record_round_update('updates', 'A', cost)
    evaluation = EvaluationCosts(project / 'evaluation_costs.jsonl')
    evaluation.reserve(20, {})
    recorded = dict(schema='schema', recipe='r4', teachers={}, packages={}, gpu_uuid='gpu',
                    config=asdict(old), code_sha256='old', initial_curriculum=dict(stage='A', level=0))
    atomic_json(arm / 'identity.json', recorded)
    fresh = dict(recorded, config=asdict(new), code_sha256='new')
    fresh.pop('initial_curriculum')
    monkeypatch.setattr(continuation, 'identity', lambda cfg, gpu: dict(fresh,config=asdict(cfg)))
    source = arm / 'round_000300_000.pt'
    torch.save(dict(**recorded, env=dict(episode_ids=list(range(8096)), role_cursors={'UP': 823}),
                    model=dict(weight=torch.arange(12)), completed_rounds=300,
                    curriculum=Curriculum(completed_rounds=300, stage_rounds=300).state_dict(),
                    accounting=learning.report()), source)
    atomic_json(source.with_suffix('.sha256.json'), dict(sha256=sha256(source)))
    return project, target, source, new


def test_shrink_then_retry_keeps_inherited_and_new_costs(branch):
    project, target, source, config = branch
    original_files = {name: (project / name).read_bytes() for name in continuation.JOURNALS}
    state = continuation.prepare_continuation(target, config, source)
    assert state['env'] == dict(episode_ids=list(range(4096)), role_cursors={'UP': 823})
    assert torch.equal(state['model']['weight'], torch.arange(12))
    assert state['config'] == asdict(config)
    assert continuation.continuation_source(target) == source
    assert continuation.continuation_source(project) is None
    with pytest.raises(ValueError, match='different checkpoint'):
        continuation.continuation_source(target, source.with_name('another.pt'))

    ledger = LearningBudget(target, config)
    rollout = 4096 * 48
    inherited = 300 * 8096 * 48
    assert ledger.charged() == inherited
    assert ledger.limits(ledger.totals(), 'A')['stage'] == (inherited, inherited + 200 * rollout)
    assert ledger.arm_limit == inherited + 3700 * rollout
    assert ledger.can_reserve(rollout, 'A')
    ledger.reserve_step('next', 4096, 'A')
    ledger.reconcile_uncertain()
    evaluation = EvaluationCosts(target / 'evaluation_costs.jsonl')
    evaluation.commit(evaluation.reserve(7, {}))
    assert evaluation.report()['uncertain_samples'] == 20

    continuation.prepare_continuation(target, config, source)
    assert LearningBudget(target, config).charged() == inherited + 4096
    assert evaluation.report()['charged_samples'] == 27
    assert all((project / name).read_bytes() == data for name, data in original_files.items())
    with pytest.raises(ValueError, match='separate output'):
        continuation.prepare_continuation(project, config, source)


def test_partial_journal_copy_recovers_even_if_source_grows(branch, monkeypatch):
    project, target, source, config = branch
    copy = continuation._copy_journal
    def interrupted(handle, destination, entry):
        if destination.name == 'evaluation_costs.jsonl':
            raise OSError('interrupted')
        copy(handle, destination, entry)
    with monkeypatch.context() as patch:
        patch.setattr(continuation, '_copy_journal', interrupted)
        with pytest.raises(OSError, match='interrupted'):
            continuation.prepare_continuation(target, config, source)
    assert (target / 'learning_costs.jsonl').is_file()
    assert not (target / 'continuation.json').exists()
    EvaluationCosts(project / 'evaluation_costs.jsonl').reserve(23, {})
    continuation.prepare_continuation(target, config, source)
    assert not (target / 'continuation.pending.json').exists()
    assert EvaluationCosts(target / 'evaluation_costs.jsonl').report()['charged_samples'] == 20


def test_mismatched_config_source_digest_and_damaged_inherited_ledger_rejected(branch):
    _, target, source, config = branch
    with pytest.raises(ValueError, match='only num_envs'):
        continuation.prepare_continuation(target, replace(config, device='cuda:0'), source)
    continuation.prepare_continuation(target, config, source)
    (target / 'learning_costs.jsonl').write_bytes(b'')
    with pytest.raises(ValueError, match='shorter'):
        continuation.prepare_continuation(target, config, source)
    atomic_json(source.with_suffix('.sha256.json'), dict(sha256='bad'))
    with pytest.raises(ValueError, match='SHA mismatch'):
        continuation.load_continuation(source, config)

def test_resume_from_local_round_after_source_is_archived(branch):
    project, target, source, config = branch
    adapted = continuation.prepare_continuation(target, config, source)
    local = target / 'arms' / config.perception / source.name
    local.parent.mkdir(parents=True)
    torch.save(adapted, local)
    atomic_json(local.with_suffix('.sha256.json'),dict(sha256=sha256(local)))
    project.rename(project.with_name('archived'))
    assert not source.exists()
    assert continuation.continuation_source(target) == source
    assert continuation.prepare_continuation(target, config, source) is None
    assert LearningBudget(target, config).can_reserve(4096 * 48, 'A')


@pytest.fixture
def exhausted_branch(branch):
    # Use an on-disk checkpoint predating the profile and motor curriculum fields.
    project, target, original, config = branch
    old = replace(config, num_envs=8096)
    ledger = LearningBudget(project, old)
    final_block = 200 * old.num_envs * old.rollout
    ledger.reserve_step('remaining-200', final_block, 'A')
    ledger.mark_executed('remaining-200')
    ledger.record_round_update('final-update', 'A', final_block)
    assert not ledger.can_reserve(1, 'A')
    state = torch.load(original, map_location='cpu', weights_only=False)
    state['config'].pop('training_profile', None)
    arm = original.parent
    old_identity = {key: state[key] for key in ('schema', 'recipe', 'config', 'code_sha256',
                                                 'teachers', 'packages', 'gpu_uuid', 'initial_curriculum')}
    atomic_json(arm / 'identity.json', old_identity)
    curriculum = dict(stage='A', level=0, completed_rounds=500, stage_rounds=500, exhausted=True,
        qualifying_streak=0, last_evaluation_round=500, history=[
            dict(round=i, passed=False, before=dict(stage='A', level=0), after=dict(stage='A', level=0))
            for i in (400, 500)])
    state.update(curriculum=curriculum, completed_rounds=500, accounting=ledger.report())
    state['learner'] = dict(last_round=500, optimizer={'moment': torch.tensor([23.])})
    source = arm / 'round_000500_002.pt'
    torch.save(state, source)
    atomic_json(source.with_suffix('.sha256.json'), dict(sha256=sha256(source)))
    return project, target, source, replace(config, training_profile='recovery-v1', rounds=5000)


def test_legacy_exhaustion_migrates_once_and_preserves_learning_history(exhausted_branch):
    import json
    from src.tasks.velocity.multiskill.spec import PROJECT_SAMPLE_CAP

    project, target, source, config = exhausted_branch
    old = torch.load(source, map_location='cpu', weights_only=False)
    source_hash = sha256(source)
    state = continuation.prepare_continuation(target, config, source)
    assert state['training_upgrade'] == 'legacy-to-recovery-v1'
    assert state['curriculum'] == dict(old['curriculum'], exhausted=False, motor_level=0,
                                      training_profile='recovery-v1')
    assert state['curriculum']['last_evaluation_round'] == 500
    assert state['env']['training_profile'] == 'recovery-v1'
    assert state['env']['curriculum'] == dict(stage='A', level=0, motor_level=0)
    assert state['env']['episode_ids'] == old['env']['episode_ids'][:4096]
    assert state['env']['role_cursors'] == old['env']['role_cursors']
    assert state['accounting'] == old['accounting']
    assert torch.equal(state['learner']['optimizer']['moment'], old['learner']['optimizer']['moment'])
    receipt = json.loads((target / 'continuation.json').read_text())
    assert (receipt['source_training_profile'], receipt['target_training_profile']) == ('legacy', 'recovery-v1')
    assert receipt['curriculum'] == old['curriculum']
    rollout = config.num_envs * config.rollout
    inherited = old['accounting']['charged']['learning:heuristic/A']
    assert receipt['training_objective_change'] == dict(source_total_round_limit=4000, target_total_round_limit=5000,
        source_a_round_limit=500, target_a_round_limit=1500, additional_a_rounds=1000,
        additional_a_samples=1000 * rollout)
    assert receipt['historical_learning']['learning:heuristic/A'] == inherited
    ledger = LearningBudget(target, config)
    assert ledger.limits(ledger.totals(), 'A') == dict(
        stage=(inherited, inherited+1000*rollout), arm=(inherited, inherited+4500*rollout),
        project=(inherited, PROJECT_SAMPLE_CAP))
    curriculum = Curriculum.from_state(state['curriculum'], training_profile='recovery-v1')
    curriculum.advance_round()
    assert curriculum.completed_rounds == curriculum.stage_rounds == 501
    ledger.reserve_step('recovery-501', rollout, 'A')
    ledger.mark_executed('recovery-501')
    ledger.record_round_update('recovery-501-update', 'A', rollout)
    assert ledger.can_reserve(999 * rollout, 'A')
    assert not ledger.can_reserve(999 * rollout + 1, 'A')
    with pytest.raises(ValueError, match='different training configuration'):
        LearningBudget(target, replace(config, training_profile='legacy', rounds=4000))

    local = target / 'arms' / config.perception / 'round_000501_000.pt'
    local.parent.mkdir(parents=True)
    torch.save(dict(state, curriculum=curriculum.state_dict(), completed_rounds=501,
                    accounting=ledger.report()), local)
    atomic_json(local.with_suffix('.sha256.json'), dict(sha256=sha256(local)))
    assert sha256(source) == source_hash
    project.rename(project.with_name('archive'))
    assert continuation.prepare_continuation(target, config, source) is None
    assert ledger.charged() == inherited + rollout
    assert EvaluationCosts(target / 'evaluation_costs.jsonl').report()['uncertain_samples'] == 20


def test_training_profile_upgrade_rejects_unevaluated_source_and_unrelated_config(exhausted_branch):
    _, target, source, config = exhausted_branch
    with pytest.raises(ValueError, match='profile transition'):
        continuation.prepare_continuation(target, replace(config, seed=7), source)
    with pytest.raises(ValueError, match='profile transition'):
        continuation.prepare_continuation(target, replace(config, rounds=4000), source)
    from_checkpoint = torch.load(source, map_location='cpu', weights_only=False)
    from_checkpoint['curriculum']['last_evaluation_round'] = 400
    torch.save(from_checkpoint, source)
    atomic_json(source.with_suffix('.sha256.json'), dict(sha256=sha256(source)))
    with pytest.raises(ValueError, match='evaluated legacy A/0 round-500'):
        continuation.prepare_continuation(target, config, source)
    assert not (target / 'continuation.json').exists()
    assert not (target / 'learning_costs.jsonl').exists()


def test_legacy_source_with_missing_profile_can_continue_legacy_without_upgrade(exhausted_branch):
    _, target, source, config = exhausted_branch
    cfg = replace(config, training_profile='legacy', rounds=4000)
    state = continuation.prepare_continuation(target, cfg, source)
    assert 'training_upgrade' not in state
    assert state['curriculum']['exhausted']
    assert state['curriculum']['last_evaluation_round'] == 500
    assert not LearningBudget(target, cfg).can_reserve(1, 'A')
