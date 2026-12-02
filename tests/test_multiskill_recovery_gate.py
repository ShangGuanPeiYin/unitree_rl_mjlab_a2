"""Recovery gates use committed learning evidence, never a progress sidecar.

The controller, checkpoint files/SHA receipts, accounting, selection binding,
and curriculum transition are real.  Physics, model updates, evaluation work,
and GPU telemetry are replaced because this resume performs no physical step.
"""
import copy
from dataclasses import asdict, replace
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.tasks.velocity.multiskill import train as controller
from src.tasks.velocity.multiskill.accounting import LearningBudget
from src.tasks.velocity.multiskill.cases import digest
from src.tasks.velocity.multiskill.spec import Curriculum, RECIPE, SCHEMA, TrainConfig
from src.tasks.velocity.multiskill.state import bind_run, save_checkpoint
from src.tasks.velocity.v10.checkpoint import sha256, state_fingerprint


class _Policy(torch.nn.Module):
    perception_arm = 'fpm'

    def __init__(self):
        super().__init__()
        self.register_buffer('marker', torch.tensor(1.))

    def checkpoint_metadata(self):
        return dict(arm='fpm', alpha=1., version=3, fpm_hash='b'*64)

    def perception_state(self):
        return self.checkpoint_metadata()


class _Learner:
    def __init__(self, model, **kwargs):
        self.supervisor = SimpleNamespace(last_report={})

    def state_dict(self):
        return dict(perception_supervisor=dict(last_report=copy.deepcopy(self.supervisor.last_report)))

    def load_state_dict(self, state):
        self.supervisor.last_report = copy.deepcopy(state['perception_supervisor']['last_report'])

    def clear_perception_evidence(self, reason):
        # Like the real supervisor, discard pending observations while retaining
        # the committed report of accepted FPM evidence.
        self.supervisor.pending_evidence = False


class _Environment:
    def __init__(self, *, curriculum, num_envs=8096, training_round=0, **kwargs):
        self.curriculum = dict(curriculum)
        self.episode_ids = list(range(num_envs))
        self.role_cursors = {'UP': 93, 'ROUGH': 41}
        self.training_round = training_round

    def state_dict(self):
        return dict(curriculum=dict(self.curriculum), episode_ids=list(self.episode_ids),
                    role_cursors=dict(self.role_cursors), training_round=self.training_round)

    def load_state_dict(self, state):
        self.curriculum = dict(state['curriculum'])
        self.episode_ids = list(state['episode_ids'])
        self.role_cursors = dict(state['role_cursors'])
        self.training_round = state['training_round']

    def set_curriculum(self, **curriculum):
        self.curriculum = dict(curriculum)

    def configure_perception(self, state):
        assert state['arm'] == 'fpm'

    def set_training_round(self, number):
        self.training_round = number

    def step(self, actions):
        raise AssertionError('restoring a due evaluation at stop_after must not train')

    def close(self):
        pass


class _Monitor:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def check(self):
        return dict(passed=True)


@pytest.fixture
def recovery_run(tmp_path, monkeypatch):
    from src.tasks.velocity.multiskill import continuation, env, learning, teachers

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(controller, 'ResourceMonitor', _Monitor)
    monkeypatch.setattr(env, 'MultiskillEnv', _Environment)
    monkeypatch.setattr(controller, 'seed_selected', lambda seed, device: torch.random.default_generator.manual_seed(seed))
    monkeypatch.setattr(learning, 'MultiskillLearner', _Learner)
    monkeypatch.setattr(learning, 'create_models', lambda **kwargs: (_Policy(), object()))
    monkeypatch.setattr(teachers, 'TeacherBank', lambda **kwargs: object())
    qualification = dict(binding=dict(code_sha256='a'*64), enabled_domains=[])
    monkeypatch.setattr(teachers, 'qualify_teachers', lambda *args, **kwargs: copy.deepcopy(qualification))
    monkeypatch.setattr(teachers, 'trust_teachers', lambda *args, **kwargs: copy.deepcopy(qualification))
    config = TrainConfig(perception='fpm', skip_teacher_evaluation=True)

    def identity(requested, **kwargs):
        return dict(schema=SCHEMA, recipe=RECIPE, config=asdict(requested), code_sha256='a'*64,
                    packages={}, gpu_uuid=None, teachers={})

    monkeypatch.setattr(controller, 'identity', identity)
    monkeypatch.setattr(continuation, 'identity', identity)
    project = tmp_path/'project'
    output = project/'arms'/'fpm'
    controller.bind_project(config, project, None)
    expected = dict(identity(config), initial_curriculum=dict(stage='A', level=0))
    bind_run(output, expected)
    ledger = LearningBudget(project, config)
    return config, project, output, expected, ledger, qualification


@pytest.mark.parametrize(('committed_ready', 'previous_streak'), [
    (False, 0), (True, 0), (True, 1),
], ids=['reject-uncommitted-pass', 'preserve-committed-pass', 'promote-deferred-curriculum'])
def test_due_development_gate_restores_checkpoint_evidence_not_progress(
        recovery_run, monkeypatch, committed_ready, previous_streak):
    from src.tasks.velocity.multiskill import env, evaluation

    config, project, output, expected, ledger, qualification = recovery_run
    monkeypatch.setattr(env, 'MultiskillEnv', lambda **kwargs: pytest.fail(
        f"evaluation-only restore allocated {kwargs['num_envs']} training environments"))
    model = _Policy()
    learner = _Learner(model)
    learner.supervisor.last_report = dict(evidence_ready=committed_ready, fpm_version=3)
    physical = _Environment(curriculum=dict(stage='A', level=0))
    pilot = save_checkpoint(output, model=model, learner=learner, env=physical,
        curriculum=Curriculum(completed_rounds=300, stage_rounds=300), identity=expected,
        ledger=ledger, qualification=qualification)
    selected = dict(passed=True, winner=dict(arm='fpm', eligible=True,
        checkpoint=str(pilot), checkpoint_sha256=sha256(pilot)))
    selected['selection_sha256'] = digest(selected)

    curriculum = Curriculum(stage='B', level=1, completed_rounds=400, stage_rounds=100,
                            qualifying_streak=previous_streak, last_evaluation_round=300)
    physical.set_curriculum(**curriculum.environment_config())
    physical.set_training_round(curriculum.completed_rounds)
    committed = save_checkpoint(output, model=model, learner=learner, env=physical,
        curriculum=curriculum, identity=expected, ledger=ledger, qualification=qualification)
    # Simulate a sidecar written by an attempt that never committed its model.
    (output/'progress.json').write_text(json.dumps(dict(completed_rounds=401,
        perception=dict(evidence_ready=not committed_ready, fpm_version=4))))
    calls = []

    def successful_evaluation(checkpoint, destination, **kwargs):
        calls.append((checkpoint, destination, kwargs))
        assert checkpoint == committed
        random.random()
        np.random.rand()
        torch.rand(1)
        return dict(passed=True, invalid_count=0)

    monkeypatch.setattr(evaluation, 'run_evaluation', successful_evaluation)
    result = controller.train(config, output, project=project, stop_after=400, selection=selected)

    assert result['reason'] == 'stop_after' and result['completed_rounds'] == 400
    assert len(calls) == 1 and calls[0][2]['suite'] == 'dev'
    assert (calls[0][2]['stage'], calls[0][2]['level']) == ('B', 1)
    assert calls[0][2]['ledger_path'] == project/'evaluation_costs.jsonl'
    receipt = json.loads((output/'evaluations/round_000400/selection.json').read_text())
    promoted = committed_ready and previous_streak == 1
    expected_streak = int(committed_ready and not promoted)
    assert receipt['curriculum']['level'] == (2 if promoted else 1)
    assert receipt['curriculum']['qualifying_streak'] == expected_streak
    assert receipt['curriculum']['history'][-1]['passed'] is committed_ready
    assert receipt['checkpoint_sha256'] == sha256(committed)
    latest = torch.load(output/'latest.pt', map_location='cpu', weights_only=False)
    assert latest['curriculum']['qualifying_streak'] == expected_streak
    assert latest['learner']['perception_supervisor']['last_report']['evidence_ready'] is committed_ready
    assert latest['curriculum']['last_evaluation_round'] == 400
    assert latest['accounting']['charged'] == {}
    source = torch.load(committed, map_location='cpu', weights_only=False)
    assert state_fingerprint(latest['rng']) == state_fingerprint(source['rng'])
    assert latest['qualification'] == qualification
    assert latest['env'] == dict(source['env'], curriculum=dict(stage='B', level=2 if promoted else 1))
    assert (output / 'evaluations/round_000400/complete.json').is_file()
    retry = controller.train(config, output, project=project, stop_after=400, selection=selected)
    assert retry['curriculum'] == result['curriculum']
    assert len(calls) == 1


def test_terminal_pilot_replays_incomplete_suites_without_training_worlds(recovery_run, monkeypatch):
    from src.tasks.velocity.multiskill import env, evaluation

    config, project, output, expected, ledger, qualification = recovery_run
    model = _Policy()
    learner = _Learner(model)
    curriculum = Curriculum(completed_rounds=300, stage_rounds=300)
    saved = save_checkpoint(output, model=model, learner=learner, env=_Environment(
        curriculum=curriculum.environment_config(), training_round=300), curriculum=curriculum, identity=expected,
        ledger=ledger, qualification=qualification)
    directory = output / 'evaluations' / 'round_000300'
    assert controller._bound_checkpoint(directory, saved, curriculum) == saved
    calls = []

    def evaluate(checkpoint, destination, **kwargs):
        assert checkpoint == saved
        calls.append(destination.name)
        assert destination.parent == directory
        return dict(passed=True, invalid_count=0)

    def timing_world(*, num_envs, **kwargs):
        assert num_envs == 1
        assert calls == ['a0', 'sentinel', 'pressure_dev']
        return _Environment(**kwargs)

    monkeypatch.setattr(evaluation, 'run_evaluation', evaluate)
    monkeypatch.setattr(env, 'MultiskillEnv', timing_world)
    monkeypatch.setattr(controller, 'inference_timing', lambda model, world: dict(
        batch_size=1, samples=50, p95_seconds=0.02))
    result = controller.train(config, output, project=project, pilot=True)
    assert result['reason'] == 'pilot_complete'
    assert calls == ['a0', 'sentinel', 'pressure_dev']
    assert json.loads((directory / 'complete.json').read_text())['suites'] == calls
    latest = torch.load(output / 'latest.pt', map_location='cpu', weights_only=False)
    source = torch.load(saved, map_location='cpu', weights_only=False)
    assert latest['env'] == source['env']
    assert latest['qualification'] == qualification
    assert latest['curriculum'] == source['curriculum']
    assert latest['accounting'] == source['accounting']
    assert json.loads((output / 'inference_timing.json').read_text())['batch_size'] == 1


def test_failed_initial_continuation_reports_a_recoverable_checkpoint(recovery_run, monkeypatch):
    from src.tasks.velocity.multiskill import env

    config, parent, output, expected, ledger, qualification = recovery_run
    model = _Policy()
    (parent / 'evaluation_costs.jsonl').touch()
    curriculum = Curriculum(stage_rounds=300, completed_rounds=300)
    original = save_checkpoint(output, model=model, learner=_Learner(model),
        env=_Environment(curriculum=curriculum.environment_config(), training_round=300),
        curriculum=curriculum, identity=expected, ledger=ledger, qualification=qualification)
    source_sha = sha256(original)
    project = parent.with_name('continued')
    arm = project / 'arms' / config.perception

    def fail_construction(**kwargs):
        assert kwargs['num_envs'] == 4096
        raise RuntimeError('simulated environment allocation failure')

    monkeypatch.setattr(env, 'MultiskillEnv', fail_construction)
    with pytest.raises(RuntimeError, match='allocation failure'):
        controller.train(replace(config, num_envs=4096), arm, project=project,
                         continue_from=original, stop_after=301)
    status = json.loads((arm / 'status.json').read_text())
    assert status['event'] == 'training_error' and status['completed_rounds'] == 300
    checkpoint = Path(status['latest_checkpoint'])
    assert checkpoint.is_file()
    assert torch.load(checkpoint, map_location='cpu', weights_only=False)['completed_rounds'] == 300
    assert sha256(original) == source_sha
    assert status['accounting']['charged'] == {}
