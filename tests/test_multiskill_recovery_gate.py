"""Recovery gates use committed learning evidence, never a progress sidecar.

The controller, checkpoint files/SHA receipts, accounting, selection binding,
and curriculum transition are real.  Physics, model updates, evaluation work,
and GPU telemetry are replaced because this resume performs no physical step.
"""
import copy
from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest
import torch

from src.tasks.velocity.multiskill import train as controller
from src.tasks.velocity.multiskill.accounting import LearningBudget
from src.tasks.velocity.multiskill.cases import digest
from src.tasks.velocity.multiskill.spec import Curriculum, RECIPE, SCHEMA, TrainConfig
from src.tasks.velocity.multiskill.state import bind_run, save_checkpoint
from src.tasks.velocity.v10.checkpoint import sha256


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
    def __init__(self, *, curriculum, **kwargs):
        self.curriculum = dict(curriculum)

    def state_dict(self):
        return dict(curriculum=dict(self.curriculum))

    def load_state_dict(self, state):
        self.curriculum = dict(state['curriculum'])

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


@pytest.mark.parametrize('committed_ready', [False, True], ids=['reject-uncommitted-pass', 'preserve-committed-pass'])
def test_due_development_gate_restores_checkpoint_evidence_not_progress(tmp_path, monkeypatch, committed_ready):
    from src.tasks.velocity.multiskill import env, evaluation, learning, teachers

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(controller, 'ResourceMonitor', _Monitor)
    monkeypatch.setattr(env, 'MultiskillEnv', _Environment)
    monkeypatch.setattr(controller, 'seed_selected', lambda seed, device: torch.random.default_generator.manual_seed(seed))
    monkeypatch.setattr(learning, 'MultiskillLearner', _Learner)
    monkeypatch.setattr(learning, 'create_models', lambda **kwargs: (_Policy(), object()))
    monkeypatch.setattr(teachers, 'TeacherBank', lambda **kwargs: object())
    qualification = dict(binding=dict(code_sha256='a'*64))
    monkeypatch.setattr(teachers, 'qualify_teachers', lambda *args, **kwargs: copy.deepcopy(qualification))
    config = TrainConfig(perception='fpm')

    def identity(requested, **kwargs):
        return dict(schema=SCHEMA, recipe=RECIPE, config=asdict(requested), code_sha256='a'*64)

    monkeypatch.setattr(controller, 'identity', identity)
    project = tmp_path/'project'
    output = project/'arms'/'fpm'
    controller.bind_project(config, project, None)
    expected = dict(identity(config), initial_curriculum=dict(stage='A', level=0))
    bind_run(output, expected)
    ledger = LearningBudget(project, config)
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
                            qualifying_streak=0, last_evaluation_round=300)
    physical.set_curriculum(**curriculum.environment_config())
    committed = save_checkpoint(output, model=model, learner=learner, env=physical,
        curriculum=curriculum, identity=expected, ledger=ledger, qualification=qualification)
    # Simulate a sidecar written by an attempt that never committed its model.
    (output/'progress.json').write_text(json.dumps(dict(completed_rounds=401,
        perception=dict(evidence_ready=not committed_ready, fpm_version=4))))
    calls = []

    def successful_evaluation(checkpoint, destination, **kwargs):
        calls.append((checkpoint, destination, kwargs))
        assert checkpoint == committed
        return dict(passed=True, invalid_count=0)

    monkeypatch.setattr(evaluation, 'run_evaluation', successful_evaluation)
    result = controller.train(config, output, project=project, stop_after=400, selection=selected)

    assert result['reason'] == 'stop_after' and result['completed_rounds'] == 400
    assert len(calls) == 1 and calls[0][2]['suite'] == 'dev'
    assert (calls[0][2]['stage'], calls[0][2]['level']) == ('B', 1)
    assert calls[0][2]['ledger_path'] == project/'evaluation_costs.jsonl'
    receipt = json.loads((output/'evaluations/round_000400/selection.json').read_text())
    expected_streak = int(committed_ready)
    assert receipt['curriculum']['qualifying_streak'] == expected_streak
    assert receipt['curriculum']['history'][-1]['passed'] is committed_ready
    assert receipt['checkpoint_sha256'] == sha256(committed)
    latest = torch.load(output/'latest.pt', map_location='cpu', weights_only=False)
    assert latest['curriculum']['qualifying_streak'] == expected_streak
    assert latest['learner']['perception_supervisor']['last_report']['evidence_ready'] is committed_ready
    assert latest['curriculum']['last_evaluation_round'] == 400
    assert latest['accounting']['charged'] == {}
