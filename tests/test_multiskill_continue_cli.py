"""Exercise checkpoint continuation through the CLI with CPU learning state."""
from contextlib import nullcontext
from dataclasses import asdict
import json

import pytest
import torch

from src.tasks.velocity.multiskill import continuation, env, evaluation, learning, resources, state, teachers
from src.tasks.velocity.multiskill import train as controller
from src.tasks.velocity.multiskill.accounting import LearningBudget
from src.tasks.velocity.multiskill.model import MultiskillActorCritic
from src.tasks.velocity.multiskill.spec import Curriculum, RECIPE, SCHEMA, TrainConfig
from src.tasks.velocity.v10.checkpoint import sha256
from test_multiskill_cli import cli
from test_multiskill_recovery_gate import _Environment, _Monitor


class _LaneEnvironment(_Environment):
    def __init__(self, *, num_envs, **kwargs):
        super().__init__(**kwargs)
        self.num_envs = num_envs
        self.episode_ids = list(range(num_envs))

    def state_dict(self):
        return dict(super().state_dict(), episode_ids=list(self.episode_ids))

    def load_state_dict(self, saved):
        super().load_state_dict(saved)
        assert len(saved['episode_ids']) == self.num_envs
        self.episode_ids = list(saved['episode_ids'])

    def configure_perception(self, perception):
        assert perception['arm'] == 'heuristic'


@pytest.mark.parametrize('switches', [
    ['--mode', 'pilot'],
    ['--mode', 'train', '--diagnostic'],
    ['--mode', 'train', '--checkpoint', 'other.pt'],
])
def test_cli_rejects_incompatible_continuation_switches(switches):
    with pytest.raises(ValueError):
        cli.validate_arguments(cli.parser().parse_args([*switches, '--continue-from', 'source.pt']))


def test_continuation_final_requires_local_eligible_best(tmp_path):
    source = tmp_path / 'archived' / 'arms' / 'heuristic' / 'round_000300_000.pt'
    project = tmp_path / 'new'
    arm = project / 'arms' / 'heuristic'
    arm.mkdir(parents=True)
    (project / 'continuation.json').write_text(json.dumps(dict(
        kind=continuation.KIND, arm='heuristic', source_checkpoint=str(source))))
    best = arm / 'round_003000_000.pt'
    best.write_bytes(b'locally evaluated policy')
    with pytest.raises(ValueError, match='best.json'):
        cli.frozen_best(project)
    (arm / 'best.json').write_text(json.dumps(dict(eligible=True, checkpoint=best.name,
                                                  checkpoint_sha256=sha256(best))))
    assert cli.frozen_best(project) == (best, arm)
    other = arm / 'round_003001_000.pt'
    other.write_bytes(b'other policy')
    with pytest.raises(ValueError, match='frozen qualified best'):
        cli.frozen_best(project, other)


def test_cli_continues_at_smaller_width_and_then_recovers_new_latest(tmp_path, monkeypatch):
    # Exercise the real controller, ledgers, checkpoints, policy and Adam restore
    # without taking physical steps or depending on a GPU or teacher assets.
    gpu = dict(uuid='GPU-test', index=1)
    config = TrainConfig(perception='heuristic', skip_teacher_evaluation=True)
    curriculum = Curriculum(completed_rounds=300, stage_rounds=300)
    source_project = tmp_path / 'old'
    source_arm = source_project / 'arms' / config.perception
    project = tmp_path / 'new'

    def identity(config, *, gpu):
        return dict(schema=SCHEMA, recipe=RECIPE, config=asdict(config), gpu_uuid=gpu['uuid'],
                    teachers={}, packages={}, code_sha256='a'*64)

    for module in (state, controller, continuation):
        monkeypatch.setattr(module, 'identity', identity)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    torch.set_num_threads(2)
    model = MultiskillActorCritic(config.perception)
    learner = learning.MultiskillLearner(model)
    learner.last_round = 300
    learner.policy_updates = learner.value_updates = 27
    # Populate the Adam step and moments on one parameter before serialization.
    head = model.critic[-1].weight
    head.grad = torch.ones_like(head)
    learner.optimizer.step()
    inherited_moment = learner.optimizer.state[head]['exp_avg'].clone()
    inherited_weight = head.detach().clone()
    source_identity = dict(identity(config, gpu=gpu), initial_curriculum=curriculum.environment_config())
    state.bind_run(source_arm, source_identity)
    (source_project / 'evaluation_costs.jsonl').touch()
    ledger = LearningBudget(source_project, config, pilot=True)
    spent = 300 * 8096 * config.rollout
    ledger.reserve_step('source', spent, 'A')
    ledger.mark_executed('source')
    checkpoint = state.save_checkpoint(source_arm, model=model, learner=learner,
        env=_LaneEnvironment(num_envs=8096, curriculum=curriculum.environment_config()),
        curriculum=curriculum, identity=source_identity, ledger=ledger)
    source_hash = sha256(checkpoint)

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda device: None)
    monkeypatch.setattr(resources, 'resolve_gpu', lambda device: gpu)
    monkeypatch.setattr(resources, 'execution_lease', lambda gpu: nullcontext())
    monkeypatch.setattr(resources, 'ResourceMonitor', _Monitor)
    monkeypatch.setattr(controller, 'ResourceMonitor', _Monitor)
    monkeypatch.setattr(controller, 'seed_selected', lambda *args: None)
    monkeypatch.setattr(teachers, 'trust_teachers', lambda *args, **kw: dict(binding={}, enabled_domains=[]))
    monkeypatch.setattr(teachers, 'TeacherBank', lambda **kwargs: object())
    monkeypatch.setattr(learning, 'create_models', lambda *, device, perception_arm: (
        MultiskillActorCritic(perception_arm), None))
    monkeypatch.setattr(env, 'MultiskillEnv', _LaneEnvironment)
    monkeypatch.setattr(evaluation, 'run_evaluation', lambda *args, **kw: pytest.fail('stale evaluation'))
    updates = []

    def collect(physical, model, teachers, *, horizon, before_step, on_step, **kwargs):
        assert physical.num_envs == 4096 and horizon == 48
        assert physical.training_round == kwargs['round_number']
        for step in range(horizon):
            before_step(step, physical.num_envs)
            on_step(step, physical.num_envs)
        return {}, {}

    def update(learner, rollout, number):
        weight = learner.model.critic[-1].weight
        assert torch.equal(weight, inherited_weight)
        assert torch.equal(learner.optimizer.state[weight]['exp_avg'], inherited_moment)
        assert learner.last_round == number - 1
        assert learner.policy_updates == 27 + number - 301
        updates.append(number)
        learner.last_round = number
        learner.policy_updates += 1
        learner.value_updates += 1
        return dict(phase='PPO', updates=1, policy_updates=1)

    monkeypatch.setattr(learning, 'collect_rollout', collect)
    monkeypatch.setattr(learning.MultiskillLearner, 'update', update)
    args = ['--mode', 'train', '--output', str(project), '--num-envs', '4096',
            '--skip-teacher-evaluation', '--continue-from', str(checkpoint), '--threads', '2']
    assert cli.main([*args, '--stop-after', '301']) == 0
    output = project / 'arms' / 'heuristic'
    first_checkpoint = (output / 'latest.pt').resolve()
    first_hash = sha256(first_checkpoint)
    archive = source_project.rename(tmp_path / 'archived')
    assert cli.main([*args, '--stop-after', '302']) == 0
    assert updates == [301, 302]
    latest = torch.load(output / 'latest.pt', map_location='cpu', weights_only=False)
    assert latest['completed_rounds'] == latest['learner']['last_round'] == 302
    assert latest['config']['num_envs'] == len(latest['env']['episode_ids']) == 4096
    assert latest['accounting']['executed']['learning:heuristic/A'] == spent + 2 * 4096 * 48
    assert sha256(archive / checkpoint.relative_to(source_project)) == source_hash
    assert sha256(first_checkpoint) == first_hash
    assert not (output / 'evaluations' / 'round_000300').exists()
