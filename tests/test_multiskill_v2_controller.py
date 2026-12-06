"""V2 import, diagnostics and guard integration without physical samples."""
from dataclasses import asdict, replace
import json

import pytest
import torch

from src.tasks.velocity.multiskill import continuation, diagnostics_v2, env, evaluation, experiments
from src.tasks.velocity.multiskill import learning, state, teachers, train
from src.tasks.velocity.multiskill.accounting import LearningBudget
from src.tasks.velocity.multiskill.spec import Curriculum, TrainConfig
from src.tasks.velocity.v10.checkpoint import atomic_json, sha256
from test_multiskill_cli import cli
from test_multiskill_recovery_gate import _Monitor, _Policy, _Learner
from test_multiskill_continue_cli import _LaneEnvironment


V2 = TrainConfig(num_envs=4096, rounds=5000, perception='heuristic', skip_teacher_evaluation=True,
                 training_profile='recovery-v2')


def identity(config, gpu=None):
    return dict(config=asdict(config), gpu_uuid='GPU-test', code_sha256='a'*64,
                packages={}, schema='schema', recipe='recipe', teachers={})


def test_profile_budget_and_fresh_log(tmp_path):
    args = cli.validate_arguments(cli.parser().parse_args(['--training-profile', 'recovery-v2']))
    assert args.rounds == 5000
    with pytest.raises(ValueError, match='pilot'):
        cli.validate_arguments(cli.parser().parse_args(['--mode', 'pilot', '--training-profile', 'recovery-v2']))
    budget = experiments.recovery_evaluation_budget_plan(32_000_000, training_profile='recovery-v2')
    assert budget['passed'] and budget['plans']['motor_diagnostic']['calls'] == 28
    assert budget['plans']['motor_diagnostic']['max_physical_samples'] == 100_000
    assert budget['plans']['recovery_A']['calls'] == 7
    (tmp_path/'train.log').touch()
    project = dict(identity(V2), kind='r4-checkpoint-continuation-project')
    with pytest.raises(ValueError, match='nonempty'):
        state.bind_run(tmp_path, identity(V2))
    (tmp_path/'unexpected.pt').touch()
    with pytest.raises(ValueError, match='nonempty'):
        state.bind_run(tmp_path, project)
    (tmp_path/'unexpected.pt').unlink()
    state.bind_run(tmp_path, project)
    assert (tmp_path/'identity.json').exists()


def test_v2_import_bound_to_evaluated_weights_and_charged_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(continuation, 'identity', identity)
    old = replace(V2, training_profile='recovery-v1')
    project = tmp_path/'old'
    arm = project/'arms'/'heuristic'
    new = tmp_path/'v2'
    new.mkdir()
    state.bind_run(arm, identity(old))
    ledger = LearningBudget(project, old)
    ledger.reserve_step('past', 100, 'A')
    ledger.mark_executed('past')
    (project/'evaluation_costs.jsonl').touch()
    atomic_json(project/'continuation.json', dict(kind=continuation.KIND,
        budget_offsets=dict(arm=57600000, stage=dict(A=57600000))))
    course = Curriculum(training_profile='recovery-v1', completed_rounds=800, stage_rounds=800,
                        last_evaluation_round=700)
    def checkpoint(serial, weight):
        path = arm/f'round_000800_{serial:03d}.pt'
        torch.save(dict(**identity(old), model=dict(p=torch.tensor([weight])),
            completed_rounds=800, curriculum=course.state_dict(), accounting=ledger.report(),
            rng={'torch':torch.get_rng_state()}, perception=dict(arm='heuristic', alpha=1.),
            learner=dict(training_profile='recovery-v1', last_round=800, policy_updates=40, value_updates=50,
                         optimizer=dict(m=torch.tensor([.7])), rng=torch.get_rng_state()),
            env=dict(training_profile='recovery-v1', curriculum=course.environment_config(), rng=(42,),
                     episode_ids=list(range(4096)), role_cursors=dict(UP=31))), path)
        atomic_json(path.with_suffix('.sha256.json'), dict(sha256=sha256(path)))
        return path
    raw = checkpoint(0, 2.)
    with pytest.raises(ValueError, match='evaluated V1'):
        continuation.load_continuation(raw, V2)
    directory = arm/'evaluations'/'round_000800'
    atomic_json(directory/'checkpoint.json', dict(checkpoint=str(raw), checkpoint_sha256=sha256(raw), round=800))
    atomic_json(directory/'complete.json', dict(checkpoint=str(raw), suites=['dev']))
    atomic_json(directory/'dev'/'result.json', dict(stage='A', level=0, identity=dict(code_sha256='a'*64),
                checkpoint_sha256=sha256(raw), manifest_sha256='b'*64))
    monkeypatch.setattr(diagnostics_v2, 'protection_gate', lambda *a: dict(passed_groups=['forward']))
    course.assess(False)
    with pytest.raises(ValueError, match='weights differ'):
        continuation.load_continuation(checkpoint(1, 3.), V2)
    source = checkpoint(2, 2.)
    imported = continuation.prepare_continuation(new, V2, source)
    receipt = json.loads((new/'continuation.json').read_text())
    assert imported['learner']['training_profile'] == imported['env']['training_profile'] == 'recovery-v2'
    assert imported['curriculum']['mastered_groups'] == ['forward']
    assert imported['curriculum']['last_diagnostic_round'] == 800
    assert receipt['baseline']['source_fingerprints'] == continuation.migration_fingerprints(imported)
    assert receipt['training_objective_change']['additional_a_samples'] == 0
    assert LearningBudget(new, V2).limits({'learning:heuristic/A': 215083008}, 'A')['stage'][1] == 352512000
    assert ledger.charged() == LearningBudget(new, V2).charged() == 100


class Policy(_Policy):
    alpha = 1.
    perception_arm = 'heuristic'

    def checkpoint_metadata(self):
        return dict(arm='heuristic', alpha=1.)


class Learner(_Learner):
    def prepare_round(self, number):
        pass

    def before_rollout(self, env, number):
        pass

    def after_round(self, env, number):
        return dict(evidence_ready=True)

    def update(self, rollout, number):
        return dict(phase='PPO', updates=1, policy_updates=1, per_skill={}, kl=.005,
                    value=.01, action_std=[.15]*12, entropy=-5., policy_clip_fraction=0., value_clip_fraction=0.)


@pytest.mark.parametrize('start,guard_ok', [(824, True), (899, True), (899, False)])
def test_controller_keeps_long_episodes_and_persists_guard(tmp_path, monkeypatch, start, guard_ok):
    visits = []
    class Lanes(_LaneEnvironment):
        def set_next_lesson_levels(self, levels):
            self.curriculum['skill_levels'] = dict(levels)
            visits.append('live')
        def close(self):
            visits.append('close')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    monkeypatch.setattr(train, 'ResourceMonitor', _Monitor)
    monkeypatch.setattr(train, 'seed_selected', lambda *a: None)
    monkeypatch.setattr(train, 'identity', identity)
    monkeypatch.setattr(train, 'bind_project', lambda *a, **kw: None)
    monkeypatch.setattr(train, 'resource_admission', lambda *a: None)
    monkeypatch.setattr(continuation, 'prepare_continuation', lambda *a, **kw: None)
    monkeypatch.setattr(env, 'MultiskillEnv', Lanes)
    monkeypatch.setattr(learning, 'MultiskillLearner', Learner)
    monkeypatch.setattr(learning, 'create_models', lambda **kwargs: (Policy(), None))
    monkeypatch.setattr(teachers, 'trust_teachers', lambda *a, **kw: dict(enabled_domains=[], binding={}))
    monkeypatch.setattr(teachers, 'TeacherBank', lambda **kw: None)
    monkeypatch.setattr(Curriculum, 'assess_motor', lambda *a: False)
    def collect(*a, **kw):
        visits.append(kw['round_number'])
        for step in range(kw['horizon']):
            kw['before_step'](step, 4096)
            kw['on_step'](step, 4096)
        return {}, dict(per_skill={}, completed_episodes=0)
    monkeypatch.setattr(learning, 'collect_rollout', collect)
    def diagnostic(path, out, course, **kw):
        visits.append('diagnostic')
        assert kw['ledger_path'] == tmp_path/'evaluation_costs.jsonl'
        course.assess_diagnostic(dict.fromkeys(course.skill_levels, 16), course.completed_rounds)
        return dict(promoted=True)
    monkeypatch.setattr(diagnostics_v2, 'run_diagnostics', diagnostic)
    monkeypatch.setattr(diagnostics_v2, 'protection_gate', lambda *a:
        dict(passed=guard_ok, passed_groups=['UP'], reasons=[] if guard_ok else ['slow']))
    def evaluate(bound, *a, **kw):
        visits.append('dev')
        return dict(checkpoint_sha256=sha256(bound), stage='A', level=0,
                    identity=dict(code_sha256='a'*64), passed=False)
    monkeypatch.setattr(evaluation, 'run_evaluation', evaluate)
    atomic_json(tmp_path/'continuation.json', dict(completed_rounds=800))
    atomic_json(tmp_path/'evaluation_budget.json', dict(historical_bound=True))
    output = tmp_path/'arms'/'heuristic'
    expected = dict(identity(V2), initial_curriculum=dict(stage='A', level=0))
    state.bind_run(output, expected)
    course = Curriculum(training_profile='recovery-v2', completed_rounds=start, stage_rounds=start,
                        last_evaluation_round=800, last_diagnostic_round=start-24)
    model = Policy()
    state.save_checkpoint(output, model=model, learner=Learner(model), curriculum=course, identity=expected,
        qualification=dict(enabled_domains=[], binding={}), ledger=LearningBudget(tmp_path, V2),
        env=Lanes(num_envs=4096, curriculum=course.environment_config(), training_round=start))
    def run():
        return train.train(V2, output, project=tmp_path, stop_after=start+2, continue_from=tmp_path/'old.pt')
    status = run()
    assert visits.count('diagnostic') == 1
    assert status['curriculum']['skill_levels']['LEFT'] == 1
    if start == 824:
        assert visits == [825,'diagnostic','live',826,'close']
    else:
        assert visits[:4] == [900,'close','diagnostic','dev']
        assert (output/'evaluations/round_000900/protection.json').exists()
    if guard_ok:
        assert status['completed_rounds'] == start+2
    else:
        assert status['reason'] == 'protection_stopped' and status['completed_rounds'] == 900
        visits.clear()
        assert run()['reason'] == 'protection_stopped'
        assert not visits


def test_bootstrap_checks_each_physical_role_and_accepts_sign_reassignment():
    from scripts.verify_a2_multiskill_v2 import SKILL_LANES, SAMPLES, verify_metrics
    counts = {k: v * 48 for k, v in SKILL_LANES.items()}
    counts['LEFT'] += 2
    counts['RIGHT'] -= 2
    skills = dict(completed_rounds=801, checkpoint_sha256='a',
                  per_skill={k: dict(physical_samples=v) for k, v in counts.items()},
                  optimizer_by_skill={k: dict(samples=v) for k, v in counts.items()})
    row = dict(completed_rounds=801, checkpoint_sha256='a', arm_charged=100+SAMPLES,
               resources=dict(passed=True), perception=dict(executed_alpha=1.),
               collection=dict(per_skill=skills['per_skill'], physical_samples=SAMPLES),
               metrics=dict(phase='PPO', policy_updates=1, value_updates=1,
                            on_policy_samples=SAMPLES, per_skill=skills['optimizer_by_skill']))
    verify_metrics(row, skills, 801, 100)
    with pytest.raises(ValueError, match='physical cost'):
        verify_metrics(row, skills, 801, 99)
    skills['per_skill']['LEFT']['physical_samples'] -= 2
    with pytest.raises(ValueError, match='allocation'):
        verify_metrics(row, skills, 801, 100)
    skills['per_skill']['LEFT']['reward_sum'] = float('nan')
    with pytest.raises(ValueError, match='nonfinite'):
        verify_metrics(row, skills, 801, 100)
