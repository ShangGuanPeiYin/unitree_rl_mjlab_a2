import json

import pytest
import torch

from src.tasks.velocity.v10 import checkpoint, p1_focus_train as focus
from src.tasks.velocity.v10.replay import TaskReservoir


def test_check_only_binds_result_and_rejects_other_output(tmp_path, monkeypatch):
    source = tmp_path/'source.pt'
    report = tmp_path/'evaluation.json'
    approval = tmp_path/'approval.json'
    source.write_bytes(b'approved historical state')
    digest = focus.sha256(source)
    report.write_text(json.dumps(dict(complete=True, model_sha256=digest, reference='candidate',
                                     course='PPO', suite='A', results=[dict(passed=True)],
                                     planned_case_count=1, physical_sha256='phys', code_sha256='old')))
    approval.write_text(json.dumps(dict(source=str(report), cases=1, passed=1, result_sha256=focus.sha256(report),
                                       checkpoint_sha256=digest)))
    monkeypatch.setattr(focus, '_load', lambda _:dict(course='P1', rounds={'PPO':250}, keep={'weight':1},
                        extra={'dagger_acceptance':{'accepted':True}}, physical_sha256='phys', num_envs=8096))
    monkeypatch.setattr(focus, 'checkpoint_validate', lambda state, **kwargs: None)
    output = tmp_path/'new'
    args = ['--checkpoint',str(source),'--approval',str(approval),'--output-dir',str(output),'--check']
    focus.main(args)
    assert not output.exists()
    output.mkdir()
    (output/'updates.jsonl').write_text('old run')
    with pytest.raises(ValueError, match='new or matching'):
        focus.main(args)
    source.write_bytes(b'another checkpoint')
    with pytest.raises(ValueError, match='approval'):
        focus.main(args)


def test_segment_resume_retains_ppo_teacher_and_charges_interrupted_samples(tmp_path, monkeypatch):
    from src.tasks.velocity.v10 import env as env_module
    class Tiny(torch.nn.Linear):
        def __init__(self):
            super().__init__(1,1)
        def set_phase(self, phase):
            assert phase == 'P1'

    env_resets = []
    class Env:
        def __init__(self, *, num_envs, course, p1_training_profile, **kwargs):
            assert p1_training_profile == focus.PROFILE
            self.num_envs, self.course = num_envs, course
        def state_dict(self):
            return dict(p1_training_profile=focus.PROFILE)
        def load_state_dict(self, state):
            assert state == self.state_dict()
            env_resets.append(1)
        def close(self): pass

    monkeypatch.setattr(focus, 'V10ActorCritic', Tiny)
    monkeypatch.setattr(env_module, 'V10Env', Env)
    monkeypatch.setattr(focus, 'physical_contract', lambda env: dict(sha256='physics'))
    monkeypatch.setattr(focus, 'release_host_memory', lambda: None)
    monkeypatch.setattr(focus, 'MAX_ROUNDS', 3)
    count = 48 * 64
    def rollout(env, model, teacher, *, ledger, budget_limit, phase):
        uid = str(len(ledger.totals()) + ledger.totals().get('learning:PPO',0))
        ledger.reserve(uid,'PPO',count,kind='learning',limit=budget_limit)
        ledger.mark_executed(uid)
        return {}, dict(rollout_id=uid, samples=count, per_task={}, focus_sampling={'episodes':3})
    monkeypatch.setattr(focus, 'collect_rollout', rollout)
    model = Tiny()
    teacher = Tiny()
    teacher.weight.data.fill_(7)
    def update(learner, batch, keep, bank, phase):
        assert keep.weight.item() == 7 and not keep.weight.requires_grad
        torch.rand(1, generator=learner.rng)
        learner.optimizer.zero_grad()
        learner.model.weight.square().sum().backward()
        learner.optimizer.step()
        return {'value':1.}
    monkeypatch.setattr(focus.PPOLearner, 'update', update)
    origin = tmp_path/'origin.pt'
    original_learner = focus.PPOLearner(model, seed=123)
    original_learner.optimizer.zero_grad()
    model.weight.square().sum().backward()
    original_learner.optimizer.step()
    torch.save(dict(model=model.state_dict(), keep=teacher.state_dict(), learner=original_learner.state_dict(),
                    reservoir=TaskReservoir(1).state_dict(), rounds={'PPO':250}, rng=checkpoint.rng_state(),
                    extra=dict(dagger_acceptance={'accepted':True})), origin)
    manifest=dict(physical_sha256='physics', base_checkpoint=str(origin), num_envs=64)
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    result=focus._train(tmp_path,manifest,1,'cpu')
    state=focus._load(result['checkpoint'])
    assert state['rounds']['PPO'] == 251 and 'optimizer' in state['learner']
    assert state['learner']['optimizer']['state'][0]['step'].item() == 2
    torch.rand(1, generator=original_learner.rng)
    assert torch.equal(state['learner']['rng'], original_learner.rng.get_state())
    assert state['extra']['p1_focus']['round'] == 1
    ledger=focus.BudgetLedger(tmp_path/'learning_costs.jsonl')
    ledger.reserve('interrupted','PPO',count,kind='learning',limit=3*count)
    result=focus._train(tmp_path,manifest,2,'cpu')
    assert env_resets == [1]
    state=focus._load(result['checkpoint'])
    assert state['extra']['p1_focus']['round'] == 2 and state['budgets']['learning:PPO'] == 3*count
    assert state['learner']['optimizer']['state'][0]['step'].item() == 3
    torch.rand(1, generator=original_learner.rng)
    assert torch.equal(state['learner']['rng'], original_learner.rng.get_state())
    with pytest.raises(RuntimeError, match='budget exhausted'):
        focus._train(tmp_path,manifest,3,'cpu')
    assert len((tmp_path/'updates.jsonl').read_text().splitlines()) == 2

    continuous = tmp_path/'continuous'
    continuous.mkdir()
    (continuous/'manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(focus, 'MAX_ROUNDS', 100)
    previous_resets = len(env_resets)
    checked = []
    def grade(n, path):
        assert path.exists()
        checked.append(n)
        return n == 75
    result = focus._train(continuous, manifest, 100, 'cpu', on_checkpoint=grade)
    assert checked == [5, 10, 25, 50, 75]
    assert result['round'] == 75 and len(env_resets) == previous_resets
    saved = sorted(path.name for path in continuous.glob('P1_focus_*.pt'))
    assert saved == [f'P1_focus_{n:06d}.pt' for n in (5, 10, 25, 50, 75)]
    rows = [json.loads(row) for row in (continuous/'updates.jsonl').read_text().splitlines()]
    assert [row['round'] for row in rows] == list(range(1, 76))
    assert all(row['resumed_from'] == 0 and row['focus_sampling'] == {'episodes':3} for row in rows)
