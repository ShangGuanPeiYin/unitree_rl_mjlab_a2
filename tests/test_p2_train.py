from pathlib import Path

import pytest
import torch

from src.tasks.velocity.v10 import p2_train as train


def test_course_transitions_and_limits():
    assert train._next_after_gate('A', 100, True) == ('B', 0, 'train')
    assert train._next_after_gate('B', 100, False) == ('B', 100, 'train')
    assert train._next_after_gate('B', 500, False) == ('B', 500, 'exhausted')
    assert train._next_after_gate('C', 100, True) == ('C', 100, 'final')


def test_recover_at_gate_and_export_same_candidate(tmp_path, monkeypatch):
    """Interrupt after saving a trained model. Resume into its outstanding gate."""
    from src.tasks.velocity.v10 import p2_env
    from src.tasks.velocity.v10.checkpoint import sha256
    from src.tasks.velocity.v10.replay import TaskReservoir
    monkeypatch.setattr(train, 'GATE_INTERVAL', 1)
    monkeypatch.setattr(train, 'STAGE_LIMITS', dict(A=1, B=1, C=1))
    monkeypatch.setattr(train, '_preflight', lambda *a: None)
    diagnostics = []
    monkeypatch.setattr(train, '_diagnostic', lambda *a: diagnostics.append(a[3]))

    class Env:
        def __init__(self, **kwargs):
            self.stage = kwargs['stage']

        def state_dict(self):
            return {'stage': self.stage}

        def close(self):
            pass

    stages = []
    def start(*args):
        model = torch.nn.Linear(1, 1)
        opt = torch.optim.Adam(model.parameters())
        return model, torch.nn.Linear(1, 1), opt, TaskReservoir(1)

    def update(env, model, baseline, learner, bank, *, ledger, stage, cap):
        stages.append(stage)
        ledger.charge('PPO', 480, limit=cap, kind='P2-'+stage)
        learner.zero_grad()
        model(torch.ones(1, 1)).sum().backward()
        learner.step()
        return dict(rollout_id=stage, losses={}, per_task={}, samples=480)

    monkeypatch.setattr(p2_env, 'P2Env', Env)
    monkeypatch.setattr(train, '_start_models', start)
    monkeypatch.setattr(train, '_sample_update', update)

    seen = []
    def evaluate(output, stage, final, model, baseline, context, device, eval_n, gate_dir, config):
        candidate = gate_dir/'candidate.pt'
        seen.append((stage, final, sha256(candidate)))
        if len(seen) == 1:
            raise InterruptedError('interrupted evaluation')
        for name, weight in model.state_dict().items():
            torch.testing.assert_close(weight, train._load(candidate)['model'][name])
        return dict(passed=True, score=1.)

    monkeypatch.setattr(train, '_evaluate', evaluate)
    monkeypatch.setattr(train, '_export', lambda *a: dict(actor_sha256='verified_export'))
    args = (tmp_path/'p1.pt', tmp_path/'p2', dict(checkpoint_sha256='accepted', p1_root='p1', certificate_sha256='cert', acceptance_event='event'))
    with pytest.raises(InterruptedError):
        train.train(*args, num_envs=10, device='cpu')
    assert train.train(*args, num_envs=10, device='cpu')
    assert train.train(*args, num_envs=10, device='cpu')
    assert stages == ['A', 'B', 'C']
    assert diagnostics == [0]
    assert seen[0] == seen[1]
    assert seen[-2][:2] == ('C', False) and seen[-1][:2] == ('C', True)
    assert seen[-2][2] == seen[-1][2]
    result = train._read(tmp_path/'p2/result.json')
    assert result['total_round'] == 3 and len(result['best']) == 3
    assert Path(result['checkpoint']).is_file()
    assert len(list((tmp_path/'p2/updates').glob('*.json'))) == 3
    with pytest.raises(ValueError, match='provenance'):
        train.train(*args, num_envs=12, device='cpu')


def test_export_verifies_actor_and_time_contract(tmp_path):
    from src.tasks.velocity.v10.model import V10ActorCritic
    checkpoint = tmp_path/'model.pt'
    final_gate = tmp_path/'final_result.json'
    checkpoint.write_bytes(b'accepted')
    final_gate.write_text('{"passed":true}')
    contract = train._export(V10ActorCritic(), checkpoint, tmp_path/'deploy', 'p1', final_gate)
    assert contract['inputs']['heightmap'] == [3, 40, 30]
    assert contract['inputs']['history'] == [5, 45]
    assert 'previous_issued_action' in contract['proprio_order']
    assert 'capture' in contract['heightmap']
    assert len(contract['joint_order']) == 12
    assert train.sha256(tmp_path/'deploy/student_actor.pt') == contract['actor_sha256']


def test_fixed_early_diagnostic_and_retry(tmp_path, monkeypatch):
    from src.tasks.velocity.v10 import p2_eval
    from src.tasks.velocity.v10.p2_env import STAGES
    rows = p2_eval.diagnostic_cases()
    assert rows == p2_eval.diagnostic_cases()
    assert len(rows) == 6
    assert {r['task'] for r in rows} == {'F_WALK', 'F_STOP', 'S_ROUTE'}
    assert {r['suite'] for r in rows} == {'P2_DIAGNOSTIC'}
    assert train.DIAGNOSTIC_ROUNDS == (0,5,10,25)
    latest = tmp_path/'latest.pt'
    latest.write_bytes(b'committed')
    calls = []
    def measure(model, manifest, stage, mode, device, batch_size, cache, config):
        calls.append((model, mode))
        assert manifest == rows and batch_size <= len(rows)
        return [dict(case_sha256=r['case_sha256'], passed=True, reasons=[],
                     expected_windows=['walk_0'], windows={'walk_0': {'rmse': .17}},
                     terminal_phase='WALK', physical_failures=[]) for r in rows]
    monkeypatch.setattr(p2_eval, '_measure', measure)
    args = (tmp_path, 'run', latest, 0, 'actor', 'p1', STAGES['A'], 'cpu', 100)
    train._diagnostic(*args)
    train._diagnostic(*args)
    assert len(calls) == 6
    report = train._read(tmp_path/'diagnostics'/'000000.json')
    case = report['modes']['nominal']['candidate']['F_WALK']['cases'][0]
    assert case['windows'] == {'walk_0': {'rmse': .17}}
    latest.write_bytes(b'different')
    with pytest.raises(ValueError, match='diagnostic'):
        train._diagnostic(*args)
