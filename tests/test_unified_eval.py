"""Synthetic probe reports exercise the protocol, not policy performance."""
import json
import random

import numpy as np
import pytest
import torch

from scripts.evaluate_stairs import regrade
from src.tasks.stairs.audit import Route
from src.tasks.unified import evaluate as ev


def table(student, n=128):
    rows = {}
    for skill in ev.GROUPS:
        row = dict(skill=skill, count=n, seed=42, student=student, initial_sha256='a'*64, policy_sha256='b'*64,
                   passed=n, success=[True]*n, physical=0, rmse=.05)
        if skill in ev.ASCENTS:
            row.update(covered=n, covered_success=[True]*n, accepted=n, accepted_success=[True]*n,
                       strict_passed=n-1, strict_success=[True]*(n-1)+[False], timeout=0)
        else:
            row.update(yaw_rmse=.04, drift=.1)
        rows[skill] = row
    return rows


def test_paired_gate_never_pools_skills_or_uses_short_probes():
    assert ev.retention(table(False), table(True))['eligible']
    assert not ev.retention(table(False, 2), table(True, 2), 2)['eligible']
    a, b = table(False), table(True)
    for rows, skill in ((a, 'reverse'), (b, 'diagonal')):
        rows[skill]['success'][:3] = [False]*3
        rows[skill]['passed'] -= 3
    assert ev.retention(a, b)['eligible']
    b['diagonal']['success'][3] = False
    b['diagonal']['passed'] -= 1
    result = ev.retention(a, b)
    assert not result['eligible']
    assert result['groups']['diagonal']['lost'] == 4
    assert result['groups']['reverse']['gained'] == 3
    assert result['reasons'] == ['diagonal:regression']


def test_physical_and_strict_are_independent_checks():
    a, b = table(False), table(True)
    for row in (a['spin'], b['spin']):
        row['success'][0] = False
        row['passed'] -= 1
    b['spin']['physical'] += 1
    b['up15']['strict_success'][0] = False
    b['up15']['strict_passed'] -= 1
    assert ev.retention(a, b)['reasons'] == ['spin:physical']


@pytest.mark.parametrize('bad', [
    {'count': 64}, {'student': False}, {'seed': 7}, {'initial_sha256': 'b'*64},
    {'rmse': float('nan')}, {'success': [1]*128}, {'passed': 129}, {'physical': -1},
    {'success': []}, {'skill': 'stop'}, {'strict_passed': 3}, {'timeout': 1},
])
def test_invalid_or_unpaired_groups_fail_closed(bad):
    a, b = table(False), table(True)
    b['up20'].update(bad)
    assert not ev.retention(a, b)['eligible']


def test_missing_and_both_low_are_not_evidence_of_retention():
    a, b = table(False), table(True)
    del a['turn']
    for row in (a['stop'], b['stop']):
        row.update(passed=0, success=[False]*128)
    assert ev.retention(a, b)['reasons'] == ['turn:invalid_or_missing', 'stop:low_success']


def test_no_mixing_of_student_checkpoints():
    b = table(True)
    b['up20']['policy_sha256'] = 'f'*64
    assert ev.retention(table(False), b)['reasons'] == ['mixed_student_weights']


def test_no_strict_evidence_and_weak_teacher():
    a, b = table(False), table(True)
    for row in (a['up20'], b['up20']):
        row.update(strict_passed=0, strict_success=[False]*128)
    assert ev.retention(a, b)['eligible']
    a['up20'].update(passed=0, success=[False]*128, covered=0, covered_success=[False]*128,
                     accepted=0, accepted_success=[False]*128, physical=128)
    assert ev.retention(a, table(True))['eligible']


def test_coverage_requires_both_groups_in_order_and_full_route():
    route = Route(1, 20, .15)
    result = dict(coverage=[21, 21], reached=True, failures=['slide'])
    assert ev._covered(route, result)
    assert not ev._covered(route, dict(result, reached=False))
    assert not ev._covered(route, dict(result, coverage=[21, 20]))
    assert not ev._covered(route, dict(result, failures=['skip_or_backstep']))
    a, b = table(False), table(True)
    for row in (a['up15'], b['up15']):
        row.update(strict_passed=1, strict_success=[True]+[False]*127)
    b['up15'].update(accepted=122, accepted_success=[True]*122+[False]*6)
    assert ev.retention(a, b)['eligible']
    b['up15'].update(accepted=121, accepted_success=[True]*121+[False]*7)
    assert ev.retention(a, b)['reasons'] == ['up15:low_safe_coverage']


def test_advisory_quality_does_not_hide_hard_failures():
    route = Route(1, 20, .20)
    case = dict(coverage=[21, 21], reached=True, failures=list(ev.QUALITY), diagnostics=[])
    cases = [case] + [dict(case, failures=[reason]) for reason in (
        'attitude', 'physical_failure', 'edge', 'missing_transfer', 'unknown')]
    grade = ev.stair_grade(route, cases)
    assert grade['accepted_success'] == [True]+[False]*5
    assert grade['quality']['surge'] == 1


def test_descent_progress_requires_three_loads_per_foot_in_order():
    trace = np.zeros((12, 31))
    trace[:, 0] = 3.9
    for i in range(4):
        # Front skips a tread after one valid descent. Rear completes three.
        level = np.repeat([20, 19, 17 if i < 2 else 18, 17], 3)
        trace[:, 9+3*i] = (level-.5)*.20
        trace[:, 11+3*i] = .032+.15*level
        trace[:, 21+i] = 30
    r = ev.descent_progress(Route(-1, 20, .15), trace)
    assert (r['front'], r['rear'], r['common']) == (1, 3, 1)
    assert r['edge_progress_m'] == pytest.approx(-.1)
    trace[4, 21:23] = 0
    assert ev.descent_progress(Route(-1, 20, .15), trace)['common'] == 0


def test_flat_minimum_even_for_a_weak_teacher():
    a, b = table(False), table(True)
    for row in (a['turn'], b['turn']):
        row.update(passed=121, success=[True]*121+[False]*7)
    assert ev.retention(a, b)['reasons'] == ['turn:low_success']


class ToyPolicy(torch.nn.Module):
    def forward(self, p, history, heightmap):
        assert not self.training and not torch.is_grad_enabled()
        assert heightmap.eq(2).all()
        actions = torch.zeros(len(p), 12)
        actions[0, 0] = -3.2
        return actions


class ToyWorld:
    """The first slot fails, resets and succeeds before the last slot ends."""
    physics_hz = 500
    device = 'cpu'
    flat_steps = 2
    config = dict(flat_limits=dict(velocity_rmse=.1, yaw_rmse=.2, spin_drift=.25))
    route = Route(1, 20, .15, .25)
    closed = False
    t = 0

    def __init__(self, flat):
        self.flat = flat
        self.num_envs = 7 if flat else 2
        self.obs = dict(proprio=torch.zeros(self.num_envs, 45), route_error=torch.zeros(self.num_envs, 3),
                        heightmap=torch.ones(1), student_map=torch.tensor([2]), history=torch.zeros(1))

    def reset(self):
        torch.manual_seed(13)
        np.random.seed(13)
        random.seed(13)
        return self.obs

    def step(self, action):
        self.t += 1
        done = torch.arange(self.num_envs).eq(0) | (self.t == 2)
        if self.flat:
            ids = done.nonzero().flatten()
            info = dict(ids=ids, skill=ids, physical=ids == 0, success=ids != 0,
                        duration=torch.full_like(ids, self.t),
                        rmse=ids.float(), yaw_rmse=ids.float(), drift=ids.float())
        else:
            frame = torch.zeros(2, 31)
            if self.t == 1:
                frame[:, 0] = -3 if self.route.direction > 0 else 7
                frame[0, 30] = 1
            else:
                frame[:, 0] = 7.1 if self.route.direction > 0 else -3.1
                frame[:, 6] = .25*self.route.direction
            reached = frame[:, 0] >= 7 if self.route.direction > 0 else frame[:, 0] <= -3
            info = dict(frame=frame, reached=reached, failed=frame[:, 30].bool())
        return self.obs, None, done, info

    def close(self):
        self.closed = True


@pytest.mark.parametrize('task', ['flat', 'up15', 'down15'])
def test_first_episodes_only_and_standalone_actor(monkeypatch, tmp_path, task):
    flat = task == 'flat'
    env = ToyWorld(flat)
    if task == 'down15':
        env.route = Route(-1, 20, .15)
    monkeypatch.setattr(ev, 'make_env', lambda *args, **kwargs: env)
    policy = ToyPolicy()
    before = torch.get_rng_state(), random.getstate(), np.random.get_state()
    out = tmp_path / task
    rows = ev.evaluate(task, policy, student=True, count=1 if flat else 2,
                       seed=7, device='cpu', output=out)
    assert env.closed and policy.training
    assert torch.equal(torch.get_rng_state(), before[0]) and random.getstate() == before[1]
    np.testing.assert_array_equal(np.random.get_state()[1], before[2][1])
    assert json.loads((out / 'results.json').read_text())['groups'] == rows
    if flat:
        assert rows['forward']['physical'] == 1 and rows['reverse']['passed'] == 1
        assert rows['forward']['reasons']['physical'] == 1
        assert rows['forward']['over_limit_steps'] == 1 and rows['reverse']['over_limit_steps'] == 0
        assert not (out / 'traces.npz').exists()
    else:
        row = rows[task]
        if task == 'down15':
            assert row['common_mean'] == 0 and row['front_first'] == 0
            assert row['exit_rmse'] == 0
        assert row['success'] == [False, True] and row['physical'] == 1
        assert row['over_limit_rate'] == 1/3 and row['action_abs_max'] == pytest.approx(3.2)
        assert row['strict_passed'] == 0 and row['reasons']['discontinuity'] == 1
        assert [r['passed'] for r in regrade(out)] == row['strict_success']
        with np.load(out / 'traces.npz') as data:
            assert data['lengths'].tolist() == [1, 2]
            assert not data['frames'][1, 0].any()


def test_close_on_policy_failure_and_no_overwrite(monkeypatch, tmp_path):
    env = ToyWorld(False)
    monkeypatch.setattr(ev, 'make_env', lambda *args, **kwargs: env)
    args = dict(student=False, count=2, seed=1, device='cpu', output=tmp_path / 'first')
    policy = torch.nn.Module()
    with pytest.raises(NotImplementedError):
        ev.evaluate('up15', policy, **args)
    assert env.closed and policy.training
    with pytest.raises(FileExistsError):
        ev.evaluate('up15', policy, **args)
