"""Small training contracts. These are not evidence of policy performance."""
import copy
from contextlib import closing

import pytest
import torch

from scripts.train_joint import decision, parse
from src.tasks.stairs.audit import Route
from src.tasks.unified.env import LandingTransfer, make_env
from src.tasks.unified.joint import JointPPO, normal_kl, quotas
from src.tasks.unified.model import Student


def test_share_by_steps_and_guard():
    assert quotas(1400, 0) == dict(flat=420, up15=140, up20=140, down15=700)
    assert quotas(1400, 1) == dict(flat=420, up15=140, up20=140, down15=140, down20=560)
    with pytest.raises(ValueError):
        quotas(19, 0)
    ok = dict(eligible=True)
    low, high = [dict(count=128, accepted=n) for n in [115, 116]]
    assert decision(ok, dict(down15=high), 0) == ('continue', 1)
    assert decision(ok, dict(down15=high), 1) == ('promote', 2)
    assert decision(ok, dict(down15=low, down20=high), 1) == ('continue', 0)
    assert decision(dict(eligible=False), dict(down15=high), 1) == ('rollback', 0)


def test_cli_budget_and_device(tmp_path):
    cmd = [str(tmp_path/'new'), '--source', __file__]
    args = parse(cmd)
    assert args.stage_budget == 5000 and args.steps == 24
    for tail in (['--memory-fraction', '.2'], ['--stage-budget', '0'], ['--worlds', '15'],
                 ['--probe-every', '0'], ['--lr', 'nan']):
        with pytest.raises(SystemExit):
            parse(cmd+tail)


def test_clearance_paid_once_on_load_not_for_hanging_above_lower_ground():
    tr = LandingTransfer(Route(-1, 20, .15), 1, 'cpu')

    def step(level, lift=0., load=25.):
        feet = torch.zeros(1, 4, 3)
        feet[:, :, 0] = (level-.5)*.20
        feet[:, :, 2] = level*.15+.032+lift
        return tr.reward(feet, torch.full((1, 4), load), torch.zeros(1, 3),
                         torch.ones(1, dtype=torch.bool), torch.zeros(1), torch.zeros(1, 2),
                         torch.tensor([[-.25, 0., 0.]]), torch.full((1, 4), level*.15),
                         torch.zeros(1), 'support')[1]

    for duration, lift, expected in [(3, .15, 0.), (3, .23, .16), (45, .23, 0.)]:
        tr.reset(slice(None))
        for _ in range(4):
            step(20)
        for _ in range(duration):
            metrics = step(19, lift, 0.)
            assert metrics['swing_reward'] == 0 and metrics['landing_reward'] == 0
        assert step(19)['landing_reward'] == 0
        assert step(19)['landing_reward'] == 0
        assert step(19)['landing_reward'].item() == pytest.approx(expected)
        assert step(19)['landing_reward'] == 0


def test_normal_log_ratio_and_analytic_kl():
    mean, target, action = torch.randn(3, 9, 12)
    sd = torch.full((9, 1), .18)
    p = torch.distributions.Normal(mean, sd)
    q = torch.distributions.Normal(target, sd)
    torch.testing.assert_close(normal_kl(mean, target, sd),
                               torch.distributions.kl_divergence(p, q).sum(1))
    torch.testing.assert_close(normal_kl(action, target, sd)-normal_kl(action, mean, sd),
                               (p.log_prob(action)-q.log_prob(action)).sum(1), atol=1e-4, rtol=1e-4)


def test_live_joint_training_no_action_switch_and_recovery():
    torch.manual_seed(5)
    student = Student()
    learner = JointPPO(student, 3e-6, 42)
    source = copy.deepcopy(learner.state())
    batches = []
    for task, n in quotas(30, 1).items():
        with closing(make_env(task, n, 42, 'cpu', evaluation=False)) as env:
            if task.startswith('down'):
                x = env.robot.data.root_link_pos_w[:, 0]
                assert ((x == 7) | ((x >= 4.5) & (x < 5))).all()
                assert (env.observe()['history'][:, :, 6] == -.25).all()
                assert not env.observe()['proprio'][:, 7:9].any()
            batch, stats = learner.collect(env, task, 2)
            assert len(batch['action']) == stats['steps'] == n*2
            if task.startswith('down'):
                assert not batch['target'].any()
            else:
                torch.testing.assert_close(batch['target'], batch['mean'])
            batches.append(batch)
    metrics = learner.update(batches, epochs=1, micro=7)
    assert metrics['actor_grad'] > 0 and metrics['critic_grad'] > 0
    assert set(metrics['tasks']) == set(quotas(30, 1))
    assert metrics['tasks']['down15']['anchor_kl'] == 0
    assert any(not p.equal(q) for p, q in zip(student.parameters(), learner.anchor.parameters()))
    torch.testing.assert_close(learner.anchor.state_dict(), source['student'])
    learner.rollback(source)
    torch.testing.assert_close(student.state_dict(), source['student'])
    assert learner.optimizer.param_groups[0]['lr'] == 1.5e-6
    assert learner.keep == .4
