import json
import math

import pytest
import torch

from src.tasks.velocity.p3.course import (
    DESCEND, DIAGONAL, REVERSE, SPIN, STRAFE, TURN, load_course, probe_draws, sample)
from src.tasks.velocity.p3.model import P3Model, blend_weight
from src.tasks.velocity.p3.rewards import landing, step_credit, tracking
from src.tasks.velocity.p3.train import FlatReplay, summarize
from src.tasks.velocity.v10.model import V10ActorCritic


def test_course_covers_motion_and_backward_only_stairs():
    course = load_course()
    assert sum(s['rounds'] for s in course['stages']) == 1800
    for stage in course['stages']:
        u = probe_draws(stage, 384, 'cpu')
        role, tile, c = sample(stage, u)
        assert set(role.tolist()) == set(range(6 if stage['levels'] else 5))
        assert torch.all(c[role == REVERSE, 0] < 0)
        assert torch.all(c[role == SPIN, :2] == 0)
        assert torch.all(c[role == STRAFE, 0] == 0)
        for i, axis in ((STRAFE, 1), (SPIN, 2), (TURN, 2), (TURN, 0)):
            assert set(c[role == i, axis].sign().tolist()) == {-1., 1.}
        assert c[role == DIAGONAL, :2].sign().unique(dim=0).size(0) == 4
        assert torch.all(tile[role != DESCEND] == 0)
        if stage['levels']:
            assert set(tile[role == DESCEND].tolist()) == set(range(1, len(stage['levels'])+1))
            assert torch.all(c[role == DESCEND, 0] < 0)
            assert torch.all(c[role == DESCEND, 1:] == 0)
    role, _, c = sample(stage, torch.rand(4096, 8))
    bins = torch.atan2(c[role == DIAGONAL, 1], c[role == DIAGONAL, 0])
    assert ((bins + math.pi) * 8 / math.pi).floor().unique().numel() == 16


def test_invalid_curriculum(tmp_path):
    cfg = load_course()
    cfg['stages'][-1]['delay_ms'] = 11
    f = tmp_path/'bad.json'
    f.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        load_course(f)


def test_tracking_rewards_command_and_signed_rotation():
    c = torch.tensor([[-.4,0,0], [0,.4,0], [0,0,-.7], [.3,-.2,.5]])
    cfg = load_course()['rewards']
    def rate(x):
        return tracking(c, x[:, :2], x[:, 2], cfg)[0]
    assert torch.all(rate(c) > rate(0*c))
    assert torch.all(rate(c) > rate(-c))
    assert torch.all(rate(c) > rate(1.5*c))
    assert torch.allclose(rate(c), rate(c).flip(0))


def test_credit_requires_support_and_never_repeats():
    feet = torch.zeros(2, 4, 3)
    feet[:, :, 2] = .232
    levels = torch.tensor([3, 3])
    support = torch.tensor([[1,0,0,0],[1,1,0,0]], dtype=torch.bool)
    best, gain = step_credit(feet, support, levels, torch.zeros(2, dtype=torch.long))
    assert gain.tolist() == [0, 2]
    assert not step_credit(feet, support, levels, best)[1].any()


def test_descent_finish_requires_ground_heading_and_rearward_speed():
    pos = torch.tensor([[-.6,0,.4]]).repeat(5,1)
    feet = torch.zeros(5,4,3)
    feet[:, :, 0] = -.5
    feet[1, 1, 0] = .01
    support = torch.ones(5,4,dtype=torch.bool)
    support[2] = False
    vel = torch.tensor([[-.3,0]]).repeat(5,1)
    vel[3,0] = .3
    yaw = torch.zeros(5)
    yaw[4] = 3.
    assert landing(pos, feet, support, vel, torch.zeros_like(pos),
                   torch.tensor([[0.,0.,-1.]]).repeat(5,1), yaw).tolist() == [True]+[False]*4


def test_model_preserves_legacy_commands_with_gradients(monkeypatch):
    class Gait(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.normalizer = torch.nn.Identity()
            self.mlp = torch.nn.Linear(45, 12)
    monkeypatch.setattr('src.tasks.velocity.p3.model.BlindTeacher', Gait)
    parent = V10ActorCritic()
    model = P3Model(parent.state_dict())
    c = torch.tensor([[.5,0,0], [0,0,0], [-.4,0,0], [0,.35,0], [0,0,-.7]])
    obs = dict(proprio=torch.randn(5,45), history=torch.randn(5,5,45),
               heightmap=torch.randn(5,3,40,30), route_error=torch.randn(5,3))
    obs['proprio'][:, 6:9] = c
    assert blend_weight(c).flatten().tolist() == [0,0,1,1,1]
    assert torch.equal(model(obs)[2:], model.flat_target(obs)[2:])
    model(obs).sum().backward()
    assert model.actor.mlp[-1].bias.grad.tolist() == [3.]*12
    assert all(p.grad is None for p in model.reference.parameters())
    assert all(p.grad is None for p in model.gait.parameters())
    with torch.no_grad():
        model.actor.mlp[-1].bias.add_(.1)
    assert torch.equal(model(obs)[:2], parent(obs)[:2])


def test_replay_excludes_descent_and_reports_grouped_by_height():
    roles = torch.arange(6)
    replay = FlatReplay(dict(actions=roles, obs={'proprio':roles}), roles, torch.Generator())
    assert set(replay.sample_per_task(3)['actions'].tolist()) == set(range(5))
    reports = [dict(role=torch.tensor([5,5]), levels=torch.tensor([1,2]),
                    success=torch.tensor([1,0]), physical=torch.tensor([0,1]),
                    steps_down=torch.tensor([1,1]), timeout=torch.zeros(2),
                    rmse=torch.zeros(2), yaw_rmse=torch.zeros(2),
                    duration=torch.ones(2), drift=torch.zeros(2))]
    row = summarize(reports)['descend']
    assert row['progress'] == .75 and row['by_level']['2']['success'] == 0


@pytest.mark.parametrize('height', [.10, .125, .15, .175, .20])
def test_practice_height_matches_collision_map_and_credit(height):
    from src.tasks.velocity.v10.geometry import terrain_from_case, primitives, query_local, route_height
    terrain = terrain_from_case(dict(task='S_ROUTE', stairs=1, width=1.2, rise=height))
    assert [p.top for p in primitives(terrain)] == [0, height, 0, height]
    pts = torch.tensor([[-.5,0], [.1,0], [.75,0]])
    z, valid = query_local(pts, terrain)
    assert valid.all() and torch.allclose(z, torch.tensor([0.,height,height]))
    assert torch.allclose(route_height(pts[:,0], terrain), z)
    feet = torch.zeros(1,4,3)
    feet[:,:,2] = height+.032
    support = torch.ones(1,4,dtype=torch.bool)
    best, gain = step_credit(feet, support, torch.tensor([1]), torch.tensor([0]), height)
    assert not gain.any()
    feet[:,:2,2] = .032
    assert step_credit(feet, support, torch.tensor([1]), best, height)[1].item() == 1


def test_training_resume_rollback_and_next_stage(tmp_path, monkeypatch):
    from argparse import Namespace
    from src.tasks.velocity.p3 import train

    class Env:
        def __init__(self, stage, *args):
            self.generator = torch.Generator()

        def reset(self):
            pass

        def close(self):
            pass

    class Model(torch.nn.Linear):
        def __init__(self, state):
            super().__init__(1, 1, bias=False)
            self.load_state_dict(state)

        def cuda(self):
            return self

        def constrain_std(self, limit):
            pass

    path = tmp_path/'model.pt'
    torch.save(dict(schema=train.P2_SCHEMA, model={'weight':torch.zeros(1,1)},
                    progress={'stage':'B','round':41}), path)
    cfg = load_course()
    cfg['stages'] = cfg['stages'][:2]
    cfg['eval_interval'] = 1
    for s in cfg['stages']:
        s['rounds'] = 2
    (tmp_path/'course.json').write_text(json.dumps(cfg))
    args = Namespace(output_dir=tmp_path/'out', config=tmp_path/'course.json',
                     checkpoint=path, seed=42, num_envs=64, lr=1e-5, keep_coef=2.,
                     max_std=.15, microbatch=64, resume=False)
    scores = iter([.6, .8, .4, .5, .6, .7])
    monkeypatch.setattr(train, 'evaluate', lambda *a:dict(score=next(scores)))
    monkeypatch.setattr(train, 'MobilityEnv', Env)
    monkeypatch.setattr(train, 'P3Model', Model)
    calls = []

    def update(env, learner):
        calls.append(learner.model.weight.item())
        if len(calls) == 2:
            raise InterruptedError()
        with torch.no_grad():
            learner.model.weight.add_(1.)
        return {}
    monkeypatch.setattr(train, 'update', update)
    with pytest.raises(InterruptedError):
        train.train(args)
    args.resume = True
    train.train(args)
    assert calls == [0, 1, 1, 1, 2]
    latest = train._load(args.output_dir/'latest.pt')
    assert latest['progress']['total'] == 4 and latest['model']['weight'].item() == 3
    assert json.loads((args.output_dir/'omni/eval_000002.json').read_text())['rollback']['to'] == 1
