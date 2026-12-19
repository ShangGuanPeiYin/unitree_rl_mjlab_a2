import json

import numpy as np
import pytest
import torch

from src.tasks.velocity.p3.model import P3Model
from src.tasks.velocity.p3.train import FlatReplay
from src.tasks.velocity.p4.course import (
    ASCEND, DEFAULT, DESCEND, FORWARD, ROLES, assess, keys, load_course, references, sample)
from src.tasks.velocity.p4.env import P4Env
from src.tasks.velocity.p4.model import P4Model
from src.tasks.velocity.p4.references import compile_path
from src.tasks.velocity.p4.rewards import crest_penalty, similarity, step_events, support_pattern


def course():
    return json.loads(DEFAULT.read_text())


def test_commands_probe_and_retention():
    cfg = course()
    assert sum(s['rounds'] for s in cfg['stages']) == 26600
    for stage in cfg['stages']:
        role, tile, cmd = sample(cfg, stage, torch.rand(384, 8), True)
        assert role.bincount().tolist() == [48]*8
        for idx in (ASCEND, DESCEND):
            assert set(tile[role == idx].tolist()) == set(range(1, len(stage['levels'])+1))
        assert not tile[role < DESCEND].any()
        assert (cmd[role == DESCEND, 0] < 0).all()
        assert (cmd[role == ASCEND, 0] > 0).all()
        assert (cmd[role == FORWARD, 0] > 0).all()
        assert not cmd[role >= FORWARD, 1:].any()
        assert cmd[role == ASCEND, 0].max() == .5
    replay = FlatReplay({'actions':role}, role, torch.Generator(), DESCEND)
    assert set(replay.sample_per_task(5)['actions'].tolist()) == set(range(6))


def test_compile_and_check_bank(tmp_path):
    cfg = course()
    stage = cfg['stages'][0]
    cfg['stages'] = [stage]
    (tmp_path/'summary.json').write_text('{"success":true}')
    pose = np.zeros((3, 7))
    pose[:, 0], pose[:, 3] = [-1., 0., .2], 1.
    np.savez(tmp_path/'motion.npz', pose=pose, force=np.ones((3, 4))*20, joints=np.zeros((3, 12)))
    target = compile_path(tmp_path, 'up', 1, lambda q: np.zeros((len(q), 12)))
    assert target.shape == (1001, 29)
    assert np.all(target[:, 13:17] == 1)
    cfg['references'] = str(tmp_path/'bank.npz')
    np.savez(cfg['references'], **{k:target for k in keys(stage)})
    path = tmp_path/'course.json'
    path.write_text(json.dumps(cfg))
    checked = load_course(path)
    assert references(checked, stage, 'cpu').shape == (2, 1, 1001, 29)
    np.savez(cfg['references'], fake=target)
    with pytest.raises(ValueError, match='bank changed'):
        references(checked, stage, 'cpu')
    stage['delay_ms'] = 11
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='invalid P4 stage'):
        load_course(path)


def test_diagonal_support_and_mirrored_pose():
    contact = torch.tensor([[1,0,0,1],[0,1,1,0],[1,1,0,0],[1,0,0,0],[1,1,1,1]], dtype=torch.bool)
    pair, under = support_pattern(contact)
    assert pair.tolist() == [1,-1,0,0,0]
    assert under.tolist() == [False,False,False,True,False]
    target = torch.zeros(1, 29)
    target[0, 1] = .3
    target[:, 13:17] = contact[0]
    joints = torch.zeros(1, 12)
    joints[0, 3] = -.3
    match = similarity(target, torch.zeros(1), joints, contact[1:2], torch.zeros(1,4,3))
    assert all(v.item() == pytest.approx(1.) for v in match)


def test_step_order_ignores_under_platform_and_skips():
    feet = torch.zeros(2, 4, 3)
    feet[:, :, 0] = torch.tensor([[.1, .3, .1, .1], [.3, .1, .65, -.1]])
    z = torch.tensor([[.2,.4,.2,.2],[.4,.2,0.,0.]])
    feet[:, :, 2] = z + .032
    support = torch.ones(2, 4, dtype=torch.bool)
    support[0, 2] = False
    args = (feet, support, z, torch.tensor([3,3]), .2, torch.tensor([False,True]))
    depth, good, skip, margin = step_events(*args, torch.zeros(2, 4, dtype=torch.long))
    assert depth.tolist() == [[1,2,0,1],[1,2,0,3]]
    assert good.tolist() == [2,1] and skip.tolist() == [1,3]
    assert (margin > .04).all()
    assert not step_events(*args, depth)[1].any()


def test_dive_and_runaway_speed_penalty():
    v = torch.tensor([.5, 1.27, .5, .5])
    loss = crest_penalty(course()['rewards'], v, torch.full_like(v, .5),
                         torch.tensor([0.,0.,-.13,0.]), torch.tensor([0.,0.,0.,2.]))
    assert loss[0] == 0 and (loss[1:] > 0).all()


def test_quality_excludes_slide_hits_and_dive():
    env = object.__new__(P4Env)
    env.limits = course()['gates']['final']
    env.levels = torch.full((6,), 5)
    env.stats = {k:torch.full((6,), v) for k,v in dict(
        frames=100., diag=60., under=1., good=20., exit_error=0., exit_frames=10.,
        peak_ratio=1., dip=0., switches=4., hits=0., margin=.05).items()}
    for i, (key, value) in enumerate([('under',3.),('hits',1.),('dip',7.),('peak_ratio',2.),('good',17.)], 1):
        env.stats[key][i] = value
    good = torch.ones(6, dtype=torch.bool)
    assert env._quality(good, good)[0].tolist() == [True] + [False]*5


def test_worst_direction_length_and_strict_flat_gate():
    cfg = course()
    stage = cfg['stages'][-1]
    tasks = {name:dict(episodes=10, success=6, promotion_success=9) for name in ROLES[:DESCEND]}
    for name in ROLES[DESCEND:]:
        tasks[name] = dict(by_level={str(n):dict(episodes=10, success=9, quality=8,
            sequence=.98, progress=.99, similarity=.9, diagonal=.6, under=0., hits=0.) for n in stage['levels']})
    report = dict(tasks=tasks)
    assert assess(report, cfg, stage, final=False)['passed']
    assert not assess(report, cfg, stage, final=True)['passed']
    tasks['descend']['by_level']['20']['quality'] = 6
    assert not assess(report, cfg, stage, final=False)['passed']


def test_separate_ascent_initializes_exactly_from_p3(monkeypatch):
    class Gait(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.normalizer = torch.nn.Identity()
            self.mlp = torch.nn.Linear(45, 12)
    monkeypatch.setattr('src.tasks.velocity.p3.model.BlindTeacher', Gait)
    parent = P3Model(None)
    with torch.no_grad():
        parent.actor.mlp[-1].bias.add_(.1)
    model = P4Model(parent.state_dict())
    obs = dict(proprio=torch.randn(4,45), history=torch.randn(4,5,45),
               heightmap=torch.randn(4,3,40,30), route_error=torch.randn(4,3))
    obs['proprio'][:, 6:9] = torch.tensor([[.5,0,0],[0,0,0],[-.2,0,0],[0,0,.5]])
    assert torch.equal(model(obs), parent(obs))
    model(obs).sum().backward()
    assert model.ascent.mlp[-1].bias.grad.tolist() == [1.]*12
    assert model.actor.mlp[-1].bias.grad.tolist() == [2.]*12
    assert all(p.grad is None for p in model.reference.parameters())


def test_best_prefers_smoother_crest_even_before_clean_pass():
    cfg = course()
    stage = cfg['stages'][0]
    tasks = {name:dict(episodes=10, success=10, promotion_success=10) for name in ROLES[:DESCEND]}
    for name in ROLES[DESCEND:]:
        tasks[name] = dict(by_level={'1':dict(episodes=10, success=10, quality=0,
            sequence=.75, progress=1., similarity=.6, diagonal=.6, under=.15, hits=2.)})
    up = tasks['ascend']['by_level']['1']
    up.update(crossed=10, peak_ratio=2.8, dip=10., exit_rmse=.35)
    old = assess(dict(tasks=tasks), cfg, stage, final=False)
    up.update(peak_ratio=1.8, dip=7., exit_rmse=.21)
    new = assess(dict(tasks=tasks), cfg, stage, final=False)
    assert not new['passed'] and new['score'] > old['score']


def test_refinement_controls_crest_and_reverse_rush():
    from src.tasks.velocity.p4.rewards import refinement_rate
    cfg = json.loads(DEFAULT.with_name('refine.json').read_text())
    assert cfg['stages'][0]['levels'] == [5] and cfg['stages'][0]['rise'] == .2
    assert cfg['gates']['final'] == course()['gates']['final']
    c = torch.tensor([[.5,0,0]]*3 + [[-.2,0,0]]*2)
    up = c[:, 0] > 0
    v = torch.tensor([.5,.9,0.,.2,.8])
    rate = refinement_rate(cfg['rewards'], c, v, ~up, up, torch.ones_like(v), torch.zeros_like(v))
    assert rate[0] > rate[1] and rate[0] > rate[2] and rate[3] > rate[4]


def test_refinement_freezes_output_across_ppo_updates(monkeypatch):
    monkeypatch.setattr('src.tasks.velocity.p3.model.BlindTeacher', torch.nn.Identity)
    model = P4Model(None)
    model.freeze_output = True
    model.set_phase('P1')
    assert not any(p.requires_grad for p in model.ascent.mlp[-1].parameters())
    assert model.ascent.mlp[0].weight.requires_grad and model.actor.mlp[-1].weight.requires_grad


def test_cadence_speed_phase_debounce_and_reset():
    from src.tasks.velocity.p4.rewards import FootCadence
    cfg = json.loads(DEFAULT.with_name('refine.json').read_text())
    assert cfg['rewards']['switch'] == 0
    state = FootCadence(6, 'cpu')
    speeds = torch.tensor([.5, -.2, .5, .5, .5, .5])
    active = torch.tensor([True]*5 + [False])
    costs = torch.zeros(6)
    for t in range(22):
        raw = torch.tensor([t < 10 or t >= 20, t < 10 or t >= 20,
                            t < 17 or t >= 20, t != 9, t < 5 or t >= 10,
                            t < 5 or t >= 10])
        costs += state.update(raw[:, None].expand(-1, 4), active, torch.full((6,), t),
                              speeds, cfg['cadence'])
    assert costs[0] == costs[3] == costs[5] == 0
    assert costs[1] > 0 and costs[2] > 0 and costs[4] > costs[1]
    assert state.stats['cycles'].tolist() == [4,4,4,0,4,0]
    state.reset(torch.tensor([0, 2]))
    assert state.stats['cycles'].tolist() == [0,4,0,0,4,0]
    assert (state.landing[0] == -1).all() and not state.loaded[0].any()


def test_cadence_requires_no_switch_bonus(tmp_path):
    cfg = json.loads(DEFAULT.with_name('refine.json').read_text())
    cfg['rewards']['switch'] = .1
    path = tmp_path/'invalid.json'
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='cadence'):
        load_course(path)
