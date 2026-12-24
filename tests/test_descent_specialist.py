import pytest
import torch

from src.tasks.stairs.audit import Route
from src.tasks.stairs.controller import StairController
from src.tasks.stairs.descent import Transfer, curriculum, advance_streak
from src.tasks.stairs.env import StairsEnv


def pose(level, lift=0.):
    return torch.tensor([.2*level-.1, 0., .032+.04*level+lift]).expand(2, 4, 3).clone()


def stance(tracker, level):
    for _ in range(3):
        result = tracker.step(pose(level), torch.full((2, 4), 20.))
    return result


def test_transfer_sequence_and_reset():
    t = Transfer(curriculum()[0], 2, 'cpu')
    stance(t, 5)
    for i in range(2):
        feet = pose(5, .01)
        if i:
            feet[1] = pose(5)[1]
        t.step(feet, torch.zeros(2, 4))
    active, passive, paired, loads = stance(t, 4)
    assert active.tolist() == [4, 0] and passive.tolist() == [0, 4]
    assert paired.tolist() == [1, 0] and loads.tolist() == [4, 4]
    assert stance(t, 4)[0].sum() == 0
    t.reset(torch.tensor([1]))
    assert t.last[:, 0].tolist() == [4, -1] and t.clean.all()
    t.step(pose(4, .02), torch.zeros(2, 4))
    t.step(pose(4, .02), torch.zeros(2, 4))
    assert stance(t, 2)[0].sum() == 0
    assert not t.clean.any()


def test_block_passive_drop_and_repeated_credit():
    t = Transfer(curriculum()[0], 2, 'cpu')
    stance(t, 5)
    assert stance(t, 4)[0].sum() == 0  # dragging a loaded foot
    assert not t.clean.any()
    t.reset(slice(None))
    stance(t, 5)
    for level in [4, 5, 4]:
        for _ in range(2):
            t.step(pose(5, .02), torch.zeros(2, 4))
        active, _, _, _ = stance(t, level)
    assert not active.any() and t.covered().tolist() == [1, 1]


def test_support_loss_excludes_finish():
    t = Transfer(curriculum()[0], 2, 'cpu')
    for _ in range(9):
        t.reward('support', pose(5, .02), torch.zeros(2, 4), torch.zeros(2, 3),
                 torch.ones(2, dtype=torch.bool), torch.zeros(2), torch.zeros(2, dtype=torch.bool),
                 torch.zeros(2, dtype=torch.bool), torch.zeros(2, 2))
    assert not t.clean.any()


def test_course():
    routes = curriculum()
    assert [r.rise for r in routes[:6]] == [.04, .08, .12, .16, .18, .20]
    assert [r.levels for r in routes[5:]] == [5, 10, 15, 20]
    assert advance_streak(routes[0], 121, 128, 1) == 0
    assert advance_streak(routes[0], 122, 128, 1) == 2
    assert advance_streak(routes[-1], 115, 128, 1) == 0
    assert advance_streak(routes[-1], 116, 128, 1) == 2
    with pytest.raises(ValueError):
        StairsEnv(Route(1), 1, device='cpu', profile='specialist')


class Original(torch.nn.Module):
    def forward(self, obs):
        return obs['heightmap'][:, 0, 0, :12]


class Expert(torch.nn.Module):
    def forward(self, obs):
        return torch.ones(len(obs['proprio']), 12)


def test_switch_preserves_legacy_commands_and_packets():
    cmd = torch.tensor([[-.25, 0, 0], [.25, 0, 0], [0, .25, 0], [0, -.25, 0],
                        [.2, .2, 0], [0, 0, .4], [.3, 0, -.3], [-.35, 0, 0]])
    n = len(cmd)
    ctrl = StairController(Original(), Expert(), n, 'cpu')
    m = torch.zeros(n, 3, 40, 30)
    original = torch.full_like(m, -.5)
    m[:, 1] = 1
    m[:-1, 0] = (torch.arange(40)//4)[:, None]*.04/1.5
    m[:, 1, :, 12:14] = 0
    obs = dict(proprio=torch.zeros(n, 45), heightmap=m)
    obs['proprio'][:, 6:9] = cmd
    assert (ctrl(obs, original) == -.5).all()
    m[:, 2] = .04
    assert (ctrl(obs, original) == -.5).all()
    for _ in range(10):
        m[:, 2] = 0
        action = ctrl(obs, original)
    assert (action[0] == 1).all() and (action[1:] == -.5).all()
    ctrl.reset(torch.tensor([1]))
    assert ctrl.enabled[0]
    m[:, 0] = 0
    for _ in range(12):
        action = ctrl(obs, original)
    assert (action == -.5).all()
