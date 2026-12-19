import math
from types import SimpleNamespace

import torch

from src.tasks.velocity.watch_your_step.common import cases
from src.tasks.velocity.watch_your_step.fpm_training import (
    RolloutTrace, confirmed_landings, fit, rejection_reasons,
)
from src.tasks.velocity.watch_your_step.perception import Predictor, gather_scan, rotate_inverse


def test_pitch_projection_uses_published_map_and_preserves_fpm_xy():
    # An elevated tread and a pitched base. A missing Z projects into the wrong
    # cell even for a perfect XY predictor. The map predates the current pose.
    angle = math.radians(18)
    q = torch.tensor([[math.cos(angle / 2), 0., math.sin(angle / 2), 0.]])
    sample = torch.tensor([[0., 0., .42]])
    base = torch.tensor([[.04, 0., .43]])
    surface = .14
    foot = torch.tensor([[[.175, .125, surface + .032]]]).expand(1, 4, 3)
    xy = rotate_inverse(foot - base[:, None], q[:, None])[..., :2]
    heightmap = torch.zeros(1, 3, 40, 30)
    heightmap[:, 0] = (surface - .42) / 1.5
    heightmap[:, 1] = 1.
    scan, cells, valid = gather_scan(heightmap, sample, torch.zeros(1), base, q, xy)
    assert (cells[:, :, 24] == 19 * 30 + 17).all() and valid.all()
    torch.testing.assert_close(scan.view(1, 4, 51)[..., :2], xy)
    torch.testing.assert_close(scan.view(1, 4, 51)[..., 2:], torch.full((1, 4, 49), -.11))


def test_scan_noise_only_on_valid_heights():
    h = torch.zeros(1, 3, 40, 30)
    h[:, 1, :16] = 1.
    pose = torch.tensor([[0., 0., .4]])
    args = (h, pose, torch.zeros(1), pose, torch.tensor([[1., 0., 0., 0.]]), torch.zeros(1, 4, 2))
    clean, cells, valid = gather_scan(*args)
    noisy, noisy_cells, _ = gather_scan(*args, height_noise=.01)
    assert torch.equal(cells, noisy_cells)
    delta = (noisy - clean).view(1, 4, 51)
    assert not delta[..., :2].any() and not delta[..., 2:][~valid].any()
    assert 0 < delta[..., 2:][valid].abs().max() <= .010001
    assert torch.equal(gather_scan(*args)[0], clean)


def test_landing_requires_swing_load_and_same_episode():
    contact = torch.tensor([1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1]).bool()
    contact = contact[:, None, None].expand(-1, 2, 4)
    episode = torch.zeros(len(contact), 2, dtype=torch.long)
    episode[10:, 0] = 1
    confirmed = torch.zeros_like(contact)
    confirmed[10, :, 0] = True  # Last physics substep, confirmation next control frame.
    events = confirmed_landings(contact, episode, confirmed)
    assert events.nonzero().tolist() == [[9, 1, 0]]
    assert confirmed_landings(contact, episode).sum() == 4


def test_trace_split_by_seed_and_gravel_lane():
    trace = RolloutTrace(8096, 42)
    assert len(set(trace.ids)) == 64
    assert torch.bincount(torch.tensor(trace.ids) // 8 % 8).tolist() == [8] * 8
    terrain = cases.terrain('rough', gravel=True, amplitude=.08, gravel_density=.28)
    seed = cases.training_seed_pool(terrain)
    n = 8
    trace = RolloutTrace(n, 42, capacity=6)
    env = SimpleNamespace(states=[SimpleNamespace(phase='WALK')] * n,
                          current_cases=[dict(terrain=dict(terrain, terrain_seed=seed[i % 4])) for i in range(n)])
    obs = dict(system_state=torch.zeros(n, 36), root_position=torch.zeros(n, 3),
               root_quaternion=torch.tensor([[1., 0., 0., 0.]]).expand(n, 4),
               feet=torch.zeros(n, 4, 3), contact=torch.zeros(n, 4, dtype=torch.bool),
               episode=torch.arange(n))
    for step in range(6):
        obs['contact'].fill_(step >= 3)
        trace.record(env, obs)
    d = trace.dataset()
    assert d['target_gravel'].all()
    assert set(d['terrain_seed'][d['validation']].tolist()) == {seed[0]}
    assert set(d['terrain_seed'][~d['validation']].tolist()) == set(seed[1:4])


def test_fpm_gate_rejects_regression_despite_better_mean():
    old = dict(mean_error_m=.04, p90_error_m=.10,
               speed={'-0.5': dict(p90_error_m=.11, targets=500)})
    new = dict(old, mean_error_m=.03, speed={'-0.5': dict(p90_error_m=.16, targets=500)})
    assert rejection_reasons(new, old)
    assert not rejection_reasons(old, old)


def test_route_sampling_and_refit_survive_sparse_gravel_review():
    trace = RolloutTrace(8096, 42)
    terrain = [cases.terrain(), cases.terrain('rough'), cases.terrain('rough', gravel=True),
               cases.terrain('stairs')]
    env = SimpleNamespace(num_envs=8096, current_cases=[
        dict(terrain=terrain[(i // 2) % 4 if i % 2 else 3]) for i in range(8096)])
    ids = trace._route_ids(env)
    assert len(set(ids)) == 64 and sum(i % 2 for i in ids) == 32
    assert all(sum(i % 2 and (i // 2) % 4 == k for i in ids) == 8 for k in range(4))
    current = Predictor()
    current.version.fill_(13)
    before = {k: v.clone() for k, v in current.state_dict().items()}
    data = dict(state=torch.zeros(64, 36), target=torch.zeros(64, 4, 2),
                mask=torch.ones(64, 4, dtype=torch.bool), validation=torch.arange(64) % 4 == 0,
                terrain_seed=torch.arange(64), target_gravel=torch.arange(64) == 0,
                phase=torch.zeros(64, dtype=torch.long), terrain=torch.zeros(64, dtype=torch.long))
    result = fit(dict(data, lesson=5), current, seed=8, device='cpu', epochs=1)
    assert not result['accepted'] and result['epochs'] == 0
    assert all(torch.equal(t, before[k]) for k, t in current.state_dict().items())
    result = fit(dict(data, lesson=6), current, seed=8, device='cpu', epochs=1)
    assert result['epochs'] == 1 and 'target_gravel' in result['candidate']
