import os
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.tasks.velocity.s1_stairs import geometry
from src.tasks.velocity.s1_stairs.env import (
    EnvironmentHeightMap, S1StairsEnv, contact_severity, role_counts, sample_width,
)
from src.tasks.velocity.v09.map import HeightMap
from src.tasks.velocity.v10.geometry import Terrain, query_local, safe_top, corridor


def test_training_roles_and_continuous_curriculum():
    assert role_counts(8096) == dict(S_ROUTE=7286, F_WALK=162, F_STAND=162,
                                    F_STOP=162, P_WALK=162, P_STOP=162)
    for n in (1, 7, 20, 1024):
        assert sum(role_counts(n).values()) == n
    for round_number, maximum, anchor in ((1, 1.2, 1.2), (200, 1.2, 1.2),
                                        (201, 2.4, 1.2), (500, 2.4, 1.2),
                                        (501, 4., 4.), (2000, 4., 4.)):
        rng = random.Random(42)
        widths = [sample_width(rng, round_number) for _ in range(10000)]
        assert min(widths) == .8 and max(widths) <= maximum
        assert 1800 < widths.count(.8) < 2200
        assert 1800 < widths.count(anchor) < 2200
        assert len(set(widths)) > 5000
        snapshot = rng.getstate()
        first = sample_width(rng, round_number)
        rng.setstate(snapshot)
        assert sample_width(rng, round_number) == first


@pytest.mark.parametrize('kind', ['stairs', 'platform', 'flat'])
@pytest.mark.parametrize('width', [.8, .80001, 1.13729, 2.341, 4.])
def test_dynamic_queries_match_finite_primitive_oracle(kind, width):
    t = Terrain(kind, N=10 if kind == 'stairs' else 0, H=2., W=width)
    rng = torch.Generator().manual_seed(99)
    points = torch.rand((3, 1600, 2), generator=rng) * torch.tensor([20., 6.]) - torch.tensor([3., 3.])
    # Include exact tread and platform seams, and the actual erosion limits.
    special = torch.tensor([[k * .2, y] for k in range(11) for y in (0., .4, width / 2)])
    points[:, :len(special)] = special
    actual, valid = geometry.query_local(points, t, torch.full((3,), width))
    expected, expected_valid = query_local(points, t)
    assert torch.equal(valid, expected_valid)
    assert torch.allclose(actual, expected, atol=1e-6)
    assert torch.equal(geometry.corridor(points, t, torch.full((3,), width)), corridor(points, t))
    support_height = expected.clone()
    assert torch.equal(geometry.safe_top(points, support_height, t, torch.full((3,), width)),
                       safe_top(points, support_height, t))


def test_equal_width_last_tread_seam_and_wide_concave_corner():
    t = Terrain('stairs', N=10, W=.8)
    points = torch.tensor([[[1.99, 0.], [2., 0.], [2.01, 0.], [2., .39], [2.03, .43], [2.1, .5]]])
    height = torch.full(points.shape[:-1], 2.)
    assert geometry.safe_top(points, height, t, torch.tensor([.8])).tolist() == [[True, True, True, False, False, False]]
    wide = Terrain('stairs', N=10, W=1.2)
    assert torch.equal(geometry.safe_top(points, height, wide, torch.tensor([1.2])), safe_top(points, height, wide))


def test_world_width_independence_and_box_bounds():
    t = Terrain('stairs', N=10)
    points = torch.tensor([[[3., .7]], [[3., .7]]])
    z, valid = geometry.query_local(points, t, torch.tensor([.8, 2.]))
    assert z.tolist() == [[0.], [2.]] and valid.all()
    model = SimpleNamespace(geom_size=torch.ones(3, 4, 3), geom_rbound=torch.ones(3, 4),
                            geom_aabb=torch.ones(3, 4, 2, 3))
    geometry.update_box_width(model, torch.tensor([0, 2]), 1, torch.tensor([.8, 2.137]))
    assert model.geom_size[:, 1, 1].tolist() == pytest.approx([.4, 1., 1.0685])
    assert torch.equal(model.geom_size[[0, 2], 1], model.geom_aabb[[0, 2], 1, 1])
    assert torch.allclose(model.geom_rbound[[0, 2], 1], model.geom_size[[0, 2], 1].norm(dim=-1))
    assert model.geom_rbound[1, 1] == 1


def test_heightmap_partial_reset_uses_world_ids_and_same_refresh_timing():
    calls = []
    width = torch.tensor([.8, 2., 1.2])
    t = Terrain('stairs', N=10)
    def query(points, tiles, env_ids):
        calls.append(env_ids.tolist())
        return geometry.query_local(points, t, width[env_ids])
    cache = EnvironmentHeightMap(3, 'cpu', query)
    pos = torch.tensor([[3., 0., 2.4]] * 3)
    yaw, tiles = torch.zeros(3), torch.zeros(3, dtype=torch.long)
    cache.reset(pos, yaw, tiles)
    assert calls == [[0, 1, 2]]
    first = cache.map.clone()
    cache.reset(pos, yaw, tiles, torch.tensor([1]))
    assert calls[-1] == [1]
    assert torch.equal(first, cache.map)
    for _ in range(4):
        cache.update(pos, yaw, tiles)
    assert len(calls) == 2
    cache.update(pos, yaw, tiles)
    assert calls[-1] == [0, 1, 2]
    fixed = HeightMap(3, 'cpu', lambda p, ids: geometry.query_local(p, t, width))
    fixed.reset(pos, yaw, tiles)
    assert torch.equal(cache.map, fixed.map)
    assert not torch.equal(cache.map[0, 0], cache.map[1, 0])


def test_contact_substep_duration_gate_clipping_and_single_dt():
    force = torch.zeros(3, 5, 3)
    force[0, 0, 0] = 10.  # Strict > 10 N threshold.
    force[1, 0, 0] = 11.
    force[2, :, 0] = 20.
    duration = torch.full((3, 5), .05)
    assert contact_severity(force, duration).tolist() == [0., 1.5, 4.]
    env = S1StairsEnv.__new__(S1StairsEnv)
    env.device = torch.device('cpu')
    env._contact_sum = torch.tensor([6., 6., 16.])
    frame = {'nonfoot_contact_density': env._contact_sum / 4 * torch.tensor([True, False, True])}
    reward, terms = env._augment_reward(frame, torch.tensor([1., 2., 3.]), {'raw': {}, 'weighted': {}})
    assert reward.tolist() == pytest.approx([.97, 2., 2.92])
    assert terms['weighted']['nonfoot_contact'].tolist() == pytest.approx([-.03, 0., -.08])
    env._contact_peak = torch.ones(3, 5)
    env._duration_peak = torch.ones(3, 5)
    env._start_control_step()
    assert env._contact_sum.count_nonzero() == 0
    assert env._contact_peak.count_nonzero() == 0


@pytest.mark.skipif(os.getenv('A2_S1_GPU_TEST') != '1', reason='explicit real GPU integration run')
def test_gpu_continuous_width_collision_map_render_and_reset():
    from src.tasks.velocity.v10.cases import suite
    rows = [c for c in suite('D2', 'A', 1) if c['task'] == 'S_ROUTE' and c['stairs'] == 10 and c['speed'] == .3][:2]
    rows[0]['width'], rows[1]['width'] = .92341, 2.19773
    env = S1StairsEnv(2, cases=rows, device='cuda:0', auto_reset=False)
    try:
        tid = int(env.tile_ids[0]); gid = env.platform_geom[tid]
        assert int(env.tile_ids[1]) == tid
        assert env.sim.model.geom_size[:, gid, 1].tolist() == pytest.approx([.92341 / 2, 2.19773 / 2])
        assert torch.allclose(env.sim.model.geom_aabb[:, gid, 1], env.sim.model.geom_size[:, gid])
        local = torch.tensor([[[3., .7]], [[3., .7]]], device=env.device)
        points = local + env.origins[env.tile_ids, None, :2]
        z, valid = env.query_surface(points, env.tile_ids)
        assert z.tolist() == [[0.], [2.]] and valid.all()
        model = env.model_for_render(1)
        assert model.geom_size[gid, 1] == pytest.approx(2.19773 / 2)
        assert env.sim.mj_model.geom_size[gid, 1] == pytest.approx(.4)
        assert model.geom_aabb.reshape(model.ngeom, 2, 3)[gid, 1, 1] == pytest.approx(2.19773 / 2)
        obs, reward, done, info = env.step(torch.zeros(2, 12, device=env.device))
        assert all(torch.isfinite(v).all() for v in obs.values())
        assert 's1_contact_penalty' in info['frame']
        before = env.sim.model.geom_size[:, gid].clone()
        env._reset_ids(torch.tensor([0], device=env.device))
        assert torch.equal(before, env.sim.model.geom_size[:, gid])
        assert torch.isfinite(reward).all()
        # Drop both robots at the same point outside the narrow platform but
        # over the wide platform, verifying Warp collision uses world widths.
        ids = torch.arange(2, device=env.device)
        root = env.robot.data.default_root_state.clone()
        root[:, :3] = env.origins[env.tile_ids] + torch.tensor([3., .8, 2.4], device=env.device)
        root[:, 3:] = 0
        root[:, 3] = 1
        env.robot.write_root_state_to_sim(root, ids)
        joint = env.robot.data.default_joint_pos.clone()
        env.robot.write_joint_state_to_sim(joint, torch.zeros_like(joint), env_ids=ids)
        env.scene.write_data_to_sim(); env.sim.forward(); env.sim.sense()
        peak = torch.zeros(2, device=env.device)
        for _ in range(30):
            env.step(torch.zeros(2, 12, device=env.device))
            peak = torch.maximum(peak, env.contacts.top_forces[:, :, gid].sum(-1))
        assert peak[0] == 0
        assert peak[1] > 5
    finally:
        env.close()
