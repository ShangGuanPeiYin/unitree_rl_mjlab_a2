"""Causal map/frame/contact tests independent of GPU physics."""
import math

import pytest
import torch

from src.tasks.velocity.multiskill.map import (PerceptionMap, fk_in_yaw, grid,
    heuristic_footholds, local_perception_for, sample_cells, sample_patch)
from src.tasks.velocity.multiskill.contacts import TouchdownEvents, touchdown_contacts
from src.tasks.velocity.multiskill.env import EnvironmentHeightMap


def case(seed=1, **overrides):
    settings = dict(delay_control_steps=0, xy_drift=[0., 0.], z_drift=0., dropout=0., map_seed=seed)
    settings.update(overrides)
    return dict(case_sha256=f'{seed:064x}', perception=settings)


def source(points, tile_ids, env_ids=None):
    return 3.+.1*points[..., 0]+.2*points[..., 1], torch.ones(points.shape[:-1], dtype=torch.bool)


def setup_map(rows=None, position=None, yaw=None):
    rows = rows or [case()]
    n = len(rows)
    position = torch.zeros(n, 3) if position is None else position
    yaw = torch.zeros(n) if yaw is None else yaw
    ids = torch.arange(n)
    cache = PerceptionMap(n, 'cpu', source)
    cache.reset(ids, rows, [1]*n, position, yaw, ids, 0)
    return cache, position, yaw, ids


def test_pressure_dev_final_have_distinct_real_dropout_masks_and_common_arm_replay():
    from src.tasks.velocity.multiskill.experiments import build_manifest
    rows = []
    for split in ('dev', 'final'):
        rows.append(next(c for c in build_manifest('pressure', split=split)
                         if c['perception']['dropout'] > 0))
    assert rows[0]['perception']['map_seed'] != rows[1]['perception']['map_seed']
    cache, position, yaw, ids = setup_map(rows)
    replay, _, _, _ = setup_map(rows)
    previous = None
    for step in (0, 5, 10):
        if step:
            cache.update(position, yaw, ids, step)
            replay.update(position, yaw, ids, step)
        masks = cache.published.valid
        assert not torch.equal(masks[0], masks[1])
        assert torch.equal(masks, replay.published.valid)
        assert bool(masks.any()) and bool((~masks).any())
        if previous is not None:
            assert not torch.equal(masks, previous)
        previous = masks.clone()


def test_clean_crop_is_bitwise_legacy_observation_including_age_and_partial_reset():
    pos = torch.tensor([[.3, -.2, 2.4], [2., 1., .4]])
    yaw = torch.tensor([.7, -.4])
    cache, _, _, ids = setup_map([case(1), case(2)], pos, yaw)
    old = EnvironmentHeightMap(2, 'cpu', source)
    old.reset(pos, yaw, ids)
    assert torch.equal(cache.clean_observation(True), old.map)
    for step in range(1, 10):
        pos = pos+torch.tensor([.01, -.005, .001])
        yaw += .02
        cache.update(pos, yaw, ids, step)
        old.update(pos, yaw, ids)
        assert torch.equal(cache.clean_observation(True), old.map)
        if step == 3:
            cache.reset(torch.tensor([1]), [case(10)], [2], pos, yaw, ids, step)
            old.reset(pos, yaw, ids, torch.tensor([1]))
            assert torch.equal(cache.clean_observation(True), old.map)


def test_delayed_queue_holds_sample_pose_age_and_clears_previous_episode():
    row = case(); row['perception']['delay_control_steps'] = 10
    cache, pos, yaw, ids = setup_map([row])
    assert not cache.published.valid.any()
    for step in range(1, 10):
        cache.update(pos+.01*step, yaw, ids, step)
        assert not cache.published.valid.any()
    cache.update(pos+.1, yaw, ids, 10)
    assert cache.published.sample_step.item() == 0
    assert torch.equal(cache.published.position, pos)
    values, _ = sample_cells(cache.snapshot(), pos, yaw, torch.tensor([[[0., 0.]]]))
    assert values[0, 0, 2].item() == pytest.approx(.4)
    cache.reset(ids, [row], [2], pos+1., yaw, ids, 10)
    assert not cache.published.valid.any()
    for step in range(11, 20):
        cache.update(pos+1., yaw, ids, step)
        assert not cache.published.valid.any()
    cache.update(pos+1., yaw, ids, 20)
    assert cache.published.episode_id.item() == 2
    assert cache.published.sample_step.item() == 10


def test_each_rotated_patch_cell_uses_current_yaw_to_old_sample_frame():
    cache, pos, yaw, _ = setup_map()
    frame = cache.snapshot()
    # Deliberately non-planar cell values make a centre-only transform fail.
    frame['height'] = torch.arange(48*30).reshape(1, 48, 30).float()/2000
    now = torch.tensor([[.113, -.037, .20]])
    angle = torch.tensor([math.pi/2])
    anchor = torch.tensor([[[.2, .1]]])
    patch, inside = sample_patch(frame, now, angle, anchor, 5)
    assert inside.all()
    for i in range(5):
        for j in range(5):
            dx, dy = .2+(i-2)*.05, .1+(j-2)*.05
            wx, wy = .113-dy, -.037+dx
            col, row = round((wx+1.175)/.05), round((wy+.725)/.05)
            expected = ((frame['height'][0, col, row]-.20)/1.5).clamp(-1, 1)
            assert patch[0, 0, 0, i, j] == pytest.approx(float(expected), abs=1e-7)


def test_raw_height_not_preclipped_and_oob_never_copies_boundary():
    cache, pos, yaw, _ = setup_map()
    frame = cache.snapshot()
    frame['height'].fill_(10.)
    now = pos.clone(); now[:, 2] = 9.5
    points = torch.tensor([[[0., 0.], [10., 0.]]])
    values, inside = sample_cells(frame, now, yaw, points)
    assert values[0, 0, 0] == pytest.approx(1/3)
    assert values[0, 1].tolist() == [0., 0., 1.]
    assert inside.tolist() == [[True, False]]


def test_fk_uses_roll_pitch_before_yaw_projection_and_heuristic_yaw_term():
    # Rz(90) Ry(30): a foot beneath the body moves in yaw-local x after tilt.
    a, b = math.pi/2, math.pi/6
    q = torch.tensor([[math.cos(a/2)*math.cos(b/2), -math.sin(a/2)*math.sin(b/2),
                       math.cos(a/2)*math.sin(b/2), math.sin(a/2)*math.cos(b/2)]])
    feet = torch.tensor([[[.2, .1, -.4]]*4])
    actual = fk_in_yaw(feet, q, torch.tensor([a]))
    assert torch.allclose(actual[0, 0], torch.tensor([.2*math.cos(b)-.4*math.sin(b), .1]), atol=1e-7)
    future, score = heuristic_footholds(actual, torch.tensor([[0., 0., .5]]))
    assert torch.allclose(future-actual, .125*torch.stack((-actual[..., 1], actual[..., 0]), -1))
    assert score.all()
    assert not heuristic_footholds(actual, torch.zeros(1, 3))[1].any()


def test_dropout_is_frozen_between_refreshes_and_independent_of_batch_order():
    a, b = case(23), case(79)
    a['perception']['dropout'] = b['perception']['dropout'] = .2
    cache, pos, yaw, ids = setup_map([a, b])
    initial = cache.published.valid.clone()
    assert not initial.all() and initial.any()
    for step in range(1, 5):
        cache.update(pos, yaw, ids, step)
        assert torch.equal(initial, cache.published.valid)
    reverse, *_ = setup_map([b, a])
    assert torch.equal(initial.flip(0), reverse.published.valid)
    cache.update(pos, yaw, ids, 5)
    assert not torch.equal(initial, cache.published.valid)


def test_snapshot_rebuild_is_pure_and_local_shapes_match_908_contract():
    cache, pos, yaw, _ = setup_map()
    snap = dict(map_frame=cache.snapshot(), base_position=pos, yaw=yaw,
                support_xy=torch.tensor([[[.25,.2],[.25,-.2],[-.25,.2],[-.25,-.2]]]),
                proprio=torch.zeros(1,45), history=torch.zeros(1,5,45))
    before = cache.snapshot()
    first = local_perception_for(snap, arm='heuristic')
    second = local_perception_for(snap, arm='heuristic')
    assert all(torch.equal(first[k], second[k]) for k in first)
    assert all(torch.equal(before[k], cache.snapshot()[k]) for k in before)
    assert first['future_patches'].shape == (1,4,3,7,7)
    assert first['support_patches'].shape == (1,4,3,5,5)
    assert sum(value[0].numel() for value in first.values()) == 908


def test_episode_noise_is_shared_and_refresh_only_and_clean_teacher_stays_clean():
    calls = []
    def capture(points, tiles, env_ids=None):
        calls.append(points.clone())
        return source(points, tiles, env_ids)
    cache = PerceptionMap(1, 'cpu', capture)
    pos, yaw, ids = torch.zeros(1,3), torch.tensor([math.pi/2]), torch.tensor([0])
    row = case(11, xy_drift=[.02,0.], z_drift=.01)
    cache.reset(ids,[row],[1],pos,yaw,ids,0)
    clean = cache.clean_observation().clone()
    assert len(calls) == 2
    assert torch.allclose(calls[1]-calls[0], torch.tensor([0.,.02]).expand_as(calls[0]), atol=1e-7)
    assert torch.allclose(cache.published.height-cache.clean.height, torch.full((1,48,30),.014),atol=5e-7)
    for step in range(1,5):cache.update(pos,yaw,ids,step)
    assert len(calls) == 2
    assert torch.equal(clean[:,0],cache.clean_observation()[:,0])


def test_training_noise_ramp_and_long_delayed_queue_keep_newest_ready_capture():
    cache = PerceptionMap(1,'cpu',source)
    row = dict(case_sha256='a'*64)
    pos, yaw, ids = torch.zeros(1,3),torch.zeros(1),torch.tensor([0])
    cache.reset(ids,[row],[1],pos,yaw,ids,0)
    cache.delay[:] = 10;cache.bias[:] = torch.tensor([.02,-.02,.02]);cache.dropout[:] = .05
    for number, strength in ((250,0.),(251,.02),(275,.5),(300,1.),(500,1.)):
        cache.set_training_round(number)
        assert cache.strength == pytest.approx(strength)
    for step in range(1,81):
        cache.update(pos+torch.tensor([[step*.003,0.,0.]]),yaw,ids,step)
        assert (cache.due>=0).sum() <= 2
        if step >= 15:
            assert cache.published.sample_step.item() == 5*((step-10)//5)
            assert 10 <= step-cache.published.sample_step.item() <= 14
    # Frozen pressure overrides are full strength even before training round251.
    explicit, *_ = setup_map([case(9,delay_control_steps=10)])
    assert explicit.strength == 0. and not explicit.published.valid.any()


def raw_contacts(points, normals, force, geom=None):
    n = len(points)
    return touchdown_contacts(torch.tensor(geom or [[1,0]]*n),torch.zeros(n,dtype=torch.long),
        torch.tensor(points,dtype=torch.float32),torch.tensor(normals,dtype=torch.float32),
        torch.tensor(force,dtype=torch.float32), torch.tensor([0,-1,-1]),
        torch.tensor([-1,3,3]),torch.tensor([3]))


def test_touchdown_raw_edge_contacts_and_deterministic_real_point_not_mean():
    # Edge contact z is intentionally far from any box top and normal.z=.6.
    args = dict(points=[[.1,.2,.3],[.2,.1,.4],[.1,.1,.5]], normals=[[0.,.8,.6]]*3,
                force=[[0.,0.,8.]]*3, geom=[[2,0],[1,0],[1,0]])
    sample = raw_contacts(**args)
    assert sample['load_upward'][0,0] == 24
    assert sample['point'][0,0].tolist() == pytest.approx([.1,.1,.5])
    args = {k:list(reversed(v)) for k,v in args.items()}
    assert torch.equal(sample['point'],raw_contacts(**args)['point'])
    side = raw_contacts([[0.,0.,0.]], [[1.,0.,0.]], [[0.,0.,9.]])
    assert side['total_upward'][0,0] == 9 and side['load_upward'][0,0] == 0


def test_touchdown_first_and_confirmed_time_simultaneous_feet_and_reset():
    detector = TouchdownEvents(1)
    episode = torch.tensor([7])
    zero = dict(total_upward=torch.zeros(1,4),load_upward=torch.zeros(1,4),point=torch.zeros(1,4,3))
    for step in range(1,5):
        assert len(detector.update(zero,step,episode)['world']) == 0
    loaded = dict(total_upward=torch.tensor([[9.,0.,0.,8.]]),
                  load_upward=torch.tensor([[9.,0.,0.,8.]]),point=torch.arange(12).reshape(1,4,3).float())
    assert not detector.update(loaded,5,episode)['world'].numel()
    shifted = dict(loaded,point=loaded['point']+10.)
    event = detector.update(shifted,6,episode)
    assert event['foot'].tolist() == [0,3]
    assert event['first_step'].tolist() == [5,5] and event['confirmed_step'].tolist() == [6,6]
    assert torch.equal(event['position'],loaded['point'][0,[0,3]])
    assert not detector.update(loaded,7,episode)['world'].numel()
    with pytest.raises(RuntimeError,match='once'):
        detector.update(loaded,7,episode)
    detector.reset(torch.tensor([0]))
    assert not detector.update(loaded,8,torch.tensor([8]))['world'].numel()
