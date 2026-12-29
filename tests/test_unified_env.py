"""CPU checks with real 500 Hz MuJoCo worlds and asynchronous resets."""
from contextlib import closing

import pytest
import torch

from src.tasks.unified.env import FLAT_SKILLS, make_env, native_teacher_obs
from src.tasks.velocity.p3.course import probe_draws, sample


def _check_obs(obs, n):
    assert obs['proprio'].shape == (n, 45)
    assert obs['history'].shape == (n, 5, 45)
    assert obs['heightmap'].shape == obs['student_map'].shape == (n, 3, 40, 30)
    assert all(torch.isfinite(v).all() for v in obs.values())
    torch.testing.assert_close(obs['history'][:, -1], obs['proprio'])


def _check_pair(native, student):
    torch.testing.assert_close(native.sample_position, student.sample_position)
    torch.testing.assert_close(native.sample_yaw, student.sample_yaw)
    torch.testing.assert_close(native.steps, student.steps)
    torch.testing.assert_close(native.grid[[0, -1], 0, 0], torch.tensor([-.775, 1.175]))
    torch.testing.assert_close(student.grid[[0, -1], 0, 0], torch.tensor([-.975, .975]))
    torch.testing.assert_close(native.sample_points_world[:, :-4], student.sample_points_world[:, 4:])


def test_flat_seven_groups_preserve_original_probe_and_reset_slots():
    assert FLAT_SKILLS == ('forward', 'reverse', 'strafe', 'diagonal', 'spin', 'turn', 'stop')
    with closing(make_env('flat', 14, 92461, 'cpu', evaluation=True)) as env:
        assert (env.physics_hz, env.cfg.decimation, env.flat_steps) == (500, 10, 250)
        obs = env.reset()
        _check_obs(obs, 14)
        _check_pair(env.map_cache, env.student_map)
        expected = sample(env.stage, probe_draws(env.stage, 10, 'cpu'))[2]
        old_cmd = env.command.view(2, 7, 3)[:, 1:6].reshape(10, 3)
        torch.testing.assert_close(old_cmd, expected)
        assert torch.equal(env.command[::7], torch.tensor([[.25, 0., 0.]]).expand(2, 3))
        assert not env.command[6::7].any()
        assert torch.equal(obs['route_error'], torch.tensor([[0., 0., 1.]]).expand(14, 3))
        assert torch.equal(obs['history'][:, :, 6:9], env.command[:, None].expand(-1, 5, -1))
        before = env.command.clone()
        # Force two partial expirations, using the actual P3 terminal report.
        ids = torch.tensor([2, 12])
        env.deadline[ids] = 1
        obs, _, done, report = env.step(torch.zeros(14, 12))
        _check_obs(obs, 14)
        assert torch.equal(done.nonzero().flatten(), ids)
        assert torch.equal(report['ids'], ids)
        assert torch.equal(report['skill'], ids % 7)
        for key in ('success', 'physical', 'rmse', 'yaw_rmse', 'duration', 'drift'):
            assert report[key].shape == (2,)
        torch.testing.assert_close(env.command, before)
        _check_pair(env.map_cache, env.student_map)
        assert (env.student_map.steps == (~done).long()).all()


def test_training_transition_written_before_history_update():
    with closing(make_env('flat', 7, 11, 'cpu', evaluation=False)) as env:
        env.transition[:] = False
        env.transition[1] = True
        original = env.command.clone()
        env.age[1] = 99
        obs, _, _, _ = env.step(torch.zeros(7, 12))
        _check_obs(obs, 7)
        torch.testing.assert_close(obs['history'][:, -2, 6:9], original)
        assert not env.command[1].any()
        env.age[1] = 149
        obs, _, _, _ = env.step(torch.zeros(7, 12))
        _check_obs(obs, 7)
        original[1] *= -1
        torch.testing.assert_close(env.command, original)


def test_ascent_pairs_full_approach_constant_command_and_clock():
    with closing(make_env('up15', 4, 93518, 'cpu', evaluation=True)) as env:
        assert (env.physics_hz, env.cfg.decimation, env.route.levels) == (500, 10, 20)
        obs = env.reset_pairs()
        _check_obs(obs, 4)
        for value in (*obs.values(), env.sim.data.qpos, env.sim.data.qvel):
            assert torch.equal(value[:2], value[2:])
        assert (env.robot.data.root_link_pos_w[:, 0] == -3.).all()
        assert obs['route_error'][:, :2].abs().sum() > 0
        assert env.route.rise == .15
        original = obs['history'].clone()
        target = torch.tensor([.25, 0., 0.]).expand(4, 5, 3)
        for step in range(6):
            _check_obs(obs, 4)
            _check_pair(env.legacy_map, env.map_cache)
            torch.testing.assert_close(obs['history'][:, :, 6:9], target)
            assert (env.map_cache.steps == step % 5).all()
            obs, _, _, report = env.step(torch.zeros(4, 12))
            assert report['frame'].shape == (4, 31)
            assert report['reached'].shape == report['failed'].shape == (4,)
        torch.testing.assert_close(env.reset_pairs()['history'], original)
        for value in env.reset_pairs(copies=4).values():
            assert torch.equal(value, value[0].expand_as(value))
        with pytest.raises(ValueError, match='equal evaluation groups'):
            env.reset_pairs(copies=3)


def test_ascent_training_has_both_start_ranges_and_native_grids():
    with closing(make_env('up20', 7, 42, 'cpu', evaluation=False)) as env:
        obs = env.reset()
        x = env.robot.data.root_link_pos_w[:, 0]
        near, full = (x >= -1) & (x <= -.5), x == -3.
        assert near.any() and full.any() and (near | full).all()
        _check_obs(obs, 7)
        _check_pair(env.legacy_map, env.map_cache)
        torch.testing.assert_close(env.map_cache.sample_position, env.robot.data.root_link_pos_w)
        assert not torch.equal(obs['heightmap'][near], obs['student_map'][near])
        assert env.route.rise == .20
        target = torch.tensor([.25, 0., 0.]).expand(7, 5, 3)
        torch.testing.assert_close(obs['history'][:, :, 6:9], target)
        with pytest.raises(ValueError, match='equal evaluation groups'):
            env.reset_pairs()


@pytest.mark.parametrize('task', ['down15', 'down20'])
def test_full_descent_zero_steering_and_symmetric_samples(task):
    with closing(make_env(task, 4, 42, 'cpu', evaluation=True)) as env:
        obs = env.reset()
        assert env.transfer is None and env.action_limit is None
        assert (env.robot.data.root_link_pos_w[:, 0] == 7).all()
        assert env.route.direction == -1 and env.route.levels == 20
        assert env.route.rise == int(task[4:])/100
        assert env.cfg.decimation == 10
        torch.testing.assert_close(env.map_cache.grid[[0, -1], 0, 0], torch.tensor([-.975, .975]))
        obs, _, done, report = env.step(torch.zeros(4, 12))
        assert not done.any() and report['frame'].shape == (4, 31)
        cmd = torch.tensor([-.25, 0., 0.]).expand(4, 5, 3)
        torch.testing.assert_close(obs['history'][:, :, 6:9], cmd)
        torch.testing.assert_close(obs['student_map'], obs['heightmap'])
    with pytest.raises(ValueError, match='unsupported'):
        make_env('down8', 2, 42, 'cpu', evaluation=False)


def test_teacher_floor_uses_sample_frame_and_keeps_real_student_map():
    with closing(make_env('up15', 2, 42, 'cpu', evaluation=True)) as env:
        start = env.reset()
        obs, _, _, _ = env.step(torch.zeros(2, 12))
        assert torch.equal(obs['sample_z'], start['sample_z'])
        assert not torch.equal(obs['sample_z'], env.robot.data.root_link_pos_w[:, 2])
        before = {k: v.clone() for k, v in obs.items()}
        adapted = native_teacher_obs(obs)
        for key in obs:
            assert torch.equal(obs[key], before[key])
            if key != 'heightmap':
                assert torch.equal(adapted[key], before[key])
        native = obs['heightmap']
        mapped = adapted['heightmap']
        inside = native[:, 1].bool()
        assert inside.any() and (~inside).any()
        assert (mapped[:, 1] == 1).all()
        assert torch.equal(mapped[:, 0][inside], native[:, 0][inside])
        expected = (-obs['sample_z'] / 1.5)[:, None, None].expand_as(inside)
        torch.testing.assert_close(mapped[:, 0][~inside], expected[~inside])
        torch.testing.assert_close(mapped[:, 2], torch.full_like(mapped[:, 2], .04))


@pytest.mark.parametrize('task', ['flat', 'up20'])
def test_command_override_and_shared_native_action(task):
    speed = .30 if task == 'up20' else .25
    with closing(make_env(task, 4, 42, 'cpu', evaluation=True, speed=speed)) as env:
        obs = env.reset_pairs(copies=4) if task == 'up20' else env.reset()
        command = obs['proprio'][:, 6:9].clone()
        if task == 'up20':
            assert env.route.speed == .30
            assert torch.equal(command, torch.tensor([[.30, 0., 0.]]).expand(4, 3))
        action = torch.tensor([[-4., 0., 4.] * 4]).expand(4, -1)
        obs, _, done, _ = env.step(action)
        assert not done.any()
        torch.testing.assert_close(obs['history'][:, :, 6:9], command[:, None].expand(-1, 5, -1))
        torch.testing.assert_close(obs['proprio'][:, -12:], action)
        torch.testing.assert_close(obs['history'][:, -1, -12:], action)
        with pytest.raises((FloatingPointError, ValueError)):
            env.step(torch.full_like(action, torch.inf))


def test_demonstration_speed_validation():
    for task, speed in [('flat', .30), ('up15', .26)]:
        with pytest.raises(ValueError, match='speed'):
            make_env(task, 1, 42, 'cpu', evaluation=True, speed=speed)
