"""Regression probes for v9 shape, direction, timing and checkpoint compatibility."""
import pytest
import torch

from src.tasks.velocity.watch_your_step.model import Policy
from src.tasks.velocity.watch_your_step.common.components import CriticNormalizer
from src.tasks.velocity.watch_your_step.rewards import DT, GaitHistory, compute_reward


@pytest.fixture
def frame():
    n = 2
    yes = torch.ones(n, dtype=torch.bool)
    no = ~yes
    zero = torch.zeros(n)
    joints = torch.zeros(n, 12)
    feet = torch.ones(n, 4, dtype=torch.bool)
    command = torch.tensor([[.5, 0., 0.], [-.5, 0., 0.]])
    return dict(
        command=command, request=command.clone(), v_body=command.clone(), delta_world=command * DT,
        direction_xy=command[:, :2].sign(), body_velocity=command, yaw_rate=zero, yaw=zero,
        body_angular_velocity=torch.zeros(n, 3), local_y=zero, pitch_deg=zero, roll_deg=zero,
        root_quat=torch.tensor([[1., 0., 0., 0.]]*n), clearance=zero+.36,
        relative_attitude_deg=torch.zeros(n, 2), surface_normal=torch.tensor([[0., 0., 1.]]*n),
        plane_offset=torch.tensor([[0., 0., .36]]*n), foot_velocity=torch.zeros(n, 4, 3),
        foot_site_z=torch.full((n, 4), .032), foot_surface_height=torch.zeros(n, 4),
        foot_surface_valid=feet, foot_tangent_speed=torch.zeros(n, 4), physical_failure=no,
        undesired_contact=no, success=no, on_rough=yes, contact_raw=feet,
        reward_contact=feet.clone(), safe_support=feet.clone(), q=joints, q0=joints, torque=joints,
        qdot=joints, previous_qdot=joints, action=joints, previous_action=joints,
        hold_phase=no, hold_drift_m=zero, stable=no, route_enabled=no, cruise=yes,
        hold_established=no, hold_established_now=no, restart_phase=no, decel_phase=no,
        descent_band_reward=zero,
    )


def test_recovering_support_still_matters_on_tilted_rough(frame):
    frame['hold_phase'] = ~frame['hold_phase']
    frame['command'].zero_()
    frame['v_body'].zero_()
    frame['relative_attitude_deg'][:, 0] = 10.
    frame['safe_support'][1, 2] = False
    weighted = compute_reward(frame)[1]['weighted']
    assert (weighted['hold_support'][0] - weighted['hold_support'][1]) / DT >= .05
    assert (weighted['hold_pose'] < .07 * DT).all()
    assert not weighted['stand'].any()
    frame['on_rough'] = ~frame['on_rough']
    frame['clearance'].fill_(.28)
    flat = compute_reward(frame)[1]['weighted']
    assert (flat['hold_support'] < .02 * DT).all()


def test_braking_matches_ramp_and_hold_bonus_is_an_event(frame):
    frame.update(cruise=torch.zeros(2, dtype=torch.bool), decel_phase=torch.ones(2, dtype=torch.bool))
    frame['request'].zero_()
    frame['v_body'][1] *= 1.4
    weighted = compute_reward(frame)[1]['weighted']
    assert weighted['brake_tracking'][0] > weighted['brake_tracking'][1] > 0
    assert not weighted['hold_continuity'].any()
    frame['command'].zero_()
    frame['v_body'].zero_()
    frame.update(decel_phase=~frame['decel_phase'], hold_phase=~frame['hold_phase'],
                 stable=~frame['stable'], hold_established=~frame['hold_established'],
                 hold_established_now=~frame['hold_established_now'])
    frame['hold_drift_m'] = torch.tensor([0., .15])
    weighted = compute_reward(frame)[1]['weighted']
    assert not weighted['brake_tracking'].any()
    assert (weighted['establish'] > 0).all()
    assert weighted['hold_continuity'][0] > weighted['hold_continuity'][1]
    frame['hold_established_now'].zero_()
    weighted = compute_reward(frame)[1]['weighted']
    assert not weighted['establish'].any()
    assert weighted['hold_continuity'][0] > 0


def test_restart_requires_signed_supported_motion_and_expires(frame):
    history = GaitHistory(2, 'cpu')
    frame['restart_phase'] = ~frame['restart_phase']
    frame['delta_world'][0] *= -1
    for _ in range(50):
        restart = compute_reward(frame, history)[1]['weighted']['restart_tracking']
        assert restart[0] == 0 and restart[1] > 0
    assert not compute_reward(frame, history)[1]['weighted']['restart_tracking'].any()
    history.reset(torch.tensor([1]))
    assert compute_reward(frame, history)[1]['weighted']['restart_tracking'][1] > 0
    frame['reward_contact'].zero_()
    assert not compute_reward(frame, history)[1]['weighted']['restart_tracking'].any()


def test_route_world_axis_and_one_off_band_credit(frame):
    frame.update(route_enabled=torch.tensor([True, False]), local_y=torch.full((2,), .10),
                 yaw=torch.full((2,), .2), descent_band_reward=torch.full((2,), .5))
    frame['direction_xy'][:] = torch.tensor([0., 1.])
    weighted = compute_reward(frame)[1]['weighted']
    assert weighted['route_alignment'][0] < 0 == weighted['route_alignment'][1]
    assert weighted['progress'][0] > 0 == weighted['progress'][1]
    assert weighted['descent_band'][0] > 0 == weighted['descent_band'][1]
    frame['descent_band_reward'].zero_()
    assert not compute_reward(frame)[1]['weighted']['descent_band'].any()
    frame.update(descent_band_reward=torch.ones(2), hold_established_now=~frame['hold_established_now'],
                 physical_failure=~frame['physical_failure'])
    weighted = compute_reward(frame)[1]['weighted']
    assert not weighted['descent_band'].any() and not weighted['establish'].any()


def test_critic_preserves_legacy_inputs_except_clipped_longitudinal_velocity():
    legacy = CriticNormalizer()
    legacy.mean[6], legacy.var[6] = .5094, .13546 ** 2
    legacy.mean[45], legacy.var[45] = .51, .14 ** 2
    normalizer = Policy().critic_normalizer
    normalizer.load_state_dict(legacy.state_dict(), strict=True)
    x = torch.zeros(3, 80)
    x[:, 6] = torch.tensor([-.5, -.3, .6])
    x[:, 45] = torch.tensor([-.65, -.4, .6])
    x[:, 46] = 20.
    x[:, 48:52] = 1.
    old, new = legacy(x), normalizer(x)
    assert old[0, 6] == old[1, 6] == -5
    for i in (6, 45):
        assert -6 <= new[0, i] < new[1, i] < -5
    unchanged = torch.ones_like(old, dtype=torch.bool)
    unchanged[:2, [6, 45]] = False
    torch.testing.assert_close(old[unchanged], new[unchanged], rtol=0, atol=0)
    hist = x[:, None, :45].expand(-1, 5, -1)
    torch.testing.assert_close(normalizer(hist), new[:, None, :45].expand_as(hist))
