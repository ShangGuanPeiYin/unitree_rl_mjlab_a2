"""Shared signed tracking, physical regularization, and endpoint rewards."""
import torch

DT = .02


REWARD_VERSION = 'wys-task-v5'
WEIGHTS = dict(tracking_x=1., tracking_y=.5, tracking_yaw=.5,
               vertical_velocity=-.5, roll_pitch_velocity=-.05, torque=-1e-5,
               joint_acceleration=-2.5e-8, action_rate=-.01, undesired_contact=-1.,
               joint_deviation=-1., stand=1., hold_pose=1., hold_support=.6, hold_linear=.5,
               hold_angular=.4, hold_feet=.5, hold_joints=.5, drift=-.5, progress=1., shortfall=-1., slip=-.1,
               ground_tilt=-1.)
CONFIG = dict(version=REWARD_VERSION, weights=WEIGHTS, dt=DT, sigma_min=.05,
              sigma_fraction=.25, moving_threshold=.05, min_progress=.8,
              lateral_sigma=.10, yaw_sigma=.15, drift_scale=.10, failure=-20., completion=5.,
              tilt_free_deg=2., tilt_scale_deg=8., moving_tilt_fraction=.4, brake_speed=.15)


def ground_tilt(frame, attitude, holding):
    """Penalize both axes before the 10 degree limit, including during braking."""
    excess = (attitude.abs() - CONFIG['tilt_free_deg']).clamp_min(0.)
    cost = (excess / CONFIG['tilt_scale_deg']).square().sum(-1).clamp_max(2.)
    # DECEL requests zero while the velocity command ramps down. A constant
    # slow walk must not receive the stronger stopping penalty.
    braking = (frame['request'] == 0).all(-1)
    ramp = (1. - frame['command'][:, 0].abs()/CONFIG['brake_speed']).clamp_min(0.)
    base = CONFIG['moving_tilt_fraction']
    scale = base + (1. - base) * torch.where(holding, 1., braking*ramp)
    # Route tasks (stairs, chains and platforms) need different trunk angles.
    return cost * scale * ~frame['route_enabled']


def compute_reward(frame):
    command = frame['command']
    speed = command[:, 0]
    velocity = frame['v_body']  # World velocity rotated by the action-time yaw.
    sigma = (CONFIG['sigma_fraction'] * speed.abs()).clamp_min(CONFIG['sigma_min'])
    moving = speed.abs() >= CONFIG['moving_threshold']
    displacement = (frame['delta_world'][:, :2] * frame['direction_xy']).sum(-1)
    ratio = displacement / (DT * speed.abs().clamp_min(CONFIG['moving_threshold']))
    support = frame['reward_contact'].any(-1)
    holding = frame['hold_phase'] & (command == 0).all(-1)
    # Reward clearance above the grading floor and alignment to the support plane.
    rough = frame['on_rough']
    target_h = torch.where(rough, .34, .36)
    height_gate = torch.exp(-((target_h - frame['clearance']).clamp_min(0.) / .04).square())
    attitude = torch.where(rough[:, None], frame['relative_attitude_deg'],
                           torch.stack((frame['roll_deg'], frame['pitch_deg']), -1))
    att_err = attitude.abs().amax(-1)
    att_gate = torch.exp(-(att_err / 6.).square())
    pose_gate = height_gate * att_gate
    hold_pose = pose_gate * holding
    failure = frame['physical_failure']
    omega = frame['body_angular_velocity']
    raw = dict(
        tracking_x=torch.exp(-((velocity[:, 0]-speed)/sigma).square()),
        tracking_y=torch.exp(-((velocity[:, 1]-command[:, 1])/CONFIG['lateral_sigma']).square()),
        tracking_yaw=torch.exp(-((frame['yaw_rate']-command[:, 2])/CONFIG['yaw_sigma']).square()),
        progress=ratio.clamp(-1, 1) * moving * support * ~failure,
        shortfall=(CONFIG['min_progress']-ratio).clamp(0, 1) * moving,
        stand=(holding & frame['stable']).float(),
        ground_tilt=ground_tilt(frame, attitude, holding),
        hold_pose=hold_pose,
        hold_support=frame['safe_support'].float().mean(-1) * hold_pose,
        hold_linear=torch.exp(-velocity.square().sum(-1)/.10**2) * hold_pose,
        hold_angular=torch.exp(-omega.square().sum(-1)/.35**2) * hold_pose,
        hold_feet=torch.exp(-(frame['foot_tangent_speed']/.15).square()).mean(-1) * hold_pose,
        hold_joints=torch.exp(-(frame['qdot']/1.5).square()).mean(-1) * hold_pose,
        drift=torch.log1p(frame['hold_drift_m']/CONFIG['drift_scale']) * holding,
        slip=(frame['foot_tangent_speed'].square()*frame['reward_contact']).sum(-1),
        vertical_velocity=frame['body_velocity'][:,2].square(),
        roll_pitch_velocity=omega[:,:2].square().sum(-1),
        torque=frame['torque'].square().sum(-1),
        joint_acceleration=((frame['qdot']-frame['previous_qdot'])/DT).square().sum(-1),
        action_rate=(frame['action']-frame['previous_action']).clamp(-5,5).square().sum(-1),
        undesired_contact=frame['undesired_contact'].float(),
        joint_deviation=(frame['q'][:,::3]-frame['q0'][:,::3]).abs().sum(-1),
    )
    weighted = {k:v*WEIGHTS[k]*DT for k,v in raw.items()}
    weighted['failure'] = CONFIG['failure'] * failure.float()
    weighted['completion'] = CONFIG['completion'] * (frame['success'] & ~failure).float()
    return torch.stack(list(weighted.values())).sum(0), dict(raw=raw, weighted=weighted)
