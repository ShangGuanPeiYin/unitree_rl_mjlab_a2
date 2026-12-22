"""Shared signed tracking, physical regularization, and endpoint rewards."""
import math
import torch

DT = .02
REWARD_VERSION = 'wys-core-v11'
WEIGHTS = dict(tracking_x=1., tracking_y=.5, tracking_yaw=.5,
               progress=1., shortfall=-1., sustained_error=-.35,
               stand=1., hold_pose=1., hold_support=.6, hold_linear=.5,
               hold_angular=.4, hold_feet=.5, hold_joints=.5, drift=-.5,
               ground_tilt=-1., brake_tracking=.30, restart_tracking=.35,
               route_alignment=-.25, vertical_velocity=-.5, roll_pitch_velocity=-.05,
               torque=-1e-5, joint_acceleration=-2.5e-8, action_rate=-.01,
               slip=-.1, undesired_contact=-1., joint_deviation=-1.)
CONFIG = dict(version=REWARD_VERSION, weights=WEIGHTS,
              tracking_scales=(.07,.15), error_tau=.4, error_knee=.10,
              hold_omega=.25, hold_tangent=.075,
              rough_support_floor=.35, rough_still_floor=.15,
              stage_tracking_sigma=.10, restart_steps=50,
              establish=.35, descent_band=1.5,
              route_lateral_scale=.10, route_yaw_scale=math.radians(10.),
              dt=DT, sigma_min=.05,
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


class RewardHistory:
    def __init__(self, n, device):
        self.restart_age = torch.zeros(n, dtype=torch.long, device=device)
        self.error2 = torch.zeros(n, device=device)

    def reset(self, ids):
        self.restart_age[ids] = 0
        self.error2[ids] = 0.


def huber_square(x):
    """Quadratic through one unit, then linear with matching slope."""
    x = x.abs()
    return torch.where(x <= 1., x.square(), 2.*x - 1.)


def stage_terms(frame, history, ratio, supported):
    """Rate rewards for segments, with a finite acceleration window on restart."""
    valid = ~frame['physical_failure']
    restarting = valid & frame.get('restart_phase', False)
    history.restart_age = (history.restart_age + 1) * restarting
    launch = restarting & (history.restart_age <= CONFIG['restart_steps'])
    # Follow the commanded ramp, so prematurely stopping during DECEL cannot
    # earn full credit. Likewise, restarting needs actual signed displacement.
    error = frame['v_body'][:, :2] - frame['command'][:, :2]
    tracking = torch.exp(-error.square().sum(-1) / CONFIG['stage_tracking_sigma']**2)
    tracking = tracking * supported * valid
    # Route coordinates are absolute. Unguided ground travel may freely turn.
    zero = torch.zeros_like(ratio)
    lateral = frame.get('local_y', zero) / CONFIG['route_lateral_scale']
    heading = frame.get('yaw', zero) / CONFIG['route_yaw_scale']
    alignment = (huber_square(lateral) + huber_square(heading)).clamp_max(4.)
    return dict(brake_tracking=tracking * frame.get('decel_phase', False),
                restart_tracking=tracking * launch * ratio.clamp(0., 1.),
                route_alignment=alignment * frame['route_enabled'])


def compute_reward(frame, history=None):
    command = frame['command']
    speed = command[:, 0]
    velocity = frame['v_body']  # World velocity rotated by the action-time yaw.
    sigma = (CONFIG['sigma_fraction'] * speed.abs()).clamp_min(CONFIG['sigma_min'])
    moving = speed.abs() >= CONFIG['moving_threshold']
    displacement = (frame['delta_world'][:, :2] * frame['direction_xy']).sum(-1)
    displacement = torch.where(frame['route_enabled'],
                               frame['delta_world'][:, 0] * speed.sign(), displacement)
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
    # On rough ground keep an incentive to plant the missing foot even when
    # the changing support plane temporarily reduces the posture reward.
    recovery = (1. - pose_gate) * (rough & holding)
    support_gate = hold_pose + CONFIG['rough_support_floor'] * recovery
    still_gate = hold_pose + CONFIG['rough_still_floor'] * recovery
    failure = frame['physical_failure']
    omega = frame['body_angular_velocity']
    if history is None:
        history = RewardHistory(len(speed), speed.device)
    active = (frame['cruise'] & ~holding & moving & (frame['request'][:, 0] != 0))
    error2 = (velocity[:, :2] - command[:, :2]).square().sum(-1)
    history.error2.lerp_(error2, 1.-math.exp(-DT/CONFIG['error_tau'])).mul_(active)
    sustained = huber_square(history.error2.clamp_min(0.).sqrt()/CONFIG['error_knee'])
    dx=velocity[:,0]-speed
    narrow,wide=CONFIG['tracking_scales']
    tracking=.65*torch.exp(-(dx/narrow).square())+.35*torch.exp(-(dx/wide).square())
    raw = dict(
        sustained_error=sustained,
        tracking_x=torch.where(active & ~frame['route_enabled'],tracking,torch.exp(-(dx/sigma).square())),
        tracking_y=torch.exp(-((velocity[:, 1]-command[:, 1])/CONFIG['lateral_sigma']).square()),
        tracking_yaw=torch.exp(-((frame['yaw_rate']-command[:, 2])/CONFIG['yaw_sigma']).square()),
        progress=ratio.clamp(-1, 1) * moving * support * ~failure,
        shortfall=(CONFIG['min_progress']-ratio).clamp(0, 1) * moving,
        stand=(holding & frame['stable']).float(),
        ground_tilt=ground_tilt(frame, attitude, holding),
        hold_pose=hold_pose,
        hold_support=frame['safe_support'].float().mean(-1) * support_gate,
        hold_linear=torch.exp(-velocity.square().sum(-1)/.10**2) * still_gate,
        hold_angular=torch.exp(-omega.square().sum(-1)/CONFIG['hold_omega']**2) * still_gate,
        hold_feet=torch.exp(-(frame['foot_tangent_speed']/CONFIG['hold_tangent']).square()).mean(-1) * still_gate,
        hold_joints=torch.exp(-(frame['qdot']/1.5).square()).mean(-1) * still_gate,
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
    raw.update(stage_terms(frame, history, ratio, support))
    weighted = {key:value*WEIGHTS[key]*DT for key,value in raw.items()}
    # One-shot events use absolute amounts. TaskState only emits newly
    # crossed descent bands, normalized to at most one per flight.
    first = holding & frame.get('hold_established_now', False) & ~failure
    weighted['establish'] = CONFIG['establish'] * first.float()
    band = frame.get('descent_band_reward', 0.) * (frame['route_enabled'] & ~failure)
    weighted['descent_band'] = CONFIG['descent_band'] * band
    weighted['failure'] = CONFIG['failure'] * failure.float()
    weighted['completion'] = CONFIG['completion'] * (frame['success'] & ~failure).float()
    # A temporary recovery pose must not earn motion/hold credit or regularization.
    if 'nonfinite_env' in frame:
        for key, value in weighted.items():
            if key != 'failure':
                value.masked_fill_(frame['nonfinite_env'], 0.)
    return torch.stack(list(weighted.values())).sum(0), dict(raw=raw, weighted=weighted)
