"""Shared signed tracking, physical regularization, and endpoint rewards."""
import math
import torch

from .common.physical_utils import AirtimeTracker
from .common.gait import FOOT_RADIUS_M
from .perception import rotate_inverse

DT = .02


REWARD_VERSION = 'wys-task-v10'
FLAT = dict(window=50, warmup=25, peak_free=.015, peak_scale=.03,
            min_peak=.015, span_free=.015, span_scale=.025)
WEIGHTS = dict(peak_skew=-.35, body_span=-.45, missing_lift=-.25,
               tracking_x=1., tracking_y=.5, tracking_yaw=.5,
               vertical_velocity=-.5, roll_pitch_velocity=-.05, torque=-1e-5,
               joint_acceleration=-2.5e-8, action_rate=-.01, undesired_contact=-1.,
               joint_deviation=-1., stand=1., hold_pose=1., hold_support=.6, hold_linear=.5,
               hold_angular=.4, hold_feet=.5, hold_joints=.5, drift=-.5, progress=1., shortfall=-1., slip=-.1,
               ground_tilt=-1., walk_height=-.5, swing_height=-.6, low_swing=-.4,
               diagonal=-.15, support_balance=-.25, airtime=.2, landing_impact=-.3,
               action_second_difference=-.01, sustained_error=-.35,
               uneven_support=-.30, excess_lift=-.35, brake_tracking=.30,
               hold_continuity=.25, restart_tracking=.35, route_alignment=-.25)
WALK_WEIGHTS = dict(progress=.4, joint_deviation=-.55, vertical_velocity=-2., roll_pitch_velocity=-.15,
                    joint_acceleration=-1e-7, action_rate=-.03, slip=-.2)
REVERSE_WEIGHTS = dict(tracking_x=1.35, progress=.85, shortfall=-1.35)
ROUGH_WEIGHTS = dict(vertical_velocity=-.8,roll_pitch_velocity=-.08,action_rate=-.015,
                     joint_acceleration=-5e-8,swing_height=-.3,diagonal=-.05,
                     support_balance=-.10,action_second_difference=-.005,
                     uneven_support=-.12,excess_lift=-.15,sustained_error=-.50)
GAIT = dict(min_speed=.10, height=(.36,.44), rough_height=(.34,.46), height_scale=.05,
            swing=(.015,.055), rough_swing=(.02,.10), high_scale=.04, foot_radius=FOOT_RADIUS_M,
            tangent_start=.10, tangent_full=.45, near_ground=.01, slip_speed=.6,
            support_steps=50, air_time=(.12,.32), air_ramp=.06,
            impact_start=.35, impact_scale=.75, normal_tau=.15,
            duty_tolerance=.15, duty_scale=.35)
CONFIG = dict(flat=FLAT, version=REWARD_VERSION, weights=WEIGHTS, walk_weights=WALK_WEIGHTS, gait=GAIT,
              rough_weights=ROUGH_WEIGHTS, reverse_weights=REVERSE_WEIGHTS,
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


class GaitHistory:
    """Ground gait history and a separate restart clock for all routes."""
    def __init__(self, n, device, flat_rewards=True):
        self.airtime = AirtimeTracker(n, device)
        self.age = torch.zeros(n, dtype=torch.long, device=device)
        self.restart_age = torch.zeros_like(self.age)
        self.normal = torch.zeros(n, 3, device=device)
        self.last_delta = torch.zeros(n, 12, device=device)
        self.last_vz = torch.zeros(n, 4, device=device)
        self.window = torch.zeros(GAIT['support_steps'], n, 4, device=device)
        self.contacts = torch.zeros_like(self.last_vz)
        self.error2 = torch.zeros(n,device=device)
        self.cursor = 0
        self.flat_rewards = flat_rewards
        self.flat_age = torch.zeros_like(self.age)
        self.flat_speed = torch.zeros_like(self.error2)
        self.flat_window = torch.zeros(FLAT['window'], n, 5, device=device)
        self.flat_cursor = 0

    def reset(self, ids):
        self.flat_age[ids] = 0
        self.flat_speed[ids] = 0
        self.flat_window[:, ids] = 0
        self.airtime.reset(ids)
        self.age[ids] = 0
        self.restart_age[ids] = 0
        self.normal[ids] = self.last_delta[ids] = self.last_vz[ids] = 0
        self.contacts[ids] = self.window[:, ids] = 0
        self.error2[ids] = 0.

    def flat_terms(self, frame, gap, active):
        command = frame['command']
        speed = command[:, 0]
        eligible = (active & frame.get('flat_walk', False) & ~frame['on_rough']
                    & (speed > 0) & (command[:, 1:] == 0).all(-1)
                    & (command == frame['request']).all(-1)
                    & frame['foot_surface_valid'].all(-1) & ~frame['physical_failure'])
        self.flat_age = (1 + self.flat_age * (speed == self.flat_speed)) * eligible
        self.flat_speed.copy_(speed)
        slot = self.flat_window[self.flat_cursor]
        slot[:, :4].copy_(gap.clamp_min(0.))
        slot[:, 4].copy_(frame['clearance'])
        self.flat_cursor = (self.flat_cursor + 1) % len(self.flat_window)
        # A full post-warmup window overwrites every previous segment.
        ready = self.flat_age >= FLAT['warmup'] + len(self.flat_window)
        high = self.flat_window.amax(0)
        peaks = high[:, :4]
        skew = (peaks[:, ::2] - peaks[:, 1::2]).abs().amax(-1)
        span = high[:, 4] - self.flat_window[:, :, 4].amin(0)
        missing = (1 - peaks.amin(-1)/FLAT['min_peak']).clamp_min(0.)
        costs = dict(peak_skew=huber_square((skew-FLAT['peak_free']).clamp_min(0.)/FLAT['peak_scale']),
                     body_span=huber_square((span-FLAT['span_free']).clamp_min(0.)/FLAT['span_scale']),
                     missing_lift=missing.square())
        return ready, {k:torch.where(ready & self.flat_rewards, x, 0.) for k,x in costs.items()}

    def update(self, frame, active):
        # A ring slot from before the current segment must never be subtracted.
        contact = frame['contact_raw']
        landing_time = self.airtime.update(contact, active)
        full = self.age >= len(self.window)
        self.contacts -= self.window[self.cursor] * full[:, None]
        self.contacts += contact
        self.contacts *= active[:, None]
        self.window[self.cursor].copy_(contact)
        self.cursor = (self.cursor + 1) % len(self.window)

        alpha = 1. - math.exp(-DT / GAIT['normal_tau'])
        normal = frame['surface_normal']
        self.normal = torch.where((self.age > 0)[:, None], self.normal.lerp(normal, alpha), normal)
        unit = torch.nn.functional.normalize(self.normal, dim=-1)
        delta = frame['action'] - frame['previous_action']
        second = (delta - self.last_delta).clamp(-5., 5.).square().sum(-1) * (self.age >= 2)
        self.last_delta.copy_(delta)
        impact = ((-self.last_vz - GAIT['impact_start']) / GAIT['impact_scale']).clamp(0, 1)
        impact = (impact.square() * (landing_time > 0)).sum(-1)
        self.last_vz.copy_(frame['foot_velocity'][..., 2])
        self.age = (self.age + 1) * active
        duty = self.contacts / len(self.window)
        # A long imbalance in the front pair must not be hidden by the rear pair.
        difference = (duty[:, ::2] - duty[:, 1::2]).abs() * (self.age >= len(self.window))[:, None]
        return unit, landing_time, impact, second, difference


def huber_square(x):
    """Quadratic through one unit, then linear with matching slope."""
    x = x.abs()
    return torch.where(x <= 1., x.square(), 2.*x - 1.)


def gait_terms(frame, history, active):
    normal, air, impact, second, difference = history.update(frame, active)
    rough = frame['on_rough']
    gravity = rotate_inverse(-normal, frame['root_quat'])
    attitude = torch.rad2deg(torch.atan2(
        torch.stack((-gravity[:, 1], gravity[:, 0]), -1), -gravity[:, 2:3]))
    height = torch.where(rough, (frame['plane_offset'] * normal).sum(-1), frame['clearance'])
    low, high = [torch.where(rough, r, f) for f, r in zip(GAIT['height'], GAIT['rough_height'])]
    body_cost = (torch.maximum(low-height, height-high) / GAIT['height_scale']).clamp(0, 1).square()

    valid = frame['foot_surface_valid']
    gap = torch.where(valid, frame['foot_site_z'] - GAIT['foot_radius'] - frame['foot_surface_height'], 0.)
    speed = frame['foot_tangent_speed']
    swing = ((speed-GAIT['tangent_start']) / (GAIT['tangent_full']-GAIT['tangent_start'])).clamp(0, 1)
    lower, upper = [torch.where(rough[:, None], r, f) for f, r in zip(GAIT['swing'], GAIT['rough_swing'])]
    height_error = torch.maximum((lower-gap)/lower, (gap-upper)/GAIT['high_scale'])
    # Charge the highest foot even at the apex, where tangential speed can vanish.
    excess = ((gap-upper).clamp_min(0.) * valid).amax(-1) / GAIT['high_scale']
    skew = (difference.amax(-1) - GAIT['duty_tolerance']).clamp_min(0.) / GAIT['duty_scale']
    near = (1. - gap/GAIT['near_ground']).clamp(0, 1)
    drag = near.square() * (speed/GAIT['slip_speed']).clamp_max(1.).square()

    # FL, FR, RL, RR. A supported landing earns credit once, not for each frame aloft.
    feet = frame['contact_raw'].float()
    diagonal = (feet[:, :2] - feet[:, 2:].flip(1)).abs().mean(-1)
    # Penalize persistent XY error, including lateral slip. Ramp from zero
    # after each restart, and never carry braking errors into the next walk.
    error2=(frame['v_body'][:,:2]-frame['command'][:,:2]).square().sum(-1)
    alpha=1.-math.exp(-DT/CONFIG['error_tau'])
    history.error2.lerp_(error2,alpha).mul_(active)
    # Avoid the old flat penalty above 0.20 m/s RMS, notably in fast reverse.
    sustained=huber_square(history.error2.clamp_min(0.).sqrt()/CONFIG['error_knee'])
    t0, t1 = GAIT['air_time']
    credit = (1. - torch.maximum(t0-air, air-t1)/GAIT['air_ramp']).clamp(0, 1)
    other_support = ((air == 0) & frame['contact_raw']).any(-1)
    terms = dict(walk_height=body_cost,
                 swing_height=(height_error.clamp(0, 1).square()*swing*valid).mean(-1),
                 low_swing=(drag*valid).mean(-1), diagonal=diagonal,
                 support_balance=difference.mean(-1), sustained_error=sustained,
                 uneven_support=huber_square(skew), excess_lift=huber_square(excess),
                 airtime=credit.sum(-1).clamp_max(1.) * other_support * ~frame['physical_failure'],
                 landing_impact=impact, action_second_difference=second)
    ready, flat = history.flat_terms(frame, gap, active)
    terms.update(flat)
    return {k: torch.where(active, value, 0.) for k, value in terms.items()}, attitude, ready


def weight_terms(raw, active, rough, reverse):
    weighted={}
    for key,value in raw.items():
        weight=WEIGHTS[key]
        if key in WALK_WEIGHTS:
            weight=torch.where(active,WALK_WEIGHTS[key],weight)
        if key in ROUGH_WEIGHTS:
            weight=torch.where(active & rough,ROUGH_WEIGHTS[key],weight)
        if key in REVERSE_WEIGHTS:
            weight=torch.where(active & reverse,REVERSE_WEIGHTS[key],weight)
        weighted[key]=value*weight*DT
    return weighted


def stage_terms(frame, history, holding, ratio, supported):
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
    established = holding & frame.get('hold_established', False)
    continuity = established & frame['stable'] & valid
    drift = frame['hold_drift_m'] / CONFIG['drift_scale']
    # Route coordinates are absolute. Unguided ground travel may freely turn.
    zero = torch.zeros_like(ratio)
    lateral = frame.get('local_y', zero) / CONFIG['route_lateral_scale']
    heading = frame.get('yaw', zero) / CONFIG['route_yaw_scale']
    alignment = (huber_square(lateral) + huber_square(heading)).clamp_max(4.)
    return dict(brake_tracking=tracking * frame.get('decel_phase', False),
                restart_tracking=tracking * launch * ratio.clamp(0., 1.),
                hold_continuity=continuity * torch.exp(-drift.square()),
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
    active = (frame['cruise'] & ~frame['route_enabled'] & ~frame['hold_phase']
              & (speed.abs() >= GAIT['min_speed']) & (frame['request'][:, 0] != 0))
    if history is None:
        history = GaitHistory(len(speed), speed.device)
    gait, filtered, flat_ready = gait_terms(frame, history, active)
    tilt = torch.where((active & rough)[:, None], filtered, attitude)
    dx=velocity[:,0]-speed
    narrow,wide=CONFIG['tracking_scales']
    tracking=.65*torch.exp(-(dx/narrow).square())+.35*torch.exp(-(dx/wide).square())
    raw = dict(
        tracking_x=torch.where(active,tracking,torch.exp(-(dx/sigma).square())),
        tracking_y=torch.exp(-((velocity[:, 1]-command[:, 1])/CONFIG['lateral_sigma']).square()),
        tracking_yaw=torch.exp(-((frame['yaw_rate']-command[:, 2])/CONFIG['yaw_sigma']).square()),
        progress=ratio.clamp(-1, 1) * moving * support * ~failure,
        shortfall=(CONFIG['min_progress']-ratio).clamp(0, 1) * moving,
        stand=(holding & frame['stable']).float(),
        ground_tilt=ground_tilt(frame, tilt, holding),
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
    raw.update(gait)
    raw.update(stage_terms(frame, history, holding, ratio, support))
    weighted = weight_terms(raw, active, rough, speed < 0)
    # One-shot events use absolute amounts. TaskState only emits newly
    # crossed descent bands, normalized to at most one per flight.
    first = holding & frame.get('hold_established_now', False) & ~failure
    weighted['establish'] = CONFIG['establish'] * first.float()
    band = frame.get('descent_band_reward', 0.) * (frame['route_enabled'] & ~failure)
    weighted['descent_band'] = CONFIG['descent_band'] * band
    weighted['failure'] = CONFIG['failure'] * failure.float()
    weighted['completion'] = CONFIG['completion'] * (frame['success'] & ~failure).float()
    return torch.stack(list(weighted.values())).sum(0), dict(raw=raw, weighted=weighted, flat_ready=flat_ready)
