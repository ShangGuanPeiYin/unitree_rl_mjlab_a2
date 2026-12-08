"""R3 rewards with S1-compatible UP terms and yaw-frame new motion terms."""
from __future__ import annotations

import torch
from src.tasks.velocity.v10.rewards import AirtimeTracker
from src.tasks.velocity.v10.rewards import compute_reward as original_reward

from .reward_v2 import V2RewardState, apply_v2_terms
from .reward_v3 import V3RewardState, apply_v3_terms
from .spec import DT


def yaw_to_world(v, yaw):
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c*v[..., 0]-s*v[..., 1], s*v[..., 0]+c*v[..., 1]), -1)


def world_to_yaw(v, yaw):
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c*v[..., 0]+s*v[..., 1], -s*v[..., 0]+c*v[..., 1]), -1)


def progress_reward(delta_world, command, action_yaw):
    planar = command[..., :2]
    speed = planar.norm(dim=-1)
    direction = yaw_to_world(planar, action_yaw)/speed.clamp_min(1e-9)[..., None]
    progress = (delta_world[..., :2]*direction).sum(-1)
    progress = torch.minimum(progress, speed*DT)
    return .4*torch.where(speed > 1e-7, progress, torch.zeros_like(progress))


def contact_severity(force, duration):
    return ((force.norm(dim=-1)>10.)*(1+(duration/.1).clamp(0,1))).sum(-1).clamp(max=4)


def compute_reward(t):
    command = t['command']
    if 'recovery_training' in t:
        recovery = t['recovery_training'] & ~t['up_task']
        # Quality remains a separate graded outcome. A fixed-duration training
        # clock earns no terminal bonus, while a real failure still costs -10.
        failure = torch.where(recovery, t['done'] & ~t['task_completed'], t['failure'])
        success = torch.where(recovery, t['task_completed'] & t['endpoint_task'], t['success'])
        t = dict(t, success=success, failure=failure, top=t['top'] & ~failure,
                 bottom=t['bottom'] & ~failure, stop_event=t['stop_event'] & ~failure)
    # Legacy UP was defined in the robot body frame and used the post-physics
    # heading.  New domains retain their action-time yaw and world-frame logs.
    old_frame = dict(t, command=command[:, 0],
                    angular_velocity=t['body_angular_velocity'],
                    yaw_error=t['post_yaw_error'])
    old_reward, old = original_reward(old_frame)
    raw, weighted = old['raw'], old['weighted']
    up = t['up_task']
    new = ~up
    moving = command.norm(dim=-1) > 1e-7
    v = world_to_yaw(t['world_velocity'], t['action_yaw'])
    new_raw = dict(
        velocity=torch.exp(-(v-command[:, :2]).square().sum(-1)/.25),
        yaw_velocity=torch.exp(-(t['yaw_rate']-command[:, 2]).square()/.25),
        vertical_velocity=(t['normal_velocity'].abs()-.15).clamp_min(0).square(),
        roll=t['plane_gravity'][:, 1].square(),
        pitch=t['new_pitch_level']*t['plane_gravity'][:, 0].square(),
        height=(t['clearance']-.4).square(),
        lateral=(t['local_y']/.2).square().clamp_max(4)*t['route_enabled'],
        heading=(1-torch.cos(t['yaw_error']))*t['route_enabled'],
        stable=(t['stable'] & (command.abs().amax(-1) <= 1e-7) &
                (t['request'].abs().amax(-1) <= 1e-7) & t['hold_phase']).float(),
        overspeed=(
            (v*command[:, :2]/command[:, :2].norm(dim=-1).clamp_min(1e-9)[:, None]).sum(-1)
            -command[:, :2].norm(dim=-1)-.15).clamp_min(0).square()*
            (command[:, :2].norm(dim=-1)>1e-7),
        foot_clearance=((~t['reward_contact'])*
            (t['foot_site_z']-.032-t['landing_height']-.075).square()*
            t['foot_velocity'][..., :2].norm(dim=-1)*t['landing_valid']).sum(-1))
    if 'recovery_training' in t:
        track = t['recovery_training'] & new & moving
        xy_error = (v-command[:, :2]) / command[:, :2].abs().clamp_min(.15)
        yaw_error = (t['yaw_rate']-command[:, 2]) / command[:, 2].abs().clamp_min(.2)
        new_raw['velocity'] = torch.where(track, -xy_error.square().clamp_max(4).sum(-1), new_raw['velocity'])
        new_raw['yaw_velocity'] = torch.where(track, -yaw_error.square().clamp_max(4), new_raw['yaw_velocity'])
        weighted['descent_band'] = t['descent_band_reward'] * t['recovery_training'] * ~t['failure']
    weights = dict(velocity=1.5, yaw_velocity=.8, vertical_velocity=-1., roll=-5.,
                   pitch=-5., height=-.1, lateral=-.5, heading=-.5, stable=1.,
                   overspeed=-2., foot_clearance=-.5)
    for key, value in new_raw.items():
        raw[key] = torch.where(new, value, raw[key])
        weighted[key] = torch.where(new, value*weights[key]*DT, weighted[key])
    weighted['displacement'] = torch.where(new,
        progress_reward(t['delta_world'], command, t['action_yaw'])*moving,
        weighted['displacement'])
    chain = t['chain_task']
    weighted['top'] = torch.where(chain, 2.*t['top'].float(), weighted['top'])
    weighted['subgoal'] = 2.*(t['bottom'].float()+t['stop_event'].float())*chain*~t['failure']
    # S1's control-step penalty already integrates the four substeps.  It must
    # not be multiplied by DT a second time.
    contact = t['contact_density']*torch.where(up, t['climb_phase'], torch.ones_like(up))*~t['padding']
    raw['nonfoot_contact'] = contact
    weighted['nonfoot_contact'] = -.02*contact
    if 'v2_terms' in t:
        apply_v2_terms(t, v, raw, weighted)
    if 'v3_terms' in t:
        apply_v3_terms(t, v, raw, weighted)
    reward = sum(weighted.values())
    if not torch.isfinite(reward).all():
        raise FloatingPointError('nonfinite multiskill reward')
    return reward, dict(raw=raw, weighted=weighted)
