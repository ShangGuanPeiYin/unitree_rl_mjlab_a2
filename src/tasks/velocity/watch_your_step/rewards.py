"""Shared signed tracking, physical regularization, and endpoint rewards."""
import torch

DT = .02


def compute_reward(frame):
    command = frame['command']
    velocity = frame['body_velocity']
    omega = frame['body_angular_velocity']
    support = frame['reward_contact'].any(-1)
    zero = (command.abs().amax(-1) < .01)
    moving = ~zero
    physical_failure = frame['physical_failure']
    displacement = (frame['delta_world'][:,:2] * frame['direction_xy']).sum(-1)
    target_distance = command[:,:2].norm(dim=-1) * DT
    progress = displacement.clamp_min(-.1).minimum(target_distance) / DT
    speed_ok = velocity.norm(dim=-1) <= .05
    rotation_ok = omega.norm(dim=-1) <= .25
    all_support = frame['safe_support'].all(-1)
    slip = (frame['foot_tangent_speed'].square() * frame['reward_contact']).sum(-1)
    quiet_feet = frame['foot_tangent_speed'].mean(-1) <= .05
    stand = torch.exp(-(frame['q']-frame['q0']).abs().sum(-1)/2.)
    stand = stand * zero * speed_ok * rotation_ok * all_support * quiet_feet
    raw = dict(
        tracking_xy=torch.exp(-(velocity[:,:2]-command[:,:2]).square().sum(-1)/.25),
        tracking_yaw=torch.exp(-(omega[:,2]-command[:,2]).square()/.25),
        vertical_velocity=velocity[:,2].square(),
        roll_pitch_velocity=omega[:,:2].square().sum(-1),
        torque=frame['torque'].square().sum(-1),
        joint_acceleration=((frame['qdot']-frame['previous_qdot'])/DT).square().sum(-1),
        action_rate=(frame['action']-frame['previous_action']).clamp(-5,5).square().sum(-1),
        undesired_contact=frame['undesired_contact'].float(),
        joint_deviation=(frame['q'][:,::3]-frame['q0'][:,::3]).abs().sum(-1),
        stand=stand,
        progress=progress * moving * support * ~physical_failure,
        slip=slip,
    )
    weights = dict(tracking_xy=1., tracking_yaw=1., vertical_velocity=-.5,
                   roll_pitch_velocity=-.05, torque=-1e-5, joint_acceleration=-2.5e-8,
                   action_rate=-.01, undesired_contact=-1., joint_deviation=-1.,
                   stand=2.5, progress=1., slip=-.1)
    weighted = {k:v*weights[k]*DT for k,v in raw.items()}
    weighted['failure'] = -20. * physical_failure.float()
    weighted['completion'] = 5. * frame['success'].float()
    reward = torch.stack(list(weighted.values())).sum(0)
    return reward, dict(raw=raw, weighted=weighted)
