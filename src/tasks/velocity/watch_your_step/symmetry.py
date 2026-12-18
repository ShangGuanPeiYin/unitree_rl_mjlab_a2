"""A2 sagittal reflection. Ordered feet are FL, FR, RL, RR."""
import torch


def mirror_joints(x):
    # The abduction axes reflect, the thigh and calf axes do not.
    legs=x.unflatten(-1,(2,2,3)).flip(-2)
    legs[...,0].neg_()
    return legs.flatten(-3)


def mirror_proprio(x):
    out=x.clone()
    # Angular velocity is axial, gravity is polar. Commands are vx, vy, yaw rate.
    out[...,[0,2,4,7,8]] *= -1
    for start in (9,21,33):
        out[...,start:start+12]=mirror_joints(x[...,start:start+12])
    return out


def mirror_actor(obs):
    route=obs['route_error'].clone()
    route[...,:2].neg_()
    patch=obs['foothold_scan'].unflatten(-1,(2,2,51)).flip(-2)
    xy=patch[...,:2].clone()
    xy[...,1].neg_()
    # gather_scan flattens [x, y], so reflect columns within each patch.
    grid=patch[...,2:].unflatten(-1,(7,7)).flip(-1).flatten(-2)
    return dict(proprio=mirror_proprio(obs['proprio']),history=mirror_proprio(obs['history']),
                route_error=route,foothold_scan=torch.cat((xy,grid),-1).flatten(-3))
