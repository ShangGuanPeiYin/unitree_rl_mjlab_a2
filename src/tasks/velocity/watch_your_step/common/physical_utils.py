import torch

def euler_heading(quat: torch.Tensor):
    """Roll/pitch/yaw of a ``wxyz`` quaternion, identical to the frozen contract.

    ``pitch`` is negated so that a positive rotation about ``+y`` (nose down)
    is reported as nose up, exactly like the frozen v0.2/v0.5 lifecycle.
    """
    w, x, y, z = quat.unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = -torch.asin((2 * (w * y - z * x)).clamp(-1.0, 1.0))
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw

def yaw_to_world(v, yaw):
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c*v[..., 0]-s*v[..., 1], s*v[..., 0]+c*v[..., 1]), -1)


def world_to_yaw(v, yaw):
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c*v[..., 0]+s*v[..., 1], -s*v[..., 0]+c*v[..., 1]), -1)


def contact_severity(force, duration):
    return ((force.norm(dim=-1)>10.)*(1+(duration/.1).clamp(0,1))).sum(-1).clamp(max=4)


class GravelPlane:
    """Footprint-scale orientation, independent of the load on individual stones."""
    def __init__(self, n, device):
        self.gradient = torch.zeros(n, 2, device=device)

    def reset(self, ids):
        self.gradient[ids] = 0.

    def update(self, points, support):
        # Fit z = ax + by + c to the loaded feet only. Two feet or a nearly
        # collinear set cannot determine a plane, so retain the last estimate.
        active = support[..., None]
        count = support.sum(-1)
        center = (points*active).sum(1) / count[:, None].clamp_min(1)
        x, y, z = ((points-center[:, None])*active).unbind(-1)
        xx, yy, xy = x.square().sum(-1), y.square().sum(-1), (x*y).sum(-1)
        xz, yz = (x*z).sum(-1), (y*z).sum(-1)
        det = xx*yy-xy.square()
        good = (count >= 3) & (det > .01*(xx+yy).square())
        slope = torch.stack((yy*xz-xy*yz, xx*yz-xy*xz), -1)/det[:, None].clamp_min(1e-10)
        # About 0.1 s at 50 Hz. Never smooth the support bits themselves.
        self.gradient = torch.where(good[:, None], self.gradient.lerp(slope, .2), self.gradient)
        normal = torch.cat((-self.gradient, torch.ones_like(self.gradient[:, :1])), -1)
        return normal / normal.norm(dim=-1, keepdim=True)

class AirtimeTracker:
    """Completed per-foot swings in seconds. Ignore initial airborne spawns."""
    def __init__(self,num_envs,device='cpu'):
        self.air=torch.zeros(num_envs,4,device=device)
        self.established=torch.zeros_like(self.air,dtype=torch.bool)
        self.previous=torch.zeros_like(self.established)
    def reset(self,ids):
        self.air[ids]=0; self.established[ids]=False; self.previous[ids]=False
    def update(self,contact,cruise):
        moving=cruise[:,None]
        landing=contact & ~self.previous & self.established & moving
        result=torch.where(landing,self.air,0.)
        self.air=torch.where(moving & ~contact & self.established,self.air+.02,0)
        self.established=torch.where(moving,self.established|contact,False)
        self.previous=contact & moving
        return result
    step=update

def motion_at(schedule, index, step):
    """Evaluate the next requested command without allocating a per-frame trace."""
    if step >= schedule[index]['end']:
        index += 1
    segment = schedule[index]
    target = segment['command']
    if step >= segment['hold_start']:
        return index, False, target
    source = schedule[index-1]['command']
    alpha = (step - segment['start'] + 1)/(segment['hold_start']-segment['start']+1)
    return index, True, [a+(b-a)*alpha for a,b in zip(source,target)]
