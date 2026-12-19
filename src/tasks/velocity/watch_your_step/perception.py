"""Four-foot official FPM and causal, yaw-aligned map sampling."""
import torch
from torch import nn
from .common.gait import FOOT_RADIUS_M
from .vendor.official_model import FootPredictor

FEET = ('FL', 'FR', 'RL', 'RR')


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = FootPredictor(36, 8)
        self.register_buffer('input_mean', torch.zeros(36))
        self.register_buffer('input_std', torch.ones(36))
        self.register_buffer('version', torch.tensor(0, dtype=torch.long))

    def forward(self, state):
        if state.shape[-1] != 36:
            raise ValueError('FPM requires the current 36-dimensional A2 system state')
        return self.model((state - self.input_mean) / self.input_std).reshape(-1, 4, 2)


def rotate_inverse(v, quaternion):
    """MuJoCo wxyz quaternion, broadcast over feet."""
    q = -quaternion[..., 1:]
    t = 2 * torch.cross(q.expand_as(v), v, dim=-1)
    return v + quaternion[..., :1] * t + torch.cross(q.expand_as(v), t, dim=-1)


def rotate(v, quaternion):
    inverse = quaternion.clone()
    inverse[..., 1:] *= -1
    return rotate_inverse(v, inverse)


def gather_scan(heightmap, sample_position, sample_yaw, base_position, base_quaternion,
                predicted_xy, xy_drift=None, z_drift=None, *, height_noise=0.):
    """Read exactly four 7x7 patches from the published map, never query geometry.

    The native cache is [height, valid, age], [40,30], x first. Heights are
    (surface_z - sampled_base_z)/1.5. Actor heights use current base clearance
    relative to A2's .40 m reference. Edge indices replicate as in upstream.
    """
    if predicted_xy.shape[1:] != (4, 2) or heightmap.shape[1:] != (3, 40, 30):
        raise ValueError('unexpected FPM/map shape')
    if not torch.isfinite(predicted_xy).all():
        raise FloatingPointError('nonfinite foothold prediction')
    # FPM13 predicts full-body-frame XY. Its missing z moves the map anchor by
    # z * R[:2, 2] when the base tilts. Intersect the body-z ray with the
    # published surface near the nominal foot centre. Keep the original XY
    # encoding for the actor, including during checkpoint migration.
    feet = torch.cat((predicted_xy, torch.zeros_like(predicted_xy[..., :1])), -1)
    ray = rotate(feet, base_quaternion[:, None]) + (base_position - sample_position)[:, None]
    axis = rotate(feet.new_tensor([0., 0., 1.]).expand_as(base_position), base_quaternion)
    c, s = sample_yaw.cos()[:, None], sample_yaw.sin()[:, None]

    def local_xy(delta):
        return torch.stack((c * delta[..., 0] + s * delta[..., 1],
                            -s * delta[..., 0] + c * delta[..., 1]), -1)

    local = local_xy(ray)
    if xy_drift is not None:
        local = local + xy_drift[:, None]
    origin = local.new_tensor([-.8, -.75])
    slope = local_xy(axis[:, None])
    nominal = FOOT_RADIUS_M - .4
    probe = torch.floor((local + nominal * slope - origin) / .05 + 1e-5).long()
    x, y = probe.unbind(-1)
    inside = (x >= 0) & (x < 40) & (y >= 0) & (y < 30)
    idx = x.clamp(0, 39) * 30 + y.clamp(0, 29)
    valid_probe = inside & (heightmap[:, 1].flatten(1).gather(1, idx) > .5)
    centre_z = heightmap[:, 0].flatten(1).gather(1, idx) * 1.5 + FOOT_RADIUS_M
    if z_drift is not None:
        centre_z = centre_z - z_drift
    vertical = axis[:, 2:3]
    z = (centre_z - ray[..., 2]) / vertical.clamp_min(.5)
    # Missing, stale at a cliff, or near-horizontal rays use nominal reach.
    z = torch.where(valid_probe & (vertical > .5) & (z > -.8) & (z < 0), z, nominal)
    local = local + z[..., None] * slope
    # Half-cell boundaries select the positive-side cell, with float32 tolerance.
    anchor = torch.floor((local - origin) / .05 + 1e-5).long()
    offset = torch.arange(-3, 4, device=heightmap.device)
    dx, dy = torch.meshgrid(offset, offset, indexing='ij')
    ix = (anchor[..., 0, None] + dx.flatten()).clamp(0, 39)
    iy = (anchor[..., 1, None] + dy.flatten()).clamp(0, 29)
    index = ix * 30 + iy
    raw = heightmap[:, 0].flatten(1).gather(1, index.flatten(1)).reshape(-1, 4, 49)
    valid = heightmap[:, 1].flatten(1).gather(1, index.flatten(1)).reshape(-1, 4, 49) > .5
    surface = raw * 1.5 + sample_position[:, None, 2:3]
    heights = base_position[:, None, 2:3] - surface - .4
    if z_drift is not None:
        heights = heights + z_drift[:, None]
    if height_noise:
        heights = heights + torch.empty_like(heights).uniform_(-height_noise, height_noise)
    heights = torch.where(valid, heights, torch.ones_like(heights))
    return torch.cat((predicted_xy, heights), -1).flatten(1), index, valid


def future_labels(contact, position, quaternion, feet, episode, *, max_lead=None, landings=None):
    """Strictly future landing per foot; absent future events remain masked.

    Arrays are [time,world,...]. A touchdown requires a preceding airborne
    frame and the same episode on both sides. Standing feet wait for their
    next lift-off and landing. Labels use the source frame's full quaternion.
    """
    tmax, n, nfeet = contact.shape
    if nfeet != 4:
        raise ValueError('four contacts required')
    labels = torch.zeros(tmax, n, 4, 2, device=position.device)
    mask = torch.zeros(tmax, n, 4, dtype=torch.bool, device=position.device)
    next_position = torch.zeros(n, 4, 3, device=position.device)
    known = torch.zeros(n, 4, dtype=torch.bool, device=position.device)
    landing_step = torch.full((n, 4), tmax, device=position.device, dtype=torch.long)
    for t in range(tmax - 2, -1, -1):
        same = episode[t] == episode[t + 1]
        known &= same[:, None]
        touchdown = ~contact[t] & contact[t + 1] & same[:, None]
        if landings is not None:
            touchdown &= landings[t + 1]
        next_position = torch.where(touchdown[..., None], feet[t + 1], next_position)
        known |= touchdown
        if max_lead is not None:
            # A stationary robot cannot foresee a restart command many seconds later.
            landing_step = torch.where(touchdown, t + 1, landing_step)
            known &= landing_step - t <= max_lead
        relative = rotate_inverse(next_position - position[t, :, None], quaternion[t, :, None])
        labels[t] = torch.where(known[..., None], relative[..., :2], 0.)
        mask[t] = known
    return labels, mask
