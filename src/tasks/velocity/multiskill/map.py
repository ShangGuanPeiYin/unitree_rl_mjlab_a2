"""R4 timestamped elevation maps and causal, per-cell local observations.

The clean map and the delayed published map are different products.  Published
cells are sampled only at 10 Hz, never filled from geometry during patch reads.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random

import torch

DT = .02
RESOLUTION = .05
SHAPE = (48, 30)
HEIGHT_SCALE = 1.5
REFRESH_STEPS = 5
NATIVE_KEYS = ('proprio', 'history', 'heightmap', 'route_error', 'privileged')
PATCH_KEYS = ('future_patches', 'support_patches', 'future_xy', 'support_xy', 'event_score')


def grid(device='cpu', dtype=torch.float32):
    # The 8:48 crop uses exactly the old float32 arithmetic, including edges.
    x = -.8+(torch.arange(48, device=device, dtype=dtype)-8+.5)*RESOLUTION
    y = -.75+(torch.arange(30, device=device, dtype=dtype)+.5)*RESOLUTION
    return torch.stack(torch.meshgrid(x, y, indexing='ij'), -1)


def rotate_xy(points, yaw):
    while yaw.ndim < points.ndim-1:
        yaw = yaw.unsqueeze(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c*points[..., 0]-s*points[..., 1],
                        s*points[..., 0]+c*points[..., 1]), -1)


def fk_in_yaw(feet_body, quaternion_wxyz, yaw):
    """Full body rotation followed by yaw removal; z must not be discarded."""
    qv = quaternion_wxyz[:, None, 1:].expand_as(feet_body)
    t = 2*torch.cross(qv, feet_body, dim=-1)
    world_delta = feet_body+quaternion_wxyz[:, None, :1]*t+torch.cross(qv, t, dim=-1)
    return rotate_xy(world_delta[..., :2], -yaw)


def heuristic_footholds(support_xy, command):
    j = torch.stack((-support_xy[..., 1], support_xy[..., 0]), -1)
    future = support_xy+.25*(command[:, None, :2]+command[:, None, 2:3]*j)
    moving = (command[:, :2].norm(dim=-1) > .05) | (command[:, 2].abs() > .1)
    return future, moving[:, None].expand(-1, 4).float()


@dataclass
class MapFrame:
    height: torch.Tensor
    valid: torch.Tensor
    position: torch.Tensor
    yaw: torch.Tensor
    sample_step: torch.Tensor
    episode_id: torch.Tensor

    def snapshot(self, ids=None):
        return {name: (value if ids is None else value[ids]).detach().clone()
                for name, value in self.__dict__.items()}


def _new_frame(n, device):
    return MapFrame(torch.zeros(n, *SHAPE, device=device),
                    torch.zeros(n, *SHAPE, dtype=torch.bool, device=device),
                    torch.zeros(n, 3, device=device), torch.zeros(n, device=device),
                    torch.full((n,), -1, dtype=torch.long, device=device),
                    torch.full((n,), -1, dtype=torch.long, device=device))


def _uniform(seed, stream, count):
    """Integer-hashed random cells: independent of batch order and padding."""
    index = torch.arange(count, dtype=torch.int64, device=seed.device)
    value = (seed[:, None]+stream[:, None]*1664525+index[None]*1013904223) & 0xffffffff
    value = ((value ^ (value >> 16))*0x45d9f3b) & 0xffffffff
    value = ((value ^ (value >> 16))*0x45d9f3b) & 0xffffffff
    value ^= value >> 16
    return value.double().div_(4294967296.).float()


class PerceptionMap:
    def __init__(self, num_envs, device, surface_query):
        self.num_envs, self.device = int(num_envs), torch.device(device)
        self.surface_query = surface_query
        self.grid = grid(device)
        self.clean, self.published = _new_frame(num_envs, device), _new_frame(num_envs, device)
        self.pending = [_new_frame(num_envs, device) for _ in range(3)]
        self.due = torch.full((3, num_envs), -1, dtype=torch.long, device=device)
        self.next_capture = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.capture_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.seeds = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.delay = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.bias = torch.zeros(num_envs, 3, device=device)
        self.dropout = torch.zeros(num_envs, device=device)
        self.explicit = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.strength, self.time = 0., 0

    def set_training_round(self, number):
        if int(number) < 0:
            raise ValueError('negative training round')
        self.strength = max(0., min(1., (int(number)-250)/50.))

    def configure_cases(self, ids, cases, episode_ids):
        params = []
        for case in cases:
            custom = case.get('perception')
            seed = int((custom or {}).get('map_seed', int(case['case_sha256'][:16], 16)))
            # Dataset namespaces occupy the high seed bits.  Truncating before
            # mixing would make dev/final dropout masks identical even though
            # their frozen manifest seeds differ.  Mix the complete integer;
            # neither batch order nor the perception arm enters this stream.
            cell_seed = int.from_bytes(hashlib.sha256(str(seed).encode()).digest()[:4], 'little')
            rng = random.Random(seed)
            if custom is None:
                params.append((cell_seed, rng.choice((0, 5, 10)),
                               [rng.uniform(-.02, .02) for _ in range(3)], rng.uniform(0., .05), False))
            else:
                delay = int(custom['delay_control_steps'])
                xy, z = list(custom['xy_drift']), float(custom['z_drift'])
                drop = float(custom['dropout'])
                if delay not in (0, 5, 10) or len(xy) != 2 or not 0 <= drop <= 1:
                    raise ValueError('invalid frozen perception case')
                params.append((cell_seed, delay, xy+[z], drop, True))
        self.seeds[ids] = torch.tensor([p[0] for p in params], device=self.device)
        self.delay[ids] = torch.tensor([p[1] for p in params], device=self.device)
        self.bias[ids] = torch.tensor([p[2] for p in params], device=self.device)
        self.dropout[ids] = torch.tensor([p[3] for p in params], device=self.device)
        self.explicit[ids] = torch.tensor([p[4] for p in params], device=self.device)
        episodes = torch.as_tensor(episode_ids, device=self.device, dtype=torch.long)
        self.clean.episode_id[ids] = episodes
        self.published.episode_id[ids] = episodes
        self.published.valid[ids] = False
        self.published.height[ids] = 0
        self.published.sample_step[ids] = -1
        self.capture_count[ids] = 0
        self.due[:, ids] = -1
        for frame in self.pending:
            frame.valid[ids] = False
            frame.episode_id[ids] = -1

    def reset(self, ids, cases, episode_ids, base_position, yaw, tile_ids, step):
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        if not ids.numel():
            return
        self.configure_cases(ids, cases, episode_ids)
        self.published.position[ids] = base_position[ids]
        self.published.yaw[ids] = yaw[ids]
        self.time = int(step)
        self._capture(ids, base_position, yaw, tile_ids)
        self._publish()

    @torch.no_grad()
    def update(self, base_position, yaw, tile_ids, step):
        if int(step) < self.time:
            raise ValueError('map time moved backwards')
        self.time = int(step)
        self._publish()
        ids = (self.next_capture <= self.time).nonzero().flatten()
        if ids.numel():
            self._capture(ids, base_position, yaw, tile_ids)
        self._publish()

    def _capture(self, ids, base_position, yaw, tile_ids):
        pos, angle = base_position[ids].clone(), yaw[ids].clone()
        c, s = angle.cos()[:, None, None], angle.sin()[:, None, None]
        gx, gy = self.grid[..., 0], self.grid[..., 1]
        # Preserve legacy floating-point evaluation order for the teacher crop.
        points = torch.stack((pos[:, None, None, 0]+c*gx-s*gy,
                              pos[:, None, None, 1]+s*gx+c*gy), -1)
        height, valid = self.surface_query(points, tile_ids[ids], env_ids=ids)
        if not torch.isfinite(height[valid]).all():
            raise FloatingPointError('nonfinite raw height map')
        clean = self.clean
        clean.height[ids], clean.valid[ids] = height, valid
        clean.position[ids], clean.yaw[ids], clean.sample_step[ids] = pos, angle, self.time
        level = torch.where(self.explicit[ids], 1., self.strength)
        bias = self.bias[ids]*level[:, None]
        if bool((bias[:, :2] != 0).any()):
            shift = rotate_xy(bias[:, :2], angle)[:, None, None]
            height, valid = self.surface_query(points+shift, tile_ids[ids], env_ids=ids)
        height = height+bias[:, None, None, 2]
        probability = self.dropout[ids]*level
        if bool((probability > 0).any()):
            keep = _uniform(self.seeds[ids], self.capture_count[ids], 48*30).reshape(-1, 48, 30) >= probability[:, None, None]
            valid = valid & keep
        delay = (self.delay[ids].float()*level).round().long()
        slots = self.capture_count[ids].remainder(3)
        for slot, target in enumerate(self.pending):
            selected = slots == slot
            world = ids[selected]
            if not world.numel():
                continue
            if bool((self.due[slot, world] >= 0).any()):
                raise RuntimeError('unpublished map frame would be overwritten')
            target.height[world], target.valid[world] = height[selected], valid[selected]
            target.position[world], target.yaw[world] = pos[selected], angle[selected]
            target.sample_step[world] = self.time
            target.episode_id[world] = clean.episode_id[world]
            self.due[slot, world] = self.time+delay[selected]
        self.capture_count[ids] += 1
        self.next_capture[ids] = self.time+REFRESH_STEPS

    def _publish(self):
        # Select the newest due capture, not queue order.  This matters when a
        # noise schedule changes latency while earlier frames remain in flight.
        ready = (self.due >= 0) & (self.due <= self.time)
        stamps = torch.stack([f.sample_step for f in self.pending])
        winner = torch.where(ready, stamps, -1).argmax(0)
        for slot, frame in enumerate(self.pending):
            use = ready[slot] & (winner == slot) & (frame.episode_id == self.published.episode_id)
            use &= frame.sample_step > self.published.sample_step
            for name in frame.__dict__:
                getattr(self.published, name)[use] = getattr(frame, name)[use]
        self.due[ready] = -1

    def clean_observation(self, legacy=False):
        f = self.clean
        valid = f.valid
        height = torch.where(valid, ((f.height-f.position[:, None, None, 2])/HEIGHT_SCALE).clamp(-1, 1), 0.)
        age = ((self.time-f.sample_step).float()*DT/.5).clamp(0, 1)[:, None, None].expand_as(height)
        result = torch.stack((height, valid.float(), torch.where(valid, age, 1.)), 1)
        return result[:, :, 8:48] if legacy else result

    def snapshot(self, ids=None):
        result = self.published.snapshot(ids)
        n = len(result['height'])
        result['current_step'] = torch.full((n,), self.time, dtype=torch.long, device=self.device)
        return result


def sample_cells(frame, current_position, current_yaw, local_xy):
    """Each local query cell is transformed separately into the old grid."""
    b = len(current_position)
    shape = local_xy.shape[1:-1]
    points = local_xy.reshape(b, -1, 2)
    world = rotate_xy(points, current_yaw)+current_position[:, None, :2]
    old = rotate_xy(world-frame['position'][:, None, :2], -frame['yaw'])
    # Nearest cell, including the source grid's half-cell offset.
    col = ((old[..., 0]+1.175)/RESOLUTION).round().long()
    row = ((old[..., 1]+.725)/RESOLUTION).round().long()
    inside = (col >= 0) & (col < 48) & (row >= 0) & (row < 30)
    index = col.clamp(0, 47)*30+row.clamp(0, 29)
    height = frame['height'].reshape(b, -1).gather(1, index)
    valid = frame['valid'].reshape(b, -1).gather(1, index) & inside
    valid &= frame['sample_step'][:, None] >= 0
    age = ((frame['current_step']-frame['sample_step']).float()*DT/.5).clamp(0, 1)[:, None].expand_as(height)
    height = ((height-current_position[:, None, 2])/HEIGHT_SCALE).clamp(-1, 1)
    channels = torch.stack((torch.where(valid, height, 0.), valid.float(), torch.where(valid, age, 1.)), -1)
    return channels.reshape(b, *shape, 3), inside.reshape(b, *shape)


def sample_patch(frame, current_position, current_yaw, xy, size):
    offsets = (torch.arange(size, device=xy.device, dtype=xy.dtype)-(size-1)/2)*RESOLUTION
    offset = torch.stack(torch.meshgrid(offsets, offsets, indexing='ij'), -1)
    values, inside = sample_cells(frame, current_position, current_yaw, xy[:, :, None, None]+offset)
    return values.permute(0, 1, 4, 2, 3).contiguous(), inside


@torch.no_grad()
def local_perception_for(snapshot, fpm=None, arm='fpm'):
    support = snapshot['support_xy']
    if arm == 'fpm' and fpm is not None:
        future, score = fpm.predict(snapshot['history'])
    else:
        future, score = heuristic_footholds(support, snapshot['proprio'][:, 6:9])
    if future.shape != support.shape or score.shape != support.shape[:2]:
        raise ValueError('predictor returned mismatched footholds')
    if not torch.isfinite(future).all() or not torch.isfinite(score).all() or not ((score >= 0) & (score <= 1)).all():
        raise FloatingPointError('invalid FPM prediction')
    frame = snapshot['map_frame']
    args = (frame, snapshot['base_position'], snapshot['yaw'])
    future_patch, _ = sample_patch(*args, future, 7)
    support_patch, _ = sample_patch(*args, support, 5)
    return dict(future_patches=future_patch, support_patches=support_patch,
                future_xy=future.detach().clone(), support_xy=support.detach().clone(),
                event_score=score.detach().clone())
