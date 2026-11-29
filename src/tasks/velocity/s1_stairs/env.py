"""S1-only upstairs training with reset-fixed continuous platform widths."""
import copy
import math
from dataclasses import replace

import numpy as np
import torch

from src.tasks.velocity.v09.map import HeightMap, CONTROL_DT, HEIGHT_SCALE, MAP_REFRESH_STEPS
from src.tasks.velocity.v10 import cases as case_module
from src.tasks.velocity.v10.env import V10Env
from src.tasks.velocity.v10.geometry import terrain_from_case
from . import geometry

RETENTION_ROLES = ('F_WALK', 'F_STAND', 'F_STOP', 'P_WALK', 'P_STOP')


def role_counts(num_envs):
    if num_envs < 1:
        raise ValueError('num_envs must be positive')
    keep = min(num_envs - 1, round(num_envs * .1))
    base, remainder = divmod(keep, len(RETENTION_ROLES))
    return dict(S_ROUTE=num_envs - keep, **{
        role: base + (index < remainder) for index, role in enumerate(RETENTION_ROLES)})


def sample_width(rng, round_number):
    if round_number < 1:
        raise ValueError('round_number is one-based')
    high = 1.2 if round_number <= 200 else 2.4 if round_number <= 500 else 4.
    anchor = 1.2 if round_number <= 500 else 4.
    draw = rng.random()
    return .8 if draw < .2 else anchor if draw < .4 else rng.uniform(.8, high)


def contact_severity(link_force, duration):
    """Instantaneous per-substep penalty density; no control dt multiplication."""
    hit = link_force.norm(dim=-1) > 10.
    return (hit * (1 + (duration / .1).clamp(0, 1))).sum(-1).clamp(max=4)


class EnvironmentHeightMap(HeightMap):
    """Pass explicit world ids when asynchronous resets refresh only some maps."""
    @torch.no_grad()
    def update(self, base_pos, yaw, tile_ids, env_ids=None, force=False):
        ids = self._ids(env_ids)
        if not ids.numel():
            return self.map
        if not force:
            self.steps[ids] += 1
            self.map[ids, 2] = torch.where(self.map[ids, 1].bool(),
                (self.steps[ids, None, None] * CONTROL_DT / .5).clamp(0, 1), 1.)
        refresh = ids if force else ids[self.steps[ids] >= MAP_REFRESH_STEPS]
        if refresh.numel():
            pos, angle = base_pos[refresh], yaw[refresh]
            c, s = angle.cos()[:, None, None], angle.sin()[:, None, None]
            gx, gy = self.grid[..., 0], self.grid[..., 1]
            points = torch.stack((pos[:, None, None, 0] + c * gx - s * gy,
                                  pos[:, None, None, 1] + s * gx + c * gy), -1)
            z, valid = self.surface_query(points, tile_ids[refresh], env_ids=refresh)
            if z.shape != points.shape[:-1] or valid.shape != z.shape or valid.dtype != torch.bool:
                raise ValueError('surface query must return matching height and validity grids')
            if not torch.isfinite(z[valid]).all():
                raise ValueError('nonfinite map surface')
            self.map[refresh, 0] = torch.where(valid,
                ((z - pos[:, None, None, 2]) / HEIGHT_SCALE).clamp(-1, 1), 0.)
            self.map[refresh, 1] = valid.float()
            self.map[refresh, 2] = (~valid).float()
            self.steps[refresh] = 0
            self.sample_position[refresh] = pos
            self.sample_yaw[refresh] = angle
            self.sample_tile[refresh] = tile_ids[refresh]
            self.sample_points_world[refresh] = points
        return self.map


class S1StairsEnv(V10Env):
    def __init__(self, num_envs=8096, seed=42, device='cuda:0', round_number=1,
                 cases=None, auto_reset=True):
        self.round_number = int(round_number)
        if self.round_number < 1:
            raise ValueError('round_number is one-based')
        self._variants = {}
        for role in RETENTION_ROLES:
            self._variants[role] = [dict(c) for c in case_module.groups('D2')
                if c['task'] == role and (not role.startswith('P_') or c['speed'] == .5)]
        self._variants['S_ROUTE'] = [dict(task='S_ROUTE', stairs=n, speed=v,
            width=.8, encoding='G', stop_mode='top') for n in (10, 20, 40) for v in (.3, .5, .6)]
        super().__init__(num_envs=num_envs, course='D2', seed=seed, device=device,
                         cases=cases, auto_reset=auto_reset)

    def _role_counts(self):
        return role_counts(self.num_envs)

    def _terrain_source(self):
        return self.fixed_cases if self.fixed_cases is not None else [
            row for rows in self._variants.values() for row in rows]

    def _terrain_from_case(self, row):
        terrain = terrain_from_case(row)
        # Width is a world parameter. One collision tile per N/H suffices.
        return replace(terrain, W=.8) if terrain.kind != 'flat' else terrain

    def _make_heightmap(self, cls):
        return EnvironmentHeightMap(self.num_envs, self.device, self.query_surface)

    def _initialize_extensions(self):
        self.widths = torch.full((self.num_envs,), .8, device=self.device)
        self.stair_mask = torch.tensor([role == 'S_ROUTE' for role in self.roles],
                                       device=self.device, dtype=torch.bool)
        self.sim.expand_model_fields(('geom_size', 'geom_rbound', 'geom_aabb'))
        self._contact_sum = torch.zeros(self.num_envs, device=self.device)
        self._contact_peak = torch.zeros_like(self.contacts.nonfoot_duration)
        self._duration_peak = torch.zeros_like(self.contacts.nonfoot_duration)

    def set_round(self, round_number):
        if round_number < 1:
            raise ValueError('round_number is one-based')
        self.round_number = int(round_number)

    def _new_case(self, i):
        if self.fixed_cases is not None:
            return copy.deepcopy(self.fixed_cases[i])
        role = self.roles[i]
        variants = self._variants[role]
        row = dict(variants[self.role_cursors[role] % len(variants)])
        self.role_cursors[role] += 1
        if role == 'S_ROUTE':
            row['width'] = sample_width(self.rng, self.round_number)
        row.pop('group_id', None)
        row['group_id'] = case_module.digest(row)
        row['spawn_x'] = (-1. + self.rng.uniform(-.1, .1) if role == 'S_ROUTE'
                          else 1. + self.rng.uniform(-.05, .05))
        row['initial_joint_offsets'] = [self.rng.uniform(-.01, .01) for _ in range(12)]
        row['max_steps'] = case_module.max_steps(row)
        row['episode_id'] = self.episode_ids[i] + 1
        row['case_sha256'] = case_module.digest(row)
        return row

    def _reset_geometry(self, ids):
        widths = [float(self.current_cases[i].get('width', 4.)) for i in ids.tolist()]
        if any(not math.isfinite(w) or w < .8 or w > 4. for w in widths):
            raise ValueError('platform width must be finite and within [0.8, 4.0] m')
        self.widths[ids] = torch.tensor(widths, device=self.device)
        for tid, gid in self.platform_geom.items():
            selected = ids[self.tile_ids[ids] == tid]
            if selected.numel():
                geometry.update_box_width(self.sim.model, selected, gid, self.widths[selected])

    def query_surface(self, points, tile_ids, env_ids=None):
        if env_ids is None:
            if points.shape[0] != self.num_envs:
                raise ValueError('partial surface queries must provide env_ids')
            env_ids = torch.arange(self.num_envs, device=self.device)
        widths = self.widths[env_ids]
        out = torch.zeros(points.shape[:-1], device=points.device, dtype=points.dtype)
        valid = torch.zeros_like(out, dtype=torch.bool)
        for tid, terrain in enumerate(self.terrains):
            mask = tile_ids == tid
            if bool(mask.any()):
                z, v = geometry.query_local(points[mask] - self.origins[tid, :2], terrain, widths[mask])
                out[mask], valid[mask] = z, v
        return out, valid

    def _safe_top(self, points, height, terrain, mask):
        return geometry.safe_top(points, height, terrain, self.widths[mask])

    def _corridor(self, points, terrain, mask):
        return geometry.corridor(points, terrain, self.widths[mask])

    def _platform_half_width(self, terrain, mask):
        return self.widths[mask, None] / 2

    def _start_control_step(self):
        self._contact_sum.zero_()
        self._contact_peak.zero_()
        self._duration_peak.zero_()

    def _physics_contact_sample(self):
        self._contact_sum += contact_severity(self.contacts.link_force, self.contacts.nonfoot_duration)
        self._contact_peak = torch.maximum(self._contact_peak, self.contacts.link_force.norm(dim=-1))
        self._duration_peak = torch.maximum(self._duration_peak, self.contacts.nonfoot_duration)

    def _augment_frame(self, frame):
        climb = torch.tensor([phase == 'CLIMB' for phase in frame['phase']], device=self.device)
        frame['nonfoot_contact_density'] = self._contact_sum.clone() / 4 * climb * ~frame['padding']
        frame['s1_contact_penalty'] = -.02 * frame['nonfoot_contact_density']
        frame['nonfoot_link_force_peak'] = self._contact_peak.clone()
        frame['nonfoot_link_duration_peak'] = self._duration_peak.clone()
        frame['platform_width'] = self.widths.clone()
        frame['foot_clearance'] = torch.where(frame['foot_surface_valid'],
            frame['foot_site_z'] - .032 - frame['foot_surface_height'], torch.nan)
        feet = frame['feet_local']
        next_edge = torch.full_like(feet[:, :, 0], torch.nan)
        for tid, terrain in enumerate(self.terrains):
            if terrain.kind == 'stairs':
                mask = self.tile_ids == tid
                x = feet[mask, :, 0]
                edges = torch.tensor([k * .2 for k in range(terrain.N + 1)], device=self.device)
                k = torch.searchsorted(edges, x.contiguous(), right=True)
                bounded = k.clamp(max=terrain.N)
                next_edge[mask] = torch.where(k <= terrain.N, edges[bounded] - x, torch.nan)
        frame['foot_next_edge_distance'] = next_edge

    def _augment_reward(self, frame, reward, terms):
        raw = frame['nonfoot_contact_density']
        weighted = -.02 * raw
        terms['raw']['nonfoot_contact'] = raw
        terms['weighted']['nonfoot_contact'] = weighted
        return reward + weighted, terms

    def state_dict(self):
        return dict(super().state_dict(), round_number=self.round_number,
                    width_sampler='continuous-grounded-v1')

    def load_state_dict(self, state, allow_num_env_change=False):
        if state.get('width_sampler') != 'continuous-grounded-v1':
            raise ValueError('incompatible width sampler state')
        self.set_round(state['round_number'])
        return super().load_state_dict(state, allow_num_env_change=allow_num_env_change)

    def configure_render_model(self, model, env_id=0):
        """Apply selected world's actual collision widths to a CPU render copy."""
        if not 0 <= env_id < self.num_envs:
            raise IndexError(env_id)
        for gid in self.platform_geom.values():
            size = self.sim.model.geom_size[env_id, gid].detach().cpu().numpy()
            model.geom_size[gid] = size
            model.geom_rbound[gid] = np.linalg.norm(size)
            # MuJoCo CPU stores six scalars; Warp exposes (center, half-size).
            model.geom_aabb.reshape(model.ngeom, 2, 3)[gid, 1] = size
        return model

    def model_for_render(self, env_id=0):
        return self.configure_render_model(copy.copy(self.sim.mj_model), env_id)
