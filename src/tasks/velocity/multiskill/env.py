"""Real MuJoCo/Warp environment for the isolated R4 multi-skill recipe."""
from __future__ import annotations

import copy
from dataclasses import asdict, replace
import hashlib
import math
import random

import numpy as np
import torch

from . import cases as case_module
from . import geometry
from .contacts import ActualContacts, FOOT_ORDER, TouchdownEvents
from .map import (PerceptionMap, NATIVE_KEYS, grid, sample_cells, fk_in_yaw,
                  local_perception_for as build_local_perception)
from .spec import DT, PHYSICS_DT, role_counts, Curriculum, TRAINING_PROFILES
from .tasks import TaskState, MOVING_PHASES, PHASES
from .rewards import AirtimeTracker, compute_reward, contact_severity, world_to_yaw, yaw_to_world
from src.tasks.velocity.v10.contacts import ContactFilter
from src.tasks.velocity.v09.map import HeightMap, CONTROL_DT, HEIGHT_SCALE, MAP_REFRESH_STEPS


# Ten current phases and one reserved slot in the critic input contract.
_PHASE_ONE_HOT = {phase: tuple(float(i == j) for j in range(11)) for i, phase in enumerate(PHASES)}


class EnvironmentHeightMap(HeightMap):
    """The original sampling frame, with explicit ids for asynchronous resets."""
    @torch.no_grad()
    def update(self, base_pos, yaw, tile_ids, env_ids=None, force=False):
        ids = self._ids(env_ids)
        if not ids.numel():
            return self.map
        if not force:
            self.steps[ids] += 1
            self.map[ids, 2] = torch.where(self.map[ids, 1].bool(),
                (self.steps[ids, None, None]*CONTROL_DT/.5).clamp(0, 1), 1.)
        refresh = ids if force else ids[self.steps[ids] >= MAP_REFRESH_STEPS]
        if refresh.numel():
            pos, angle = base_pos[refresh], yaw[refresh]
            c, s = angle.cos()[:, None, None], angle.sin()[:, None, None]
            gx, gy = self.grid[..., 0], self.grid[..., 1]
            points = torch.stack((pos[:, None, None, 0]+c*gx-s*gy,
                                  pos[:, None, None, 1]+s*gx+c*gy), -1)
            z, valid = self.surface_query(points, tile_ids[refresh], env_ids=refresh)
            if z.shape != points.shape[:-1] or valid.shape != z.shape or valid.dtype != torch.bool:
                raise ValueError('surface query returned a mismatched map')
            if not torch.isfinite(z[valid]).all():
                raise FloatingPointError('nonfinite map surface')
            self.map[refresh, 0] = torch.where(valid,
                ((z-pos[:, None, None, 2])/HEIGHT_SCALE).clamp(-1, 1), 0.)
            self.map[refresh, 1] = valid.float()
            self.map[refresh, 2] = (~valid).float()
            self.steps[refresh] = 0
            self.sample_position[refresh] = pos
            self.sample_yaw[refresh] = angle
            self.sample_tile[refresh] = tile_ids[refresh]
            self.sample_points_world[refresh] = points
        return self.map


def terrain_catalog(fixed_cases=None):
    if fixed_cases is not None:
        return list(dict.fromkeys(geometry.terrain_from_case(c, canonical_width=True) for c in fixed_cases))
    rows = []
    for stage, level in (('A', 0), ('B', 1), ('B', 2), ('C', 3)):
        rows.extend(case_module.groups('dev', stage, level))
    result = []
    for row in rows:
        t = geometry.terrain_from_case(row, canonical_width=True)
        seeds = case_module.training_seed_pool(row['terrain']) if t.kind in ('rough', 'chain') else (0,)
        result.extend(replace(t, terrain_seed=seed) for seed in seeds)
    return list(dict.fromkeys(result))


def _generator(terrains, origins, seed):
    import mujoco
    from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeneratorCfg, TerrainGeometry, TerrainOutput
    minx = min(t.bounds[0] for t in terrains)
    maxx = max(t.bounds[1] for t in terrains)
    miny = min(o[1]+t.bounds[2] for o, t in zip(origins, terrains))
    maxy = max(o[1]+t.bounds[3] for o, t in zip(origins, terrains))
    size = (maxx-minx+2., maxy-miny+2.)
    shift = np.array((size[0]/2, size[1]/2, 0.))

    class Atlas(SubTerrainCfg):
        def function(self, difficulty, spec, rng):
            body = spec.body('terrain')
            geoms = []
            for tid, t in enumerate(terrains):
                for p in geometry.boxes(t):
                    geom = body.add_geom(name=f'ms_{tid}_{p.name}', type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=np.array(p.center)+origins[tid]+shift, size=p.half,
                        contype=1, conaffinity=1, condim=3, friction=(.6, .005, .0001),
                        rgba=(.3, .5, .7, 1.))
                    geoms.append(TerrainGeometry(geom=geom, color=(.3, .5, .7, 1.)))
                hf = geometry.heightfield(t)
                if hf is not None:
                    minimum = float(hf.heights.min())
                    span = max(float(hf.heights.max())-minimum, 1e-6)
                    data = ((hf.heights-minimum)/span).astype(np.float32)
                    field = spec.add_hfield(name=f'ms_field_{tid}',
                        size=[(hf.x1-hf.x0)/2, (hf.y1-hf.y0)/2, span, .1],
                        nrow=data.shape[0], ncol=data.shape[1], userdata=data.ravel().tolist())
                    geom = body.add_geom(name=f'ms_{tid}_heightfield', type=mujoco.mjtGeom.mjGEOM_HFIELD,
                        hfieldname=field.name,
                        pos=np.array(((hf.x0+hf.x1)/2, (hf.y0+hf.y1)/2, minimum))+origins[tid]+shift,
                        contype=1, conaffinity=1, condim=3, friction=(.6, .005, .0001), rgba=(.4, .55, .35, 1.))
                    geoms.append(TerrainGeometry(geom=geom, color=(.4, .55, .35, 1.)))
            return TerrainOutput(origin=shift, geometries=geoms)

    return TerrainGeneratorCfg(seed=seed, size=size, num_rows=1, num_cols=1,
        curriculum=False, border_width=0., sub_terrains={'multiskill': Atlas(proportion=1.)},
        color_scheme='none', add_lights=False)


class MultiskillEnv:
    def __init__(self, num_envs=8096, device='cuda:1', seed=42, curriculum=None,
                 cases=None, auto_reset=True, perception='legacy', training_round=0, training_profile='legacy',
                 terrain_templates=None):
        from mjlab.envs import ManagerBasedRlEnv
        from src.tasks.velocity.v07.env_cfg import env_cfg
        from src.tasks.velocity.v09.map import ProprioHistory
        self.num_envs, self.device, self.seed = int(num_envs), torch.device(device), int(seed)
        if self.num_envs < 1:
            raise ValueError('positive environment count required')
        if training_profile not in TRAINING_PROFILES:
            raise ValueError('unknown training profile')
        self.training_profile = training_profile
        self.curriculum = self._curriculum_config(curriculum or {'stage': 'A', 'level': 0})
        self.fixed_cases = copy.deepcopy(cases)
        if cases is not None and len(cases) != self.num_envs:
            raise ValueError('fixed cases must match environment count')
        self.auto_reset = bool(auto_reset)
        if perception not in ('legacy', 'full', 'heuristic', 'fpm'):
            raise ValueError('unknown perception architecture')
        self.perception, self.training_round = perception, int(training_round)
        if self.training_round < 0:
            raise ValueError('negative training round')
        self._perception_state = dict(arm=perception, alpha=0., version='bootstrap', fpm_hash='', contract='r4')
        self._fpm_model = None
        self.rng = random.Random(seed)
        self.episode_ids = [-1]*self.num_envs
        self.role_cursors = {r: 0 for r in role_counts(self.num_envs)}
        self.control_steps = 0
        self.physics_step_id = 0
        self._allocate_roles()
        self.terrains = terrain_catalog(self.fixed_cases if terrain_templates is None else terrain_templates)
        self._terrain_ids = {t: i for i, t in enumerate(self.terrains)}
        self._origins = geometry.atlas_origins(self.terrains)
        self.origins = torch.as_tensor(self._origins, dtype=torch.float32, device=device)
        cfg = env_cfg(self.num_envs, self.seed)
        cfg.scene.terrain.terrain_generator = _generator(self.terrains, self._origins, self.seed)
        self.physics = ManagerBasedRlEnv(cfg, str(device))
        self.cfg = self.physics.cfg
        self.sim, self.scene, self.action_manager = self.physics.sim, self.physics.scene, self.physics.action_manager
        self.robot = self.scene['robot']
        self.action_term = self.action_manager.get_term('joint_pos')
        names = [f'{leg}_{joint}_joint' for leg in FOOT_ORDER for joint in ('hip', 'thigh', 'calf')]
        self.joint_ids, _ = self.robot.find_joints(names, preserve_order=True)
        self.foot_ids, _ = self.robot.find_sites(list(FOOT_ORDER), preserve_order=True)
        if self.action_term._target_ids.tolist() != list(self.joint_ids):
            raise RuntimeError('action order differs from S1')
        self._bind_geometry()
        self.sim.expand_model_fields(('geom_size', 'geom_rbound', 'geom_aabb'))
        self.filter = ContactFilter(self.num_envs, self.device)
        self.touchdowns = TouchdownEvents(self.num_envs, self.device)
        self.episode_tensor = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._initial_seeds = torch.zeros_like(self.episode_tensor)
        self._terrain_seeds = torch.zeros_like(self.episode_tensor)
        self._terrain_pool_indices = torch.full_like(self.episode_tensor, -1)
        self.airtime = AirtimeTracker(self.num_envs, self.device)
        self.v2_rewards = None
        if training_profile in ('recovery-v2', 'recovery-v3') and self.fixed_cases is None:
            from .rewards import V2RewardState, V3RewardState
            reward_state = V3RewardState if training_profile == 'recovery-v3' else V2RewardState
            self.v2_rewards = reward_state(self.num_envs, self.device)
        self.widths = torch.full((self.num_envs,), .8, device=self.device)
        self.tile_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.command = torch.zeros(self.num_envs, 3, device=self.device)
        self.request = torch.zeros_like(self.command)
        self.states, self.current_cases, self.metrics = ([None]*self.num_envs for _ in range(3))
        self.g_level = torch.ones(self.num_envs, device=self.device)
        self.previous_qdot = torch.zeros(self.num_envs, 12, device=self.device)
        self.terminal_done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.terminal_records = {}
        self.contact_state = {k: torch.zeros(self.num_envs, 4, device=self.device, dtype=torch.bool)
                              for k in ('contact_raw', 'reward_contact', 'safe_support')}
        self.history_cache = ProprioHistory(self.num_envs, self.device)
        self.map_cache = (EnvironmentHeightMap(self.num_envs, self.device, self.query_surface)
                          if perception == 'legacy' else None)
        self.perception_map = (None if perception == 'legacy' else
                               PerceptionMap(self.num_envs, self.device, self.query_surface))
        if self.perception_map is not None:
            self.perception_map.set_training_round(self.training_round)
        self._observation = None
        self._closed = False
        self.reset()

    def _allocate_roles(self):
        if self.fixed_cases is not None:
            self.roles = [c['task'] for c in self.fixed_cases]
            return
        counts = role_counts(self.num_envs, self.curriculum['stage'], training_profile=self.training_profile,
                             unlocks=self.curriculum.get('unlocks'))
        self.roles = [role for role, n in counts.items() for _ in range(n)]
        if self.training_profile == 'recovery-v3':
            from .curriculum_v3 import OLD_CURSORS, NEW_CURSORS
            for role in (*sorted(OLD_CURSORS), *NEW_CURSORS):
                self.role_cursors.setdefault(role, 0)
        if self.training_profile == 'recovery-v2':
            for role in counts:
                self.role_cursors.setdefault(role, 0)

    def _bind_geometry(self):
        import mujoco
        model = self.sim.mj_model
        terrain_body = model.body('terrain').id
        terrain_ids = np.flatnonzero(model.geom_bodyid == terrain_body)
        def locate(kind, expected, size=None):
            # TerrainGenerator deliberately rewrites all names to terrain_N.
            # Bind the actual compiled geometry by its unique physical pose.
            matches = [int(g) for g in terrain_ids
                       if model.geom_type[g] == kind
                       and np.allclose(model.geom_pos[g], expected, rtol=0, atol=1e-5)
                       and (size is None or np.allclose(model.geom_size[g], size, rtol=0, atol=1e-5))]
            if len(matches) != 1:
                raise RuntimeError(f'missing or duplicate collision geom at {expected}: {matches}')
            return matches[0]
        scene = np.full(model.ngeom, -1, dtype=np.int64)
        top = np.zeros(model.ngeom)
        hfield = np.zeros(model.ngeom, dtype=bool)
        tread = np.full(model.ngeom, -1, dtype=np.int64)
        platform = np.zeros(model.ngeom)
        self.platform_geom, self.primitive_geom, self.heightfield_geom = {}, {}, {}
        self._terrain_hashes = {}
        for tid, t in enumerate(self.terrains):
            evidence = dict(terrain=asdict(t), origin=self._origins[tid].tolist(),
                            box_source_sha256=case_module.digest([asdict(p) for p in geometry.boxes(t)]))
            for p in geometry.boxes(t):
                expected = np.asarray(p.center)+self._origins[tid]
                gid = locate(mujoco.mjtGeom.mjGEOM_BOX, expected, p.half)
                if not np.allclose(model.geom_pos[gid], expected, atol=1e-5) or not np.allclose(model.geom_size[gid], p.half, atol=1e-5):
                    raise RuntimeError('collision pose does not match map geometry')
                scene[gid], top[gid], tread[gid] = tid, p.top, p.tread
                self.primitive_geom[(tid, p.name)] = gid
                if p.name == 'platform':
                    platform[gid] = 1.
                    self.platform_geom[tid] = gid
            hf = geometry.heightfield(t)
            if hf is not None:
                minimum = float(hf.heights.min())
                expected = np.asarray(((hf.x0+hf.x1)/2, (hf.y0+hf.y1)/2, minimum))+self._origins[tid]
                gid = locate(mujoco.mjtGeom.mjGEOM_HFIELD, expected)
                scene[gid], hfield[gid], tread[gid] = tid, True, 0
                self.heightfield_geom[tid] = gid
                hid = int(model.geom_dataid[gid])
                expected_size = ((hf.x1-hf.x0)/2, (hf.y1-hf.y0)/2,
                                 max(float(hf.heights.max())-minimum, 1e-6), .1)
                if not np.allclose(model.hfield_size[hid], expected_size, rtol=0, atol=1e-6):
                    raise RuntimeError('compiled heightfield dimensions differ from query source')
                adr, rows, cols = int(model.hfield_adr[hid]), int(model.hfield_nrow[hid]), int(model.hfield_ncol[hid])
                compiled = model.hfield_data[adr:adr+rows*cols].reshape(rows, cols)*model.hfield_size[hid, 2]+model.geom_pos[gid, 2]
                if compiled.shape != hf.heights.shape or not np.allclose(compiled, hf.heights, atol=2e-6):
                    raise RuntimeError('compiled heightfield and query source differ')
                evidence.update(source_heightfield_sha256=hf.digest,
                    compiled_heightfield_sha256=hashlib.sha256(compiled.astype('<f4').tobytes()).hexdigest(),
                    heightfield_shape=list(compiled.shape), max_surface_slope=hf.max_slope)
            self._terrain_hashes[str(tid)] = evidence
        if int((model.geom_bodyid == terrain_body).sum()) != int((scene >= 0).sum()):
            raise RuntimeError('unaccounted collision geometry')
        self.contacts = ActualContacts(self.sim, scene, top, hfield, tread, platform, self.device)

    def _new_case(self, i):
        if self.fixed_cases is not None:
            return copy.deepcopy(self.fixed_cases[i])
        role = self.roles[i]
        index = self.role_cursors[role]
        self.role_cursors[role] += 1
        if self.training_profile == 'recovery-v3' and role in ('LATERAL', 'TURN'):
            # A slot keeps its direction even when the opposite side resets
            # faster. Rotate commands and seed combinations per side.
            side = ('TURN_' if role == 'TURN' else '') + ('LEFT' if i % 2 == 0 else 'RIGHT')
            index = 2 * self.role_cursors[side] + i % 2
            self.role_cursors[side] += 1
        return case_module.training_case(role, self.curriculum['stage'], self.curriculum['level'], self.rng, index,
            training_profile=self.training_profile, training_round=self.training_round,
            motor_level=self.curriculum.get('motor_level', 0),
            skill_levels=self.curriculum.get('skill_levels'), unlocks=self.curriculum.get('unlocks'))

    def _reset_ids(self, ids):
        from .evaluation import EpisodeMetrics
        from src.tasks.velocity.v07.events import euler_heading
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        if not ids.numel():
            return
        self.sim.reset(ids); self.scene.reset(ids); self.action_manager.reset(ids)
        root = self.robot.data.default_root_state[ids].clone()
        root[:, 3:] = 0.; root[:, 3] = 1.
        joint = self.robot.data.default_joint_pos[ids].clone()
        tids, widths, xy, clearances, yaws, offsets, commands, requests = ([] for _ in range(8))
        initial_seeds, terrain_seeds, pool_indices = [], [], []
        for j, i in enumerate(ids.tolist()):
            case = self._new_case(i)
            terrain = geometry.terrain_from_case(case, canonical_width=True)
            if terrain not in self._terrain_ids:
                raise ValueError(f'case has an uncompiled collision terrain {terrain}')
            tid = self._terrain_ids[terrain]
            tids.append(tid)
            self.current_cases[i] = case
            seed = int(case.get('seed', 0))
            initial_seeds.append(seed if seed < 2**63 else seed-2**64)
            terrain_seeds.append(int(case['terrain']['terrain_seed']))
            pool = (case_module.training_seed_pool(case['terrain'])
                    if terrain.kind in ('rough', 'chain') else ())
            pool_indices.append(pool.index(terrain_seeds[-1]) if terrain_seeds[-1] in pool else -1)
            self.episode_ids[i] += 1
            widths.append(float(case['terrain'].get('width', .8)))
            x, y = float(case.get('spawn_x', 0.)), float(case.get('spawn_y', 0.))
            xy.append((x, y)); clearances.append(float(case.get('clearance', .4)))
            yaws.append(float(case.get('spawn_yaw', case.get('yaw', 0.))))
            offsets.append(case.get('initial_joint_offsets', [0.]*12))
            self.states[i] = TaskState(case)
            commands.append(self.states[i].command); requests.append(self.states[i].request)
            self.metrics[i] = EpisodeMetrics(case)
            self.terminal_records.pop(i, None)
        tids = torch.tensor(tids, dtype=torch.long, device=self.device)
        self.tile_ids[ids] = tids
        self._initial_seeds[ids] = torch.tensor(initial_seeds, device=self.device)
        self._terrain_seeds[ids] = torch.tensor(terrain_seeds, device=self.device)
        self._terrain_pool_indices[ids] = torch.tensor(pool_indices, device=self.device)
        self.episode_tensor[ids] = torch.tensor([self.episode_ids[i] for i in ids.tolist()], device=self.device)
        self.widths[ids] = torch.tensor(widths, device=self.device)
        points = torch.tensor(xy, device=self.device)+self.origins[tids, :2]
        z, valid = self.query_surface(points, tids, env_ids=ids)
        if not bool(valid.all()):
            raise ValueError('case spawn lies outside its real surface')
        root[:, :2] = points
        root[:, 2] = z+torch.tensor(clearances, device=self.device)
        yaw = torch.tensor(yaws, device=self.device)
        root[:, 3], root[:, 6] = (yaw/2).cos(), (yaw/2).sin()
        joint[:, self.joint_ids] += torch.tensor(offsets, device=self.device)
        self.command[ids] = torch.tensor(commands, device=self.device)
        self.request[ids] = torch.tensor(requests, device=self.device)
        for tid, gid in self.platform_geom.items():
            chosen = ids[self.tile_ids[ids] == tid]
            if chosen.numel():
                geometry.update_platform_width(self.sim.model, chosen, gid, self.widths[chosen])
        self.robot.write_root_state_to_sim(root, ids)
        self.robot.write_joint_state_to_sim(joint, torch.zeros_like(joint), env_ids=ids)
        self.contacts.reset(ids); self.filter.reset(ids); self.airtime.reset(ids)
        self.touchdowns.reset(ids)
        if self.v2_rewards is not None:
            self.v2_rewards.reset(ids)
        for value in self.contact_state.values():
            value[ids] = 0
        self.previous_qdot[ids] = 0
        self.terminal_done[ids] = False
        self.scene.write_data_to_sim(); self.sim.forward(); self.sim.sense()
        self.history_cache.reset(self._proprio(), ids)
        yaw = euler_heading(self.robot.data.root_link_quat_w)[2]
        if self.perception_map is None:
            self.map_cache.reset(self.robot.data.root_link_pos_w, yaw, self.tile_ids, ids)
        else:
            indices = ids.tolist()
            self.perception_map.reset(ids, [self.current_cases[i] for i in indices],
                [self.episode_ids[i] for i in indices], self.robot.data.root_link_pos_w, yaw,
                self.tile_ids, self.control_steps)
        feet = self.robot.data.site_pos_w[:, self.foot_ids]-self.origins[self.tile_ids, None]
        self.g_level[ids] = ((feet[ids, :, 0] < 0).all(-1) & (feet[ids, :, 0] >= -2).all(-1) &
                             (feet[ids, :, 1].abs() <= 2).all(-1)).float()

    def reset(self):
        self._reset_ids(torch.arange(self.num_envs, device=self.device))
        self._build_observation(False)
        return self.observe()

    def query_surface(self, points, tile_ids, env_ids=None):
        if env_ids is None:
            if len(points) != self.num_envs:
                raise ValueError('partial map queries need explicit world ids')
            env_ids = torch.arange(self.num_envs, device=self.device)
        width = self.widths[env_ids]
        out = torch.zeros(points.shape[:-1], device=points.device, dtype=points.dtype)
        valid = torch.zeros_like(out, dtype=torch.bool)
        for tid, t in enumerate(self.terrains):
            mask = tile_ids == tid
            if bool(mask.any()):
                z, v = geometry.query_map(points[mask]-self.origins[tid, :2], t, width[mask])
                out[mask], valid[mask] = z, v
        return out, valid

    def _proprio(self):
        d = self.robot.data
        return torch.cat((d.root_link_ang_vel_b, d.projected_gravity_b, self.command,
            d.joint_pos[:, self.joint_ids]-d.default_joint_pos[:, self.joint_ids],
            d.joint_vel[:, self.joint_ids], self.action_manager.action), -1)

    def _route_enabled(self):
        return torch.tensor([c['task'] in ('UP', 'DOWN', 'CHAIN') or c['terrain']['kind'] == 'platform'
                             for c in self.current_cases], device=self.device)

    def _task_context(self):
        rows = []
        for state, metric in zip(self.states, self.metrics, strict=True):
            # After a phase boundary, metric.segment still describes the previous action.
            segment = metric.segment
            if segment is None and metric.finished is not None and metric.segments:
                segment = metric.segments[-1]
            streak = segment['stable_streak'] if segment and segment['phase'] == state.phase else 0
            rows.append(_PHASE_ONE_HOT[state.phase] + (
                state.step / state.max_steps, state.phase_steps / state.max_steps,
                state.band_next / max(1, len(state.bands)), bool(metric.reasons), min(streak / 25, 1.)))
        return torch.tensor(rows, dtype=torch.float32, device=self.device)

    def _build_observation(self, advance):
        from src.tasks.velocity.v07.events import euler_heading
        from mjlab.utils.lab_api.math import quat_apply_inverse
        d = self.robot.data
        prop = self._proprio()
        yaw = euler_heading(d.root_link_quat_w)[2]
        if advance:
            self.history_cache.update(prop)
            if self.perception_map is None:
                self.map_cache.update(d.root_link_pos_w, yaw, self.tile_ids)
            else:
                self.perception_map.update(d.root_link_pos_w, yaw, self.tile_ids, self.control_steps)
        feet = d.site_pos_w[:, self.foot_ids]
        h, valid = self.query_surface(feet[..., :2], self.tile_ids)
        clearance = torch.where(valid, feet[..., 2]-.032-h, 1.5).clamp(-.05, 1.5)
        force = quat_apply_inverse(d.root_link_quat_w[:, None].expand(-1, 4, -1).reshape(-1, 4),
                                   self.contacts.foot_force.reshape(-1, 3)).reshape(self.num_envs, 12)
        torque = self.sim.data.qfrc_actuator[:, self.robot.indexing.joint_v_adr][:, self.joint_ids]
        privileged = torch.cat((d.root_link_lin_vel_b, self.contact_state['contact_raw'].float(), force, clearance, torque), -1)
        local = d.root_link_pos_w-self.origins[self.tile_ids]
        route = torch.stack(((local[:, 1]/.2).clamp(-4, 4), yaw.sin(), yaw.cos()), -1)
        neutral = torch.zeros_like(route); neutral[:, 2] = 1.
        route = torch.where(self._route_enabled()[:, None], route, neutral)
        native_map = (self.map_cache.map if self.perception_map is None else
                      self.perception_map.clean_observation(legacy=True))
        self._observation = dict(proprio=prop, history=self.history_cache.history,
                                heightmap=native_map, route_error=route, privileged=privileged)
        if self.training_profile != 'legacy':
            self._observation['task_context'] = self._task_context()
        if self.perception_map is not None:
            self._observation['full_heightmap'] = self.perception_map.clean_observation()
            snapshot = dict(self._observation, support_xy=self._support_xy(),
                base_position=d.root_link_pos_w, yaw=yaw, map_frame=self.perception_map.snapshot())
            full, _ = sample_cells(snapshot['map_frame'], snapshot['base_position'], yaw,
                                    self.perception_map.grid[None].expand(self.num_envs, -1, -1, -1))
            self._observation['published_heightmap'] = full.permute(0, 3, 1, 2).contiguous()
            self._observation.update(build_local_perception(snapshot, self._fpm_model, self.perception))
        if not all(torch.isfinite(x).all() for x in self._observation.values()):
            raise FloatingPointError('nonfinite observation')

    def observe(self):
        return {k: v.detach().clone() for k, v in self._observation.items()}

    def teacher_observe(self):
        return {k: self._observation[k].detach().clone() for k in NATIVE_KEYS}

    def _support_xy(self):
        from src.tasks.velocity.v07.events import euler_heading
        from mjlab.utils.lab_api.math import quat_apply_inverse
        d = self.robot.data
        relative_world = d.site_pos_w[:, self.foot_ids]-d.root_link_pos_w[:, None]
        q = d.root_link_quat_w
        feet_body = quat_apply_inverse(q[:, None].expand(-1, 4, -1).reshape(-1, 4),
                                      relative_world.reshape(-1, 3)).reshape(self.num_envs, 4, 3)
        return fk_in_yaw(feet_body, q, euler_heading(q)[2])

    def set_training_round(self, number):
        self.training_round = int(number)
        if self.training_round < 0:
            raise ValueError('negative training round')
        if self.perception_map is not None:
            self.perception_map.set_training_round(self.training_round)

    def configure_perception(self, state):
        arm = state['arm']
        if arm not in ('legacy', 'full', 'heuristic', 'fpm'):
            raise ValueError('unknown perception architecture')
        if arm == 'legacy' and self.perception_map is not None:
            raise ValueError('cannot change an R4 environment back to legacy mid-session')
        if self.perception_map is None and arm != 'legacy':
            if self.control_steps:
                raise ValueError('configure R4 perception before the first physical control step')
            from src.tasks.velocity.v07.events import euler_heading
            self.perception_map = PerceptionMap(self.num_envs, self.device, self.query_surface)
            self.perception_map.set_training_round(self.training_round)
            ids = torch.arange(self.num_envs, device=self.device)
            self.perception_map.reset(ids, self.current_cases, self.episode_ids,
                self.robot.data.root_link_pos_w, euler_heading(self.robot.data.root_link_quat_w)[2],
                self.tile_ids, self.control_steps)
            self.map_cache = None
        self.perception = arm
        self._fpm_model = state.get('fpm')
        self._perception_state = {k: state.get(k) for k in ('arm', 'alpha', 'version', 'fpm_hash', 'contract')}
        if 'training_round' in state:
            self.set_training_round(state['training_round'])
        self._build_observation(False)

    def set_fpm(self, predictor, version, fpm_hash='', contract='r4'):
        self.configure_perception(dict(self._perception_state, arm='fpm', fpm=predictor,
                                       version=version, fpm_hash=fpm_hash, contract=contract))

    def fpm_snapshot(self):
        from src.tasks.velocity.v07.events import euler_heading
        def tensor(values):
            return torch.tensor(values, dtype=torch.long, device=self.device)
        identity = case_module.digest(dict(perception=self._perception_state, curriculum=self.curriculum))
        return dict(proprio=self._observation['proprio'].detach().clone(),
            history=self._observation['history'].detach().clone(),
            base_position=self.robot.data.root_link_pos_w.detach().clone(),
            yaw=euler_heading(self.robot.data.root_link_quat_w)[2].detach().clone(),
            support_xy=(self._observation['support_xy'] if 'support_xy' in self._observation
                        else self._support_xy()).detach().clone(), episode_id=self.episode_tensor.clone(),
            physics_step_id=torch.full_like(self.episode_tensor, self.physics_step_id),
            request=self.request.detach().clone(), task=[c['task'] for c in self.current_cases],
            phase=[s.phase for s in self.states], terrain_kind=[c['terrain']['kind'] for c in self.current_cases],
            terrain_seed=self._terrain_seeds.clone(),
            terrain_pool_index=self._terrain_pool_indices.clone(), initial_seed=self._initial_seeds.clone(),
            history_steps=tensor([s.step for s in self.states]), perception_version=identity)

    def shadow_snapshot(self, env_ids=None):
        from src.tasks.velocity.v07.events import euler_heading
        if self.perception_map is None:
            raise ValueError('shadow snapshots require explicit R4 perception')
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else torch.as_tensor(env_ids, device=self.device)
        result = {k: v[ids].detach().clone() for k, v in self._observation.items()}
        result.update(base_position=self.robot.data.root_link_pos_w[ids].detach().clone(),
            yaw=euler_heading(self.robot.data.root_link_quat_w)[2][ids].detach().clone(),
            support_xy=self._observation['support_xy'][ids].detach().clone(), map_frame=self.perception_map.snapshot(ids))
        return result

    @staticmethod
    def local_perception_for(snapshot, fpm=None, arm='fpm'):
        return build_local_perception(snapshot, fpm, arm)

    def teacher_cases(self):
        return [dict(c, phase=s.phase, teacher_domain=None if c['task'] == 'CHAIN' else
                     case_module.qualification_domain(c)) for c, s in zip(self.current_cases, self.states)]

    def metadata(self):
        return dict(task=[c['task'] for c in self.current_cases], phase=[s.phase for s in self.states],
                    case=[c['case_sha256'] for c in self.current_cases], episode=list(self.episode_ids),
                    control_step=[s.step for s in self.states])

    @property
    def terrain_hashes(self):
        return dict(scenes=copy.deepcopy(self._terrain_hashes), worlds=[
            dict(world=i, scene=int(self.tile_ids[i]), platform_width=float(self.widths[i]),
                 case_sha256=c['case_sha256'], terrain_seed=c['terrain']['terrain_seed'])
            for i, c in enumerate(self.current_cases)])

    def _curriculum_config(self, curriculum):
        proposed = dict(curriculum)
        motor_level = proposed.pop('motor_level', 0)
        if proposed['stage'] not in ('A', 'B', 'C') or proposed['level'] not in (0, 1, 2, 3):
            raise ValueError('invalid curriculum')
        if type(motor_level) is not int or motor_level not in (0, 1):
            raise ValueError('invalid motor curriculum level')
        if self.training_profile in ('recovery-v2', 'recovery-v3'):
            if self.training_profile == 'recovery-v3':
                from .curriculum_v3 import validate_config
            else:
                from .curriculum_v2 import validate_config
            defaults = Curriculum(training_profile=self.training_profile)
            proposed.setdefault('skill_levels', defaults.skill_levels)
            proposed.setdefault('unlocks', defaults.unlocks)
            validate_config(proposed['skill_levels'], proposed['unlocks'])
            return copy.deepcopy(proposed)
        if self.training_profile == 'recovery-v1':
            proposed['motor_level'] = motor_level
        elif motor_level:
            raise ValueError('motor curriculum requires recovery-v1')
        return proposed

    def set_next_lesson_levels(self, skill_levels):
        # Existing episodes own their schedules. Only future _new_case calls
        # use the promoted difficulty, with the same terrain and role quotas.
        if self.training_profile not in ('recovery-v2', 'recovery-v3') or self.fixed_cases is not None:
            raise ValueError('in-place levels require V2 or V3 training worlds')
        self.curriculum = self._curriculum_config(dict(self.curriculum, skill_levels=skill_levels))

    def set_curriculum(self, stage, level=0, motor_level=0, *, skill_levels=None, unlocks=None):
        values = dict(stage=stage, level=level, motor_level=motor_level)
        if skill_levels is not None:
            values['skill_levels'] = skill_levels
        if unlocks is not None:
            values['unlocks'] = unlocks
        proposed = self._curriculum_config(stage if isinstance(stage, dict) else values)
        if proposed == self.curriculum:
            return
        if self.fixed_cases is not None:
            raise ValueError('cannot change curriculum of a frozen case suite')
        self.curriculum = proposed
        self._allocate_roles()
        # V3 changes only the plan consulted at the next natural reset.
        if self.training_profile != 'recovery-v3':
            self.reset()

    def state_dict(self):
        return dict(schema='a2-multiskill-environment-v1', rng=self.rng.getstate(),
                    curriculum=dict(self.curriculum), role_cursors=dict(self.role_cursors),
                    episode_ids=list(self.episode_ids), control_steps=self.control_steps,
                    physics_step_id=self.physics_step_id, perception=self.perception,
                    training_round=self.training_round, training_profile=self.training_profile,
                    reset_geometry='eight-frozen-training-seeds-reset-fixed-width-v1')

    def load_state_dict(self, state):
        if state.get('schema') != 'a2-multiskill-environment-v1' or len(state['episode_ids']) != self.num_envs:
            raise ValueError('incompatible environment resume identity')
        if state.get('training_profile', 'legacy') != self.training_profile:
            raise ValueError('environment training profile differs from resume identity')
        if self.training_profile == 'recovery-v2' and not {'skill_levels', 'unlocks'} <= state['curriculum'].keys():
            raise ValueError('missing V2 sampler state')
        if self.training_profile == 'recovery-v3':
            from .curriculum_v3 import validate_sampler
            validate_sampler(state, self.num_envs)
        self.curriculum = self._curriculum_config(state['curriculum'])
        self.rng.setstate(state['rng'])
        self.role_cursors = dict(state['role_cursors'])
        self._allocate_roles()
        self.episode_ids = list(state['episode_ids'])
        self.control_steps = int(state['control_steps'])
        self.physics_step_id = int(state.get('physics_step_id', self.control_steps*4))
        self.touchdowns.last_physics_step = self.physics_step_id
        if state.get('perception', 'legacy') != self.perception:
            raise ValueError('environment perception differs from resume identity')
        self.set_training_round(state.get('training_round', 0))
        return self.reset()

    def configure_render_model(self, model, env_id=0):
        if not 0 <= env_id < self.num_envs:
            raise IndexError(env_id)
        for gid in self.platform_geom.values():
            size = self.sim.model.geom_size[env_id, gid].detach().cpu().numpy()
            model.geom_size[gid] = size
            model.geom_rbound[gid] = np.linalg.norm(size)
            model.geom_aabb.reshape(model.ngeom, 2, 3)[gid, 1] = size
        return model

    def model_for_render(self, env_id=0):
        return self.configure_render_model(copy.copy(self.sim.mj_model), env_id)

    def close(self):
        if not self._closed:
            self.physics.close()
            # Heightfield tensors are module-cached to avoid per-step host
            # transfers.  Evaluation creates many isolated worlds in turn;
            # release those device copies when the owning simulation closes.
            geometry._hf_tensor.cache_clear()
            self._closed = True

    def _advance_task(self, i, row):
        out = self.states[i].advance(row)
        out['physical_failure'] = bool(row['failure'])
        out['task_completed'] = out['success']
        row.update({key: out[key] for key in ('physical_failure', 'task_completed', 'top_event',
                                              'bottom_event', 'failure', 'timeout', 'support_band_index')})
        self.metrics[i].update(row)
        if not out['done']:
            return out, None

        grade = self.metrics[i].finish(completed=out['task_completed'])
        if not grade['valid']:
            raise RuntimeError(f'invalid physical trace env={i} case={grade["case_sha256"]}: {grade["invalid_reasons"]}')
        out['success'] = grade['passed']
        out['failure'] = not out['success']
        record = dict(grade, env_id=i, episode=self.episode_ids[i], success=out['success'],
                      failure=out['failure'], quality=grade)
        return out, record

    @torch.no_grad()
    def step(self, actions):
        from src.tasks.velocity.v07.events import euler_heading
        from mjlab.utils.lab_api.math import quat_apply_inverse
        from .evaluation import frame_rows
        if actions.shape != (self.num_envs, 12) or not torch.isfinite(actions).all():
            raise FloatingPointError('invalid policy actions')
        d = self.robot.data
        origin = self.origins[self.tile_ids]
        before_position = (d.root_link_pos_w-origin).clone()
        action_yaw = euler_heading(d.root_link_quat_w)[2].clone()
        previous = self.action_manager.action.clone()
        command, request = self.command.clone(), self.request.clone()
        phase = [s.phase for s in self.states]
        metadata = self.metadata()
        padding = self.terminal_done.clone()
        up_task = torch.tensor([c['task'] == 'UP' for c in self.current_cases], device=self.device)
        chain_task = torch.tensor([c['task'] == 'CHAIN' for c in self.current_cases], device=self.device)
        route_enabled = self._route_enabled()
        g_level = self.g_level.clone()
        cruise = torch.tensor([p in MOVING_PHASES for p in phase], device=self.device)
        hold_phase = torch.tensor([p in ('HOLD', 'STAND') for p in phase], device=self.device)
        climb = torch.tensor([p == 'CLIMB' for p in phase], device=self.device)
        actions = torch.where(padding[:, None], torch.zeros_like(actions), actions)
        self.action_manager.process_action(actions)
        actual = self.action_manager.action.clone()
        body_hit = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        long_hit = torch.zeros_like(body_hit)
        density = torch.zeros(self.num_envs, device=self.device)
        touchdown_events = []
        for _ in range(4):
            self.physics._sim_step_counter += 1
            self.action_manager.apply_action(); self.scene.write_data_to_sim()
            self.sim.step(); self.sim.forward(); self.scene.update(dt=PHYSICS_DT)
            self.contacts.sample(self.tile_ids, physics_dt=PHYSICS_DT)
            self.physics_step_id += 1
            touchdown_events.append(self.touchdowns.update(self.contacts.touchdown_sample,
                                                           self.physics_step_id, self.episode_tensor))
            body_hit |= (self.contacts.link_force[:, self.contacts.body_link_mask].norm(dim=-1) > 0).any(-1)
            long_hit |= (self.contacts.nonfoot_duration >= .1-1e-6).any(-1)
            density += contact_severity(self.contacts.link_force, self.contacts.nonfoot_duration)/4
        self.contacts.sample(self.tile_ids)
        self.sim.sense()
        self.control_steps += 1
        self.physics.common_step_counter += 1
        if not torch.isfinite(self.sim.data.qpos).all() or not torch.isfinite(self.sim.data.qvel).all():
            raise FloatingPointError('nonfinite physics state')
        d = self.robot.data
        local = d.root_link_pos_w-origin
        feet = d.site_pos_w[:, self.foot_ids]
        feet_local = feet-origin[:, None]
        roll, pitch, yaw = euler_heading(d.root_link_quat_w)
        base_h, base_valid = self.query_surface(d.root_link_pos_w[:, :2], self.tile_ids)
        foot_h, foot_valid = self.query_surface(feet[..., :2], self.tile_ids)
        inside = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device)
        bounds = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        top_condition = torch.zeros_like(bounds)
        foot_stairs = torch.zeros_like(inside)
        on_rough = torch.zeros_like(bounds)
        expected_h = torch.zeros(self.num_envs, device=self.device)
        query_normal = torch.zeros(self.num_envs, 3, device=self.device); query_normal[:, 2] = 1.
        landing_height, landing_valid = foot_h.clone(), foot_valid.clone()
        support_h = self.contacts.point[..., 2]
        world_command = yaw_to_world(command[:, :2], action_yaw)
        for tid, terrain in enumerate(self.terrains):
            mask = self.tile_ids == tid
            if not bool(mask.any()):
                continue
            points = feet_local[mask, :, :2]
            inside[mask] = geometry.safe_top(points, support_h[mask], terrain, self.widths[mask])
            bounds[mask] = geometry.corridor(local[mask, :2], terrain, self.widths[mask])
            expected_h[mask] = geometry.route_height(local[mask, 0], terrain)
            if terrain.kind in ('rough', 'slope', 'chain'):
                _, hvalid, normal = geometry.query_heightfield(local[mask, :2], terrain)
                query_normal[mask] = torch.where(hvalid[:, None], normal, query_normal[mask])
                on_rough[mask] = hvalid
                if terrain.kind in ('rough', 'slope'):
                    expected_h[mask] = base_h[mask]
            h, v = geometry.query_landing(points, terrain,
                world_command[mask, None].expand(-1, 4, -1), self.widths[mask])
            landing_height[mask], landing_valid[mask] = h, v
            if terrain.kind in ('stairs', 'chain'):
                f, high = terrain.front, terrain.top
                inset = ((points[..., 0] >= f+.042) & (points[..., 0] <= f+14-.042) &
                         (points[..., 1].abs() <= self.widths[mask, None]/2-.042))
                top_condition[mask] = (inset.all(-1) & (feet_local[mask, :, 2]-.032 >= high-.02).all(-1) &
                                       ((self.contacts.platform_force[mask] > 5.).sum(-1) >= 2))
                foot_stairs[mask] = (foot_valid[mask] & (foot_h[mask] > 0) & (foot_h[mask] <= high) &
                                    (points[..., 0] >= 0) & (points[..., 0] < f))
        self.contact_state = self.filter.update(self.contacts.foot_force, self.contacts.upward, inside)
        upward = self.contacts.upward
        supported = upward > 5.
        weights = torch.where(supported, upward, 0.)
        normal_sum = (self.contacts.normal*weights[..., None]).sum(1)
        contact_normal = normal_sum/normal_sum.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        normal = torch.where((weights.sum(-1) > 5.)[:, None], contact_normal, query_normal)
        anchor = (self.contacts.point*weights[..., None]).sum(1)/weights.sum(-1).clamp_min(1e-9)[:, None]
        fallback = d.root_link_pos_w.clone(); fallback[:, 2] = base_h
        anchor = torch.where((weights.sum(-1) > 5.)[:, None], anchor, fallback)
        plane_clearance = ((d.root_link_pos_w-anchor)*normal).sum(-1)
        clearance = torch.where(on_rough, plane_clearance, d.root_link_pos_w[:, 2]-base_h)
        plane_gravity = quat_apply_inverse(d.root_link_quat_w, -normal)
        rel_roll = torch.atan2(-plane_gravity[:, 1], -plane_gravity[:, 2])
        rel_pitch = torch.atan2(plane_gravity[:, 0], -plane_gravity[:, 2])
        relative_attitude = torch.stack((rel_roll, rel_pitch), -1)*180/math.pi
        fv = d.site_lin_vel_w[:, self.foot_ids]
        tangent = (fv-(fv*normal[:, None]).sum(-1, keepdim=True)*normal[:, None]).norm(dim=-1)
        attitude_ok = torch.where(on_rough,
            (relative_attitude.abs().amax(-1) <= 10.) & (roll.abs() <= math.radians(20)) & (pitch.abs() <= math.radians(20)),
            (roll.abs() <= math.radians(10)) & (pitch.abs() <= math.radians(10)))
        stable = ((d.root_link_lin_vel_w.norm(dim=-1) <= .05) & (d.root_link_ang_vel_w.norm(dim=-1) <= .25) &
                  attitude_ok & (clearance >= torch.where(on_rough, .28, .30)) &
                  self.contact_state['safe_support'].all(-1) & (tangent.mean(-1) <= .05))
        physical_failure = (body_hit | long_hit | (roll.abs() > math.radians(70)) | (pitch.abs() > math.radians(70)) |
                            (d.root_link_pos_w[:, 2] < expected_h-.5) | ~bounds)
        bottom_contact = (self.contacts.bottom_force > 5.) & (feet_local[..., 0] < 0)
        approach_level = ((feet_local[..., 0] < 0).all(-1) & (feet_local[..., 0] >= -2).all(-1) &
                          (feet_local[..., 1].abs() <= 2).all(-1))
        v_yaw_xy = world_to_yaw(d.root_link_lin_vel_w, action_yaw)
        v_yaw = torch.cat((v_yaw_xy, d.root_link_lin_vel_w[:, 2:3]), -1)
        frame = dict(phase=phase, command=command, request=request, position=local.clone(),
            action_yaw=action_yaw, yaw=yaw.clone(), yaw_error=action_yaw,
            route_lateral=before_position[:, 1], v_body=v_yaw, v_world=d.root_link_lin_vel_w.clone(),
            angular_velocity=d.root_link_ang_vel_w.clone(), yaw_rate=d.root_link_ang_vel_w[:, 2].clone(),
            roll_deg=roll*180/math.pi, pitch_deg=pitch*180/math.pi, relative_attitude_deg=relative_attitude,
            clearance=clearance, safe_support=self.contact_state['safe_support'].clone(),
            foot_tangent_speed=tangent, stable=stable, on_rough=on_rough,
            top_condition=top_condition, foot_position_local=feet_local.clone(),
            support_tread_index=self.contacts.tread.clone(), foot_bottom_contact=bottom_contact,
            planar=approach_level, failure=physical_failure.clone(), timeout=torch.zeros_like(physical_failure),
            top_event=torch.zeros_like(physical_failure), bottom_event=torch.zeros_like(physical_failure),
            padding=padding, platform_width=self.widths.clone())
        rows = frame_rows(frame, self.num_envs)
        episodes, tops, bottoms, stops, dones, failures, timeouts, successes = [], [], [], [], [], [], [], []
        commands, requests, task_completions = [], [], []
        band_rewards = [] if self.training_profile != 'legacy' else None
        if self.v2_rewards is not None:
            # Save action-time segment fields before advance() can switch commands.
            v2_context = dict(
                skill_level=torch.tensor([c.get('skill_level', 4) for c in self.current_cases], device=self.device),
                segment_index=torch.tensor([s.segment_index for s in self.states], device=self.device),
                in_ramp=torch.tensor([s.in_ramp for s in self.states], device=self.device))
            frame.update(v2_context)
        for i, state in enumerate(self.states):
            if rows[i]['padding']:
                tops.append(False); bottoms.append(False); stops.append(False); dones.append(False)
                failures.append(False); timeouts.append(False); successes.append(False); task_completions.append(False)
                if band_rewards is not None:
                    band_rewards.append(0.)
                commands.append([0., 0., 0.]); requests.append([0., 0., 0.])
                continue
            out, record = self._advance_task(i, rows[i])
            if band_rewards is not None:
                band_rewards.append(out['descent_band_reward'])
            if record is not None:
                episodes.append(record); self.terminal_records[i] = copy.deepcopy(record)
            task_completions.append(out['task_completed'])
            tops.append(out['top_event'])
            bottoms.append(out['bottom_event'])
            stops.append(out['stop_event'])
            dones.append(out['done']); failures.append(out['failure']); timeouts.append(out['timeout']); successes.append(out['success'])
            commands.append([0., 0., 0.] if out['done'] and not self.auto_reset else state.command)
            requests.append([0., 0., 0.] if out['done'] and not self.auto_reset else state.request)
        tensor = lambda x: torch.tensor(x, dtype=torch.bool, device=self.device)
        done, failure, success = tensor(dones), tensor(failures), tensor(successes)
        task_completed = tensor(task_completions)
        top, bottom, stop = tensor(tops), tensor(bottoms), tensor(stops)
        self.command.copy_(torch.tensor(commands, device=self.device))
        self.request.copy_(torch.tensor(requests, device=self.device))
        self.terminal_done |= done
        self.g_level = approach_level.float()
        hard = torch.as_tensor(self.sim.mj_model.jnt_range[self.robot.indexing.joint_ids.cpu().numpy()],
                               dtype=torch.float32, device=self.device)[self.joint_ids]
        reward_frame = dict(frame, body_velocity=d.root_link_lin_vel_b.clone(), world_velocity=d.root_link_lin_vel_w.clone(),
            body_angular_velocity=d.root_link_ang_vel_b.clone(), post_yaw_error=yaw.clone(),
            projected_gravity=d.projected_gravity_b.clone(), g_level=g_level, base_z=d.root_link_pos_w[:, 2].clone(),
            base_surface_height=base_h, base_surface_valid=base_valid, q=d.joint_pos[:, self.joint_ids].clone(),
            q0=d.default_joint_pos[:, self.joint_ids], qdot=d.joint_vel[:, self.joint_ids].clone(),
            previous_qdot=self.previous_qdot, action=actual, previous_action=previous,
            q_applied=self.action_term._processed_actions.clone(), hard_limits=hard,
            contact_raw=self.contact_state['contact_raw'], reward_contact=self.contact_state['reward_contact'],
            foot_velocity=fv, foot_site_z=feet[..., 2], foot_surface_height=foot_h, foot_surface_valid=foot_valid,
            foot_is_stairs=foot_stairs, airtime_reward=self.airtime.update(self.contact_state['reward_contact'], cruise),
            local_y=local[:, 1], heading_speed=d.root_link_lin_vel_w[:, 0]*yaw.cos()+d.root_link_lin_vel_w[:, 1]*yaw.sin(),
            cruise=cruise, failure=failure, success=success, top=top & ~failure, bottom=bottom & ~failure, stop_event=stop & ~failure,
            delta_x=local[:, 0]-before_position[:, 0], delta_world=local-before_position,
            up_task=up_task, chain_task=chain_task, route_enabled=route_enabled,
            new_pitch_level=(~torch.tensor([p in ('CLIMB', 'DOWN') for p in phase], device=self.device)).float(),
            plane_gravity=plane_gravity, normal_velocity=(d.root_link_lin_vel_w*normal).sum(-1),
            hold_phase=hold_phase, climb_phase=climb, landing_height=landing_height, landing_valid=landing_valid,
            contact_density=density)
        if band_rewards is not None:
            reward_frame.update(recovery_training=tensor([c.get('suite') == 'train' for c in self.current_cases]),
                endpoint_task=up_task | chain_task | tensor([c['task'] == 'DOWN' for c in self.current_cases]),
                done=done, task_completed=task_completed, top=top, bottom=bottom, stop_event=stop,
                descent_band_reward=torch.tensor(band_rewards, dtype=torch.float32, device=self.device))
        if self.v2_rewards is not None:
            if self.training_profile == 'recovery-v3':
                reward_frame['motion_task'] = tensor([c['task'] in ('FLAT', 'ROUGH') for c in self.current_cases])
            self.v2_rewards.update(reward_frame)
            if self.training_profile == 'recovery-v3':
                for key in ('direction_active', 'direction_q', 'direction_mature', 'valid_support'):
                    frame[key] = reward_frame[key]
        reward, terms = compute_reward(reward_frame)
        reward = torch.where(padding, 0., reward)
        frame.update(top_event=top, bottom_event=bottom, failure=failure, timeout=tensor(timeouts),
                     physical_failure=physical_failure & ~padding, task_completed=task_completed,
                     support_band_index=torch.tensor([s.band_next-1 for s in self.states], device=self.device))
        self.previous_qdot = d.joint_vel[:, self.joint_ids].clone()
        self._build_observation(True)
        terminal = self.observe()
        info = dict(frame=frame, episodes=episodes, terminal_observation=terminal, metadata=metadata,
                    success=success, failure=failure, timeout=tensor(timeouts), physical_samples=self.num_envs,
                    reward_terms=terms)
        info['touchdown_events'] = {key: torch.cat([event[key] for event in touchdown_events])
                                    for key in touchdown_events[0]}
        info['fpm_done'] = done.clone()
        if self.auto_reset and bool(done.any()):
            self._reset_ids(done.nonzero().flatten())
            self._build_observation(False)
        return self.observe(), reward, (done if self.auto_reset else self.terminal_done.clone()), info
