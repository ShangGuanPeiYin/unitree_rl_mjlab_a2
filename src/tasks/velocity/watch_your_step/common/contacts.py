"""Sparse real-contact reduction for composite box/heightfield scenes.

No [world, foot, every-geom] tensor is needed.  Continuous route segments share
one scene id, so simultaneous contacts across a segment boundary are retained.
"""
from __future__ import annotations

import math
import numpy as np
import torch

FOOT_ORDER = ('FL', 'FR', 'RL', 'RR')


def touchdown_contacts(geom, world, point, normal, force, foot_lookup,
                       geom_scene, assigned_scenes):
    """Independent raw 200 Hz contact channel; no safe/top-face filter.

    Maximum positive vertical force selects a real contact point.  Exact ties
    choose the smallest terrain geom id and then lexicographically smallest xyz.
    """
    n, device = len(assigned_scenes)*4, force.device
    total = torch.zeros(n, device=device)
    load = torch.zeros_like(total)
    pieces = []
    for side in (0, 1):
        robot, ground = geom[:, side], geom[:, 1-side]
        sign = 1. if side == 1 else -1.
        foot = foot_lookup[robot]
        use = (foot >= 0) & (geom_scene[ground] >= 0) & (geom_scene[ground] == assigned_scenes[world])
        index = world[use]*4+foot[use]
        upward = (force[use, 2]*sign).clamp_min(0)
        total.index_add_(0, index, upward)
        support = (normal[use, 2]*sign > .5) & (upward > 0)
        index, upward = index[support], upward[support]
        load.index_add_(0, index, upward)
        pieces.append((index, upward, ground[use][support], point[use][support]))
    index = torch.cat([p[0] for p in pieces])
    upward = torch.cat([p[1] for p in pieces])
    geom_id = torch.cat([p[2] for p in pieces])
    positions = torch.cat([p[3] for p in pieces])
    maximum = torch.zeros(n, device=device)
    maximum.scatter_reduce_(0, index, upward, reduce='amax', include_self=True)
    selected = upward == maximum[index]
    sentinel = torch.iinfo(torch.long).max
    best_geom = torch.full((n,), sentinel, dtype=torch.long, device=device)
    best_geom.scatter_reduce_(0, index, torch.where(selected, geom_id, sentinel), reduce='amin', include_self=True)
    selected &= geom_id == best_geom[index]
    coordinate = []
    for axis in range(3):
        best = torch.full((n,), torch.inf, device=device)
        best.scatter_reduce_(0, index, torch.where(selected, positions[:, axis], torch.inf), reduce='amin', include_self=True)
        selected &= positions[:, axis] == best[index]
        coordinate.append(torch.where(torch.isfinite(best), best, 0.))
    return dict(total_upward=total.reshape(-1, 4), load_upward=load.reshape(-1, 4),
                point=torch.stack(coordinate, -1).reshape(-1, 4, 3),
                geom=torch.where(best_geom == sentinel, -1, best_geom).reshape(-1, 4))


class TouchdownEvents:
    """Four airborne physics steps arm; two loaded steps confirm first contact."""
    def __init__(self, num_envs, device='cpu'):
        self.device = torch.device(device)
        shape = (num_envs, 4)
        self.air = torch.zeros(shape, dtype=torch.long, device=device)
        self.loaded = torch.zeros_like(self.air)
        self.armed = torch.zeros(shape, dtype=torch.bool, device=device)
        self.first_step = torch.zeros_like(self.air)
        self.first_point = torch.zeros(*shape, 3, device=device)
        self.last_physics_step = -1

    def reset(self, ids):
        self.air[ids] = 0
        self.loaded[ids] = 0
        self.armed[ids] = False
        self.first_step[ids] = 0
        self.first_point[ids] = 0

    def update(self, sample, physics_step_id, episode_ids):
        if physics_step_id <= self.last_physics_step:
            raise RuntimeError('touchdown detector may update only once per new physics step')
        self.last_physics_step = int(physics_step_id)
        airborne = sample['total_upward'] < 2.
        self.air = torch.where(airborne, self.air+1, 0)
        self.armed |= self.air >= 4
        loaded = (sample['load_upward'] > 5.) & self.armed
        start = loaded & (self.loaded == 0)
        self.first_step[start] = int(physics_step_id)
        self.first_point[start] = sample['point'][start]
        self.loaded = torch.where(loaded, self.loaded+1, 0)
        fired = self.loaded >= 2
        world, foot = fired.nonzero(as_tuple=True)
        result = dict(world=world, foot=foot, position=self.first_point[world, foot].clone(),
                      first_step=self.first_step[world, foot].clone(),
                      confirmed_step=torch.full_like(world, int(physics_step_id)),
                      episode_id=episode_ids[world].clone())
        self.armed[fired] = False
        self.air[fired] = 0
        self.loaded[fired] = 0
        return result


def reduce_contacts(geom, world, point, normal, force, foot_lookup, nonfoot_lookup,
                    geom_scene, geom_top, geom_hfield, geom_tread, geom_platform,
                    assigned_scenes, num_links, *, links_only=False, geom_gravel=None):
    b, device = len(assigned_scenes), force.device
    links = torch.zeros(b*num_links, 3, device=device)
    if links_only:
        for side in (0, 1):
            rg, tg = geom[:, side], geom[:, 1-side]
            link = nonfoot_lookup[rg]
            valid = (geom_scene[tg] >= 0) & (geom_scene[tg] == assigned_scenes[world]) & (link >= 0)
            # Zero invalid contributions without dynamic GPU mask compaction.
            links.index_add_(0, world*num_links+link.clamp_min(0),
                             torch.where(valid[:, None], force if side else -force, 0.))
        return dict(link_force=links.reshape(b, num_links, 3))
    f = torch.zeros(b*4, 3, device=device)
    up = torch.zeros(b*4, device=device)
    platform = torch.zeros_like(up)
    bottom = torch.zeros_like(up)
    point_sum, normal_sum = torch.zeros_like(f), torch.zeros_like(f)
    found = torch.zeros(b*4, device=device, dtype=torch.bool)
    representative = torch.full((b*4,), -1, device=device, dtype=torch.long)
    largest = torch.zeros(b*4, device=device)
    records = []
    for robot_side in (0, 1):
        rg, tg = geom[:, robot_side], geom[:, 1-robot_side]
        sign = 1. if robot_side == 1 else -1.
        ff, nn = force*sign, normal*sign
        scene_ok = (geom_scene[tg] >= 0) & (geom_scene[tg] == assigned_scenes[world])
        foot = foot_lookup[rg]
        use = scene_ok & (foot >= 0)
        idx = world[use]*4+foot[use]
        f.index_add_(0, idx, ff[use])
        found[idx] = True
        # Gravel facets can reach atan(sqrt(2)*.08/.10) = 48.53 degrees.
        # Require an upward-facing facet and real upward force. Box rims,
        # vertical sides and non-gravel scenes retain the original test.
        facing = nn[:, 2] >= math.cos(math.pi/6)
        if geom_gravel is not None:
            facing |= geom_hfield[tg] & geom_gravel[tg] & (nn[:, 2] >= math.cos(math.radians(50)))
        top = use & facing & (
            geom_hfield[tg] | ((point[:, 2]-geom_top[tg]).abs() <= .005))
        top &= ff[:, 2] > 0
        ti = world[top]*4+foot[top]
        weights = ff[top, 2]
        up.index_add_(0, ti, weights)
        point_sum.index_add_(0, ti, point[top]*weights[:, None])
        normal_sum.index_add_(0, ti, nn[top]*weights[:, None])
        platform.index_add_(0, ti, weights*geom_platform[tg[top]])
        bottom.index_add_(0, ti, weights*(geom_tread[tg[top]] == 0))
        largest.scatter_reduce_(0, ti, weights, reduce='amax', include_self=True)
        records.append((ti, tg[top], weights))
        link = nonfoot_lookup[rg]
        use = scene_ok & (link >= 0)
        links.index_add_(0, world[use]*num_links+link[use], ff[use])
    for ti, tg, weights in records:
        # Equal maxima resolve by geom id, independent of collision buffer order.
        candidates = torch.where(weights == largest[ti], tg, -1)
        representative.scatter_reduce_(0, ti, candidates, reduce='amax', include_self=True)
    contact_normal = normal_sum/normal_sum.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    contact_point = point_sum/up.clamp_min(1e-9)[:, None]
    tread = torch.where(representative >= 0, geom_tread[representative.clamp_min(0)], -1)
    tread = torch.where(up > 5., tread, -1)
    return dict(foot_force=f.reshape(b, 4, 3), upward=up.reshape(b, 4),
                platform_force=platform.reshape(b, 4), bottom_force=bottom.reshape(b, 4),
                point=contact_point.reshape(b, 4, 3), normal=contact_normal.reshape(b, 4, 3),
                link_force=links.reshape(b, num_links, 3), found=found.reshape(b, 4),
                support_geom=representative.reshape(b, 4), tread=tread.reshape(b, 4))


class ActualContacts:
    def __init__(self, sim, geom_scene, geom_top, geom_hfield, geom_tread, geom_platform, device,
                 geom_gravel=None):
        import warp as wp
        self.sim, self.device = sim, torch.device(device)
        model, data = sim.mj_model, sim.wp_data
        names = [model.geom(i).name or '' for i in range(model.ngeom)]
        self.foot_lookup = torch.full((model.ngeom,), -1, dtype=torch.long, device=device)
        self.foot_geoms = []
        for k, leg in enumerate(FOOT_ORDER):
            matches = [i for i, name in enumerate(names) if name.endswith(leg+'_foot_collision')]
            if len(matches) != 1:
                raise ValueError(f'expected exactly one {leg} foot collision')
            self.foot_lookup[matches[0]] = k
            self.foot_geoms.append(matches[0])
        nonfoot = [i for i, name in enumerate(names) if 'collision' in name and int(self.foot_lookup[i]) < 0]
        bodies = sorted({int(model.geom_bodyid[i]) for i in nonfoot})
        self.link_names = [model.body(i).name for i in bodies]
        self.nonfoot_lookup = torch.full_like(self.foot_lookup, -1)
        for i in nonfoot:
            self.nonfoot_lookup[i] = bodies.index(int(model.geom_bodyid[i]))
        self.body_link_mask = torch.tensor([n.endswith('base_link') for n in self.link_names], device=device)
        if not self.body_link_mask.any():
            raise ValueError('missing monitored base collision')
        self.geom_scene = torch.as_tensor(geom_scene, dtype=torch.long, device=device)
        self.geom_top = torch.as_tensor(geom_top, dtype=torch.float32, device=device)
        self.geom_hfield = torch.as_tensor(geom_hfield, dtype=torch.bool, device=device)
        self.geom_gravel = (torch.as_tensor(geom_gravel, dtype=torch.bool, device=device)
                            if geom_gravel is not None else None)
        self.geom_tread = torch.as_tensor(geom_tread, dtype=torch.long, device=device)
        self.geom_platform = torch.as_tensor(geom_platform, dtype=torch.float32, device=device)
        with wp.ScopedDevice(str(device)):
            self.ids = wp.array(np.arange(data.contact.geom.shape[0], dtype=np.int32), dtype=wp.int32)
            self.forces = wp.zeros(self.ids.size, dtype=wp.spatial_vector)
        n = sim.num_envs
        self.nonfoot_duration = torch.zeros(n, len(bodies), device=device)
        self.foot_force = torch.zeros(n, 4, 3, device=device)
        self.link_force = torch.zeros(n, len(bodies), 3, device=device)
        self.found = torch.zeros(n, 4, dtype=torch.bool, device=device)
        self.upward = torch.zeros(n, 4, device=device)
        self.platform_force = torch.zeros_like(self.upward)
        self.bottom_force = torch.zeros_like(self.upward)
        self.point, self.normal = torch.zeros_like(self.foot_force), torch.zeros_like(self.foot_force)
        self.support_geom = torch.full((n, 4), -1, dtype=torch.long, device=device)
        self.tread = torch.full_like(self.support_geom, -1)

    def reset(self, ids):
        for key in ('nonfoot_duration', 'foot_force', 'link_force', 'found', 'upward',
                    'platform_force', 'bottom_force', 'point', 'normal'):
            getattr(self, key)[ids] = 0
        self.support_geom[ids] = -1
        self.tread[ids] = -1

    def sample(self, assigned_scenes, physics_dt=None, *, links_only=False, track_touchdown=True):
        import warp as wp
        import mujoco_warp as mjw
        data = self.sim.wp_data
        count = int(wp.to_torch(data.nacon)[0])
        if count > self.ids.size:
            raise RuntimeError('contact buffer overflow')
        self.forces.zero_()
        mjw.contact_force(self.sim.wp_model, data, self.ids, True, self.forces)
        valid = ((torch.arange(self.ids.size, device=self.device) < count) &
                 ((wp.to_torch(data.contact.type) & 1) != 0))
        if not track_touchdown:
            valid = valid.nonzero().flatten()
        raw = (wp.to_torch(data.contact.geom)[valid].long(),
               wp.to_torch(data.contact.worldid)[valid].long(), wp.to_torch(data.contact.pos)[valid],
               wp.to_torch(data.contact.frame)[valid, 0], wp.to_torch(self.forces)[valid, :3])
        result = reduce_contacts(*raw,
            self.foot_lookup, self.nonfoot_lookup, self.geom_scene, self.geom_top,
            self.geom_hfield, self.geom_tread, self.geom_platform, assigned_scenes, len(self.link_names),
            links_only=links_only, geom_gravel=self.geom_gravel)
        for key, value in result.items():
            setattr(self, key, value)
        if physics_dt is not None:
            if track_touchdown:
                self.touchdown_sample = touchdown_contacts(*raw, self.foot_lookup,
                                                           self.geom_scene, assigned_scenes)
            hit = self.link_force.norm(dim=-1) > 10.
            self.nonfoot_duration = torch.where(hit, self.nonfoot_duration+physics_dt, 0.)
        return self
