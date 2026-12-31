"""Bidirectional continuous stairs. One direction and one geometry per batch."""
import torch

from ..velocity.v07.events import euler_heading
from ..velocity.v10.env import V10Env
from .audit import Route
from .descent import PROFILES, Transfer


def scene_case(route):
    return dict(task='S_ROUTE', stairs=route.levels, rise=route.rise, width=.8,
                solid_stairs=True, continuous=True)


def surface(points, route):
    """Vectorized equivalent of the boxes, including an invalid region outside."""
    x, y = points.unbind(-1)
    valid = (x >= -5) & (x <= route.length+5) & (y.abs() <= .4)
    height = ((x+1e-7)/.20).floor().add(1).clamp(0, route.levels) * route.rise
    return torch.where(valid, height, 0.), valid


def steering(lateral, yaw):
    """Small body-frame corrections only, alongside the signed longitudinal command."""
    return (-.55*lateral).clamp(-.10, .10), (-1.1*yaw).clamp(-.15, .15)


class StairsEnv(V10Env):
    physics_hz = 200
    action_limit = 3.

    def __init__(self, route: Route, num_envs, seed=42, device='cuda:0', physics_hz=200,
                 *, profile='baseline', paired=False, training=False):
        if profile not in PROFILES or (profile != 'baseline' and route.direction != -1):
            raise ValueError('invalid training profile for route')
        self.profile = profile
        self.transfer = Transfer(route, num_envs, device) if training or profile != 'baseline' else None
        self.legacy_map = None
        if paired:
            from ..velocity.v09.map import HeightMap
            self.legacy_map = HeightMap(num_envs, device, self.query_surface)
        if physics_hz not in (200, 500, 1000):
            raise ValueError("unsupported timestep")
        self.route, self.physics_hz = route, physics_hz
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.age = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.peak = torch.zeros(num_envs, 2, device=device)
        super().__init__(num_envs, 'P1', seed, device, case_pool=[scene_case(route)],
                         capture_metrics=False)
        base_sample = self.contacts.sample

        def sample(*args, **kwargs):
            base_sample(*args, **kwargs)
            values = torch.stack([v.norm(dim=-1).amax(1) for v in
                                  (self.contacts.link_force, self.contacts.foot_force)], 1)
            torch.maximum(values, self.peak, out=self.peak)
        self.sample_contacts = sample

    def query_surface(self, points, tile_ids):
        return surface(points, self.route)

    def _steering(self, y, yaw):
        if self.legacy_map is not None and self.route.direction == 1:
            # Pure forward commands select the exact frozen P2 branch in P3.
            return torch.zeros_like(y), torch.zeros_like(yaw)
        return steering(y, yaw)

    def _reset_ids(self, ids):
        if not len(ids):
            return
        self.sim.reset(ids)
        self.scene.reset(ids)
        self.action_manager.reset(ids)
        r = self.route
        self.age[ids] = 0
        self.command[ids, 0] = r.direction * .35
        root = self.robot.data.default_root_state[ids].clone()
        root.zero_()
        offset, angle = (torch.rand(2, len(ids), device=self.device, generator=self.gen)*2-1)
        root[:, 0] = -3 if r.direction == 1 else r.length+3
        if self.transfer is not None:
            self.transfer.reset(ids)
        if self.profile == 'specialist':
            # No mid-flight teleportation. Full approaches/exits also train flat gait.
            fraction = .65 if r.levels == 5 else .20
            sample = torch.rand(2, len(ids), device=self.device, generator=self.gen)
            distance = torch.where(sample[0] < fraction, .5 + .5*sample[1], 3.)
            root[:, 0] = r.length + distance
            self.command[ids, 0] = -torch.where(distance <= .55, r.speed, .35)
        root[:, 1] = .08*offset
        root[:, 2] = .4 + (r.rise*r.levels if r.direction == -1 else 0.)
        yaw = angle * .08726646
        self.command[ids, 1], self.command[ids, 2] = self._steering(root[:, 1], yaw)
        root[:, 3], root[:, 6] = (yaw/2).cos(), (yaw/2).sin()
        self.robot.write_root_state_to_sim(root, ids)
        joints = self.robot.data.default_joint_pos[ids].clone()
        self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=ids)
        self.contacts.reset(ids)
        self.filter.reset(ids)
        for v in self.contact_state.values():
            v[ids] = False
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.sim.sense()
        # Symmetric, 2 m longitudinal field. Keep native 5 cm grid as baseline.
        self.map_cache.grid[..., 0] = ((torch.arange(40, device=self.device)+.5)*.05-1)[:, None]
        self.map_cache.reset(self.robot.data.root_link_pos_w, euler_heading(
            self.robot.data.root_link_quat_w)[2], self.tile_ids, ids)
        if self.legacy_map is not None:
            self.legacy_map.reset(self.map_cache.sample_position, self.map_cache.sample_yaw,
                                  self.tile_ids, ids)
        self.history_cache.reset(self._proprio(), ids)

    def _finish_transfer(self, reward, metrics, **context):
        """Allow training-only variants to finish scoring before partial resets."""
        return reward

    @torch.no_grad()
    def step(self, actions, record=False):
        if actions.shape != (self.num_envs, 12) or not torch.isfinite(actions).all():
            raise ValueError("expected finite [worlds,12] actions")
        self.peak.zero_()
        previous = self.action_manager.action.clone()
        if self.action_limit is not None:
            actions = actions.clamp(-self.action_limit, self.action_limit)
        body, sustained, actual, _ = self._simulate(actions)
        self.age += 1
        d, r = self.robot.data, self.route
        pos = d.root_link_pos_w
        x, y, z = pos.unbind(1)
        roll, pitch, yaw = euler_heading(d.root_link_quat_w)
        v = d.root_link_lin_vel_w
        feet = d.site_pos_w[:, self.foot_ids]
        fx, fy, fz = feet.unbind(-1)
        height, valid = surface(feet[..., :2], r)
        load = self.contacts.top_forces.sum(-1)
        self.contact_state = self.filter.update(self.contacts.foot_force, load, valid)
        support = self.contact_state['safe_support']
        margin = (fx - (fx/.2).round().clamp(0, r.levels-1)*.2).abs()
        unsafe = ((.04-margin).relu() * support).sum(1)
        foot_xy = d.site_lin_vel_w[:, self.foot_ids, :2]
        slip = (foot_xy.square().sum(2)*support).sum(1)
        # The policy observes body-frame commands. Never project pitch into vx.
        body_xy = torch.stack((yaw.cos()*v[:, 0]+yaw.sin()*v[:, 1],
                               -yaw.sin()*v[:, 0]+yaw.cos()*v[:, 1]), 1)
        error = (body_xy-self.command[:, :2]).square().sum(1)
        turn_error = d.root_link_ang_vel_b[:, 2] - self.command[:, 2]
        track = 2.5*(torch.exp(-error/.045)-torch.exp(-self.command[:, 0].square()/.045))
        rate = (track - .3*turn_error.square() - .6*yaw.square() - 2*y.square() - roll.square()
                - .03*d.root_link_ang_vel_b.square().sum(1)
                - .012*(actual-previous).square().sum(1) - .6*slip - 3*unsafe
                - 2*(v[:, 2].abs()-.5).relu().square()
                - (self.peak[:, 1]/900-1).relu().square())
        failed = (body | sustained | (y.abs() > .30) | ~valid.all(1)
                  | (roll.abs() > .85) | (pitch.abs() > 1.22) | (yaw.abs() > .65)
                  | (z < -.05) | (fz < height-.01).any(1))
        post = r.direction*(x-(r.length if r.direction > 0 else 0.))
        reached = post >= 3
        near = (x >= -.55) & (x <= r.length+.55)
        info = {}
        if self.transfer is not None:
            extra, metrics = self.transfer.reward(
                feet, load, v, near, slip, self.peak, self.command, height,
                (foot_xy.norm(dim=-1)*support).sum(1), self.profile)
            # Contact peaks and low support affect shaping only, as in descent probes.
            info['descent'] = metrics
        else:
            # Preserve full evaluation trajectories for independent offline grading.
            extra = -.02*(self.peak[:, 0]/80).clamp(max=3)
        done = failed | reached | (self.age >= r.deadline)
        reward = .02*rate + extra - 2*failed.float()
        if self.transfer is not None:
            reward = self._finish_transfer(reward, metrics, feet=feet, load=load, velocity=v,
                                           near=near, pitch=pitch, track=.02*track, base=.02*rate,
                                           failed=failed, done=done)
        info.update(failed=failed, reached=reached & ~failed)
        if not torch.isfinite(reward).all():
            raise FloatingPointError("nonfinite reward")
        if record:
            info['frame'] = torch.cat((pos, torch.stack((roll, pitch, yaw), 1), v,
                                       feet.flatten(1), load, self.peak, d.root_link_ang_vel_b,
                                       failed[:, None].float()), 1)
        if self.legacy_map is not None:
            self.legacy_map.update(pos, yaw, self.tile_ids)
        self.command[:, 0] = r.direction*torch.where(near, r.speed, .35)
        self.command[:, 1], self.command[:, 2] = self._steering(y, yaw)
        self._build_observation(True)
        ids = done.nonzero().flatten()
        if len(ids):
            self._reset_ids(ids)
            self._build_observation(False)
        return self.observe(), reward, done, info
