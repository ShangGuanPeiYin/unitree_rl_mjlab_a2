"""P3 episodes on the V10 asset. No forward stair descent is sampled."""
import math

import torch

from ..v07.events import euler_heading
from ..v10.env import V10Env
from ..v10.p2_delay import P2Delay
from ..v10.spec import DT
from .course import DESCEND, SPIN, probe_draws, sample
from .gait import FootTransfers
from .quality import DescentQuality, qualified, through_tread
from .rewards import height_reward
from .rewards import landing, reward, step_credit, descent_credit, descent_rate, motion_window


def flat_outcomes(rmse, spin, drift, physical, limits, transfer):
    eligible = (~physical & (rmse[:, 1] <= limits['yaw_rmse'])
                & (~spin | (drift <= limits['spin_drift'])))
    strict = limits['velocity_rmse']
    promotion = (transfer or {}).get('promotion_velocity_rmse', strict)
    return eligible & (rmse[:, 0] <= strict), eligible & (rmse[:, 0] <= promotion)


def monitor_rear(sample, contacts, rear_ids, hit, sustained):
    """Observe all four physics samples without changing V10 termination."""
    def monitored(*args, **kwargs):
        result = sample(*args, **kwargs)
        if kwargs.get('physics_dt') is not None:
            duration = contacts.nonfoot_duration[:, rear_ids].amax(1)
            hit.logical_or_(duration > 0)
            sustained.logical_or_(duration >= .1 - 1e-6)
        return result
    return monitored


class MobilityEnv(V10Env):
    def __init__(self, stage, config, num_envs, seed=42, device='cuda:0'):
        self.stage, self.config = stage, config
        self.flat_steps = round(config['flat_seconds'] / DT)
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.probing = False
        self.role = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.age = torch.zeros_like(self.role)
        self.levels = torch.zeros_like(self.role)
        self.best = torch.zeros_like(self.role)
        self.streak = torch.zeros_like(self.role)
        self.deadline = torch.zeros_like(self.role)
        self.transfer = config.get('transfer')
        from .active import ActiveFeet
        self.active = ActiveFeet(num_envs, device) if config.get('active_gait') else None
        self.height_cfg = config.get('height_reward')
        if self.height_cfg:
            self.gait = FootTransfers(num_envs, device)
            self.quality = DescentQuality(num_envs, device)
            self.final_gate = stage['name'] == config['stages'][-1]['name']
        self.long_descent = 'down_overspeed' in config['rewards']
        if self.long_descent:
            self.alpha = -math.expm1(-DT / config['rewards']['vertical_tau'])
            self.filtered_vz = torch.zeros(num_envs, device=device)
            self.flight_stats = torch.zeros(num_envs, 4, device=device)
            self.rear_hit = torch.zeros_like(self.role, dtype=torch.bool)
            self.rear_long = torch.zeros_like(self.rear_hit)
            self.rear_seen = torch.zeros_like(self.rear_hit)
        self.marker = torch.zeros(num_envs, device=device)
        self.idle = torch.zeros_like(self.role)
        self.depth = torch.zeros(num_envs, 4, device=device, dtype=torch.long)
        self.front_contact = torch.zeros_like(self.role, dtype=torch.bool)
        self.errors = torch.zeros(num_envs, 2, device=device)
        self.initial = torch.zeros(num_envs, 2, device=device)
        self.level_table = torch.tensor([0, *stage['levels']], device=device)
        # Reduce only the rise of the introductory single drops.
        self.rise = stage.get('rise', .2)
        pool = [dict(task='F_WALK')] + [
            dict(task='S_ROUTE', stairs=k, width=1.2, rise=self.rise,
                 solid_stairs=config.get('solid_stairs', False)) for k in stage['levels']]
        super().__init__(num_envs, 'P1', seed, device, case_pool=pool, capture_metrics=False)
        self.body_ids = self.contacts.body_link_mask.nonzero().flatten()
        self.front_ids = [i for i, name in enumerate(self.contacts.link_names)
                          if name.endswith(('FL_thigh', 'FR_thigh'))]
        if self.long_descent:
            rear = [i for i, name in enumerate(self.contacts.link_names)
                    if name.endswith(('RL_calf', 'RR_calf'))]
            if len(rear) != 2:
                raise RuntimeError('expected two rear calf contact links')
            self.sample_contacts = monitor_rear(self.sample_contacts, self.contacts, rear,
                                                self.rear_hit, self.rear_long)
        if self.height_cfg:
            self._sample_physics = self.sample_contacts
            self.sample_contacts = self._check_treads
        if stage['delay_ms']:
            self.delay = P2Delay(num_envs, device, capacity_ms=(10, 10, 10))
            self.reset()

    def _check_treads(self, *args, **kwargs):
        self._sample_physics(*args, **kwargs)
        if kwargs.get('physics_dt') is not None:
            feet = self.robot.data.site_pos_w[:, self.foot_ids] - self.origins[self.tile_ids, None]
            self.quality.penetrated |= (self.role == DESCEND) & through_tread(
                feet, self.levels, self.rise)

    def _map_packet_transform(self):
        return None

    def _build_observation(self, advance):
        super()._build_observation(advance)
        # Flat motion has no world-fixed target line. Keep the actual corridor
        # offset and yaw to the stairs when backing down.
        route = self._observation['route_error']
        route[self.role != DESCEND] = route.new_tensor([0., 0., 1.])

    def _reset_ids(self, ids):
        if not len(ids):
            return
        self.sim.reset(ids)
        self.scene.reset(ids)
        self.action_manager.reset(ids)
        u = (probe_draws(self.stage, len(ids), self.device) if self.probing else
             torch.rand(len(ids), 8, generator=self.generator, device=self.device))
        role, tile, command = sample(self.stage, u)
        self.role[ids], self.tile_ids[ids], self.command[ids] = role, tile, command
        n = self.level_table[tile]
        self.levels[ids] = n
        down = role == DESCEND
        x = torch.where(down, .2 * n + .50 + .35 * u[:, 7], 10.)
        root = self.robot.data.default_root_state[ids].clone()
        root[:, 3:] = 0
        root[:, 3] = 1.
        root[:, :3] = self.origins[tile] + torch.stack((x, torch.zeros_like(x), .4 + self.rise * n), 1)
        self.initial[ids, 0] = x
        self.marker[ids] = x
        self.depth[ids] = self.idle[ids] = 0
        self.front_contact[ids] = False
        if self.height_cfg:
            if self.active:
                self.active.reset(ids)
            self.gait.reset(ids)
            self.quality.reset(ids)
        if self.long_descent:
            self.filtered_vz[ids] = 0
            self.flight_stats[ids] = 0
            self.rear_seen[ids] = False
        self.age[ids] = self.streak[ids] = self.best[ids] = 0
        self.errors[ids] = 0
        seconds = (x + .65) / (-command[:, 0]).clamp_min(.25) + 5
        self.deadline[ids] = torch.where(down, (seconds / DT).ceil().long(), self.flat_steps)
        joints = self.robot.data.default_joint_pos[ids].clone()
        noise = torch.rand(len(ids), 12, generator=self.generator, device=self.device)
        joints[:, self.joint_ids] += .02 * (noise - .5)
        self.robot.write_root_state_to_sim(root, ids)
        self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=ids)
        self.contacts.reset(ids)
        self.filter.reset(ids)
        for field in self.contact_state.values():
            field[ids] = False
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.sim.sense()
        data = self.robot.data
        self.map_cache.reset(data.root_link_pos_w, euler_heading(data.root_link_quat_w)[2],
                             self.tile_ids, ids)
        prop = self._proprio()
        if self.delay is not None:
            # Half the episodes remain nominal, all three links respect 10 ms.
            cap = self.stage['delay_ms']
            delay = torch.randint(cap + 1, (len(ids), 3), generator=self.generator, device=self.device)
            nominal = torch.rand(len(ids), generator=self.generator, device=self.device) < .5
            delay[nominal] = 0
            seeds = torch.randint(2**30, (len(ids),), generator=self.generator, device=self.device)
            self.delay.reset(ids, prop, self.map_cache.map, delay, (cap,) * 3, (0,) * 3, seeds)
            prop = self.delay.proprio
        self.history_cache.reset(prop, ids)

    @torch.no_grad()
    def step(self, actions):
        if actions.shape != (self.num_envs, 12) or not torch.isfinite(actions).all():
            raise FloatingPointError('invalid P3 action')
        previous = self.action_manager.action.clone()
        data = self.robot.data
        before = data.root_link_pos_w[:, 0].clone()
        if self.long_descent:
            self.rear_hit.zero_()
            self.rear_long.zero_()
        body, nonfoot, actual, _ = self._simulate(actions)
        self.age += 1
        origin = self.origins[self.tile_ids]
        pos = data.root_link_pos_w - origin
        feet = data.site_pos_w[:, self.foot_ids] - origin[:, None]
        roll, pitch, yaw = euler_heading(data.root_link_quat_w)
        down = self.role == DESCEND
        angular = data.root_link_ang_vel_b
        gravity = data.projected_gravity_b
        # Project onto horizontal axes aligned with yaw. Pitch on stairs must
        # not convert downward velocity into apparent backward progress.
        vx, vy = data.root_link_lin_vel_w[:, :2].unbind(1)
        velocity = torch.stack((vx*yaw.cos() + vy*yaw.sin(), vy*yaw.cos() - vx*yaw.sin()), 1)
        x, y, z = pos.unbind(1)
        height = self.rise * torch.minimum((x/.2).floor().add(1).clamp_min(0), self.levels)
        width = torch.where((x >= 0) & (x < .2*self.levels), .4, .6)
        off_route = (y.abs() > width) | (x < -1.75) | (x > .2*self.levels+1.5) | (yaw.abs() > .65)
        bounds = torch.where(down, off_route, (y.abs() > 3.8) | (x < -1.8) | (x > 21.8))
        fell = (roll.abs() > 1.1) | (pitch.abs() > 1.22) | (z < height - .15)
        physical = body | nonfoot | bounds | fell
        # Only upward forces from actual tops count. Reject the ground under
        # the open treads and under the raised platform.
        tops = self.contacts.top_forces.sum(-1)
        valid = (feet[:, :, 0] < 0) | (feet[:, :, 2] > .032 + .5*self.rise) | ~down[:, None]
        self.contact_state = self.filter.update(self.contacts.foot_force, tops, valid)
        support = self.contact_state['safe_support']
        if self.height_cfg:
            # Exclude the flat approach and exit from speed/support averages.
            flight = down & (x >= 0) & (x < .2 * (self.levels - 1))
            surface = self.contacts.geom_top[self.contacts.support_geom.clamp_min(0)]
            slip_speed = data.site_lin_vel_w[:, self.foot_ids, :2].norm(dim=2)
            shaping = None
            if self.active:
                # Start at rear-foot entry and finish at front-foot exit.
                zone = down & (feet[:, :, 0].amin(1) < .2*(self.levels-1)) & (feet[:, :, 0].amax(1) >= 0)
                old_depth = self.gait.depth
                shaping = self.active.advance(self.gait, feet, self.contact_state['contact_raw'],
                    (tops > 5.) & valid, surface, zone, velocity.norm(dim=1) > .05, slip_speed, self.levels)
            valid_steps = self.gait.step(feet, self.contact_state['contact_raw'],
                                         support & self.contacts.support, surface,
                                         self.levels, self.rise)
            if self.active:
                self.active.landed(self.gait.depth > old_depth)
            unsafe = self.quality.step(
                down, flight, roll, pitch, z-height, velocity.norm(dim=1),
                data.root_link_lin_vel_w[:, 2], support, slip_speed,
                self.quality.penetrated)
            fell = torch.where(down, unsafe, fell)
            physical = body | nonfoot | bounds | fell
        stalled = torch.zeros_like(down)
        contact = self.contacts.nonfoot_duration > 0
        if self.transfer:
            self.front_contact |= contact[:, self.front_ids].any(1)
            surface = self.contacts.geom_top[self.contacts.support_geom.clamp_min(0)]
            self.depth, gained = descent_credit(feet, support & self.contacts.support,
                                                 surface, self.levels, self.rise, self.depth)
            self.best = self.depth.amin(1)
            self.marker, self.idle, stalled = motion_window(
                x, self.marker, self.idle, down, round(self.transfer['stall_seconds'] / DT))
        else:
            self.best, gained = step_credit(feet, support, self.levels, self.best, self.rise)
        ready = down & landing(pos, feet, support, velocity, angular, gravity, yaw)
        self.streak = torch.where(ready, self.streak + 1, 0)
        landed = (self.streak >= (10 if self.height_cfg else 5)) & ~physical
        if self.height_cfg:
            metrics = self.quality.metrics()
            good = qualified(landed, self.gait.count, self.levels, command=self.command[:, 0].abs(),
                             **metrics, final=self.final_gate)
        expired = (self.age >= self.deadline) | stalled
        timeout = expired & down & ~landed & ~physical
        done = expired | physical | landed
        speed2 = data.site_lin_vel_w[:, self.foot_ids, :2].square().sum(-1)
        slip = (self.contact_state['reward_contact'] * speed2).sum(1)
        rewards, error, yaw_error = reward(
            self.config['rewards'], self.command, down, velocity, angular, gravity,
            actual - previous, data.joint_vel[:, self.joint_ids], slip, y, yaw,
            data.root_link_pos_w[:, 0] - before, gained, landed, physical | timeout)
        if self.height_cfg:
            descent = height_reward(
                self.height_cfg, self.command, velocity, angular[:, 2], self.rise,
                self.quality.vz, valid_steps, support, self.quality.ticks[:, 5],
                slip_speed, good, physical | timeout, shaping)
            rewards = torch.where(down, descent, rewards)
        elif self.transfer:
            control = {}
            if self.long_descent:
                vz = data.root_link_lin_vel_w[:, 2]
                self.filtered_vz.lerp_(vz, self.alpha)
                self.rear_seen |= self.rear_hit
                control = dict(speed=velocity.norm(dim=1), filtered_vz=self.filtered_vz,
                               rear_contact=self.rear_hit, rise=self.rise)
                # Between top and bottom edges, excluding approach and exit.
                flight = down & (x >= 0) & (x < .2 * (self.levels - 1))
                self.flight_stats += flight[:, None] * torch.stack(
                    (torch.ones_like(x), -vx, -vz, (support.sum(1) < 2).float()), 1)
            extra = descent_rate(self.config['rewards'], self.command, x - (before - origin[:, 0]),
                                 angular, data.root_link_lin_vel_w[:, 2], feet, pos, contact.any(1), **control)
            rewards += DT * down * extra
        if not torch.isfinite(rewards).all():
            raise FloatingPointError('nonfinite P3 rewards')
        self.errors += torch.stack((error, yaw_error), 1) * (self.age > 50)[:, None]
        ids = done.nonzero().flatten()
        rmse = (self.errors[ids] / (self.age[ids, None]-50).clamp_min(1)).sqrt()
        drift = (pos[ids, :2] - self.initial[ids]).norm(dim=1)
        limits = self.config['flat_limits']
        flat_ok, promotion_ok = flat_outcomes(
            rmse, self.role[ids] == SPIN, drift, physical[ids], limits, self.transfer)
        accepted = good[ids] if self.height_cfg else landed[ids]
        success = torch.where(down[ids], accepted, flat_ok)
        report = dict(ids=ids, role=self.role[ids], levels=self.levels[ids],
                      promotion_success=torch.where(down[ids], accepted, promotion_ok),
                      success=success, timeout=timeout[ids], physical=physical[ids],
                      front_contact=self.front_contact[ids], stalled=stalled[ids] & timeout[ids],
                      steps_down=self.best[ids], rmse=rmse[:, 0], yaw_rmse=rmse[:, 1],
                      duration=self.age[ids], drift=drift)
        if self.height_cfg:
            if self.active:
                report.update(self.active.report(ids, self.quality.ticks))
            report.update(completed=landed[ids], steps=self.gait.count[ids],
                          unsafe=unsafe[ids], nonfoot=nonfoot[ids], body=body[ids],
                          bounds=bounds[ids], **{key: v[ids] for key, v in metrics.items()})
            if self.delay is not None:
                report['delayed'] = (self.delay.base[ids] > 0).any(1)
        if self.long_descent:
            # Reasons can overlap. Depth uses the base projection, not foot credit.
            report.update(body=body[ids], nonfoot=nonfoot[ids], bounds=bounds[ids],
                          fell=fell[ids], rear_contact=self.rear_seen[ids],
                          rear_nonfoot=self.rear_long[ids], flight_stats=self.flight_stats[ids],
                          base_depth=(self.levels - height.div(self.rise).round().long())[ids])
            if self.delay is not None:
                report['delayed'] = (self.delay.base[ids] > 0).any(1)
        # Finish the physical observation before an asynchronous reset. Newly
        # spawned worlds start with fresh history and an unaged first map.
        self._build_observation(True)
        if len(ids):
            self._reset_ids(ids)
            self._build_observation(False)
        return self.observe(), rewards, done, report
