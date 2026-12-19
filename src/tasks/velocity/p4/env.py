"""Forward ascent through the crest, reverse-only descent and P3 flat retention."""
import torch

from ..p3.course import SPIN
from ..p3.env import MobilityEnv, flat_outcomes
from ..p3.rewards import landing, motion_window
from ..v07.events import euler_heading
from ..v10.spec import DT
from .course import ASCEND, DESCEND, ROLES, references, sample, summarize
from .rewards import FootCadence, reward, similarity, step_events, support_pattern


class P4Env(MobilityEnv):
    stair_start = DESCEND
    task_names = ROLES
    summarize = staticmethod(summarize)

    def __init__(self, stage, config, num_envs, seed=42, device='cuda:0'):
        self.cadence = FootCadence(num_envs, device) if 'cadence' in config else None
        self.bank = references(config, stage, device)
        self.limits = config['gates'][stage['gate']]
        names = ('frames', 'diag', 'under', 'hits', 'previous_hit', 'pair', 'last_switch',
                 'switches', 'good', 'margin', 'peak_ratio', 'dip', 'exit_error',
                 'exit_frames', 'peak_vz', 'match', 'flight_frames')
        self.stats = {k: torch.zeros(num_envs, device=device) for k in names}
        self.substeps = torch.zeros(3, num_envs, device=device)
        super().__init__(stage, config, num_envs, seed, device)
        self.sample_contacts = self._contacts

    def _contacts(self, tile_ids, physics_dt=None, control=False):
        self.contacts.sample(tile_ids, physics_dt=physics_dt, control=control)
        if physics_dt is not None:
            loaded = self.contacts.top_forces.sum(-1) > 5
            pair, under = support_pattern(loaded)
            self.substeps[0] += .25 * pair.abs()
            self.substeps[1] += .25 * under
            hit = (self.contacts.link_force.norm(dim=-1) > 10).any(1)
            self.substeps[2] += .25 * hit

    def _spawn(self, ids):
        if self.cadence is not None:
            self.cadence.reset(ids)
        u = torch.rand(len(ids), 8, generator=self.generator, device=self.device)
        role, tile, cmd = sample(self.config, self.stage, u, self.probing)
        self.role[ids], self.tile_ids[ids], self.command[ids] = role, tile, cmd
        n = self.level_table[tile]
        self.levels[ids] = n
        down, up = role == DESCEND, role == ASCEND
        x = torch.where(down, .2*n + .50 + .35*u[:, 7],
                        torch.where(up, -1.10 + .20*u[:, 7], 10.))
        z = .4 + down * self.rise * n
        root = self.robot.data.default_root_state[ids].clone()
        root[:, 3:] = 0
        root[:, 3] = 1.
        root[:, :3] = self.origins[tile] + torch.stack((x, torch.zeros_like(x), z), 1)
        self.initial[ids, 0] = x
        self.marker[ids] = torch.where(up, -x, x)
        self.depth[ids] = self.idle[ids] = self.streak[ids] = self.age[ids] = 0
        self.errors[ids] = 0
        for k, v in self.stats.items():
            v[ids] = .1 if k == 'margin' else 0.
        distance = torch.where(up, .2*n + self.stage['post'] - x, x + .65)
        seconds = distance/cmd[:, 0].abs().clamp_min(.15) + 6
        if self.config.get('refine'):
            # Reserve the MPC crossing time independently of the approach speed.
            seconds += .2*n * (1/.22 - 1/cmd[:, 0].abs().clamp_min(.15)).relu()
        self.deadline[ids] = torch.where(up | down, (seconds/DT).ceil().long(), self.flat_steps)
        return root

    def _quality(self, up, landed):
        s, limit = self.stats, self.limits
        frames = s['frames'].clamp_min(1)
        diag, under = s['diag']/frames, s['under']/frames
        sequence = s['good'] / (4*self.levels.clamp_min(1))
        exit_rmse = (s['exit_error']/s['exit_frames'].clamp_min(1)).sqrt()
        smooth = ((s['peak_ratio'] <= limit['ratio']) & (s['dip'] <= limit['dip'])
                  & (s['exit_frames'] > 0) & (exit_rmse <= limit['exit_rmse']))
        gait = ((diag >= limit['diagonal']) & (under <= limit['under'])
                & (s['switches'] >= (self.levels-3).clamp_min(0) * limit['diagonal']))
        quality = (landed & (sequence >= limit['sequence']) & (s['hits'] <= limit['hits'])
                   & (s['margin'] >= limit['margin']) & gait & (~up | smooth))
        return quality, diag, under, sequence, exit_rmse

    @torch.no_grad()
    def step(self, actions):
        if actions.shape != (self.num_envs, 12) or not torch.isfinite(actions).all():
            raise FloatingPointError('invalid P4 action')
        previous = self.action_manager.action.clone()
        self.substeps.zero_()
        body, nonfoot, actual, _ = self._simulate(actions)
        self.age += 1
        data = self.robot.data
        origin = self.origins[self.tile_ids]
        pos = data.root_link_pos_w - origin
        feet = data.site_pos_w[:, self.foot_ids] - origin[:, None]
        roll, pitch, yaw = euler_heading(data.root_link_quat_w)
        down, up = self.role == DESCEND, self.role == ASCEND
        stair = up | down
        angular, gravity = data.root_link_ang_vel_b, data.projected_gravity_b
        vx, vy, vz = data.root_link_lin_vel_w.unbind(1)
        velocity = torch.stack((vx*yaw.cos() + vy*yaw.sin(), vy*yaw.cos() - vx*yaw.sin()), 1)
        x, y, z = pos.unbind(1)
        end = .2*self.levels
        height = self.rise * torch.minimum((x/.2).floor().add(1).clamp_min(0), self.levels)
        width = torch.where((x >= 0) & (x < end), .4, .6)
        off_route = (y.abs() > width) | (x < -1.75) | (x > end+13.) | (yaw.abs() > .65)
        bounds = torch.where(stair, off_route, (y.abs() > 3.8) | (x < -1.8) | (x > 21.8))
        physical = body | nonfoot | bounds | (roll.abs() > 1.1) | (pitch.abs() > 1.22) | (z < height-.15)
        tops = self.contacts.top_forces.sum(-1)
        valid = (feet[:, :, 0] < 0) | (feet[:, :, 2] > .032 + .5*self.rise) | ~stair[:, None]
        self.contact_state = self.filter.update(self.contacts.foot_force, tops, valid)
        support = self.contact_state['safe_support'] & self.contacts.support
        surface = self.contacts.geom_top[self.contacts.support_geom.clamp_min(0)]
        self.depth, good, skipped, margin = step_events(
            feet, support, surface, self.levels, self.rise, down, self.depth)
        self.marker, self.idle, stalled = motion_window(
            torch.where(up, -x, x), self.marker, self.idle, stair,
            round(self.transfer['stall_seconds']/DT))
        top = (surface - self.rise*self.levels[:, None]).abs() < .005
        ready_up = (up & (x >= end+self.stage['post']) & ((support & top).sum(1) >= 2)
                    & (feet[:, :, 0] > end[:, None]+.042).all(1)
                    & (feet[:, :, 1].abs() < .558).all(1) & (gravity[:, 2] < -.94)
                    & (vx > .05) & (y.abs() <= .2) & (yaw.abs() < .30))
        ready = ready_up | (down & landing(pos, feet, support, velocity, angular, gravity, yaw))
        self.streak = torch.where(ready, self.streak + 1, 0)
        landed = (self.streak >= 5) & ~physical
        expired = (self.age >= self.deadline) | stalled
        timeout = expired & stair & ~landed & ~physical
        done = expired | physical | landed

        flight = stair & (x >= -.28) & (x <= end+.15)
        mid = flight & (x >= .05) & (x <= end-.25)
        mid = torch.where(self.levels < 3, flight, mid)
        grid = (x*200).round().long().add(100).clamp(0, 1000)
        target = self.bank[up.long(), (self.tile_ids-1).clamp_min(0), grid]
        match = similarity(target, pitch, data.joint_pos[:, self.joint_ids], tops > 5,
                           feet - pos[:, None])
        s = self.stats
        diagonal, under, hit = self.substeps
        pair, _ = support_pattern(support)
        # Confirm an alternating pair and reject contact chatter.
        changed = mid & (pair != 0) & (pair != s['pair']) & (self.age-s['last_switch'] >= 8)
        switched = changed & (s['pair'] != 0)
        s['pair'] = torch.where(changed, pair, s['pair'])
        s['last_switch'] = torch.where(changed, self.age, s['last_switch'])
        s['switches'] += switched
        s['frames'] += mid
        s['diag'] += mid * diagonal
        s['under'] += mid * under
        s['good'] += good
        s['margin'] = torch.minimum(s['margin'], margin)
        new_hit = (hit > 0) & (s['previous_hit'] == 0)
        s['previous_hit'].copy_(hit)
        s['hits'] += new_hit
        s['flight_frames'] += flight
        s['match'] += flight * sum(match)/len(match)
        s['peak_vz'] = torch.maximum(s['peak_vz'], flight * vz.abs())
        # Shape before the last tread. Measure from the lip without a setup grace period.
        crest = up & (x >= end-.50) & (x <= end+1.)
        lip = crest & (x >= end-.20)
        first_meter = lip & (x >= end)
        s['peak_ratio'] = torch.maximum(s['peak_ratio'], lip*vx/self.command[:, 0].clamp_min(.1))
        s['dip'] = torch.maximum(s['dip'], -lip.float()*pitch.rad2deg())
        s['exit_error'] += first_meter * (vx-self.command[:, 0]).square()
        s['exit_frames'] += first_meter
        quality, diag, low, sequence, exit_rmse = self._quality(up, landed)
        speed2 = data.site_lin_vel_w[:, self.foot_ids, :2].square().sum(-1)
        slip = (self.contact_state['reward_contact'] * speed2).sum(1)
        rewards, error, yaw_error = reward(
            self.config['rewards'], self.command, stair, mid, flight, crest, velocity, angular,
            gravity, pitch, vz, actual-previous, data.joint_vel[:, self.joint_ids], slip,
            y, yaw, torch.where(up, vx, -vx), match, diagonal, under, hit, new_hit,
            switched, good, skipped, margin, landed, quality, physical | timeout)
        if self.cadence is not None:
            rewards -= self.cadence.update((tops > 5) & valid, flight | crest, self.age,
                                           self.command[:, 0], self.config['cadence'])
        if not torch.isfinite(rewards).all():
            raise FloatingPointError('nonfinite P4 rewards')
        self.errors += torch.stack((error, yaw_error), 1) * (self.age > 50)[:, None]
        ids = done.nonzero().flatten()
        rmse = (self.errors[ids] / (self.age[ids, None]-50).clamp_min(1)).sqrt()
        drift = (pos[ids, :2] - self.initial[ids]).norm(dim=1)
        flat_ok, promotion_ok = flat_outcomes(
            rmse, self.role[ids] == SPIN, drift, physical[ids], self.config['flat_limits'], self.transfer)
        report = dict(ids=ids, role=self.role[ids], levels=self.levels[ids],
                      promotion_success=torch.where(stair[ids], landed[ids], promotion_ok),
                      success=torch.where(stair[ids], landed[ids], flat_ok), quality=quality[ids],
                      timeout=timeout[ids], physical=physical[ids], stalled=stalled[ids] & timeout[ids],
                      progress=self.depth[ids].amin(1)/self.levels[ids].clamp_min(1),
                      sequence=sequence[ids], diagonal=diag[ids], under=low[ids],
                      crossed=s['exit_frames'][ids] > 0, exit_rmse=exit_rmse[ids],
                      similarity=s['match'][ids]/s['flight_frames'][ids].clamp_min(1),
                      rmse=rmse[:, 0], yaw_rmse=rmse[:, 1], duration=self.age[ids], drift=drift)
        for key in ('hits', 'switches', 'margin', 'peak_ratio', 'dip', 'peak_vz'):
            report[key] = s[key][ids]
        if self.cadence is not None:
            report.update({k: v[ids] for k, v in self.cadence.stats.items()})
        self._build_observation(True)
        if len(ids):
            self._reset_ids(ids)
            self._build_observation(False)
        return self.observe(), rewards, done, report
