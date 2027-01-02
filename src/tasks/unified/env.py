"""Matched 500 Hz old-skill worlds. Only `student_map` goes to the student.

The teacher's map spans [-.8, 1.2] m, the student's [-1, 1] m. Both read
the same simulator state on the same control ticks, including partial resets.
"""
import torch

from ..stairs.audit import Route
from ..stairs.descent import Transfer
from ..stairs.env import StairsEnv
from ..velocity.p3.course import SPIN, load_course, probe_draws, sample
from ..velocity.p3.env import MobilityEnv
from ..velocity.v07.events import euler_heading
from ..velocity.v09.map import HEIGHT_SCALE, HeightMap
from ..velocity.v10.geometry import query_local
from .descent_rewards import DescentRewards, ALL_REWARD_PROFILES


FLAT_SKILLS = ('forward', 'reverse', 'strafe', 'diagonal', 'spin', 'turn', 'stop')
_ASCENTS = {'up15': .15, 'up20': .20}
DESCENTS = {'down15': .15, 'down20': .20}


def native_teacher_obs(obs):
    """Teacher-only counterfactual for P2's historical S_ROUTE side floor.

    The physical route has no ground beyond the narrow corridor. In the legacy
    scene that region was valid ground at z=0. Preserve the teacher's actual
    inside-corridor pixels and fill its missing sides in the *sample* frame.
    """
    height, valid, age = obs['heightmap'].unbind(1)
    ground = (-obs['sample_z'] / HEIGHT_SCALE).clamp(-1, 1)[:, None, None]
    # Invalid pixels have age 1. Valid pixels share one acquisition tick.
    stamp = age.amin((1, 2), keepdim=True)
    teacher_map = torch.stack((torch.where(valid.bool(), height, ground),
                               torch.ones_like(valid), stamp.expand_as(age)), 1)
    return dict(obs, heightmap=teacher_map)


class FlatEnv(MobilityEnv):
    physics_hz = 500

    def __init__(self, n, seed, device, evaluation):
        cfg = load_course()
        stage = cfg['stages'][0]
        self.evaluation = evaluation
        self.student_map = HeightMap(n, device, self.query_surface)
        self.student_map.grid[..., 0] -= .2
        self.skill = torch.arange(n, device=device) % len(FLAT_SKILLS)
        # Preserve P3's five probe command columns, even after inserting the
        # forward and stop columns and when a subset of worlds respawns.
        groups = (n + len(FLAT_SKILLS) - 1) // len(FLAT_SKILLS)
        self.draws = probe_draws(stage, 5 * groups, device)
        self.transition = torch.zeros(n, dtype=torch.bool, device=device)
        self.target = torch.zeros(n, 3, device=device)
        super().__init__(stage, cfg, n, seed, device)

    def query_surface(self, points, tile_ids):
        # Only one tile, at the origin. Avoid materializing a mask per pixel.
        return query_local(points, self.terrains[0])

    def reset(self):
        if self.evaluation:
            self.generator.manual_seed(self.seed)
            self.probing = True
        return super().reset()

    def _reset_ids(self, ids):
        super()._reset_ids(ids)
        if not len(ids):
            return
        skill = self.skill[ids]
        row = (ids // len(FLAT_SKILLS)) * 5 + (skill - 1).clamp(0, 4)
        draws = self.draws[row]
        if not self.evaluation:
            draws[:, 1:] = torch.rand(len(ids), 7, generator=self.generator, device=self.device)
            self.transition[ids] = draws[:, 7] < .15
        role, _, command = sample(self.stage, draws)
        forward = skill == 0
        stop = skill == len(FLAT_SKILLS) - 1
        command[forward] = command.new_tensor([.25, 0., 0.])
        command[stop] = 0
        # The only role-specific flat check is the drift limit on spin.
        # Apply it to stationary holds as well.
        role[stop] = SPIN
        self.command[ids], self.role[ids] = command, role
        self.target[ids] = command
        self.history_cache.reset(self._proprio(), ids)
        self.student_map.reset(self.map_cache.sample_position, self.map_cache.sample_yaw,
                               self.tile_ids, ids)

    def _build_observation(self, advance):
        if advance and not self.evaluation:
            # A subset of training trajectories briefly stops and restarts or
            # changes direction. Update before recording the new history frame.
            pause = self.transition & (self.age == 100)
            restart = self.transition & (self.age == 150)
            self.command[pause] = 0
            self.command[restart] = -self.target[restart]
        super()._build_observation(advance)
        if advance:
            data = self.robot.data
            self.student_map.update(data.root_link_pos_w, euler_heading(data.root_link_quat_w)[2],
                                    self.tile_ids)
        self._observation['student_map'] = self.student_map.map

    def step(self, actions):
        obs, reward, done, report = super().step(actions)
        report['skill'] = self.skill[report['ids']]
        return obs, reward, done, report


class AscentEnv(StairsEnv):
    # The supervised P2/P3 policy uses the native joint-position actuator.
    # Truncating raw offsets at ±3 changes both motion and subsequent history.
    action_limit = None

    def __init__(self, rise, n, seed, device, evaluation, *, speed=.25):
        if speed not in (.25, .30):
            raise ValueError('unsupported ascent speed')
        self.evaluation = evaluation
        super().__init__(Route(1, 20, rise, speed), n, seed, device, 500, paired=True)

    def reset(self):
        if self.evaluation:
            self.gen.manual_seed(self.seed)
        return super().reset()

    def reset_pairs(self, copies=2):
        """Run the same full-route starts in consecutive equal-size groups."""
        if (not self.evaluation or type(copies) is not int or copies < 2
                or self.num_envs % copies):
            raise ValueError('paired reset requires equal evaluation groups')
        for ids in torch.arange(self.num_envs, device=self.device).chunk(copies):
            self.gen.manual_seed(self.seed)
            self._reset_ids(ids)
        self._build_observation(False)
        return self.observe()

    def _reset_ids(self, ids):
        super()._reset_ids(ids)
        if not len(ids):
            return
        if not self.evaluation:
            # Keep half of the complete approaches in expectation. All other
            # starts are still on the approach floor, never on the stairs.
            draw = torch.rand(len(ids), generator=self.gen, device=self.device)
            near = ids[draw < .5]
            if len(near):
                data = self.robot.data
                root = torch.zeros(len(near), 13, device=self.device)
                root[:, :3] = data.root_link_pos_w[near]
                root[:, 3:7] = data.root_link_quat_w[near]
                root[:, 0] = -.5 - draw[draw < .5]
                self.robot.write_root_state_to_sim(root, near)
                self.scene.write_data_to_sim()
                self.sim.forward()
                self.sim.sense()
                yaw = euler_heading(data.root_link_quat_w)[2]
                for cache in (self.map_cache, self.legacy_map):
                    cache.reset(data.root_link_pos_w, yaw, self.tile_ids, near)
        self.command[ids, 0] = self.route.speed
        self.history_cache.reset(self._proprio(), ids)

    def _build_observation(self, advance):
        # StairsEnv schedules vx by position after physics. Replace it *before*
        # advancing proprio/history. The paired ascent already has zero vy,yaw.
        self.command[:, 0] = self.route.speed
        super()._build_observation(advance)
        self._observation['student_map'] = self.map_cache.map
        self._observation['heightmap'] = self.legacy_map.map
        self._observation['sample_z'] = self.legacy_map.sample_position[:, 2]

    def step(self, actions):
        return super().step(actions, record=self.evaluation)


class LandingTransfer(Transfer):
    """Pay clearance once on the first stable lower contact, relative to takeoff."""

    def __init__(self, route, size, device):
        super().__init__(route, size, device)
        self.elapsed = torch.zeros_like(self.last)
        self.clearance = torch.zeros_like(self.last, dtype=torch.float)

    def reset(self, ids):
        super().reset(ids)
        self.elapsed[ids] = 0
        self.clearance[ids] = 0

    def reward(self, feet, load, velocity, near, slip, peak, command, height, stance_speed, profile):
        # Transfer.step replaces last and clears lifted in place on confirmation.
        self.contact_peak = peak
        self.previous_level = self.last
        self.previous_lifted = self.lifted.clone()
        valid = (self.last >= 0) & (load < 5)
        lift = feet[..., 2] - .032 - self.last*self.route.rise
        self.clearance = torch.maximum(self.clearance, lift*valid)
        self.elapsed += 1
        reward, metrics = super().reward(feet, load, velocity, near, slip, peak, command,
                                         height, stance_speed, profile)
        # Include the three confirmation ticks in the 0.8 s window.
        target = max(.04, self.route.rise*.4+.02)
        score = (self.clearance/target).clamp(0, 1)
        self.clearance_score = score*self.active_landing*(self.elapsed <= 40)
        bonus = .04*self.clearance_score.sum(1)
        on_ground = (self.stance >= 3) & self.stable
        self.clearance.masked_fill_(on_ground, 0)
        self.elapsed.masked_fill_(on_ground, 0)
        # Keep ordinary swing shaping on the approach and exit floors.
        old = metrics['swing_reward']
        metrics['swing_reward'] = old*(~near)
        metrics['quality_reward'] -= old*near
        metrics['landing_reward'] = bonus
        return reward - old*near + bonus, metrics


class DescentEnv(StairsEnv):
    """Independent first episodes or mixed near/full starts. No position-based cues."""
    action_limit = None

    def __init__(self, rise, n, seed, device, evaluation, *, reward_profile='A'):
        if reward_profile not in ALL_REWARD_PROFILES:
            raise ValueError('unknown descent reward profile')
        self.evaluation = evaluation
        self.reward_profile = reward_profile
        self.shaping = None
        super().__init__(Route(-1, 20, rise, .25), n, seed, device, 500)
        if not evaluation:
            self.shaping = DescentRewards(self.route, n, device, reward_profile)
            self.profile = 'support'
            self.transfer = LandingTransfer(self.route, n, device)

    def _steering(self, y, yaw):
        return torch.zeros_like(y), torch.zeros_like(yaw)

    def _reset_ids(self, ids):
        super()._reset_ids(ids)
        if not len(ids):
            return
        if not self.evaluation:
            if self.shaping is not None:
                self.shaping.reset(ids)
            draw = torch.rand(len(ids), generator=self.gen, device=self.device)
            near = ids[draw < .5]
            if len(near):
                data = self.robot.data
                root = torch.zeros(len(near), 13, device=self.device)
                root[:, :3] = data.root_link_pos_w[near]
                root[:, 3:7] = data.root_link_quat_w[near]
                root[:, 0] = self.route.length + .5 + draw[draw < .5]
                self.robot.write_root_state_to_sim(root, near)
                self.scene.write_data_to_sim()
                self.sim.forward()
                self.sim.sense()
                self.map_cache.reset(data.root_link_pos_w, euler_heading(data.root_link_quat_w)[2],
                                     self.tile_ids, near)
        self.command[ids, 0] = -self.route.speed
        self.history_cache.reset(self._proprio(), ids)

    def _build_observation(self, advance):
        self.command[:, 0] = -self.route.speed
        super()._build_observation(advance)
        self._observation['student_map'] = self.map_cache.map

    def _finish_transfer(self, reward, metrics, **context):
        if self.reward_profile == 'support':
            context['roll'] = euler_heading(self.robot.data.root_link_quat_w)[0]
        return self.shaping.adjust(self.transfer, reward, metrics, **context)

    def step(self, actions):
        return super().step(actions, record=self.evaluation)


def make_env(task: str, n: int, seed: int, device: str, *, evaluation: bool,
             speed: float = .25, reward_profile: str = 'A'):
    """Build a unified task with the student's symmetric map and 50 Hz actions."""
    if reward_profile not in ALL_REWARD_PROFILES:
        raise ValueError('unknown descent reward profile')
    if task == 'flat':
        if speed != .25:
            raise ValueError('speed overrides are only for ascent demonstrations')
        return FlatEnv(n, seed, device, evaluation)
    if task in _ASCENTS:
        return AscentEnv(_ASCENTS[task], n, seed, device, evaluation, speed=speed)
    if task in DESCENTS and speed == .25:
        return DescentEnv(DESCENTS[task], n, seed, device, evaluation, reward_profile=reward_profile)
    raise ValueError(f'unsupported task or speed: {task}')
