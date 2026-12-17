"""P2 per-episode dynamics and latency profiles for the V10 physical environment."""
import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import cases
from .env import V10Env


@dataclass(frozen=True)
class StageConfig:
    friction_range: tuple[float, float]
    mass_fraction: float
    com_xy_m: float
    gain_fraction: float
    max_delay_ms: tuple[int, int, int]
    jitter_ms: tuple[int, int, int]
    nominal_fraction: float

    joint_fraction: float = 0.  # Among active A episodes, remaining cases split evenly.
    map_shift_cells: int = 0
    map_patch_cells: int = 0
    map_patch_frames: int = 0
    stair_event_fraction: float = 0.  # Among active stair episodes.
    # Absolute training fractions. Omitting both preserves the original RNG and mixture.
    dynamics_only_fraction: float | None = None
    latency_only_fraction: float | None = None
    map_shift_y_cells: int | None = None  # Legacy scalar controls both axes.

    def __post_init__(self):
        # JSON round trips tuples as lists; use one representation in checkpoints.
        for field in ('friction_range', 'max_delay_ms', 'jitter_ms'):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        if not (0 <= self.joint_fraction <= 1 and 0 <= self.stair_event_fraction <= 1):
            raise ValueError('invalid P2 episode mixture')
        d, l = self.dynamics_only_fraction, self.latency_only_fraction
        if d is not None or l is not None:
            if (d is None or l is None or self.joint_fraction or not 0 <= d <= 1 or not 0 <= l <= 1
                    or not 0 < 1 - self.nominal_fraction or d + l > 1 - self.nominal_fraction + 1e-12):
                raise ValueError('invalid P2 single-factor fractions')
        if self.map_shift_y_cells is None:
            object.__setattr__(self, 'map_shift_y_cells', self.map_shift_cells)
        for value, limit in ((self.map_shift_cells, 29), (self.map_patch_cells, 30),
                             (self.map_shift_y_cells, 29), (self.map_patch_frames, 19)):
            if type(value) is not int or not 0 <= value <= limit:
                raise ValueError('invalid P2 map corruption extent')
        if bool(self.map_patch_frames) != bool(self.map_patch_cells):
            raise ValueError('map patch requires both a size and a duration')
        if self.stair_event_fraction and not self.map_patch_frames:
            raise ValueError('stair events require a nonzero frame duration')
        lo, hi = self.friction_range
        if not (0 < lo <= hi and np.isfinite(hi)
                and 0 <= self.mass_fraction < 1 and 0 <= self.gain_fraction < 1
                and np.isfinite(self.com_xy_m) and self.com_xy_m >= 0
                and 0 <= self.nominal_fraction <= 1):
            raise ValueError('invalid P2 dynamics range')
        if (len(self.max_delay_ms) != 3 or len(self.jitter_ms) != 3
                or any(not isinstance(n, int) or n < 0 for n in (*self.max_delay_ms, *self.jitter_ms))
                or any(j > m for j, m in zip(self.jitter_ms, self.max_delay_ms))):
            raise ValueError('P2 delays require three nonnegative limits and bounded jitter')


def load_stages(path):
    with Path(path).open() as stream:
        stages = json.load(stream)
    if set(stages) != {'A', 'B', 'C'}:
        raise ValueError('P2 curriculum requires stages A, B, C')
    return {name: StageConfig(**fields) for name, fields in stages.items()}


STAGES = load_stages(Path(__file__).with_name('p2_stages.json'))


@dataclass(frozen=True)
class EpisodeDomain:
    dynamics: bool
    latency: bool
    friction: float
    mass_scale: float
    com_xy_m: tuple[float, float]
    kp_scale: float
    kd_scale: float
    base_delay_ms: tuple[int, int, int]
    jitter_seed: int


def draw_episode(case_id, seed, stage, mode, cfg):
    """Draw once from the case identity. Padded evaluation batches do not affect it."""
    rng = random.Random(cases.digest(['P2-domain-v1', stage, seed, case_id]))
    active = mode == 'perturbed' or (mode == 'train' and rng.random() >= cfg.nominal_fraction)
    if active and cfg.dynamics_only_fraction is not None:
        # Perturbed evaluation conditions the same mixture on a non-nominal episode.
        draw = rng.random() * (1 - cfg.nominal_fraction)
        dynamics = draw < cfg.dynamics_only_fraction or draw >= cfg.dynamics_only_fraction + cfg.latency_only_fraction
        latency = draw >= cfg.dynamics_only_fraction
    elif active and stage == 'A':
        draw = rng.random()
        single = (1 - cfg.joint_fraction) / 2
        dynamics = draw < single or draw >= 2 * single
        latency = draw >= single
    else:
        dynamics = latency = active
    def scale(fraction):
        return rng.uniform(1 - fraction, 1 + fraction) if dynamics else 1.
    return EpisodeDomain(
        dynamics=dynamics, latency=latency,
        friction=rng.uniform(*cfg.friction_range) if dynamics else .6,
        mass_scale=scale(cfg.mass_fraction),
        com_xy_m=tuple(rng.uniform(-cfg.com_xy_m, cfg.com_xy_m) if dynamics else 0. for _ in range(2)),
        kp_scale=scale(cfg.gain_fraction), kd_scale=scale(cfg.gain_fraction),
        base_delay_ms=tuple(rng.randint(0, max_ms) if latency else 0 for max_ms in cfg.max_delay_ms),
        jitter_seed=rng.randrange(1, 2**31-1))


class DomainRandomization:
    # Derived values used by the contact solver after changing the mass distribution.
    # The A2 scene has no tendons. Builtin position actuators use explicit gains.
    derived = ('body_subtreemass', 'dof_invweight0', 'body_invweight0')
    fields = ('body_mass', 'body_ipos', 'body_inertia', 'actuator_gainprm',
              'actuator_biasprm', 'geom_friction') + derived

    def __init__(self, stage, mode, seed, config):
        if stage not in STAGES or mode not in ('train', 'nominal', 'perturbed'):
            raise ValueError('unknown P2 stage or sampling mode')
        self.stage, self.mode, self.seed, self.cfg = stage, mode, seed, config

    def bind(self, env):
        import mujoco
        import warp as wp
        self.sim = env.sim
        self.device = env.device
        self.episodes = [None] * env.num_envs
        self.base_ms = torch.zeros((env.num_envs, 3), dtype=torch.long, device=env.device)
        self.max_ms = torch.zeros_like(self.base_ms)
        self.jitter_ms = torch.zeros_like(self.base_ms)
        self.seeds = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.map_errors = None
        if self.mode != 'nominal' and (self.cfg.map_shift_cells or self.cfg.map_shift_y_cells or self.cfg.map_patch_cells):
            from .p2_map import MapErrors
            self.map_errors = MapErrors(self.cfg, env.num_envs, env.device)
        if self.mode == 'nominal':
            return
        model = env.sim.mj_model
        self.foot_ids = torch.where(env.contacts.foot_lookup >= 0)[0]
        if len(self.foot_ids) != 4 or not np.all(model.geom_priority[self.foot_ids.cpu().numpy()] > model.geom_priority[list(env.primitive_geom.values())].max()):
            raise RuntimeError('P2 expects foot friction to take priority over terrain')
        self.trunk = next(i for i in env.robot.indexing.body_ids.tolist() if model.body(i).name.split('/')[-1] == 'base_link')
        self.ctrl_ids = torch.as_tensor(env.robot.indexing.ctrl_ids, device=env.device, dtype=torch.long)
        if len(self.ctrl_ids) != 12 or model.ntendon or not np.allclose(
                model.actuator_gainprm[self.ctrl_ids.cpu(), 0], -model.actuator_biasprm[self.ctrl_ids.cpu(), 1]):
            raise RuntimeError('P2 requires the twelve A2 position actuators')
        # Recompute constants only for resetting worlds, on an independent CPU model.
        # A full batched GPU set_const touches every live world and writes shared
        # actuator_acc0/statistics in the installed Warp version.
        self.private_model = copy.copy(model)
        self.private_data = mujoco.MjData(self.private_model)
        sim = env.sim
        sim.wp_model.stat.meaninertia = wp.full(env.num_envs, float(model.stat.meaninertia),
                                                dtype=wp.float32, device=sim.wp_device)
        self.means = wp.to_torch(sim.wp_model.stat.meaninertia)
        # Expansion recaptures the solver graphs after replacing per-world buffers.
        sim.expand_model_fields(self.fields)
        self.nominal = {name: sim.get_default_field(name) for name in self.fields}

    def reset(self, ids, rows):
        numbers = ids.tolist()
        samples = [draw_episode(rows[i]['case_sha256'], self.seed, self.stage, self.mode, self.cfg) for i in numbers]
        for i, s in zip(numbers, samples):
            self.episodes[i] = s
        def tensor(values):
            return torch.as_tensor(values, device=self.device)
        if self.map_errors is not None:
            self.map_errors.reset(ids, samples, [rows[i] for i in numbers])
        self.base_ms[ids] = tensor([s.base_delay_ms for s in samples])
        self.max_ms[ids] = tensor([self.cfg.max_delay_ms if s.latency else (0, 0, 0) for s in samples])
        self.jitter_ms[ids] = tensor([self.cfg.jitter_ms if s.latency else (0, 0, 0) for s in samples])
        self.seeds[ids] = tensor([s.jitter_seed for s in samples])
        if self.mode == 'nominal':
            return

        import mujoco
        model = self.sim.model
        trunk = self.trunk
        mass = tensor([s.mass_scale for s in samples])
        com = tensor([s.com_xy_m for s in samples])
        model.body_mass[ids, trunk] = self.nominal['body_mass'][trunk] * mass
        model.body_inertia[ids, trunk] = self.nominal['body_inertia'][trunk] * mass[:, None]
        model.body_ipos[ids, trunk, :2] = self.nominal['body_ipos'][trunk, :2] + com
        model.geom_friction[ids[:, None], self.foot_ids, 0] = tensor([s.friction for s in samples])[:, None]
        kp = tensor([s.kp_scale for s in samples])[:, None]
        kd = tensor([s.kd_scale for s in samples])[:, None]
        ctrl = self.ctrl_ids
        model.actuator_gainprm[ids[:, None], ctrl, 0] = self.nominal['actuator_gainprm'][ctrl, 0] * kp
        model.actuator_biasprm[ids[:, None], ctrl, 1] = self.nominal['actuator_biasprm'][ctrl, 1] * kp
        model.actuator_biasprm[ids[:, None], ctrl, 2] = self.nominal['actuator_biasprm'][ctrl, 2] * kd

        nominal, private = self.sim.mj_model, self.private_model
        means = []
        derived = {name: [] for name in self.derived}
        for s in samples:
            source = nominal
            if s.dynamics:
                # Uniform density scaling and translation of the whole mass
                # distribution: inertia about its own COM scales with the mass.
                private.body_mass[trunk] = nominal.body_mass[trunk] * s.mass_scale
                private.body_inertia[trunk] = nominal.body_inertia[trunk] * s.mass_scale
                private.body_ipos[trunk, :2] = nominal.body_ipos[trunk, :2] + s.com_xy_m
                mujoco.mj_setConst(private, self.private_data)
                source = private
            means.append(source.stat.meaninertia)
            for name in self.derived:
                derived[name].append(getattr(source, name).copy())
        self.means[ids] = tensor(means)
        for name, values in derived.items():
            field = getattr(model, name)
            field[ids] = torch.as_tensor(np.stack(values), dtype=field.dtype, device=self.device)

    def delay_parameters(self, ids):
        return self.base_ms[ids], self.max_ms[ids], self.jitter_ms[ids], self.seeds[ids]


class P2Env(V10Env):
    def __init__(self, *, stage, mode='train', num_envs=4096, seed=42, device='cuda:0',
                 cases=None, auto_reset=True, capture_metrics=True, config=None, max_stairs=None):
        cfg = STAGES[stage] if config is None else config
        if isinstance(cfg, dict):
            cfg = StageConfig(**cfg)
        domain = DomainRandomization(stage, mode, seed, cfg)
        super().__init__(num_envs=num_envs, course='P1', seed=seed, device=device, cases=cases,
                         auto_reset=auto_reset, setup_enabled=True, capture_metrics=capture_metrics, domain=domain,
                         max_stairs=max_stairs)

    def state_dict(self):
        state = super().state_dict()
        state['p2'] = dict(stage=self.domain.stage, mode=self.domain.mode, seed=self.seed,
                           config=asdict(self.domain.cfg))
        return state

    def load_state_dict(self, state, allow_num_env_change=False):
        stored = dict(state.get('p2', {}))
        if 'config' in stored:
            stored['config'] = asdict(StageConfig(**stored['config']))
        if stored != self.state_dict()['p2']:
            raise ValueError('P2 resume domain, stage or seed differs')
        return super().load_state_dict(state, allow_num_env_change)
