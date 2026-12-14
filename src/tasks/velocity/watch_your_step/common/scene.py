"""A2 physical scene, 200 Hz simulation and 50 Hz control."""
from ...config.a2.eth_env_cfg import unitree_a2_eth_flat_env_cfg

def env_cfg(num_envs, seed, generator, domain=None):
    cfg = unitree_a2_eth_flat_env_cfg()
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.scene.terrain.terrain_type = 'generator'
    cfg.scene.terrain.terrain_generator = generator
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.events = {}; cfg.curriculum = {}; cfg.metrics = {}; cfg.rewards = {}; cfg.terminations = {}
    if domain is not None:
        cfg.events["physical_domain"] = domain_event(domain)
    cfg.observations = {'actor': cfg.observations['actor']}
    cfg.episode_length_s = 160.
    cfg.sim.nconmax = 64; cfg.sim.njmax = 600
    if cfg.decimation != 4 or abs(cfg.sim.mujoco.timestep-.005)>1e-12:
        raise ValueError('A2 physical timing differs')
    return cfg


def domain_event(config):
    from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields
    import torch

    @requires_model_fields("body_mass", "geom_friction", recompute=RecomputeLevel.set_const)
    def randomize(env, env_ids):
        # One independent draw per world at construction. Scale both sides
        # of the contact pair so MuJoCo's max mixing preserves the variation.
        mj, model = env.sim.mj_model, env.sim.model
        base, = [i for i in range(mj.nbody) if mj.body(i).name.endswith('base_link')]
        def scales(amplitude):
            return torch.empty(env.num_envs, device=env.device).uniform_(1-amplitude,1+amplitude)
        model.body_mass[:, base] *= scales(config.mass)
        model.geom_friction[:, :, 0] *= scales(config.friction)[:, None]

    return EventTermCfg(func=randomize, mode="startup")
