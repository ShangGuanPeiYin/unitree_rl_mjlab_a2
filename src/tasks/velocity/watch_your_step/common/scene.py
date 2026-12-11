"""A2 physical scene, 200 Hz simulation and 50 Hz control."""
from ...config.a2.eth_env_cfg import unitree_a2_eth_flat_env_cfg

def env_cfg(num_envs, seed, generator):
    cfg = unitree_a2_eth_flat_env_cfg()
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.scene.terrain.terrain_type = 'generator'
    cfg.scene.terrain.terrain_generator = generator
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.events = {}; cfg.curriculum = {}; cfg.metrics = {}; cfg.rewards = {}; cfg.terminations = {}
    cfg.observations = {'actor': cfg.observations['actor']}
    cfg.episode_length_s = 160.
    cfg.sim.nconmax = 64; cfg.sim.njmax = 600
    if cfg.decimation != 4 or abs(cfg.sim.mujoco.timestep-.005)>1e-12:
        raise ValueError('A2 physical timing differs')
    return cfg
