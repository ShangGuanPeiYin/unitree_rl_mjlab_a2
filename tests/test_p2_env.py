"""Domain draws and guarded integration regressions for the P2 physical environment."""
import os

import pytest
import torch

from src.tasks.velocity.v10 import cases
from src.tasks.velocity.v10.env import V10Env
from src.tasks.velocity.v10.p2_env import P2Env, STAGES, draw_episode


def test_seeded_episode_profiles_and_ladder():
    ids = [c['case_sha256'] for c in cases.suite('PPO', 'TRAIN', 1)]
    for stage, cfg in STAGES.items():
        sample = [draw_episode(i, 42, stage, 'train', cfg) for i in ids]
        assert len(set(s.jitter_seed for s in sample)) == len(ids)
        assert .1 < sum(not s.latency and not s.dynamics for s in sample) / len(sample) < .4
        assert all((s.latency != s.dynamics) if stage == 'A' else (s.latency and s.dynamics)
                   for s in sample if s.dynamics or s.latency)
        assert all(cfg.friction_range[0] <= s.friction <= cfg.friction_range[1] for s in sample)
        assert all(1-cfg.mass_fraction <= s.mass_scale <= 1+cfg.mass_fraction for s in sample)
        assert all(all(abs(v) <= cfg.com_xy_m for v in s.com_xy_m) for s in sample)
        for i in ids[:8]:
            assert draw_episode(i, 42, stage, 'train', cfg) == sample[ids.index(i)]
            p = draw_episode(i, 42, stage, 'perturbed', cfg)
            assert p.dynamics or p.latency
            n = draw_episode(i, 42, stage, 'nominal', cfg)
            assert n.mass_scale == 1 and n.base_delay_ms == (0,0,0)


gpu = pytest.mark.skipif(os.environ.get('P2_GPU_TEST') != '1', reason='explicit GPU physics test')


@gpu
def test_nominal_trajectory_and_stage_c_fields():
    from scripts.run_main_with_watchdog import install_capture_guard
    install_capture_guard()
    rows = cases.suite('PPO', 'TRAIN', 1)
    selected = [next(c for c in rows if c['task'] == role) for role in ('F_STOP', 'S_ROUTE')]
    args = dict(num_envs=2, seed=42, cases=selected, device='cuda:0', auto_reset=False)
    def trajectory(env):
        try:
            samples = []
            for i in range(12):
                value = torch.full((2,12), 0.1 * (i % 3), device='cuda:0')
                obs, reward, done, info = env.step(value)
                samples.append({**{k:v.cpu() for k,v in obs.items()},'reward':reward.cpu(),
                                'qpos':env.sim.data.qpos.cpu().clone(),'done':done.cpu()})
            return samples
        finally:
            env.close()
    baseline = trajectory(V10Env(**args, course='P1', setup_enabled=True))
    nominal = trajectory(P2Env(**args, stage='C', mode='nominal'))
    for a,b in zip(baseline, nominal):
        for k in a:
            torch.testing.assert_close(a[k], b[k], atol=1e-4, rtol=1e-4, msg=lambda msg:f'{k}: {msg}')

    env = P2Env(**args, stage='C', mode='perturbed')
    try:
        domain = env.domain
        ids = torch.arange(2, device=env.device)
        samples = domain.episodes
        expected = lambda v:torch.tensor(v, device=env.device)
        mass = expected([s.mass_scale for s in samples])
        trunk = domain.trunk
        f = env.sim.model
        torch.testing.assert_close(f.body_mass[ids,trunk], domain.nominal['body_mass'][trunk] * mass)
        torch.testing.assert_close(f.body_inertia[ids,trunk], domain.nominal['body_inertia'][trunk] * mass[:, None])
        torch.testing.assert_close(f.body_ipos[ids,trunk,:2], domain.nominal['body_ipos'][trunk,:2]+expected([s.com_xy_m for s in samples]))
        torch.testing.assert_close(f.geom_friction[:,domain.foot_ids,0], expected([s.friction for s in samples])[:,None].expand(-1,4))
        ctrl = domain.ctrl_ids
        torch.testing.assert_close(f.actuator_gainprm[:,ctrl,0], domain.nominal['actuator_gainprm'][ctrl,0] * expected([s.kp_scale for s in samples])[:,None])
        torch.testing.assert_close(f.actuator_biasprm[:,ctrl,2], domain.nominal['actuator_biasprm'][ctrl,2] * expected([s.kd_scale for s in samples])[:,None])
        stored = {k:getattr(f,k)[1].clone() for k in domain.fields}
        env._reset_ids(ids[:1])
        for k,original in stored.items():
            assert torch.equal(getattr(f,k)[1], original)
        contacted = False
        for _ in range(40):
            obs, reward, done, info = env.step(torch.zeros(2,12,device=env.device))
            assert torch.isfinite(reward).all()
            contact = env.sim.data.contact
            count = int(env.sim.data.nacon[0])
            if count:
                geom = contact.geom[:count]
                is_foot = torch.isin(geom, domain.foot_ids).any(dim=-1)
                if is_foot.any():
                    friction = contact.friction[:count][is_foot,0]
                    worlds = contact.worldid[:count][is_foot].long()
                    torch.testing.assert_close(friction,expected([s.friction for s in samples])[worlds])
                    contacted = True
                    break
        assert contacted
    finally:
        env.close()
