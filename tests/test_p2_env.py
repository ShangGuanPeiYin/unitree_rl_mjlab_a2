"""Domain draws and guarded integration regressions for the P2 physical environment."""
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from src.tasks.velocity.v10 import cases
from src.tasks.velocity.v10.env import V10Env
from src.tasks.velocity.v10.p2_env import P2Env, STAGES, draw_episode, load_stages


def test_seeded_episode_profiles_and_ladder():
    ids = [c['case_sha256'] for c in cases.suite('PPO', 'TRAIN', 1)]
    for stage, cfg in STAGES.items():
        sample = [draw_episode(i, 42, stage, 'train', cfg) for i in ids]
        assert len(set(s.jitter_seed for s in sample)) == len(ids)
        assert abs(sum(not s.latency and not s.dynamics for s in sample) / len(sample) - cfg.nominal_fraction) < .1
        combinations = {(s.latency, s.dynamics) for s in sample}
        if stage == 'A':
            assert combinations == {(False, False), (False, True), (True, False)}
        else:
            assert combinations == {(False, False), (False, True), (True, False), (True, True)}
        assert all(cfg.friction_range[0] <= s.friction <= cfg.friction_range[1] for s in sample)
        assert all(1-cfg.mass_fraction <= s.mass_scale <= 1+cfg.mass_fraction for s in sample)
        assert all(all(abs(v) <= cfg.com_xy_m for v in s.com_xy_m) for s in sample)
        for i in ids[:8]:
            assert draw_episode(i, 42, stage, 'train', cfg) == sample[ids.index(i)]
            p = draw_episode(i, 42, stage, 'perturbed', cfg)
            assert p.dynamics or p.latency
            n = draw_episode(i, 42, stage, 'nominal', cfg)
            assert n.mass_scale == 1 and n.base_delay_ms == (0,0,0)


@pytest.mark.parametrize('stage, fractions, limit, jitter, patch', [
    ('A', (.50, .25, .25, 0.), 5, 0, 0),
    ('B', (.35, .20, .25, .20), 10, 0, 1),
    ('C', (.25, .15, .20, .40), 10, 2, 2),
])
def test_progressive_curriculum(stage, fractions, limit, jitter, patch):
    from src.tasks.velocity.v10.p2_delay import P2Delay
    from src.tasks.velocity.v10.p2_map import MapErrors
    cfg = STAGES[stage]
    assert cfg.max_delay_ms == (limit,) * 3 and cfg.jitter_ms == (jitter,) * 3
    for mode in ('train', 'perturbed'):
        samples = [draw_episode(i, 42, stage, mode, cfg) for i in range(4096)]
        counts = Counter(int(s.dynamics) + 2*int(s.latency) for s in samples)
        for i, expected in enumerate(fractions):
            if mode == 'perturbed':
                expected = expected / (1 - fractions[0]) if i else 0.
            assert counts[i] / len(samples) == pytest.approx(expected, abs=.025)
            if not expected:
                assert counts[i] == 0
        assert all(0 <= x <= limit for s in samples for x in s.base_delay_ms)
    links = P2Delay(64, 'cpu', cfg.max_delay_ms)
    links.reset(links.ids, torch.zeros(64,45), torch.zeros(64,3,40,30),
                cfg.max_delay_ms, cfg.max_delay_ms, cfg.jitter_ms, links.ids)
    for i in range(3):
        assert links._packet_delay(links.ids, i).max() == limit
    errors = MapErrors(cfg, 64, 'cpu')
    errors.reset(links.ids, samples[:64], [dict(task='S_ROUTE', stairs=10)] * 64)
    assert not errors.profiles[:, 0].any() and not errors.profiles[:, 6].any()
    assert errors.profiles[:, 1].abs().max() == int(stage == 'C')
    for sample, row in zip(samples[:64], errors.profiles, strict=True):
        assert row[2] == (patch if sample.dynamics and sample.latency else 0)


def test_reject_ambiguous_mixtures_and_preserve_stress_profile():
    for change in (dict(dynamics_only_fraction=.6), dict(latency_only_fraction=None),
                   dict(joint_fraction=.1), dict(map_shift_y_cells=-1)):
        with pytest.raises(ValueError):
            replace(STAGES['A'], **change)
    old = load_stages(Path(cases.__file__).with_name('p2_stages_stress.json'))
    assert old['C'].map_shift_y_cells == old['C'].map_shift_cells == 2
    assert old['C'].max_delay_ms == (40,60,100)
    for stage in 'BC':
        assert all(s.dynamics and s.latency for s in
                   (draw_episode(i, 42, stage, 'perturbed', old[stage]) for i in range(32)))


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


def test_legacy_config_and_exact_a_sampling():
    import random
    from src.tasks.velocity.v10.p2_env import StageConfig
    cfg = StageConfig((.5,.75), .05, .005, .05, (10,20,20), (0,0,0), .25)
    for i in range(64):
        rng = random.Random(cases.digest(['P2-domain-v1', 'A', 42, i]))
        active = rng.random() >= .25
        dynamics = active and rng.random() < .5
        sample = draw_episode(i, 42, 'A', 'train', cfg)
        assert (sample.dynamics, sample.latency) == (dynamics, active and not dynamics)


def test_map_errors_only_on_captured_packet_and_targeted_bursts():
    from src.tasks.velocity.v10.p2_map import MapErrors
    from src.tasks.velocity.v10.p2_delay import P2Delay
    cfg = load_stages(Path(cases.__file__).with_name('p2_stages_stress.json'))['C']
    ids = torch.arange(4)
    errors = MapErrors(cfg, len(ids), 'cpu')
    samples = [draw_episode(i, 42, 'C', 'perturbed', cfg) for i in ids.tolist()]
    errors.reset(ids, samples, [dict(task='S_ROUTE', stairs=10)] * len(ids))
    # A clean world, a shifted world with a blind spot, a first-step freeze, and landing-edge loss.
    errors.profiles[:] = torch.tensor([(0,0,0,0,0,0,0,0),(1,0,2,20,15,0,0,10),
                                      (0,0,0,0,0,0,1,10),(0,0,0,0,0,0,2,10)])
    transport = P2Delay(4, 'cpu')
    prop = torch.zeros(4, 45)
    grid = torch.ones(4, 3, 40, 30)
    grid[:, 0] = torch.arange(1,41).view(1,40,1)
    source = grid.clone()
    x = torch.full((4,), -1.)
    cell_x = torch.full((4,40,30), 1.)
    cell_x[3,21:24] = 1.95
    transform = lambda selected, packet: errors.capture(selected, packet, x[selected], cell_x[selected])
    transport.reset(ids, prop, grid, (0,0,0), (0,0,0), (0,0,0), ids+20, transform=transform)
    assert torch.equal(transport.heightmap[0,:2], source[0,:2])
    assert torch.equal(transport.heightmap[1,:,0,4], torch.tensor([0.,0.,1.]))
    assert torch.equal(transport.heightmap[1,:,20,15], torch.tensor([0.,0.,1.]))
    assert transport.heightmap[1,0,10,5] == source[1,0,9,5]
    x[2:] = torch.tensor([-.3, 1.75])
    for step in range(1, 26):
        refreshed = torch.full((4,), step % 5 == 0, dtype=torch.bool)
        transport.advance(prop, grid, refreshed, transform=transform)
        if step in (5,10,15,20):
            assert transport.maps.last_capture[2] == 0
            assert transport.heightmap[2,2,0,0] == step / 25
            assert torch.equal(transport.heightmap[3,:,22,0], torch.tensor([0.,0.,1.]))
    assert transport.maps.last_capture[2] == 500
    assert transport.heightmap[3,1,22,0] == 1
    assert torch.equal(grid, source)
    errors.reset(ids[1:2], samples[1:2], [dict(task='F_WALK')])
    assert errors.capture_count.tolist() == [6,0,6,6]
