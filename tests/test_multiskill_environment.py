"""Actual CPU collision geometry and task/reward invariants (no GPU claims)."""
from dataclasses import replace
import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from src.tasks.velocity.multiskill import geometry as geo
from src.tasks.velocity.multiskill import cases
from src.tasks.velocity.multiskill.contacts import reduce_contacts
from src.tasks.velocity.multiskill.env import MultiskillEnv, _generator, terrain_catalog
from src.tasks.velocity.multiskill.evaluation import EpisodeMetrics, run_evaluation
from src.tasks.velocity.multiskill.rewards import compute_reward, progress_reward, original_reward
from src.tasks.velocity.multiskill.tasks import TaskState


def compile_terrains(terrains):
    from mjlab.terrains.terrain_generator import TerrainGenerator
    origins = geo.atlas_origins(terrains)
    spec = mujoco.MjSpec()
    TerrainGenerator(_generator(terrains, origins, 42)).compile(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, origins


def ray(model, data, point):
    origin = np.array([point[0], point[1], 20.])
    gid = np.zeros(1, dtype=np.int32)
    normal = np.zeros(3)
    distance = mujoco.mj_ray(model, data, origin, np.array([0., 0., -1.]), None, 1, -1, gid, normal)
    return 20.-distance, normal


@pytest.mark.parametrize('terrain', [geo.Terrain('rough', amplitude=.08, terrain_seed=33),
    geo.Terrain('slope', slope_deg=-10), geo.Terrain('slope', slope_deg=10),
    geo.Terrain('chain', N=4, rise=.12, amplitude=.08, terrain_seed=57)])
def test_actual_compiled_heightfield_rays_match_triangle_query(terrain):
    model, data, origins = compile_terrains([terrain])
    points = np.random.default_rng(42).uniform([-9.9, -1.9], [-2.1, 1.9], (30, 2))
    z, valid, normal = geo.query_heightfield(torch.tensor(points), terrain)
    assert valid.all()
    for i, point in enumerate(points):
        height, ray_normal = ray(model, data, point+origins[0, :2])
        assert height == pytest.approx(float(z[i]), abs=4e-7)
        assert np.allclose(ray_normal, normal[i], atol=6e-6)
    hf = geo.heightfield(terrain)
    assert hf.max_slope <= math.tan(math.radians(10))+2e-6
    if terrain.kind != 'slope':
        assert float(np.ptp(hf.heights)) == pytest.approx(.08, abs=1e-7)
    else:
        # The rough peak-to-valley cap does not flatten a separate true slope.
        assert float(np.ptp(hf.heights)) > 5.


def test_parametric_thin_open_stairs_and_dynamic_width_have_real_collision():
    terrain = geo.Terrain('stairs', N=4, rise=.12, run=.3)
    model, data, _ = compile_terrains([terrain])
    for k in range(1, 5):
        height, _ = ray(model, data, ((k-.5)*.3, 0.))
        assert height == pytest.approx(k*.12)
    tread = [p for p in geo.boxes(terrain) if p.tread in range(1, 5)]
    assert all(p.thickness == .01 for p in tread)
    assert ray(model, data, (1.7, .7))[0] == pytest.approx(0.)
    platform = next(i for i in range(model.ngeom)
                    if np.allclose(model.geom_pos[i], (8.2, 0., .475)))
    model.geom_size[platform, 1] = 1.
    model.geom_rbound[platform] = np.linalg.norm(model.geom_size[platform])
    model.geom_aabb.reshape(model.ngeom, 2, 3)[platform, 1] = model.geom_size[platform]
    mujoco.mj_forward(model, data)
    assert ray(model, data, (1.7, .7))[0] == pytest.approx(.48)
    assert geo.query_map(torch.tensor([[1.7, .7]]), terrain, width=2.)[0].item() == pytest.approx(.48)


def test_upper_map_support_below_foot_and_swing_landing_are_distinct():
    terrain = geo.Terrain('stairs', N=4)
    point = torch.tensor([[.18, 0.]])
    assert geo.query_map(point, terrain)[0].item() == pytest.approx(.2)
    support, valid, _ = geo.query_support(torch.tensor([[.18, 0., .03]]), terrain)
    assert valid.item() and support.item() == 0.
    landing, valid = geo.query_landing(point, terrain, torch.tensor([[.5, 0.]]))
    assert valid.item() and landing.item() == pytest.approx(.4)
    # A coplanar final-tread/platform seam has no invisible safety boundary.
    pts = torch.tensor([[.8, 0.], [.8, .38], [.8, .55]])
    assert geo.safe_top(pts, torch.full((3,), .8), terrain, width=2.).tolist() == [True, False, False]


def test_full_catalog_actual_aabbs_are_disjoint_and_seeds_are_bounded():
    terrains = terrain_catalog()
    origins = geo.atlas_origins(terrains)
    assert len(terrains) == 67
    for i in range(1, len(terrains)):
        assert origins[i, 1]+terrains[i].bounds[2] >= origins[i-1, 1]+terrains[i-1].bounds[3]+2.-1e-7
    for t in terrains:
        if t.kind in ('rough', 'chain'):
            siblings = [x for x in terrains if replace(x, terrain_seed=0) == replace(t, terrain_seed=0)]
            assert len(siblings) == 8
            hf = geo.heightfield(t)
            assert float(np.ptp(hf.heights)) == pytest.approx(t.amplitude, abs=1e-7)
            assert hf.max_slope <= math.tan(math.radians(10))+1e-7
            if t.kind == 'chain':
                assert not hf.heights[0].any() and not hf.heights[-1].any()
                assert not hf.heights[:, 0].any() and not hf.heights[:, -1].any()
        if t.kind in ('flat', 'rough', 'slope'):
            assert t.bounds == (-16., 16., -16., 16.)


def test_sparse_contacts_keep_all_segments_of_scene_and_use_hfield_normal():
    # Robot foot 0 contacts hfield 1 and adjoining ground 2 in scene 7;
    # unrelated scene 8's geom 3 must contribute no force.
    geom = torch.tensor([[1, 0], [2, 0], [3, 0], [0, 1]])
    world = torch.zeros(4, dtype=torch.long)
    point = torch.tensor([[0., 0., .35], [0., 0., 0.], [0., 0., 0.], [0., 0., .35]])
    normal = torch.tensor([[0., .1, .995], [0., 0., 1.], [0., 0., 1.], [0., -.1, -.995]])
    force = torch.tensor([[0., 0., 7.], [0., 0., 6.], [0., 0., 100.], [0., 0., -8.]])
    result = reduce_contacts(geom, world, point, normal, force,
        torch.tensor([0,-1,-1,-1]), torch.full((4,), -1, dtype=torch.long),
        torch.tensor([-1,7,7,8]), torch.zeros(4), torch.tensor([False,True,False,False]),
        torch.tensor([-1,0,0,0]), torch.zeros(4), torch.tensor([7]), 1)
    assert result['upward'][0, 0] == 21.
    assert result['foot_force'][0, 0, 2] == 21.
    assert result['bottom_force'][0, 0] == 21.
    assert result['point'][0, 0, 2] == pytest.approx(.25)
    assert result['tread'][0, 0] == 0
    # A side normal cannot become upward support just because z-force is large.
    normal[:] = torch.tensor([1., 0., 0.])
    result = reduce_contacts(geom, world, point, normal, force,
        torch.tensor([0,-1,-1,-1]), torch.full((4,), -1, dtype=torch.long),
        torch.tensor([-1,7,7,8]), torch.zeros(4), torch.tensor([False,True,False,False]),
        torch.tensor([-1,0,0,0]), torch.zeros(4), torch.tensor([7]), 1)
    assert not result['upward'].any()


def task_case(task, **extra):
    return dict(task=task, terrain=dict(N=2, rise=.08, run=.2), command=[.3,0.,0.],
                max_steps=10000, spawn_x=-12. if task == 'CHAIN' else 0., **extra)


def task_row(x=0., **extra):
    return dict(position=[x,0.,.4], yaw=0., failure=False, **extra)


def test_stop_exact_ramp_hold_restart_action_time_commands():
    state = TaskState(task_case('STOP', stop_mode='ramp_2s'))
    for _ in range(500):
        assert state.phase == 'WALK'
        assert not state.advance(task_row())['done']
    for k in range(100):
        assert state.phase == 'DECEL'
        assert state.command == pytest.approx([.3*(1-k/100),0.,0.])
        assert state.request == [0.,0.,0.]
        state.advance(task_row())
    for k in range(1000):
        assert state.phase == 'HOLD' and state.command == [0.,0.,0.]
        out = state.advance(task_row())
        assert out['stop_event'] == (k == 999)
    for k in range(250):
        assert state.phase == 'RESTART' and state.command == [.3,0.,0.]
        out = state.advance(task_row())
        assert out['done'] == (k == 249)
    assert state.step == 1850 and out['success']


def test_quality_failure_preserves_task_completion_and_reward_penalty(tmp_path):
    from test_multiskill_evaluation import frame

    group = next(g for g in cases.groups('dev','A',0) if g['task']=='FLAT' and g['command']==[-.15,0.,0.])
    manifest = [cases.case_from_group(group, i) for i in range(3)]
    records = {}

    class StationaryEnv:
        def __init__(self, *, cases, **kwargs):
            self.cases = cases
            self.states = [TaskState(c) for c in cases]
            self.metrics = [EpisodeMetrics(c) for c in cases]
            self.episode_ids = [0] * len(cases)
            self.states[2].max_steps = 10

        def observe(self):
            return {'proprio': torch.zeros(3, 45)}

        def step(self, actions):
            rows = []
            for i, (case, state) in enumerate(zip(self.cases, self.states)):
                row = frame('WALK', case['command'], position=(case['spawn_x'],0.,.4),
                            v_world=[0.,0.,0.], failure=i==1 and state.step==9)
                if state.done:
                    row.update(physical_failure=False,task_completed=False,support_band_index=-1)
                else:
                    out, record = MultiskillEnv._advance_task(self, i, row)
                    row.update(failure=out['failure'])
                    if record is not None:
                        records[i] = record
                        assert out['failure'] and not out['success']
                        inputs = reward_input()
                        inputs['failure'].fill_(out['failure'])
                        assert (compute_reward(inputs)[1]['weighted']['failure'] == -10.).all()
                rows.append(row)
            packed = {key:[row[key] for row in rows] for key in rows[0]}
            return self.observe(), torch.zeros(3), torch.tensor([s.done for s in self.states]), {'frame':packed}

        def close(self):
            pass

    report = run_evaluation(None,tmp_path/'eval',suite='dev',stage='A',level=0,device='cpu',
        code_sha256='f'*64,manifest=manifest,policy=lambda obs:torch.zeros(3,12),
        policy_identity='stationary',env_factory=StationaryEnv)
    assert report['successes'] == 0 and report['denominator'] == 3
    assert records[0]['task_completed'] and not records[0]['physical_failure'] and not records[0]['timeout']
    assert records[0]['reasons'] == ['missing_directional_motion:WALK','motion_tracking:WALK']
    assert records[1]['physical_failure'] and not records[1]['task_completed']
    assert records[2]['timeout'] and not records[2]['physical_failure'] and not records[2]['task_completed']
    reasons = report['summaries'][group['group_id']]['reasons']
    assert reasons['terminal_failure'] == reasons['incomplete_task'] == 2
    assert reasons['timeout'] == reasons['motion_tracking:WALK'] == 1


@pytest.mark.parametrize('n,expected', [(2,((2,),(1,))), (4,((3,4),(2,),(1,))),
                                       (10,((7,8,9,10),(4,5,6),(1,2,3)))])
def test_down_bands_are_nonempty_ordered_real_contact_groups(n, expected):
    assert geo.support_bands(n) == expected
    case = task_case('DOWN');case['terrain']['N'] = n;case['command'] = [-.15,0.,0.]
    state = TaskState(case)
    state.advance(task_row(support_tread_index=[1,1,-1,-1]))
    assert state.band_next == 0  # low contact cannot skip upper band
    for band in expected:
        state.advance(task_row(support_tread_index=[band[0],-1,-1,-1]))
    assert state.band_next == len(expected)
    for k in range(5):
        out = state.advance(task_row(-.81, support_tread_index=[0]*4,
            foot_bottom_contact=[True]*4, foot_position_local=[[-1.,0.,0.]]*4))
        assert out['done'] == (k == 4)
    assert out['bottom_event'] and out['success']


def test_chain_phase_transition_preserves_clock_and_reference():
    state = TaskState(task_case('CHAIN', down_speed=-.15, stop_mode='instant'))
    state.advance(task_row(-.8));assert state.phase == 'CLIMB'
    state.advance(task_row(.8, top_condition=True));state.advance(task_row(.8, top_condition=True))
    assert state.phase == 'POST_WALK' and state.step == 3
    state.advance(task_row(1.61));assert state.phase == 'HOLD'
    for _ in range(1000):state.advance(task_row(1.61))
    assert state.phase == 'DOWN' and state.step == 1004 and state.command == [-.15,0.,0.]
    assert state.segment_x == 1.61 and state.down_start_x == 1.61
    for _ in range(400):out = state.advance(task_row(1.5))
    assert out['failure']  # uphill orientation alone does not count as reversing


def test_down_simultaneous_adjacent_bands_advance_but_missing_band_never_skips():
    state = TaskState(task_case('DOWN'))
    state.advance(task_row(support_tread_index=[2, 1, -1, -1]))
    assert state.band_next == 2
    case = task_case('DOWN'); case['terrain']['N'] = 4
    state = TaskState(case)
    state.advance(task_row(support_tread_index=[4, 1, -1, -1]))
    assert state.band_next == 1  # Middle tread 2 has not physically supported.
    state.advance(task_row(support_tread_index=[2, 1, -1, -1]))
    assert state.band_next == 3


def reward_input():
    n = 2
    torch.manual_seed(133)
    f = lambda width: torch.randn(n, width)*.1
    b = torch.tensor([True, False])
    t = dict(command=torch.tensor([[.5,0.,0.],[.3,.2,.4]]), body_velocity=f(3), angular_velocity=f(3),
        body_angular_velocity=torch.tensor([[.4,-.3,.7],[-.2,.6,.1]]), post_yaw_error=torch.tensor([.7,-.3]),
        yaw_error=torch.tensor([.6,-.4]), projected_gravity=f(3), g_level=torch.ones(n), q=f(12),
        q0=torch.zeros(n,12), qdot=f(12), reward_contact=b[:,None].expand(n,4), cruise=torch.ones(n,dtype=torch.bool),
        foot_velocity=torch.randn(n,4,3)*.1, base_surface_valid=torch.ones(n,dtype=torch.bool),
        base_z=torch.tensor([.5,.6]),base_surface_height=torch.zeros(n),foot_surface_valid=torch.ones(n,4,dtype=torch.bool),
        foot_site_z=torch.full((n,4),.12),foot_surface_height=torch.zeros(n,4),foot_is_stairs=torch.ones(n,4,dtype=torch.bool),
        hard_limits=torch.tensor([[-2.,2.]]*12),action=f(12),previous_action=f(12),previous_qdot=f(12),
        airtime_reward=torch.tensor([.2,.3]),q_applied=f(12),local_y=torch.tensor([.05,-.1]),heading_speed=torch.tensor([.7,.1]),
        stable=b, failure=torch.zeros(n,dtype=torch.bool),top=b,success=torch.zeros(n,dtype=torch.bool),delta_x=torch.tensor([.01,-.01]),
        up_task=torch.ones(n,dtype=torch.bool),world_velocity=f(3),action_yaw=torch.tensor([.6,-.4]),yaw_rate=torch.tensor([.8,-.2]),
        normal_velocity=torch.tensor([.2,.3]),plane_gravity=f(3),new_pitch_level=torch.ones(n),clearance=torch.tensor([.5,.6]),
        route_enabled=torch.ones(n,dtype=torch.bool),request=torch.tensor([[.5,0.,0.],[.3,.2,.4]]),hold_phase=torch.zeros(n,dtype=torch.bool),
        landing_height=torch.zeros(n,4),landing_valid=torch.ones(n,4,dtype=torch.bool),delta_world=f(3),chain_task=torch.zeros(n,dtype=torch.bool),
        bottom=torch.zeros(n,dtype=torch.bool),stop_event=torch.zeros(n,dtype=torch.bool),contact_density=torch.tensor([1.5,0.]),
        climb_phase=torch.ones(n,dtype=torch.bool),padding=torch.zeros(n,dtype=torch.bool))
    return t


def test_up_reward_matches_original_with_nonzero_body_rotation_and_post_heading():
    frame = reward_input()
    original_frame = dict(frame, command=frame['command'][:,0], angular_velocity=frame['body_angular_velocity'],
                          yaw_error=frame['post_yaw_error'])
    expected, terms = original_reward(original_frame)
    actual, got = compute_reward(frame)
    assert torch.equal(actual, expected-.02*frame['contact_density'])
    for key in terms['weighted']:
        assert torch.equal(terms['weighted'][key], got['weighted'][key]), key


def test_progress_is_rotation_invariant_signed_capped_and_zero_for_pure_yaw():
    delta = torch.tensor([[.012,0.,0.],[0.,.012,0.],[-.012,0.,0.],[0.,.012,0.]])
    cmd = torch.tensor([[.6,0.,0.],[.6,0.,0.],[-.6,0.,0.],[0.,0.,.5]])
    yaw = torch.tensor([0.,math.pi/2,0.,0.])
    result = progress_reward(delta,cmd,yaw)
    assert torch.allclose(result,torch.tensor([.0048,.0048,.0048,0.]),atol=1e-8)
    assert progress_reward(-delta[:1],cmd[:1],yaw[:1]).item() < 0
