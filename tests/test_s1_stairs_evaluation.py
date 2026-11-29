"""Independent case coverage, denominator, pairing and physical cost checks."""
import copy
import json
import sys
import types

import pytest
import torch

from src.tasks.velocity.s1_stairs import evaluation as ev


def test_manifests_cover_exact_approved_groups_and_actual_distinct_states():
    assert len(ev.evaluation_groups('dev')) == 27
    assert len(ev.evaluation_groups('final')) == 63
    assert len(ev.evaluation_groups('keep')) == 37
    final = ev.build_manifest('final')
    assert len(final) == 6300
    assert len({r['case_sha256'] for r in final}) == 6300
    assert {r['width'] for r in final} == {.8, 1., 1.2, 1.6, 2.4, 3.2, 4.}
    assert {r['stairs'] for r in final} == {10, 20, 40}
    assert {r['speed'] for r in final} == {.3, .5, .6}
    assert all(r['encoding'] == 'G' and r['stop_mode'] == 'top' for r in final)
    assert final == ev.build_manifest('final')
    assert final != ev.build_manifest('final', seed=43)
    assert final[0]['initial_joint_offsets'] != final[1]['initial_joint_offsets']
    assert final[0]['spawn_x'] != final[1]['spawn_x']
    dev = ev.build_manifest('dev')
    assert not ({r['case_sha256'] for r in final} & {r['case_sha256'] for r in dev})
    keep = ev.evaluation_groups('keep')
    assert {task: sum(r['task'] == task for r in keep) for task in ('F_WALK', 'F_STAND', 'F_STOP', 'P_WALK', 'P_STOP')} == dict(F_WALK=3, F_STAND=1, F_STOP=6, P_WALK=9, P_STOP=18)
    assert all(r['speed'] == .5 for r in keep if r['task'].startswith('P_'))


def _report(kind, successes=None):
    n = ev.REPLICAS[kind]
    groups = {}
    for group in ev.evaluation_groups(kind):
        gid = group['group_id']
        passed = n if successes is None else successes
        groups[gid] = [dict(case_sha256=f'{gid}:{i}', group_id=gid, passed=i < passed,
                            reasons=[] if i < passed else ['terminal_failure'], windows={}) for i in range(n)]
    return dict(kind=kind, replicas=n, protocol=ev.PROTOCOL, complete=True, diagnostic_only=False,
                groups=groups, manifest_sha256='manifest', code_sha256='code', checkpoint_sha256='candidate')


def test_final_threshold_counts_all_failures_and_requires_every_group():
    base = _report('final')
    good = _report('final', 98)
    report = ev.compare_reports(good, base, final=True)
    assert report['passed'] and report['successes'] == 63 * 98 and report['denominator'] == 6300
    bad = copy.deepcopy(good)
    gid = next(iter(bad['groups']))
    bad['groups'][gid][97]['passed'] = False
    assert not ev.compare_reports(bad, base, final=True)['passed']
    bad = copy.deepcopy(good)
    bad['groups'][gid].pop()
    assert not ev.compare_reports(bad, base, final=True)['passed']
    bad = copy.deepcopy(good)
    del bad['groups'][gid]
    with pytest.raises(ValueError, match='coverage'):
        ev.compare_reports(bad, base, final=True)


def test_paired_identity_and_duplicate_cases_rejected():
    base = _report('dev')
    bad = copy.deepcopy(base)
    bad['code_sha256'] = 'new-code'
    with pytest.raises(ValueError, match='identity'):
        ev.compare_reports(bad, base)
    bad = copy.deepcopy(base)
    gid = next(iter(bad['groups']))
    bad['groups'][gid][0]['case_sha256'] = bad['groups'][gid][1]['case_sha256']
    with pytest.raises(ValueError, match='duplicate'):
        ev.compare_reports(bad, base)


def test_preservation_group_and_aggregate_limits_and_candidate_ranking():
    base = _report('keep')
    candidate = _report('keep', 98)
    good = ev.compare_reports(candidate, base, retention=True)
    assert good['passed'] and good['aggregate_success_rate_delta'] == -.02
    assert not ev.compare_reports(_report('keep', 97), base, retention=True)['passed']
    gid = next(iter(candidate['groups']))
    for row in candidate['groups'][gid][95:]:
        row['passed'] = False
    # The 5 point per-group boundary passes when the overall boundary still does.
    almost = _report('keep')
    almost['groups'][gid] = candidate['groups'][gid]
    assert ev.compare_reports(almost, base, retention=True)['passed']
    almost['groups'][gid][94]['passed'] = False
    bad = ev.compare_reports(almost, base, retention=True)
    assert not bad['passed'] and any('retention_group_drop:' in r for r in bad['reasons'])
    dev = ev.compare_reports(_report('dev', 19), _report('dev'))
    assert ev.candidate_rank(dev, good) == (.95, pytest.approx(.95))
    assert ev.candidate_rank(dev, bad) is None
    with pytest.raises(ValueError, match='identities'):
        ev.candidate_rank(dict(dev, candidate_sha256='different'), good)


def test_wilson_bounds_not_false_certainty():
    lo, hi = ev.wilson_interval(100, 100)
    assert .96 < lo < .97 and hi == 1.
    lo, hi = ev.wilson_interval(0, 100)
    assert lo == 0. and .03 < hi < .04
    assert ev.summarize_group([dict(case_sha256='x', passed=False, reasons=['timeout'], failure_tags=['timeout'])])['denominator'] == 1


def test_durable_evaluation_costs_never_refund_uncertain_step(tmp_path):
    path = tmp_path / 'costs.jsonl'
    costs = ev.EvaluationCosts(path)
    done = costs.reserve(20, dict(group='a'))
    costs.commit(done)
    uncertain = costs.reserve(20, dict(group='a'))
    resumed = ev.EvaluationCosts(path)
    assert resumed.report() == dict(charged_samples=40, executed_samples=20, uncertain_samples=20)
    resumed.commit(uncertain)
    assert resumed.report()['charged_samples'] == 40
    with pytest.raises(ValueError, match='already'):
        resumed.commit(done)


def test_cached_evaluation_requires_complete_content_bound_identity(tmp_path):
    identity = dict(code_sha256='a', checkpoint_sha256='b', manifest_sha256='c')
    report = dict(complete=True, physical_samples=12)
    path = tmp_path / 'cache.json'
    path.write_text(json.dumps(dict(identity=identity, report=report, report_sha256=ev.original_cases.digest(report))))
    assert ev._cache_read(path, identity) == report
    with pytest.raises(ValueError, match='identity'):
        ev._cache_read(path, dict(identity, checkpoint_sha256='new teacher'))
    damaged = dict(report, physical_samples=0)
    path.write_text(json.dumps(dict(identity=identity, report=damaged, report_sha256=ev.original_cases.digest(report))))
    with pytest.raises(ValueError, match='contents'):
        ev._cache_read(path, identity)


def test_suite_freezes_first_terminal_keeps_failure_denominator_and_charges_padding(tmp_path, monkeypatch):
    group = ev.evaluation_groups('dev')[0]
    manifest = ev.build_manifest('dev', replicas=2)[:2]
    for row in manifest:
        row['max_steps'] = 3
    monkeypatch.setattr(ev, 'evaluation_groups', lambda kind: [group])
    monkeypatch.setattr(ev, 'build_manifest', lambda *args: manifest)
    monkeypatch.setattr(ev, '_identity', lambda *args: dict(checkpoint_sha256='model', manifest_sha256='cases', code_sha256='a' * 64))

    class Policy(torch.nn.Module):
        def forward(self, obs):
            return torch.ones(2, 12)

    class Env:
        def __init__(self, **kwargs):
            assert kwargs['auto_reset'] is False
            self.step_id = 0

        def observe(self):
            return {'proprio': torch.zeros(2, 45)}

        def step(self, action):
            self.step_id += 1
            step = self.step_id
            if step > 1:
                assert (action[0] == 0).all()
            zero = torch.zeros(2)
            frame = dict(command=torch.full((2,), .3), position=torch.zeros(2, 3),
                         v_body=torch.zeros(2, 3), v_world=torch.zeros(2, 3), roll_deg=zero,
                         pitch_deg=zero, clearance=torch.full((2,), .4), safe_support=torch.ones(2, 4, dtype=torch.bool),
                         stable=torch.ones(2, dtype=torch.bool), phase=['CLIMB', 'CLIMB'],
                         top_event=torch.tensor([False, step == 3]), failure=torch.tensor([step == 1, False]),
                         timeout=torch.zeros(2, dtype=torch.bool),
                         failure_masks={name: torch.tensor([step == 1 and name == 'long_hit', False]) for name in ev.FAILURES})
            episodes = [dict(env_id=0)] if step == 1 else [dict(env_id=1)] if step == 3 else []
            return self.observe(), zero, torch.zeros(2, dtype=torch.bool), dict(frame=frame, episodes=episodes)

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, 'src.tasks.velocity.s1_stairs.env', types.SimpleNamespace(S1StairsEnv=Env))
    monkeypatch.setattr(ev, '_load_policy', lambda *args: Policy())
    report = ev.run_suite('unused', tmp_path / 'suite', kind='dev', replicas=2, device='cpu',
                          code_sha256='a' * 64, cache_dir=tmp_path / 'cache')
    assert report['physical_samples'] == 6
    assert report['effective_samples'] == 4 and report['padding_samples'] == 2
    assert report['tested_case_count'] == 2
    rows = report['groups'][group['group_id']]
    assert not rows[0]['passed'] and rows[0]['steps'] == 1 and rows[0]['failure_tags'] == ['long_hit']
    assert rows[1]['passed'] and rows[1]['steps'] == 3
    assert report['summaries'][group['group_id']]['success_rate'] == .5
    assert report['costs']['executed_samples'] == 6
    monkeypatch.setattr(ev, '_load_policy', lambda *args: pytest.fail('cache hit loaded a policy'))
    cached = ev.run_suite('unused', tmp_path / 'cached_suite', kind='dev', replicas=2, device='cpu',
                         code_sha256='a' * 64, cache_dir=tmp_path / 'cache')
    assert cached['cache_hit'] and cached['physical_samples'] == 0
    assert cached['costs']['charged_samples'] == 0
    assert cached['cached_physical_samples'] == cached['cached_costs']['executed_samples'] == 6


def test_follow_camera_keeps_platform_from_occluding_robot():
    # The old forward view was inside/behind the W=4 platform near its top.
    # Check the camera-to-base ray against real MuJoCo box geometry on the CPU.
    import mujoco
    import numpy as np
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="top" type="box" pos="9 0 1.995" size="7 2 .005" group="0"/>
    </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    scene = mujoco.MjvScene(model, maxgeom=100)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    for target in ([.73, 0., 1.27], [1.5, 0., 1.9], [2.4, 0., 2.4]):
        ev.configure_follow_camera(camera, target)
        mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), mujoco.MjvPerturb(),
                              camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
        position = np.mean([scene.camera[0].pos, scene.camera[1].pos], axis=0).astype(float)
        direction = np.asarray(target) - position
        length = np.linalg.norm(direction)
        hit = mujoco.mj_ray(model, data, position, direction / length,
                           np.ones(6, dtype=np.uint8), 1, -1, np.zeros(1, dtype=np.int32))
        assert hit < 0 or hit > length
