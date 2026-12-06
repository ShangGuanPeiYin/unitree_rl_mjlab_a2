"""Recovery V2 matched diagnostic, stop-rule and direction-telemetry evidence."""
from collections import defaultdict
import json

import pytest
import torch

from src.tasks.velocity.multiskill import cases, curriculum_v2, diagnostics_v2 as diag
from src.tasks.velocity.multiskill.evaluation import summarize_group
from src.tasks.velocity.multiskill.learning import collect_rollout
from src.tasks.velocity.multiskill.spec import Curriculum
from test_multiskill_learning import AliasingEnv, TinyModel, at_boundary


def _write_report(path, manifest, *, formal, edit=None, checkpoint_sha='c'*64):
    """Synthetic, non-physical groups for exercising result validation."""
    groups = defaultdict(list)
    for case in manifest:
        groups[case['group_id']].append(case)
    identity = dict(action_mode='deterministic_mean', control_dt=.02, checkpoint_sha256=checkpoint_sha, code_sha256='a'*64,
                    manifest_sha256=cases.digest(manifest))
    (path / 'manifest.json').write_text(json.dumps(manifest))
    summaries = {}
    for gid, expected in groups.items():
        records = []
        for c in expected:
            requested = [abs(x) * 18. for x in c['command']]
            segment = dict(phase='WALK', command_match=True, scored=900, requested=requested,
                           actual=requested.copy(), rmse_xy=0., rmse_yaw=0.)
            row = dict(group_id=gid, task=c['task'], case_sha256=c['case_sha256'], passed=True,
                       physical_failure=False, timeout=False, valid=True, task_completed=True,
                       segments=[segment], reasons=[], compiled_heightfield_sha256=c['case_sha256'])
            if edit:
                edit(c, row)
            records.append(row)
        cache = dict(identity=identity, case_ids=[x['case_sha256'] for x in expected], results=records)
        (path / (gid + '.json')).write_text(json.dumps(cache))
        summaries[gid] = summarize_group(records, suite='dev', expected_cases=expected, require_geometry=True)
    return dict(suite='dev', stage='A', level=0, denominator=len(manifest), identity=identity,
                protocol=diag.PROTOCOL, checkpoint_sha256=identity['checkpoint_sha256'],
                manifest_sha256=identity['manifest_sha256'], invalid_count=0, complete_suite=formal,
                passed=all(s['passed'] for s in summaries.values()),
                summaries=summaries, successes=sum(s['successes'] for s in summaries.values()), accounting={})


def test_diagnostic_lesson_thresholds_independent_of_formal_success(tmp_path, monkeypatch):
    course = Curriculum(training_profile='recovery-v2', completed_rounds=825, stage_rounds=825)
    def edit(c, row):
        s = row['segments'][0]
        s.update(rmse_xy=.15, rmse_yaw=.22, actual=[.7 * d for d in s['requested']])
        row['passed'] = False
        if c['index'] >= 16:
            row['physical_failure'] = True
        if c['index'] == 15 and c['skill'] == 'LEFT':
            s['actual'][1] *= -1
        if c['index'] == 15 and c['skill'] == 'TURN_RIGHT':
            s['rmse_yaw'] = .221
    checkpoint = tmp_path / 'scheduled.pt'
    checkpoint.write_bytes(b'evaluated policy')
    bound_sha = diag.sha256(checkpoint)
    def fake_run(checkpoint, output, **kwargs):
        assert kwargs['ledger_path'] == tmp_path / 'ledger.jsonl'
        assert kwargs['suite'] == 'dev' and kwargs['stage'] == 'A' and kwargs['level'] == 0
        assert len(kwargs['manifest']) == 100 and all(c['suite']=='diagnostic' for c in kwargs['manifest'])
        return _write_report(output, kwargs['manifest'], formal=False, edit=edit, checkpoint_sha=bound_sha)
    monkeypatch.setattr(diag, 'run_evaluation', fake_run)
    ledger = tmp_path / 'ledger.jsonl'
    with pytest.raises(ValueError, match='scheduled'):
        diag.run_diagnostics(checkpoint, tmp_path, course, ledger_path=ledger, code_sha256='b'*64)
    wrong = tmp_path / 'wrong.pt'
    wrong.write_bytes(b'different policy')
    with pytest.raises(ValueError, match='scheduled'):
        diag.run_diagnostics(wrong, tmp_path, course, ledger_path=ledger, code_sha256='a'*64)
    assert course.last_diagnostic_round == -1
    result = diag.run_diagnostics(checkpoint, tmp_path, course, ledger_path=ledger, code_sha256='a'*64)
    assert result['successes'] == dict(BACKWARD=16, LEFT=15, RIGHT=16, TURN_LEFT=16, TURN_RIGHT=15)
    assert set(result['promoted']) == {'BACKWARD', 'RIGHT', 'TURN_LEFT'}
    assert result['levels_before'] == curriculum_v2.initial_levels()
    assert result['levels_after'] == course.skill_levels and not result['formal_eligible']
    assert json.loads((tmp_path/'diagnostic.json').read_text()) == result
    with pytest.raises(ValueError, match='not due'):
        diag.run_diagnostics(None, tmp_path, course, ledger_path=tmp_path / 'ledger.jsonl')


def test_guard_matches_fixed_denominators_directions_and_regression(tmp_path):
    manifest = cases.build_manifest('dev',stage='A',level=0)
    report = _write_report(tmp_path, manifest, formal=True)
    first = diag.protection_gate(report, tmp_path)
    assert first['passed'] and len(first['passed_groups']) == 35
    assert first['metrics']['signed_speed']['backward_fast'] == pytest.approx(-.5)
    def edit(c, row):
        if c['task'] == 'UP' and c['index'] == 0:
            row['passed'] = False
        if c['task'] != 'FLAT':
            return
        x, y, yaw = c['command']
        if y == 0 and yaw == 0 and x > 0 and c['index'] <= 1:
            row['passed'] = False
        if x == -.15 and c['index'] < 5:
            row['passed'] = False
        if y == .25:
            row['segments'][0]['actual'][1] = .08 * 18
            if c['index'] < 3:
                row.update(physical_failure=True, task_completed=False, passed=False)
        if yaw == -.5:
            row['segments'][0]['actual'][2] *= -1
    report = _write_report(tmp_path, manifest, formal=True, edit=edit)
    gate = diag.protection_gate(report, tmp_path, first['passed_groups'])
    assert not gate['passed'] and set(gate['passed_groups']) == set(first['passed_groups'])
    assert all(k in gate['reasons'] for k in ('speed:left', 'speed:turn_right', 'forward_success_rate',
                                              'up_success_rate', 'flat_physical_failure_rate'))
    assert len([k for k in gate['reasons'] if k.startswith('regressed:')]) == 1
    assert gate['metrics']['signed_speed']['left'] == pytest.approx(.08 * 17/20)
    assert gate['metrics']['signed_speed']['turn_right'] == pytest.approx(.5)
    with pytest.raises(ValueError, match='aggregate passed'):
        diag.protection_gate(dict(report, passed=True), tmp_path)
    report['complete_suite'] = False
    with pytest.raises(ValueError, match='incomplete'):
        diag.protection_gate(report, tmp_path)
    report['complete_suite'] = True
    group = next(iter(report['summaries']))
    report['summaries'][group]['successes'] = -1
    with pytest.raises(ValueError, match='differs'):
        diag.protection_gate(report, tmp_path)


class _RecoveryEnv(AliasingEnv):
    def __init__(self):
        super().__init__()
        self.current_cases = [dict(task='FLAT', skill=skill, skill_level=1) for skill in
                              ('BACKWARD', 'LEFT', 'RIGHT', 'TURN_LEFT', 'TURN_RIGHT', 'FORWARD')]

    def step(self, actions):
        obs, reward, done, info = super().step(actions)
        n = self.num_envs
        cmd = torch.tensor([[-.5,0,0], [0,.25,0], [0,-.25,0], [0,0,.5], [0,0,-.5], [.3,0,0]])
        info['metadata'] = dict(control_step=[self.control - 1] * n)
        info['terminal_observation']['privileged'][:, 3:7] = 1.
        if self.control == 2:
            info['terminal_observation']['privileged'][:, 3] = 0.
        info['frame'] = dict(command=cmd, v_body=cmd * .5, yaw_rate=cmd[:, 2] * .5,
                             safe_support=torch.ones(n, 4, dtype=torch.bool),
                             foot_tangent_speed=torch.full((n, 4), .03),
                             stable=torch.zeros(n, dtype=torch.bool),
                             in_ramp=torch.zeros(n, dtype=torch.bool))
        info['reward_terms'] = dict(weighted=dict(velocity=torch.full((n,), .02),
                                                  start_event=torch.zeros(n)))
        if self.control == 1:
            info['episodes'] = [dict(env_id=1, task='FLAT', success=False, physical_failure=True,
                                     task_completed=False, timeout=False, reasons=['terminal_failure'], segments=[])]
            self.current_cases[1] = dict(task='FLAT', skill='RIGHT', skill_level=2)
        return obs, reward, done, info


def test_skill_metrics_follow_action_time_lane_even_on_reset():
    model = TinyModel()
    model.training_profile = 'recovery-v2'
    model, learner = at_boundary(model, number=801)
    env = _RecoveryEnv()
    sample, stats = collect_rollout(env, model, horizon=2, microbatch=3)
    assert stats['per_task']['FLAT']['physical_samples'] == 12
    left = stats['per_skill']['LEFT']
    assert left['physical_samples'] == 1 and left['physical_failure'] == 1 and left['completed'] == 1
    assert stats['per_skill']['RIGHT']['level_samples'] == {1: 2, 2: 1}
    row = stats['per_skill']['BACKWARD']
    assert row['all']['vx']['completion'] == pytest.approx(.5)
    assert row['target_samples'] == 2 and row['target_mean_vx'] == pytest.approx(-.25)
    assert row['after_2s']['vy']['completion'] is None
    assert row['reward_per_second'] == pytest.approx(1.)
    assert row['first_lift_mean_s'] == pytest.approx(.04)
    assert row['supported_foot_slip_mps'] == pytest.approx(.03)
    assert row['four_support_fraction'] == 1.
    assert sample['skill_ids'].numel() == 12
    metrics = learner.update(sample, 801)
    assert 0 <= metrics['policy_clip_fraction'] <= 1
    assert 0 <= metrics['value_clip_fraction'] <= 1
    assert len(metrics['action_std']) == len(metrics['per_skill']['LEFT']['sampled_action_std']) == 12
    assert metrics['per_skill']['LEFT']['samples'] == 1
    assert metrics['per_skill']['LEFT']['advantage_std'] == 0.
    json.dumps([metrics, stats], allow_nan=False)


def test_reverse_summary_excludes_forward_and_ramp_samples_even_when_ramp_is_negative():
    class Transition(_RecoveryEnv):
        def step(self, actions):
            obs, reward, done, info = super().step(actions)
            frame = info['frame']
            if self.control == 1:
                frame['command'][0, 0] = .3
                frame['v_body'][0, 0] = .25
            elif self.control == 2:
                frame['in_ramp'][0] = True
                frame['v_body'][0, 0] = -.125
            return obs, reward, done, info

    model = TinyModel()
    model.training_profile = 'recovery-v2'
    model, _ = at_boundary(model, number=801)
    for horizon in (2, 3):
        _, stats = collect_rollout(Transition(), model, horizon=horizon, microbatch=3)
        backward = stats['per_skill']['BACKWARD']
        assert backward['physical_samples'] == horizon
        assert backward['target_samples'] == horizon - 2
        if horizon == 2:
            assert backward['target_mean_vx'] is None
        else:
            assert backward['target_mean_vx'] == pytest.approx(-.25)
            assert backward['mean_actual_velocity']['vx'] == pytest.approx(-.125 / 3)
