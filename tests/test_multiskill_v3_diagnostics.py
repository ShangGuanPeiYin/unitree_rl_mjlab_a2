"""Evidence replay and progress/maintenance protection without GPU sampling."""
from collections import Counter
import json

import pytest

from src.tasks.velocity.multiskill import cases, diagnostics_v3 as diag
from src.tasks.velocity.multiskill.curriculum_v3 import DIRECTIONS
from src.tasks.velocity.multiskill.evaluation import grade_case
from src.tasks.velocity.multiskill.spec import Curriculum
from test_multiskill_evaluation import motion_trace
from test_multiskill_v2_diagnostics import _write_report


def _evidence(directory, manifest, formal, edit, bound='c'*64):
    def populate(c, row):
        row.update(invalid_reasons=[], steps=min(1000, c['max_steps']))
        row['segments'][0]['count'] = 1000
        edit(c, row)
    report = _write_report(directory, manifest, formal=formal, edit=populate, checkpoint_sha=bound)
    identity = report['identity']
    identity['protocol'] = diag.PROTOCOL
    for gid in report['summaries']:
        path = directory / (gid + '.json')
        group = json.loads(path.read_text())
        group['identity'] = identity
        path.write_text(json.dumps(group))
    (directory / 'identity.json').write_text(json.dumps(identity))
    (directory / 'result.json').write_text(json.dumps(report))
    return report


def test_diagnostic_pure_commands_and_supported_start():
    manifest = diag.diagnostic_manifest()
    assert manifest == diag.diagnostic_manifest()
    assert Counter(r['skill'] for r in manifest) == dict.fromkeys(DIRECTIONS, 20)
    assert len({r['seed'] for r in manifest}) == 120
    for c in manifest:
        assert c['task'] == 'FLAT' and c['suite'] == 'diagnostic' and c['max_steps'] == 1000
        assert tuple(c['command']) == cases.COMMANDS[2 + DIRECTIONS.index(c['skill'])]
        assert c['terrain']['terrain_seed'] not in cases.training_seed_pool(c['terrain'])
    for case in manifest[::20]:
        trace = motion_trace(case)
        result = grade_case(case, trace)
        assert result['passed'] and result['start_step'] == 15
        for frame in trace[:100]:
            frame['foot_tangent_speed'] = [.2] * 4
        delayed = grade_case(case, trace)
        assert delayed['start_step'] is None
        assert delayed['segments'] == result['segments']


def test_diagnostic_binding_replay_and_once_only(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'bound.pt'
    checkpoint.write_bytes(b'pure directions')
    course = Curriculum(training_profile='recovery-v3', completed_rounds=925, last_diagnostic_round=900)
    def edit(case, row):
        segment = row['segments'][0]
        segment.update(rmse_xy=.15, rmse_yaw=.22, actual=[.7*d for d in segment['requested']])
        row.update(start_step=39 if case['index'] < 9 else None, passed=False)
        if case['index'] >= 16:
            row.update(task_completed=False, timeout=True)
        if case['skill'] == 'TURN_RIGHT' and case['index'] == 2:
            segment['actual'][2] *= -1
    report = _evidence(tmp_path, diag.diagnostic_manifest(), False, edit, diag.sha256(checkpoint))
    monkeypatch.setattr(diag, 'run_evaluation', lambda *args, **kwargs: report)
    def run(code='a'*64):
        return diag.run_diagnostics(checkpoint, tmp_path, course, code_sha256=code, ledger_path=tmp_path/'ledger')
    with pytest.raises(ValueError, match='scheduled'):
        run('b'*64)
    assert course.last_diagnostic_round == 900
    result = run()
    assert result['successes'] == dict(dict.fromkeys(DIRECTIONS, 16), TURN_RIGHT=15)
    assert result['motion']['BACKWARD_FAST']['start_rate'] == .45
    assert result['motion']['BACKWARD_FAST']['sustained_rate'] == .8
    assert result['motion']['BACKWARD_FAST']['completion'] == pytest.approx(.56)
    assert result['levels_before']['LEFT']['streak'] == 0
    assert course.skill_levels['LEFT']['streak'] == 1 and not course.unlocks['DOWN']
    with pytest.raises(ValueError, match='not due'):
        run()


def test_staged_protection_rechecks_evidence_and_failures(tmp_path):
    manifest = cases.build_manifest('dev', stage='A', level=0)
    speeds = [.04, .075, .04, .04, 0., 0.]

    def edit(case, row):
        if case['task'] == 'FLAT' and tuple(case['command']) in cases.COMMANDS[2:8]:
            index = cases.COMMANDS[2:8].index(tuple(case['command']))
            axis = index // 2
            row['segments'][0]['actual'][axis] = 18 * speeds[index]
            row['passed'] = False
            if index == 2 and case['index'] == 0:
                row.update(task_completed=False, timeout=True)
            elif index == 2:
                row['segments'][0]['actual'][axis] *= 20/19

    def evaluate(n):
        return diag.protection_gate(report, tmp_path, number=n, checkpoint_sha256='c'*64, code_sha256='a'*64)

    report = _evidence(tmp_path, manifest, True, edit)
    first = evaluate(1000)
    assert first['passed'] and len(first['passed_groups']) == 29
    assert first['metrics']['signed_speed']['backward_slow'] == pytest.approx(-.04)
    assert first['metrics']['projected_speed']['left'] == pytest.approx(.04)
    assert len(evaluate(1100)['reasons']) == 6
    speeds[1] = .074
    report = _evidence(tmp_path, manifest, True, edit)
    assert evaluate(1000)['reasons'] == ['speed:backward_fast']
    speeds[:] = [.08, .15, .08, .08, .15, .15]
    report = _evidence(tmp_path, manifest, True, edit)
    assert evaluate(1100)['passed']
    speeds[3:] = [0., 0., 0.]
    report = _evidence(tmp_path, manifest, True, edit)
    assert not evaluate(1000)['passed']
    path = tmp_path / (manifest[0]['group_id'] + '.json')
    group = json.loads(path.read_text())
    original = group['results'][0]['case_sha256']
    group['results'][0]['case_sha256'] = group['results'][1]['case_sha256']
    path.write_text(json.dumps(group))
    with pytest.raises(ValueError, match='cache'):
        evaluate(1000)
    group['results'][0]['case_sha256'] = original
    group['results'][0]['segments'][0]['rmse_xy'] = float('nan')
    path.write_text(json.dumps(group))
    with pytest.raises(ValueError, match='Out of range'):
        evaluate(1000)
