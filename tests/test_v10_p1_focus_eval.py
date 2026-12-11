import json

import pytest

from src.tasks.velocity.v10 import cases, spec
from src.tasks.velocity.v10.p1_focus_eval import STAIR_GROUPS, compare, diagnostic_cases, main


def test_diagnostic_plan_is_fixed_independent_and_read_only(tmp_path, capsys):
    output = tmp_path/'unused'
    main(['--plan-only', '--output-dir', str(output)])
    info = json.loads(capsys.readouterr().out)
    manifest = diagnostic_cases()
    assert info['diagnostic_only'] and info['case_count'] == 26
    assert info['suite_sha256'] == cases.digest(manifest)
    assert set(info['cases_by_task']) == set(spec.ROLES)
    assert not output.exists()
    stairs = [c for c in manifest if c['task'] == 'S_ROUTE']
    assert max(c['stairs'] for c in stairs) == 20
    assert {(c['stairs'], c['width'], c['speed'], c['stop_mode']) for c in stairs} == STAIR_GROUPS
    assert len({c['case_sha256'] for c in manifest} & {c['case_sha256'] for c in cases.suite('PPO', 'A', 2)}) == 0


def test_diagnostic_reports_paired_losses_and_missing_windows():
    manifest = [row for row in diagnostic_cases() if row['task'] == 'S_ROUTE'][:2]
    def grade(case, passed):
        return dict(case_sha256=case['case_sha256'], group_id=case['group_id'], passed=passed,
                    expected_windows=['first_meter','post_meter'],
                    windows={'first_meter': {'rmse': .08}, 'post_meter': {'rmse': .09}} if passed else {},
                    reasons=[] if passed else ['missing_top', 'setup_handoff_failed', 'missing_required_segment'])
    old = [grade(manifest[0], True), grade(manifest[1], False)]
    current = [grade(manifest[0], False), grade(manifest[1], True)]
    report = compare(manifest, current, old)['by_task']['S_ROUTE']
    assert report['rescued'] == report['lost'] == 1
    assert report['candidate']['missing_windows'] == {'first_meter': 1, 'post_meter': 1}
    assert report['candidate']['stair_events'] == {'attempted': 2, 'top_reached': 1, 'handoff_qualified': 1}
    assert report['candidate']['speed_rmse_by_window']['post_meter'] == {'measured_cases': 1, 'mean_m_s': .09}
    with pytest.raises(ValueError, match='scheduled case'):
        compare(manifest, list(reversed(current)), old)


def test_reads_focus_and_reference_payloads_on_nominal_path(tmp_path, monkeypatch):
    import torch
    from src.tasks.velocity.v10 import model, p1_focus_eval, p2_eval
    monkeypatch.setattr(model, 'V10ActorCritic', lambda: torch.nn.Linear(1, 1))
    manifest = diagnostic_cases()[:1]
    candidate, baseline = tmp_path/'P1_focus_000005.pt', tmp_path/'P1_000250_boundary.pt'
    net = torch.nn.Linear(1, 1)
    for path, weight in ((candidate, 1.), (baseline, 0.)):
        with torch.no_grad():
            net.weight.fill_(weight)
        torch.save(dict(model=net.state_dict()), path)
    def measure(actor, scheduled, stage, mode, device, size, cache, config):
        assert scheduled == manifest and mode == 'nominal' and size == 4
        assert not actor.training and not actor.weight.requires_grad
        return [dict(case_sha256=c['case_sha256'], group_id=c['group_id'],
                     passed=bool(actor.weight.item()), reasons=[], windows={}, expected_windows=[]) for c in scheduled]
    monkeypatch.setattr(p2_eval, '_measure', measure)
    path = p1_focus_eval.evaluate(manifest, candidate, baseline, tmp_path/'report', 'cpu', 4)
    report = json.loads(path.read_text())
    assert report['by_task']['F_WALK']['rescued'] == 1
    assert report['checkpoints']['candidate']['sha256'] != report['checkpoints']['baseline']['sha256']
    assert report['diagnostic_only']
