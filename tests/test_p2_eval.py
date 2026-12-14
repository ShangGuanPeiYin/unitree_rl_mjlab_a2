import json
from dataclasses import replace

import pytest
import torch

from src.tasks.velocity.v10 import cases, p2_eval, spec
from src.tasks.velocity.v10.checkpoint import atomic_json, sha256
from src.tasks.velocity.v10.orchestration import EventJournal
from src.tasks.velocity.v10.p2_env import STAGES


def row(case, **overrides):
    return dict(dict(case_sha256=case['case_sha256'], group_id=case['group_id'], passed=True,
                     reasons=[], windows={}, expected_windows=[], terminal_phase='RESTART',
                     physical_failures=[]), **overrides)


def test_complete_denominators_and_stop_failure_before_restart():
    manifest = cases.suite('PPO', 'P2_DEV', 1)
    rows = [row(case) for case in manifest]
    i = next(i for i, c in enumerate(manifest) if c['task']=='S_ROUTE' and c['width']==.8 and c['stop_mode']=='instant')
    rows[i].update(passed=False, reasons=['stand_quality:stand_0'])
    report = p2_eval._summary(manifest, rows)
    assert report['failed_cases_by_segment'] == {'stop': 1}
    assert report['counts']['S_ROUTE'] == {'passed': 80, 'total': 81}
    assert report['counts']['narrow_stairs'] == {'passed': 26, 'total': 27}
    # Failure to reach the summit must not count as failure in a never-attempted hold.
    rows[i].update(reasons=['terminal_failure','incomplete_task','missing_required_segment'],
                   terminal_phase='CLIMB', physical_failures=['bounds'])
    report = p2_eval._summary(manifest, rows)
    assert report['failed_cases_by_segment'] == {'climb': 1}
    assert report['physical_failures'] == {'bounds': 1}
    with pytest.raises(ValueError, match='incomplete'):
        p2_eval._summary(manifest, rows[:-1])
    with pytest.raises(ValueError, match='does not match'):
        p2_eval._summary(manifest, rows[1:] + rows[:1])
    with pytest.raises(ValueError, match='duplicated'):
        p2_eval._summary(manifest+[manifest[0]], rows+[rows[0]])


def test_manifest_partitions_and_fixed_seeds():
    dev = cases.suite('PPO','P2_DEV',10)
    final = cases.suite('PPO','P2_ROBUST_FINAL',20)
    nominal = cases.suite('PPO','PPO_FINAL',1)
    assert len(dev) == len(nominal)*10 and len(final) == len(nominal)*20
    seeds = [{c['seed'] for c in s} for s in (dev, final, nominal)]
    assert seeds[0].isdisjoint(seeds[1] | seeds[2]) and seeds[1].isdisjoint(seeds[2])
    assert dev == cases.suite('PPO','P2_DEV',10)


@pytest.mark.parametrize('final,nominal,difficulty,narrow,passed', [
    (False,.97,.85,.84,True), (False,.969,.85,.84,False),
    (False,.97,.849,.84,False), (True,.97,.90,.85,True),
    (True,.97,.899,.85,False), (True,.97,.90,.849,False)])
def test_gate_thresholds_and_paired_cases(tmp_path, monkeypatch, final, nominal, difficulty, narrow, passed):
    candidate, baseline = object(), object()
    visits = []

    def measure(model, manifest, stage, mode, device, n, cache, config):
        visits.append((manifest, mode, stage, config))
        rate = (nominal if mode == 'nominal' else difficulty) if model is candidate else 1.
        return {'rates': dict.fromkeys(spec.ROLES, rate) | {'narrow_stairs':narrow}}
    monkeypatch.setattr(p2_eval, '_measure', measure)
    monkeypatch.setattr(p2_eval, '_summary', lambda _manifest, rows: rows)
    monkeypatch.setattr(p2_eval, '_formal_nominal', lambda *args: {'g':{'passed':True}})
    monkeypatch.setattr(cases, 'suite', lambda course, suite, replicas: (suite, replicas))
    custom = replace(STAGES['C'], com_xy_m=.018)
    result = p2_eval.evaluate_gate(actor=candidate, baseline=baseline, stage='C', final=final,
                                   device='cpu', num_envs=10, output_dir=tmp_path, p1_root=tmp_path,
                                   cache_dir=tmp_path, config=custom)
    assert result['passed'] == passed
    assert visits[0] == visits[1] and visits[2] == visits[3]
    assert visits[0][3] == custom
    assert visits[0][0] == (('PPO_FINAL',100) if final else ('P2_DEV',10))
    assert visits[2][0] == (('P2_ROBUST_FINAL',20) if final else ('P2_DEV',10))


@pytest.mark.parametrize('reference_model,expected',[('correct','pass'), ('unrelated','reject')])
def test_final_uses_p1_journal_bound_dagger(tmp_path, reference_model, expected):
    manifest = [dict(group_id='g', case_sha256=str(i)) for i in range(100)]
    rows = [row(c) for c in manifest]
    suite_id = cases.digest(manifest)
    receipt = tmp_path/'evaluation/handoff_x/final_PPO_FINAL_dagger/result.json'
    atomic_json(receipt, dict(complete=True,reference='dagger',suite='PPO_FINAL',course='PPO',replicas=100,
                             model_sha256=reference_model, sds_sha256=spec.SDS_SHA256, suite_sha256=suite_id,
                             planned_case_count=100, tested_case_count=100, code_sha256='p1-src',
                             physical_sha256='physics', groups={'g': rows}))
    journal = EventJournal(tmp_path/'controller_events.jsonl')
    journal.append('acceptance:V10_DAGGER_ACCEPTED', {'certificate':{'model_sha256':'correct'}})
    journal.append('acceptance:V10_DAGGER_PPO_ACCEPTED',
                   {'references':{str(receipt):sha256(receipt)},'certificate':
                    {'code_sha256':'p1-src','physical_sha256':'physics','suite_sha256':suite_id}})
    if expected == 'reject':
        with pytest.raises(ValueError, match='incompatible'):
            p2_eval._formal_nominal(manifest, rows, tmp_path)
        return
    assert p2_eval._formal_nominal(manifest, rows, tmp_path)['g']['passed']
    for r in rows[:3]:
        r['passed'] = False
    assert p2_eval._formal_nominal(manifest, rows, tmp_path)['g']['reasons'] == ['relative_success']
    receipt.write_text('{}')
    with pytest.raises(ValueError, match='receipt missing or changed'):
        p2_eval._formal_nominal(manifest, rows, tmp_path)


def test_measure_reuses_exact_domain_and_differentiates_other_ranges(tmp_path, monkeypatch):
    manifest = [dict(group_id='group', case_sha256='c')]
    calls = []
    model = torch.nn.Linear(1,1)

    def run(*args):
        calls.append(args[-1])
        return [row(manifest[0])]
    monkeypatch.setattr(p2_eval, '_evaluate_batch', run)
    cfg = STAGES['C']
    for config in (cfg,cfg,replace(cfg,mass_fraction=.35)):
        p2_eval._measure(model, manifest, 'C', 'perturbed', 'cpu', 1, tmp_path, config)
    assert calls == [cfg,replace(cfg,mass_fraction=.35)]


def test_rmse_warning_requires_success_and_coverage():
    from src.tasks.velocity.v10.evaluation import grade_group
    from src.tasks.velocity.v10.p2_eval import _nominal_grades

    def rows(speed, size):
        return [dict(case_sha256=str(i), group_id='g', passed=True, expected_windows=['walk'],
                     windows={'walk':dict(rmse=speed, pitch_rms=1.)}) for i in range(size)]
    for final, n in [(False, 20), (True, 100)]:
        ref = rows(.038, n)
        for value in (.069, .08):
            candidate = rows(value, n)
            grade = grade_group(candidate, ref, final=final)
            assert grade['passed'] and grade['warnings'] == ['relative_metric:walk:rmse']
            if final:
                nominal = _nominal_grades(candidate, candidate, {'g':ref})['g']
                assert nominal['passed'] and nominal['warnings'] == grade['warnings']
        assert not grade_group(rows(.08001, n), ref, final=final)['passed']
        for failure in ('pitch', 'coverage', 'success'):
            candidate = rows(.069, n)
            for row in candidate[:6]:
                if failure == 'pitch':
                    row['windows']['walk']['pitch_rms'] = 20.
                elif failure == 'coverage':
                    row['windows'] = {}
                else:
                    row['passed'] = False
            grade = grade_group(candidate, ref, final=final)
            assert not grade['passed'] and not grade['warnings']
