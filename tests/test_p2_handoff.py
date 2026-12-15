import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from scripts import p2_autostart
from src.tasks.velocity.v10 import p2_handoff, spec
from src.tasks.velocity.v10.checkpoint import atomic_json, sha256
from src.tasks.velocity.v10.orchestration import EventJournal


def fixture(tmp_path):
    root = tmp_path/'p1'/'runs'/'dynamic_N8096'
    cp = root/'learning/P1/P1_boundary.pt'
    cp.parent.mkdir(parents=True)
    cp.write_bytes(b'checkpoint fixture')
    digest = sha256(cp)
    verdict = root/'final_results/PPO_FINAL.json'
    atomic_json(verdict, dict(status='passed', candidate_sha256=digest))
    cert = dict(token='V10_DAGGER_PPO_ACCEPTED', passed=True, sds_sha256=spec.SDS_SHA256,
                code_sha256='P1', model_sha256=digest, result_sha256=sha256(verdict))
    atomic_json(root/'V10_DAGGER_PPO_ACCEPTED.json', cert)
    EventJournal(root/'controller_events.jsonl').append('acceptance:'+cert['token'], dict(
        certificate=cert,references={str(cp):digest,str(verdict):cert['result_sha256']}))
    atomic_json(root/'controller_state.json',dict(status='complete',accepted_ppo=str(cp),
                code_sha256='P1',accepted_dagger='dagger'))
    return root, cp


def test_only_completed_accepted_source(tmp_path):
    root, cp = fixture(tmp_path)
    assert p2_handoff.verify_accepted(cp)['checkpoint_sha256'] == sha256(cp)
    state = root/'controller_state.json'
    data = json.loads(state.read_text())
    atomic_json(state,dict(data,status='running'))
    with pytest.raises(ValueError):
        p2_handoff.verify_accepted(cp)
    atomic_json(state,data)
    cp.write_bytes(b'changed')
    with pytest.raises(ValueError):
        p2_handoff.verify_accepted(cp)


def test_watch_waits_for_release_selects_gpu_and_never_restarts_finished_run(tmp_path,monkeypatch):
    root, cp = fixture(tmp_path)
    out = tmp_path/'p2'
    args = ['--p1-repo',str(tmp_path/'p1'),'--p1-run',str(root),'--output-dir',str(out)]
    path = root/'controller_state.json'
    state = json.loads(path.read_text())
    atomic_json(path,dict(state,status='running'))
    assert p2_autostart.main(args)==0
    phase = lambda: json.loads((out/'handoff_status.json').read_text())['phase']
    assert phase()=='awaiting_p1_acceptance'
    atomic_json(path,state)
    with (root/'controller.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert p2_autostart.main(args)==0 and phase()=='waiting_for_p1_release'
    monkeypatch.setattr(p2_autostart,'select_device',lambda minimum:None)
    assert p2_autostart.main(args)==0 and phase()=='waiting_for_free_gpu'
    monkeypatch.setattr(p2_autostart,'select_device',lambda minimum:(20000,1,'GPU-test'))
    launches=[]
    def run(command,**options):
        launches.append(command)
        assert options['env']['CUDA_VISIBLE_DEVICES']=='GPU-test'
        assert '--checkpoint' in command and str(cp) in command
        atomic_json(out/'result.json',{'passed':True})
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(p2_autostart.subprocess,'run',run)
    assert p2_autostart.main(args)==0 and phase()=='finished'
    assert p2_autostart.main(args)==0 and len(launches)==1


def test_focus_requires_three_complete_scoped_reports(tmp_path, monkeypatch):
    from src.tasks.velocity.v10 import cases
    from src.tasks.velocity.v10.identity import code_fingerprint
    from src.tasks.velocity.v10.evaluation import SCORING_VERSION
    checkpoint = tmp_path/'P1_focus_000050.pt'
    checkpoint.write_bytes(b'focus')
    origin = tmp_path/'manifest.json'
    atomic_json(origin, {})
    common = dict(source=code_fingerprint(), scoring=SCORING_VERSION, checkpoint_sha256=sha256(checkpoint))
    reports = {}
    def suite(course, name, size):
        return [dict(case_sha256=f'{name}-{i}', group_id=str(i//size), stairs=20 if i<145*size else 40)
                for i in range(146*size)]
    monkeypatch.setattr(cases, 'suite', suite)
    for name, n in [('A',20), ('B',20), ('PPO_FINAL',100)]:
        rows = suite('PPO', name, n)[:145*n]
        grades = {str(i):[dict(passed=True, denominator=n)]*2 for i in range(145)}
        references = {str(i):rows[i*n:(i+1)*n] for i in range(145)}
        path = tmp_path/'gates'/'50'/(name+'.json')
        atomic_json(path, dict(**common, suite_sha256=cases.digest(rows), passed=True,
                               candidate=rows, dagger=references, groups=grades))
        reports[name] = sha256(path)
    certificate = tmp_path/'focus_acceptance.json'
    cert = dict(**common, round=50, manifest_sha256=sha256(origin), max_stairs=20, reports=reports)
    atomic_json(certificate, cert)
    assert p2_handoff.verify_focus(checkpoint, certificate)['focus']['max_stairs'] == 20
    report = json.loads(path.read_text())
    report['groups'].pop('1')
    atomic_json(path, report)
    with pytest.raises(ValueError, match='changed'):
        p2_handoff.verify_focus(checkpoint, certificate)
    reports['PPO_FINAL'] = sha256(path)
    atomic_json(certificate, cert)
    with pytest.raises(ValueError, match='incomplete'):
        p2_handoff.verify_focus(checkpoint, certificate)


def test_explicit_ab_waiver_binds_both_reports_without_certifying_final(tmp_path, monkeypatch):
    import torch
    from src.tasks.velocity.v10 import cases
    from src.tasks.velocity.v10.evaluation import SCORING_VERSION
    origin = tmp_path/'manifest.json'
    atomic_json(origin, {})
    checkpoint = tmp_path/'P1_focus_000050.pt'
    torch.save(dict(course='P1', extra=dict(p1_focus=dict(round=50, manifest_sha256=sha256(origin)))), checkpoint)
    digest = sha256(checkpoint)
    def suite(course, name, size):
        return [dict(case_sha256=f'{name}-{i}', group_id=str(i//size)) for i in range(145*size)]
    monkeypatch.setattr(cases, 'suite', suite)
    approve = lambda: p2_handoff.approve_focus_ab(checkpoint, tmp_path, tmp_path)
    for name in ('A','B'):
        rows = suite('PPO', name, 20)
        grades = {str(i):[dict(passed=True, denominator=20)]*2 for i in range(145)}
        path = tmp_path/'gates'/'50'/(name+'.json')
        report = dict(checkpoint_sha256=digest, source='prior', scoring=SCORING_VERSION,
                      suite_sha256=cases.digest(rows), passed=True, candidate=rows, groups=grades)
        atomic_json(path, report)
        if name == 'A':
            with pytest.raises(FileNotFoundError):
                approve()
    context = approve()
    assert context['certificate_sha256'] is None
    assert context['focus']['dagger_sha256'] == digest
    assert approve() == context and not (tmp_path/'focus_acceptance.json').exists()
    atomic_json(path, dict(report, passed=False))
    with pytest.raises(ValueError, match='incomplete'):
        approve()
    atomic_json(path, dict(report, warnings=0))
    with pytest.raises(ValueError, match='evidence changed'):
        approve()
