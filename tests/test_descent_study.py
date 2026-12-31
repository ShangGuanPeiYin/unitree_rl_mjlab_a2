"""No CUDA or simulation. Exercise selection and accounting using matched episode flags."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.train_descent_study as study
from scripts.descent_screening import (
    OLD_SKILLS, SEEDS, challenger, compare, confirmed, pitch_base, qualification, screen_probes,
)


def row(timely=0, common=0, passed=0, failures=50):
    data = dict(timely=timely, common_1=common, accepted=passed, common_3=passed,
                common_5=passed, common_10=passed, common_20=passed, front_first=common,
                no_step_timeout=1, physical=failures, count=128, timeout=128-passed-failures,
                passed=passed, student=True, policy_sha256='policy', initial_sha256='starts', seed=96187)
    for key in ('timely', 'common_1', 'accepted'):
        data[key+'_success'] = [i < data[key] for i in range(128)]
    return data


def report_for(result):
    return dict(eligible=True, reasons=[], descents=dict(down15=result),
                student={k: dict(student=True, count=128, seed=96187, policy_sha256='policy')
                         for k in OLD_SKILLS})


def test_matched_selection_guards_and_pairing():
    a, b = row(), row(8)
    assert compare([a, a], [b, b])['improved'] == ['timely']
    assert compare([a, a], [b, row(7)])['improved'] == []
    assert compare([a, a], [b, row(8, failures=57)])['improved'] == []
    assert compare([a, a], [b, dict(b, no_step_timeout=8)])['improved'] == []
    assert compare([row(common=1)]*2, [row(10)]*2)['improved'] == []
    assert compare([row(failures=128)]*2, [row(9, failures=128)]*2)['improved'] == []
    assert compare([a]*2, [row(common=8)]*2)['improved'] == ['common_1']
    with pytest.raises(ValueError, match='different starting'):
        compare([a]*2, [dict(b, initial_sha256='other')]*2)
    assert challenger(dict(A=[a]*2, B=None, D=[a]*2)) is None
    assert challenger(dict(A=[a]*2, B=[b]*2, D=[a]*2)) == 'B'
    assert pitch_base(dict(A=[a]*2, B=None, C=[b]*2, D=[a]*2)) == 'C'


def test_same_endpoint_replication():
    a = {seed: dict(improved=keys) for seed, keys in
         zip(SEEDS, [['timely'], ['common_1'], []])}
    assert not confirmed(a)
    a[SEEDS[-1]]['improved'] = ['common_1']
    assert confirmed(a) == ['common_1']


def test_no_winner_on_missing_rollback_or_stale_student(tmp_path):
    assert screen_probes(tmp_path) is None
    for end in (200, 300):
        root = tmp_path/f'probe_s0_{end:05d}'
        root.mkdir()
        report = report_for(row(12))
        study.write_json(root/'retention.json', report)
    assert len(screen_probes(tmp_path)) == 2
    study.write_json(root/'retention.json', dict(report, eligible=False))
    assert screen_probes(tmp_path) is None
    report['student']['forward']['policy_sha256'] = 'other'
    study.write_json(root/'retention.json', report)
    with pytest.raises(ValueError, match='inconsistent student'):
        screen_probes(tmp_path)


@pytest.mark.parametrize('mode', ('promote', 'no_progress', 'no_replication', 'success'))
def test_serial_study_budget_and_qualification(monkeypatch, tmp_path, mode):
    args = SimpleNamespace(output=tmp_path)
    runner = study.Study(args)
    jobs = []
    monkeypatch.setattr(study, 'verify_tree', lambda commit: None)

    def launch(args, name, profile, seed, *, resume=None, budget=300):
        jobs.append((name, profile, seed, budget))
        path = tmp_path/name
        path.mkdir()
        if resume is not None:
            assert Path(resume).is_file()
            if mode == 'promote':
                assert resume.name == 'qualified_0.pt'
                return [0, 5000], 'stage_1_budget_exhausted'
            assert budget == 2600 and profile == 'D'
            return [budget-300, 5000], 'both_stages_passed'
        config = dict(smoke=False, screen=True, reward_profile=profile, seed=seed)
        study.write_json(path/'manifest.json', dict(commit=runner.commit, anchor_sha256='source',
                                                   source_sha={}, initial_actor='policy', args=config))
        for end in (0, 200, 300):
            gain = (end > 0 and mode != 'no_progress' and profile == 'D'
                    and (mode != 'no_replication' or seed == SEEDS[0]))
            probe = path/f'probe_s0_{end:05d}'
            probe.mkdir()
            report = report_for(row(12 if gain else 0))
            if gain and mode == 'promote':
                report = report_for(row(120, 120, 117, 0))
            study.write_json(probe/'retention.json', report)
        if profile == 'D' and mode == 'promote':
            (path/'qualified_0.pt').touch()
            (path/'s0_00300.pt').touch()
            study.write_json(path/'qualified_0.json', dict(
                stage=0, iteration=300, accepted=117, boundary='qualified_0.pt',
                checkpoint='s0_00300.pt', sha256=hashlib.sha256(b'').hexdigest(),
                boundary_sha256=hashlib.sha256(b'').hexdigest()))
        (path/'resume.pt').touch()
        return [300, 0], 'screen_complete'

    monkeypatch.setattr(study, 'run_child', launch)
    monkeypatch.setattr(study, 'holdout', lambda args: True)
    runner.run()
    assert [x[1] for x in jobs[:5]] == ['A', 'B', 'C', 'D', 'D+pitch']
    assert runner.used == dict(promote=[1500, 5000], no_progress=[1500, 0],
                               no_replication=[2700, 0], success=[5000, 5000])[mode]
    if mode == 'success':
        assert jobs[-1][0] == 'joint'
        assert json.loads((tmp_path/'study.json').read_text())['status'] == 'holdout_passed'


def test_unverified_qualification_rejected(tmp_path):
    (tmp_path/'qualified_0.pt').touch()
    assert qualification(tmp_path, 'starts') is None
    (tmp_path/'s0_00200.pt').touch()
    study.write_json(tmp_path/'qualified_0.json', dict(
        stage=0, iteration=200, accepted=117, boundary='qualified_0.pt',
        checkpoint='s0_00200.pt', sha256=hashlib.sha256(b'').hexdigest(),
        boundary_sha256=hashlib.sha256(b'').hexdigest()))
    for i in (100, 200):
        path = tmp_path/f'probe_s0_{i:05d}'
        path.mkdir()
        study.write_json(path/'retention.json', report_for(row(120, 120, 117, 0)))
    assert qualification(tmp_path, 'starts')[0] == 117
    (tmp_path/'s0_00200.pt').write_bytes(b'wrong')
    with pytest.raises(ValueError, match='unverified'):
        qualification(tmp_path, 'starts')
    (tmp_path/'s0_00200.pt').write_bytes(b'')
    (tmp_path/'qualified_0.pt').write_bytes(b'wrong')
    with pytest.raises(ValueError, match='unverified'):
        qualification(tmp_path, 'starts')


@pytest.mark.parametrize('badlog', [False, True])
def test_interrupted_child_billed_and_archived(monkeypatch, tmp_path, badlog):
    args = SimpleNamespace(output=tmp_path, source='teacher', warm_start='joint',
                           gpu_uuid='GPU-test', memory_fraction=.14)
    runner = study.Study(args)
    monkeypatch.setattr(study, 'verify_tree', lambda commit: None)
    monkeypatch.setattr(study, 'current_commit', lambda: runner.commit)
    folder = tmp_path/'1042_A'
    folder.mkdir()
    ppo = json.dumps(dict(phase='ppo', stage=0, profile='A', steps=33600))
    (folder/'metrics.jsonl').write_text(ppo+'\n'+('{"phase":' if badlog else ''))
    monkeypatch.setattr(study.subprocess, 'Popen',
                        lambda *a, **kw: SimpleNamespace(pid=10, wait=lambda: 0 if badlog else 1))
    with pytest.raises(RuntimeError, match='1042_A failed'):
        runner.screen('A', 1042)
    assert runner.used == [1, 0]
    status = json.loads((tmp_path/'current.json').read_text())
    assert status['result'] == 'interrupted' and status['pid'] == 10
    assert ('metrics_error' in status) == badlog
    assert json.loads((tmp_path/'runs.jsonl').read_text()) == status


def test_real_cli_handshake_without_accelerator(monkeypatch, tmp_path):
    from scripts.train_joint import parse
    args = study.parse([str(tmp_path/'run'), '--source', __file__, '--warm-start', __file__,
                        '--gpu-uuid', 'GPU-f948f612-bdc7-7c1c-0e5f-a2bb0584c03d',
                        '--memory-fraction', '.14'])
    args.output.mkdir()
    configurations = []

    def check(argv, **kw):
        assert argv[:4] == [sys.executable, '-u', '-m', 'scripts.train_joint']
        configurations.append(parse(argv[4:]))
        return SimpleNamespace(pid=12, wait=lambda: 1)

    monkeypatch.setattr(study.subprocess, 'Popen', check)
    study.run_child(args, '1042_A', 'A', 1042)
    study.run_child(args, 'joint', 'D+pitch', 2042, resume=Path(__file__), budget=2600)
    screen, main = configurations
    assert screen.screen and screen.stage_budget == 300 and screen.warm_start == Path(__file__)
    assert screen.steps == 24 and screen.worlds == 1400
    assert not main.screen and main.stage_budget == 2600 and main.high_stage_budget == 5000
    assert main.resume == Path(__file__) and main.reward_profile == 'D+pitch'


def test_driver_does_not_import_torch():
    subprocess.run([sys.executable, '-c', 'import sys, scripts.train_descent_study; '
                    'assert "torch" not in sys.modules'], check=True)


def test_holdout_independent_seed_and_both_heights():
    good = dict(seed=study.HOLDOUT_SEED, policy_sha256='actor', count=128, accepted=116)
    tasks = dict(down15=good, down20=good)
    assert study.holdout_passed(True, dict(strafe=good), tasks, 'actor')
    assert not study.holdout_passed(False, dict(strafe=good), tasks, 'actor')
    assert not study.holdout_passed(True, dict(strafe=good), dict(tasks, down20=dict(good, accepted=115)), 'actor')
    with pytest.raises(ValueError, match='mixed'):
        study.holdout_passed(True, dict(strafe=dict(good, seed=96187)), tasks, 'actor')
    with pytest.raises(ValueError, match='mixed'):
        study.holdout_passed(True, dict(strafe=good), tasks, 'other')
    with pytest.raises(ValueError, match='missing descent'):
        study.holdout_passed(True, dict(strafe=good), dict(down20=good), 'actor')


def test_aborted_screen_not_eligible_even_with_leftover_boundary(monkeypatch, tmp_path):
    args = SimpleNamespace(output=tmp_path)
    runner = study.Study(args)
    monkeypatch.setattr(study, 'verify_tree', lambda commit: None)
    monkeypatch.setattr(study, 'run_child', lambda *args: ([300, 0], 'stopped_old_skill_regression'))
    path = tmp_path/'1042_A'
    (path/'probe_s0_00000').mkdir(parents=True)
    study.write_json(path/'manifest.json', dict(
        commit=runner.commit, source_sha={}, initial_actor='policy', anchor_sha256='anchor',
        args=dict(seed=1042, smoke=False, screen=True, reward_profile='A')))
    study.write_json(path/'probe_s0_00000'/'retention.json', report_for(row()))
    (path/'qualified_0.pt').touch()
    assert runner.screen('A', 1042) is None
    assert runner.best_qualified() is None
    assert runner.used == [300, 0]


def test_commits_between_groups_only_guard_training_dependencies(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        subprocess.run(['git', '-c', 'user.name=test', '-c', 'user.email=local@example.invalid',
                        *args], check=True, capture_output=True)

    git('init', '-q')
    Path('src').mkdir()
    Path('scripts').mkdir()
    code = Path('src/model.py')
    code.write_text('baseline')
    git('add', 'src')
    git('commit', '-qm', 'baseline')
    baseline = study.current_commit()
    Path('README.md').write_text('docs')
    git('add', 'README.md')
    git('commit', '-qm', 'unrelated')
    Path('scripts/p2_autostart.py').write_text('unrelated')
    docs = study.current_commit()
    assert baseline != docs and study.verify_tree(baseline) == docs
    study.verify_commit(baseline, docs)
    helper = Path('src/new.py')
    helper.write_text('added')
    with pytest.raises(RuntimeError, match='untracked'):
        study.verify_tree(baseline)
    helper.unlink()
    code.write_text('changed')
    with pytest.raises(subprocess.CalledProcessError):
        study.verify_tree(baseline)
    git('add', 'src')
    git('commit', '-qm', 'different training code')
    with pytest.raises(subprocess.CalledProcessError):
        study.verify_commit(baseline, study.current_commit())
    # Even an unstaged local revert cannot disguise a different committed implementation.
    code.write_text('baseline')
    with pytest.raises(subprocess.CalledProcessError):
        study.verify_tree(baseline)


@pytest.mark.parametrize('qualifier', ['2042_A', '2042_D', '3042_A', '3042_D'])
def test_replicates_stop_after_full_qualification(tmp_path, monkeypatch, qualifier):
    runner = study.Study(SimpleNamespace(output=tmp_path))
    jobs = []

    def screen(profile, seed):
        name = f'{seed}_{profile}'
        jobs.append(name)
        runner.records[name] = dict(qualified=(116,) if name == qualifier else None)
        return [row(10 if profile == 'D' else 0)]*2

    monkeypatch.setattr(runner, 'screen', screen)
    monkeypatch.setattr(runner, 'continue_training', lambda pick, qualified: (pick, qualified))
    assert runner.run() == (qualifier, True)
    assert jobs[-1] == qualifier
