"""E100 provenance and low-stage support protection with deterministic probe outcomes."""
import copy
import json

import pytest
import torch

from scripts import train_joint
from scripts.train_unified import save
from src.tasks.unified import joint_checkpoint as cp
from src.tasks.unified.joint import JointPPO
from src.tasks.velocity.v10.checkpoint import sha256, state_fingerprint
from test_unified_warmstart import install_stubs, launch


def test_support_requires_an_explicit_start_and_accepts_two_budgets(tmp_path):
    cmd = [str(tmp_path/'new'), '--source', __file__, '--reward-profile', 'support']
    with pytest.raises(SystemExit):
        train_joint.parse(cmd)
    args = train_joint.parse(cmd + ['--warm-start', __file__, '--probe-every', '50',
                                    '--stage-budget', '5000', '--high-stage-budget', '5000',
                                    '--seed', '4042'])
    assert (args.probe_every, args.stage_budget, args.high_stage_budget, args.seed) == (50, 5000, 5000, 4042)
    assert not args.screen


def test_e100_loads_only_student_and_requires_its_own_archive(monkeypatch, tmp_path):
    student = torch.nn.Linear(3, 2)
    student.register_buffer('normalizer', torch.tensor([1.]))
    trainer = JointPPO(student, 3e-6, 4042)
    before = copy.deepcopy(trainer.state())
    trained = copy.deepcopy(before['student'])
    trained['normalizer'].fill_(3.)
    trained['weight'].fill_(2.)
    source = dict(count=128, eval_seed=96187, sha256='src', baseline={}, source_report='old')
    archived = dict(args=dict(smoke=False, reward_profile='C+pitch', seed=1042, screen=True),
                    action_clip=None, physics_hz=500, control_hz=50, source_report='old',
                    anchor_actor=state_fingerprint(before['student']), warm=dict(sha256=cp.R5000_SHA256),
                    anchor_sha256='src', count=128, eval_seed=96187, commit='original',
                    initial_progress=dict(best_rank=()))
    row = dict(policy_sha256=state_fingerprint(trained), seed=96187, count=128, initial_sha256='initial')
    report = dict(eligible=True, source_sha256='src', student={k: row for k in cp.GROUPS},
                  descents={'down15': dict(row, timely=97)})
    path = tmp_path/'s0_00100.pt'
    save(path, dict(schema='a2-unified-joint-1', stage=0, iteration=100, smoke=False,
                    manifest=archived, student=trained, keep=.8, critic={}, optimizer={}))
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(archived))
    proof = tmp_path/'probe_s0_00100'/'retention.json'
    proof.parent.mkdir()
    proof.write_text(json.dumps(report))
    monkeypatch.setattr(cp, 'retention', lambda *args: {'eligible': True})
    with pytest.raises(ValueError, match='verified E100'):
        cp.warm_start(trainer, path, source, 'support')
    monkeypatch.setattr(cp, 'E100_SHA256', sha256(path))
    monkeypatch.setattr(cp, 'E100_REPORT_SHA256', sha256(proof))
    with pytest.raises(ValueError, match='verified R5000'):
        cp.warm_start(trainer, path, source, 'C+pitch')
    with pytest.raises(ValueError, match='anchor'):
        cp.warm_start(trainer, path, dict(source, source_report='other'), 'support')
    warm = cp.warm_start(trainer, path, source, 'support')
    assert warm['groups']['down15']['timely'] == 97
    torch.testing.assert_close(trainer.student.state_dict(), trained)
    torch.testing.assert_close(trainer.anchor.state_dict(), before['student'])
    torch.testing.assert_close(trainer.critic.state_dict(), before['critic'])
    assert not trainer.optimizer.state and trainer.keep == .2 and not trainer.anchor.weight.requires_grad
    proof.write_text(json.dumps(dict(report, eligible=False)))
    with pytest.raises(ValueError, match='report'):
        cp.warm_start(trainer, path, source, 'support')


def test_support_guard_prioritizes_old_skills_then_deeper_results():
    p = cp.Progress()
    initial = dict(count=128, accepted=0, common_3=0, common_1=0, front_first=0, timely=97)
    p.guard_support(initial)
    p.best_rank = p.support_rank

    def probe(timely, eligible=True, **kw):
        p.used[0] += 50
        row = dict(initial, timely=timely, **kw)
        action = p.action(eligible, {'down15': row}, False)
        if eligible:
            p.best_rank = max(p.best_rank, tuple(row[k] for k in cp.RANK_KEYS))
        return action

    assert probe(73) == 'continue' and p.support_bad == 0
    assert probe(72) == 'continue' and p.support_bad == 1
    assert probe(0, False, front_first=10) == 'rollback' and not p.support_bad
    assert probe(0, front_first=1) == 'continue' and p.support_iteration == 0
    assert probe(0, front_first=1) == 'continue' and p.support_bad == 1
    assert probe(0) == 'rollback_support' and p.support_iteration == 0
    assert probe(69, front_first=4) == 'continue' and p.support_iteration == 350
    assert probe(1, common_1=4) == 'continue' and p.support_iteration == 400
    assert probe(0, common_3=4) == 'continue' and p.support_iteration == 450
    assert probe(97) == 'continue'
    assert probe(97) == 'rollback_support' and p.support_iteration == 450
    assert probe(0, accepted=116) == 'continue'
    assert probe(0, accepted=116) == 'promote'
    p.advance()
    assert not p.support_rank and not p.support_bad


def test_support_resume_restores_best_without_replaying_budget_or_rng(monkeypatch, tmp_path):
    blocks = install_stubs(monkeypatch, iter([(True, 0, 100)] + [(True, 0, 5)]*6))
    monkeypatch.setattr(cp, 'warm_start', lambda *a: dict(sha256=cp.E100_SHA256,
                                                          report_sha256=cp.E100_REPORT_SHA256, groups={}))
    verify = train_joint.verify

    def probe(*args):
        report, rows = verify(*args)
        if args[3].name == 'probe_s0_00000':
            rows['down15']['timely'] = 97
        return report, rows

    monkeypatch.setattr(train_joint, 'verify', probe)
    flags = ['--reward-profile', 'support', '--probe-every', '50']
    first, rest = tmp_path/'start', tmp_path/'resumed'
    result = launch(first, *flags, '--stage-budget', 100, '--warm-start', __file__)
    assert result == 'stage_0_budget_exhausted'
    data = torch.load(first/'resume.pt', weights_only=True)
    assert data['progress']['support_iteration'] == 50 and data['progress']['support_bad'] == 1
    assert launch(rest, *flags, '--resume', first/'resume.pt') == 'stopped_support_regression'
    assert blocks[-1] == (0, 300, 350, 6)
    end = torch.load(rest/'resume.pt', weights_only=True)
    assert end['progress']['used'] == [350, 0] and end['progress']['support_rollbacks'] == 3
    latest = torch.load(rest/'s0_00350.pt', weights_only=True)
    best = torch.load(first/'s0_00050.pt', weights_only=True)
    for key in ('student', 'critic'):
        torch.testing.assert_close(end['learner'][key], best[key])
    for key in ('noise', 'shuffle'):
        assert torch.equal(end['learner'][key], latest[key])
        assert not torch.equal(end['learner'][key], best[key])
    assert end['learner']['keep'] == .2
    assert end['learner']['optimizer']['param_groups'][0]['lr'] == 5e-7


def test_zero_probe_records_numerical_differences_but_rejects_unpaired_starts(monkeypatch, tmp_path):
    args = train_joint.parse([str(tmp_path/'run'), '--source', __file__])
    args.output.mkdir()
    trainer = JointPPO(torch.nn.Linear(3, 2), 3e-6, 4042)
    row = dict(initial_sha256='same', timely=95, policy_sha256=state_fingerprint(trainer.student.state_dict()))
    current = dict(eligible=True, student={}, reasons=[])
    monkeypatch.setattr(train_joint, 'verify', lambda *a: (current, dict(down15=row)))
    manifest = dict(warm=dict(groups=dict(down15=dict(initial_sha256='same', timely=97))))
    assert train_joint.initial_probe(args, trainer, {}, manifest, 'cpu')['timely'] == 95
    event = json.loads((args.output/'metrics.jsonl').read_text())
    assert event['archived_differences'] == {'down15.timely': [97, 95]}
    current['eligible'] = False
    with pytest.raises(ValueError, match='old-skill retention'):
        train_joint.initial_probe(args, trainer, {}, manifest, 'cpu')
    row['initial_sha256'] = 'other'
    with pytest.raises(ValueError, match='unpaired'):
        train_joint.initial_probe(args, trainer, {}, manifest, 'cpu')
