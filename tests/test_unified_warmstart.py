"""Post-probe persistence and scheduling contracts, without any GPU or live training."""
import copy
import json
import random

import numpy as np
import pytest
import torch

from scripts import train_joint
from scripts.train_unified import save
from src.tasks.unified import admission
from src.tasks.unified import joint_checkpoint as cp
from src.tasks.unified.joint import JointPPO
from src.tasks.velocity.v10.checkpoint import sha256, state_fingerprint


def test_cli_separates_screen_source_and_resume(tmp_path):
    cmd = [str(tmp_path/'new'), '--source', __file__]
    args = train_joint.parse(cmd+['--warm-start', __file__, '--screen', '--reward-profile', 'D+pitch'])
    assert args.stage_budget == 300 and args.reward_profile == 'D+pitch' and args.resume is None
    for flags in (['--warm-start', __file__, '--resume', __file__],
                  ['--resume', __file__, '--smoke'], ['--reward-profile', 'E'],
                  ['--stage-budget', '5001'], ['--high-stage-budget', '0']):
        with pytest.raises(SystemExit):
            train_joint.parse(cmd+flags)


def runner():
    return JointPPO(torch.nn.Linear(3, 2), 3e-6, 1042)


def test_actor_only_loader_keeps_anchor_and_fresh_optimizer(monkeypatch, tmp_path):
    trainer = runner()
    before = copy.deepcopy(trainer.state())
    state = runner().state()
    fp = state_fingerprint(state['student'])
    source = dict(count=128, eval_seed=96187, sha256='src', baseline={})
    archived = dict(args={'smoke': False}, action_clip=None, physics_hz=500, control_hz=50,
                    anchor_sha256='src', count=128, eval_seed=96187, commit='original')
    row = dict(policy_sha256=fp, seed=96187, count=128, initial_sha256='initial')
    report = dict(eligible=True, source_sha256='src', student={k: row for k in cp.GROUPS},
                  descents={'down15': row})
    path = tmp_path/'s0_05000.pt'
    save(path, dict(schema='a2-unified-joint-1', stage=0, iteration=5000, smoke=False,
                    manifest=archived, student=state['student'], keep=.4))
    (tmp_path/'manifest.json').write_text(json.dumps(archived))
    proof = tmp_path/'probe_s0_05000'/'retention.json'
    proof.parent.mkdir()
    proof.write_text(json.dumps(report))
    monkeypatch.setattr(cp, 'retention', lambda *args: {'eligible': True})
    with pytest.raises(ValueError, match='verified R5000'):
        cp.warm_start(trainer, path, source)
    monkeypatch.setattr(cp, 'R5000_SHA256', sha256(path))
    with pytest.raises(ValueError, match='anchor'):
        cp.warm_start(trainer, path, dict(source, sha256='wrong'))
    cp.warm_start(trainer, path, source)
    torch.testing.assert_close(trainer.student.state_dict(), state['student'])
    torch.testing.assert_close(trainer.anchor.state_dict(), before['student'])
    torch.testing.assert_close(trainer.critic.state_dict(), before['critic'])
    assert trainer.keep == .2 and not trainer.optimizer.state
    row['policy_sha256'] = 'different'
    proof.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='archived probe'):
        cp.warm_start(trainer, path, source)


def test_progress_separates_rollback_and_screen():
    passed, failed = [dict(count=128, accepted=n) for n in (116, 115)]
    prog = cp.Progress()
    assert prog.action(True, dict(down15=passed), True) == 'continue'
    assert prog.action(True, dict(down15=passed), True) == 'qualified'
    assert prog.stage == 0
    prog.advance()
    assert prog.stage == 1 and prog.streak == 0
    rows = dict(down15=failed, down20=passed)
    assert prog.action(True, rows, False) == 'continue'
    assert prog.action(False, rows, False) == 'rollback'
    assert prog.low_rollbacks == prog.low_bad == 0
    for count in range(1, 4):
        assert prog.action(True, rows, False) == 'continue'
        assert prog.action(True, rows, False) == 'rollback_low'
        assert prog.low_rollbacks == count and prog.streak == 0


def install_stubs(monkeypatch, results):
    """Synthetic block accounting. No environment is constructed in this suite."""
    def admit(path):
        torch.manual_seed(5)
        return torch.nn.Linear(3, 2), dict(eligible=True, reasons=[], student={}, count=128,
                                          sha256='baseline', source_report='retention', eval_seed=96187)

    def verify(student, source, stage, folder, device):
        zero = folder.name == 'probe_s0_00000'
        eligible, accepted, timely = (True, 0, 0) if zero else next(results)
        report = dict(eligible=eligible, student={}, reasons=[] if eligible else ['strafe'])
        row = dict(count=128, accepted=accepted, timely=timely, common_mean=0., common_1=0,
                   common_3=0, front_first=0, reasons={})
        return report, dict(down15=row, **({'down20': row} if stage else {}))

    blocks = []

    def train_block(args, device, learner, stage, start, stop, attempt, manifest):
        blocks.append((stage, start, stop, attempt))
        random.random()
        np.random.random()
        torch.rand(2)
        with torch.no_grad():
            learner.student.weight.fill_(stop)
            learner.critic[0].weight.fill_(stop)
        torch.rand(2, generator=learner.noise)
        torch.rand(2, generator=learner.shuffle)
        path = args.output/f's{stage}_{stop:05d}.pt'
        save(path, learner.state())
        return path

    monkeypatch.setattr(admission, 'admit', admit)
    monkeypatch.setattr(train_joint, 'train_block', train_block)
    monkeypatch.setattr(train_joint, 'verify', verify)
    monkeypatch.setattr(train_joint.gc, 'collect', lambda: None)
    return blocks


def launch(path, *args):
    settings = train_joint.parse([str(path), '--source', __file__, '--seed', '1042', *map(str, args)])
    path.mkdir()
    return train_joint.run(settings, 'cpu', {})


def test_screen_cannot_auto_promote_and_qualified_can_skip_low_stage(monkeypatch, tmp_path):
    blocks = install_stubs(monkeypatch, iter([(True, 116, 20)]*5))
    screen, full = tmp_path/'screen', tmp_path/'main'
    assert launch(screen, '--screen') == 'screen_complete'
    assert [b[0] for b in blocks] == [0, 0, 0]
    boundary = screen/'qualified_0.pt'
    assert torch.load(boundary, weights_only=True)['progress']['stage'] == 1
    assert torch.load(screen/'resume.pt', weights_only=True)['progress']['stage'] == 0
    assert launch(full, '--resume', boundary) == 'both_stages_passed'
    assert blocks[-2:] == [(1, 0, 100, 3), (1, 100, 200, 4)]
    record = json.loads((full/'qualified_1.json').read_text())
    assert sha256(full/record['checkpoint']) == record['sha256']
    assert sha256(full/record['boundary']) == record['boundary_sha256']


def test_early_qualification_keeps_weights_but_charges_later_block_and_rng(monkeypatch, tmp_path):
    passed = (True, 116, 20)
    blocks = install_stubs(monkeypatch, iter([passed, passed, (True, 115, 1), passed, passed]))
    screen = tmp_path/'screen'
    assert launch(screen, '--screen') == 'screen_complete'
    record = json.loads((screen/'qualified_0.json').read_text())
    assert record['iteration'] == 200 and record['used'] == [300, 0] and record['attempt'] == 3
    assert record['checkpoint'] == 's0_00200.pt' and record['probe'] == 'probe_s0_00200'
    assert sha256(screen/record['checkpoint']) == record['sha256']
    path = screen/record['boundary']
    assert sha256(path) == record['boundary_sha256']
    boundary = torch.load(path, weights_only=True)
    final = torch.load(screen/'resume.pt', weights_only=True)
    earlier = torch.load(screen/record['checkpoint'], weights_only=True)
    assert boundary['progress']['stage'] == 1 and boundary['progress']['used'] == [300, 0]
    assert boundary['progress']['attempt'] == 3
    for branch in ('learner', 'last_low', 'last_good'):
        for key in ('student', 'critic', 'optimizer', 'keep'):
            torch.testing.assert_close(boundary[branch][key], earlier[key])
    assert final['learner']['student']['weight'][0, 0] == 300
    for key in ('noise', 'shuffle'):
        assert not torch.equal(boundary['learner'][key], earlier[key])
        assert torch.equal(boundary['learner'][key], final['learner'][key])
    assert state_fingerprint(boundary['rng']) == state_fingerprint(final['rng'])
    assert launch(tmp_path/'main', '--resume', path) == 'both_stages_passed'
    assert blocks[-2:] == [(1, 0, 100, 3), (1, 100, 200, 4)]


def test_failed_probe_consumes_budget_and_preserves_random_stream(monkeypatch, tmp_path):
    blocks = install_stubs(monkeypatch, iter([(True, 0, 0), (False, 0, 0),
                                             (True, 0, 8), (True, 0, 0)]))
    screen, resumed = tmp_path/'screen', tmp_path/'resumed'
    assert launch(screen, '--screen', '--stage-budget', 200) == 'screen_complete'
    assert not list(screen.glob('diagnostic*')) and not list(screen.glob('qualified*'))
    path = screen/'resume.pt'
    restore = torch.load(path, weights_only=True)
    state = restore['learner']
    assert state['keep'] == .4 and state['optimizer']['param_groups'][0]['lr'] == 1.5e-6
    assert restore['progress']['used'] == [200, 0]
    assert restore['progress']['bad'] == 1
    assert not torch.equal(state['noise'], restore['last_good']['noise'])
    assert not torch.equal(state['shuffle'], restore['last_good']['shuffle'])
    with pytest.raises(ValueError, match='reward_profile'):
        launch(tmp_path/'wrong_config', '--resume', path, '--reward-profile', 'D')
    assert launch(resumed, '--resume', path, '--stage-budget', 400) == 'stage_0_budget_exhausted'
    assert blocks[-2:] == [(0, 200, 300, 2), (0, 300, 400, 3)]
    assert (resumed/'diagnostic_0.json').is_file() and not list(resumed.glob('qualified*'))
    restore['progress']['used'] = [0, 0]
    save(tmp_path/'bad.pt', restore)
    with pytest.raises(ValueError, match='boundary'):
        launch(tmp_path/'tampered', '--resume', tmp_path/'bad.pt')


@pytest.mark.parametrize(('eligible', 'stop', 'limit'), [
    (True, 'stopped_no_progress', 5), (False, 'stopped_old_skill_regression', 3),
])
def test_bounded_stops(monkeypatch, tmp_path, eligible, stop, limit):
    blocks = install_stubs(monkeypatch, iter([(eligible, 0, 0)]*limit))
    assert launch(tmp_path/'bounded') == stop
    assert len(blocks) == limit
    with pytest.raises(ValueError, match='stopped'):
        launch(tmp_path/'resume', '--resume', tmp_path/'bounded'/'resume.pt')
