"""Conservative cross-arm charges and immutable curriculum transitions."""
from dataclasses import replace
import json
from unittest.mock import Mock, patch

import pytest

from src.tasks.velocity.multiskill.accounting import LearningBudget
from src.tasks.velocity.multiskill.cases import digest
from src.tasks.velocity.multiskill.spec import TrainConfig, Curriculum, PROJECT_SAMPLE_CAP
from src.tasks.velocity.multiskill.train import (promote_pilot, verify_selection, resource_admission,
    _bound_checkpoint, metric_rows, append_metric)
from src.tasks.velocity.v10.checkpoint import sha256


def test_pilot_recovery_keeps_charges_and_winner_cannot_spend_losers_budget(tmp_path):
    config = TrainConfig(perception='full')
    ledger = LearningBudget(tmp_path, config, pilot=True)
    ledger.reserve_step('interrupted', ledger.arm_limit, 'A')
    ledger.reconcile_uncertain()
    assert not ledger.can_reserve(1, 'A')
    resumed = LearningBudget(tmp_path, config, pilot=False)
    assert resumed.charged() == ledger.arm_limit
    assert resumed.can_reserve(8096, 'B')
    other = LearningBudget(tmp_path, replace(config, perception='heuristic'), pilot=True)
    assert other.charged() == 0
    other.reserve_step('other', 8096, 'A')
    other.mark_executed('other')
    assert resumed.charged() == ledger.arm_limit
    assert sum(other.totals().values()) == ledger.arm_limit+8096


def test_all_three_learning_limits_are_checked_under_the_reservation_lock(tmp_path):
    ledger = LearningBudget(tmp_path, TrainConfig(perception='full'))
    ledger.reserve_step('stage', 500*8096*48, 'A')
    ledger.mark_executed('stage')
    with pytest.raises(RuntimeError, match='stage'):
        ledger.reserve_step('over', 1, 'A')
    # A separately filled journal cannot slip past a stale can_reserve check.
    with patch.object(ledger, 'project_limit', sum(ledger.totals().values())):
        with pytest.raises(RuntimeError, match='project'):
            ledger.reserve_step('project', 1, 'B')
    assert ledger.project_limit == PROJECT_SAMPLE_CAP
    with patch.object(ledger, 'arm_limit', ledger.charged()):
        with pytest.raises(RuntimeError, match='arm'):
            ledger.reserve_step('arm', 1, 'B')


def test_pilot_promotion_is_bound_to_one_winner_and_discards_unused_a():
    selection = dict(passed=True, winner=dict(arm='heuristic', checkpoint_sha256='a'*64))
    original = Curriculum(completed_rounds=300, stage_rounds=300)
    result = promote_pilot(original, selection, 'heuristic')
    assert (result.stage, result.level, result.completed_rounds, result.stage_rounds) == ('B', 1, 300, 0)
    assert result.last_evaluation_round == 300
    assert result.history[-1]['expired_A_rounds'] == 200
    assert original.stage == 'A'
    with pytest.raises(ValueError, match='winner'):
        promote_pilot(original, selection, 'fpm')
    with pytest.raises(ValueError, match='round-300'):
        promote_pilot(Curriculum(), selection, 'heuristic')


def test_selection_and_evaluation_binding_detect_changed_artifacts(tmp_path):
    checkpoint = tmp_path / 'model.pt'; checkpoint.write_bytes(b'paired-policy-fpm')
    row = dict(passed=True, winner=dict(arm='full', eligible=True,
        checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint)))
    row['selection_sha256'] = digest(row)
    assert verify_selection(row) == row
    altered = dict(row, passed=False)
    with pytest.raises(ValueError, match='digest'):
        verify_selection(altered)
    c = Curriculum(completed_rounds=300, stage_rounds=300)
    assert _bound_checkpoint(tmp_path / 'eval', checkpoint, c) == checkpoint
    revised = tmp_path / 'after_eval.pt'; revised.write_bytes(b'another-snapshot')
    assert _bound_checkpoint(tmp_path / 'eval', revised, c) == checkpoint
    checkpoint.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        verify_selection(row)
    with pytest.raises(ValueError, match='changed'):
        _bound_checkpoint(tmp_path / 'eval', revised, c)


def test_resource_admission_requires_executed_alpha_one_and_real_fpm_obligations(tmp_path):
    rows = [dict(completed_rounds=n, curriculum=dict(stage='A', level=0),
        metrics=dict(phase='PPO', policy_updates=1), resources=dict(passed=True),
        perception=dict(alpha=1., executed_alpha=1. if n>100 else .96,
                        fit_executed=True, shadow_checked=True, ring_peak_steps=768, fit_ring_steps=192,
                        evidence_ready=True)) for n in range(100,105)]
    path = tmp_path / 'metrics.jsonl'
    def write():
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    write()
    args = (tmp_path, tmp_path/'cp.pt', dict(config=dict(perception='fpm', diagnostic=False)),
            None, None, None, None, Mock(), Curriculum())
    with patch('src.tasks.velocity.multiskill.train._restore_check', return_value=dict(passed=True)) as restore, \
            patch('src.tasks.velocity.multiskill.train.verify_metric_checkpoint'):
        assert resource_admission(*args) is None
        restore.assert_not_called()
        rows[0]['perception']['executed_alpha'] = 1.
        rows[-1]['perception']['evidence_ready'] = False
        write()
        assert resource_admission(*args) is None
        rows[-1]['perception']['evidence_ready'] = True
        write()
        assert resource_admission(*args) is None  # Full ring alone cannot certify the fit memory path.
        rows[-1]['perception']['fit_ring_steps'] = 768
        write()
        args[-2].check.return_value = dict(passed=True)
        receipt = resource_admission(*args)
        assert receipt['measured_joint_rounds'] == list(range(100,105))
        assert receipt['fpm_obligations']['ring_peak_steps'] == 768


def test_metrics_latest_attempt_wins_before_filter_and_partial_tail_is_repaired(tmp_path):
    path = tmp_path/'metrics.jsonl'
    append_metric(path, dict(completed_rounds=240, alpha=1.))
    append_metric(path, dict(completed_rounds=240, alpha=.96))
    with path.open('a') as handle:
        handle.write('{"completed_rounds":24')
    assert metric_rows(path) == [dict(completed_rounds=240, alpha=.96)]
    append_metric(path, dict(completed_rounds=241, alpha=.96))
    assert metric_rows(path) == [dict(completed_rounds=240, alpha=.96), dict(completed_rounds=241, alpha=.96)]
