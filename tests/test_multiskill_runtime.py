"""Recovery/curriculum invariants that must survive an interrupted long run."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from src.tasks.velocity.multiskill.spec import Curriculum, TrainConfig, role_counts
from src.tasks.velocity.multiskill.state import save_checkpoint, recover_latest, load_checkpoint
from src.tasks.velocity.multiskill.resources import resolve_gpu
from src.tasks.velocity.v10.checkpoint import BudgetLedger


def test_formal_budget_and_no_silent_smaller_configuration():
    assert TrainConfig().validate().sample_cap == 1_554_432_000
    assert TrainConfig(num_envs=4096).validate().sample_cap == 786_432_000
    with pytest.raises(ValueError):
        TrainConfig(num_envs=2048).validate()
    assert sum(role_counts(8096, 'C').values()) == 8096
    assert role_counts(8096, 'C')['CHAIN'] == 1619


def test_curriculum_requires_consecutive_distinct_evidence_and_discards_unused_allowance():
    curriculum = Curriculum()
    for n, passed in ((100, True), (200, False), (300, True), (400, True)):
        while curriculum.completed_rounds < n:
            curriculum.advance_round()
        result = curriculum.assess(passed)
    assert result['changed'] and curriculum.stage == 'B' and curriculum.level == 1
    assert curriculum.stage_rounds == 0 and curriculum.completed_rounds == 400
    with pytest.raises(ValueError):
        curriculum.assess(True)
    recovered = Curriculum.from_state(curriculum.state_dict())
    assert recovered.state_dict() == curriculum.state_dict()
    # Two B difficulty gates consume the same B budget; they do not reset it.
    for n in (500, 600):
        while recovered.completed_rounds < n:
            recovered.advance_round()
        recovered.assess(True)
    assert recovered.level == 2 and recovered.stage_rounds == 200


class _State:
    def __init__(self, values):
        self.values = values

    def state_dict(self):
        return self.values


def test_orphan_snapshot_is_recovered_and_crash_charge_not_refunded(tmp_path):
    ledger = BudgetLedger(tmp_path / 'costs.jsonl')
    ledger.reserve('step0', 'MULTISKILL', 10, limit=100, kind='learning')
    ledger.mark_executed('step0')
    model = torch.nn.Linear(2, 1)
    curriculum = Curriculum(completed_rounds=1, stage_rounds=1)
    expected = {'schema': 'test-state', 'config': {'num_envs': 10}}
    path = save_checkpoint(tmp_path, model=model, learner=_State({'step': 1}),
        env=_State({'episode': 4}), curriculum=curriculum, identity=expected, ledger=ledger)
    path.with_suffix('.sha256.json').unlink()
    (tmp_path / 'latest.pt').unlink()
    ledger.reserve('uncertain', 'MULTISKILL', 10, limit=100, kind='learning')
    ledger.reconcile_uncertain()
    found, restored = recover_latest(tmp_path, expected, ledger)
    assert found == path and restored['completed_rounds'] == 1
    assert ledger.totals()['learning:MULTISKILL'] == 20
    assert path.with_suffix('.sha256.json').is_file()
    # A post-evaluation snapshot is a new immutable revision at the same round.
    other = save_checkpoint(tmp_path, model=model, learner=_State({'step': 1}),
        env=_State({'episode': 5}), curriculum=curriculum, identity=expected, ledger=ledger,
        note='evaluation')
    assert other != path and path.is_file()
    assert recover_latest(tmp_path, expected, ledger)[0] == other
    with pytest.raises(ValueError, match='identity'):
        load_checkpoint(other, dict(expected, schema='changed'), ledger)


def test_uuid_binding_does_not_assume_cuda_ordinal_is_nvml_ordinal():
    uuid = 'GPU-f948f612-bdc7-7c1c-0e5f-a2bb0584c03d'
    properties = type('Properties', (), {'uuid': uuid})()
    output = ('0, GPU-ed686d22-3aaa-f007-b72e-4ba103336d04, RTX 4090\n'
              f'1, {uuid}, RTX 4090\n')
    with patch('torch.cuda.get_device_properties', return_value=properties), \
         patch('subprocess.check_output', return_value=output):
        gpu = resolve_gpu('cuda:0')
    assert gpu['logical'] == 'cuda:0' and gpu['index'] == 1 and gpu['uuid'] == uuid


def test_selected_rng_never_reads_or_restores_other_cuda_devices():
    from src.tasks.velocity.multiskill.state import rng_state, restore_rng
    with patch('torch.cuda.is_initialized', return_value=True), \
         patch('torch.cuda.get_rng_state', return_value=torch.tensor([1,2], dtype=torch.uint8)) as get, \
         patch('torch.cuda.set_rng_state') as put, \
         patch('torch.cuda.get_rng_state_all', side_effect=AssertionError('all-device read')), \
         patch('torch.cuda.set_rng_state_all', side_effect=AssertionError('all-device write')):
        state = rng_state('cuda:1')
        get.assert_called_once_with(1)
        restore_rng(state, 'cuda:1')
        put.assert_called_once_with(state['cuda_state'], 1)
        with patch('random.setstate') as python_rng, patch('numpy.random.set_state') as numpy_rng, \
             patch('torch.set_rng_state') as cpu_rng:
            with pytest.raises(ValueError, match='different CUDA'):
                restore_rng(state, 'cuda:0')
            python_rng.assert_not_called(); numpy_rng.assert_not_called(); cpu_rng.assert_not_called()
        assert put.call_count == 1


def test_cpu_rng_snapshot_does_not_initialize_cuda_or_accept_old_all_device_state():
    from src.tasks.velocity.multiskill.state import rng_state, restore_rng
    with patch('torch.cuda.is_initialized', return_value=False), \
         patch('torch.cuda.get_rng_state', side_effect=AssertionError('CUDA initialized')), \
         patch('torch.cuda.current_device', side_effect=AssertionError('CUDA initialized')):
        state = rng_state('cuda:1')
        assert state['cuda_device'] is None and state['cuda_state'] is None
        restore_rng(state, 'cuda:1')
        with pytest.raises(ValueError, match='selected-device'):
            restore_rng(dict(cuda=[]), 'cuda:1')


def test_training_seed_selects_one_cuda_generator_without_global_reseeding():
    from contextlib import nullcontext
    from src.tasks.velocity.multiskill.state import seed_selected
    with patch('torch.cuda.device', return_value=nullcontext()) as device, \
         patch('torch.cuda.manual_seed') as selected, \
         patch('torch.cuda.manual_seed_all', side_effect=AssertionError('all-device seed')), \
         patch('torch.manual_seed', side_effect=AssertionError('global device seed')):
        seed_selected(42, 'cuda:1')
        device.assert_called_once_with('cuda:1')
        selected.assert_called_once_with(42)
