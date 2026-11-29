import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from src.tasks.velocity.s1_stairs.state import (
    ROOT, TrainConfig, bind_run, identity, load_checkpoint, save_checkpoint,
    shared_gpu_lock, recover_latest,
)
from src.tasks.velocity.v10.checkpoint import BudgetLedger
from src.tasks.velocity.v10.gpu_lock import gpu_execution_lock


def test_formal_budget_and_explicit_diagnostic():
    assert TrainConfig().validate().sample_cap == 777216000
    with pytest.raises(ValueError, match='8096'):
        TrainConfig(num_envs=10).validate()
    assert TrainConfig(num_envs=10, rounds=2, diagnostic=True).validate().sample_cap == 960


def test_recovery_does_not_refund_uncertain_or_executed_samples(tmp_path):
    path = tmp_path / 'costs.jsonl'
    ledger = BudgetLedger(path)
    ledger.reserve('executed', 'S1', 10, limit=30, kind='learning')
    ledger.mark_executed('executed')
    ledger.reserve('crashed', 'S1', 10, limit=30, kind='learning')
    recovered = BudgetLedger(path)
    recovered.reconcile_uncertain()
    assert recovered.report()['charged'] == {'learning:S1': 20}
    assert recovered.report()['executed'] == {'learning:S1': 10}
    assert recovered.report()['uncertain'] == {'learning:S1': 10}
    assert recovered.reserve('new', 'S1', 10, limit=30, kind='learning')
    recovered.mark_executed('new')
    with pytest.raises(RuntimeError, match='exhausted'):
        recovered.reserve('excess', 'S1', 1, limit=30, kind='learning')


def test_run_and_checkpoint_identity_and_atomic_pointer(tmp_path):
    config = TrainConfig(num_envs=10, rounds=2, diagnostic=True)
    expected = identity(config, ROOT / 'logs/good/s1_latest.pt')
    bind_run(tmp_path, expected)
    ledger = BudgetLedger(tmp_path / 'ledger.jsonl')
    model = torch.nn.Linear(2, 1)
    learner = torch.optim.Adam(model.parameters(), lr=3e-5)
    class Env:
        def state_dict(self):
            return {'round_number': 1, 'width_sampler': 'continuous-grounded-v1'}
    path = save_checkpoint(tmp_path, model=model, learner=learner, env=Env(),
                           completed_rounds=0, identity=expected, ledger=ledger)
    assert (tmp_path / 'latest.pt').resolve() == path
    restored = load_checkpoint(path, expected, ledger)
    assert all(torch.equal(restored['model'][k], v) for k, v in model.state_dict().items())
    bad = dict(expected, code_sha256='changed')
    with pytest.raises(ValueError, match='identity'):
        load_checkpoint(path, bad, ledger)
    with pytest.raises(ValueError, match='identity'):
        bind_run(tmp_path, bad)
    (tmp_path / 'latest.pt').unlink()
    path.with_suffix('.sha256.json').unlink()
    recovered, recovered_state = recover_latest(tmp_path, expected, ledger)
    assert recovered == path and recovered_state['completed_rounds'] == 0
    assert (tmp_path / 'latest.pt').resolve() == path
    with pytest.raises(FileExistsError):
        save_checkpoint(tmp_path, model=model, learner=learner, env=Env(),
                        completed_rounds=0, identity=expected, ledger=ledger)
    for p in tmp_path.glob('.checkpoint_*'):
        pytest.fail(f'partial checkpoint left behind: {p}')


def test_worktree_lease_matches_main_checkout_and_rejects_second_process():
    common = subprocess.check_output(['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
                                     cwd=ROOT, text=True).strip()
    main = Path(common).parent
    assert shared_gpu_lock(ROOT) == shared_gpu_lock(main)
    # A private path avoids taking the actual GPU lease during CPU unit tests.


def test_execution_lease_excludes_another_process(tmp_path):
    lock = tmp_path / 'lease'
    code = ('import fcntl,sys; f=open(sys.argv[1],"a+"); '
            'fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)')
    with gpu_execution_lock(lock):
        result = subprocess.run([sys.executable, '-c', code, str(lock)], capture_output=True)
        assert result.returncode != 0
        assert b'BlockingIOError' in result.stderr
    assert subprocess.run([sys.executable, '-c', code, str(lock)]).returncode == 0


def test_resource_publication_recovery_uses_checkpoint_before_next_rollout(tmp_path, monkeypatch):
    from src.tasks.velocity.s1_stairs import train
    sample = dict(passed=True, gpu_total_peak_mib=1200, process_rss_peak_bytes=5000,
                  cuda_allocated_peak_bytes=400, cuda_reserved_peak_bytes=600,
                  host_available_min_bytes=10000000000)
    with (tmp_path / 'metrics.jsonl').open('w') as f:
        for number in range(1, 6):
            f.write(json.dumps(dict(completed_rounds=number, resources=sample)) + '\n')
    calls = []
    def restore(path, *args):
        calls.append(path)
        return dict(passed=True, completed_rounds=5)
    monkeypatch.setattr(train, '_check_restore', restore)
    class Monitor:
        def check(self):
            return dict(sample, gpu_total_peak_mib=900)
    expected = dict(config=dict(rounds=2000, diagnostic=False))
    saved = tmp_path / 'round_000005.pt'
    assert train.admit_resources(tmp_path, saved, 5, expected, None, None, None, None, Monitor())
    report = json.loads((tmp_path / 'resource_admission.json').read_text())
    assert calls == [saved]
    assert report['rounds_included'] == 5 and report['gpu_total_peak_mib'] == 1200
    assert report['restore']['completed_rounds'] == 5
