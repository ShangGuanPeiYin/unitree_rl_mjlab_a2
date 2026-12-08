"""Reconcile each V3 bootstrap stage before giving the next worker the lease."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.verify_a2_multiskill_v2 import check, finite, read

SAMPLES = 8096 * 48
STAGES = (901, 902, 905)


def next_stage(project):
    """Skip only verified boundaries. A stopped but unverified boundary needs verification."""
    arm = project / 'arms/heuristic'
    for number in STAGES:
        path = project / f'accepted_{number}.json'
        if not path.exists():
            latest = read(arm/'latest.json')['completed_rounds'] if (arm/'latest.json').exists() else 900
            check(latest <= number, 'missing earlier stage acceptance')
            return f'check {number}' if latest == number else f'run {number}'
        receipt = read(path)
        check(receipt['passed'] and receipt['round'] == number, 'corrupt acceptance')
        from src.tasks.velocity.v10.checkpoint import sha256
        checkpoint = Path(receipt['checkpoint'])
        check(checkpoint.parent.resolve() == arm.resolve() and sha256(checkpoint) == receipt['sha256'],
              'accepted checkpoint changed')
    return 'long 0'


def verify_metrics(row, skill, n):
    from src.tasks.velocity.multiskill.curriculum_v3 import LANES
    from src.tasks.velocity.multiskill.migration_v3 import GPU
    m, c, r = row['metrics'], row['collection'], row['resources']
    check(row['completed_rounds'] == skill['completed_rounds'] == n
          and skill['checkpoint_sha256'] == row['checkpoint_sha256'], 'round binding')
    check(finite(row) and finite(skill), 'nonfinite measurements')
    check(r['passed'] and r['samples'] and not r['errors'] and r['gpu']['uuid'] == GPU
          and r['gpu']['index'] == 1 and r['host_available_min_bytes'] >= 8 * 1024**3
          and min(r[k] for k in ('gpu_total_peak_mib', 'process_rss_peak_bytes',
                                 'cuda_allocated_peak_bytes', 'cuda_reserved_peak_bytes')) > 0, 'resource telemetry')
    check(row['perception']['executed_alpha'] == 1 and m['phase'] == 'PPO'
          and m['updates'] == m['policy_updates'] == m['value_updates'] == 20
          and m['policy_grad_norm'] > 0 and m['value_grad_norm'] > 0
          and m['s1_bc'] == m['eth_bc'] == 0, 'incomplete PPO update')
    check(c['physical_samples'] == m['on_policy_samples'] == SAMPLES
          and c['per_skill'] == skill['per_skill'] and m['per_skill'] == skill['optimizer_by_skill']
          and c['per_skill'].keys() == m['per_skill'].keys(), 'collection mismatch')
    lanes = Counter()
    for label, data in c['per_skill'].items():
        opt = m['per_skill'][label]
        count = data['physical_samples']
        check(count == opt['samples'] == opt['optimizer_visits'] / 5 and count > 0, 'PPO sample loss')
        lanes[data['role']] += count
        if data['role'] == 'BACKWARD':
            check(data['mean_command']['vx'] < 0 and data['variant'] == 'pure', 'reverse contamination')
    check(lanes == Counter({key: v * 48 for key, v in LANES.items()}), 'incorrect lane quotas')


def verify(project, stop):
    import torch
    from src.tasks.velocity.multiskill.migration_v3 import migration_proof
    from src.tasks.velocity.multiskill.state import load_checkpoint
    from src.tasks.velocity.v10.checkpoint import atomic_json, BudgetLedger, sha256
    arm = project / 'arms/heuristic'
    identity = read(arm/'identity.json')
    ledger = BudgetLedger(project/'learning_costs.jsonl')
    proof = read(project/'migration_check.json')
    receipt = read(project/'continuation.json')
    status = read(arm/'status.json')
    check(status['reason'] == 'stop_after' and status['completed_rounds'] == stop, 'wrong stop')
    def load(path, digest, number):
        path = Path(path).resolve()
        check(path.parent == arm.resolve() and sha256(path) == digest, 'checkpoint hash')
        state = load_checkpoint(path, identity, ledger)
        check(state['completed_rounds'] == state['learner']['last_round'] == number
              and not state['curriculum']['guard_stop'], 'checkpoint round/guard')
        return state
    previous = load(proof['checkpoint'], proof['checkpoint_sha256'], 900)
    check(proof['passed'] and migration_proof(previous, receipt)['passed'], 'migration')
    rows, skills = [[json.loads(line) for line in (arm/name).read_text().splitlines()]
                    for name in ('metrics.jsonl', 'skill_metrics.jsonl')]
    check(len(rows) == len(skills) == stop - 900, 'duplicate or missing rounds')
    for n, (row, skill) in enumerate(zip(rows, skills, strict=True), 901):
        verify_metrics(row, skill, n)
        current = load(row['checkpoint'], row['checkpoint_sha256'], n)
        check(row['arm_charged'] == 234743808 + (n - 900) * SAMPLES
              and row['accounting'] == current['accounting'], 'ledger mismatch')
        if n in (902, 903):
            prior = read(project/f'accepted_{n-1}.json')
            check(row['resumed_from'] == prior['checkpoint'] and row['worker_pid'] != prior['pid'],
                  'independent recovery missing')
        for key in ('policy_updates', 'value_updates'):
            check(current['learner'][key] - previous['learner'][key] == 20, 'update counter')
        for prefix in ('actor.', 'critic'):
            check(any(not torch.equal(t, previous['model'][k]) for k, t in current['model'].items()
                      if k.startswith(prefix) and k.endswith('weight')), 'unchanged ' + prefix)
        previous = current
    latest = read(arm/'latest.json')
    path = (arm/latest['path']).resolve()
    saved = load(path, latest['sha256'], stop)
    check(saved['note'] == 'stopped' and saved['accounting'] == ledger.report() == rows[-1]['accounting']
          and all(torch.equal(t, previous['model'][k]) for k, t in saved['model'].items()), 'stop checkpoint mismatch')
    if stop == 905:
        report = read(arm/'resource_admission_A_0.json')
        check(report['passed'] and report['restore']['passed'] and report['identity'] == identity
              and report['measured_joint_rounds'] == list(range(901, 906)), 'five-round restore')
    result = dict(passed=True, round=stop, pid=rows[-1]['worker_pid'], checkpoint=str(path),
                  sha256=latest['sha256'], new_samples=(stop-900)*SAMPLES,
                  gpu_peak_mib=max(x['resources']['gpu_total_peak_mib'] for x in rows),
                  rss_peak_bytes=max(x['resources']['process_rss_peak_bytes'] for x in rows))
    atomic_json(project/f'accepted_{stop}.json', result)
    print('[V3] 验收通过', json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('stop', type=int, choices=STAGES, nargs='?')
    args = parser.parse_args()
    if args.stop is None:
        print(next_stage(args.project))
    else:
        verify(args.project, args.stop)
