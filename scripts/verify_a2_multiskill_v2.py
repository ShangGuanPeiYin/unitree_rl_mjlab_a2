"""Check the real first five PPO updates before allowing unattended V2 training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

SAMPLES = 4096 * 48
SKILL_LANES = dict(UP=819, FORWARD=328, BACKWARD=819, LEFT=307, RIGHT=307,
                   TURN_LEFT=307, TURN_RIGHT=307, TRANSITION=492, STOP=287, STAND=123)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def finite(value):
    if isinstance(value, dict):
        return all(finite(x) for x in value.values())
    if isinstance(value, list):
        return all(finite(x) for x in value)
    return not isinstance(value, float) or math.isfinite(value)


def verify_metrics(row, skills, number, previous_charged):
    check(row['completed_rounds'] == skills['completed_rounds'] == number and
          row['checkpoint_sha256'] == skills['checkpoint_sha256'], 'round or checkpoint mismatch')
    check(finite(skills) and finite(row['metrics']), 'nonfinite reward or optimizer statistic')
    check(row['resources']['passed'] and row['perception']['executed_alpha'] == 1.
          and row['metrics']['phase'] == 'PPO' and row['metrics']['policy_updates'] > 0
          and row['metrics']['value_updates'] > 0, 'missing joint PPO update or resource pass')
    check(row['arm_charged'] - previous_charged == row['metrics']['on_policy_samples']
          == row['collection']['physical_samples'] == SAMPLES, 'unexpected physical cost')
    counts = {k: v['physical_samples'] for k, v in skills['per_skill'].items()}
    check(counts.keys() == SKILL_LANES.keys() and min(counts.values()) > 0, 'missing initial skill')
    # A fallen lane can restart with the opposite sign within the same rollout.
    for group in (('LEFT', 'RIGHT'), ('TURN_LEFT', 'TURN_RIGHT'), ('BACKWARD',),
                  ('FORWARD',), ('UP',), ('STAND',), ('STOP',), ('TRANSITION',)):
        check(sum(counts[k] for k in group) == sum(SKILL_LANES[k] for k in group)*48,
              'incorrect initial lane allocation')
    check(skills['per_skill'] == row['collection']['per_skill']
          and skills['optimizer_by_skill'] == row['metrics']['per_skill']
          and {k: v['samples'] for k, v in skills['optimizer_by_skill'].items()}
          == counts, 'partial skill telemetry')


def verify(project, stop):
    import torch
    arm = project / 'arms' / 'heuristic'
    proof = read(project / 'migration_check.json')
    check(proof['passed'] and proof['source'] == proof['restored'], 'migration proof failed')
    latest = read(arm / 'status.json')
    check(latest['reason'] == 'stop_after' and latest['completed_rounds'] == stop,
          'worker did not finish the requested stage')
    charged = read(project / 'continuation.json')['historical_learning']['learning:heuristic/A']
    def load_model(path, digest):
        check(path.resolve().parent == arm.resolve() and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
              'unverified model checkpoint')
        return torch.load(path, map_location='cpu', weights_only=False)['model']
    previous = load_model(arm / 'round_000800_000.pt', proof['checkpoint_sha256'])
    rows, skills = [[json.loads(line) for line in (arm / name).read_text().splitlines()]
                    for name in ('metrics.jsonl', 'skill_metrics.jsonl')]
    check(len(rows) == len(skills) == stop-800, 'missing or duplicate updates')
    for n, (row, skill) in enumerate(zip(rows, skills, strict=True), 801):
        verify_metrics(row, skill, n, charged)
        current = load_model(Path(row['checkpoint']), row['checkpoint_sha256'])
        check(any(not torch.equal(v, previous[k]) for k, v in current.items() if v.is_floating_point()),
              'model did not change')
        previous, charged = current, row['arm_charged']
    if stop == 805:
        report = read(arm / 'resource_admission_A_0.json')
        check(report['passed'] and report['restore']['passed'] and
              report['measured_joint_rounds'] == list(range(801, 806)), 'five-round restore check failed')
    print(f'[V2] 第 {stop} 轮验收通过，已检查 {stop-800} 轮参数更新、分技能样本、费用和资源')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('stop', type=int, choices=(801, 802, 805))
    args = parser.parse_args()
    verify(args.project, args.stop)
