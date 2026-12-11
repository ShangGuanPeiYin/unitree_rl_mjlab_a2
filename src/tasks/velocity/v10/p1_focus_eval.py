"""Compare P1 checkpoints on fixed nominal routes held out of the training sampler."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from . import cases, spec

SUITE = 'P1_FOCUS_DIAGNOSTIC'
BASELINE = spec.ROOT / 'logs/a2_v10/server_fresh/dynamic_N8096/learning/P1/P1_000250_boundary.pt'

# The four narrow-platform groups below failed the original round-250 A gate.
# These diagnostic replicas use fresh initial states, distinct from A/B/FINAL.
STAIR_GROUPS = {
    (10, .8, .5, 'walk'), (10, .8, .5, 'ramp_2s'),
    (20, .8, .3, 'ramp_2s'), (40, .8, .5, 'ramp_2s'),
    (20, 1.2, .6, 'instant'), (40, 4., .6, 'walk'),
}


def diagnostic_cases():
    selected = []
    for row in cases.suite('PPO', SUITE, 2):
        task = row['task']
        if task == 'S_ROUTE':
            include = (row['stairs'], row['width'], row['speed'], row['stop_mode']) in STAIR_GROUPS
        elif task.startswith('P_'):
            include = row['height'] == 8. and row['width'] == 4. and row['speed'] == .6
        else:
            include = task == 'F_STAND' or row['speed'] == .5
        if include:
            selected.append(row)
    return selected


def summarize(rows):
    reasons = Counter()
    missing_windows = Counter()
    rmses = defaultdict(list)
    stairs = Counter()
    for case, grade in rows:
        failures = grade['reasons']
        reasons.update(failures)
        missing_windows.update(set(grade['expected_windows']) - grade['windows'].keys())
        if case['task'] == 'S_ROUTE':
            stairs['attempted'] += 1
            stairs['top_reached'] += int('missing_top' not in failures)
            stairs['handoff_qualified'] += int('setup_handoff_failed' not in failures)
        for window, metrics in grade['windows'].items():
            if 'rmse' in metrics:
                rmses[window].append(metrics['rmse'])
    return dict(total=len(rows), passed=sum(grade['passed'] for _, grade in rows),
                stair_events=stairs, failure_reasons=reasons, missing_windows=missing_windows,
                speed_rmse_by_window={key: dict(measured_cases=len(values), mean_m_s=sum(values)/len(values))
                                      for key, values in rmses.items()})


def compare(manifest, candidate, baseline):
    per_task = defaultdict(list)
    results = []
    for case, new, old in zip(manifest, candidate, baseline, strict=True):
        for grade in (new, old):
            if (grade['case_sha256'] != case['case_sha256'] or grade['group_id'] != case['group_id']
                    or type(grade['passed']) is not bool):
                raise ValueError('diagnostic row differs from the scheduled case')
        per_task[case['task']].append((case, new, old))
        results.append(dict(case=case, candidate=new, baseline=old))
    summary = {}
    for task, pairs in per_task.items():
        summary[task] = dict(candidate=summarize([(c, new) for c, new, _ in pairs]),
                             baseline=summarize([(c, old) for c, _, old in pairs]),
                             rescued=sum(new['passed'] and not old['passed'] for _, new, old in pairs),
                             lost=sum(old['passed'] and not new['passed'] for _, new, old in pairs))
    return dict(by_task=summary, cases=results)


def evaluate(manifest, checkpoint, baseline, output, device, batch_size):
    import torch
    from .checkpoint import atomic_json, sha256
    from .identity import code_fingerprint
    from .model import V10ActorCritic
    from .p2_eval import _measure

    weights = {}
    measurements = {}
    for role, path in [('candidate', checkpoint), ('baseline', baseline)]:
        weights[role] = dict(path=str(path.resolve()), sha256=sha256(path))
        payload = torch.load(path, weights_only=False, map_location='cpu', mmap=True)
        model = V10ActorCritic()
        model.load_state_dict(payload['model'], strict=True)
        del payload
        model.to(device).eval().requires_grad_(False)
        measurements[role] = _measure(model, manifest, None, 'nominal', device, batch_size,
                                      output/'p1_focus_eval_cache', None)
        del model
    identity = dict(suite=SUITE, manifest_sha256=cases.digest(manifest), checkpoints=weights,
                    source_sha256=code_fingerprint(), batch_size=batch_size, device=device)
    report = compare(manifest, **measurements)
    path = output/f'p1_focus_diagnostic_{cases.digest(identity)}.json'
    atomic_json(path, dict(diagnostic_only=True, **identity, **report))
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, help='Focus candidate with a model state dictionary')
    parser.add_argument('--baseline', type=Path, default=BASELINE)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--check', '--plan-only', action='store_true', help='Print the suite plan without simulation')
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error('--batch-size must be positive')
    manifest = diagnostic_cases()
    if args.check:
        print(json.dumps(dict(suite=SUITE, diagnostic_only=True, case_count=len(manifest),
                              cases_by_task=Counter(c['task'] for c in manifest),
                              suite_sha256=cases.digest(manifest)), indent=2))
        return
    if args.checkpoint is None or not args.checkpoint.is_file() or not args.baseline.is_file():
        parser.error('candidate and baseline checkpoint files must exist')
    if args.output_dir is None:
        parser.error('--output-dir is required for physical diagnostics')
    from scripts.run_main_with_watchdog import install_capture_guard
    install_capture_guard()
    path = evaluate(manifest, args.checkpoint, args.baseline, args.output_dir, args.device, args.batch_size)
    print(path)


if __name__ == '__main__':
    main()
