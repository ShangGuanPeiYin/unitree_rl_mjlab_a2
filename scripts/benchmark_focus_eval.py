"""Standalone B benchmark. Use a new directory for each uncached measurement."""
import argparse
import time
from pathlib import Path

import torch

from scripts.p1_focus_sequence import compare, groups, limited, paired_groups, read, teacher_groups
from src.tasks.velocity.v10 import cases, spec
from src.tasks.velocity.v10.checkpoint import atomic_json, sha256, state_fingerprint
from src.tasks.velocity.v10.evaluation import SCORING_VERSION
from src.tasks.velocity.v10.identity import code_fingerprint
from src.tasks.velocity.v10.model import V10ActorCritic
from src.tasks.velocity.v10.p2_eval import BatchRunner


def normalized(grades):
    return {k: [dict(g, **{key: sorted(g[key]) for key in ('reasons', 'warnings') if key in g})
                for g in checks] for k, checks in grades.items()}


def verdict(checks):
    return [(g['passed'], sorted(g['reasons']), sorted(g.get('warnings', []))) for g in checks]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--reference-run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--eval-num-envs', type=int, default=1024)
    parser.add_argument('--groups', type=int, default=145)
    parser.add_argument('--replay', action='store_true', help='CPU replay of prior physical measurements only')
    args = parser.parse_args()
    if not 1 <= args.groups <= 145 or args.eval_num_envs < 20:
        parser.error('require 1..145 groups and at least 20 slots')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    source = code_fingerprint()
    config = read(args.checkpoint.parent/'manifest.json')
    state = torch.load(args.checkpoint, mmap=True, map_location='cpu', weights_only=False)
    number = state['extra']['p1_focus']['round']
    ref_path = args.reference_run/'gates'/str(number)/'B.json'
    reference = read(ref_path)
    manifest = limited(cases.suite('PPO', 'B', 20))
    if (reference['checkpoint_sha256'] != sha256(args.checkpoint)
            or reference['suite_sha256'] != cases.digest(manifest)
            or reference['scoring'] != SCORING_VERSION):
        raise ValueError('reference mismatch')
    profile = read(Path(config['base_checkpoint']).parents[3]/'execution_profile_N8096.json')
    teachers = teacher_groups(profile, 'B')
    models, folders = {}, {}
    if not args.replay:
        from scripts.run_main_with_watchdog import install_capture_guard
        install_capture_guard()
    for label, key in [('candidate', 'model'), ('dagger', 'keep')]:
        folders[label] = args.output_dir/label
        if args.replay:
            digest = cases.digest(dict(domain=None, weights=state_fingerprint(state[key]),
                                       source=reference['source'], manifest=reference['suite_sha256'],
                                       stage=None, mode='nominal', batch_size=20, seed=spec.SEED))
            table = {}
            for i in range(0, len(manifest), 20):
                entry = read(args.reference_run/'sequence_cache'/digest/f'{i:06d}.json')
                if entry['digest'] != cases.digest(entry['rows']):
                    raise ValueError('damaged reference cache')
                for row in entry['rows']:
                    table[row['case_sha256']] = row
            models[label] = table
        else:
            model = V10ActorCritic()
            model.load_state_dict(state[key])
            models[label] = model.eval().requires_grad_(False).to('cuda:0')
    del state
    # Evenly sample the frozen order for a small mixed-terrain smoke test.
    offsets = [20*(i*145//args.groups) for i in range(args.groups)]
    batches = sorted([(i, manifest[i:i+20]) for i in offsets], key=lambda item: item[1][0]['max_steps'])
    capacity = min(20*args.groups, args.eval_num_envs//20*20)
    runner = BatchRunner(capacity, None, 'nominal', 'cuda:0', None)
    if args.replay:
        # Deliberately reverse completion order, including across group boundaries.
        def replay(table, batch):
            runner.batches += 1
            return [table[c['case_sha256']] for c in reversed(batch)]
        runner.run = replay
    grades, rows = {}, {}
    t0 = time.monotonic()
    with runner:
        for i, batch, measured in paired_groups(batches, models, folders, runner, False):
            rows[i] = measured['candidate']
            grades.update(compare(batch, rows[i], groups(measured['dagger']), teachers, False))
    checked = normalized(grades)
    old = normalized(reference['groups'])
    ordered = [r for i in offsets for r in rows[i]]
    prior = [r for i in offsets for r in reference['candidate'][i:i+20]]
    assert [r['case_sha256'] for r in ordered] == [r['case_sha256'] for r in prior]
    result = dict(replay=args.replay, capacity=capacity, groups=len(grades), cases=len(ordered),
                  roles=list(models), builds=runner.builds, batches=runner.batches, steps=runner.steps,
                  elapsed_seconds=time.monotonic()-started, measurement_seconds=time.monotonic()-t0,
                  source=source, reference_sha256=sha256(ref_path),
                  peak_reserved_mib=0 if args.replay else torch.cuda.max_memory_reserved()/2**20,
                  successes=sum(r['passed'] for r in ordered),
                  hard_failures=[k for k, gs in grades.items() if not all(g['passed'] for g in gs)],
                  warnings=sum(len(g.get('warnings', [])) for gs in grades.values() for g in gs),
                  changed_successes=sum(r['passed'] != p['passed'] for r,p in zip(ordered,prior,strict=True)),
                  identical_group_metrics=sum(gs == old[k] for k,gs in checked.items()),
                  changed_verdicts=[k for k,gs in checked.items() if verdict(gs) != verdict(old[k])])
    atomic_json(args.output_dir/'grades.json', grades)
    atomic_json(args.output_dir/'benchmark.json', result)
    print(result, flush=True)
    if (result['changed_verdicts'] or result['changed_successes']
            or args.replay and (ordered != prior or result['identical_group_metrics'] != args.groups)):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
