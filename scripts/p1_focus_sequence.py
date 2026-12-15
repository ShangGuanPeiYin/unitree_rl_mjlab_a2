"""Supervise a focused P1 run, grade frozen <=20-step routes, then hand off to P2."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys

import torch

from src.tasks.velocity.v10 import cases, p2_eval, spec
from src.tasks.velocity.v10.checkpoint import atomic_json, checkpoint_validate, sha256, state_fingerprint
from src.tasks.velocity.v10.evaluation import SCORING_VERSION, grade_absolute_group, grade_group
from src.tasks.velocity.v10.identity import code_fingerprint
from src.tasks.velocity.v10.model import V10ActorCritic
from src.tasks.velocity.v10.setup_execution import checked


def read(path):
    return json.loads(path.read_text())


@contextmanager
def lock(path, wait=False):
    with path.open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield


def groups(rows):
    result = defaultdict(list)
    for row in rows:
        result[row['group_id']].append(row)
    return result


def limited(rows):
    return [row for row in rows if row.get('stairs', 0) <= 20]


def compare(manifest, rows, dagger, teacher, final):
    grades = {}
    for key, batch in groups(rows).items():
        grades[key] = [grade_absolute_group(batch, final=final),
                       grade_group(batch, dagger[key], final=final)]
        if key in teacher:
            grades[key].append(grade_group(batch, teacher[key], final=final))
    if set(grades) != set(groups(manifest)):
        raise ValueError('incomplete candidate evaluation')
    return grades


def teacher_groups(profile, suite):
    evidence = read(checked(profile['transition']['evidence']))
    if evidence['physical_sha256'] != profile['physical_sha256']:
        raise ValueError('historical reference physics differs')
    result = {}
    for ref in evidence['reports']:
        if (ref['course'], ref['suite']) == ('PPO', suite):
            report = read(checked(ref))
            for key, ids in ref['compatible_groups'].items():
                rows = report['groups'][key]
                if {r['case_sha256'] for r in rows} != set(ids):
                    raise ValueError('historical teacher case mismatch')
                result[key] = rows
    return result


def paired_groups(batches, models, folders, runner, cached):
    """Schedule whole groups; cache each role independently for crash recovery."""
    from src.tasks.velocity.v10.evaluation import ordered_results
    size = len(batches[0][1])
    width = max(1, runner.capacity // size)
    for start in range(0, len(batches), width):
        chunk = batches[start:start+width]
        combined = [case for _, batch in chunk for case in batch]
        for _, batch in chunk:
            if len(batch) != size or len({c['group_id'] for c in batch}) != 1:
                raise ValueError('mixed or incomplete evaluation group')
        measured = {}
        for role, model in models.items():
            path = folders[role]/(f'{chunk[0][0]:06d}.json' if cached else cases.digest(combined)+'.json')
            if path.exists():
                entry = read(path)
                rows = entry['rows']
                if cases.digest(rows) != entry['digest']:
                    raise ValueError('damaged evaluation cache')
            else:
                if cached:
                    raise ValueError(f'missing original measurement {path}')
                print(f"{combined[0]['suite']} {role} groups={start+1}-{start+len(chunk)} cases={len(combined)}", flush=True)
                rows = ordered_results(combined, runner.run(model, combined))
                atomic_json(path, dict(rows=rows, digest=cases.digest(rows)))
            measured[role] = ordered_results(combined, rows)
        for i, (offset, batch) in enumerate(chunk):
            yield offset, batch, {role: rows[i*size:(i+1)*size] for role, rows in measured.items()}


def evaluate(run, config, checkpoint, number, output, *, cached_a_sha=None, eval_num_envs=1024, suites=('A', 'B', 'PPO_FINAL')):
    source = code_fingerprint()
    digest = sha256(checkpoint)
    if not cached_a_sha and config['source'] != source:
        raise ValueError('source changed')
    old_a = run/'gates'/str(number)/'A.json'
    if cached_a_sha and sha256(old_a) != cached_a_sha:
        raise ValueError('original A report changed')
    root = Path(config['base_checkpoint']).parents[2]
    profile = read(root.parent/'execution_profile_N8096.json')
    state = torch.load(checkpoint, weights_only=False, map_location='cpu', mmap=True)
    checkpoint_validate(state, num_envs=config['num_envs'], physical_sha256=config['physical_sha256'],
                        expected_code_sha256=config['source'])
    if (state['extra']['p1_focus'] != dict(round=number, manifest_sha256=sha256(run/'manifest.json'))
            or state['physical_sha256'] != profile['physical_sha256']
            or state['physical_sha256'] != config['physical_sha256']
            or state['course'] != 'P1' or state['rounds']['PPO'] != config.get('ppo_offset', 250)+number):
        raise ValueError('candidate provenance differs')
    models = {}
    for role, key in [('candidate', 'model'), ('dagger', 'keep')]:
        model = V10ActorCritic()
        model.load_state_dict(state[key])
        models[role] = model.eval().requires_grad_(False)
    del state
    for suite in suites:
        cached = suite == 'A' and cached_a_sha
        print(f'P1 round={number} {suite} pid={os.getpid()} cached={bool(cached)}', flush=True)
        if not cached:
            for model in models.values():
                model.to('cuda:0')
        final = suite == 'PPO_FINAL'
        frozen = read(root/'frozen'/f'PPO_{suite}.json')
        if cases.digest(frozen['cases']) != frozen['sha256']:
            raise ValueError('damaged frozen suite')
        manifest = limited(frozen['cases'])
        if len(groups(manifest)) != 145 or len(manifest) != 145 * (100 if final else 20):
            raise ValueError('unexpected acceptance suite dimensions')
        size = 100 if final else 20
        suite_hash = cases.digest(manifest)
        if cached:
            old = read(old_a)
            if old['checkpoint_sha256'] != digest or old['suite_sha256'] != suite_hash:
                raise ValueError('A cache does not match selected checkpoint and suite')
        report = output/'gates'/str(number)/(suite+'.json')
        if report.exists():
            prior = read(report)
            if (prior['checkpoint_sha256'] != digest or prior['suite_sha256'] != suite_hash
                    or prior['source'] != source or prior['scoring'] != SCORING_VERSION):
                raise ValueError('gate report provenance differs')
            if not prior['passed']:
                return None
            if len(prior['groups']) != 145:
                raise ValueError('incomplete passing report')
            continue
        previous = output/'gates'/str(number-25)/(suite+'.json')
        old_grades = read(previous)['groups'] if previous.exists() else {}
        batches = [(i, manifest[i:i+size]) for i in range(0, len(manifest), size)]
        if eval_num_envs < size:
            raise ValueError('evaluation capacity must fit a complete group')
        capacity = size if cached else min(len(manifest), (eval_num_envs // size) * size)
        # Try previously failed groups first, then group similar durations.
        def priority(item):
            checks = old_grades.get(item[1][0]['group_id'], [])
            return (not any(not check['passed'] for check in checks), item[1][0]['max_steps'])
        folders = {}
        for role, model in models.items():
            key = cases.digest(dict(domain=None, weights=state_fingerprint(model.state_dict()),
                                    source=config['source'] if cached else source, manifest=suite_hash, stage=None,
                                    mode='nominal', batch_size=capacity, seed=spec.SEED))
            folders[role] = (run if cached else output)/'sequence_cache'/key
        teachers = teacher_groups(profile, suite)
        grades, dagger, candidates = {}, {}, {}
        passed = True
        warnings = 0
        with p2_eval.BatchRunner(capacity, None, 'nominal', 'cuda:0', None) as runner:
            planned = sorted(batches, key=priority)
            for offset, batch, measured in paired_groups(planned, models, folders, runner, cached):
                key = batch[0]['group_id']
                dagger[key] = measured['dagger']
                candidates[offset] = measured['candidate']
                grades.update(compare(batch, measured['candidate'], dagger, teachers, final))
                warnings += sum(len(check.get('warnings', [])) for check in grades[key])
                if any(not check['passed'] for check in grades[key]):
                    print(f'{suite} hard failure {key} {grades[key]}', flush=True)
                    passed = False
                    break
            print(f'{suite} builds={runner.builds} batches={runner.batches} steps={runner.steps}', flush=True)
        rows = [r for i in sorted(candidates) for r in candidates[i]]
        if cached and rows != old['candidate']:
            raise ValueError('A candidate cache differs from original measurements')
        print(f"{suite} passed={passed} groups={len(grades)}/145 successes={sum(r['passed'] for r in rows)}/{len(rows)} warnings={warnings}", flush=True)
        atomic_json(report, dict(checkpoint_sha256=digest, passed=passed, groups=grades,
                                 scoring=SCORING_VERSION, source=source, warnings=warnings,
                                 original_report_sha256=cached or None,
                                 planned_groups=145, evaluated_groups=len(grades),
                                 suite_sha256=suite_hash, dagger=dagger if final else {},
                                 candidate=rows))
        if not passed:
            return None
    return report


def _grade(run, config, checkpoint, number, output, cached_a_sha, eval_num_envs):
    from scripts.run_main_with_watchdog import install_capture_guard
    install_capture_guard()
    final = evaluate(run, config, checkpoint, number, output, cached_a_sha=cached_a_sha, eval_num_envs=eval_num_envs)
    if final is None:
        raise SystemExit(2)
    reports = {suite: sha256(final.parent/(suite+'.json')) for suite in ('A', 'B', 'PPO_FINAL')}
    atomic_json(output/'focus_acceptance.json',
                dict(round=number, manifest_sha256=sha256(run/'manifest.json'), source=code_fingerprint(),
                     scoring=SCORING_VERSION, checkpoint_sha256=sha256(checkpoint), max_stairs=20, reports=reports))


def run_sequence(run, output, p2_output, regrade, eval_num_envs=1024):
    from src.tasks.velocity.v10.p1_focus_train import _train, MAX_ROUNDS
    config = read(run/'manifest.json')
    status = output/'sequence_status.json'
    accepted = None

    def grade(n, checkpoint):
        nonlocal accepted
        if n < 50 or n % 25:
            return False
        atomic_json(status, dict(phase='evaluating', round=n, checkpoint=str(checkpoint)))
        worker = multiprocessing.get_context('spawn').Process(
            target=_grade, args=(run, config, checkpoint, n, output, regrade and regrade[1], eval_num_envs))
        worker.start()
        worker.join()
        if worker.exitcode == 2:
            atomic_json(status, dict(phase='rejected' if regrade else 'training', round=n))
            return False
        if worker.exitcode:
            raise RuntimeError(f'P1 grading worker exited {worker.exitcode}')
        accepted = checkpoint
        return True

    with lock(run/'focus.lock', wait=True):
        if regrade:
            checkpoint = run/'P1_focus_000050.pt'
            if sha256(checkpoint) != regrade[0]:
                raise ValueError('round 50 checkpoint changed')
            grade(50, checkpoint)
        else:
            from scripts.run_main_with_watchdog import install_capture_guard
            install_capture_guard()
            if config['source'] != code_fingerprint():
                raise ValueError('training source changed')
            n = read(run/'latest.json')['round'] if (run/'latest.json').exists() else 0
            if not grade(n, run/f'P1_focus_{n:06d}.pt'):
                _train(run, config, MAX_ROUNDS, 'cuda:0', on_checkpoint=grade)
            if not accepted:
                atomic_json(status, dict(phase='P1_budget_exhausted', round=MAX_ROUNDS))
    if not accepted:
        return 2
    # The grading process (including all Warp graphs) has exited before P2 starts.
    atomic_json(status, dict(phase='P2', checkpoint=str(accepted), output=str(p2_output)))
    result = subprocess.run([sys.executable, '-u', '-m', 'src.tasks.velocity.v10.p2_train',
                             '--checkpoint', str(accepted), '--output-dir', str(p2_output),
                             '--focus-certificate', str(output/'focus_acceptance.json'), '--num-envs', '4096', '--eval-num-envs', str(eval_num_envs)])
    if result.returncode not in (0, 2):
        result.check_returncode()
    atomic_json(status, dict(phase='P2_finished', passed=result.returncode == 0, output=str(p2_output)))
    return result.returncode


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--approved-run-sha256', required=True)
    parser.add_argument('--regrade-50', nargs=2, metavar=('CHECKPOINT_SHA256', 'ORIGINAL_A_SHA256'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--eval-num-envs', type=int, default=1024)
    parser.add_argument('--p2-output-dir', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    output = args.output_dir.resolve() if args.output_dir else run
    p2_output = args.p2_output_dir.resolve() if args.p2_output_dir else output.with_name(output.name+'_p2')
    if bool(args.regrade_50) != (output != run) or p2_output in (run, output):
        parser.error('use a separate output directory for regrading and another for P2')
    if sha256(run/'manifest.json') != args.approved_run_sha256:
        parser.error('approval does not match the selected run')
    output.mkdir(parents=True, exist_ok=True)
    with lock(output/'sequence.lock'):
        (output/'pipeline.pid').write_text(str(os.getpid())+'\n')
        try:
            raise SystemExit(run_sequence(run, output, p2_output, args.regrade_50, args.eval_num_envs))
        except Exception as exc:
            atomic_json(output/'sequence_status.json', dict(phase='error', error=repr(exc)))
            raise
