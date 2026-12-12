"""Supervise a focused P1 run, grade frozen <=20-step routes, then hand off to P2."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import torch

from src.tasks.velocity.v10 import cases, p2_eval, spec
from src.tasks.velocity.v10.checkpoint import atomic_json, sha256, state_fingerprint
from src.tasks.velocity.v10.evaluation import grade_absolute_group, grade_group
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


def evaluate(run, config, checkpoint, number):
    root = Path(config['base_checkpoint']).parents[2]
    profile = read(root.parent/'execution_profile_N8096.json')
    state = torch.load(checkpoint, weights_only=False, map_location='cpu', mmap=True)
    if (state['extra']['p1_focus'] != dict(round=number, manifest_sha256=sha256(run/'manifest.json'))
            or state['physical_sha256'] != profile['physical_sha256']):
        raise ValueError('candidate provenance differs')
    models = {}
    for role, key in [('candidate', 'model'), ('dagger', 'keep')]:
        model = V10ActorCritic()
        model.load_state_dict(state[key])
        models[role] = model.to('cuda:0').eval().requires_grad_(False)
    del state
    digest = sha256(checkpoint)
    for suite in ('A', 'B', 'PPO_FINAL'):
        final = suite == 'PPO_FINAL'
        frozen = read(root/'frozen'/f'PPO_{suite}.json')
        if cases.digest(frozen['cases']) != frozen['sha256']:
            raise ValueError('damaged frozen suite')
        manifest = limited(frozen['cases'])
        if len(groups(manifest)) != 145 or len(manifest) != 145 * (100 if final else 20):
            raise ValueError('unexpected acceptance suite dimensions')
        size = 100 if final else 20
        suite_hash = cases.digest(manifest)
        report = run/'gates'/str(number)/(suite+'.json')
        if report.exists():
            prior = read(report)
            if prior['checkpoint_sha256'] != digest or prior['suite_sha256'] != suite_hash:
                raise ValueError('gate report provenance differs')
            if not prior['passed']:
                return None
            if len(prior['groups']) != 145:
                raise ValueError('incomplete passing report')
            continue
        previous = run/'gates'/str(number-25)/(suite+'.json')
        old_grades = read(previous)['groups'] if previous.exists() else {}
        batches = [(i, manifest[i:i+size]) for i in range(0, len(manifest), size)]
        # Try previously failed groups first. Offsets and physics batches stay fixed.
        def priority(item):
            checks = old_grades.get(item[1][0]['group_id'], [])
            return 0 if any(not check['passed'] for check in checks) else 1
        folders = {}
        for role, model in models.items():
            key = cases.digest(dict(domain=None, weights=state_fingerprint(model.state_dict()),
                                    source=config['source'], manifest=suite_hash, stage=None,
                                    mode='nominal', batch_size=size, seed=spec.SEED))
            folders[role] = run/'sequence_cache'/key
        teachers = teacher_groups(profile, suite)
        grades, dagger, candidates = {}, {}, {}
        passed = True
        for offset, batch in sorted(batches, key=priority):
            key = batch[0]['group_id']
            if any(c['group_id'] != key for c in batch):
                raise ValueError('mixed evaluation group')
            measured = {}
            for role, model in models.items():
                path = folders[role]/f'{offset:06d}.json'
                if path.exists():
                    entry = read(path)
                    rows = entry['rows']
                    if cases.digest(rows) != entry['digest']:
                        raise ValueError('damaged evaluation cache')
                else:
                    rows = p2_eval._evaluate_batch(model, batch, None, 'nominal', 'cuda:0', None)
                    atomic_json(path, dict(rows=rows, digest=cases.digest(rows)))
                if [r['case_sha256'] for r in rows] != [c['case_sha256'] for c in batch]:
                    raise ValueError('evaluation batch mismatch')
                measured[role] = rows
            dagger[key] = measured['dagger']
            candidates[offset] = measured['candidate']
            grades.update(compare(batch, measured['candidate'], dagger, teachers, final))
            if any(not check['passed'] for check in grades[key]):
                passed = False
                break
        atomic_json(report, dict(checkpoint_sha256=digest, passed=passed, groups=grades,
                                 planned_groups=145, evaluated_groups=len(grades),
                                 suite_sha256=suite_hash, dagger=dagger if final else {},
                                 candidate=[r for i in sorted(candidates) for r in candidates[i]]))
        if not passed:
            return None
    return report


def run_sequence(run):
    from scripts.run_main_with_watchdog import install_capture_guard
    install_capture_guard()
    config = read(run/'manifest.json')
    if config['source'] != code_fingerprint():
        raise ValueError('training source changed')
    status = run/'sequence_status.json'
    for n in range(50, 251, 25):
        checkpoint = run/f'P1_focus_{n:06d}.pt'
        atomic_json(status, dict(phase='waiting_for_training', target=n))
        with lock(run/'focus.lock', wait=True):
            pass
        if not checkpoint.exists():
            subprocess.run([sys.executable, '-u', '-m', 'src.tasks.velocity.v10.p1_focus_train',
                            '--checkpoint', config['base_checkpoint'], '--approval', config['approval'],
                            '--initial-weights', config['initial_weights'], '--output-dir', str(run),
                            '--num-envs', str(config['num_envs']), '--stop-round', str(n)], check=True)
        atomic_json(status, dict(phase='evaluating', round=n))
        final = evaluate(run, config, checkpoint, n)
        if final:
            from src.tasks.velocity.v10.p2_train import train
            output = run.parent/(run.name+'_p2')
            output.mkdir(exist_ok=True)
            digest = sha256(checkpoint)
            reports = {}
            for suite in ('A', 'B', 'PPO_FINAL'):
                path = final.parent/(suite+'.json')
                report = read(path)
                if report['checkpoint_sha256'] != digest or not report['passed'] or len(report['groups']) != 145:
                    raise ValueError('missing matching 20-step acceptance evidence')
                reports[suite] = sha256(path)
            certificate = run/'focus_acceptance.json'
            atomic_json(certificate, dict(round=n, manifest_sha256=sha256(run/'manifest.json'),
                                          checkpoint_sha256=digest, max_stairs=20, reports=reports))
            context = dict(p1_root=str(run), checkpoint_sha256=digest,
                           certificate_sha256=sha256(certificate), acceptance_event='focus20:'+sha256(certificate))

            def final_reference(manifest, rows, _root):
                if sha256(final) != reports['PPO_FINAL']:
                    raise ValueError('accepted final reference changed')
                reference = read(final)
                if cases.digest(manifest) != reference['suite_sha256']:
                    raise ValueError('P2 nominal suite differs from accepted P1 scope')
                grades = compare(manifest, rows, reference['dagger'], {}, True)
                return {k: dict(passed=all(g['passed'] for g in checks), checks=checks)
                        for k, checks in grades.items()}

            original_groups = cases.groups
            atomic_json(status, dict(phase='P2', accepted_round=n, output=str(output)))
            with lock(output/'train.lock'), patch.object(cases, 'groups', lambda course: limited(original_groups(course))), patch.object(p2_eval, '_formal_nominal', final_reference):
                passed = train(checkpoint, output, context, num_envs=config['num_envs'])
            atomic_json(status, dict(phase='P2_finished', accepted_round=n, passed=passed))
            return
    atomic_json(status, dict(phase='P1_budget_exhausted', round=250))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--approved-run-sha256', required=True, help='Approved 20-step curriculum manifest')
    args = parser.parse_args()
    run = args.run.resolve()
    if sha256(run/'manifest.json') != args.approved_run_sha256:
        parser.error('approval does not match the selected run')
    with lock(run/'sequence.lock'):
        try:
            run_sequence(run)
        except Exception as exc:
            atomic_json(run/'sequence_status.json', dict(phase='error', error=repr(exc)))
            raise
