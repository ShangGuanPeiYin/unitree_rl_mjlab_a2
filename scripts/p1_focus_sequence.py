"""Supervise a focused P1 run, grade frozen <=20-step routes, then hand off to P2."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

from src.tasks.velocity.v10 import cases, p2_eval, spec
from src.tasks.velocity.v10.checkpoint import atomic_json, sha256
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
        rows = {role: p2_eval._measure(model, manifest, None, 'nominal', 'cuda:0',
                                        100 if final else 20, run/'sequence_cache', None)
                for role, model in models.items()}
        dagger = groups(rows['dagger'])
        grades = compare(manifest, rows['candidate'], dagger, teacher_groups(profile, suite), final)
        passed = all(g['passed'] for checks in grades.values() for g in checks)
        report = run/'gates'/str(number)/(suite+'.json')
        atomic_json(report, dict(checkpoint_sha256=digest, passed=passed, groups=grades,
                                 suite_sha256=cases.digest(manifest), dagger=dagger if final else {},
                                 candidate=rows['candidate']))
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
            # P2's standard entry validates the original controller certificate and journal.
            from src.tasks.velocity.v10.p2_handoff import verify_accepted
            root = Path(config['base_checkpoint']).parents[2]
            atomic_json(status, dict(phase='awaiting_formal_certificate', round=n,
                                     candidate=str(checkpoint), report=str(final)))
            while True:
                controller = read(root/'controller_state.json')
                accepted = controller.get('accepted_ppo')
                if controller.get('status') == 'complete' and accepted and sha256(accepted) == sha256(checkpoint):
                    verify_accepted(Path(accepted))
                    break
                time.sleep(60)
            output = run.parent/(run.name+'_p2')
            atomic_json(status, dict(phase='P2', accepted_round=n, output=str(output)))
            subprocess.run([sys.executable, '-u', '-m', 'src.tasks.velocity.v10.p2_train',
                            '--checkpoint', accepted, '--output-dir', str(output)], check=True)
            atomic_json(status, dict(phase='P2_finished', accepted_round=n))
            return
    atomic_json(status, dict(phase='P1_budget_exhausted', round=250))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    run = parser.parse_args().run.resolve()
    with lock(run/'sequence.lock'):
        try:
            run_sequence(run)
        except Exception as exc:
            atomic_json(run/'sequence_status.json', dict(phase='error', error=repr(exc)))
            raise
