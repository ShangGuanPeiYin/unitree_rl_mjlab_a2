"""Run the bounded, single-GPU unified descent study from the repository root."""
import argparse
import json
import os
import re
import signal
from pathlib import Path
import subprocess
import sys
import time

from scripts.descent_screening import (
    COUNT, HOLDOUT_SEED, PROBE_EVERY, PROBE_SEED, SCREEN_ROUNDS, SEEDS, STAGE_LIMIT,
    challenger, compare, confirmed, pitch_base, probe, qualification, rank, screen_probes,
)


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--warm-start', type=Path, required=True)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--memory-fraction', required=True, type=float)
    args = parser.parse_args(argv)
    if args.output.exists() or not args.source.is_file() or not args.warm_start.is_file():
        parser.error('use fresh output and existing verified checkpoints')
    if not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}', args.gpu_uuid) or not 0 < args.memory_fraction <= .90:
        parser.error('invalid GPU identity or memory fraction')
    return args


def run_child(args, name, profile, seed, *, resume=None, budget=SCREEN_ROUNDS):
    """One process per run. The child owns the physical lock, CUDA and memory checks."""
    root = args.output
    folder = root/name
    command = [sys.executable, '-u', '-m', 'scripts.train_joint', str(folder),
               '--source', str(args.source), '--reward-profile', profile, '--seed', str(seed),
               '--stage-budget', str(budget), '--worlds', '1400', '--steps', '24',
               '--probe-every', str(PROBE_EVERY), '--gpu-uuid', args.gpu_uuid,
               '--memory-fraction', str(args.memory_fraction)]
    if resume is None:
        command += ['--warm-start', str(args.warm_start), '--screen']
    else:
        command += ['--resume', str(resume), '--high-stage-budget', str(STAGE_LIMIT)]
    start = time.time()
    print(f'{name} starting {command}', flush=True)
    with (root/f'{name}.log').open('x') as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        info = dict(name=name, pid=child.pid, profile=profile, seed=seed, start=start, command=command)
        try:
            write_json(root/'current.json', info)
            code = child.wait()
        except BaseException:
            if child.poll() is None:
                child.terminate()
            code = child.wait()
            if not code:
                code = 1
    (root/f'{name}.exit').write_text(f'{code}\n')
    counts = [0, 0]
    result = None
    metrics = folder/'metrics.jsonl'
    if metrics.is_file():
        with metrics.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    if row['phase'] == 'ppo':
                        stage = row['stage']
                        if stage not in (0, 1):
                            raise ValueError('invalid training stage')
                        counts[stage] += 1
                        if row['profile'] != profile or row['steps'] != 1400*24:
                            raise ValueError('training configuration changed')
                    elif row['phase'] == 'done':
                        result = row['result']
                except (ValueError, TypeError, KeyError) as exc:
                    info['metrics_error'] = str(exc)
    if code or result is None or 'metrics_error' in info:
        result = 'interrupted'
    info.update(exit=code, result=result, seconds=time.time()-start, rounds=counts)
    write_json(root/'current.json', info)
    with (root/'runs.jsonl').open('a') as stream:
        print(json.dumps(info), file=stream)
    return counts, result


TRAINING_PATHS = (
    'src', 'scripts/__init__.py', 'scripts/train_joint.py', 'scripts/train_unified.py',
    'scripts/train_stairs.py', 'scripts/train_descent_study.py', 'scripts/descent_screening.py',
    'scripts/evaluate_stairs.py',
)


def current_commit():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()


def verify_commit(start, actual):
    if actual != start:
        if not re.fullmatch('[0-9a-f]{40}', actual):
            raise ValueError('invalid run revision')
        subprocess.run(['git', 'diff', '--quiet', start, actual, '--', *TRAINING_PATHS], check=True)


def verify_tree(commit):
    """Permit unrelated commits. Check both the committed tree and local overrides."""
    head = current_commit()
    verify_commit(commit, head)
    subprocess.run(['git', 'diff', '--quiet', head, '--', *TRAINING_PATHS], check=True)
    extra = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard',
                                     '--', *TRAINING_PATHS], text=True)
    if extra:
        raise RuntimeError(f'untracked training inputs: {extra}')
    return head


class Study:
    def __init__(self, args):
        self.args = args
        self.root = args.output
        self.commit = current_commit()
        self.used = [0, 0]
        self.records = {}
        self.baseline_start = None

    def persist(self, status, **fields):
        data = dict(status=status, commit=self.commit, current_commit=current_commit(),
                    rounds=self.used, groups=self.records,
                    pid=os.getpid(), eval_seed=PROBE_SEED, holdout_seed=HOLDOUT_SEED, **fields)
        write_json(self.root/'study.json', data)
        print(f'{status} rounds={self.used} {fields}', flush=True)

    def launch(self, name, profile, seed, **kwargs):
        start = verify_tree(self.commit)
        self.persist('running', active=name)
        counts, result = run_child(self.args, name, profile, seed, **kwargs)
        self.used = [x+y for x, y in zip(self.used, counts)]
        self.records[name] = dict(profile=profile, seed=seed, result=result, rounds=counts,
                                  start_commit=start, end_commit=current_commit())
        if result == 'interrupted':
            raise RuntimeError(f'{name} failed, inspect {name}.log')
        verify_tree(self.commit)
        if max(self.used) > STAGE_LIMIT:
            raise RuntimeError('course budget exceeded')
        if not kwargs.get('resume') and (
                counts[1] or counts[0] > SCREEN_ROUNDS
                or result not in ('screen_complete', 'stopped_old_skill_regression')
                or (result == 'screen_complete' and counts[0] != SCREEN_ROUNDS)):
            raise RuntimeError(f'invalid screening budget or outcome: {counts}, {result}')
        return result

    def screen(self, profile, seed):
        name = f'{seed}_{profile}'
        outcome = self.launch(name, profile, seed)
        folder = self.root/name
        manifest = json.loads((folder/'manifest.json').read_text())
        row = probe(folder, 0)
        config = manifest['args']
        if (not row or config['smoke'] or not config['screen'] or config['reward_profile'] != profile
                or config['seed'] != seed or row['policy_sha256'] != manifest['initial_actor']):
            raise RuntimeError('unexpected screening configuration')
        identity = (manifest['anchor_sha256'], manifest['source_sha'],
                    row['policy_sha256'], row['initial_sha256'])
        if self.baseline_start is None:
            self.baseline_start = identity
        verify_commit(self.commit, manifest['commit'])
        self.records[name]['training_commit'] = manifest['commit']
        if identity != self.baseline_start:
            raise RuntimeError('unmatched zero-step comparison')
        rows = screen_probes(folder) if outcome == 'screen_complete' else None
        if rows and any(probe['initial_sha256'] != identity[-1] for probe in rows):
            raise RuntimeError('unmatched probe starts')
        self.records[name]['rank'] = rank(rows) if rows else None
        if outcome == 'screen_complete':
            self.records[name]['qualified'] = qualification(folder, identity[-1])
        self.persist('screened', last=name)
        return rows

    def best_qualified(self):
        qualified = [key for key, record in self.records.items() if record.get('qualified')]
        return max(qualified, key=lambda k: self.records[k]['qualified'], default=None)

    def run(self):
        first = SEEDS[0]
        groups = {p: self.screen(p, first) for p in 'ABCD'}
        base = pitch_base(groups)
        if base:
            groups[base+'+pitch'] = self.screen(base+'+pitch', first)
        reports = {k: compare(groups['A'], v) for k, v in groups.items() if k != 'A'}
        write_json(self.root/'screen_comparison.json', reports)

        # A full 20-step qualification outranks every partial progress surrogate.
        pick = self.best_qualified()
        if pick:
            return self.continue_training(pick, qualified=True)
        winner = challenger(groups)
        if not winner:
            return self.persist('stop_no_improvement')
        checks = {first: reports[winner]}
        write_json(self.root/'confirmation.json', checks)
        for seed in SEEDS[1:]:
            default = self.screen('A', seed)
            pick = self.best_qualified()
            if pick:
                return self.continue_training(pick, qualified=True)
            candidate = self.screen(winner, seed)
            checks[seed] = compare(default, candidate)
            write_json(self.root/'confirmation.json', checks)
            pick = self.best_qualified()
            if pick:
                return self.continue_training(pick, qualified=True)
        endpoints = confirmed(checks)
        if not endpoints:
            return self.persist('stop_not_repeated', challenger=winner)
        # Never resume a failed arm when the two later seeds won.
        seed = next(s for s in SEEDS if endpoints[0] in checks[s]['improved'])
        return self.continue_training(f'{seed}_{winner}', qualified=False)

    def continue_training(self, pick, qualified):
        record = self.records[pick]
        resume = self.root/pick/('qualified_0.pt' if qualified else 'resume.pt')
        # Child counts iterations from its resumed state. Other arms stay billed.
        budget = STAGE_LIMIT-self.used[0]+record['rounds'][0]
        result = self.launch('joint', record['profile'], record['seed'], resume=resume, budget=budget)
        if result != 'both_stages_passed':
            return self.persist(result, selected=pick)
        verify_tree(self.commit)
        self.persist('holdout', selected=pick)
        passed = holdout(self.args)
        self.persist('holdout_passed' if passed else 'holdout_failed', selected=pick)


def holdout_passed(retained, student_rows, descents, fingerprint):
    if any(r['policy_sha256'] != fingerprint or r['seed'] != HOLDOUT_SEED or r['count'] != COUNT
           for r in (*student_rows.values(), *descents.values())):
        raise ValueError('mixed student weights or seeds in holdout')
    if set(descents) != {'down15', 'down20'}:
        raise ValueError('missing descent holdout task')
    return retained and all(row['accepted'] >= 116 for row in descents.values())


def holdout(args):
    """One final evaluation with fresh paired teachers, never fed back into selection."""
    from scripts.train_unified import TASKS, device_for

    folder = args.output/'joint'
    qualified = json.loads((folder/'qualified_1.json').read_text())
    path = folder/qualified['checkpoint']
    out = args.output/'holdout'
    out.mkdir()
    with device_for(args) as (device, gpu):
        import torch

        from src.tasks.unified.distill import AscentTeacher
        from src.tasks.unified.evaluate import evaluate, retention
        from src.tasks.unified.model import Student, load_teachers
        from src.tasks.velocity.v10.checkpoint import sha256, state_fingerprint

        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        source = torch.load(args.source, map_location='cpu', weights_only=True)
        if (ckpt['smoke'] or ckpt['stage'] != 1 or HOLDOUT_SEED in source['seeds']
                or HOLDOUT_SEED == ckpt['manifest']['eval_seed']
                or qualified['accepted'] < 116 or qualified['count'] != COUNT
                or ckpt['manifest']['anchor_sha256'] != sha256(args.source)
                or qualified['sha256'] != sha256(path)):
            raise ValueError('holdout requires the qualified frozen student and matching teachers')
        policy = Student()
        policy.load_state_dict(ckpt['student'], strict=True)
        policy.to(device).eval()
        teachers = load_teachers(device)
        teacher_rows, student_rows, descents = {}, {}, {}
        for task in TASKS:
            teacher = teachers['omni'] if task == 'flat' else AscentTeacher(teachers, source['chosen'][task])
            teacher_rows.update(evaluate(task, teacher, student=False, count=COUNT, seed=HOLDOUT_SEED,
                                         device=device, output=out/'teacher'/task))
        for task in (*TASKS, 'down15', 'down20'):
            rows = evaluate(task, policy, student=True, count=COUNT, seed=HOLDOUT_SEED,
                            device=device, output=out/'student'/task)
            (student_rows if task in TASKS else descents).update(rows)
        report = retention(teacher_rows, student_rows, COUNT)
        fingerprint = state_fingerprint(ckpt['student'])
        passed = holdout_passed(report['eligible'], student_rows, descents, fingerprint)
        report.update(checkpoint=str(path), sha256=sha256(path), baseline=teacher_rows,
                      student=student_rows, descents=descents, passed=passed, admission=gpu)
        write_json(out/'retention.json', report)
        return passed


def main():
    args = parse()
    # Forward termination to the current trainer before reporting final spent rounds.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    args.output.mkdir(parents=True)
    study = Study(args)
    try:
        study.run()
    except BaseException as exc:
        study.persist('interrupted', error=str(exc))
        raise


if __name__ == '__main__':
    main()
