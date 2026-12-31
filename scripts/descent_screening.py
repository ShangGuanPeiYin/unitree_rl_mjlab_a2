"""Compare paired, first-episode probes. No policy updates or training counters."""
import hashlib
import json

import numpy as np

SEEDS = (1042, 2042, 3042)
PROBE_SEED = 96187
HOLDOUT_SEED = 196187
PROBE_EVERY = 100
SCREEN_ROUNDS = 300
STAGE_LIMIT = 5000
COUNT = 128
RANK = ('accepted', 'common_3', 'common_1', 'front_first', 'timely')
PAIRED = ('accepted', 'common_1', 'timely')
TARGETS = ('common_1', 'timely')


OLD_SKILLS = {'forward', 'reverse', 'strafe', 'diagonal', 'spin', 'turn', 'stop', 'up15', 'up20'}


def probe(folder, end):
    """Validate a single probe, independently of any checkpoint pointer."""
    path = folder / f'probe_s0_{end:05d}' / 'retention.json'
    if not path.is_file():
        return None
    report = json.loads(path.read_text())
    if report['eligible'] is not True:
        return None
    row = report['descents']['down15']
    old = report['student']
    if (set(old) != OLD_SKILLS or report['reasons']
            or any(v['policy_sha256'] != row['policy_sha256'] or v['count'] != COUNT
                   or v['seed'] != PROBE_SEED or v['student'] is not True
                   for v in (*old.values(), row))
            or row['physical'] + row['timeout'] + row['passed'] != COUNT
            or row['no_step_timeout'] > row['timeout']
            or any(type(row[k]) is not int or not 0 <= row[k] <= COUNT for k in
                   (*RANK, 'physical', 'timeout', 'passed', 'common_5', 'common_10',
                    'common_20', 'no_step_timeout'))):
        raise ValueError(f'inconsistent student probe: {path}')
    for metric in PAIRED:
        flags = row[metric+'_success']
        if (len(flags) != COUNT or any(type(x) is not bool for x in flags)
                or sum(flags) != row[metric]):
            raise ValueError(f'bad paired results: {path} {metric}')
    return row


def screen_probes(folder, end=SCREEN_ROUNDS):
    """Missing or rolled-back probes must never win by default."""
    rows = [probe(folder, i) for i in (end-PROBE_EVERY, end)]
    if any(r is None for r in rows):
        return None
    if rows[0]['initial_sha256'] != rows[1]['initial_sha256']:
        raise ValueError('inconsistent starting states within a screening group')
    return rows


def qualification(folder, start):
    """Only a verified boundary can skip low-stage training, even if a later probe regressed."""
    path = folder/'qualified_0.json'
    if not path.exists():
        return None
    evidence = json.loads(path.read_text())
    end = evidence['iteration']
    if end not in range(2*PROBE_EVERY, SCREEN_ROUNDS+1, PROBE_EVERY):
        raise ValueError('invalid promotion iteration')
    rows = screen_probes(folder, end)
    boundary = folder/'qualified_0.pt'
    checkpoint = folder/f's0_{end:05d}.pt'
    if (not rows or rows[0]['initial_sha256'] != start or rank(rows)[0] < 116
            or evidence['stage'] != 0 or evidence['accepted'] != rows[-1]['accepted']
            or evidence['checkpoint'] != checkpoint.name
            or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != evidence['sha256']
            or evidence['boundary'] != boundary.name
            or hashlib.sha256(boundary.read_bytes()).hexdigest() != evidence['boundary_sha256']):
        raise ValueError(f'unverified stage qualification: {path}')
    return rank(rows)


def rank(rows):
    return tuple(min(row[key] for row in rows) for key in RANK)


def paired(reference, candidate, metric):
    """Bootstrapped percentage-point difference. Resample paired starts, never time steps."""
    if reference['initial_sha256'] != candidate['initial_sha256']:
        raise ValueError('different starting states in comparison')
    x = np.asarray(candidate[metric+'_success'], dtype=int)
    y = np.asarray(reference[metric+'_success'], dtype=int)
    diff = x-y
    rng = np.random.default_rng(PROBE_SEED)
    samples = rng.choice(diff, (2000, len(diff))).mean(axis=1)*100
    return dict(gained=int((diff > 0).sum()), lost=int((diff < 0).sum()),
                delta=int(diff.sum()), ci95_pp=np.percentile(samples, [2.5, 97.5]).tolist())


def compare(reference, candidate):
    if not reference or not candidate:
        return dict(improved=[], valid=False)
    if len(reference) != 2 or len(candidate) != 2:
        raise ValueError('expected the final two matched probes')
    improved = set(TARGETS)
    probes = []
    for a, b in zip(reference, candidate):
        effects = {key: paired(a, b, key) for key in PAIRED}
        # Reject apparent improvements from standing still, or falling after the first step.
        if (any(b[k] < a[k] for k in ('accepted', 'common_1', 'common_3', 'common_5',
                                      'common_10', 'common_20'))
                or b['no_step_timeout'] > a['no_step_timeout']+6
                or b['physical'] > a['physical']+6
                or (b['physical'] == COUNT and not b['common_1'])):
            improved.clear()
        improved.intersection_update(k for k in TARGETS if b[k] >= 8 and effects[k]['delta'] >= 5)
        probes.append(effects)
    return dict(improved=sorted(improved), valid=True, probes=probes)


def pitch_base(groups):
    # On a complete tie with no meaningful progress we still test the combined design.
    valid = [key for key in ('D', 'C', 'B', 'A') if groups.get(key)]
    return max(valid, key=lambda key: rank(groups[key])) if valid else None


def challenger(groups):
    """Choose a diagnostic challenger, never a deployable snapshot."""
    if not groups.get('A'):
        return None
    options = [key for key, rows in groups.items()
               if key != 'A' and rows and any(rank(rows)) and rank(rows) > rank(groups['A'])]
    return max(options, key=lambda k: (bool(compare(groups['A'], groups[k])['improved']),
                                       rank(groups[k]))) if options else None


def confirmed(comparisons):
    """Use the same endpoint in at least two of three independent training seeds."""
    return [key for key in TARGETS if sum(key in comparisons[s]['improved'] for s in SEEDS) >= 2]
