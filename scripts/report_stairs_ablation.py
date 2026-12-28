"""Summarize matched first episodes saved by scripts.ablate_stairs."""
import json
from pathlib import Path
import sys

import numpy as np


def landing(a):
    """First stable hind contact below the top landing, relative to its first drop."""
    feet = a[:, 15:21].reshape(-1, 2, 3)
    level = np.clip(np.floor((feet[..., 0]+1e-7)/.2)+1, 0, 20)
    supported = ((a[:, 23:25] >= 15) & (level < 20)
                 & (abs(feet[..., 2]-.032-.15*level) <= .012))
    stable = (supported[:-2] & supported[1:-1] & supported[2:]
              & (level[:-2] == level[1:-1]) & (level[:-2] == level[2:]))
    where = np.argwhere(stable)
    if len(where):
        t, leg = where[0]
        return float(3.8-feet[t, leg, 0])
    return np.nan


def report(path):
    config = json.loads((path/'config.json').read_text())
    cases = json.loads((path/'cases.json').read_text())
    n = config['count']
    with np.load(path/'data.npz') as data:
        f, lengths, same = data['frames'], data['lengths'], data['same']
        assert np.isfinite(same).all() and np.isfinite(data['actions']).all()
    assert len(cases) == len(lengths) == n*5
    same = same.reshape(len(same), 5, n, 12)
    results = {}
    for g, name in enumerate(config['groups']):
        measurements = []
        group = cases[g*n:(g+1)*n]
        for i, case in enumerate(group):
            j = g*n+i
            a = f[:lengths[j], j]
            entry = np.flatnonzero(a[:, 0] <= 4)
            velocity = -a[max(0, entry[0]-25):entry[0], 6].mean() if entry.size else np.nan
            # Actor at t saw the post-step pose from t-1, before applying action t.
            x = np.r_[7., f[:lengths[i]-1, i, 0]]
            baseline = same[:len(x), 0, i]
            delta = same[:len(x), g, i]-baseline
            near = (x >= 3.8) & (x < 4.6)
            after = x < 3.8
            def rms(values):
                return float(np.sqrt(np.mean(values**2))) if values.size else np.nan
            measurements.append(dict(
                flat_rms=rms(delta[x > 5]), entry_rms=rms(delta[near]),
                entry_relative=rms(delta[near])/max(1e-8, rms(baseline[near])),
                beyond_rms=rms(delta[after]), velocity=float(velocity),
                landing_m=landing(a), advance_m=float(4-a[:, 0].min()),
                final_m=float(4-a[-1, 0]), seconds=len(a)/50))
        result = dict(passed=sum(c['passed'] for c in group),
                      physical=sum('physical_failure' in c['failures'] for c in group),
                      front=sum(c['coverage'][0] >= 2 for c in group),
                      hind=sum(c['coverage'][1] >= 2 for c in group),
                      reversal=sum('reversal' in c['failures'] for c in group))
        for key in measurements[0]:
            v = np.array([m[key] for m in measurements])
            ok = np.isfinite(v)
            result[key] = dict(count=int(ok.sum()), median=float(np.median(v[ok])) if ok.any() else None)
        if g == 0:
            reference = measurements
        for key in ('advance_m', 'velocity', 'landing_m'):
            v = np.array([m[key]-r[key] for m, r in zip(measurements, reference)])
            v = v[np.isfinite(v)]
            if len(v):
                boot = np.random.default_rng(42).choice(v, (5000, len(v))).mean(1)
                result[key]['paired_mean_delta'] = float(v.mean())
                result[key]['ci95'] = np.quantile(boot, [.025, .975]).tolist()
        results[name] = result
    return results


if __name__ == '__main__':
    print(json.dumps(report(Path(sys.argv[1])), indent=2, allow_nan=False))
