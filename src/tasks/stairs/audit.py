"""Offline, reward-independent acceptance of one uninterrupted 50 Hz episode."""
from dataclasses import dataclass
import json
import numpy as np


@dataclass(frozen=True)
class Route:
    direction: int = -1
    levels: int = 20
    rise: float = .20
    speed: float = .25

    def __post_init__(self):
        if self.direction not in (-1, 1) or self.levels not in (5, 10, 15, 20):
            raise ValueError("unsupported route")
        if not .04 <= self.rise <= .20 or not .20 <= self.speed <= .30:
            raise ValueError("invalid rise or speed")

    @property
    def length(self):
        return self.levels * .20

    @property
    def deadline(self):
        return int(50 * (10 + 1.6 * (6 / .35 + self.length / self.speed)))


# The existing ascent contract is unchanged. Count events once per descent episode.
DESCENT_DIAGNOSTICS = frozenset({
    'slide', 'nonfoot', 'support_loss', 'under_supported', 'passive_transfer',
})


def sustained(mask, ticks):
    return len(mask) >= ticks and bool(np.convolve(mask.astype(int), np.ones(ticks), 'valid').max() >= ticks)


def evaluate(route, trace, *, legacy_speed=None):
    """Rows: xyz, rpy, world v, 4 foot xyz, 4 upward loads, peak link N,
    peak foot N, body omega, physical failure. All positions are tile-local. Thresholds are provisional.
    """
    a = np.asarray(trace, dtype=float)
    if a.ndim != 2 or a.shape[1] != 31 or not len(a) or not np.isfinite(a).all():
        raise ValueError("expected finite [time,31] trajectory")
    s, n, end = route.direction, route.levels, route.length
    pos, feet = a[:, :3], a[:, 9:21].reshape(-1, 4, 3)
    x, y, z = pos.T
    fx, fy, fz = feet.transpose(2, 0, 1)
    vx = s * a[:, 6]
    stair = (x >= 0) & (x <= end)
    post = s * (x - (end if s > 0 else 0))
    progress = post + end
    level = np.clip(np.floor((fx+1e-7)/.2)+1, 0, n).astype(int)
    loaded = (a[:, 21:25] >= 15) & (abs(fz - .032 - route.rise * level) <= .012)
    failures, diagnostics = set(), set()

    def record(test, reason):
        if test:
            if s < 0 and reason in DESCENT_DIAGNOSTICS:
                diagnostics.add(reason)
            else:
                failures.add(reason)

    record(legacy_speed is not None, 'legacy_incomplete_sensors')
    record(a[:, 30].any(), 'physical_failure')
    record((np.abs(np.diff(feet, axis=0)) > .15).any(), 'foot_discontinuity')
    record((abs(np.diff(x)-.02*a[1:, 6]) > .012).any(), 'inconsistent_motion')
    record(len(a) > route.deadline, 'timeout')
    record(progress[0] > -2.97, 'short_approach')
    record(post[-1] < 3, 'short_exit')
    record((abs(y) > .30).any() or (abs(fy) >= .40).any(), 'edge')
    record((abs(a[:, 5]) > .45).any(), 'heading')
    record((abs(a[:, 3]) > .65).any() or (abs(a[:, 4]) > 1.22).any(), 'attitude')
    record((a[:, 25] >= 30).any(), 'nonfoot')
    record((a[:, 26] >= 1800).any(), 'impact')
    record((abs(a[:, 27:30]) > 6).any(), 'angular_speed')
    record((abs(a[:, 8]) > 1.2).any(), 'vertical_speed')
    record((np.abs(np.diff(pos, axis=0)) > .06).any(), 'discontinuity')
    record(sustained(vx < .04, 75), 'stall')
    record(sustained(vx < -.08, 10), 'reversal')
    record(sustained(loaded.sum(1) < 2, 9), 'support_loss')
    if stair.any():
        record((loaded[stair].sum(1) < 2).mean() > .20, 'under_supported')
        record(vx[stair].mean() > (legacy_speed or route.speed) + .10, 'overspeed')
    else:
        record(True, 'missing_stairs')
    if len(x) > 10:
        record(((progress[10:]-progress[:-10]) > .15).any(), 'surge')
        record((abs(z[10:]-z[:-10]) > .18).any(), 'drop')
    final = post >= .5
    record(not final.any() or np.sqrt(np.mean((vx[final]-.35)**2)) > .15
           or vx[-1] < .10 or not (s * (fx[-1] - (end if s > 0 else 0)) > 0).all(), 'exit_gait')
    record((fz < -.01 + level * route.rise).any(), 'penetration')
    # Require genuine load (three samples), not a single toe brush. Each
    # intermediate tread must carry both a fore and a hind foot in sequence.
    coverage = []
    for pair in ((0, 1), (2, 3)):
        seen = np.full(n+1, len(a), dtype=int)
        for j in pair:
            contact = loaded[:, j]
            segment = np.flatnonzero(np.diff(np.r_[False, contact, False])).reshape(-1, 2)
            displacement = np.linalg.norm(np.diff(feet[:, j, :2], axis=0), axis=1)
            bearing = contact[:-1] & contact[1:]
            for phase in (progress < 0, stair, final):
                selected = bearing & phase[:-1]
                record(selected.any() and displacement[selected].mean()*50 > .12, 'slide')
            # A half-second window prevents a long stable stance hiding a slide.
            if len(bearing) >= 25:
                slide = np.convolve(displacement*bearing, np.ones(25), 'valid')
                record(slide.max() > .06, 'slide')
            # Flat motion must include repeated swing followed by stable loading.
            for phase in (progress < -.5, final):
                height = route.rise * level[:, j]
                air = phase & (a[:, 21+j] < 5) & (fz[:, j] > height+.042)
                swing = np.flatnonzero(np.diff(np.r_[False, air, False])).reshape(-1, 2)
                strides = sum(stop-start >= 3 and sustained(contact[stop:stop+15], 3)
                              for start, stop in swing)
                record(strides < 2, 'flat_stride')
            last = previous_stop = None
            for start, stop in segment:
                if stop-start < 3:
                    continue
                k = level[start, j]
                foot = feet[start:stop, j]
                if (level[start:stop, j] != k).any() or np.linalg.norm(
                        foot[:, :2]-foot[0, :2], axis=1).max() > .045:
                    record(True, 'slide')
                if last is not None and s*(k-last) not in (0, 1):
                    record(True, 'skip_or_backstep')
                if last is not None and k != last:
                    air = slice(previous_stop, start)
                    clearance = fz[air, j] - .032 - last*route.rise
                    record(not sustained((a[air, 21+j] < 5) & (clearance > .008), 2),
                           'passive_transfer')
                last, previous_stop = k, stop
                seen[k] = min(seen[k], start)
            record(last != (n if s > 0 else 0), 'incomplete_foot')
        coverage.append(int((seen < len(a)).sum()))
        record((seen == len(a)).any() or (np.diff(seen[::s]) <= 0).any(), 'missing_transfer')
    return dict(passed=not failures, failures=sorted(failures), diagnostics=sorted(diagnostics),
                frames=len(a),
                coverage=coverage, exit_m=float(post[-1]), peak_vz=float(abs(a[:, 8]).max()))


def archive498(path):
    """Legacy geometry. Vertical force is a proxy, never certify a legacy pass."""
    i = 498
    count = int(json.loads((path/'report.json').read_text())[str(i)]['duration'])
    origin = np.load(path/'initial.npz')['origins'][i]
    q = np.load(path/'frames.npy', mmap_mode='r')[:count, i]
    w, x, y, z = q[:, 3:7].T
    rpy = np.stack((np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
                    np.arcsin((2*(w*y-z*x)).clip(-1, 1)),
                    np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))), 1)
    with np.load(path/'audit.npz') as b:
        trace = np.column_stack((q[:, :3]-origin, rpy, b['vel'][:count, i],
                                 (b['tips'][:count, i]-origin).reshape(count, 12),
                                 b['loads'][:count, i], np.zeros((count, 6))))
    return evaluate(Route(-1, 10, .20, .30), trace, legacy_speed=abs(float(np.load(path/"initial.npz")["cmd"][i, 0])))
