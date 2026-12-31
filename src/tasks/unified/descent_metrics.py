"""Independent descent diagnostics from 50 Hz first-episode frames only."""
import numpy as np

_FEET = ('FL', 'FR', 'RL', 'RR')
_HZ = 50


def _front_steps(route, foot, load, levels, start, stop):
    """Measure genuine new upper-platform support distance, ignoring stance slide.

    The latest stable stance before the first rear touchdown initializes the
    reference. A short touch breaks an old swing. Only the actual net gain is
    measured here. The training reward caps individual strides at 10 cm.
    """
    top = levels[:stop] == route.levels
    spans = np.flatnonzero(np.diff(np.r_[False, top, False])).reshape(-1, 2)
    edge = route.length - .20
    lift = (load < 5) & (foot[:, 2]-.032 > route.levels*route.rise+.008)
    best = takeoff = None
    distance = 0.
    for a, b in spans:
        xy = foot[a:b, :2]
        if b-a < 3 or (np.linalg.norm(xy[:3]-xy[0], axis=1) > .045).any():
            takeoff = None
            continue
        x = xy[:3, 0].mean()
        if a+2 < start or best is None:
            best = x
        else:
            # Use the smaller advance from the last supported location and
            # from the furthest stable position. Neither can be replayed.
            if takeoff is not None and min(x, xy[0, 0], xy[2, 0]) >= edge+.04:
                air = lift[takeoff+1:a]
                gain = min(best-x, foot[takeoff, 0]-xy[0, 0], best-edge)
                if gain >= .03 and (air[1:] & air[:-1]).any():
                    distance += gain
            best = min(best, x)
        takeoff = b-1 if (np.linalg.norm(xy-xy[0], axis=1) <= .045).all() else None
    return float(distance)


def descent_progress(route, trace):
    """Count consecutive levels and per-foot confirmation times, never base displacement."""
    n = len(trace)
    feet = trace[:, 9:21].reshape(-1, 4, 3).astype(float)
    level = np.clip(np.floor((feet[..., 0]+1e-7)/.20)+1, 0, route.levels)
    load = trace[:, 21:25]
    loaded = (load >= 15) & (abs(feet[..., 2]-.032-route.rise*level) <= .012)
    k = np.where(loaded, level, -1).astype(int)
    stable = (k[2:] >= 0) & (k[2:] == k[1:-1]) & (k[2:] == k[:-2])
    # First confirmation frame, zero based. n denotes a missing landing.
    first = np.full((route.levels+1, 4), n)
    ticks, legs = np.nonzero(stable)
    np.minimum.at(first, (k[ticks+2, legs], legs), ticks+2)
    counts = []
    for pair in (slice(0, 2), slice(2, 4)):
        ordered = first[::-1, pair].min(1)
        counts.append(int(np.cumprod((np.diff(ordered) > 0) & (ordered[1:] < n)).sum()))

    landing = first[route.levels-1]
    lead, follow = sorted(map(int, landing[2:]))
    out = dict(front=counts[0], rear=counts[1], common=min(counts),
               edge_progress_m=float(route.length-.20-trace[:, 0].min()),
               first_low_s={leg: (int(t)+1)/_HZ if t < n else None
                            for leg, t in zip(_FEET, landing)},
               rear_gap_s=None, after_follow_s=None, timely=False,
               first_pitch_peak_deg=None, first_yaw_peak_deg=None,
               front_step_m=None, front_step_by_foot_m=None)
    if lead == n:
        return out

    if follow < n:
        out.update(rear_gap_s=(follow-lead)/_HZ, after_follow_s=(n-1-follow)/_HZ)
        # Include both confirmations and 20 more complete control periods.
        # These are the offline auditor's attitude and heading limits.
        end = follow+20
        if follow-lead <= 80 and end < n:
            window = trace[lead:end+1]
            out['timely'] = bool(not window[:, 30].any() and
                                 (np.abs(window[:, 3:6]) <= [.65, 1.22, .45]).all())

    # Compare the same motion phase, through the first front landing or failure.
    phase = trace[lead:max(lead, int(landing[:2].min()))+1]
    out['first_pitch_peak_deg'] = float(np.degrees(max(0., phase[:, 4].max())))
    out['first_yaw_peak_deg'] = float(np.degrees(np.abs(phase[:, 5]).max()))
    steps = {}
    for i in range(2):
        below = first[:-1, i].min()
        stop = min(below, n-int(bool(trace[-1, 30])))
        steps[_FEET[i]] = _front_steps(route, feet[:, i], load[:, i], k[:, i], lead, stop)
    out.update(front_step_by_foot_m=steps, front_step_m=sum(steps.values()))
    return out


def descent_summary(cases):
    """Aggregate only first episodes. Null medians and rates denote empty populations."""
    progress = [x['progress'] for x in cases]
    timely = [p['timely'] for p in progress]
    first = [p['common'] >= 1 for p in progress]
    out = dict(common_mean=float(np.mean([p['common'] for p in progress])),
               front_first=sum(p['front'] > 0 for p in progress),
               rear_first=sum(p['rear'] > 0 for p in progress),
               both_rear=sum(p['rear_gap_s'] is not None for p in progress),
               first_low={leg: sum(p['first_low_s'][leg] is not None for p in progress)
                          for leg in _FEET},
               timely=sum(timely), timely_success=timely, common_1_success=first,
               no_step_timeout=sum(not c['reached'] and 'physical_failure' not in c['failures']
                                   and not c['progress']['rear'] for c in cases))
    # Interleaved gait events need not be nested. Intersect the flags rather
    # than dividing marginal totals, and preserve a missing denominator.
    rear = [p for p in progress if p['rear']]
    common = [p for p in progress if p['common']]
    out['conditional'] = dict(
        timely_given_rear=sum(p['timely'] for p in rear)/len(rear) if rear else None,
        front_given_rear=sum(p['front'] > 0 for p in rear)/len(rear) if rear else None,
        common_3_given_1=sum(p['common'] >= 3 for p in common)/len(common) if common else None)
    for depth in (1, 3, 5, 10, 20):
        out[f'common_{depth}'] = sum(p['common'] >= depth for p in progress)
    for key in ('rear_gap_s', 'after_follow_s', 'first_pitch_peak_deg',
                'first_yaw_peak_deg', 'front_step_m'):
        values = [p[key] for p in progress if p[key] is not None]
        out[key+'_median'] = float(np.median(values)) if values else None
    return out
