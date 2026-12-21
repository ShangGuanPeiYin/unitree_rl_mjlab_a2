"""Independent flat-ground gait measurements from the existing STOP approach."""
import numpy as np
from .cases import DT


FOOT_RADIUS_M = .032
WINDOW = range(100, 500)  # 2 s warmup, then 8 s before braking


def gait_case(case):
    return (case['task'] == 'STOP' and case['terrain']['kind'] == 'flat'
            and case['command'][0] in (-.5, -.3, .3, .6))


def pair_gaps(peaks):
    return np.abs(np.asarray(peaks)[::2] - np.asarray(peaks)[1::2])


def uneven_pair(peaks):
    return pair_gaps(peaks).max() > .04


def measure_gait(z, feet_z, tangent, support, qdot, rewards):
    """One complete window, feet ordered FL / FR / RL / RR. Heights are in metres."""
    if len(z) != len(WINDOW):
        return dict(passed=False, frames=len(z), reasons=['incomplete_walk'])
    if not all(np.isfinite(x).all() for x in (z, feet_z, tangent, support, qdot, *rewards.values())):
        raise ValueError('non-finite gait measurement')
    gap = np.maximum(0., feet_z - FOOT_RADIUS_M)
    span = float(np.ptp(np.percentile(z, [5, 95])))
    peaks = gap.max(axis=0)
    low_fast = ((gap < .005) & (tangent > .4)).mean(axis=0)
    reasons = []
    # Full credit through 3 cm. Charge only the fraction of the 1 cm
    # transition band used, so sub-millimetre jitter cannot flip a whole group.
    quality = float(np.clip((.04-span)/.01,0.,1.))
    if span >= .04-1e-7:
        reasons.append('body_bounce')
    legacy_uneven = peaks.min() < .01 and peaks.max() > .06
    legacy_quality = 0. if reasons or legacy_uneven or low_fast.max() > .30 else quality
    if legacy_uneven or uneven_pair(peaks):
        reasons.append('uneven_swing')
    if low_fast.max() > .30:
        reasons.append('low_fast_swing')
    return dict(passed=not reasons, quality=0. if reasons else quality, frames=len(z), reasons=reasons,
                body_p95_p05_m=span, foot_peak_m=peaks.tolist(), pair_gap_m=pair_gaps(peaks).tolist(),
                legacy_quality=legacy_quality,
                low_fast_fraction=low_fast.tolist(), support_fraction=support.mean(axis=0).tolist(),
                qdot_rms_rad_s=float(np.sqrt(np.mean(qdot**2))),
                reward_per_s={k:float(np.mean(v)/DT) for k,v in rewards.items()})


class GaitBatch:
    """Only the audited flat approaches retain a window. Store summaries in the case cache."""
    def __init__(self, cases):
        self.samples = {i: [] for i, case in enumerate(cases) if gait_case(case)}

    def update(self, step, frames, info, done):
        if not self.samples or step not in WINDOW:
            return
        import torch
        terms = info['reward_terms']['weighted']
        self.keys = tuple(terms)
        values = torch.cat((info['qdot'], torch.stack(list(terms.values()), dim=1)), dim=1).detach().cpu().numpy()
        for i, rows in self.samples.items():
            f = frames[i]
            if not done[i] and f['phase'] == 'WALK':
                rows.append((f['position'][2], f['foot_position_local'][:, 2].copy(),
                             f['foot_tangent_speed'].copy(), f['safe_support'].copy(), values[i].copy()))

    def attach(self, i, record):
        if i not in self.samples:
            return
        rows = self.samples.pop(i)
        if not rows:
            record['gait'] = dict(passed=False, frames=0, reasons=['incomplete_walk'])
            return
        z, feet, tangent, support, values = map(np.asarray, zip(*rows))
        record['gait'] = measure_gait(z, feet, tangent, support, values[:, :12],
                                      dict(zip(self.keys, values[:, 12:].T)))
