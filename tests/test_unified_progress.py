"""Known contacts and timing boundaries for held-out trajectory measurements."""
import json

import numpy as np
import pytest

from src.tasks.stairs.audit import Route
from src.tasks.unified.descent_metrics import descent_progress, descent_summary
from src.tasks.unified.evaluate import _stairs


STAIRS = Route(-1, 20, .15)


def trace_on_platform(n):
    a = np.zeros((n, 31))
    a[:, 0] = 4.
    a[:, 9:21:3] = (4.4, 4.4, 3.9, 3.9)
    a[:, 11:21:3] = 3.032
    a[:, 21:25] = 15
    return a


def land(a, foot, start, level=19):
    a[start:, 9+foot*3] = (level-.5)*.2
    a[start:, 11+foot*3] = .032+.15*level


@pytest.mark.parametrize('lead', [2, 3])
@pytest.mark.parametrize('gap,after,ok', [(0, 20, True), (80, 20, True), (81, 20, False),
                                        (80, 19, False), (15, 0, False)])
def test_timely_requires_stable_third_sample_and_full_future_window(lead, gap, after, ok):
    a = trace_on_platform(6+gap+after)
    land(a, lead, 3)
    land(a, 5-lead, 3+gap)
    p = descent_progress(STAIRS, a)
    assert p['timely'] is ok
    assert p['first_low_s']['RL' if lead == 2 else 'RR'] == .12
    assert p['first_low_s']['FL'] is None
    assert p['rear_gap_s'] == gap/50
    assert p['after_follow_s'] == after/50


@pytest.mark.parametrize('col,value', [(30, 1.), (3, -.66), (4, 1.23), (5, -.46)])
def test_timely_safety_uses_only_the_contact_and_followup_window(col, value):
    a = trace_on_platform(39)
    land(a, 2, 3)
    land(a, 3, 12)
    a[35, col] = value
    assert descent_progress(STAIRS, a)['timely']
    a[34, col] = value
    assert not descent_progress(STAIRS, a)['timely']
    a[34, col] = 0.
    a[10, col] = value
    assert not descent_progress(STAIRS, a)['timely']


def test_support_brush_and_heading_extremes():
    a = trace_on_platform(50)
    land(a, 3, 3)
    land(a, 2, 48)
    land(a, 0, 12)
    a[6, 4] = np.deg2rad(23.)
    a[11, 5] = np.deg2rad(-12.)
    a[18, 4:6] = 1.
    p = descent_progress(STAIRS, a)
    assert p['first_low_s']['RL'] is None and not p['timely']
    assert p['rear_gap_s'] is None and p['after_follow_s'] is None
    assert p['first_pitch_peak_deg'] == pytest.approx(23.)
    assert p['first_yaw_peak_deg'] == pytest.approx(12.)
    assert p['common'] == 1


def swing(a, tick, x, lift=.012):
    a[tick:tick+2, 21] = 0.
    a[tick:tick+2, 11] += lift
    a[tick+2:, 9] = x


def test_upper_front_distance_requires_new_supported_footholds():
    a = trace_on_platform(48)
    swing(a, 3, 4.3)  # Before the first rear landing.
    land(a, 3, 9)
    swing(a, 14, 4.18)
    swing(a, 21, 4.28)
    swing(a, 28, 4.18)  # Previously reached point.
    swing(a, 35, 4.12)
    p = descent_progress(STAIRS, a)
    assert p['front_step_m'] == pytest.approx(.18)
    assert p['front_step_by_foot_m']['FR'] == 0
    assert p['front'] == 0  # Upper-platform gait does not count as descent.


def test_slide_low_clearance_unsafe_edge_and_terminal_landing_are_excluded():
    a = trace_on_platform(35)
    land(a, 2, 3)
    a[9:, 9] -= .035
    swing(a, 10, 4.365)  # Lift in place after a slide.
    swing(a, 15, 4.15, lift=.007)
    swing(a, 21, 3.835)
    assert descent_progress(STAIRS, a)['front_step_m'] == 0
    a = trace_on_platform(15)
    land(a, 2, 3)
    swing(a, 10, 4.3)
    a[-1, 30] = 1.
    assert descent_progress(STAIRS, a)['front_step_m'] == 0
    a[-1, 30] = 0.
    assert descent_progress(STAIRS, a)['front_step_m'] == pytest.approx(.1)


def test_summary_exact_ordered_depths_and_empty_denominators():
    a = trace_on_platform(63)
    one = dict(reached=False, failures=[], progress=descent_progress(STAIRS, a))
    empty = descent_summary([one])
    assert empty['no_step_timeout'] == 1
    assert empty['rear_gap_s_median'] is None and empty['front_step_m_median'] is None
    assert all(x is None for x in empty['conditional'].values())
    for i in range(1, 21):
        for foot in range(4):
            land(a, foot, 3*i, 20-i)
    reached = dict(reached=True, failures=[], progress=descent_progress(STAIRS, a))
    both = descent_summary([one, reached])
    assert all(both[f'common_{k}'] == 1 for k in [1, 3, 5, 10, 20])
    assert both['common_1_success'] == [False, True]
    assert both['timely_success'] == [False, True]
    assert both['timely'] == both['both_rear'] == 1
    assert both['conditional']['timely_given_rear'] == 1.
    json.dumps(both, allow_nan=False)


def test_padded_frames_and_failures_cannot_turn_into_success(tmp_path):
    a = trace_on_platform(STAIRS.deadline)
    frames = np.repeat(a[:, None], 3, axis=1)
    for i in (1, 2):
        land(frames[:, i], 2, 3)
        land(frames[:, i], 3, 5)
    # Slot 1 ends before any descent. Unused padding contains fake successes.
    frames[1, 1, 30] = 1
    lengths = np.array([len(a), 2, len(a)])
    row, cases = _stairs(STAIRS, (frames, lengths, np.zeros(3, bool),
                                 np.array([False, True, False])), tmp_path)
    assert row['physical'] == 1 and row['timeout'] == 2 and row['no_step_timeout'] == 1
    assert row['rear_first'] == row['timely'] == 1
    assert row['timely_success'] == [False, False, True]
    assert row['accepted'] == 0 and row['accepted_success'] == [False]*3
    assert row['timely_success'] == [case['progress']['timely'] for case in cases]
    json.dumps((row, cases), allow_nan=False)
