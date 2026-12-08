"""Recovery V2 training diagnostics and the independent development stop rule."""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path

from . import cases
from .evaluation import DT, PROTOCOL, run_evaluation, summarize_group
from ..v10.checkpoint import atomic_json, sha256

# Axis, signed target velocity required to keep training. The grader records
# forward progress in command-aligned coordinates, including the yaw axis.
_MIN_SPEED = {
    (-.15, 0., 0.): ('backward_slow', 0, -.08),
    (-.5, 0., 0.): ('backward_fast', 0, -.15),
    (0., .25, 0.): ('left', 1, .08),
    (0., -.25, 0.): ('right', 1, -.08),
    (0., 0., .5): ('turn_left', 2, .15),
    (0., 0., -.5): ('turn_right', 2, -.15),
}
_FORWARD = {(.3, 0., 0.), (.6, 0., 0.)}


def _verified_groups(report, directory, manifest, *, formal):
    """Reconcile all signed group caches with the immutable case list and report."""
    directory = Path(directory)
    identity = report['identity']
    digest = cases.digest(manifest)
    grouped = defaultdict(list)
    for case in manifest:
        grouped[case['group_id']].append(case)
    if (report['suite'] != 'dev' or report['protocol'] != PROTOCOL
            or report['complete_suite'] is not formal or report['invalid_count']
            or identity['action_mode'] != 'deterministic_mean' or identity['control_dt'] != DT
            or not identity['checkpoint_sha256'] or report['checkpoint_sha256'] != identity['checkpoint_sha256']
            or report['manifest_sha256'] != digest or identity['manifest_sha256'] != digest
            or cases.digest(json.loads((directory / 'manifest.json').read_text())) != digest
            or report['denominator'] != len(manifest) or set(report['summaries']) != set(grouped)):
        raise ValueError('incomplete or inconsistent V2 evaluation evidence')
    if report.get('passed') is not all(s['passed'] for s in report['summaries'].values()):
        raise ValueError('V2 aggregate passed flag differs from group decisions')
    successes = 0
    for gid, expected in grouped.items():
        cache = json.loads((directory / (gid + '.json')).read_text())
        records = cache['results']
        if (cache['identity'] != identity or len(expected) != 20
                or cache['case_ids'] != [c['case_sha256'] for c in expected]
                or cache['case_ids'] != [r['case_sha256'] for r in records]
                or any(r['group_id'] != gid or r['task'] != expected[0]['task'] or not r['valid']
                       for r in records)):
            raise ValueError('invalid V2 group cache: ' + gid)
        summary = summarize_group(records, suite='dev', expected_cases=expected, require_geometry=True)
        if summary['invalid_count'] or summary != report['summaries'][gid]:
            raise ValueError('V2 group summary differs from cases: ' + gid)
        successes += summary['successes']
        yield expected[0], summary, records
    if successes != report['successes']:
        raise ValueError('V2 aggregate success count differs from cases')


def _motion(row, case):
    """Return the post-warmup walk segment. A physically failed lane earns zero."""
    if row['physical_failure'] or row['timeout'] or not row['task_completed']:
        return None
    if len(row['segments']) != 1:
        raise ValueError('expected one fixed WALK segment')
    s = row['segments'][0]
    scored = case['max_steps'] - 100
    if (s['phase'] != 'WALK' or not s['command_match'] or s['scored'] != scored
            or not all(math.isfinite(x) for x in (*s['actual'], s['rmse_xy'], s['rmse_yaw']))
            or len(s['actual']) != 3 or len(s['requested']) != 3
            or not all(math.isclose(abs(c)*scored*DT, d, abs_tol=1e-5)
                       for c, d in zip(case['command'], s['requested'], strict=True))):
        raise ValueError('V2 motion duration or command mismatch')
    return s


def _lesson_success(row, case):
    segment = _motion(row, case)
    if segment is None:
        return False
    # Early skill lessons deliberately use their own tolerances. These scores
    # never replace the original, stricter development or final grades.
    return (segment['rmse_xy'] <= .15 + 1e-9 and segment['rmse_yaw'] <= .22 + 1e-9
            and all(a + 1e-8 >= .7 * d for a, d in zip(segment['actual'], segment['requested'], strict=True)
                    if d > 1e-6))


def run_diagnostics(checkpoint, output, curriculum, **kwargs):
    """Execute a bounded, resumable 5 x 20 diagnostic on the shared evaluation ledger."""
    from .curriculum_v2 import DIRECTIONS, diagnostic_manifest
    number = curriculum.completed_rounds
    if (curriculum.training_profile != 'recovery-v2' or curriculum.stage != 'A'
            or number <= curriculum.last_diagnostic_round or number % 25):
        raise ValueError('V2 directional diagnostic not due')
    if not kwargs.get('ledger_path'):
        raise ValueError('V2 diagnostics require the project evaluation ledger')
    before = dict(curriculum.skill_levels)
    manifest = diagnostic_manifest(before, seed=kwargs.get('seed', 42))
    report = run_evaluation(checkpoint, output, suite='dev', stage='A', level=0,
                            manifest=manifest, **kwargs)
    if checkpoint is not None and (report['checkpoint_sha256'] != sha256(checkpoint)
            or not kwargs.get('code_sha256') or report['identity'].get('code_sha256') != kwargs['code_sha256']
            or (report['stage'], report['level']) != ('A', 0)):
        raise ValueError('V2 diagnostics do not match the scheduled checkpoint or code')
    successes = {}
    for case, _, records in _verified_groups(report, output, manifest, formal=False):
        skill = case['skill']
        if skill in successes or case['skill_level'] != before[skill]:
            raise ValueError('duplicate or incompatible diagnostic direction')
        successes[skill] = sum(_lesson_success(row, case) for row in records)
    if set(successes) != set(DIRECTIONS):
        raise ValueError('missing V2 diagnostic direction')
    promoted = curriculum.assess_diagnostic(successes, number)
    result = dict(round=number, levels_before=before, levels_after=dict(curriculum.skill_levels),
                  successes=successes, promoted=promoted, denominator_per_skill=20,
                  checkpoint_sha256=report['checkpoint_sha256'], manifest_sha256=report['manifest_sha256'],
                  accounting=report['accounting'], formal_eligible=False)
    atomic_json(Path(output) / 'diagnostic.json', result)
    return result


def protection_gate(report, dev_dir, previous_passed=()):
    """Guard long training using only complete, matching formal dev evidence."""
    manifest = cases.build_manifest('dev', stage=report['stage'], level=report['level'])
    groups = _verified_groups(report, dev_dir, manifest, formal=True)
    return _guard_from_groups(groups, previous_passed)


def _guard_from_groups(groups, previous_passed):
    """Apply the common base protections and measure projected motion once."""
    mastered = set(previous_passed)
    basic = set()
    reasons = []
    up_total = up_ok = forward_total = forward_ok = flat_total = flat_falls = 0
    speeds = {}
    for case, summary, records in groups:
        task = case['task']
        if task not in ('UP', 'FLAT'):
            continue
        command = tuple(case['command'])
        if task == 'UP':
            up_total += len(records)
            up_ok += summary['successes']
        else:
            flat_total += len(records)
            flat_falls += sum(row['physical_failure'] for row in records)
            if command in _FORWARD:
                forward_total += len(records)
                forward_ok += summary['successes']
            elif command in _MIN_SPEED:
                name, axis, minimum = _MIN_SPEED[command]
                # Never drop failures from the denominator or extrapolate an
                # early fall over the remainder of the prescribed 18 seconds.
                progress = sum(s['actual'][axis] for r in records if (s := _motion(r, case)) is not None)
                velocity = progress / (len(records) * (case['max_steps'] - 100) * DT)
                speeds[name] = velocity if minimum > 0 else -velocity
                if velocity + 1e-9 < abs(minimum):
                    reasons.append('speed:' + name)
            else:
                continue
        gid = case['group_id']
        basic.add(gid)
        if gid in mastered and summary['successes'] < 16:
            reasons.append('regressed:' + gid)
        if summary['passed']:
            mastered.add(gid)
    if (not mastered <= basic or not up_total or forward_total != 40
            or flat_total != 240 or len(speeds) != len(_MIN_SPEED)):
        raise ValueError('V2 guard basic movement groups changed')
    if up_ok / up_total < .98:
        reasons.append('up_success_rate')
    if forward_ok / forward_total < .95:
        reasons.append('forward_success_rate')
    if flat_falls / flat_total > .01:
        reasons.append('flat_physical_failure_rate')
    metrics = dict(up_success_rate=up_ok / up_total, forward_success_rate=forward_ok / forward_total,
                   flat_physical_failure_rate=flat_falls / flat_total, signed_speed=speeds)
    return dict(passed=not reasons, reasons=reasons, passed_groups=sorted(mastered), metrics=metrics)
