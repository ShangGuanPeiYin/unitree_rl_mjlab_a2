"""Pure-command diagnostics and staged, evidence-backed Recovery V3 protection."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

from . import cases, curriculum_v2, diagnostics_v2 as v2
from .evaluation import PROTOCOL, run_evaluation
from ..v10.checkpoint import atomic_json, sha256


def diagnostic_manifest(seed=42):
    """Frozen 6 x 20 starts, disjoint from training and development streams."""
    from .curriculum_v3 import DIRECTIONS
    rows = []
    for skill, command in zip(DIRECTIONS, cases.COMMANDS[2:8], strict=True):
        group = cases._group('FLAT', cases.terrain('flat'), command,
                             skill=skill, diagnostic_profile='recovery-v3')
        rows.extend(cases.case_from_group(group, i, suite='diagnostic', seed=seed) for i in range(20))
    return rows


def _read(path):
    return json.loads(path.read_text())


def _groups(report, directory, manifest, formal, checkpoint_sha256, code_sha256):
    """Bind a persisted report to its scheduled model, code and per-case records."""
    directory = Path(directory)
    identity = report['identity']
    if (not all(isinstance(x, str) and len(x) == 64 for x in (code_sha256, checkpoint_sha256))
            or identity.get('code_sha256') != code_sha256 or identity.get('checkpoint_sha256') != checkpoint_sha256
            or identity.get('protocol') != PROTOCOL or identity.get('policy_identity') is not None
            or identity != _read(directory / 'identity.json') or report != _read(directory / 'result.json')
            or len({c['case_sha256'] for c in manifest}) != len(manifest)):
        raise ValueError('evaluation differs from scheduled checkpoint, code or saved evidence')
    json.dumps(report, allow_nan=False)
    for case, summary, records in v2._verified_groups(report, directory, manifest, formal=formal):
        json.dumps(records, allow_nan=False)
        for row in records:
            if (any(type(row[k]) is not bool for k in ('valid', 'passed', 'task_completed', 'physical_failure', 'timeout'))
                    or row['invalid_reasons'] or (row['passed'] and (row['reasons'] or not row['task_completed']))
                    or row['task_completed'] and (row['physical_failure'] or row['timeout'])
                    or type(row['steps']) is not int or not 0 < row['steps'] <= case['max_steps']):
                raise ValueError('invalid case status in evaluation evidence')
            if case['task'] == 'FLAT' and row['task_completed']:
                seg = v2._motion(row, case)
                if (row['steps'] != 1000 or seg['count'] != 1000 or seg['command_match'] is not True
                        or min(seg['rmse_xy'], seg['rmse_yaw']) < 0):
                    raise ValueError('inconsistent motion evidence')
        yield case, summary, records


def run_diagnostics(checkpoint, output, curriculum, **kwargs):
    number = curriculum.completed_rounds
    if (curriculum.training_profile != 'recovery-v3' or curriculum.stage != 'A' or number < 925
            or number % 25 or number != curriculum.last_diagnostic_round + 25):
        raise ValueError('V3 direction diagnostics not due')
    if not kwargs.get('ledger_path') or checkpoint is None:
        raise ValueError('V3 diagnostics require a bound model and project ledger')
    manifest = diagnostic_manifest(kwargs.get('seed', 42))
    bound = sha256(checkpoint)
    report = run_evaluation(checkpoint, output, suite='dev', stage='A', level=0, manifest=manifest, **kwargs)
    if (report['stage'], report['level']) != ('A', 0):
        raise ValueError('wrong V3 diagnostic stage')
    successes, motion = {}, {}
    for case, _, records in _groups(report, output, manifest, False, bound, kwargs['code_sha256']):
        skill = case['skill']
        command = tuple(case['command'])
        _, axis, _ = v2._MIN_SPEED[command]
        start_steps = []
        distance = 0.
        for row in records:
            start = row['start_step']
            if start is not None:
                if type(start) is not int or not 15 <= start <= min(100, row['steps']):
                    raise ValueError('invalid 100-step diagnostic start evidence')
                start_steps.append(start)
            if (segment := v2._motion(row, case)) is not None:
                distance += segment['actual'][axis]
        successes[skill] = sum(v2._lesson_success(row, case) for row in records)
        motion[skill] = dict(started=len(start_steps), start_rate=len(start_steps) / 20,
                             mean_start_step=sum(start_steps) / len(start_steps) if start_steps else None,
                             sustained_successes=successes[skill], sustained_rate=successes[skill] / 20,
                             projected_speed=distance / (20 * 18),
                             completion=distance / (20 * 18 * abs(command[axis])))
    before = deepcopy(curriculum.skill_levels)
    changed = curriculum.assess_diagnostic(successes, number)
    result = dict(round=number, levels_before=before, levels_after=deepcopy(curriculum.skill_levels),
                  successes=successes, changed=changed, motion=motion, denominator_per_skill=20,
                  start_steps=100, sustained_steps=900, formal_eligible=False, checkpoint_sha256=bound,
                  code_sha256=kwargs['code_sha256'], manifest_sha256=report['manifest_sha256'],
                  accounting=report['accounting'])
    atomic_json(Path(output) / 'diagnostic.json', result)
    return result


def protection_gate(report, dev_dir, previous_passed=(), *, number, checkpoint_sha256, code_sha256):
    """Only the first formal V3 round uses the relaxed progress thresholds."""
    if type(number) is not int or number < 1000 or number % 100:
        raise ValueError('invalid V3 development round')
    manifest = cases.build_manifest('dev', stage=report['stage'], level=report['level'])
    groups = _groups(report, dev_dir, manifest, True, checkpoint_sha256, code_sha256)
    result = v2._guard_from_groups(groups, previous_passed)
    speeds = result['metrics']['signed_speed']
    projected = {name: speeds[name] * (1 if minimum > 0 else -1)
                 for name, _, minimum in v2._MIN_SPEED.values()}
    thresholds = {name: abs(minimum) * (.5 if number == 1000 else 1.)
                  for name, _, minimum in v2._MIN_SPEED.values()}
    if not all(math.isfinite(v) for v in projected.values()):
        raise ValueError('nonfinite aggregate speed')
    misses = [name for name, speed in projected.items() if speed + 1e-9 < thresholds[name]]
    reasons = [r for r in result['reasons'] if not r.startswith('speed:')]
    optional_misses = sum(not name.startswith('backward_') for name in misses)
    reasons.extend('speed:' + name for name in misses
                   if number != 1000 or name.startswith('backward_') or optional_misses > 2)
    result.update(passed=not reasons, reasons=reasons, round=number, checkpoint_sha256=checkpoint_sha256,
                  code_sha256=code_sha256, manifest_sha256=report['manifest_sha256'])
    result['metrics'].update(projected_speed=projected, thresholds=thresholds, below_threshold=misses)
    return result


def verify_v2_evidence(arm_dir, checkpoint_sha256, code_sha256, mastered_groups):
    """Read-only replay of both round-900 evaluations before releasing the V2 stop."""
    from .spec import Curriculum
    arm_dir = Path(arm_dir)
    base = arm_dir / 'evaluations/round_000900'
    motor = arm_dir / 'diagnostics/round_000900/motor'
    binding, selection = _read(base / 'checkpoint.json'), _read(base / 'selection.json')
    receipt = _read(base / 'complete.json')
    if (any(r['round'] != 900 or r['checkpoint_sha256'] != checkpoint_sha256
            or Path(r['checkpoint']).name != 'round_000900_000.pt' for r in (binding, selection))
            or receipt != dict(checkpoint=binding['checkpoint'], suites=['dev'])
            or selection['eligible'] is not False or len(set(mastered_groups)) != 29):
        raise ValueError('inconsistent V2 round-900 evaluation binding')
    course = Curriculum.from_state(binding['curriculum'], 'recovery-v2')
    if ((course.stage, course.level, course.completed_rounds, course.last_diagnostic_round,
         course.last_evaluation_round, course.guard_stop) != ('A', 0, 900, 875, 800, False)
            or course.mastered_groups != mastered_groups):
        raise ValueError('unexpected V2 pre-evaluation curriculum')
    diagnostic = _read(motor / 'diagnostic.json')
    report = _read(motor / 'result.json')
    before = dict(course.skill_levels)
    manifest = curriculum_v2.diagnostic_manifest(before)
    counts = {case['skill']: sum(v2._lesson_success(r, case) for r in rows)
              for case, _, rows in _groups(report, motor, manifest, False, checkpoint_sha256, code_sha256)}
    promoted = course.assess_diagnostic(counts, 900)
    if ((report['stage'], report['level']) != ('A', 0)
            or diagnostic != dict(round=900, levels_before=before, levels_after=course.skill_levels,
                                  successes=counts, promoted=promoted, denominator_per_skill=20,
                                  checkpoint_sha256=checkpoint_sha256, manifest_sha256=report['manifest_sha256'],
                                  accounting=report['accounting'], formal_eligible=False)):
        raise ValueError('inconsistent V2 diagnostic evidence')
    dev = _read(base / 'dev/result.json')
    manifest = cases.build_manifest('dev', stage='A', level=0)
    groups = _groups(dev, base / 'dev', manifest, True, checkpoint_sha256, code_sha256)
    guard = v2._guard_from_groups(groups, mastered_groups)
    guard.update(round=900, checkpoint_sha256=checkpoint_sha256)
    if ((dev['stage'], dev['level']) != ('A', 0) or guard != _read(base / 'protection.json')
            or guard['passed_groups'] != mastered_groups or guard['passed']
            or guard['reasons'] != ['speed:' + name for name, _, _ in v2._MIN_SPEED.values()]):
        raise ValueError('V2 stop was not solely the six speed failures')
    course.guard_stop = True
    course.assess_motor(dev)
    if course.assess(False) != selection['decision'] or course.state_dict() != selection['curriculum']:
        raise ValueError('inconsistent V2 post-evaluation curriculum')
    return dict(protection=guard, diagnostic=diagnostic, curriculum=course.state_dict(),
                dev_manifest_sha256=dev['manifest_sha256'], dev_successes=dev['successes'],
                dev_denominator=dev['denominator'], dev_result_sha256=sha256(base / 'dev/result.json'),
                diagnostic_result_sha256=sha256(motor / 'result.json'))
