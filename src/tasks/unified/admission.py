"""Regrade archived first episodes without redirecting or overwriting old experiments."""
import json

import torch

from scripts.evaluate_stairs import regrade
from scripts.train_unified import SCHEMA
from ..stairs.audit import Route
from ..velocity.v10.checkpoint import sha256, state_fingerprint
from .evaluate import ASCENTS, FLAT_SKILLS, GROUPS, retention, stair_grade
from .model import Student, TEACHER_SHA


def admit(path):
    state = torch.load(path, weights_only=True, map_location='cpu')
    archive = path.parent
    report = json.loads((archive/'retention.json').read_text())
    digest = sha256(path)
    if (state['schema'] != SCHEMA or state['smoke'] or state['action_clip'] is not None
            or state['teachers'] != TEACHER_SHA or state['chosen'] != report['teachers']
            or report['sha256'] != digest or report['updates'] != state['updates']):
        raise ValueError('incompatible or unverified source checkpoint')
    student = Student()
    student.load_state_dict(state['student'], strict=True)
    fingerprint = state_fingerprint(student.state_dict())
    if not all(torch.isfinite(t).all() for t in student.state_dict().values()):
        raise ValueError('invalid starting weights')
    seed = report['student']['forward']['seed']
    count = report['student']['forward']['count']
    if seed in state['seeds']:
        raise ValueError('training and validation seeds overlap')
    for key, prefix in [('baseline', 'teacher'), ('student', 'student')]:
        rows = report[key]
        if any(rows[k]['seed'] != seed for k in GROUPS):
            raise ValueError('inconsistent validation seeds')
        if key == 'student' and any(rows[k]['policy_sha256'] != fingerprint for k in GROUPS):
            raise ValueError('evaluation belongs to a different student')
        for task in ('flat', *ASCENTS):
            folder = archive/prefix/task
            raw = json.loads((folder/'results.json').read_text())
            summary = raw['summary']
            expected = set(FLAT_SKILLS) if task == 'flat' else {task}
            if (summary['physics_hz'] != 500 or summary['control_hz'] != 50
                    or summary['count'] != count or summary['seed'] != seed
                    or summary['task'] != task or summary['student'] != (key == 'student')
                    or set(raw['groups']) != expected
                    or any(rows[k] != row for k, row in raw['groups'].items())):
                raise ValueError('inconsistent evidence')
            if task == 'flat':
                continue
            route = Route(**summary['route'])
            if route != Route(1, 20, int(task[2:])/100, .25):
                raise ValueError('wrong held-out ascent')
            cases = regrade(folder)
            for i, case in enumerate(cases):
                case['reached'] = rows[task]['success'][i]
                if (case['failures'] != raw['cases'][i]['failures']
                        or case['passed'] != rows[task]['strict_success'][i]):
                    raise ValueError('archive and trajectory disagree')
            rows[task].update(stair_grade(route, cases))
    report.update(retention(report['baseline'], report['student'], count),
                  eval_seed=seed, count=count, source_report=sha256(archive/'retention.json'))
    return student.eval(), report
