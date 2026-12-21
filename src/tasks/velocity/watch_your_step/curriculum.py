"""Deterministic course definitions shared by training and acceptance."""
from dataclasses import dataclass, asdict
from pathlib import Path
import json
from .common import cases

DESCENTS = ((.08, 4), (.12, 8), (.16, 10), (.20, 10), (.20, 20), (.20, 40))
LEVELS = ('ground_control', 'rough_04', 'rough_06_08', 'gravel_08',
          'up_10_20', 'up_40', 'forward_down_low', 'forward_down_20',
          'reverse_down_low', 'reverse_down_20', 'through_route', 'return_route')
GRAVEL_LEVEL = LEVELS.index('gravel_08')


def ground_groups(amplitude=0., gravel=False, stops=False):
    terrain = cases.terrain('rough', amplitude=amplitude, gravel=gravel) if amplitude else cases.terrain()
    task = 'ROUGH' if amplitude else 'FLAT'
    rows = [cases._group(task, terrain, (v, 0., 0.)) for v in (.3, .6, -.15, -.3, -.5)]
    if stops:
        rows.extend(cases._group('STOP', terrain, (v, 0., 0.), stop_mode='ramp_2s', restart_m=3.)
                    for v in (.3, .6, -.15, -.3, -.5))
        rows.append(cases._group('STAND', terrain, (0., 0., 0.)))
    return rows


def lesson_groups(level):
    if not 0 <= level < len(LEVELS):
        raise ValueError('unknown Watch Your Step lesson')
    if level == 0:
        return ground_groups(stops=True) + ground_groups(.02, stops=True)
    if level == 1:
        return ground_groups(.04, stops=True)
    if level == 2:
        return ground_groups(.06, stops=True) + ground_groups(.08, stops=True)
    if level == GRAVEL_LEVEL:
        return ground_groups(.08, gravel=True, stops=True)
    if level in (4, 5):
        return [cases._group('UP', cases.terrain('stairs', N=n, width=w),
                            (v,0.,0.), post_walk_m=3., stop_mode='ramp_2s', restart_m=3.)
                for n in ((10,20) if level == 4 else (40,))
                for w in (.8,1.2,1.6) for v in (.15,.3,.5)]
    if level < 10:
        forward = level < 8
        descents = DESCENTS[:3] if level % 2 == 0 else DESCENTS[3:]
        return [cases._group('DOWN', cases.terrain('stairs', N=count, rise=rise, width=1.2,
                            extended_ground=True, through=forward),
                            (v if forward else -v,0.,0.), down_speed=v if forward else -v,
                            bottom_walk_m=3., stop_mode='ramp_2s')
                for rise,count in descents
                for v in ((.15,.3) if rise < .2 else (.15,.3,.5))]
    forward = level == 10
    return [cases._group('CHAIN', cases.terrain('stairs', N=n, width=1.2, rise=.2,
                        extended_ground=True, through=forward, landing_length=3.),
                        (.3,0.,0.), post_walk_m=3., bottom_walk_m=3.,
                        down_speed=v if forward else -v, stop_mode='ramp_2s')
            for n in (10,20,40) for v in (.15,.3,.5)]


def cumulative_groups(level):
    rows = {}
    for i in range(level+1):
        for row in lesson_groups(i):
            rows[row['group_id']] = row
    return list(rows.values())


def training_groups(level):
    return lesson_groups(level), cumulative_groups(level-1)


def manifest(level, final=False):
    suite, count = ('final',100) if final else ('dev',20)
    return [cases.case_from_group(g,i,suite=suite,seed=42)
            for g in cumulative_groups(level) for i in range(count)]


def adaptation_manifest(source_evidence):
    return json.loads((Path(source_evidence)/'manifest.json').read_text())


def development_pass(summaries, current):
    if not summaries or any(r['denominator'] != 20 or not 10 <= r['successes'] <= 20
                            for r in summaries.values()):
        return False
    for active, percent in ((True,85),(False,92)):
        scores = [r['successes'] for k,r in summaries.items() if (k in current)==active]
        if 100*sum(scores) < percent*20*len(scores):
            return False
    return True


@dataclass
class Curriculum:
    level: int = 0
    streak: int = 0
    complete: bool = False

    def assess(self, report, expected):
        if report['manifest_sha256'] != cases.digest(expected) or report['invalid_count']:
            raise ValueError('incomplete or invalid assessment')
        kinds = {c['group_id']:c['task'] for c in expected}
        if set(report['summaries']) != set(kinds):
            raise ValueError('assessment groups differ')
        current = {g['group_id'] for g in lesson_groups(self.level)}
        passed = development_pass(report['summaries'], current)
        self.streak = self.streak + 1 if passed else 0
        rows = report['summaries'].values()
        fast_track = (passed and self.level < len(LEVELS)-1
                      and all(r['successes'] >= 14 for r in rows)
                      and sum(r['successes'] for r in rows) >=
                      .95 * sum(r['denominator'] for r in rows))
        promoted = fast_track or self.streak >= 2
        if promoted:
            self.complete = self.level == len(LEVELS)-1
            self.level = min(self.level+1, len(LEVELS)-1)
            self.streak = 0
        return promoted

    def state_dict(self):
        return asdict(self)
