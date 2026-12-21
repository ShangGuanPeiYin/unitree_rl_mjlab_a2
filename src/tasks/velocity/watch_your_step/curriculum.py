"""Deterministic course definitions shared by training and acceptance."""
from dataclasses import dataclass, asdict
from pathlib import Path
import json
from .common import cases

DESCENTS = ((.08, 4), (.12, 8), (.16, 10), (.20, 10), (.20, 20), (.20, 40))
LEVELS = ('ground_control', 'rough_02', 'rough_04', 'rough_06', 'rough_08', 'gravel_08',
          'up_10', 'up_20', 'up_40',
          *(f'forward_down_{i}' for i in range(6)),
          *(f'reverse_down_{i}' for i in range(6)), 'through_route', 'return_route')
GRAVEL_LEVEL = LEVELS.index('gravel_08')
GRAVEL_TIERS = ((.02,.10), (.04,.15), (.06,.20), (.08,.24), (.08,.28))


def gravel_terrain(terrain, tier):
    amplitude,density=GRAVEL_TIERS[tier]
    return dict(terrain,amplitude=amplitude,gravel_density=density)


def gravel_slots(completed_rounds):
    """Number of gravel worlds per eight lanes, starting with the next round."""
    return 2 + int(completed_rounds >= 50) + int(completed_rounds >= 100)


def fixed_gravel_tier(world):
    # At steady state: 4/8 gravel lanes; half of them always see the test
    # distribution. Keep one intermediate block and three adaptive blocks.
    block = world // 8 % 8
    if block % 2 == 0:
        return len(GRAVEL_TIERS) - 1
    return 2 if block == 5 else None


def stage_quality(record):
    """Training only. Score the weakest required phase, including noisy holds."""
    if not record['task_completed'] or record['physical_failure'] or record['timeout']:
        return 0.
    scores = []
    for segment in record['segments']:
        phase = segment['phase']
        if phase in ('WALK', 'RESTART'):
            if f'missing_directional_motion:{phase}' in record['reasons']:
                return 0.
            scores.append(min(1., .10 / max(segment.get('rmse_xy', 1.), 1e-6),
                              .15 / max(segment.get('rmse_yaw', 1.), 1e-6))**2)
        elif phase in ('HOLD', 'STAND'):
            n = segment['hold_scored']
            if not n:
                return 0.
            support = min(1., segment['four_support'] / (.90*n))
            quiet = min(1., .05*n / max(segment['mean_speed_sum'], 1e-6),
                        .05*n / max(segment['tangent_sum'], 1e-6))
            established = segment['established_at'] is not None and segment['established_at'] <= 150
            continuous = established and segment['continuity_failed_at'] is None
            scores.append(.35*support + .30*quiet + .20*established + .15*continuous)
    # A nearly successful chain can retain its tier. A whole window of
    # failures must never promote, even if each misses only one tolerance.
    return min(min(scores, default=0.), 1. if record['passed'] else .8)


def record_gravel_progress(skills, group_id, tier, quality):
    """One window per (task, command). Ignore in-flight episodes of old tiers."""
    skill = skills.setdefault(group_id, dict(tier=2, count=0, total=0.))
    if skill['tier'] != tier:
        return
    skill['count'] += 1
    skill['total'] += quality
    if skill['count'] >= 64:
        mean = skill['total'] / skill['count']
        step = 1 if mean >= .85 else -1 if mean < .65 else 0
        skill.update(tier=max(0, min(len(GRAVEL_TIERS)-1, tier+step)), count=0, total=0.)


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
    if level < 6:
        return ground_groups((.02, .04, .06, .08, .08)[level - 1], gravel=level == 5, stops=True)
    if level < 9:
        return [cases._group('UP', cases.terrain('stairs', N=(10,20,40)[level-6], width=w),
                            (v,0.,0.), post_walk_m=3., stop_mode='ramp_2s', restart_m=3.)
                for w in (.8,1.2,1.6) for v in (.15,.3,.5)]
    if level < 21:
        forward = level < 15
        rise, count = DESCENTS[(level-9) % 6]
        return [cases._group('DOWN', cases.terrain('stairs', N=count, rise=rise, width=1.2,
                            extended_ground=True, through=forward),
                            (v if forward else -v,0.,0.), down_speed=v if forward else -v,
                            bottom_walk_m=3., stop_mode='ramp_2s')
                for v in ((.15,.3) if rise < .2 else (.15,.3,.5))]
    forward = level == 21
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


def training_groups(level, flat_sampling=True):
    """Emphasize braking after forward travel in early lessons only."""
    current = lesson_groups(level)
    review = cumulative_groups(level-1) if level else []
    if level < LEVELS.index('up_10'):
        for pool in (current, review):
            # Two extra slots per 11 ground groups, including on the older terrains.
            pool.extend([g for g in pool if g['task']=='STOP' and g['command'][0]>0])
    if level == GRAVEL_LEVEL:
        # Rehearse sustained reverse on previously mastered terrain. STOP alone
        # spends much of each episode standing or braking.
        review.extend([g for g in review if g['task'] in ('FLAT', 'ROUGH')
                       and g['command'][0] in (-.3, -.5)])
        current.extend([g for g in current if g['command'][0]==-.3])
        current.extend([g for g in current if g['command'][0]==-.5])
        # A stand episode has no approach, so reserve a second independent slot.
        current.extend([g for g in current if g['task']=='STAND'])
        if flat_sampling:
            # Keep all reverse, brake and stand entries and the same terrain lanes.
            for group in cumulative_groups(0):
                if group['task'] == 'FLAT' and group['command'][0] > 0:
                    review.extend([group] * (5 if group['command'][0] == .6 else 2))
    return current, review


def manifest(level, final=False):
    suite, count = ('final',100) if final else ('dev',20)
    return [cases.case_from_group(g,i,suite=suite,seed=42)
            for g in cumulative_groups(level) for i in range(count)]


def adaptation_manifest(source_evidence):
    return json.loads((Path(source_evidence)/'manifest.json').read_text())


def development_pass(summaries, current):
    # All cases count. A weak individual skill cannot hide in an aggregate.
    if not summaries or any(r['denominator'] != 20 or not 16 <= r['successes'] <= 20
                            for r in summaries.values()):
        return False
    for active, minimum in ((True,18),(False,19)):
        scores = [r['successes'] for k,r in summaries.items() if (k in current)==active]
        if sum(scores) < minimum*len(scores):
            return False
    return True


def gait_pass(summaries, level):
    if level < GRAVEL_LEVEL:
        return True
    required = {-.3, .3, .6}
    checks = [row['gait'] for row in summaries.values()
              if 'gait' in row and row['gait']['speed'] in required]
    return (len(checks) == len(required) and {row['speed'] for row in checks} == required
            and all(row['denominator'] == 20 and 16 <= row['successes'] <= 20
                    and row.get('quality_sum',0.) >= 16.-1e-9 for row in checks))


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
        passed = development_pass(report['summaries'], current) and gait_pass(report['summaries'], self.level)
        self.streak = self.streak + 1 if passed else 0
        rows = report['summaries'].values()
        fast_track = (passed and self.level < len(LEVELS)-1
                      and all(r['successes'] >= 18 for r in rows)
                      and sum(r['successes'] for r in rows) >=
                      (.98 - 1e-9) * sum(r['denominator'] for r in rows))
        promoted = fast_track or self.streak >= 2
        if promoted:
            self.complete = self.level == len(LEVELS)-1
            self.level = min(self.level+1, len(LEVELS)-1)
            self.streak = 0
        return promoted

    def state_dict(self):
        return asdict(self)
