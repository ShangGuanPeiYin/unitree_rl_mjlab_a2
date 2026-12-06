"""Recovery-v2 training lanes, independent motor lessons and fixed diagnostics."""
from __future__ import annotations

import math
import random

from . import cases


DIRECTIONS = ('BACKWARD', 'LEFT', 'RIGHT', 'TURN_LEFT', 'TURN_RIGHT')
WEIGHTS = dict(UP=.20, FORWARD=.08, BACKWARD=.20, LATERAL=.15,
               TURN=.15, TRANSITION=.12, STOP=.07, STAND=.03)
ROUGH_SKILLS = ('FORWARD', 'LATERAL', 'TURN')
BACKWARD = (-.10, -.15, -.25, -.35, -.50)
FORWARD_COMPONENT = (.30, .30, .20, .10, 0.)
LATERAL = (.05, .15, .20, .25, .25)
TURN = (.10, .30, .50, .50, .50)


def initial_levels():
    return dict.fromkeys(DIRECTIONS, 0)


def initial_unlocks():
    return dict(DOWN=False, FORWARD=False, LATERAL=False, TURN=False, DOWN_LEVEL=0)


def validate_config(skill_levels, unlocks):
    if (not isinstance(skill_levels, dict) or set(skill_levels) != set(DIRECTIONS)
            or any(type(v) is not int or v not in range(5) for v in skill_levels.values())):
        raise ValueError('invalid recovery-v2 directional levels')
    if (not isinstance(unlocks, dict) or set(unlocks) != set(initial_unlocks())
            or any(type(unlocks[k]) is not bool for k in ('DOWN', *ROUGH_SKILLS))
            or type(unlocks['DOWN_LEVEL']) is not int or unlocks['DOWN_LEVEL'] not in range(4)
            or (unlocks['DOWN_LEVEL'] and not unlocks['DOWN'])):
        raise ValueError('invalid recovery-v2 terrain unlocks')


def foundation_counts(n, unlocks):
    """Apportion first, then transfer within each specialty's fixed quota."""
    unlocks = initial_unlocks() if unlocks is None else unlocks
    validate_config(initial_levels(), unlocks)
    raw = {k: w*n for k, w in WEIGHTS.items()}
    counts = {k: math.floor(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: counts[k]-raw[k])[:n-sum(counts.values())]:
        counts[k] += 1
    counts['DOWN'] = min(round(n/10), counts['BACKWARD']) if unlocks['DOWN'] else 0
    counts['BACKWARD'] -= counts['DOWN']
    for k in ROUGH_SKILLS:
        count = 3*counts[k]//10 if unlocks[k] else 0
        counts['ROUGH_'+k] = count
        counts[k] -= count
    return counts


def command_for(direction, level):
    if direction not in DIRECTIONS or type(level) is not int or level not in range(5):
        raise ValueError('invalid recovery-v2 direction or level')
    if direction == 'BACKWARD':
        return [BACKWARD[level], 0., 0.]
    sign = 1 if direction.endswith('LEFT') else -1
    if direction.startswith('TURN'):
        return [FORWARD_COMPONENT[level], 0., sign*TURN[level]]
    return [FORWARD_COMPONENT[level], sign*LATERAL[level], 0.]


def diagnostic_manifest(skill_levels, seed=42):
    """100 stationary-start diagnostic cases with no train/dev geometry reuse."""
    validate_config(skill_levels, initial_unlocks())
    manifest = []
    for direction in DIRECTIONS:
        level = skill_levels[direction]
        group = cases._group('FLAT', cases.terrain('flat'), command_for(direction, level),
                             skill=direction, skill_level=level)
        manifest.extend(cases.case_from_group(group, i, suite='diagnostic', seed=seed)
                        for i in range(20))
    return manifest


def update_unlocks(unlocks, report, stage, level):
    """Apply only the exact current dev matrix, never a diagnostic or subset."""
    groups = cases.groups('dev', stage, level)
    summaries = report.get('summaries', {})
    if (report.get('complete_suite') is not True or report.get('invalid_count') != 0
            or (report.get('suite'), report.get('stage'), report.get('level')) != ('dev', stage, level)
            or report.get('denominator') != 20 * len(groups)
            or not isinstance(summaries, dict) or set(summaries) != {g['group_id'] for g in groups}
            or report.get('manifest_sha256') != cases.digest(cases.build_manifest('dev', stage=stage, level=level))):
        return False
    flat, descent = {}, []
    for g in groups:
        row = summaries[g['group_id']]
        if (not isinstance(row, dict) or row.get('task') != g['task'] or row.get('invalid_count') != 0
                or row.get('denominator') != 20 or type(row.get('successes')) is not int
                or not 0 <= row['successes'] <= 20
                or row.get('passed') is not (row['successes'] >= (19 if g['task'] == 'UP' else 18))):
            return False
        if g['task'] == 'FLAT':
            flat[tuple(g['command'])] = row['successes']
        elif g['task'] == 'DOWN':
            descent.append(row['successes'])
    previous = unlocks.copy()
    unlocks['FORWARD'] |= all(flat[c] >= 18 for c in cases.COMMANDS[:2])
    unlocks['DOWN'] |= flat[cases.COMMANDS[2]] >= 16
    unlocks['LATERAL'] |= all(flat[c] >= 16 for c in cases.COMMANDS[4:6])
    unlocks['TURN'] |= all(flat[c] >= 16 for c in cases.COMMANDS[6:8])
    if unlocks['DOWN'] and descent and min(descent) >= 18:
        unlocks['DOWN_LEVEL'] = max(unlocks['DOWN_LEVEL'], min(3, level+1))
    return previous != unlocks


def _schedule(commands, holds, ramps):
    """Intervals use zero-based control steps. An incoming ramp belongs to its destination."""
    result = []
    start = 0
    for cmd, steps, ramp in zip(commands, holds, ramps, strict=True):
        result.append(dict(command=list(cmd), start=start, hold_start=start+ramp, end=start+ramp+steps))
        start += ramp+steps
    return result


def motion_at(schedule, index, step):
    """Evaluate the next requested command without allocating a per-frame trace."""
    if step >= schedule[index]['end']:
        index += 1
    segment = schedule[index]
    target = segment['command']
    if step >= segment['hold_start']:
        return index, False, target
    source = schedule[index-1]['command']
    alpha = (step - segment['start'] + 1)/(segment['hold_start']-segment['start']+1)
    return index, True, [a+(b-a)*alpha for a,b in zip(source,target)]


def _transition(index, levels, rng):
    kind = index % 6
    sign = 1 if (index//6) % 2 == 0 else -1
    left = 'LEFT' if sign > 0 else 'RIGHT'
    turn = 'TURN_'+left
    forward, stop = [.3, 0., 0.], [0., 0., 0.]
    back = command_for('BACKWARD', levels['BACKWARD'])
    side = [0., .25*sign, 0.]
    yaw = [0., 0., .50*sign]
    commands, level = (
        ([forward, side], levels[left]),
        ([forward, yaw], levels[turn]),
        ([forward, back], levels['BACKWARD']),
        ([back, stop, forward], levels['BACKWARD']),
        ([side, [0., -.25*sign, 0.]], levels[left]),
        ([yaw, [0., 0., -.50*sign]], levels[turn]),
    )[kind]
    return level, _schedule(commands, [rng.randint(100, 200) for _ in commands],
                            [0] + [rng.randint(25, 50) for _ in commands[1:]])


def _motion_lesson(role, levels, rng, index):
    """Return (skill, level, first command, optional schedule, command cycle length)."""
    if role == 'BACKWARD':
        slot = index % 5
        level = levels[role] if slot < 4 else 4
        target = command_for(role, level)
        if slot < 2:
            schedule = _schedule([[.30, 0., 0.], target], [50, rng.randint(200, 300)], [0, 50])
            return role, level, schedule[0]['command'], schedule, 5
        return role, level, target, None, 5
    if role in ('LATERAL', 'TURN'):
        skill = ('TURN_' if role == 'TURN' else '') + ('LEFT' if index % 2 == 0 else 'RIGHT')
        level = levels[skill]
        slot = (index//2) % 5
        if slot == 3 and level:
            level = rng.randrange(level)
        elif slot == 4:
            level = 4
        return skill, level, command_for(skill, level), None, 10
    if role == 'TRANSITION':
        level, schedule = _transition(index, levels, rng)
        return role, level, schedule[0]['command'], schedule, 12
    if role == 'FORWARD':
        return role, 0, cases.COMMANDS[index % 2], None, 2
    if role in ('FLAT', 'ROUGH'):
        # After formal promotion, keep training all directions, including compounds.
        i = index % len(cases.COMMANDS)
        skill = ('FORWARD', 'FORWARD', 'BACKWARD', 'BACKWARD', 'LEFT', 'RIGHT',
                 'TURN_LEFT', 'TURN_RIGHT', 'COMPOUND', 'COMPOUND', 'COMPOUND', 'COMPOUND')[i]
        return skill, 4, cases.COMMANDS[i], None, len(cases.COMMANDS)
    raise ValueError(f'unknown recovery-v2 skill {role}')


def training_case(role, stage, level, rng, index, skill_levels, unlocks):
    rng = rng if rng is not None else random.Random(42)
    levels = initial_levels() if skill_levels is None else skill_levels
    unlocked = initial_unlocks() if unlocks is None else unlocks
    validate_config(levels, unlocked)
    skill, difficulty = role, level
    if role in ('UP', 'DOWN', 'STOP', 'STAND', 'CHAIN'):
        if role == 'DOWN':
            if stage == 'A' and not unlocked['DOWN']:
                raise ValueError('recovery-v2 descent is locked')
            # Half of the lanes rehearse the official level after the next unlock.
            if index % 2 and unlocked['DOWN_LEVEL'] > level:
                stage, level = 'B', unlocked['DOWN_LEVEL']
            difficulty = level
        row = cases.training_case(role, stage, level, rng, index, dedicated_stop=True)
        if role == 'DOWN' and stage == 'A' and index % 2 == 0:
            row['spawn_x'] = row['terrain']['N'] * row['terrain']['run'] + rng.uniform(.15, .25)
        if role == 'STAND':
            row['training_episode_steps'] = row['max_steps'] = rng.randint(300, 400)
        if row['terrain']['kind'] in ('rough','chain'):
            row['terrain']['terrain_seed'] = rng.choice(cases.training_seed_pool(row['terrain']))
    else:
        rough = role.startswith('ROUGH_') or role == 'ROUGH'
        lane = role.removeprefix('ROUGH_')
        if stage == 'A' and rough and (lane not in ROUGH_SKILLS or not unlocked[lane]):
            raise ValueError('recovery-v2 terrain skill is locked')
        skill, difficulty, cmd, schedule, period = _motion_lesson(lane, levels, rng, index)
        # Traverse all eight seeds for every command on every terrain. Neither
        # command parity nor the number of commands restricts seed coverage.
        grounds = cases.ground_terrains(stage, level)[1:] if rough else [cases.terrain('flat')]
        cycle = index // period
        terrain = grounds[cycle % len(grounds)]
        group = cases._group('ROUGH' if rough else 'FLAT', terrain, cmd)
        row = cases.case_from_group(group, index, suite='train', seed=rng.getrandbits(32))
        row['terrain']['terrain_seed'] = cases.training_seed_pool(terrain)[cycle//len(grounds) % 8]
        row['resample_commands'] = False
        if schedule:
            row['motion_segments'] = schedule
        row['training_episode_steps'] = row['max_steps'] = schedule[-1]['end'] if schedule else rng.randint(300, 400)
    row.update(training_profile='recovery-v2', skill=skill, skill_level=difficulty)
    row['case_sha256'] = cases.digest({k:v for k,v in row.items() if k != 'case_sha256'})
    return row
