"""Recovery V3 fixed lanes and independently rotating terrain, goal and seed streams."""
from __future__ import annotations

from copy import deepcopy
import random

from . import cases, curriculum_v2 as v2

DIRECTIONS = ('BACKWARD_SLOW', 'BACKWARD_FAST', 'LEFT', 'RIGHT', 'TURN_LEFT', 'TURN_RIGHT')
NEW_CURSORS = ('COMPOUND', *DIRECTIONS[2:])
# DOWN follows BACKWARD so that unlocking descent moves only the donated lanes.
LANES = dict(UP=1216, FORWARD=640, BACKWARD=2432, DOWN=0, LATERAL=1024, TURN=1024,
             TRANSITION=480, COMPOUND=512, STOP=512, STAND=256)
OLD_CURSORS = {*v2.WEIGHTS, 'DOWN', 'FLAT', 'ROUGH', 'CHAIN', *('ROUGH_'+k for k in v2.ROUGH_SKILLS)}
initial_unlocks = v2.initial_unlocks


def initial_levels():
    return {key: dict(streak=0, rough_percent=20) for key in DIRECTIONS}


def validate_config(skill_levels, unlocks):
    v2.validate_config(v2.initial_levels(), unlocks)
    if not isinstance(skill_levels, dict) or set(skill_levels) != set(DIRECTIONS):
        raise ValueError('recovery-v3 needs all six directions')
    for row in skill_levels.values():
        if (not isinstance(row, dict) or set(row) != {'streak', 'rough_percent'}
                or type(row['streak']) is not int or row['streak'] < 0
                or type(row['rough_percent']) is not int or row['rough_percent'] not in (20, 50)
                or (row['streak'] >= 2 and row['rough_percent'] != 50)):
            raise ValueError('invalid recovery-v3 terrain state')


def update_levels(skill_levels, successes):
    validate_config(skill_levels, initial_unlocks())
    if (not isinstance(successes, dict) or set(successes) != set(DIRECTIONS)
            or any(type(v) is not int or not 0 <= v <= 20 for v in successes.values())):
        raise ValueError('diagnostic requires six valid 20-case counts')
    changed = []
    for key in DIRECTIONS:
        row, n = skill_levels[key], successes[key]
        previous = row['rough_percent']
        row['streak'] = row['streak'] + 1 if n >= 16 else 0
        if n < 12:
            row['rough_percent'] = 20
        elif row['streak'] >= 2:
            row['rough_percent'] = 50
        if row['rough_percent'] != previous:
            changed.append(key)
    return changed


def update_unlocks(unlocks, report, stage, level):
    # Reuse V2's full-matrix verification and descent progression. Only the
    # diagnostic, never an assisted or dev score, controls ground allocation.
    candidate = unlocks.copy()
    v2.update_unlocks(candidate, report, stage, level)
    changed = candidate['DOWN'] != unlocks['DOWN'] or candidate['DOWN_LEVEL'] != unlocks['DOWN_LEVEL']
    unlocks.update(DOWN=candidate['DOWN'], DOWN_LEVEL=candidate['DOWN_LEVEL'])
    return changed


def foundation_counts(n, unlocks=None):
    unlocks = initial_unlocks() if unlocks is None else unlocks
    validate_config(initial_levels(), unlocks)
    if type(n) is not int or n < 1:
        raise ValueError('positive lane count required')
    weights = LANES.copy()
    if unlocks['DOWN']:
        weights.update(BACKWARD=1824, DOWN=608)
    counts = {k: n*w // 8096 for k, w in weights.items()}
    order = sorted(weights, key=lambda k: n*weights[k] % 8096, reverse=True)
    for key in order[:n-sum(counts.values())]:
        counts[key] += 1
    return counts


def validate_sampler(state, num_envs):
    cursors = state['role_cursors']
    course = state['curriculum']
    if (state['training_profile'] != 'recovery-v3'
            or set(course) != {'stage', 'level', 'skill_levels', 'unlocks'}
            or set(cursors) != OLD_CURSORS.union(NEW_CURSORS)
            or any(type(i) is not int or i < 0 for i in cursors.values())
            or len(state['episode_ids']) != num_envs
            or any(type(i) is not int or i < -1 for i in state['episode_ids'])):
        raise ValueError('invalid recovery-v3 sampler')
    validate_config(course['skill_levels'], course['unlocks'])


def migrate_sampler(state, environment_config):
    """Expand only the authenticated V2/900 sampler; no RNG or episode draws."""
    if (state.get('schema') != 'a2-multiskill-environment-v1'
            or state.get('training_profile') != 'recovery-v2'
            or state.get('perception') != 'heuristic' or state.get('training_round') != 900
            or len(state['episode_ids']) != 4096 or set(state['role_cursors']) != OLD_CURSORS
            or any(c['stage'] != 'A' or c['level'] != 0 for c in (state['curriculum'], environment_config))):
        raise ValueError('expansion requires the V2 A/0 heuristic sampler at round 900')
    v2.validate_config(state['curriculum']['skill_levels'], state['curriculum']['unlocks'])
    result = deepcopy(state)
    result.update(training_profile='recovery-v3', curriculum=deepcopy(environment_config))
    result['episode_ids'].extend([-1] * 4000)
    result['role_cursors'].update(dict.fromkeys(NEW_CURSORS, 0))
    validate_sampler(result, 8096)
    return result


def _ground(rank, percent):
    """Distribute non-flat episodes evenly and advance the seed per terrain visit."""
    grounds = cases.ground_terrains('A', 0)
    previous = rank * percent // 100
    if (rank+1) * percent // 100 > previous:
        return grounds[1 + previous % 3], previous // 3
    return grounds[0], rank - previous


def _motion(role, index, levels, rng):
    schedule = None
    variant = 'pure'
    if role == 'BACKWARD':
        period, slot = divmod(index, 10)
        if slot < 5:
            direction, speed, rank = 'BACKWARD_SLOW', -.15, 5*period + slot
        elif slot < 7:
            direction, speed, rank = 'BACKWARD_MEDIUM', -.30, 2*period + slot-5
        else:
            direction, speed, rank = 'BACKWARD_FAST', -.50, 3*period + slot-7
        cmd = (speed, 0., 0.)
        key = 'BACKWARD_SLOW' if direction == 'BACKWARD_MEDIUM' else direction
        ground, visit = _ground(rank, levels[key]['rough_percent'])
    elif role in ('LATERAL', 'TURN'):
        period, slot = divmod(index//2, 5)
        direction = ('TURN_' if role == 'TURN' else '') + ('LEFT' if index % 2 == 0 else 'RIGHT')
        sign = 1 if index % 2 == 0 else -1
        if slot == 4:
            variant = 'assisted'
            cmd = (.20, .20*sign, 0.) if role == 'LATERAL' else (.20, 0., .50*sign)
            ground, visit = cases.terrain(), period
        else:
            cmd = (0., .25*sign, 0.) if role == 'LATERAL' else (0., 0., .50*sign)
            ground, visit = _ground(4*period + slot, levels[direction]['rough_percent'])
    elif role == 'FORWARD':
        cmd, direction = cases.COMMANDS[index % 2], role
        ground, visit = _ground(index//2, 30)
    elif role == 'COMPOUND':
        cmd, direction, variant = cases.COMMANDS[8 + index % 4], role, 'compound'
        ground, visit = cases.ground_terrains('A', 0)[index//4 % 4], index//16
    elif role == 'TRANSITION':
        # V2 levels 1 and 4 encode the two official reverse velocities.
        transition = dict(v2.initial_levels(), BACKWARD=1 if index//6 % 2 == 0 else 4)
        _, schedule = v2._transition(index, transition, rng)
        cmd, direction, variant = schedule[0]['command'], role, 'transition'
        ground, visit = cases.terrain(), index//12
    else:
        raise ValueError(f'unknown recovery-v3 role {role}')
    group = cases._group('FLAT' if ground['kind'] == 'flat' else 'ROUGH', ground, cmd)
    row = _draw(group, index, visit, rng)
    if schedule:
        row['motion_segments'] = schedule
    row['training_episode_steps'] = row['max_steps'] = schedule[-1]['end'] if schedule else rng.randint(300, 400)
    return row, direction, variant


def _draw(group, index, visit, rng):
    row = cases.case_from_group(group, index, suite='train', seed=rng.getrandbits(32))
    row['terrain']['terrain_seed'] = cases.training_seed_pool(group['terrain'])[visit % 8]
    row['resample_commands'] = False
    return row


def _stationary(role, index, rng):
    grounds = cases.ground_terrains('A', 0)
    platforms = cases.stop_terrains('A', 0)[len(grounds):]
    if role == 'STOP':
        cycle, slot = divmod(index, 4)
        if slot == 0:
            rank, terrains, commands = cycle, platforms, cases.COMMANDS[:2]
        else:
            rank, terrains, commands = 3*cycle + slot-1, grounds, cases.FREE_STOP_COMMANDS
        rank, mode = divmod(rank, 2)
        rank, command = divmod(rank, len(commands))
        visit, terrain = divmod(rank, len(terrains))
        group = cases._group('STOP', terrains[terrain], commands[command],
                             stop_mode=('instant', 'ramp_2s')[mode], fixed_pre_command=list(commands[command]))
        return _draw(group, index, visit, rng)
    cycle, slot = divmod(index, 20)
    if slot < 8:
        terrain, visit = grounds[2], cycle*8 + slot
    else:
        category, offset = divmod(slot-8, 3)
        visit = cycle*3 + offset
        if category == 3:
            visit, platform = divmod(visit, len(platforms))
            terrain = platforms[platform]
        else:
            terrain = grounds[(0, 1, 3)[category]]
    row = _draw(cases._group('STAND', terrain), index, visit, rng)
    row['training_episode_steps'] = row['max_steps'] = rng.randint(300, 400)
    return row


def _descent(index, level, unlocks, rng):
    if not unlocks['DOWN']:
        raise ValueError('recovery-v3 descent is locked')
    if unlocks['DOWN_LEVEL'] > level:
        index, harder = divmod(index, 2)
        if harder:
            level = unlocks['DOWN_LEVEL']
    rise, counts, speeds = cases.down_level(level)
    rank, near = divmod(index, 2) if level == 0 else (index, 1)
    rank, count = divmod(rank, len(counts))
    rank, speed = divmod(rank, len(speeds))
    visit, width = divmod(rank, len(cases.WIDTHS))
    terrain = cases.terrain('stairs', N=counts[count], rise=rise, width=cases.WIDTHS[width])
    row = _draw(cases._group('DOWN', terrain, (speeds[speed], 0., 0.)), index, visit, rng)
    if not near:
        row['spawn_x'] = counts[count]*terrain['run'] + rng.uniform(.15, .25)
    return row, level


def training_case(role, stage, level, rng, index, skill_levels, unlocks):
    rng = rng if rng is not None else random.Random(42)
    levels = initial_levels() if skill_levels is None else skill_levels
    unlocks = initial_unlocks() if unlocks is None else unlocks
    validate_config(levels, unlocks)
    direction, difficulty, variant = role, level, 'task'
    if stage == 'A' and role in ('FORWARD', 'BACKWARD', 'LATERAL', 'TURN', 'TRANSITION', 'COMPOUND'):
        row, direction, variant = _motion(role, index, levels, rng)
        difficulty = 4
    elif stage == 'A' and role in ('STOP', 'STAND'):
        row = _stationary(role, index, rng)
    elif role == 'DOWN' and stage == 'A':
        row, difficulty = _descent(index, level, unlocks, rng)
    else:
        # S1 ascent and the promoted B/C routes retain V2 training semantics.
        row = v2.training_case(role, stage, level, rng, index, None, unlocks)
        direction, difficulty = row['skill'], row['skill_level']
        if role in ('FLAT', 'ROUGH'):
            variant = 'compound' if direction == 'COMPOUND' else 'pure'
            if direction == 'BACKWARD':
                direction = 'BACKWARD_SLOW' if row['command'][0] == -.15 else 'BACKWARD_FAST'
    row.update(training_profile='recovery-v3', role=role, skill=direction, skill_level=difficulty,
               direction=direction, speed_band=','.join(f'{x:g}' for x in row['command']), variant=variant)
    row['case_sha256'] = cases.digest({k:v for k,v in row.items() if k != 'case_sha256'})
    return row
