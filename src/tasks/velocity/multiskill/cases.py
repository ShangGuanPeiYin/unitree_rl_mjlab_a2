"""R4 immutable cases, independent geometry streams and bounded curricula.

Case seeds identify initial state; terrain seeds independently identify actual
collision geometry.  The original S1 upstairs cases are embedded verbatim.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import Counter

PROTOCOL = 'a2-multiskill-r4-cases-v1'
DT = .02
WIDTHS = (.8, 1.2, 4.)
FINAL_UP_WIDTHS = (.8, 1., 1.2, 1.6, 2.4, 3.2, 4.)
UP_SPEEDS = (.3, .5, .6)
DOWN_SPEEDS = (-.15, -.3, -.5)
COMMANDS = ((.3,0.,0.),(.6,0.,0.),(-.15,0.,0.),(-.5,0.,0.),
            (0.,.25,0.),(0.,-.25,0.),(0.,0.,.5),(0.,0.,-.5),
            (.3,.2,.3),(.3,-.2,-.3),(-.3,.2,-.3),(-.3,-.2,.3))
FREE_STOP_COMMANDS = ((.6,0.,0.),(-.5,0.,0.),(0.,.25,0.),(0.,0.,.5))
STAGES = ('A','B','C')
STREAMS = {'train': 1, 'dev': 2, 'final': 3, 'qualification': 4, 'diagnostic': 5,
           'quick': 6, 'sentinel': 7, 'pressure_dev': 8, 'pressure_final': 9}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def terrain(kind='flat', **kwargs):
    out = dict(kind=kind, N=0, rise=.2, run=.2, width=4., height=0.,
               amplitude=0., slope_deg=0., terrain_seed=0)
    out.update(kwargs)
    if out['kind'] in ('stairs', 'chain'):
        out['height'] = out['N'] * out['rise']
    return out


def down_level(level):
    levels = ((.08,(2,4),(-.15,)),(.12,(4,8),(-.15,-.3)),
              (.16,(10,20),DOWN_SPEEDS),(.2,(10,20,40),DOWN_SPEEDS))
    if type(level) is not int or not 0 <= level < len(levels):
        raise ValueError('down level must be 0..3')
    return levels[level]


def ground_terrains(stage='C', level=3):
    if stage not in STAGES:
        raise ValueError('unknown curriculum stage')
    if stage == 'A':
        amplitudes, slope = (.02,), 3.
    elif stage == 'B' and level == 1:
        amplitudes, slope = (.02,.04), 6.
    else:
        amplitudes, slope = (.02,.04,.08), 10.
    return ([terrain('flat')] + [terrain('rough', amplitude=a) for a in amplitudes]
            + [terrain('slope', slope_deg=s) for s in (slope,-slope)])


def stop_terrains(stage='C', level=3):
    return ground_terrains(stage, level) + [terrain('platform',width=w,height=h)
            for w in WIDTHS for h in (2.,4.,8.)]


def _group(task, t, command=(0.,0.,0.), **extra):
    row = dict(task=task, terrain=copy.deepcopy(t), command=list(command),
               stop_mode='none', encoding='G', speed=float(command[0]))
    row.update(extra)
    row['group_id'] = digest(row)
    return row


def _up_groups(suite):
    result = []
    for w in FINAL_UP_WIDTHS if suite == 'final' else WIDTHS:
        for n in (10,20,40):
            for v in UP_SPEEDS:
                legacy = dict(task='S_ROUTE',speed=v,stop_mode='top',width=w,
                              encoding='G',stairs=n)
                row = _group('UP',terrain('stairs',N=n,width=w), (v,0.,0.),
                             stop_mode='top',legacy_group=legacy)
                # Preserve the original S1 evaluation group identifier.
                row['group_id'] = digest(legacy)
                result.append(row)
    return result


def groups(suite='dev', stage='C', level=3):
    if suite not in ('dev','final','qualification') or stage not in STAGES:
        raise ValueError('unknown suite/stage')
    if suite == 'qualification':
        return qualification_groups()
    if suite == 'final':
        stage, level = 'C', 3
    if stage == 'A':
        level = 0
    rise, ns, speeds = down_level(level)
    out = _up_groups(suite)
    out += [_group('DOWN',terrain('stairs',N=n,rise=rise,width=w),(v,0.,0.))
            for w in WIDTHS for n in ns for v in speeds]
    for t in ground_terrains(stage,level):
        task = 'FLAT' if t['kind'] == 'flat' else 'ROUGH'
        out.extend(_group(task,t,c) for c in COMMANDS)
    for t in stop_terrains(stage,level):
        out.extend(_group('STOP',t,stop_mode=m) for m in ('instant','ramp_2s'))
        out.append(_group('STAND',t))
    if stage == 'C':
        out += [_group('CHAIN',terrain('chain',N=n,width=w,amplitude=.08),
                       (v,0.,0.),down_speed=dv,stop_mode='mixed')
                for w in WIDTHS for n in (10,20,40)
                for v,dv in zip(UP_SPEEDS,DOWN_SPEEDS)]
    if stage == 'C':
        expected = 234 if suite == 'final' else 198
        if len(out) != expected:
            raise AssertionError(f'R3 matrix changed: {len(out)} != {expected}')
    if len({g['group_id'] for g in out}) != len(out):
        raise AssertionError('duplicate group identity')
    return out


def qualification_domain(case):
    task, kind = case['task'], case['terrain']['kind']
    if task == 'UP':
        return 'S1/up'
    if kind not in ('flat','platform'):
        return None
    action = 'walk' if task == 'FLAT' else 'stand' if task == 'STAND' else (
        'stop:' + case['stop_mode'] if task == 'STOP' else None)
    return f'ETH/{kind}/{action}' if action else None


def qualification_groups():
    out = _up_groups('dev')
    terrains = [terrain('flat')] + [terrain('platform',width=w,height=h)
                for w in WIDTHS for h in (2.,4.,8.)]
    for t in terrains:
        for v in (.15,.3,.6):
            out.append(_group('FLAT',t,(v,0.,0.),qualification=True))
            for m in ('instant','ramp_2s'):
                out.append(_group('STOP',t,(v,0.,0.),stop_mode=m,
                                  fixed_pre_command=[v,0.,0.],qualification=True))
        out.append(_group('STAND',t,qualification=True))
    for row in out:
        row['qualification_domain'] = qualification_domain(row)
    return out


def terrain_seed(suite, group_id, index, seed=42):
    if suite not in STREAMS:
        raise ValueError('unknown geometry stream')
    # Disjoint high bits enforce split separation even if the low hash collides.
    low = int(digest(dict(protocol=PROTOCOL,group=group_id,index=int(index),
                          seed=int(seed)))[:14],16)
    return (STREAMS[suite] << 56) | low


def training_seed_pool(t):
    """Eight compiled training geometries per template; width is reset-local."""
    template = {k:t[k] for k in ('kind','N','rise','run','amplitude','slope_deg')}
    key = digest(template)
    return tuple(terrain_seed('train',key,i,42) for i in range(8))


def max_steps(case):
    task, t = case['task'], case['terrain']
    command = case.get('command',(case.get('speed',0.),0.,0.))
    decel = 2. if case.get('stop_mode') in ('ramp_2s','mixed') else 0.
    if task in ('FLAT','ROUGH','STAND'):
        seconds = 20.
    elif task == 'STOP':
        seconds = 10. + decel + 20. + 5.
    elif task == 'UP':
        seconds = (t['N']*t['run'] + 2.1) / abs(command[0]) + 15.
    elif task == 'DOWN':
        seconds = (t['N']*t['run'] + 1.8) / abs(command[0]) + 15.
    elif task == 'CHAIN':
        # Chain starts at -12m and returns there, top stop is x_top+1.2.
        distance = 13.2 + t['N']*t['run']
        seconds = distance/abs(command[0]) + distance/abs(case['down_speed'])
        seconds += 2*15. + 2*20. + 2*decel
    else:
        raise ValueError(f'unknown task {task}')
    return math.ceil(seconds/DT) + (0 if task in ('FLAT','ROUGH','STOP','STAND') else 1)


def legacy_up_case(group, suite='final', index=0, seed=42):
    legacy = dict(group['legacy_group'])
    gid = digest(legacy)
    identity = dict(protocol='a2-s1-stairs-evaluation-v1',suite=suite,
                    evaluation_seed=int(seed),group=gid,index=int(index))
    case_seed = int(digest(identity)[:16],16)
    rng = random.Random(case_seed)
    row = dict(legacy,group_id=gid,**identity,seed=case_seed,course='D2',
               spawn_x=-1.+rng.uniform(-.1,.1),
               initial_joint_offsets=[rng.uniform(-.01,.01) for _ in range(12)],
               spawn_y=0.,yaw=0.,roll=0.,pitch=0.,clearance=.4,
               initial_linear_velocity=[0.]*3,initial_angular_velocity=[0.]*3,
               initial_joint_velocity=[0.]*12)
    from ..v10.cases import max_steps as legacy_max_steps
    row['max_steps'] = legacy_max_steps(row)
    row['case_sha256'] = digest(row)
    return row


def case_from_group(group, index=0, *, suite='dev', seed=42):
    row = copy.deepcopy(group)
    identity = dict(protocol=PROTOCOL,suite=suite,evaluation_seed=int(seed),
                    group=group['group_id'],index=int(index))
    state_seed = int(digest(identity)[:16],16)
    rng = random.Random(state_seed)
    t, task = row['terrain'], row['task']
    t['terrain_seed'] = terrain_seed(suite,group['group_id'],index,seed)
    row.update(identity,seed=state_seed,spawn_y=0.,spawn_yaw=0.,yaw=0.,
               clearance=.4,initial_joint_offsets=[rng.uniform(-.01,.01) for _ in range(12)])
    row['spawn_x'] = (-1.+rng.uniform(-.1,.1) if task == 'UP' else
                      t['N']*t['run']+1.+rng.uniform(-.05,.05) if task == 'DOWN' else
                      -12.+rng.uniform(-.05,.05) if task == 'CHAIN' else
                      1.+rng.uniform(-.05,.05) if t['kind']=='platform' else rng.uniform(-.1,.1))
    if task == 'UP' and 'legacy_group' in group:
        legacy = legacy_up_case(group, 'final' if suite=='final' else 'dev',index,seed)
        row.update(legacy_case=legacy,spawn_x=legacy['spawn_x'],
                   initial_joint_offsets=legacy['initial_joint_offsets'])
    if task == 'STOP':
        templates = ((.3,0.,0.),(.6,0.,0.)) if t['kind']=='platform' else FREE_STOP_COMMANDS
        pre = row.get('fixed_pre_command', templates[index % len(templates)])
        row['pre_command'] = list(pre)
        row['command'] = list(pre)
        row['speed'] = float(pre[0])
        row['stratum_id'] = digest(list(pre))
    if task == 'CHAIN':
        row['stop_mode'] = 'instant' if index % 2 == 0 else 'ramp_2s'
        row['stratum_id'] = row['stop_mode']
    row['max_steps'] = max_steps(row)
    if task == 'UP' and 'legacy_case' in row:
        row['max_steps'] = row['legacy_case']['max_steps']
    if suite != 'train':
        # Evaluation never derives corruption from a checkpoint's training
        # round.  Pressure suites override these frozen, ideal defaults.
        row['perception'] = dict(delay_control_steps=0,xy_drift=[0.,0.],z_drift=0.,
                                 dropout=0.,map_seed=t['terrain_seed'])
    row['case_sha256'] = digest(row)
    return row


def build_manifest(suite='dev', *, stage='C', level=3, replicas=None, seed=42):
    n = (100 if suite=='final' else 20) if replicas is None else int(replicas)
    if n <= 0:
        raise ValueError('positive replica count required')
    return [case_from_group(g,i,suite=suite,seed=seed)
            for g in groups(suite,stage,level) for i in range(n)]


def sample_command(rng):
    u = rng.random()
    if u < .25: return [rng.uniform(.15,.6),0.,0.]
    if u < .40: return [rng.uniform(-.5,-.15),0.,0.]
    if u < .55: return [0.,rng.choice((-1,1))*rng.uniform(.1,.25),0.]
    if u < .70: return [0.,0.,rng.choice((-1,1))*rng.uniform(.2,.5)]
    return [rng.uniform(-.5,.6),rng.uniform(-.25,.25),rng.uniform(-.5,.5)]


def training_case(role, stage='A', level=0, rng=None, index=0, *, training_profile='legacy',
                  training_round=0, motor_level=0, skill_levels=None, unlocks=None, dedicated_stop=False):
    if training_profile == 'recovery-v3':
        from .curriculum_v3 import training_case as v3_case
        return v3_case(role, stage, level, rng, index, skill_levels, unlocks)
    if training_profile == 'recovery-v2':
        from .curriculum_v2 import training_case as v2_case
        return v2_case(role, stage, level, rng, index, skill_levels, unlocks)
    if training_profile not in ('legacy', 'recovery-v1') or motor_level not in (0, 1):
        raise ValueError('invalid training profile or motor level')
    if training_profile == 'recovery-v1':
        return recovery_case(role, stage, level, rng, index, training_round, motor_level)
    rng = rng or random.Random(42)
    draw = rng.random()
    w = .8 if draw < .2 else 4. if draw < .4 else rng.uniform(.8,4.)
    if role == 'UP':
        g = _group(role,terrain('stairs',N=rng.choice((10,20,40)),width=w),
                   (rng.choice(UP_SPEEDS),0.,0.),stop_mode='top')
        g['legacy_group'] = dict(task='S_ROUTE',speed=g['speed'],stop_mode='top',
                                width=w,encoding='G',stairs=g['terrain']['N'])
    elif role == 'DOWN':
        rise, ns, speeds = down_level(0 if stage=='A' else level)
        g = _group(role,terrain('stairs',N=rng.choice(ns),rise=rise,width=w),
                   (rng.choice(speeds),0.,0.))
    elif role in ('FLAT','ROUGH'):
        options = ground_terrains(stage,level)
        t = options[0] if role=='FLAT' else rng.choice(options[1:])
        g = _group(role,t,sample_command(rng))
    elif role in ('STOP','STAND'):
        category = index % 3
        t = (terrain('flat') if category==0 else
             rng.choice(ground_terrains(stage,level)[1:]) if category==1 else
             terrain('platform',width=w,height=rng.choice((2.,4.,8.))))
        actual = 'STAND' if role=='STAND' or (not dedicated_stop and rng.random()<.2) else 'STOP'
        g = _group(actual,t,stop_mode=rng.choice(('instant','ramp_2s')) if actual=='STOP' else 'none')
        if actual=='STOP':
            g['fixed_pre_command'] = [rng.uniform(.15,.6),0.,0.] if t['kind']=='platform' else sample_command(rng)
    elif role == 'CHAIN':
        if stage != 'C': raise ValueError('CHAIN belongs to stage C')
        v,dv = rng.choice(tuple(zip(UP_SPEEDS,DOWN_SPEEDS)))
        g = _group(role,terrain('chain',N=rng.choice((10,20,40)),width=w,amplitude=.08),
                   (v,0.,0.),down_speed=dv,stop_mode=rng.choice(('instant','ramp_2s')))
    else:
        raise ValueError(f'unknown training role {role}')
    row = case_from_group(g,index,suite='train',seed=rng.getrandbits(32))
    # Evaluation commands stay fixed; only training movement commands resample.
    row['resample_commands'] = role in ('FLAT','ROUGH')
    if row['resample_commands']:
        row['command_schedule'] = [list(row['command'])] + [sample_command(rng) for _ in range(4)]
    row['terrain']['terrain_seed'] = training_seed_pool(row['terrain'])[index % 8]
    row['case_sha256'] = digest({k:v for k,v in row.items() if k!='case_sha256'})
    return row


def recovery_case(role, stage, level, rng, index, training_round, motor_level):
    """Training-only motor lessons; all frozen evaluation cases stay unchanged."""
    rng = rng or random.Random(42)
    foundation = stage == 'A' and motor_level == 0
    sampled_role = 'FLAT' if foundation and role in ('DOWN', 'ROUGH') else role
    row = training_case(sampled_role, stage, level, rng, index)
    if row['task'] in ('FLAT', 'ROUGH'):
        commands = COMMANDS[:8] if foundation else COMMANDS
        # Separate direction lessons with full command magnitudes. Each lane
        # keeps its command until reset, including the short initial warmup.
        command = list(commands[index % len(commands)])
        if foundation and role == 'DOWN':
            command = list(COMMANDS[2 + index % 2])
        row.update(command=command, speed=command[0], resample_commands=False)
        row.pop('command_schedule', None)
    if row['task'] in ('FLAT', 'ROUGH', 'STAND'):
        # True fresh episodes of differing lengths, never fabricated elapsed
        # clocks or uncharged physics warmup. New draws also prevent resync.
        row['training_episode_steps'] = rng.randint(240, 400)
        row['max_steps'] = row['training_episode_steps']
    if row['task'] == 'DOWN' and stage == 'A' and index % 2 == 0:
        row['spawn_x'] = row['terrain']['N'] * row['terrain']['run'] + rng.uniform(.15, .25)
    row.update(training_profile='recovery-v1', motor_level=motor_level)
    row['case_sha256'] = digest({k:v for k,v in row.items() if k != 'case_sha256'})
    return row


def manifest_summary(manifest, batch_size=20):
    if not 1 <= batch_size <= 20:
        raise ValueError('evaluation batch size must be 1..20')
    grouped = {}
    for case in manifest:
        grouped.setdefault(case['group_id'], []).append(case)
    effective = sum(c['max_steps'] for c in manifest)
    physical = sum(len(batch) * max(c['max_steps'] for c in batch)
                   for rows in grouped.values()
                   for start in range(0, len(rows), batch_size)
                   for batch in (rows[start:start+batch_size],))
    return dict(cases=len(manifest),groups=len({c['group_id'] for c in manifest}),
                per_task=dict(Counter(c['task'] for c in manifest)),
                max_effective_samples=effective,max_physical_samples=physical,
                max_padding_samples=physical-effective,evaluation_batch_size=batch_size,
                retries_charge_additional_samples=True,
                manifest_sha256=digest(manifest))
