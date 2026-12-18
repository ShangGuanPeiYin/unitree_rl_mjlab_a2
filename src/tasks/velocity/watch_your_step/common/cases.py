import copy
import hashlib
import json
import math
import random
from collections import Counter

PROTOCOL = 'a2-watch-your-step-cases-v1'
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


def _group(task, t, command=(0.,0.,0.), **extra):
    row = dict(task=task, terrain=copy.deepcopy(t), command=list(command),
               stop_mode='none', encoding='G', speed=float(command[0]))
    row.update(extra)
    row['group_id'] = digest(row)
    return row


def terrain_seed(suite, group_id, index, seed=42):
    if suite not in STREAMS:
        raise ValueError('unknown geometry stream')
    # Disjoint high bits enforce split separation even if the low hash collides.
    low = int(digest(dict(protocol=PROTOCOL,group=group_id,index=int(index),
                          seed=int(seed)))[:14],16)
    return (STREAMS[suite] << 56) | low


def training_seed_pool(t):
    """Use more seeds on target gravel and small pools for its warm-up tiers."""
    template = {k:t[k] for k in ('kind','N','rise','run','amplitude','slope_deg')}
    count=8
    if t.get('gravel'):
        template.update(gravel=True,density=t.get('gravel_density',.28))
        count=32 if template['density']==.28 else 4
    key = digest(template)
    return tuple(terrain_seed('train',key,i,42) for i in range(count))


def short_training_stop(case):
    return (case['task'] == 'STOP' and case.get('suite') == 'train'
            and not case.get('full_stop', False))


def max_steps(case):
    task, t = case['task'], case['terrain']
    command = case.get('command',(case.get('speed',0.),0.,0.))
    decel = 2. if case.get('stop_mode') in ('ramp_2s','mixed') else 0.
    if task in ('FLAT','ROUGH','STAND'):
        seconds = 20.
    elif task == 'STOP':
        seconds = 10. + decel + 20. + 5.
    elif task == 'UP':
        seconds = (t['N']*t['run'] + 2.1 + case.get('post_walk_m', 0.)) / abs(command[0]) + 15.
        if t.get('landing_length'):
            seconds += (3. + t['landing_length']) / abs(command[0])
        if case.get('post_walk_m'):
            seconds += decel + 20.
    elif task == 'DOWN':
        seconds = (t['N']*t['run'] + 1.8) / abs(command[0]) + 15.
    elif task == 'CHAIN':
        # Chain starts at -12m and returns there, top stop is x_top+1.2.
        distance = 13.2 + t['N']*t['run']
        seconds = distance/abs(command[0]) + distance/abs(case['down_speed'])
        seconds += 2*15. + 2*20. + 2*decel
    else:
        raise ValueError(f'unknown task {task}')
    if case.get('bottom_walk_m'):
        # Include the full bridge crossing, both walking tails and both stops.
        flight = t['N']*t['run'] + t.get('landing_length', 0.)
        descent = (flight + 18. + case['bottom_walk_m']) / abs(case['down_speed']) + 40.
        ascent = (flight + 9.) / abs(command[0]) + 40. if task == 'CHAIN' else 0.
        seconds = ascent + descent
    if case.get('restart_m'):
        seconds += case['restart_m']/max(abs(command[0]), .01) + 5.
    return math.ceil(seconds/DT) + (0 if task in ('FLAT','ROUGH','STOP','STAND') else 1)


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
    if task == 'UP' and t.get('landing_length'):
        row['spawn_x'] -= 3.
    if row.get('bottom_walk_m'):
        front = t['N']*t['run'] + t.get('landing_length', 0.)
        if task == 'CHAIN':
            row['spawn_x'] = -4. + rng.uniform(-.1,.1)
        else:
            row['spawn_x'] = front + (13. if t.get('through') else 1.) + rng.uniform(-.05,.05)
    if task == 'STOP':
        templates = ((.3,0.,0.),(.6,0.,0.)) if t['kind']=='platform' else FREE_STOP_COMMANDS
        pre = row.get('fixed_pre_command', row['command'])
        row['pre_command'] = list(pre)
        row['command'] = list(pre)
        row['speed'] = float(pre[0])
        row['stratum_id'] = digest(list(pre))
    if task == 'CHAIN' and not row.get('bottom_walk_m'):
        row['stop_mode'] = 'instant' if index % 2 == 0 else 'ramp_2s'
        row['stratum_id'] = row['stop_mode']
    row['max_steps'] = max_steps(row)
    if suite != 'train':
        # Evaluation never derives corruption from a checkpoint's training
        # round.  Pressure suites override these frozen, ideal defaults.
        row['perception'] = dict(delay_control_steps=0,xy_drift=[0.,0.],z_drift=0.,
                                 dropout=0.,map_seed=t['terrain_seed'])
    row['case_sha256'] = digest(row)
    return row


EVAL_BATCH = 200


def evaluation_pools(manifest):
    # Equal horizons bound padding. Keep expensive heightfield atlases separate.
    pools = {}
    for case in manifest:
        key = (case['max_steps'], case['terrain']['kind'])
        pools.setdefault(key, []).append(case)
    return list(pools.values())


def manifest_summary(manifest, batch_size=EVAL_BATCH):
    if not 1 <= batch_size <= EVAL_BATCH:
        raise ValueError("invalid evaluation batch size")
    effective = sum(c['max_steps'] for c in manifest)
    physical = sum(len(batch) * max(c['max_steps'] for c in batch)
                   for rows in evaluation_pools(manifest)
                   for start in range(0, len(rows), batch_size)
                   for batch in (rows[start:start+batch_size],))
    return dict(cases=len(manifest),groups=len({c['group_id'] for c in manifest}),
                per_task=dict(Counter(c['task'] for c in manifest)),
                max_effective_samples=effective,max_physical_samples=physical,
                max_padding_samples=physical-effective,evaluation_batch_size=batch_size,
                retries_charge_additional_samples=True,
                manifest_sha256=digest(manifest))
