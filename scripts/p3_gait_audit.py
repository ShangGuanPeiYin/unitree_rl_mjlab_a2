"""Counterfactual descent terms on archived poses. Contact is a geometric proxy."""
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from src.tasks.velocity.p3.active import ActiveFeet, components
from src.tasks.velocity.p3.course import DEFAULT, load_course
from src.tasks.velocity.p3.gait import FootTransfers
from src.tasks.velocity.p3.rewards import height_reward

OLD, NEW = [load_course(DEFAULT.with_name(f'height_{key}.json'))['height_reward']
            for key in ('descent', 'gait')]


def audit(model, poses, command, n, rise, mode=''):
    d = mujoco.MjData(model)
    feet, yaw = [], []
    for row in poses:
        d.qpos[:] = row[:19]
        mujoco.mj_forward(model, d)
        feet.append([d.site('robot/'+leg).xpos.copy() for leg in ('FL','FR','RL','RR')])
        m = d.xmat[model.body('robot/base_link').id]
        yaw.append(np.arctan2(m[3], m[0]))
    f = torch.tensor(np.array(feet), dtype=torch.float32)
    xyz = torch.tensor(poses[:, :3], dtype=torch.float32)
    if mode:
        xyz[:] = xyz[0].clone()
        f[:] = f[0].clone()
        n = 10
        xyz[:,0] = .9
        f[:,:,0] += .9-poses[0,0]
        f[:,:,2] = .032 + rise*((f[:,:,0]/.2).floor()+1)
        yaw = [0.]*len(f)
        if mode == 'tap':
            f[torch.arange(len(f))%8>=4, 0, 2] += .025
    prev = torch.zeros(1,4,dtype=torch.bool)
    state, gait = ActiveFeet(1,'cpu'), FootTransfers(1,'cpu')
    levels = torch.tensor([n])
    cmd = torch.tensor([[float(command), 0., 0.]])
    ticks = torch.zeros(1)
    vz = torch.zeros(1)
    rows = []
    for i in range(1,len(f)):
        foot = f[i:i+1]
        top = ((foot[...,0]/.2).floor()+1).clamp(0,n)*rise
        raw = (foot[...,2]-.032-top).abs() < .01
        load = raw & prev
        prev = raw
        v = (xyz[i]-xyz[i-1])*50
        c, s = np.cos(yaw[i]), np.sin(yaw[i])
        vel = torch.tensor([[c*v[0]+s*v[1], c*v[1]-s*v[0]]])
        omega = torch.tensor([(yaw[i]-yaw[i-1])*50],dtype=torch.float32)
        vz.lerp_(v[2:3], 1-np.exp(-.2))
        speed = (foot-f[i-1])[...,:2].norm(dim=2)*50
        active = torch.tensor([not n or 0 <= xyz[i,0] < .2*(n-1)])
        zone = torch.tensor([not n or (foot[...,0].min()<.2*(n-1) and foot[...,0].max()>=0)])
        shape = state.advance(gait, foot, raw, raw, top, zone, vel.norm(dim=1)>.05, speed, levels)
        depth = gait.depth
        valid = gait.step(foot,raw,load,top,levels,rise)
        state.landed(gait.depth>depth)
        ticks = (ticks+1)*(load.sum(1)<2)
        if not active or (not n and i<50):
            continue
        no = torch.tensor([False])
        args = (cmd,vel,omega,rise,vz,valid,load,ticks,speed,no,no)
        rec = {}
        for key,cfg,shaping in [('old',OLD,None),('new',NEW,shape)]:
            total = height_reward(cfg,*args,shaping=shaping)
            stationary = torch.exp(-cmd[:,0].square()/.04)
            track = cfg['tracking']*(torch.exp(-(vel-cmd[:,:2]).square().sum(1)/.04)-stationary)-.25*omega.square()
            under = (2-load.sum(1)).relu()*(ticks>=3)
            excess = (vel.norm(dim=1)-abs(command)-.08).relu()
            drop = (-vz-abs(command)*rise/.2-.12).relu()
            terms = components(cfg,track,speed,under,excess,drop,shape)
            if shaping is None:
                terms.update(tracking=.02*track,slip=-.02*cfg['slip']*(load*speed.square()).sum(1),
                             sticky=torch.zeros(1),swing=torch.zeros(1))
            terms['step'] = cfg['step']*valid.sum()
            torch.testing.assert_close(sum(terms.values()),total)
            rec[key] = {k:float(t)*50 for k,t in dict(**terms,total=total).items()}
        rows.append(rec)
    return {k:{t:round(float(np.mean([r[k][t] for r in rows])),4) for t in rows[0][k]}
            for k in ('old','new')}


if __name__ == '__main__':
    p = Path('logs/a2_v10/p3_height_descent_omni100/H100')
    v = Path('logs/user_videos')
    model = mujoco.MjModel.from_binary_path(str(p/'scene.mjb'))
    flat = torch.load(v/'P3_height_H100/flat0.pt',weights_only=False)[0]['trajectory'].numpy()
    results = {m or 'R100':audit(model,flat,-.45,0,.04,m) for m in ('','tap','stop')}
    clip = torch.load(p/'replay_000275.pt',weights_only=False)[10]
    results['R275'] = audit(model,clip['trajectory'].numpy(),float(clip['command'][0]),10,.1)
    p = v/'P3_flight10_R375'
    report = json.loads((p/'report.json').read_text())
    idx = next(i for i,row in report.items() if row['levels']==10 and row['physical'])
    poses = np.load(p/'frames.npy',mmap_mode='r')[:report[idx]['duration'],int(idx)]
    results['R375_'+idx] = audit(mujoco.MjModel.from_binary_path(str(p/'model.mjb')),poses,
                                float(np.load(p/'initial.npz')['cmd'][int(idx),0]),10,.2)
    print(json.dumps(results,indent=2))
    assert results['R100']['new']['total'] > max(r['new']['total'] for k,r in results.items() if k!='R100')
