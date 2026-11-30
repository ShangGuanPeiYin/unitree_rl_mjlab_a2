"""Compact CPU-only causal evidence; no elevation maps in the sixteen-round ring."""
from __future__ import annotations

from collections import deque
import hashlib

import torch

from .fpm import TASKS, episode_split, label_trajectory, semantic_task


def _cpu(value):
    return value.detach().cpu().clone()


class CompactRing:
    def __init__(self, rounds=16, horizon=48):
        self.capacity = int(rounds)*int(horizon)
        self.frames = deque(maxlen=self.capacity)
        self.total_frames = 0
        self.split_cache = {}

    def clear(self):
        self.frames.clear()
        self.split_cache.clear()

    def append(self, snapshot, events, *, policy_version, perception_version):
        n = len(snapshot['proprio'])
        if snapshot['proprio'].shape != (n,45):
            raise ValueError('ring stores raw 45-dimensional proprioception only')
        fields = ('proprio','base_position','yaw','episode_id','physics_step_id','request',
                  'terrain_seed','initial_seed','history_steps')
        row = {key:_cpu(snapshot[key]) for key in fields}
        row['support_xy'] = _cpu(snapshot['support_xy'])
        task = [semantic_task(t,p) for t,p in zip(snapshot['task'],snapshot['phase'])]
        row['task'] = torch.tensor([TASKS.index(t) for t in task],dtype=torch.uint8)
        version = int.from_bytes(hashlib.sha256(str(perception_version).encode()).digest()[:7],'big')
        row['version'] = torch.full((n,),version,dtype=torch.long)
        row['policy_version'] = int(policy_version)
        split = snapshot.get('geometry_split')
        if split is None:
            pool = snapshot.get('terrain_pool_index',torch.full((n,),-1))
            pool = torch.as_tensor(pool).cpu()
            values=[]
            for i,seed in enumerate(row['initial_seed'].tolist()):
                if int(pool[i]) >= 0:
                    values.append(int(pool[i]) % 8 >= 6)
                else:
                    if seed not in self.split_cache:
                        self.split_cache[seed] = episode_split(seed)
                    values.append(self.split_cache[seed])
            split = torch.tensor(values,dtype=torch.bool)
        row['validation'] = torch.as_tensor(split).bool().cpu().clone()
        row['events'] = {k:_cpu(v) for k,v in (events or {}).items()}
        if self.frames and not (row['physics_step_id'] > self.frames[-1]['physics_step_id']).all():
            raise ValueError('recorded physical state was repeated or reordered')
        self.frames.append(row)
        self.total_frames += 1

    def report(self):
        size = sum(v.numel()*v.element_size() for row in self.frames for v in row.values()
                   if isinstance(v,torch.Tensor))
        size += sum(v.numel()*v.element_size() for row in self.frames
                    for v in row['events'].values())
        return dict(frames=len(self.frames), capacity_frames=self.capacity,
                    full=len(self.frames)==self.capacity, cpu_bytes=size,
                    total_recorded_frames=self.total_frames)

    def dataset(self):
        if len(self.frames) < 6:
            return None
        rows=list(self.frames)
        keys=('proprio','base_position','yaw','episode_id','physics_step_id','request',
              'version','task','validation','history_steps','initial_seed','terrain_seed','support_xy')
        data={key:torch.stack([r[key] for r in rows]) for key in keys}
        tmax,n=data['episode_id'].shape
        event_step=torch.zeros(tmax,n,4,dtype=torch.long)
        event_position=torch.zeros(tmax,n,4,3)
        event_episode=torch.full((tmax,n,4),-1,dtype=torch.long)
        times=data['physics_step_id'][:,0].contiguous()
        if not torch.equal(data['physics_step_id'],times[:,None].expand(-1,n)):
            raise ValueError('vector worlds must share the physical control clock')
        for row in rows:
            ev=row['events']
            if not ev or not len(ev.get('world',())):
                continue
            first=ev['first_step'].long()
            source=torch.searchsorted(times,first,right=False)-1
            valid=(source>=0)&(source<tmax)
            j=source[valid];world=ev['world'][valid].long();foot=ev['foot'][valid].long()
            if (world<0).any() or (world>=n).any() or (foot<0).any() or (foot>=4).any():
                raise ValueError('invalid physical touchdown world/foot')
            event_step[j,world,foot]=first[valid]
            event_position[j,world,foot]=ev['position'][valid]
            event_episode[j,world,foot]=ev['episode_id'][valid]
        target=label_trajectory(position=data['base_position'],yaw=data['yaw'],
            episode=data['episode_id'],request=data['request'],version=data['version'],
            physics_step=data['physics_step_id'],event_step=event_step,
            event_position=event_position,event_episode=event_episode)
        available=target['event_mask'].any(-1)&(data['history_steps']>=4)
        available[:4]=False
        for offset in range(1,5):
            available[offset:] &= data['episode_id'][offset:]==data['episode_id'][:-offset]
        ids=available.nonzero()
        if not len(ids):
            return None
        return EvidenceDataset(data,target,ids)


class EvidenceDataset:
    def __init__(self,data,target,ids):
        self.data,self.target,self.ids=data,target,ids
        self.validation=data['validation'][ids[:,0],ids[:,1]]
        self.task=data['task'][ids[:,0],ids[:,1]].long()

    def __len__(self):
        return len(self.ids)

    def batch(self, indices, device='cpu'):
        selected=self.ids[indices]
        t,n=selected[:,0],selected[:,1]
        history=self.data['proprio'][t[:,None]+torch.arange(-4,1)[None],n[:,None]]
        target={k:v[t,n].to(device) for k,v in self.target.items()}
        return history.to(device),target,self.task[indices].to(device)

    def counts(self,indices):
        result={}
        selected=self.ids[indices];t,n=selected[:,0],selected[:,1]
        for task,name in enumerate(TASKS):
            use=self.task[indices]==task
            result[name]=dict(rows=int(use.sum()),
                positive=self.target['xy_mask'][t[use],n[use]].sum(0).tolist(),
                complete=self.target['complete_window'][t[use],n[use]].sum(0).tolist(),
                negative=(self.target['event_mask'][t[use],n[use]] &
                          ~self.target['xy_mask'][t[use],n[use]]).sum(0).tolist())
        return result

    def select(self,generator,max_train=500000):
        train=(~self.validation).nonzero().flatten()
        validation=self.validation.nonzero().flatten()
        if len(train)>max_train:
            train=train[torch.randperm(len(train),generator=generator)[:max_train]]
        return train,validation


def sufficient_validation(counts,active_tasks):
    missing=[]
    for task in active_tasks:
        name='STOP' if task=='STAND' else task
        row=counts.get(name,{})
        for foot in range(4):
            if name=='STOP':
                if row.get('negative',[0]*4)[foot]<200:
                    missing.append(f'{name}/{foot}/negative')
            else:
                if row.get('positive',[0]*4)[foot]<200:
                    missing.append(f'{name}/{foot}/positive')
                if row.get('complete',[0]*4)[foot]<200:
                    missing.append(f'{name}/{foot}/window')
    return dict(sufficient=not missing,missing=missing,counts=counts)
