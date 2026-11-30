"""Round-boundary FPM fits, bounded shadow evidence, atomic perception swaps."""
from __future__ import annotations

import copy
from collections import defaultdict,deque

import torch

from .fpm import FootPredictor, TASKS, semantic_task, tensor_digest
from .fpm_data import CompactRing,sufficient_validation
from .fpm_training import fit_predictor,predictor_metrics,publication_gate


def tree_to(value,device):
    if isinstance(value,torch.Tensor):
        return value.detach().to(device).clone()
    if isinstance(value,dict):
        return {k:tree_to(v,device) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return type(value)(tree_to(v,device) for v in value)
    return copy.deepcopy(value)


def tree_cat(values):
    first=values[0]
    if isinstance(first,torch.Tensor):return torch.cat(values,0)
    if isinstance(first,dict):return {k:tree_cat([v[k] for v in values]) for k in first}
    if isinstance(first,list):return sum(values,[])
    if any(v!=first for v in values):raise ValueError('incompatible shadow snapshot metadata')
    return first


class PerceptionSupervisor:
    def __init__(self,model,seed):
        self.model=model
        self.rng=torch.Generator().manual_seed(seed+104729)
        self.ring=CompactRing()
        self.shadows=defaultdict(lambda:deque(maxlen=4096//len(TASKS)))
        self.reference=None
        self.curriculum=None
        self.rounds_in_context=0
        self.last_publication=0
        self.first_alpha_one_round=None
        self.last_fit_request=-1
        self.ring_peak_steps=0
        self.evidence_ready=model.perception_arm!='fpm'
        self.evidence_pending=True
        self.fit_count=self.shadow_count=0
        self.last_report={}
        self.active_tasks=set()
        self.fit_pending=False
        self.curriculum_fit_due=True
        self.steps_seen=0
        self.rollout_perception=None

    def clear(self,reason):
        self.ring.clear();self.shadows.clear();self.rounds_in_context=0
        self.evidence_pending=True
        self.active_tasks.clear()
        if reason=='curriculum':
            self.ring_peak_steps=0;self.fit_count=self.shadow_count=0
            self.evidence_ready=self.model.perception_arm!='fpm'
            self.curriculum_fit_due=True

    def before_rollout(self,env,number):
        curriculum=env.state_dict().get('curriculum')
        if self.curriculum is not None and curriculum!=self.curriculum:
            self.clear('curriculum')
        self.curriculum=copy.deepcopy(curriculum)
        if hasattr(env,'set_training_round'):
            env.set_training_round(number)
        env.configure_perception(self.model.perception_state())
        self.rollout_perception=self.model.checkpoint_metadata()

    def capture(self,env):
        snap=env.fpm_snapshot()
        for task in snap['task']:
            self.active_tasks.update(TASKS if task=='CHAIN' else ('STOP',) if task in ('STOP','STAND') else (task,))
        groups=defaultdict(list)
        for index,(task,phase) in enumerate(zip(snap['task'],snap['phase'])):
            groups[semantic_task(task,phase)].append(index)
        # Deterministic rotation, no mutation of policy or simulator RNG.
        for task,ids in groups.items():
            if not ids:continue
            offset=self.steps_seen%len(ids)
            chosen=(ids[offset:]+ids[:offset])[:2]
            for index in chosen:
                shadow=env.shadow_snapshot(torch.tensor([index],device=env.device))
                self.shadows[task].append(tree_to(shadow,'cpu'))
        self.steps_seen+=1
        return snap

    def record(self,snapshot,info,number):
        if self.rollout_perception is None:
            raise RuntimeError('configure the immutable rollout perception before recording')
        version=(self.rollout_perception,self.curriculum)
        if self.model.perception_arm=='fpm':
            self.ring.append(snapshot,info.get('touchdown_events'),policy_version=number,
                             perception_version=version)
            self.ring_peak_steps=max(self.ring_peak_steps,len(self.ring.frames))

    @torch.no_grad()
    def shadow_gate(self,env,predictor,alpha):
        active=sorted(self.active_tasks)
        if not active or any(not self.shadows[task] for task in active):
            return dict(passed=False,reason='insufficient_shadow',samples=0)
        device=next(self.model.parameters()).device
        changes=[];kl=[]
        previous_alpha=self.model.alpha
        per_task=min(len(self.shadows[task]) for task in active)
        for task in active:
            saved_rows=list(self.shadows[task])[-per_task:]
            for start in range(0,len(saved_rows),256):
                saved=tree_cat(saved_rows[start:start+256])
                snapshot=tree_to(saved,device)
                # The snapshot contains the actual same-state actor fields.
                obs=snapshot.get('obs',snapshot.get('observation',snapshot))
                old=dict(obs)
                old.update(env.local_perception_for(snapshot,
                    fpm=self.model.fpm if int(self.model.perception_version)>0 else None,
                    arm=self.model.perception_arm))
                new=dict(obs)
                new.update(env.local_perception_for(snapshot,fpm=predictor,arm=self.model.perception_arm))
                mu_old=self.model(old)
                try:
                    self.model.perception_alpha.fill_(alpha)
                    mu_new=self.model(new)
                finally:
                    self.model.perception_alpha.fill_(previous_alpha)
                diff=(mu_new-mu_old).detach()
                kl.append(.5*(diff/self.model.std.clamp(.05,.30)).square().sum(-1).cpu())
                changes.append(diff.abs().amax(-1).cpu())
        self.shadow_count+=1
        distances=torch.cat(changes);kls=torch.cat(kl)
        if not torch.isfinite(distances).all() or not torch.isfinite(kls).all():
            raise FloatingPointError('nonfinite combined perception shadow measurement')
        return dict(passed=bool(kls.mean()<=.01 and distances.quantile(.99)<=.15),
                    samples=len(distances),mean_kl=float(kls.mean()),
                    p99_max_joint_delta=float(distances.quantile(.99)))

    def after_round(self,env,number):
        self.rounds_in_context+=1
        model=self.model;candidate=None;fit_report=None;gate=None;shadow=None
        scheduled=(number in (4,24,48,100,148) or number>148 and number%100==0
                   or self.curriculum_fit_due and self.rounds_in_context>=4)
        self.fit_pending |= scheduled
        if scheduled:self.curriculum_fit_due=False
        fit_requested=self.fit_pending and (number%4==0 or scheduled)
        active=sorted(self.active_tasks)
        fit_executed=False;fit_ring_steps=0
        if model.perception_arm=='fpm' and fit_requested and self.rounds_in_context>=4:
            dataset=self.ring.dataset()
            if dataset is not None:
                train_ids,validation_ids=dataset.select(self.rng)
                enough=sufficient_validation(dataset.counts(validation_ids),active)
            else:
                enough=dict(sufficient=False,missing=['no_mature_labels'])
            fit_report=dict(requested=True,readiness=enough)
            if enough['sufficient'] and len(train_ids)>=2:
                seed=int(torch.randint(0,2**31-1,(1,),generator=self.rng))
                device=next(model.parameters()).device
                candidate,training=fit_predictor(dataset,train_ids,seed=seed,device=device)
                fit_executed=True;self.fit_count+=1
                fit_ring_steps=len(self.ring.frames)
                self.fit_pending=False
                current=model.fpm if int(model.perception_version)>0 else None
                reference=self.reference.to(device) if self.reference is not None else None
                heuristic=predictor_metrics(dataset,validation_ids,None)
                old=predictor_metrics(dataset,validation_ids,current,device=device) if current is not None else heuristic
                ref=predictor_metrics(dataset,validation_ids,reference,device=device) if reference is not None else heuristic
                new=predictor_metrics(dataset,validation_ids,candidate,device=device)
                gate=publication_gate(new,old,ref,heuristic,active)
                fit_report.update(training=training,publication=gate)
                if not gate['passed']:candidate=None
            else:
                fit_report['status']='insufficient_data'
            del dataset
        alpha_requested=(number>=52 and number%4==0 and model.alpha<1.)
        allowed=self.rounds_in_context>=4 and number-self.last_publication>=4
        alpha=model.alpha
        candidate_ready=candidate is not None and gate is not None and gate['passed']
        if allowed and alpha_requested and (self.evidence_ready or candidate_ready) and not (gate is not None and not gate['passed']):
            alpha=min(1.,round(alpha+.04,8))
        if allowed and (candidate is not None or alpha!=model.alpha):
            proposed=candidate if candidate is not None else (model.fpm if int(model.perception_version)>0 else None)
            shadow=self.shadow_gate(env,proposed,alpha)
            if shadow['passed']:
                model.publish_perception(predictor=candidate,alpha=alpha)
                if candidate_ready:self.evidence_ready=True
                self.last_publication=number
                if model.alpha==1. and self.reference is None and int(model.perception_version)>0:
                    self.reference=model.fpm.frozen_copy()
                # Labels may not cross this observation boundary; old recent
                # blocks stay in the ring with their recorded version ids.
                env.configure_perception(model.perception_state())
                self.rounds_in_context=0
                self.evidence_pending=False
            else:
                self.evidence_pending=True
        if model.alpha>=1. and self.first_alpha_one_round is None:
            self.first_alpha_one_round=number
        report=dict(alpha=model.alpha,fpm_version=int(model.perception_version),
            fit_requested=fit_requested and model.perception_arm=='fpm',fit_executed=fit_executed,
            fit_ring_steps=fit_ring_steps,first_alpha_one_round=self.first_alpha_one_round,
            shadow_checked=shadow is not None and shadow.get('samples',0)>0,
            shadow_validation=shadow,fit=fit_report,ring=self.ring.report(),
            ring_peak_steps=self.ring_peak_steps,evidence_ready=self.evidence_ready,
            evidence_pending=self.evidence_pending,fit_count=self.fit_count,shadow_count=self.shadow_count)
        self.last_report=report
        return report

    def state_dict(self):
        return dict(schema='a2-r4-perception-supervisor-v1',rng=self.rng.get_state(),
            reference=self.reference.state_dict() if self.reference is not None else None,
            last_publication=self.last_publication,curriculum=self.curriculum,
            first_alpha_one_round=self.first_alpha_one_round,
            evidence_ready=self.evidence_ready,fit_count=self.fit_count,shadow_count=self.shadow_count,
            ring_peak_steps=self.ring_peak_steps,last_report=self.last_report,
            fit_pending=self.fit_pending,curriculum_fit_due=self.curriculum_fit_due,
            steps_seen=self.steps_seen,
            pending_evidence_saved=False)

    def load_state_dict(self,state):
        if state.get('schema')!='a2-r4-perception-supervisor-v1' or state.get('pending_evidence_saved') is not False:
            raise ValueError('invalid R4 supervision checkpoint')
        self.rng.set_state(state['rng'].cpu())
        if state['reference'] is not None:
            with torch.random.fork_rng(devices=[]):self.reference=FootPredictor()
            self.reference.load_state_dict(state['reference'],strict=True)
            self.reference.eval().requires_grad_(False)
        else:
            self.reference=None
        self.curriculum=copy.deepcopy(state['curriculum'])
        for key in ('last_publication','evidence_ready','fit_count','shadow_count','ring_peak_steps','last_report',
                    'fit_pending','curriculum_fit_due'):
            setattr(self,key,copy.deepcopy(state[key]))
        self.steps_seen=int(state['steps_seen'])
        self.first_alpha_one_round=state.get('first_alpha_one_round')
        self.clear('restore')
