"""Continuous stair prefixes, completed setup trajectories and real ETH tails.

No physical snapshot is restored. Each collection freezes one policy version
through the last target-policy tail, and only setup actions enter PPO.
"""
import json
import os
from pathlib import Path
import uuid
import torch
from . import cases,spec
from .checkpoint import BudgetLedger,atomic_json,sha256,rng_state,restore_rng,release_host_memory
from .runtime import seed_all,physical_contract,append_json
from .setup_policy import SetupPolicy,CONFIG,PROTOCOL,identity,validate_certificate
from .setup_budget import SetupBudget,SetupBudgetExhausted


def training_groups():
    return [r for r in cases.groups('D3') if r['task']=='S_ROUTE' and r['stop_mode']=='walk']


def _physical_step(env,action,ledger,budget,monitor,uid,step,*,evaluation=False,details=None):
    budget.check()
    if step%25==0:
        report=monitor.summary()
        if not report['passed']:raise RuntimeError('setup resource ceiling: '+str(report))
    token=f'{uid}:{step}';kind='evaluation' if evaluation else 'setup';course='ALL' if evaluation else 'SETUP'
    if not ledger.reserve(token,course,env.num_envs,limit=spec.EVALUATION_GLOBAL_CAP if evaluation else 2**63-1,kind=kind,details=details):
        raise RuntimeError('setup physical reservation already used')
    value=env.step(action);ledger.mark_executed(token)
    return value


@torch.no_grad()
def collect(env,policy,stairs,ledger,budget,monitor):
    n=env.num_envs;device=env.device;uid=uuid.uuid4().hex
    storage=dict(features=torch.empty(50,n,309),latent=torch.empty(50,n,12),
                 logp=torch.empty(50,n),values=torch.empty(50,n),reward=torch.zeros(50,n))
    length=torch.zeros(n,dtype=torch.long);tail=torch.zeros(n);tail_age=torch.zeros(n,dtype=torch.long)
    counts=dict(stairs=0,setup=0,blind_tail=0,padding=0);step=0
    while not bool(env.terminal_done.all()):
        obs=env.observe();phases=[s.phase if not s.done else 'DONE' for s in env.states]
        ids={p:torch.tensor([i for i,q in enumerate(phases) if q==p],device=device,dtype=torch.long)
             for p in ('CLIMB','SETUP','POST_WALK','DONE')}
        action=torch.zeros(n,12,device=device)
        for phase in ('CLIMB','POST_WALK'):
            selected=ids[phase]
            if len(selected):action[selected]=(stairs if phase=='CLIMB' else policy.blind)({k:v[selected] for k,v in obs.items()})
        selected=ids['SETUP'];cpu_ids=selected.cpu();positions=length[cpu_ids]
        if len(selected):
            sub={k:v[selected] for k,v in obs.items()}
            remaining=torch.tensor([(50-env.states[i].phase_steps)/50 for i in cpu_ids.tolist()],device=device)
            features=policy.features(sub,remaining);dist=policy.distribution(features);latent=dist.sample()
            residual=latent.tanh();action[selected]=policy.blind(sub)+residual
            for key,value in dict(features=features,latent=latent,logp=dist.log_prob(latent).sum(-1),values=policy.critic(features).flatten()).items():
                storage[key][positions,cpu_ids]=value.cpu()
        _,reward,_,info=_physical_step(env,action,ledger,budget,monitor,uid,step,details={p:len(v) for p,v in ids.items()})
        # Keep continuous rewards and physical failure penalty; no full-task/top bonus.
        reward=(reward-info['reward_terms']['weighted']['top']-info['reward_terms']['weighted']['success']).cpu()
        if len(selected):
            storage['reward'][positions,cpu_ids]=reward[cpu_ids]-CONFIG['residual_penalty']*spec.DT*residual.square().sum(-1).cpu()
            length[cpu_ids]+=1
        blind=ids['POST_WALK'].cpu()
        tail[blind]+=CONFIG['gamma']**tail_age[blind]*reward[blind];tail_age[blind]+=1
        for key,phase in (('stairs','CLIMB'),('setup','SETUP'),('blind_tail','POST_WALK'),('padding','DONE')):counts[key]+=len(ids[phase])
        step+=1
        if step%100==0:
            progress=dict(phase='setup_collect',step=step,completed=int(env.terminal_done.sum()),counts=dict(counts),elapsed=budget.consumed)
            append_json(Path(budget.path).parent/'collection_progress.jsonl',progress)
            print(json.dumps(progress),flush=True)
    valid_ids=(length>0).nonzero().flatten()
    if not len(valid_ids):raise RuntimeError('no completed setup trajectories; all stair prefixes failed')
    storage['reward'][length[valid_ids]-1,valid_ids]+=CONFIG['gamma']*tail[valid_ids]
    advantages=torch.zeros_like(storage['reward']);next_value=torch.zeros(n);last_adv=torch.zeros(n)
    for t in reversed(range(50)):
        active=length>t
        delta=storage['reward'][t]+CONFIG['gamma']*next_value-torch.where(active,storage['values'][t],0)
        last_adv=torch.where(active,delta+CONFIG['gamma']*CONFIG['gae_lambda']*last_adv,0)
        advantages[t]=last_adv;next_value=torch.where(active,storage['values'][t],0)
    mask=torch.arange(50)[:,None]<length[None]
    batch={k:v[mask] for k,v in storage.items() if k!='reward'}
    batch.update(advantages=advantages[mask],returns=(advantages+storage['values'])[mask])
    result=dict(counts=counts,physical_samples=step*n,setup_samples=int(length.sum()),
                trajectories=len(valid_ids),handoffs=sum(s.handoff_x is not None for s in env.states),
                tail_completed=int((tail_age==100).sum()),collection_id=uid)
    return batch,result


def update(policy,optimizer,batch,budget):
    n=len(batch['returns']);device=policy.log_std.device
    batch['advantages']=(batch['advantages']-batch['advantages'].mean())/(batch['advantages'].std(unbiased=False)+1e-8)
    totals=[];steps=0
    for _ in range(CONFIG['epochs']):
        for indices in torch.tensor_split(torch.randperm(n),CONFIG['minibatches']):
            if not len(indices):continue
            optimizer.zero_grad(set_to_none=True);aggregate=0.
            for ids in indices.split(CONFIG['microbatch']):
                budget.check();b={k:v[ids].to(device) for k,v in batch.items()}
                dist=policy.distribution(b['features']);logp=dist.log_prob(b['latent']).sum(-1)
                ratio=(logp-b['logp']).exp();adv=b['advantages']
                actor=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
                value=policy.critic(b['features']).flatten()
                loss=actor+.5*(value-b['returns']).square().mean()
                if not torch.isfinite(loss):raise FloatingPointError('nonfinite setup PPO loss')
                (loss*len(ids)/len(indices)).backward();aggregate+=float(loss.detach())*len(ids)/len(indices)
            torch.nn.utils.clip_grad_norm_(policy.trainable_parameters(),1.)
            optimizer.step()
            with torch.no_grad():policy.log_std.clamp_(float(torch.tensor(.02).log()),float(torch.tensor(.15).log()))
            totals.append(aggregate);steps+=1
    return dict(loss=sum(totals)/len(totals),optimizer_steps=steps,samples=n)


def save(path,policy,optimizer,ident,round_number,budget,ledger,env_rng=None):
    path=Path(path);temp=path.with_suffix('.tmp')
    state=dict(identity=ident,model=policy.state_dict(),optimizer=optimizer.state_dict(),rng=rng_state(),
               round=round_number,consumed_seconds=budget.consumed,cost=ledger.report(),env_rng=env_rng,
               recovery='fresh continuous stair prefixes; no physical-state restore')
    with temp.open('wb') as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
    atomic_json(path.with_suffix('.json'),dict(sha256=sha256(path),round=round_number,identity=ident,elapsed_seconds=budget.consumed))
    return dict(path=str(path.resolve()),sha256=sha256(path))


@torch.no_grad()
def evaluate(policy,stairs,name,root,checkpoint,ident,ledger,budget,monitor,device):
    from .env import V10Env
    from .evaluation import grade_absolute_group
    manifest=[c for c in cases.suite('D3',name,20) if c['task']=='S_ROUTE']
    out=Path(root)/f'acceptance_{name}';out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/'cases.json',dict(cases=manifest,sha256=cases.digest(manifest),transition_protocol=PROTOCOL))
    env=None;step=0;uid=uuid.uuid4().hex;groups={};effective=0
    try:
        env=V10Env(len(manifest),'D3',spec.SEED,device,cases=manifest,auto_reset=False,
                   setup_enabled=True,case_pool=training_groups())
        if physical_contract(env)['sha256']!=ident['physical_sha256']:raise ValueError('setup evaluation physics changed')
        while not bool(env.terminal_done.all()):
            obs=env.observe();action=torch.zeros(len(manifest),12,device=device)
            for source,model in (('stairs',stairs),('setup',policy),('blind',policy.blind)):
                ids=torch.tensor([i for i,s in enumerate(env.states) if not s.done and s.teacher==source],device=device,dtype=torch.long)
                if len(ids):action[ids]=model({k:v[ids] for k,v in obs.items()})
            effective+=int((~env.terminal_done).sum())
            _,_,_,info=_physical_step(env,action,ledger,budget,monitor,uid,step,evaluation=True)
            for ep in info['episodes']:
                metric=env.metrics[ep['env_id']]
                result=metric.finish(completed=True);groups.setdefault(result['group_id'],[]).append(result)
                # Numeric trace is independent of serialized acceptance decisions.
                import numpy as np
                np.savez_compressed(out/f'trace_{result["case_sha256"]}.npz',rows=metric.rows[:metric.count])
            step+=1
            if step%100==0:
                progress=dict(phase='setup_acceptance_'+name,completed_cases=sum(map(len,groups.values())),total=len(manifest),step=step,elapsed=budget.consumed)
                atomic_json(out/'progress.json',progress);print(json.dumps(progress),flush=True)
        graded={g:grade_absolute_group(rows,final=False) for g,rows in groups.items()}
        report=dict(passed=len(groups)==81 and all(g['passed'] for g in graded.values()),suite=name,
                    suite_sha256=cases.digest(manifest),model_sha256=checkpoint['sha256'],identity=ident,
                    groups=groups,grades=graded,physical_samples=step*len(manifest),effective_samples=effective,
                    padding_samples=step*len(manifest)-effective,resource_report=monitor.summary())
        report['passed'] &= report['resource_report']['passed']
        atomic_json(out/'result.json',report)
        return report,dict(path=str((out/'result.json').resolve()),sha256=sha256(out/'result.json'))
    finally:
        if env is not None:env.close()
        del env;release_host_memory()


def train_setup(root,*,num_envs=8096,device='cuda:0',evaluation_ledger=None,expected_physical=None):
    from .env import V10Env
    from .runtime import frozen_teachers
    from .resources import ResourceMonitor
    from .gpu_lock import gpu_execution_lock
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    certificate=root/'certificate.json'
    if certificate.exists():
        row=validate_certificate(certificate)
        if row['identity']['num_envs']!=num_envs or expected_physical and row['identity']['physical_sha256']!=expected_physical:
            raise ValueError('setup certificate requested N/physics differs')
        return dict(passed=True,reused=True,certificate=str(certificate),checkpoint=row['checkpoint'],physical_samples_executed=0)
    if (root/'B_opened.json').exists():
        # No tuning or resampling on independent B. A complete passing B may be adopted.
        opened=json.loads((root/'B_opened.json').read_text());bp=root/f'round_{opened["round"]:06d}'/'acceptance_B'/'result.json'
        if not bp.exists() or not json.loads(bp.read_text()).get('passed'):
            return dict(passed=False,reason='independent_setup_B_already_opened; no automatic retuning',checkpoint=opened['checkpoint'])
        b=json.loads(bp.read_text());ap=bp.parent.parent/'acceptance_A'/'result.json'
        row=dict(protocol=PROTOCOL,passed=True,identity=b['identity'],checkpoint=opened['checkpoint'],
                 suites={'A':dict(path=str(ap),sha256=sha256(ap)),'B':dict(path=str(bp),sha256=sha256(bp))})
        atomic_json(certificate,row);validate_certificate(certificate)
        return dict(passed=True,reused=True,certificate=str(certificate),checkpoint=opened['checkpoint'])
    ledger=BudgetLedger(root/'setup_costs.jsonl');ledger.reconcile_uncertain()
    eval_ledger=BudgetLedger(evaluation_ledger or root/'evaluation_costs.jsonl');eval_ledger.reconcile_uncertain()
    env=None;budget=None;policy=None;optimizer=None;ident=None;round_number=0;env_rng=None;can_save=False;monitor=None;pending_rng=None
    result=dict(passed=False);checkpoint=root/'latest.pt'
    with gpu_execution_lock(blocking=False):
        budget=SetupBudget(root/'time_budget.json');seed_all(CONFIG['training_seed'])
        try:
            budget.check()
            with ResourceMonitor(device) as monitor:
                torch.cuda.reset_peak_memory_stats(device)
                teachers=frozen_teachers(device);policy=SetupPolicy(teachers.blind).to(device)
                optimizer=torch.optim.Adam(policy.trainable_parameters(),lr=CONFIG['lr'])
                if checkpoint.exists() and sha256(checkpoint)!=json.loads(checkpoint.with_suffix('.json').read_text())['sha256']:
                    raise ValueError('setup recovery checkpoint checksum differs')
                saved=torch.load(checkpoint,map_location='cpu',weights_only=False) if checkpoint.exists() else None
                if saved:
                    ident=identity(num_envs,saved['identity']['physical_sha256'])
                    if saved['identity']!=ident:raise ValueError('setup identity changed on resume')
                    if saved['consumed_seconds']>budget.consumed+1:raise ValueError('setup time ledger went backwards')
                    policy.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
                    ledger.assert_checkpoint_not_ahead(saved['cost']['charged']);round_number=saved['round'];env_rng=saved.get('env_rng');pending_rng=saved['rng']
                    del saved
                while True:
                    budget.check()
                    env=V10Env(num_envs,'D3',CONFIG['training_seed']+round_number,device,auto_reset=False,
                               setup_enabled=True,setup_tail_only=True,case_pool=training_groups(),capture_metrics=False)
                    physical=physical_contract(env);ident=identity(num_envs,physical['sha256'])
                    if expected_physical and physical['sha256']!=expected_physical:raise ValueError('setup physics differs from main')
                    if checkpoint.exists() and json.loads(checkpoint.with_suffix('.json').read_text())['identity']!=ident:
                        raise ValueError('setup environment differs from checkpoint')
                    can_save=True
                    if env_rng is not None:env.load_state_dict(env_rng)
                    if pending_rng is not None:restore_rng(pending_rng);pending_rng=None
                    atomic_json(root/'physical_contract.json',physical)
                    atomic_json(root/'training_cases_latest.json',dict(suite='TRAIN',cases=env.current_cases,sha256=cases.digest(env.current_cases)))
                    # Initial save precedes first physical sample and first optimization.
                    if not checkpoint.exists():save(checkpoint,policy,optimizer,ident,round_number,budget,ledger,env.state_dict())
                    batch,collection=collect(env,policy,teachers.stairs,ledger,budget,monitor)
                    env_rng=env.state_dict();env.close();env=None;release_host_memory()
                    metrics=update(policy,optimizer,batch,budget);del batch
                    round_number+=1;ledger.record_update(collection['collection_id']+':update','SETUP',collection['setup_samples'],kind='setup')
                    ref=save(checkpoint,policy,optimizer,ident,round_number,budget,ledger,env_rng)
                    row=dict(round=round_number,metrics=metrics,collection=collection,elapsed_seconds=budget.consumed,resource=monitor.summary())
                    append_json(root/'updates.jsonl',row);print(json.dumps(dict(phase='setup',**row)),flush=True)
                    if not row['resource']['passed']:raise RuntimeError('setup resource limit exceeded')
                    if round_number%CONFIG['acceptance_every_updates']!=0:continue
                    stage=root/f'round_{round_number:06d}';stage.mkdir(exist_ok=True)
                    # Immutable candidate; checkpoint/actor cannot change between A and B.
                    frozen=stage/'candidate.pt'
                    if not frozen.exists():os.link(checkpoint,frozen)
                    ref=dict(path=str(frozen),sha256=sha256(frozen))
                    a,ar=evaluate(policy,teachers.stairs,'A',stage,ref,ident,eval_ledger,budget,monitor,device)
                    if not a['passed']:continue
                    atomic_json(root/'B_opened.json',dict(round=round_number,checkpoint=ref))
                    b,br=evaluate(policy,teachers.stairs,'B',stage,ref,ident,eval_ledger,budget,monitor,device)
                    if not b['passed']:
                        result.update(reason='independent_setup_B_failed',checkpoint=ref);break
                    atomic_json(certificate,dict(protocol=PROTOCOL,passed=True,identity=ident,checkpoint=ref,suites={'A':ar,'B':br}))
                    validate_certificate(certificate)
                    result.update(passed=True,certificate=str(certificate),checkpoint=ref);break
                atomic_json(root/'resource_report.json',monitor.summary())
        except BaseException as error:
            result.update(reason=repr(error),budget_exhausted=isinstance(error,SetupBudgetExhausted))
            if isinstance(error,(KeyboardInterrupt,SystemExit)):result['interrupted']=True
        finally:
            ledger.reconcile_uncertain();eval_ledger.reconcile_uncertain()
            if env is not None:env_rng=env.state_dict();env.close()
            if can_save:
                result['recovery_checkpoint']=save(checkpoint,policy,optimizer,ident,round_number,budget,ledger,env_rng)
            if monitor is not None and monitor.rows:
                try:atomic_json(root/'resource_report.json',monitor.summary())
                except RuntimeError as error:atomic_json(root/'resource_report.json',dict(passed=False,error=str(error)))
                with (root/'resources.jsonl').open('a') as f:
                    for row in monitor.rows:f.write(json.dumps(row)+'\n')
            budget.close();result.update(elapsed_seconds=budget.row['consumed_seconds'],cost=ledger.report())
            atomic_json(root/'result.json',result)
    return result
