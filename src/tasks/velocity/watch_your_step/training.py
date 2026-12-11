"""Teacher initialization, local student adaptation, then FPM/PPO co-training."""
import json
import math
from pathlib import Path
import random
import numpy as np
import torch
from .common.checkpoint import atomic_json, sha256
from .conversion import initialize, load_teacher
from .curriculum import Curriculum, adaptation_manifest, manifest, LEVELS
from .environment import Environment
from .fpm_training import Trajectories, fit
from .learning import Learner
from .perception import Predictor
from .evaluation import evaluate
from .runtime import ROOT, Ledger, save_checkpoint, load_checkpoint, restore_random


def emit(**event):
    print(json.dumps(event,ensure_ascii=False,allow_nan=False),flush=True)


def refit(env,policy,predictor,ledger,seed,teacher=None,samples=500_000):
    trace=Trajectories()
    steps=max(128,math.ceil(samples/env.num_envs))
    with torch.no_grad():
        for step in range(steps):
            obs=env.observe()
            trace.append(obs)
            actions=[]
            model=teacher if teacher is not None else policy
            source=env.teacher_observe() if teacher is not None else obs
            for ids in torch.arange(env.num_envs).split(256):
                actions.append(model({k:v[ids].to(env.device) for k,v in source.items()}))
            uid=ledger.reserve(env.num_envs,dict(kind='fpm_collection',step=step))
            env.step(torch.cat(actions));ledger.commit(uid)
            if step==0 or (step+1)%32==0:
                emit(event='fpm_collection',steps=step+1,total_steps=steps,physical_samples=(step+1)*env.num_envs)
        trace.append(env.observe())
    emit(event='fpm_fit_started',steps=steps)
    report=fit(trace.dataset(),predictor,seed=seed,device=env.device)
    env.refresh_predictor()
    return report


def train(args, monitor=None):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    source=ROOT/'weights/watch_your_step/full175.pt'
    evidence=source.parent/'source_evidence'
    adaptation_cases=adaptation_manifest(evidence)
    from .budget import plan
    atomic_json(out/'budget_plan.json',plan(evidence,args.num_envs))
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    device=args.device
    adaptation_budget=200*args.num_envs*48
    ppo_budget=4000*args.num_envs*48
    adapt_ledger=Ledger(out/'learning_costs.jsonl','adaptation',adaptation_budget)
    ppo_ledger=Ledger(out/'learning_costs.jsonl','ppo',ppo_budget)
    fpm_ledger=Ledger(out/'fpm_costs.jsonl','fpm',50_000_000)
    latest=out/'latest.json'
    sampler=None
    saved_rng=None
    if latest.exists():
        receipt=json.loads(latest.read_text());path=out/receipt['path']
        if sha256(path)!=receipt['sha256']:raise ValueError('checkpoint hash mismatch')
        policy,predictor,saved=load_checkpoint(path,device)
        state=saved['state']
        if state['num_envs']!=args.num_envs:raise ValueError('environment count differs')
        learner=Learner(policy)
        learner.optimizer.load_state_dict(saved['optimizer'])
        learner.rng.set_state(saved['learner_rng']);learner.updates=saved['updates']
        saved_rng=saved['rng']
        sampler=saved['sampler']
        teacher=load_teacher(source,device) if state['phase']=='adaptation' else None
    else:
        policy,teacher,report=initialize(source,device)
        atomic_json(out/'conversion.json',report)
        predictor=Predictor().to(device).eval().requires_grad_(False)
        learner=Learner(policy)
        state=dict(phase='adaptation',round=0,assessed=0,adaptation_streak=0,
                   curriculum=Curriculum().state_dict(),num_envs=args.num_envs,seed=42,
                   fpm_refit_at=0,source_sha256=report['source_sha256'])
    curriculum=Curriculum(**state['curriculum'])
    env=None
    try:
        if state['phase'] in ('complete','adaptation_failed','budget_exhausted','final_failed'):
            emit(event='finished',state=state);return
        env=Environment(args.num_envs,predictor=predictor,device=device,level=curriculum.level,
                        adaptation_cases=adaptation_cases if teacher is not None else None,training=True)
        if sampler is not None:env.load_state_dict(sampler)
        if not int(predictor.version):
            report=refit(env,policy,predictor,fpm_ledger,42,teacher=teacher)
            atomic_json(out/'fpm_initial.json',report)
            path=save_checkpoint(out,policy,predictor,learner,state,env)
            emit(event='initialized',fpm=report)
        if saved_rng is not None:
            restore_random(saved_rng,device)
            emit(event='resumed',semantics='fresh episodes; optimizer, sampler, budgets and FPM retained',state=state)
        while True:
            if monitor is not None:
                atomic_json(out/'resources.json',monitor.check())
            adapting=state['phase']=='adaptation'
            number=state['round']
            # Resolve persisted work before sampling the next rollout, also on resume.
            if state['phase']=='final_pending':
                env.close();env=None
                final=evaluate(path,out/'final',policy,predictor,manifest(curriculum.level,True),
                    device=device,ledger_path=out/'evaluation_costs.jsonl',final=True,level=curriculum.level)
                state['phase']='complete' if final['passed'] else 'final_failed'
                save_checkpoint(out,policy,predictor,learner,state)
                emit(event='final',passed=final['passed']);break
            if number and number%25==0 and state['assessed']<number:
                env.close();env=None
                expected=adaptation_cases if adapting else manifest(curriculum.level)
                report=evaluate(path,out/'evaluations'/f"{state['phase']}_{number:06d}",
                    policy,predictor,expected,device=device,ledger_path=out/'evaluation_costs.jsonl',
                    adaptation=adapting,level=curriculum.level)
                state['assessed']=number
                if adapting:
                    state['adaptation_streak']=state['adaptation_streak']+1 if report['passed'] else 0
                    if state['adaptation_streak']>=2:
                        teacher=None;policy.enable_ppo()
                        state.update(phase='ppo',round=0,assessed=0,fpm_refit_at=-1)
                else:
                    promoted=curriculum.assess(report,expected)
                    state['curriculum']=curriculum.state_dict()
                    if promoted:state['fpm_refit_at']=-1
                    if curriculum.complete:state['phase']='final_pending'
                path=save_checkpoint(out,policy,predictor,learner,state)
                env=Environment(args.num_envs,predictor=predictor,device=device,level=curriculum.level,
                    adaptation_cases=adaptation_cases if teacher is not None else None,training=True)
                emit(event='assessment',passed=report['passed'],state=state)
                continue
            interval=25 if adapting else 250
            due=state['fpm_refit_at']==-1 or number-state['fpm_refit_at']>=interval
            if due:
                result=refit(env,policy,predictor,fpm_ledger,42+number)
                state['fpm_refit_at']=number
                atomic_json(out/f"fpm_{state['phase']}_{number:06d}.json",result)
                path=save_checkpoint(out,policy,predictor,learner,state,env)
                emit(event='fpm_refit',report=result)
            if args.stop_after is not None and number>=args.stop_after:break
            if number >= (200 if adapting else 4000):
                state['phase']='adaptation_failed' if adapting else 'budget_exhausted'
                save_checkpoint(out,policy,predictor,learner,state,env);break
            number+=1
            batch=learner.collect(env,adapt_ledger if adapting else ppo_ledger,
                teacher=teacher,adaptation_round=number if adapting else 0)
            metrics=learner.update(batch,predictor,number if adapting else 0)
            del batch
            state['round']=number
            path=save_checkpoint(out,policy,predictor,learner,state,env)
            emit(event='round_complete',phase=state['phase'],round=number,level=curriculum.level,
                 fpm_version=int(predictor.version),metrics=metrics)
    except RuntimeError as error:
        if not any(message in str(error) for message in ('charged budget exhausted','physical budget exhausted')):
            raise
        state.update(phase='budget_exhausted',budget_error=str(error))
        save_checkpoint(out,policy,predictor,learner,state,env)
        emit(event='budget_exhausted',error=str(error),state=state)
    finally:
        if env is not None:env.close()
