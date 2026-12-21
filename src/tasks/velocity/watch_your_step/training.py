"""Teacher initialization, local student adaptation, then FPM/PPO co-training."""
import json
import math
from pathlib import Path
import random
import numpy as np
import torch
from .common.checkpoint import atomic_json, sha256
from .conversion import initialize, load_teacher, SOURCE_SHA256
from .curriculum import Curriculum, adaptation_manifest, manifest, LEVELS, GRAVEL_LEVEL
from .environment import Environment
from .fpm_training import Trajectories, RolloutTrace, fit
from .learning import Learner, FLAT_TEACHER_WEIGHT
from .perception import Predictor
from .evaluation import evaluate
from .handoff import import_round100, ROUND100_SHA
from .rewards import CONFIG, REWARD_VERSION
from .common.evaluation import EvaluationCosts
from .runtime import ROOT, Ledger, save_checkpoint, load_checkpoint, restore_random, random_state
from . import retention


def emit(**event):
    print(json.dumps(event,ensure_ascii=False,allow_nan=False),flush=True)


def refit_rollout(env,predictor,seed):
    """Use already charged PPO samples only. Do not step the paused simulator."""
    trace=env.fpm_trace
    data=trace.dataset()
    report=fit(data,predictor,seed=seed,device=env.device)
    report.update(source='ppo',worlds=len(trace.ids),steps=len(trace.phases),
                  extra_physical_samples=0)
    env.fpm_trace=RolloutTrace(env.num_envs,seed)
    if report['accepted']:
        env.refresh_predictor()
    return report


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


def flat_options(args, prior):
    defaults = dict(flat_teacher_weight=FLAT_TEACHER_WEIGHT, flat_rewards=True, flat_sampling=True)
    saved = prior.get('flat_options', defaults)
    options = {key:saved[key] if getattr(args,key,None) is None else getattr(args,key)
               for key in defaults}
    weight = options['flat_teacher_weight']
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('invalid flat teacher weight')
    if prior.get('reward_version') == REWARD_VERSION and options != saved:
        raise ValueError('flat options differ from checkpoint')
    return options


def train(args, monitor=None):
    out=Path(args.output)
    parent=getattr(args,'continue_from',None)
    if parent:
        parent=Path(parent).resolve(strict=True)
        allowed={'launcher.log','launcher.pid','train.log','run.lock'}
        if (getattr(args,'ppo_from',None) or out.resolve()==parent.parent or
                (out.exists() and any(p.name not in allowed for p in out.iterdir()))):
            raise ValueError('continuation requires a new output directory')
    out.mkdir(parents=True,exist_ok=True)
    source=ROOT/'weights/watch_your_step/full175.pt'
    evidence=source.parent/'source_evidence'
    adaptation_cases=adaptation_manifest(evidence)
    from .budget import plan, EVALUATION_LIMIT, PPO_INTERVAL, PPO_ROUNDS, FPM_LIMIT

    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    device=args.device
    adaptation_budget=200*args.num_envs*48
    ppo_budget=PPO_ROUNDS*args.num_envs*48
    ppo_from = getattr(args,'ppo_from',None)
    latest = out/'latest.json'
    prior = json.loads(latest.read_text())['state'] if latest.exists() else {}
    if latest.exists() and prior.get('reward_version') != REWARD_VERSION:
        raise ValueError('reward version mismatch')
    if parent:
        digest=sha256(parent)
        policy,predictor,saved=load_checkpoint(parent,device,check_code=False)
        prior=saved['state']
        if (prior['phase']!='ppo' or not prior.get('reward_version')
                or prior['num_envs']!=args.num_envs or not prior.get('ledger_dir')):
            raise ValueError('incompatible PPO continuation')
    options = flat_options(args, prior)
    if ppo_from and (Path(ppo_from).resolve().parent == out.resolve() or
                     prior and prior.get('handoff_sha256') != ROUND100_SHA):
        raise ValueError('PPO handoff needs a distinct experiment directory')
    # The child spends from the same physical ledgers, including on resume.
    ledger_dir = Path(prior.get('ledger_dir', Path(ppo_from).resolve().parent if ppo_from else out))
    if parent or ppo_from or prior.get('handoff_sha256'):
        for name in ('learning_costs','fpm_costs','evaluation_costs'):
            if not (ledger_dir/(name+'.jsonl')).is_file():
                raise ValueError('missing parent budget ledger: '+name)
    atomic_json(out/'budget_plan.json',plan(evidence,args.num_envs))
    adapt_ledger=Ledger(ledger_dir/'learning_costs.jsonl','adaptation',adaptation_budget)
    ppo_ledger=Ledger(ledger_dir/'learning_costs.jsonl','ppo',ppo_budget)
    fpm_ledger=Ledger(ledger_dir/'fpm_costs.jsonl','fpm',FPM_LIMIT)
    sampler=None
    saved_rng=None
    if parent or latest.exists():
        if parent:
            path=parent
        else:
            receipt=json.loads(latest.read_text());path=out/receipt['path']
            if sha256(path)!=receipt['sha256']:raise ValueError('checkpoint hash mismatch')
            policy,predictor,saved=load_checkpoint(path,device)
        state=saved['state']
        if state != prior:
            raise ValueError('latest receipt and checkpoint state differ')
        if state['num_envs']!=args.num_envs:raise ValueError('environment count differs')
        previous_reward_version=state['reward_version']
        optimizer_reset=previous_reward_version != REWARD_VERSION
        learner=Learner(policy, teacher_weight=options['flat_teacher_weight'])
        if optimizer_reset:
            # Only an explicit import into a fresh run may change the value scale.
            state=dict(state, reward_version=REWARD_VERSION, flat_options=options)
            if previous_reward_version == 'wys-task-v9':
                state['curriculum'] = dict(state['curriculum'], streak=0)
            state.pop('retention', None)  # Old Adam state cannot protect a new reward scale.
            # The first Adam update has no second-moment history. Start at the
            # adaptive KL schedule's floor and let that schedule ramp back up.
            for group in learner.optimizer.param_groups:
                group['lr']=1e-5
        else:
            learner.optimizer.load_state_dict(saved['optimizer'])
            learner.rng.set_state(saved['learner_rng'])
            learner.updates=saved['updates']
        saved_rng=saved['rng']
        sampler=saved['sampler']
        if parent:
            retention.seed_from_parent(parent,out,saved,state,policy,predictor,learner)
            atomic_json(out/'continuation.json',dict(checkpoint=str(parent),sha256=digest,
                previous_reward_version=previous_reward_version,reward_version=REWARD_VERSION,
                optimizer_reset=optimizer_reset,previous_updates=saved['updates'],reward=CONFIG,
                initial_learning_rate=learner.optimizer.param_groups[0]['lr'],
                code=saved['code'],state=state,updates=learner.updates,fpm_version=int(predictor.version)))
        teacher=load_teacher(source,device) if state['phase']=='adaptation' else None
    elif ppo_from:
        policy,predictor=import_round100(ppo_from,device)
        teacher=None
        learner=Learner(policy, teacher_weight=options['flat_teacher_weight'])
        state=dict(flat_options=options,phase='ppo',round=0,assessed=0,curriculum=Curriculum().state_dict(),
                   num_envs=args.num_envs,seed=42,fpm_refit_at=0,source_sha256=SOURCE_SHA256,
                   handoff_sha256=ROUND100_SHA,ledger_dir=str(ledger_dir.resolve()),
                   reward_version=REWARD_VERSION)
        atomic_json(out/'handoff.json',dict(checkpoint=str(Path(ppo_from).resolve()),state=state,
            reward=CONFIG,learning=ppo_ledger.report(),fpm=fpm_ledger.report(),
            evaluation=EvaluationCosts(ledger_dir/'evaluation_costs.jsonl',limit=EVALUATION_LIMIT).report()))
        path=save_checkpoint(out,policy,predictor,learner,state)
    else:
        policy,teacher,report=initialize(source,device)
        atomic_json(out/'conversion.json',report)
        predictor=Predictor().to(device).eval().requires_grad_(False)
        learner=Learner(policy, teacher_weight=options['flat_teacher_weight'])
        state=dict(flat_options=options,phase='adaptation',round=0,assessed=0,adaptation_streak=0,
                   curriculum=Curriculum().state_dict(),num_envs=args.num_envs,seed=42,
                   fpm_refit_at=0,source_sha256=report['source_sha256'],reward_version=REWARD_VERSION)
    curriculum=Curriculum(**state['curriculum'])
    def training_env():
        instance=Environment(args.num_envs,predictor=predictor,device=device,level=curriculum.level,
                           flat_rewards=options['flat_rewards'], flat_sampling=options['flat_sampling'],
                           gravel_rounds=state.get('gravel_rounds',0),
                           adaptation_cases=adaptation_cases if teacher is not None else None,training=True)
        if teacher is None:
            instance.fpm_trace=RolloutTrace(args.num_envs,42+state['round'])
        return instance

    env=None
    try:
        if state['phase'] in ('complete','adaptation_failed','budget_exhausted','final_failed','regression_stopped'):
            emit(event='finished',state=state);return
        if not parent and state.get('handoff_sha256') and state['round']==0:
            evaluate(path,out/'retention_000000',policy,predictor,adaptation_cases,device=device,
                     adaptation=True,ledger_path=ledger_dir/'evaluation_costs.jsonl')
        env=training_env()
        if sampler is not None:env.load_state_dict(sampler)
        if not int(predictor.version):
            report=refit(env,policy,predictor,fpm_ledger,42,teacher=teacher)
            atomic_json(out/'fpm_initial.json',report)
            path=save_checkpoint(out,policy,predictor,learner,state,env)
            emit(event='initialized',fpm=report)
        if saved_rng is not None:
            restore_random(saved_rng,device)
            emit(event='resumed',semantics='fresh episodes with sampler, budgets and FPM retained',
                 optimizer_reset=optimizer_reset,updates=learner.updates,state=state)
        while True:
            if monitor is not None:
                atomic_json(out/'resources.json',monitor.check())
            adapting=state['phase']=='adaptation'
            number=state['round']
            # Resolve persisted work before sampling the next rollout, also on resume.
            if state['phase']=='final_pending':
                env.close();env=None
                final=evaluate(path,out/'final',policy,predictor,manifest(curriculum.level,True),
                    device=device,ledger_path=ledger_dir/'evaluation_costs.jsonl',final=True,level=curriculum.level)
                state['phase']='complete' if final['passed'] else 'final_failed'
                save_checkpoint(out,policy,predictor,learner,state)
                emit(event='final',passed=final['passed']);break
            if number and number%(25 if adapting else PPO_INTERVAL)==0 and state['assessed']<number:
                # The grader owns separate, uncorrupted worlds. Its construction
                # may reseed global RNGs; restore them before continuing PPO.
                before_eval=random_state(device)
                if state.get('handoff_sha256') and number==PPO_INTERVAL:
                    evaluate(path,out/f'retention_{number:06d}',policy,predictor,adaptation_cases,device=device,
                             adaptation=True,ledger_path=ledger_dir/'evaluation_costs.jsonl')
                expected=adaptation_cases if adapting else manifest(curriculum.level)
                report=evaluate(path,out/'evaluations'/f"{state['phase']}_{number:06d}",
                    policy,predictor,expected,device=device,ledger_path=ledger_dir/'evaluation_costs.jsonl',
                    adaptation=adapting,level=curriculum.level)
                if state.get('handoff_sha256') and number==PPO_INTERVAL:
                    for task in ('STOP','STAND'):
                        rows=[row for row in report['summaries'].values() if row['task']==task]
                        emit(event='course_0_quality',task=task,successes=sum(r['successes'] for r in rows),
                             cases=sum(r['denominator'] for r in rows))
                restore_random(before_eval,device)
                state['assessed']=number
                promoted=False
                if adapting:
                    state['adaptation_streak']=state['adaptation_streak']+1 if report['passed'] else 0
                    if state['adaptation_streak']>=2:
                        teacher=None;policy.enable_ppo()
                        state.update(phase='ppo',round=0,assessed=0,fpm_refit_at=-1)
                else:
                    dropped=retention.assess(state,report,expected,path)
                    if dropped:
                        curriculum.streak=0
                        state['curriculum']=curriculum.state_dict()
                        retention.rollback(state,policy,predictor,learner)
                        path=save_checkpoint(out,policy,predictor,learner,state,env)
                        emit(event='retention_rollback',dropped=dropped,state=state,
                             learning_rate=learner.optimizer.param_groups[0]['lr'])
                        if state['phase']=='regression_stopped':
                            break
                        # Fresh episodes at the current cursor. Discard all trace
                        # labels and actor history from the rejected pair.
                        env.fpm_trace=RolloutTrace(env.num_envs,42+number)
                        env.load_state_dict(env.state_dict())
                        continue
                    promoted=curriculum.assess(report,expected)
                    state['curriculum']=curriculum.state_dict()
                    if promoted:
                        retention.protect_promotion(state, report, path)
                    if promoted and not curriculum.complete:
                        if len(env.fpm_trace.phases)>=48*40:
                            result=refit_rollout(env,predictor,42+number)
                            state['fpm_refit_at']=number
                            atomic_json(out/f'fpm_ppo_{number:06d}.json',result)
                            emit(event='fpm_refit',report=result)
                        else:
                            state['fpm_refit_at']=-1
                    if curriculum.complete:state['phase']='final_pending'
                if adapting or promoted:
                    env.close()
                    env=None
                    path=save_checkpoint(out,policy,predictor,learner,state)
                    env=training_env()
                else:
                    path=save_checkpoint(out,policy,predictor,learner,state,env)
                emit(event='assessment',passed=report['passed'],task_passed=report.get('task_passed'),
                     gait_passed=report.get('gait_passed'),state=state)
                continue
            interval=25 if adapting else 250
            due=state['fpm_refit_at']==-1 or number-state['fpm_refit_at']>=interval
            if due and (adapting or len(env.fpm_trace.phases)>=48*50):
                result=(refit(env,policy,predictor,fpm_ledger,42+number)
                        if adapting else refit_rollout(env,predictor,42+number))
                state['fpm_refit_at']=number
                atomic_json(out/f"fpm_{state['phase']}_{number:06d}.json",result)
                path=save_checkpoint(out,policy,predictor,learner,state,env)
                emit(event='fpm_refit',report=result)
            if args.stop_after is not None and number>=args.stop_after:break
            if number >= (200 if adapting else PPO_ROUNDS):
                state['phase']='adaptation_failed' if adapting else 'budget_exhausted'
                save_checkpoint(out,policy,predictor,learner,state,env);break
            number+=1
            # Split each PPO minibatch into fewer device transfers. Rollout
            # length, minibatch size and the number of Adam steps stay fixed.
            if not adapting and learner.device.type == 'cuda':
                learner.microbatch = 1024
            batch=learner.collect(env,adapt_ledger if adapting else ppo_ledger,
                teacher=teacher,adaptation_round=number if adapting else 0)
            verify_first = bool(state.get('handoff_sha256') and number == 1)
            if verify_first:
                original_actor = [v.detach().cpu().clone() for v in policy.actor.parameters()]
                if batch['samples'] != state['num_envs']*48:
                    raise RuntimeError('first PPO rollout is incomplete')
            metrics=learner.update(batch,predictor,number if adapting else 0)
            metrics.update(batch.get('rollout_metrics',{}))
            if not adapting and retention.after_update(state,learner,metrics):
                emit(event='backward_progress_warning',round=number,
                     ratio=metrics['backward_progress_ratio'],consecutive_rounds=3)
            del batch
            state['round']=number
            if not adapting and curriculum.level == GRAVEL_LEVEL:
                gravel=[c['terrain']['gravel_density'] for c in env.current_cases
                        if c['terrain'].get('gravel')]
                metrics['gravel_world_fraction'] = len(gravel)/args.num_envs
                metrics['target_gravel_worlds'] = gravel.count(.28)
                metrics['gravel_density_mean'] = sum(gravel)/len(gravel) if gravel else None
                env.gravel_rounds += 1
                state['gravel_rounds'] = env.gravel_rounds
            path=save_checkpoint(out,policy,predictor,learner,state,env)
            if verify_first:
                restored, restored_fpm, snapshot = load_checkpoint(path,'cpu')
                changed = any(not torch.equal(a,b) for a,b in zip(original_actor,restored.actor.parameters()))
                if not changed or int(restored_fpm.version)!=4 or snapshot['updates']!=learner.updates:
                    raise RuntimeError('first PPO update verification failed')
                atomic_json(out/'first_update.json',dict(checkpoint=path.name,sha256=sha256(path),
                    actor_changed=changed, updates=learner.updates, samples=state['num_envs']*48,
                    reward_version=REWARD_VERSION, budget=ppo_ledger.report()))
                del restored, restored_fpm, snapshot, original_actor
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
