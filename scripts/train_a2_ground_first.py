"""Train the ground-first A2 actor from the authenticated D3 boundary checkpoint."""
import argparse
import json
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(project, stop):
    import torch
    from src.tasks.velocity.multiskill import ground_first as ground
    from src.tasks.velocity.multiskill.evaluation import run_evaluation
    from src.tasks.velocity.multiskill.learning import collect_rollout
    from src.tasks.velocity.multiskill.resources import execution_lease, resolve_gpu, ResourceMonitor
    from src.tasks.velocity.multiskill.spec import PROJECT_SAMPLE_CAP, EVALUATION_SAMPLE_CAP
    from src.tasks.velocity.multiskill.state import seed_selected, rng_state, restore_rng, code_fingerprint
    from src.tasks.velocity.v10.checkpoint import BudgetLedger, atomic_json, sha256, release_host_memory

    def emit(**fields):
        print(json.dumps(fields, ensure_ascii=False, allow_nan=False), flush=True)

    device = 'cuda:1'
    gpu = resolve_gpu(device)
    if gpu['uuid'] != 'GPU-f948f612-bdc7-7c1c-0e5f-a2bb0584c03d':
        raise ValueError('physical device mismatch')

    project.mkdir(parents=True, exist_ok=True)
    prior = ROOT/'logs/a2_multiskill/recovery_v3_N8096_heuristic_from900/arms/heuristic'
    history = json.loads((prior/'status.json').read_text())
    dev = json.loads((prior/'evaluations/round_001000/dev/result.json').read_text())
    if history['reason'] != 'protection_stopped' or history['completed_rounds'] != 1000:
        raise RuntimeError('previous experiment does not match the ground-first budget baseline')
    historical = sum(history['accounting']['charged'].values())
    eval_history = dev['accounting']['charged_samples']
    identity = dict(source=ground.SOURCE_SHA, protocol='ground-first-v1', num_envs=8096,
                    horizon=48, seed=42, historical_learning=historical, historical_evaluation=eval_history,
                    code=code_fingerprint(), runner=sha256(__file__), uuid=gpu['uuid'])
    with execution_lease(gpu), ResourceMonitor(device,gpu) as monitor:
        identity_file = project/'identity.json'
        if identity_file.exists() and json.loads(identity_file.read_text()) != identity:
            raise RuntimeError('experiment identity mismatch')
        atomic_json(identity_file, identity)
        ledger = BudgetLedger(project/'learning_costs.jsonl')
        ledger.reconcile_uncertain()
        seed_selected(42,device)
        model = ground.load_source().to(device)
        learner = ground.GroundLearner(model)
        latest = project/'latest.json'
        sampler = env = None
        number = level = streak = assessed = 0
        finished = False
        def save():
            path = project/f'round_{number:06d}_eval{assessed:06d}.pt'
            tmp = path.with_suffix('.tmp')
            with tmp.open('wb') as f:
                torch.save(dict(identity=identity, model=model.state_dict(), optimizer=learner.optimizer.state_dict(),
                                rng=rng_state(device), learner_rng=learner.rng.get_state(), round=number,
                                policy_updates=learner.policy_updates, value_updates=learner.value_updates,
                                level=level, streak=streak, assessed=assessed, finished=finished,
                                sampler=env.state_dict() if env else sampler, charged=ledger.totals()),f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp,path)
            atomic_json(latest,dict(path=path.name,sha256=sha256(path),completed_rounds=number,level=level))
            return path
        if latest.exists():
            receipt=json.loads(latest.read_text())
            path=project/receipt['path']
            if sha256(path)!=receipt['sha256']:
                raise RuntimeError('checkpoint hash mismatch')
            s=torch.load(path,map_location='cpu',weights_only=False)
            if s['identity']!=identity:
                raise RuntimeError('checkpoint experiment mismatch')
            ledger.assert_checkpoint_not_ahead(s['charged'])
            model.load_state_dict(s['model'],strict=True)
            learner.optimizer.load_state_dict(s['optimizer'])
            learner.rng.set_state(s['learner_rng'])
            number=learner.last_round=s['round']
            learner.policy_updates,learner.value_updates=s['policy_updates'],s['value_updates']
            level,streak,assessed,finished=s['level'],s['streak'],s['assessed'],s['finished']
            sampler=s['sampler']
            restore_rng(s['rng'],device)
            del s
        else:
            path=save()
        emit(event='loaded',source=ground.SOURCE_SHA,round=number,level=level,params='strict native V10 actor and critic')
        try:
            while not finished:
                if number and number%25==0 and assessed<number:
                    if env:
                        sampler=env.state_dict()
                        env.close()
                        env=None
                        release_host_memory()
                        torch.cuda.empty_cache()
                    report=run_evaluation(path,project/f'evaluations/{number:06d}',manifest=ground.manifest(level),
                                          code_sha256=identity['code'],device=device,policy=model,
                                          policy_identity=identity,ledger_path=project/'evaluation_costs.jsonl',
                                          budget_limit=EVALUATION_SAMPLE_CAP-eval_history)
                    level,streak,finished=ground.assess(report,level,streak)
                    assessed=number
                    path=save()
                    emit(event='assessment',round=number,next_level=level,streak=streak,finished=finished)
                if finished or (stop and number>=stop):
                    break
                limit=PROJECT_SAMPLE_CAP-historical
                charged=sum(ledger.totals().values())
                if charged+8096*48>limit:
                    emit(event='budget_exhausted',round=number,charged=charged,limit=limit)
                    break
                if env is None:
                    env=ground.GroundEnv(8096,device,level)
                    if sampler:
                        env.load_state_dict(sampler)
                next_round=number+1
                env.set_training_round(next_round)
                learner.prepare_round(next_round)
                uid=uuid.uuid4().hex
                emit(event='sampling',round=next_round,level=level)
                def reserve(step,n):
                    ledger.reserve(f'{uid}/{step}','ground_first',n,limit=limit,kind='learning',
                                   details=dict(round=next_round,level=level))
                def confirm(step,n):
                    ledger.mark_executed(f'{uid}/{step}')
                rollout,stats=collect_rollout(env,model,before_step=reserve,on_step=confirm,round_number=next_round)
                metrics=learner.update(rollout,next_round)
                del rollout
                if metrics['policy_updates'] < 1:
                    raise RuntimeError('no PPO update')
                ledger.record_update(uid,'ground_first',8096*48)
                number=next_round
                path=save()
                record=dict(completed_rounds=number,level=level,collection=stats,metrics=metrics,
                            resources=monitor.check(),checkpoint=path.name)
                with (project/'metrics.jsonl').open('a') as f:
                    print(json.dumps(record,allow_nan=False),file=f)
                emit(event='ppo_complete',round=number,level=level,physical_samples=stats['physical_samples'],
                     policy_updates=metrics['policy_updates'],checkpoint=path.name)
        finally:
            if env:
                env.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-ready',action='store_true')
    parser.add_argument('--stop-after',type=int)
    args=parser.parse_args()
    if not args.runtime_ready:
        from with_matched_cuda_driver import select_runtime
        child,_=select_runtime(os.environ)
        os.execve(sys.executable,[sys.executable,'-u',__file__,'--runtime-ready',*sys.argv[1:]],child)
    if os.environ.get('A2_GROUND_EAGER') == '1':
        import warp as wp
        wp.init()
        wp.set_mempool_enabled('cuda:1', False)
        print('Using eager GPU physics on cuda:1', flush=True)
    else:
        from with_safe_cuda_capture import install_capture_guard
        install_capture_guard()
    main(ROOT/'logs/a2_multiskill/d3_ground_first_N8096',args.stop_after)
