"""Bounded R1650 migration and PPO engineering check, never a training run."""
from collections import Counter
from pathlib import Path
import json
import os
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == '__main__' and '--runtime-ready' not in sys.argv:
    from with_matched_cuda_driver import select_runtime
    env, _ = select_runtime(os.environ)
    os.execve(sys.executable, [sys.executable, '-u', __file__, '--runtime-ready'], env)


def main():
    from with_safe_cuda_capture import install_capture_guard
    install_capture_guard()
    import torch
    from src.tasks.velocity.watch_your_step import training
    from src.tasks.velocity.watch_your_step.budget import EVALUATION_LIMIT
    from src.tasks.velocity.watch_your_step.common import cases
    from src.tasks.velocity.watch_your_step.common.checkpoint import atomic_json, sha256
    from src.tasks.velocity.watch_your_step.common.evaluation import EvaluationCosts
    from src.tasks.velocity.watch_your_step.common.resources import execution_lease, resolve_gpu
    from src.tasks.velocity.watch_your_step.curriculum import lesson_groups
    from src.tasks.velocity.watch_your_step.environment import Environment
    from src.tasks.velocity.watch_your_step.runtime import ROOT, save_checkpoint, load_checkpoint

    base = ROOT/'logs/watch_your_step'
    parent = base/'ppo_reward_v9_from1400/ppo_001650_fpm0013_481b5d5a0ca8.pt'
    digest = sha256(parent)
    assert digest == '832bf7f186a03344301fbd480e915741cca72e7aa4ca1c12ac4fdf645ee69b0b'
    device = 'cuda:1'
    gpu = resolve_gpu(device)
    assert gpu['index'] == 1
    with execution_lease(gpu):
        out = Path(tempfile.mkdtemp(prefix='smoke_core_v11_', dir=base))
        print(out, flush=True)
        torch.manual_seed(42)
        policy, fpm, source = load_checkpoint(parent, device, check_code=False)
        state, learner = training.migrate_ppo(policy, source['state'], 3)
        assert state['round'] == 1650 and state['seed'] == 42 and int(fpm.version) == 13
        assert state['curriculum']['level'] == 3 and not learner.optimizer.state
        assert learner.optimizer.param_groups[0]['lr'] == 5e-5
        assert Path(state['ledger_dir']) == base/'run'
        ledger = EvaluationCosts(base/'run/evaluation_costs.jsonl', limit=EVALUATION_LIMIT)
        before = ledger.report()
        groups = [lesson_groups(level)[i] for level,i in
                  [(0,1),(0,4),(3,1),(3,4),(4,5),(6,1),(8,1),(0,5)]]
        fixed = [cases.case_from_group(groups[i%8], i, suite='train', seed=42) for i in range(32)]
        # Engineering artifacts must never be resumed as a production run.
        state.update(phase='engineering',num_envs=32)
        path = save_checkpoint(out,policy,fpm,learner,state)
        policy,fpm,saved = load_checkpoint(path,device)
        for key in ('policy','fpm'):
            torch.testing.assert_close(saved[key],source[key],rtol=0,atol=0)
        learner = training.Learner(policy)
        learner.optimizer.load_state_dict(saved['optimizer'])
        phases = Counter()
        failures = Counter()

        class Probe(Environment):
            def step(self, actions):
                result = super().step(actions)
                _, reward, _, info = result
                assert torch.isfinite(reward).all()
                phases.update(info['frame']['phase'])
                for row in info['episodes']:
                    if not row['success']:
                        failures[fixed[row['env_id']]['task']] += 1
                return result

        class EngineeringLedger:
            def reserve(self,n,details):
                return ledger.reserve(n,dict(kind='engineering',run=out.name,step=details['step']))

            def commit(self,uid):
                ledger.commit(uid)

        env = Probe(32,predictor=fpm,device=device,level=3,fixed_cases=fixed,training=True)
        try:
            assert env.sim.model.body_mass.std(dim=0).max()>0
            assert env.sim.model.geom_friction[:,:,0].std(dim=0).max()>0
            # 150 steps approach + 100 braking. The last 48 steps include HOLD.
            with torch.no_grad():
                for step in range(216):
                    uid = ledger.reserve(32,dict(kind='engineering',run=out.name,warmup=step))
                    env.step(policy(env.observe()))
                    ledger.commit(uid)
            batch = learner.collect(env,EngineeringLedger(),horizon=48)
            assert batch['samples']==1536 and {'WALK','CLIMB','DOWN','DECEL','HOLD'} <= phases.keys()
            from src.tasks.velocity.watch_your_step.learning import behavior_distribution
            with torch.no_grad():
                obs = {k:v.to(device) for k,v in batch['obs'].items()}
                old = behavior_distribution(policy,obs)
                diff = old.log_prob(batch['actions'].to(device)).sum(-1)-batch['log_prob'].to(device)
                replay_error = float(diff.abs().max())
                print('max_log_prob_error',replay_error,flush=True)
                assert replay_error < .001
            metrics = learner.update(batch,fpm)
            with torch.no_grad():
                new = behavior_distribution(policy,obs)
                kl = float(torch.distributions.kl_divergence(old,new).sum(-1).mean())
            print('migration',metrics,'post_update_kl',kl,flush=True)
            if metrics['kl'] >= .1 or kl >= .1:
                torch.save(batch,out/'diagnostic_batch.pt')
            assert 0 <= kl < .1
            assert metrics['updates']>0 and 0 <= metrics['kl'] < .1
            after = save_checkpoint(out,policy,fpm,learner,state)
            reloaded,fp,snap = load_checkpoint(after,device)
            assert snap['updates']==learner.updates and snap['optimizer']['state']
            assert any(not torch.equal(v,source['policy'][k]) for k,v in snap['policy'].items()
                       if k.startswith('actor.'))
            torch.testing.assert_close(snap['fpm'],source['fpm'],rtol=0,atol=0)
            with torch.no_grad():
                torch.testing.assert_close(reloaded(env.observe()),policy(env.observe()),rtol=0,atol=0)
            result = dict(engineering_only=True,device=gpu,source_sha256=digest,
                          checkpoint=after.name,checkpoint_sha256=sha256(after),state=state,
                          fpm_version=int(fp.version),phases=phases,failed_episodes=failures,
                          rollout_samples=batch['samples'],metrics=metrics,
                          adam_eps=learner.optimizer.param_groups[0]['eps'],
                          max_log_prob_error=replay_error,post_update_kl=kl,
                          before=before,after=ledger.report())
        finally:
            env.close()
        print(json.dumps(result,allow_nan=False),flush=True)
        atomic_json(out/'result.json',result)


if __name__ == '__main__':
    main()
