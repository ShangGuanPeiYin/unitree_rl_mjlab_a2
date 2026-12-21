"""Task scores select an artifact and never alter training state."""
import pytest
from src.tasks.velocity.watch_your_step import retention,training
from src.tasks.velocity.watch_your_step.common import cases
from src.tasks.velocity.watch_your_step.common.checkpoint import sha256
from src.tasks.velocity.watch_your_step.common.evaluation import EvaluationCosts
from src.tasks.velocity.watch_your_step.curriculum import Curriculum,lesson_groups,manifest,training_groups
from src.tasks.velocity.watch_your_step.learning import ENTROPY_WEIGHT,PPO_MAX_LR
from src.tasks.velocity.watch_your_step.model import Policy


def test_best_uses_global_rate_not_count_or_gait(tmp_path):
    state=dict(phase='ppo',round=1650,curriculum=Curriculum(3).state_dict())
    def record(scores):
        path=tmp_path/'evaluated.pt'
        path.write_bytes(bytes(scores))
        rows={str(i):dict(denominator=20,successes=n,gait=dict(quality_sum=0.))
              for i,n in enumerate(scores)}
        report=dict(complete_suite=True,level=3,watch_your_step_suite='development',invalid_count=0,
                    successes=sum(scores),denominator=20*len(scores),summaries=rows,
                    checkpoint_sha256=sha256(path))
        return retention.record(tmp_path,state,report,path)
    assert record([20,16])=={'0':1.,'1':.8}
    for _ in range(4):
        record([20,20,0])
    assert (tmp_path/'best.pt').read_bytes()==bytes([20,16])
    assert state['phase']=='ppo' and 'retention' not in state
    record([19])
    assert sha256(tmp_path/'best.pt')==state['best']['sha256']
    with pytest.raises(ValueError):
        record([21])


def test_final_manifest_identical_to_v10_and_each_group_taught_once():
    assert [len(lesson_groups(i)) for i in range(12)]==[22,11,22,11,18,9,6,9,6,9,9,9]
    for level in range(12):
        current,review=training_groups(level)
        assert not {c['group_id'] for c in current} & {c['group_id'] for c in review}
    rows=manifest(11,True)
    assert len(rows)==14100
    assert cases.digest(rows)=='c189c62e05f7b29fef9bd1ba0b16176f06fe1345491e5239c7be7bf7fc36a8c7'


def test_migration_drops_old_guards_preserves_pending_and_ledger():
    old=dict(phase='ppo',curriculum=Curriculum(5,1).state_dict(),round=1650,assessed=1600,
             ledger_dir='parent',flat_options={},retention=dict(strikes=2),gravel_rounds=800)
    state,learner=training.migrate_ppo(Policy(),old,None)
    assert state==dict(phase='ppo',curriculum=Curriculum(3).state_dict(),round=1650,assessed=1600,
                       ledger_dir='parent',reward_version='wys-core-v11')
    assert not learner.optimizer.state and learner.optimizer.param_groups[0]['lr']==5e-5
    assert PPO_MAX_LR==2e-4 and .003<=ENTROPY_WEIGHT<=.005
    assert training.migrate_ppo(Policy(),old,4)[0]['curriculum']['level']==4
    with pytest.raises(ValueError):
        training.migrate_ppo(Policy(),old,12)


def test_engineering_budget_includes_legacy_receipts(tmp_path):
    path=tmp_path/'ledger.jsonl'
    ledger=EvaluationCosts(path)
    for n in (1_950_798,20_000_000-1_950_798):
        ledger.commit(ledger.reserve(n,dict(kind='engineering')))
    reloaded=EvaluationCosts(path)
    assert reloaded.report()['engineering_executed_samples']==20_000_000
    with pytest.raises(RuntimeError,match='engineering physical budget'):
        reloaded.reserve(1,dict(kind='engineering'))
    reloaded.commit(reloaded.reserve(1,dict(kind='development')))


def test_pending_legacy_gate_grades_new_artifact_before_sampling(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from src.tasks.velocity.watch_your_step import budget
    from src.tasks.velocity.watch_your_step.learning import Learner
    from src.tasks.velocity.watch_your_step.perception import Predictor
    from src.tasks.velocity.watch_your_step.runtime import save_checkpoint,load_checkpoint
    for name in ('learning','evaluation','fpm'):
        (tmp_path/f'{name}_costs.jsonl').touch()
    state=dict(phase='ppo',curriculum=Curriculum(5,1).state_dict(),round=1650,assessed=1600,
               ledger_dir=str(tmp_path),seed=42,num_envs=32,reward_version='wys-task-v9',fpm_refit_at=1600)
    p=Policy()
    f=Predictor()
    f.version.fill_(13)
    parent=save_checkpoint(tmp_path,p,f,Learner(p),state)
    out=tmp_path/'child'
    seen=[]
    class Env:
        def __init__(self,*args,**kwargs):
            assert kwargs['level']==3
        def load_state_dict(self, sampler):
            assert sampler==dict(lesson=3)
        def state_dict(self):
            return dict(lesson=3)
        def close(self):
            seen.append('closed')
    def evaluate(path,output,policy,predictor,rows,**kw):
        assert path.parent==out and path!=parent and kw['level']==3
        payload=load_checkpoint(path,'cpu')[2]
        assert payload['state']['reward_version']=='wys-core-v11'
        assert not payload['optimizer']['state']
        seen.append(path)
        groups={r['group_id']:dict(successes=20,denominator=20) for r in rows}
        groups[rows[-1]['group_id']]['successes']=13
        return dict(summaries=groups,denominator=len(rows),successes=len(rows)-7,level=3,
                    invalid_count=0,complete_suite=True,watch_your_step_suite='development',
                    checkpoint_sha256=sha256(path),manifest_sha256=cases.digest(rows),passed=False)
    monkeypatch.setattr(training,'evaluate',evaluate)
    monkeypatch.setattr(training,'Environment',Env)
    monkeypatch.setattr(budget,'plan',lambda *a:{})
    args=SimpleNamespace(output=out,continue_from=parent,start_level=3,device='cpu',num_envs=32,stop_after=1650)
    training.train(args)
    assert len(seen)==2 and seen[1]=='closed'
    assert sha256(out/'best.pt')==sha256(seen[0])
    args.continue_from=None
    with pytest.raises(ValueError,match='start-level'):
        training.train(args)
    args.start_level=None
    training.train(args)
    assert len(seen)==3 and seen[-1]=='closed'


def test_final_thresholds_independent_of_development_gate(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from src.tasks.velocity.watch_your_step import evaluation,curriculum
    rows=manifest(11,True)
    scores={r['group_id']:dict(denominator=100,successes=90 if r['task'] in
            ('FLAT','ROUGH','STOP','STAND') else 95) for r in rows}
    monkeypatch.setattr(curriculum,'manifest',lambda *args:rows)
    monkeypatch.setattr(evaluation,'run_evaluation',lambda *a,**kw:dict(summaries=scores,invalid_count=0))
    def passed():
        return evaluation.evaluate(None,tmp_path,None,SimpleNamespace(version=13),rows,
                                   device='cpu',ledger_path=tmp_path/'ledger',final=True,level=11)['passed']
    assert passed()
    for row in (rows[0],rows[-1]):
        score=scores[row['group_id']]
        score['successes']-=1
        assert not passed()
        score['successes']+=1


def test_gravel_half_current_half_review_without_tiers():
    from types import SimpleNamespace
    from src.tasks.velocity.watch_your_step.environment import Environment
    current,review=training_groups(3)
    env=SimpleNamespace(fixed_cases=None,adaptation_cases=None,sample_cursor=[0]*32,
                        num_envs=32,current_groups=current,review_groups=review,seed=42,lesson=3)
    for _ in range(4):
        rows=[Environment._new_case(env,i) for i in range(32)]
        assert all(bool(r['terrain'].get('gravel'))==(i%2==0) for i,r in enumerate(rows))
        assert all(r['terrain']['amplitude']==.08 for r in rows[::2])
        assert {r['group_id'] for r in rows[::2]}=={r['group_id'] for r in current}
