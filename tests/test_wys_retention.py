import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.tasks.velocity.watch_your_step import budget, retention, training
from src.tasks.velocity.watch_your_step.common import cases
from src.tasks.velocity.watch_your_step.common.checkpoint import atomic_json, sha256
from src.tasks.velocity.watch_your_step.curriculum import Curriculum, manifest
from src.tasks.velocity.watch_your_step.learning import Learner
from src.tasks.velocity.watch_your_step.model import Policy
from src.tasks.velocity.watch_your_step.perception import Predictor
from src.tasks.velocity.watch_your_step.runtime import load_checkpoint, save_checkpoint, SESSION_CODE


@pytest.fixture
def source(tmp_path):
    policy = Policy()
    fpm = Predictor()
    fpm.version.fill_(12)
    learner = Learner(policy)
    weight = next(policy.parameters())
    weight.grad = torch.ones_like(weight)
    learner.optimizer.step()
    learner.updates = 40
    state = dict(phase='ppo', round=1250, assessed=1200, num_envs=8, gravel_rounds=400,
                 fpm_refit_at=1100, curriculum=Curriculum(5,1).state_dict(),
                 reward_version=training.REWARD_VERSION, ledger_dir=str(tmp_path))
    path = save_checkpoint(tmp_path, policy, fpm, learner, state)
    return state, path, policy, fpm, learner


def report(expected, path, backward=20):
    summaries = {}
    for c in expected:
        selected = c['terrain']['kind']=='flat' and c['command'][0]==-.5
        summaries[c['group_id']] = dict(denominator=20, successes=backward if selected else 20)
    return dict(summaries=summaries, successes=sum(s['successes'] for s in summaries.values()),
                manifest_sha256=cases.digest(expected), checkpoint_sha256=sha256(path),
                denominator=len(expected), level=5, complete_suite=True, gait_passed=True,
                passed=False, watch_your_step_suite='development', invalid_count=0,
                identity=dict(code_sha256=SESSION_CODE))


def test_guard_detects_one_speed_even_when_aggregate_passes(source):
    state,path,_,_,_ = source
    rows = manifest(5)
    retention.assess(state,report(rows,path,19),rows,path)
    good = report(rows,path)
    assert not retention.assess(state,good,rows,path)
    assert state['retention']['best']['flat:-0.50']==1.
    assert not retention.assess(state,report(rows,path,18),rows,path)
    lost = report(rows,path,17)
    assert lost['successes']/lost['denominator'] > .99
    assert retention.assess(state,lost,rows,path)=={'flat:-0.50':dict(best=1.,actual=.85)}
    assert state['retention']['strikes']==1
    assert not retention.assess(state,good,rows,path)
    assert state['retention']['strikes']==0
    for key,value in [('complete_suite',False),('invalid_count',1),('manifest_sha256','wrong'),
                      ('checkpoint_sha256','wrong'),('denominator',0),('level',6)]:
        with pytest.raises(ValueError):
            retention.assess(state,dict(good,**{key:value}),rows,path)
    with pytest.raises(ValueError):
        retention.assess(state,dict(good,summaries={}),rows,path)


def test_verified_seed_and_clean_reward_upgrade(source,tmp_path):
    state,graded,policy,fpm,learner = source
    result = report(manifest(5),graded)
    atomic_json(tmp_path/'evaluations/ppo_001250/watch_your_step_result.json',result)
    state['assessed']=1250
    parent=save_checkpoint(tmp_path,policy,fpm,learner,state)
    _,_,saved=load_checkpoint(parent,'cpu')
    clean=Learner(policy)
    retention.seed_from_parent(parent,tmp_path/'child',saved,state,policy,fpm,clean)
    guard=state.pop('retention')
    assert guard['anchor']['round']==1250
    snap=load_checkpoint(guard['anchor']['path'],'cpu')[2]
    assert not snap['optimizer']['state']
    saved['fpm']['version'].fill_(13)
    with pytest.raises(ValueError,match='parent networks'):
        retention.seed_from_parent(parent,tmp_path/'child',saved,state,policy,fpm,clean)


def test_rollback_resume_stops_after_three_collapses(source,tmp_path,monkeypatch):
    state,path,policy,fpm,learner = source
    rows=manifest(5)
    retention.assess(state,report(rows,path),rows,path)
    protected_weight=next(policy.parameters()).clone()
    resets=[]
    class Env:
        num_envs=8
        def __init__(self,*args,**kwargs):pass
        def state_dict(self):return dict(cursor=4321)
        def load_state_dict(self,s):
            assert not self.fpm_trace.phases
            resets.append(s['cursor'])
        def close(self):pass

    monkeypatch.setattr(training,'Environment',Env)
    monkeypatch.setattr(budget,'plan',lambda *args:{})
    monkeypatch.setattr(training,'evaluate',lambda path,*a,**kw:report(rows,path,0))
    monkeypatch.setattr(Curriculum,'assess',lambda *a:pytest.fail('must reject before promotion'))
    for strikes in range(1,4):
        state.update(round=1250+50*strikes, assessed=1200+50*strikes)
        with torch.no_grad():
            next(policy.parameters()).fill_(.2)
            fpm.version.fill_(15)
        learner.updates=55
        learner.optimizer.state.clear()
        save_checkpoint(tmp_path,policy,fpm,learner,state)
        training.train(SimpleNamespace(output=tmp_path,device='cpu',num_envs=8,stop_after=state['round']))
        receipt=json.loads((tmp_path/'latest.json').read_text())
        _,_,payload=load_checkpoint(tmp_path/receipt['path'],'cpu')
        state=payload['state']
        assert state['retention']['strikes']==strikes
        assert state['curriculum']==Curriculum(5,0).state_dict()
        assert state['assessed']==state['round']==1250+50*strikes
        assert state['ledger_dir']==str(tmp_path) and state['gravel_rounds']==400
        assert payload['sampler']==dict(cursor=4321)
        assert payload['fpm']['version']==12 and payload['updates']==55
        torch.testing.assert_close(payload['policy']['std'],protected_weight)
        assert payload['optimizer']['state']
        assert payload['optimizer']['param_groups'][0]['lr']==retention.RECOVERY_LR
    assert resets==[4321,4321]
    assert state['phase']=='regression_stopped'
    Path(state['retention']['anchor']['path']).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='hash mismatch'):
        retention.rollback(state,policy,fpm,learner)


def test_partial_progress_warning_and_recovery_limit(source):
    state,path,_,_,learner=source
    rows=manifest(5)
    retention.assess(state,report(rows,path),rows,path)
    state['retention']['strikes']=1
    low=dict(backward_progress_ratio=.79)
    assert [retention.after_update(state,learner,low) for _ in range(4)]==[False,False,True,False]
    assert low['learning_rate']==retention.RECOVERY_LR
    assert not retention.after_update(state,learner,dict(backward_progress_ratio=.8))
    assert not state['retention']['low_progress_rounds']


def test_v9_catches_loss_of_one_rough_stop_despite_family_average(source):
    state,path,_,_,_ = source
    rows = manifest(5)
    retention.assess(state,report(rows,path),rows,path)
    lost = report(rows,path)
    group = next(r['group_id'] for r in rows if r['terrain']['kind']=='rough'
                 and not r['terrain'].get('gravel') and r['task']=='STOP' and r['command'][0]==-.3)
    lost['summaries'][group]['successes'] = 0
    lost['successes'] -= 20
    assert retention.ground_rates(lost,rows)['rough:-0.30'] == .875
    assert retention.assess(state,lost,rows,path) == {'group:'+group:dict(best=1.,actual=0.)}


@pytest.mark.parametrize('level,task',[(5,'STOP'),(6,'UP'),(9,'DOWN')])
def test_v9_protects_gravel_and_stairs_after_promotion(source,level,task):
    state,path,_,_,_ = source
    rows = manifest(level)
    state['curriculum']['level'] = level
    passed = dict(report(rows,path),level=level,passed=True)
    retention.assess(state,passed,rows,path)
    group = next(r['group_id'] for r in rows if r['task']==task
                 and (level!=5 or r['terrain'].get('gravel')))
    assert 'group:'+group not in state['retention']['skills']
    retention.protect_promotion(state,passed,path)
    state['curriculum']['level'] += 1
    review = manifest(level+1)
    regression = dict(report(review,path),level=level+1)
    regression['summaries'][group]['successes'] = 14
    regression['successes'] -= 6
    assert 'group:'+group in retention.assess(state,regression,review,path)


def test_v9_high_speed_gait_retained_without_changing_promotion_gate(source):
    state,path,_,_,_ = source
    rows = manifest(5)
    evidence = report(rows,path)
    group = next(r['group_id'] for r in rows if r['task']=='STOP'
                 and r['terrain']['kind']=='flat' and r['command'][0]==-.5)
    gait = dict(speed=-.5,denominator=20,successes=20,quality_sum=19.)
    evidence['summaries'][group]['gait'] = gait
    assert not retention.assess(state,evidence,rows,path)
    gait['quality_sum'] = 13.
    assert 'gait:-0.50' in retention.assess(state,evidence,rows,path)


def test_v9_group_peak_survives_a_better_aggregate_anchor(source):
    state,path,_,_,_ = source
    rows = manifest(5)
    old = report(rows,path)
    group = next(c['group_id'] for c in rows if c['terrain']['kind']=='rough'
                 and not c['terrain'].get('gravel') and c['task']=='STOP' and c['command'][0]==-.5)
    current = next(c['group_id'] for c in rows if c['terrain'].get('gravel'))
    old['summaries'][current]['successes'] = 10
    old['successes'] -= 10
    retention.assess(state,old,rows,path)
    better = report(rows,path)
    better['summaries'][group]['successes'] = 16
    better['successes'] -= 4
    assert not retention.assess(state,better,rows,path)
    assert state['retention']['anchor']['successes'] == better['successes']
    assert state['retention']['skills']['group:'+group] == 1.
    better['summaries'][group]['successes'] = 13
    better['successes'] -= 3
    assert 'group:'+group in retention.assess(state,better,rows,path)


def test_v10_migration_separates_legacy_and_stricter_peaks(source):
    _,path,*_ = source
    rows=manifest(5)
    old=report(rows,path)
    gid=next(c['group_id'] for c in rows if c['task']=='STOP'
             and c['terrain']['kind']=='flat' and c['command'][0]==.3)
    windows={i:dict(passed=True,quality=.85,foot_peak_m=[.03,.03,.12,.045]) for i in range(20)}
    old['summaries'][gid]['gait']=dict(speed=.3,denominator=20,successes=20,quality_sum=17.,cases=windows)
    skills=retention.migrated_skills(old,5,dict(skills={'gait:+0.30':1.}))
    assert skills['gait:+0.30']==0 and skills['legacy:gait:+0.30']==1.


def test_v10_zero_history_blocks_promotion_without_rollback_then_protects_repair(source,tmp_path):
    state,path,policy,fpm,learner=source
    rows=manifest(5)
    gid=next(c['group_id'] for c in rows if c['task']=='STOP'
             and c['terrain']['kind']=='flat' and c['command'][0]==.6)
    def probe(checkpoint,score):
        r=report(rows,checkpoint)
        r['gait_passed']=score>=16
        r['summaries'][gid]['gait']=dict(speed=.6,denominator=20,successes=score,quality_sum=float(score))
        return r
    zero=probe(path,0)
    state['retention']=dict(best=retention.ground_rates(zero,rows),skills=retention.skill_rates(zero,5),
                            strikes=0,anchor=retention._anchor(path,zero,state['round']))
    guard=state['retention']
    for _ in range(3):
        assert not retention.assess(state,zero,rows,path)
    assert not guard['strikes']
    state['round']+=50
    fpm.version.fill_(13)
    repaired=save_checkpoint(tmp_path,policy,fpm,learner,state)
    assert not retention.assess(state,probe(repaired,16),rows,repaired)
    assert guard['repair_anchor']['round']==state['round']
    assert guard['anchor']['round']==1250
    assert 'gait:+0.60' in retention.assess(state,zero,rows,path)
    fpm.version.fill_(14)
    retention.rollback(state,policy,fpm,learner)
    assert int(fpm.version)==13
