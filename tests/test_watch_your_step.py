import math
import copy
import json
from pathlib import Path
import pytest
import torch
from src.tasks.velocity.watch_your_step.model import Policy, ACTOR_KEYS, transfer_state
from src.tasks.velocity.watch_your_step.perception import Predictor, future_labels, gather_scan
from src.tasks.velocity.watch_your_step.curriculum import LEVELS, lesson_groups, manifest, Curriculum
from src.tasks.velocity.watch_your_step.common import cases
from src.tasks.velocity.watch_your_step.conversion import initialize
from src.tasks.velocity.watch_your_step.runtime import ROOT, save_checkpoint, load_checkpoint, Ledger
from src.tasks.velocity.watch_your_step.learning import Learner, advantages

def observation(n=4):
    return dict(proprio=torch.randn(n,45),history=torch.randn(n,5,45),
                route_error=torch.randn(n,3),foothold_scan=torch.randn(n,204),
                privileged=torch.randn(n,35),critic_heightmap=torch.randn(n,3,40,30))

def test_source_transfer_and_actor_isolation():
    policy,teacher,report=initialize(ROOT/'weights/watch_your_step/full175.pt')
    assert report['copied_equal'] and len(report['copied'])==45
    assert not any('map_encoder' in k for k in policy.actor.state_dict())
    obs=observation();before=policy(obs)
    obs['critic_heightmap'].fill_(float('nan'));obs['privileged'].fill_(float('nan'))
    torch.testing.assert_close(before,policy(obs),rtol=0,atol=0)
    with pytest.raises(KeyError):policy({k:v for k,v in obs.items() if k!='foothold_scan'})

def test_actor_freeze_schedule():
    p=Policy();p.adaptation_parameters(50)
    assert all(v.requires_grad==k.startswith('actor.local_encoder.') for k,v in p.named_parameters())
    p.adaptation_parameters(51)
    assert all(v.requires_grad==k.startswith('actor.') for k,v in p.named_parameters())
    p.enable_ppo();assert all(v.requires_grad for v in p.parameters())

def test_future_labels_mask_boundaries_and_stance():
    contact=torch.ones(9,1,4,dtype=torch.bool);contact[2:4]=False;contact[6:7]=False
    feet=torch.zeros(9,1,4,3);feet[4:6,:,:,0]=4;feet[7:,:,:,0]=7
    root=torch.zeros(9,1,3);quat=torch.tensor([1.,0,0,0]).expand(9,1,4)
    episode=torch.zeros(9,1,dtype=torch.long);episode[8:]=1
    labels,mask=future_labels(contact,root,quat,feet,episode)
    assert labels[0,0,0,0]==4 and labels[4,0,0,0]==7
    assert not mask[7:].any() and mask[:7].all()

def test_future_labels_match_official_where_observed():
    from src.tasks.velocity.watch_your_step.vendor.official_labels import compute_strictly_future_contact_positions
    contact=torch.ones(12,2,4,dtype=torch.bool);contact[2:4]=False;contact[7:9]=False
    root=torch.randn(12,2,3);q=torch.tensor([.9238795,0.,0.,.3826834]).expand(12,2,4)
    feet=torch.randn(12,2,4,3)
    labels,mask=future_labels(contact,root,q,feet,torch.zeros(12,2,dtype=torch.long))
    poses=torch.cat((feet,torch.zeros(12,2,4,4)),dim=-1).flatten(2)
    official=compute_strictly_future_contact_positions(contact.transpose(0,1),torch.cat((root,q),-1).transpose(0,1),poses.transpose(0,1),torch.zeros(2,12)).transpose(0,1).reshape(12,2,4,3)
    torch.testing.assert_close(labels[mask],official[...,:2][mask])

def test_patch_gathers_actual_cells_and_replicates_edges():
    h=torch.zeros(1,3,40,30);h[:,1]=1
    h[:,0]=torch.arange(1200).reshape(40,30)/1200
    p=torch.tensor([[0.,0.,.4]]);q=torch.tensor([[1.,0.,0.,0.]])
    xy=torch.tensor([[[0.,0.],[.2,.1],[-100.,0.],[100.,100.]]])
    scan,ids,valid=gather_scan(h,p,torch.zeros(1),p,q,xy)
    assert scan.shape==(1,204) and valid.all()
    torch.testing.assert_close(scan.reshape(1,4,51)[...,2:],-h[:,0].flatten(1)[:,ids[0]]*1.5-.4)
    assert (ids[0,2]//30==0).all() and (ids[0,3]==1199).all()

def test_map_frame_rotation_and_translation():
    h=torch.zeros(1,3,40,30);h[:,1]=1
    old=torch.tensor([[1.,2.,.4]]);base=torch.tensor([[1.,2.,.4]])
    yaw=torch.tensor([torch.pi/2]);q=torch.tensor([[2**-.5,0.,0.,2**-.5]])
    xy=torch.tensor([[[.1,.2]]*4])
    a=gather_scan(h,old,yaw,base,q,xy)[1]
    b=gather_scan(h,torch.tensor([[0.,0.,.4]]),torch.zeros(1),torch.tensor([[0.,0.,.4]]),torch.tensor([[1.,0.,0.,0.]]),xy)[1]
    assert torch.equal(a,b)

def test_no_sideways_or_turns_in_any_curriculum():
    assert len(LEVELS)==12
    for level in range(len(LEVELS)):
        for row in manifest(level):
            assert row['command'][1:]==[0.,0.] or tuple(row['command'][1:])==(0.,0.)
            assert row['max_steps']>0
            if row['task']=='STOP':assert row['command']==row['pre_command']
    stops=[r for r in manifest(0) if r['task']=='STOP']
    assert set(r['command'][0] for r in stops)=={.3,.6,-.15,-.3,-.5}

def test_train_and_eval_geometry_streams_disjoint():
    g=lesson_groups(1)[0]
    train=set(cases.training_seed_pool(g['terrain']))
    dev={cases.case_from_group(g,i)['terrain']['terrain_seed'] for i in range(20)}
    final={cases.case_from_group(g,i,suite='final')['terrain']['terrain_seed'] for i in range(100)}
    assert not train&dev and not final&dev and not train&final

def test_gate_needs_two_complete_passes():
    expected=manifest(0);c=Curriculum()
    result=dict(manifest_sha256=cases.digest(expected),invalid_count=0,summaries={x['group_id']:dict(passed=True,denominator=20,successes=18) for x in expected})
    assert not c.assess(result,expected)
    assert c.assess(result,expected) and c.level==1
    result['manifest_sha256']='wrong'
    with pytest.raises(ValueError):c.assess(result,expected)

def test_gae_terminal_does_not_leak_reset_values():
    r=torch.tensor([[1.],[2.]]);v=torch.tensor([[10.],[1000.]])
    a,ret=advantages(r,v,torch.tensor([[True],[True]]),torch.tensor([9999.]))
    torch.testing.assert_close(ret,r)

def test_update_and_checkpoint_are_reproducible(tmp_path):
    torch.manual_seed(42);p=Policy();f=Predictor();f.version.fill_(1);learner=Learner(p,microbatch=2)
    obs=observation(8);batch=dict(obs={k:obs[k] for k in ACTOR_KEYS},version=1,samples=8,target=torch.randn(8,12),features=torch.randn(8,64))
    learner.update(batch,f,1)
    state=dict(phase='adaptation',round=1)
    path=save_checkpoint(tmp_path,p,f,learner,state)
    next_path=save_checkpoint(tmp_path,p,f,learner,state)
    assert path!=next_path and path.exists()
    q,f2,saved=load_checkpoint(path,'cpu');other=Learner(q,microbatch=2)
    other.optimizer.load_state_dict(saved['optimizer']);other.rng.set_state(saved['learner_rng']);other.updates=saved['updates']
    learner.update(batch,f,2);other.update(batch,f2,2)
    for a,b in zip(p.parameters(),q.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)
    with pytest.raises(ValueError):learner.update(dict(batch,version=2),f,3)

def test_budget_uncertain_not_refunded(tmp_path):
    p=tmp_path/'ledger';l=Ledger(p,'adaptation',10);l.reserve(7,{})
    l=Ledger(p,'adaptation',10)
    assert l.report()['uncertain']['learning:adaptation']==7
    with pytest.raises(RuntimeError):l.reserve(4,{})

def test_partial_suite_and_early_final_rejected(tmp_path):
    from src.tasks.velocity.watch_your_step.evaluation import evaluate
    p=Policy();f=Predictor();f.version.fill_(1)
    with pytest.raises(ValueError):evaluate(None,tmp_path,p,f,manifest(0)[:20],device='cpu',ledger_path=tmp_path/'cost')
    with pytest.raises(ValueError):evaluate(None,tmp_path,p,f,manifest(0,True),device='cpu',ledger_path=tmp_path/'cost',final=True)

def test_resume_services_pending_gate_before_next_rollout(tmp_path,monkeypatch):
    import src.tasks.velocity.watch_your_step.training as training
    from types import SimpleNamespace
    p=Policy();f=Predictor();f.version.fill_(1);l=Learner(p)
    state=dict(phase='adaptation',round=25,assessed=0,adaptation_streak=0,reward_version=training.REWARD_VERSION,
               curriculum=Curriculum().state_dict(),num_envs=2,seed=42,fpm_refit_at=25)
    save_checkpoint(tmp_path,p,f,l,state)
    events=[]
    class Env:
        def __init__(self,*a,**k):pass
        def close(self):pass
    monkeypatch.setattr(training,'Environment',Env)
    monkeypatch.setattr(training,'load_teacher',lambda *a:object())
    monkeypatch.setattr(training,'evaluate',lambda *a,**k: events.append('evaluated') or {'passed':False})
    monkeypatch.setattr(Learner,'collect',lambda *a,**k: pytest.fail('must evaluate before sampling'))
    training.train(SimpleNamespace(output=tmp_path,device='cpu',num_envs=2,stop_after=25))
    receipt=json.loads((tmp_path/'latest.json').read_text())
    assert events==['evaluated'] and receipt['state']['assessed']==25

def test_restart_requires_actual_signed_distance():
    from src.tasks.velocity.watch_your_step.common.tasks import TaskState
    for v in (.3,-.3):
        g=cases._group('STOP',cases.terrain(),(v,0,0),restart_m=3.,stop_mode='ramp_2s')
        t=TaskState(cases.case_from_group(g));t._enter('RESTART',0.)
        row=dict(position=[0.,0.,.4],failure=False)
        for _ in range(251):assert not t.advance(row)['done']
        row['position'][0]=3.01 if v>0 else -3.01
        assert t.advance(row)['success']

@pytest.fixture
def reward_frame():
    n=2
    frame=dict(command=torch.tensor([[.3,0,0],[-.3,0,0]]),body_velocity=torch.tensor([[.3,0,0],[-.3,0,0]]),
      body_angular_velocity=torch.zeros(n,3),reward_contact=torch.ones(n,4,dtype=torch.bool),
      physical_failure=torch.ones(n,dtype=torch.bool),delta_world=torch.tensor([[.006,0,0],[-.006,0,0]]),
      direction_xy=torch.tensor([[1.,0],[-1.,0]]),safe_support=torch.ones(n,4,dtype=torch.bool),
      foot_tangent_speed=torch.zeros(n,4),q=torch.zeros(n,12),q0=torch.zeros(n,12),torque=torch.zeros(n,12),
      qdot=torch.zeros(n,12),previous_qdot=torch.zeros(n,12),action=torch.zeros(n,12),previous_action=torch.zeros(n,12),
      undesired_contact=torch.zeros(n,dtype=torch.bool),success=torch.zeros(n,dtype=torch.bool))
    frame.update(request=frame['command'].clone(),route_enabled=torch.zeros(n,dtype=torch.bool),
                 v_body=frame['body_velocity'], yaw_rate=torch.zeros(n),stable=torch.ones(n,dtype=torch.bool),
                 hold_phase=torch.zeros(n,dtype=torch.bool), hold_drift_m=torch.zeros(n))
    frame.update(on_rough=torch.zeros(n,dtype=torch.bool),clearance=torch.full((n,),.36),
                 roll_deg=torch.zeros(n),pitch_deg=torch.zeros(n),relative_attitude_deg=torch.zeros(n,2))
    frame.update(cruise=torch.ones(n,dtype=torch.bool),contact_raw=frame['reward_contact'].clone(),
                 foot_surface_valid=torch.ones(n,4,dtype=torch.bool),foot_surface_height=torch.zeros(n,4),
                 foot_site_z=torch.full((n,4),.032),foot_velocity=torch.zeros(n,4,3),
                 surface_normal=torch.tensor([[0.,0.,1.]]*n),root_quat=torch.tensor([[1.,0.,0.,0.]]*n),
                 plane_offset=torch.tensor([[0.,0.,.38]]*n))
    return frame


def test_success_reward_cannot_mask_physical_failure(reward_frame):
    from src.tasks.velocity.watch_your_step.rewards import compute_reward
    frame=reward_frame
    reward,terms=compute_reward(frame)
    assert (reward<-19).all() and not terms['raw']['progress'].any()
    frame['physical_failure'].fill_(False);r,_=compute_reward(frame)
    torch.testing.assert_close(r[0],r[1])
    baseline=compute_reward(frame)[1]['raw']
    frame['v_body']=frame['v_body']*(2/3)
    frame['delta_world']*=2/3
    slow=compute_reward(frame)[1]['raw']
    expected=.65*math.exp(-(.1/.07)**2)+.35*math.exp(-(.1/.15)**2)
    torch.testing.assert_close(slow['tracking_x'],torch.full_like(slow['tracking_x'],expected),atol=1e-5,rtol=0)
    assert (slow['shortfall']>0).all()
    frame['delta_world']*=-1
    assert (compute_reward(frame)[1]['raw']['progress']<0).all()
    frame['delta_world']*=-3
    torch.testing.assert_close(compute_reward(frame)[1]['raw']['progress'],baseline['progress'])
    frame['command'].fill_(0.)
    for name in ('hold_pose','hold_support','hold_linear','hold_angular','hold_feet','hold_joints'):
        assert not baseline[name].any()
    frame['hold_phase'].fill_(True)
    frame['stable'][1]=False
    frame['hold_drift_m'][0]=.15
    reward,terms=compute_reward(frame)
    assert torch.isfinite(reward).all() and not terms['raw']['shortfall'].any()
    assert terms['raw']['stand'].tolist()==[1,0] and terms['raw']['drift'].tolist()==pytest.approx([math.log1p(1.5),0])

    frame['stable'].fill_(False)
    frame['hold_drift_m'][1]=.30
    frame['v_body'][0].zero_()
    frame['safe_support'][1,0]=False
    frame['body_angular_velocity'][1,0]=.2
    frame['foot_tangent_speed'][1,0]=.12
    frame['qdot'][1,0]=1.
    raw=compute_reward(frame)[1]['raw']
    for name in ('hold_support','hold_linear','hold_angular','hold_feet','hold_joints'):
        assert raw[name][0]>raw[name][1]>0
    assert raw['drift'][1]>raw['drift'][0]>0


@pytest.mark.parametrize('speed',[.3,-.3])
@pytest.mark.parametrize('suite,angle,full',[('dev',0.,False),('dev',math.pi/2,True),
                                             ('train',math.pi/2,False),('train',math.pi/2,True)])
def test_physical_grader_accepts_three_metre_restart_and_rejects_shortcut(speed,suite,angle,full):
    from src.tasks.velocity.watch_your_step.common.tasks import TaskState
    from src.tasks.velocity.watch_your_step.common.evaluation import EpisodeMetrics
    group=cases._group('STOP',cases.terrain(),(speed,0,0),restart_m=3.,stop_mode='ramp_2s')
    case=cases.case_from_group(group,suite=suite);y=0.
    case['full_stop']=full
    task=TaskState(case);grader=EpisodeMetrics(case);x=case['spawn_x']
    for step in range(case['max_steps']):
        c=list(task.command);phase=task.phase
        yaw=angle if phase=='RESTART' else 0.
        vx,vy=c[0]*math.cos(yaw),c[0]*math.sin(yaw)
        x+=vx*.02;y+=vy*.02
        row=dict(phase=phase,command=c,request=list(task.request),position=[x,y,.4],
                 v_world=[vx,vy,0],angular_velocity=[0,0,0],yaw_rate=0.,action_yaw=yaw,yaw=yaw,
                 roll_deg=0.,pitch_deg=0.,relative_attitude_deg=[0.,0.],safe_support=[True]*4,
                 foot_tangent_speed=[0.]*4,clearance=.4,failure=False,timeout=False,
                 top_event=False,bottom_event=False,support_tread_index=[-1]*4,
                 foot_position_local=[[-.9,0,0]]*4,foot_bottom_contact=[False]*4)
        result=task.advance(row)
        row.update(task_completed=result['success'],timeout=result['timeout'],failure=result['failure'])
        grader.update(row)
        if phase=='RESTART' and task.phase_steps==250:
            premature=copy.deepcopy(grader)
            premature.task_completed=True
            assert 'insufficient_restart_distance' in premature.finish(completed=True)['reasons']
        if result['done']:break
    final=grader.finish(completed=result['success'])
    assert final['passed'],final['reasons']
    assert final['segments'][-1]['count']>=500
    short=suite=='train' and not full
    assert [s['count'] for s in final['segments'][:-1]]==([150,100,300] if short else [500,100,1000])

def test_hold_anchor_tracks_each_entry_and_relies_on_physical_stability(monkeypatch):
    from types import SimpleNamespace
    from src.tasks.velocity.watch_your_step import environment

    env = SimpleNamespace(hold_anchor=torch.zeros(2,2),hold_ticks=torch.zeros(2,dtype=torch.int32),
                          hold_window=torch.zeros(2,25,dtype=torch.bool),
                          established=torch.zeros(2,dtype=torch.bool),reward_history=None)
    monkeypatch.setattr(environment,'compute_reward',lambda frame,history: frame)
    def step(x, stable=True, holding=True):
        return environment.Environment.compute_reward(env,dict(
            phase=['HOLD','HOLD'],hold_phase=torch.tensor([holding,True]),stable=torch.tensor([stable,False]),
            position=torch.tensor([[x,2.],[3.,4.]])))
    for i in range(24):
        assert not step(i*.01,i>=3)['hold_established_now'].any()
    frame=step(.25)
    assert frame['hold_established_now'].tolist()==[True,False]
    assert not frame['hold_drift_m'].any()
    frame=step(.38)
    assert not frame['hold_established_now'].any()
    torch.testing.assert_close(frame['hold_drift_m'],torch.tensor([.13,0.]))
    assert not step(.4,holding=False)['hold_established'].any()
    assert not step(.6)['hold_drift_m'].any()


def test_reward_stable_uses_terrain_specific_pose_and_clearance():
    from src.tasks.velocity.watch_your_step.common.evaluation import EpisodeMetrics
    case=cases.case_from_group(cases._group('STAND',cases.terrain(),(0,0,0)))
    for roll_deg,clearance in [(14.,.4),(0.,.25)]:
        grader=EpisodeMetrics(case)
        grader.update(dict(phase='STAND',command=[0.,0,0],request=[0.,0,0],
            position=[0.,0,clearance],v_world=[0.,0,0],angular_velocity=[0.,0,0],
            yaw_rate=0.,action_yaw=0.,yaw=0.,roll_deg=roll_deg,pitch_deg=0.,
            relative_attitude_deg=[roll_deg,0.],safe_support=[True]*4,
            foot_tangent_speed=[0.]*4,clearance=clearance,failure=False,timeout=False))
        assert grader.segment['stable_streak']==0


def test_hold_tolerates_isolated_jitter_but_rejects_sustained_drift():
    from src.tasks.velocity.watch_your_step.common.evaluation import EpisodeMetrics
    case=cases.case_from_group(lesson_groups(0)[10])
    grader=EpisodeMetrics(case)
    row=dict(phase='STAND',command=[0.]*3,position=[0.,0.,.4],v_world=[0.]*3,
             angular_velocity=[0.]*3,action_yaw=0.,roll_deg=0.,pitch_deg=0.,
             relative_attitude_deg=[0.,0.],safe_support=[True]*4,
             foot_tangent_speed=[0.]*4,clearance=.4)
    for i in range(25):
        grader.update(dict(row,safe_support=[i!=10]*4))
    assert grader.segment['established_at']==25
    grader.update(dict(row,v_world=[.12,0.,0.]))
    for _ in range(50):grader.update(row)
    assert 'hold_continuity' not in grader.reasons
    for _ in range(6):grader.update(dict(row,position=[.11,0.,.4]))
    assert 'hold_continuity' in grader.reasons


def test_review_gate_retains_floor_and_complete_denominators():
    from src.tasks.velocity.watch_your_step.curriculum import development_pass
    rows={k:dict(denominator=20,successes=v) for k,v in enumerate([17,14,18,20,20,20])}
    assert development_pass(rows,{0})  # 17/20 and 92/100
    for key in (0,2):
        rows[key]['successes']-=1
        assert not development_pass(rows,{0})
        rows[key]['successes']+=1
    # Keep review above 92% even at 9/20 to isolate the single-group floor.
    rows.update({i:dict(denominator=20,successes=20) for i in (6,7)})
    rows[2]['successes']=20
    for score in (13,10,9):
        rows[1]['successes']=score
        assert development_pass(rows,{0}) == (score>=10)
    rows[1].update(successes=19,denominator=19)
    assert not development_pass(rows,{0})


def test_low_memory_is_warning(monkeypatch,caplog):
    from src.tasks.velocity.watch_your_step.common.resources import ResourceMonitor
    monitor=ResourceMonitor(gpu={'index':0})
    monitor.samples=1
    monitor.min_available=1024
    monkeypatch.setattr(monitor,'sample',lambda:None)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda device:0)
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda device:0)
    assert monitor.check()['passed'] and 'Low host memory' in caplog.text
    monitor.errors.append('telemetry')
    with pytest.raises(RuntimeError):monitor.check()


def test_schedule_and_batching(tmp_path):
    from src.tasks.velocity.watch_your_step.common.evaluation import EvaluationCosts
    from src.tasks.velocity.watch_your_step.budget import plan
    from src.tasks.velocity.watch_your_step.runtime import ROOT
    budget=plan(ROOT/'weights/watch_your_step/source_evidence')
    assert budget['full_schedule_fits_worst_case']
    assert budget['ppo_round_limit']==8000
    assert budget['ppo_physical_limit']==8000*8096*48
    assert budget['fpm_physical_limit']==100_000_000
    limit=budget['evaluation_physical_limit']
    assert limit==4_000_000_000
    costs=EvaluationCosts(tmp_path/'costs.jsonl',limit=limit)
    costs.reserve(limit,{})
    with pytest.raises(RuntimeError,match='budget exhausted'):
        costs.reserve(1,{})
    with pytest.raises(ValueError):
        EvaluationCosts(tmp_path/'costs.jsonl',limit=limit+1)
    pools=cases.evaluation_pools(manifest(0))
    assert sum(len(p) for p in pools)==440
    assert sum(math.ceil(len(p)/cases.EVAL_BATCH) for p in pools)<22
    assert all(len({c['max_steps'] for c in p})==1 for p in pools)


@pytest.mark.parametrize('level,scores,fast',[
    (0,[14]+[16]+[20]*8,True), (0,[18]*6+[20]*4,False),
    (0,[13]+[20]*9,False), (11,[20]*10,False)])
def test_fast_track_thresholds(level,scores,fast):
    groups=lesson_groups(level)
    expected=groups[:10] if level==0 else groups+[lesson_groups(10)[0]]
    report=dict(manifest_sha256=cases.digest(expected),invalid_count=0,
                summaries={g['group_id']:dict(successes=n,denominator=20)
                           for g,n in zip(expected,scores)})
    c=Curriculum(level)
    assert c.assess(report,expected) is fast
    if not fast:
        assert c.streak==1 and not c.complete and c.assess(report,expected)
    assert c.complete==(level==11) and c.level==min(level+1,11)


@pytest.mark.parametrize('upgrade',[False,True])
def test_cross_code_ppo_continuation(tmp_path,monkeypatch,upgrade):
    from types import SimpleNamespace
    from src.tasks.velocity.watch_your_step import training,budget
    from src.tasks.velocity.watch_your_step.common.checkpoint import sha256
    ledger=tmp_path/'ledger';ledger.mkdir()
    for name in ('learning','evaluation','fpm'):
        (ledger/f'{name}_costs.jsonl').touch()
    state=dict(phase='ppo',round=850 if upgrade else 925,assessed=850 if upgrade else 900,
               curriculum=Curriculum(5,0).state_dict(),fpm_refit_at=850,num_envs=2,ledger_dir=str(ledger),
               reward_version='wys-task-v9' if upgrade else training.REWARD_VERSION,
               source_sha256=training.SOURCE_SHA256,handoff_sha256=training.ROUND100_SHA)
    if upgrade:
        state.update(gravel_rounds=75,retention={'strikes':2})
    p=Policy();f=Predictor();f.version.fill_(6);l=Learner(p)
    # Seed real Adam moments, not just a different learning rate.
    weight=next(p.parameters())
    weight.grad=torch.ones_like(weight)
    l.optimizer.step()
    assert l.optimizer.state
    l.updates=123;l.optimizer.param_groups[0]['lr']=.00023
    l.rng.manual_seed(888)
    path=save_checkpoint(tmp_path/'parent',p,f,l,state)
    if upgrade:
        args=SimpleNamespace(output=path.parent,device='cpu',num_envs=2,stop_after=275)
        with pytest.raises(ValueError,match='reward version mismatch'):
            training.train(args)
    data=torch.load(path,weights_only=False);data['code']='old';torch.save(data,path)
    with pytest.raises(ValueError):load_checkpoint(path,'cpu')
    class Env:
        def __init__(self,*a,**kw):
            assert kw['level']==(3 if upgrade else 5)
            assert 'gravel_rounds' not in kw
            torch.testing.assert_close(kw['predictor'].state_dict(),f.state_dict(),rtol=0,atol=0)
        def state_dict(self):return {}
        def close(self):pass
    def collect(self,env,cost,**kw):
        torch.testing.assert_close(self.policy.state_dict(),p.state_dict(),rtol=0,atol=0)
        expected=Learner(p) if upgrade else l
        if upgrade:expected.optimizer.param_groups[0].update(lr=5e-5,eps=.005)
        assert self.updates==expected.updates
        assert torch.equal(self.rng.get_state(),expected.rng.get_state())
        torch.testing.assert_close(self.optimizer.state_dict(),expected.optimizer.state_dict(),rtol=0,atol=0)
        assert cost.limit==8000*2*48
        uid=cost.reserve(2,{});cost.commit(uid)
        raise StopIteration
    monkeypatch.setattr(budget,'plan',lambda *a:{})
    monkeypatch.setattr(training,'Environment',Env)
    monkeypatch.setattr(training,'evaluate',lambda *a,**kw:pytest.fail('unexpected retention'))
    monkeypatch.setattr(Learner,'collect',collect)
    args=SimpleNamespace(output=path.parent,continue_from=path,device='cpu',num_envs=2,stop_after=None)
    with pytest.raises(ValueError):training.train(args)
    args.output=tmp_path/'new'
    if upgrade:args.start_level=3
    with pytest.raises(StopIteration):training.train(args)
    receipt=json.loads((args.output/'continuation.json').read_text())
    assert receipt['previous_reward_version']==state['reward_version']
    assert receipt['reward_version']==training.REWARD_VERSION
    assert receipt['optimizer_reset'] is upgrade
    assert receipt['initial_learning_rate']==(5e-5 if upgrade else l.optimizer.param_groups[0]['lr'])
    if upgrade:
        state.pop('retention')
        state.pop('gravel_rounds')
        state['curriculum']=Curriculum(3).state_dict()
    assert receipt['state']==dict(state,reward_version=training.REWARD_VERSION)
    assert receipt['sha256']==sha256(path) and receipt['fpm_version']==6
    assert (ledger/'learning_costs.jsonl').stat().st_size and not (args.output/'learning_costs.jsonl').exists()


@pytest.mark.parametrize('rough,height,roll,pitch,relative,gate',[
    (False,.29,0.,0.,(0.,0.),math.exp(-(.07/.04)**2)),
    (False,.36,-12.,0.,(0.,0.),math.exp(-4)),
    (False,.3978,.38,-10.4335,(0.,0.),math.exp(-(10.4335/6)**2)),
    (False,.37,0.,11.,(0.,0.),math.exp(-(11/6)**2)),
    (True,.34,12.,5.,(0.,0.),1.),
    (True,.30,0.,0.,(3.,-6.),math.exp(-2)),
])
def test_pose_scales_all_hold_shaping(reward_frame,rough,height,roll,pitch,relative,gate):
    from src.tasks.velocity.watch_your_step.rewards import compute_reward,REWARD_VERSION
    assert REWARD_VERSION=='wys-core-v11'
    frame=reward_frame
    frame['physical_failure'].zero_()
    frame['command'].zero_()
    frame['v_body'].zero_()
    frame['hold_phase'].fill_(True)
    frame['on_rough'][1]=rough
    frame['clearance'][1]=height
    frame['roll_deg'][1]=roll
    frame['pitch_deg'][1]=pitch
    frame['relative_attitude_deg'][1]=torch.tensor(relative)
    frame['stable'][1]=False
    _,terms=compute_reward(frame)
    names=('hold_pose','hold_support','hold_linear','hold_angular','hold_feet','hold_joints')
    for key in names:
        floor = (0. if key=='hold_pose' else .35 if key=='hold_support' else .15) if rough else 0.
        assert terms['raw'][key].tolist()==pytest.approx([1.,gate+(1-gate)*floor],rel=1e-5)
    assert terms['weighted']['stand'].tolist()==pytest.approx([.02,0.])
    assert terms['weighted']['hold_pose'].tolist()==pytest.approx([.02,.02*gate],rel=1e-5)
    total=sum(terms['weighted'][key] for key in names)
    floor = .02*(.6*.35 + 1.9*.15) if rough else 0.
    assert total.tolist()==pytest.approx([.07,.07*gate+floor*(1.-gate)],rel=1e-5)
    if not rough:
        assert total[1] < total[0]*.06


def test_ground_tilt_is_continuous_and_stronger_as_robot_stops(reward_frame):
    from src.tasks.velocity.watch_your_step.rewards import compute_reward
    frame=reward_frame
    def tilt():
        return compute_reward(frame)[1]['weighted']['ground_tilt']/.02
    frame['pitch_deg'][:]=torch.tensor([-10.,10.])
    torch.testing.assert_close(tilt(),torch.full((2,),-.4))
    frame['command'][:,0]=torch.tensor([.075,-.075])
    frame['request'].zero_()
    torch.testing.assert_close(tilt(),torch.full((2,),-.7))
    frame['hold_phase'].fill_(True)
    frame['command'].zero_()
    torch.testing.assert_close(tilt(),torch.full((2,),-1.))
    frame['pitch_deg'][:]=torch.tensor([2.,-6.])
    torch.testing.assert_close(tilt(),torch.tensor([0.,-.25]))
    frame['roll_deg'].fill_(10.)
    torch.testing.assert_close(tilt(),torch.tensor([-1.,-1.25]))
    frame['pitch_deg'].fill_(45.)
    torch.testing.assert_close(tilt(),torch.full((2,),-2.))
    frame['on_rough'].fill_(True)
    frame['relative_attitude_deg'][0,1]=-6.
    torch.testing.assert_close(tilt(),torch.tensor([-.25,0.]))
    frame['route_enabled'].fill_(True)
    assert not tilt().any()


def test_early_sampling_mixes_stop_lengths_without_changing_assessment():
    from types import SimpleNamespace
    from src.tasks.velocity.watch_your_step.curriculum import training_groups,cumulative_groups
    from src.tasks.velocity.watch_your_step.environment import Environment
    current,review=training_groups(1)
    assert (len(current),len(review))==(11,22)
    assert sum(g['task']=='STOP' and g['command'][0]>0 for g in current)==2
    assert training_groups(6)==(lesson_groups(6),cumulative_groups(5))
    assert len(manifest(2))==1100 and all('full_stop' not in c for c in manifest(2))
    n=1040
    env=SimpleNamespace(fixed_cases=None,adaptation_cases=None,sample_cursor=[0]*n,
                        num_envs=n,current_groups=current,review_groups=review,seed=42,lesson=1)
    batch=[Environment._new_case(env,i) for i in range(n)]
    assert all((c['terrain']['amplitude']==.04)==(i%2==0) for i,c in enumerate(batch))
    stops=[c for c in batch if c['task']=='STOP']
    assert .4 < sum(c['full_stop'] for c in stops)/len(stops) < .6
    assert len({c['terrain']['terrain_seed'] for c in batch[::2]})==8
    for c in stops:
        assert c['case_sha256']==cases.digest({k:v for k,v in c.items() if k!='case_sha256'})
    env.sample_cursor=[0]*n
    assert batch==[Environment._new_case(env,i) for i in range(n)]


def test_hold_reports_late_pitch_and_separates_multiple_causes():
    from src.tasks.velocity.watch_your_step.common.evaluation import EpisodeMetrics
    grader=EpisodeMetrics(cases.case_from_group(lesson_groups(1)[10]))
    row=dict(phase='STAND',command=[0.]*3,position=[0.,0.,.4],v_world=[0.]*3,
             angular_velocity=[0.]*3,action_yaw=0.,roll_deg=0.,pitch_deg=-5.,
             relative_attitude_deg=[0.,-5.],safe_support=[True]*4,
             foot_tangent_speed=[0.]*4,clearance=.4)
    for _ in range(730):grader.update(row)
    for _ in range(6):grader.update(dict(row,relative_attitude_deg=[0.,-10.5]))
    grader.update(dict(row,roll_deg=21.,angular_velocity=[.3,0.,0.]))
    for _ in range(263):grader.update(row)
    record=grader.finish(completed=True)
    s=record['segments'][0]
    assert record['reasons']==['hold_continuity']
    assert s['bad_counts']==dict(pitch=6,roll=1,angular=1)
    assert s['first_bad_at']['pitch']==731 and s['continuity_failed_at']==736
    assert s['bad_bits']==0 and s['mean_abs_pitch_deg']==5. and s['max_abs_roll_deg']==21.


@pytest.mark.parametrize('shape',[(),(4,),(40,30)])
def test_batched_ground_matches_individual_triangulation(shape):
    from src.tasks.velocity.watch_your_step.common import geometry as geo
    terrains=[geo.Terrain(),geo.Terrain(kind='rough',terrain_seed=2,amplitude=.04),
              geo.Terrain(kind='rough',terrain_seed=9,amplitude=.08,gravel=True)]
    tiles=torch.tensor([2,1,0,1,2])
    xy=torch.rand(len(tiles),*shape,2,generator=torch.Generator().manual_seed(51))*34-17
    xy[0].fill_(-16.)
    xy[-1].fill_(16.1)
    h,valid,normal=geo.GroundHeights(terrains,'cpu').query(xy,tiles)
    for i,tile in enumerate(tiles):
        terrain=terrains[tile]
        z,v=geo.query_map(xy[i],terrain)
        torch.testing.assert_close(h[i],z,rtol=0,atol=0)
        assert torch.equal(valid[i],v)
        if tile:
            torch.testing.assert_close(normal[i],geo.query_heightfield(xy[i],terrain)[2],rtol=0,atol=0)


def test_ground_map_chunking_preserves_origins_and_subset_order():
    from src.tasks.velocity.watch_your_step.common import geometry as geo
    from src.tasks.velocity.watch_your_step.common.physics import PhysicalEnvironment
    env=PhysicalEnvironment.__new__(PhysicalEnvironment)
    env.terrains=[geo.Terrain(),geo.Terrain(kind='rough',terrain_seed=73,amplitude=.04)]
    env.origins=torch.tensor([[0.,-17.,0.],[0.,17.,0.]])
    env.ground=geo.GroundHeights(env.terrains,'cpu')
    env.num_envs=600
    ids=torch.arange(513).flip(0)
    tiles=ids%2
    xy=torch.rand((513,4,3,2),generator=torch.Generator().manual_seed(7))
    xy+=env.origins[tiles,None,None,:2]
    result=env.query_surface(xy,tiles,env_ids=ids)
    env.widths=torch.ones(env.num_envs)
    env.ground=None
    reference=env.query_surface(xy,tiles,env_ids=ids)
    torch.testing.assert_close(result,reference,rtol=0,atol=0)


def test_ppo_microbatch_split_preserves_update_and_kl():
    torch.manual_seed(2026)
    policy=Policy()
    predictor=Predictor()
    predictor.version.fill_(1)
    obs=observation(32)
    with torch.no_grad():
        dist=policy.distribution(obs)
        actions=dist.sample()
        batch=dict(version=1,samples=len(actions),obs=obs,actions=actions,
                   log_prob=dist.log_prob(actions).sum(-1),values=policy.evaluate(obs),
                   advantages=torch.randn(32),returns=torch.randn(32))
    a=Learner(policy,microbatch=3)
    b=Learner(copy.deepcopy(policy),microbatch=8)
    stats_a=a.update(batch,predictor)
    stats_b=b.update(batch,predictor)
    assert stats_a['updates']==stats_b['updates']
    assert stats_a['kl']==pytest.approx(stats_b['kl'],abs=2e-5,rel=1e-3)
    with torch.no_grad():
        torch.testing.assert_close(a.policy(obs),b.policy(obs),atol=1e-4,rtol=1e-3)


def test_core_rewards_have_one_weight_table(reward_frame):
    from src.tasks.velocity.watch_your_step.rewards import compute_reward,WEIGHTS,DT
    f=reward_frame
    f['physical_failure'].zero_()
    f['on_rough'][1]=True
    _,terms=compute_reward(f)
    assert set(terms['weighted']) == set('''
        tracking_x tracking_y tracking_yaw progress shortfall sustained_error stand hold_pose
        hold_support hold_linear hold_angular hold_feet hold_joints drift ground_tilt brake_tracking
        restart_tracking establish route_alignment descent_band completion failure vertical_velocity
        roll_pitch_velocity torque joint_acceleration action_rate slip undesired_contact joint_deviation
    '''.split())
    assert terms['raw'].keys()==WEIGHTS.keys()
    for k,w in WEIGHTS.items():
        torch.testing.assert_close(terms['weighted'][k],terms['raw'][k]*w*DT)


def test_flat_gait_diagnostics_do_not_gate():
    import numpy as np
    from src.tasks.velocity.watch_your_step.common.gait import GaitBatch,measure_gait
    z=np.full(400,.40)
    feet=np.full((400,4),.052)
    speed=np.zeros_like(feet)
    def measure():
        return measure_gait(z,feet,speed,np.ones_like(feet),np.ones((400,12)),dict(x=np.full(400,.02)))
    assert measure()['passed'] and measure()['reward_per_s']['x']==pytest.approx(1.)
    z[100:200]+=.04
    feet[:,0]=.12
    feet[:,3]=.033
    speed[:120,3]=.5
    assert measure()['reasons']==['body_bounce','uneven_swing']
    speed[120,3]=.5
    assert 'low_fast_swing' in measure()['reasons']
    expected=manifest(3)
    report=dict(manifest_sha256=cases.digest(expected),invalid_count=0,
                summaries={r['group_id']:dict(successes=20,denominator=20) for r in expected})
    checks=[r for r in expected if r['task']=='STOP' and r['command'][0]==.6
            and r['terrain']['kind']=='flat']
    report['summaries'][checks[0]['group_id']]['gait']=dict(successes=0,quality_sum=0.)
    assert Curriculum(3).assess(report,expected)
    incomplete=GaitBatch(checks)
    record={}
    incomplete.attach(0,record)
    assert not record['gait']['passed']


def test_gait_batch_observes_only_approach_and_persists_results(tmp_path,monkeypatch):
    import numpy as np
    from src.tasks.velocity.watch_your_step.common.gait import GaitBatch
    from src.tasks.velocity.watch_your_step import evaluation
    rows=manifest(3)
    check=next(r for r in rows if r['task']=='STOP' and r['command'][0]==.3 and r['terrain']['kind']=='flat')
    batch=GaitBatch([check,rows[0]])
    frame=dict(phase='WALK',position=np.array([0.,0.,.4]),foot_position_local=np.zeros((4,3)),
               safe_support=np.ones(4,dtype=bool),foot_tangent_speed=np.zeros(4))
    frame['foot_position_local'][:,2]=.052
    info=dict(qdot=torch.ones(2,12),reward_terms=dict(weighted=dict(velocity=torch.full((2,),.02))))
    for i in range(510):
        frame['position'][2]=.40 if 100<=i<500 else .1
        batch.update(i,[frame,frame],info,[False,False])
    record={}
    batch.attach(1,record)
    assert not record
    batch.attach(0,record)
    assert record['gait']['passed'] and record['gait']['frames']==400
    assert record['gait']['qdot_rms_rad_s']==1.
    assert record['gait']['body_p95_p05_m']==0.
    assert record['gait']['reward_per_s']['velocity']==pytest.approx(1.)
    def report(*a,**kw):
        assert not kw.get('check_gait') and kw['level']==3
        summaries={c['group_id']:dict(successes=20,denominator=20) for c in rows}
        return dict(checkpoint_sha256='a'*64,summaries=summaries,invalid_count=0,
                    manifest_sha256=cases.digest(rows))
    monkeypatch.setattr(evaluation,'run_evaluation',report)
    f=Predictor();f.version.fill_(11)
    result=evaluation.evaluate(None,tmp_path,Policy(),f,rows,device='cpu',ledger_path=tmp_path/'ledger',level=3)
    assert result['passed'] and Curriculum(3).assess(result,rows)
    assert not (tmp_path/'gait.json').exists()


def test_grading_pools_preserve_manifest_and_physics_budget():
    rows=manifest(3)
    pools=cases.evaluation_pools(rows)
    assert sum(math.ceil(len(p)/cases.EVAL_BATCH) for p in pools)==12
    assert sum(math.ceil(len(p)/80) for p in pools)==23
    assert sorted(c['case_sha256'] for p in pools for c in p)==sorted(c['case_sha256'] for c in rows)
    assert all(len({(c['max_steps'],c['terrain']['kind']) for c in p})==1 for p in pools)
    assert cases.manifest_summary(rows)['max_physical_samples']==sum(c['max_steps'] for c in rows)


def test_grading_packed_rows_keep_exact_types_and_values():
    import numpy as np
    from src.tasks.velocity.watch_your_step.common.evaluation import frame_rows
    frame=dict(phase=['HOLD','WALK'],yaw=torch.tensor([1.,-2.]),support=torch.eye(2,dtype=torch.bool),
               points=torch.arange(24,dtype=torch.float32).reshape(2,3,4).transpose(1,2),
               index=torch.tensor([2**48+1,-1]),padding=torch.tensor([True,False]))
    for a,b in zip(frame_rows(frame,2),frame_rows(frame,2,pack=True),strict=True):
        assert a.keys()==b.keys()
        for key,value in a.items():
            np.testing.assert_array_equal(value,b[key],strict=True)


def test_intermediate_collision_forces_match_full_reduction():
    from src.tasks.velocity.watch_your_step.common.contacts import reduce_contacts
    # Both contact orientations, multiple contacts on one link, a foot, a
    # different scene, and a robot/robot collision in the second world.
    args=(torch.tensor([[0,2],[2,0],[1,2],[0,3],[3,0],[0,1]]),
          torch.tensor([0,0,0,0,1,1]),torch.zeros(6,3),torch.zeros(6,3),
          torch.tensor([[0.,0.,-75],[0.,0.,35],[0.,0.,-50],[0.,0.,-99],[1.,2.,3.],[0.,0.,120]]),
          torch.tensor([-1,0,-1,-1]),torch.tensor([0,-1,-1,-1]),torch.tensor([-1,-1,0,1]),
          torch.zeros(4),torch.zeros(4,dtype=torch.bool),torch.zeros(4,dtype=torch.long),
          torch.zeros(4),torch.tensor([0,1]),1)
    reduced=reduce_contacts(*args,links_only=True)['link_force']
    torch.testing.assert_close(reduced,reduce_contacts(*args)['link_force'])
    assert reduced[:,0,2].tolist()==[110.,3.]


def test_grading_reuses_rows_and_charges_padding(tmp_path):
    from src.tasks.velocity.watch_your_step.common.evaluation import run_evaluation
    from src.tasks.velocity.watch_your_step.environment import Environment
    rows=manifest(0)[:2]
    with pytest.raises(ValueError,match='grading requires'):
        Environment(2,predictor=None,training=True,grading=True,fixed_cases=rows)

    class Worker:
        step_no=0
        def observe(self):return {}
        def step(self,action):
            self.step_no+=1
            terminal=torch.tensor([True,self.step_no==2])
            frames=[dict(phase='WALK',position=[0,0,.4],command=c['command'],v_world=[0]*3,
                         angular_velocity=[0]*3,action_yaw=0,roll_deg=0,pitch_deg=0,
                         safe_support=[True]*4,foot_tangent_speed=[0.]*4,clearance=.4,
                         physical_failure=bool(stop),failure=bool(stop),task_completed=False)
                    for c,stop in zip(rows,terminal)]
            return {},None,terminal,dict(grading_rows=frames)
        def close(self):pass

    result=run_evaluation(None,tmp_path/'grade',manifest=rows,code_sha256='a'*64,device='cpu',
                          policy=lambda obs:torch.zeros(2,12),policy_identity='test',
                          env_factory=lambda **kwargs:Worker())
    assert result['denominator']==2 and result['successes']==result['invalid_count']==0
    assert result['accounting']['executed_samples']==4
    records=json.loads((tmp_path/'grade/pool_0.json').read_text())['results']
    assert [r['steps'] for r in records]==[1,2] and all(r['physical_failure'] for r in records)
    timing=json.loads((tmp_path/'grade/pool_0.0.timing.json').read_text())
    assert timing['samples']==4 and timing['completed_cases']==2


def test_trace_covers_restart_without_leaking_across_resets():
    from types import SimpleNamespace
    from src.tasks.velocity.watch_your_step.fpm_training import RolloutTrace
    from src.tasks.velocity.watch_your_step.common.tasks import PHASES
    n=32
    trace=RolloutTrace(n,42,capacity=85)
    env=SimpleNamespace(states=[SimpleNamespace(phase='HOLD') for _ in range(n)],
                        current_cases=[dict(terrain=dict(kind='rough',gravel=True))]*n)
    obs=dict(system_state=torch.zeros(n,36),root_position=torch.zeros(n,3),
             root_quaternion=torch.tensor([[1.,0.,0.,0.]]).expand(n,4),
             feet=torch.zeros(n,4,3),contact=torch.ones(n,4,dtype=torch.bool),
             episode=torch.zeros(n,dtype=torch.long))
    for t in range(85):
        if t==80:
            for state in env.states:state.phase='RESTART'
            obs['contact'].fill_(False)
        if t==83:
            obs['episode'][0]=1
            obs['feet'][:,:,0]=.3
            obs['contact'].fill_(True)
        trace.record(env,obs)
    data=trace.dataset()
    mask=data['mask'].view(85,n,4)
    assert not mask[:,0].any() and not mask[:8].any()
    assert mask[8:83,1:].all() and not mask[83].any()
    assert (data['target'][data['mask']][:,0]==.3).all()
    assert set(data['phase'].tolist())=={PHASES.index('HOLD'),PHASES.index('RESTART')}
    assert (data['terrain']==2).all()
    assert data['validation'].any() and not data['validation'].all()


def test_rough_motion_weights_and_sustained_error(reward_frame):
    from src.tasks.velocity.watch_your_step.rewards import RewardHistory,compute_reward
    f=reward_frame
    f['physical_failure'].zero_()
    f['on_rough'][1]=True
    f['body_velocity'][:,2]=.2
    f['v_body'][:,0]=0.
    h=RewardHistory(2,'cpu')
    a=compute_reward(f,h)[1]['weighted']
    assert a['vertical_velocity'].tolist()==pytest.approx([-.0004]*2)
    b=compute_reward(f,h)[1]['weighted']
    assert (b['sustained_error']<a['sustained_error']).all()
    f['request'].zero_()
    assert not compute_reward(f,h)[1]['raw']['sustained_error'].any()
    assert not h.error2.any()


def test_v8_reverse_tracking_and_large_sustained_errors(reward_frame):
    from src.tasks.velocity.watch_your_step.rewards import compute_reward, RewardHistory
    f=reward_frame
    f['physical_failure'].zero_()
    f['command'][:,0]=-.5
    f['request'].copy_(f['command'])
    f['direction_xy'][:,0]=-1.
    f['v_body'][:,0]=torch.tensor([-.24,-.14])
    f['delta_world'][:,0]=.02*f['v_body'][:,0]
    h=RewardHistory(2,'cpu')
    for _ in range(60):
        r,terms=compute_reward(f,h)
    # Both RMS errors exceed the old 0.2 m/s saturation point.
    assert terms['raw']['sustained_error'][1]>terms['raw']['sustained_error'][0]>0
    assert terms['weighted']['shortfall'][1]<terms['weighted']['shortfall'][0]<0
    assert r[0]>r[1]
    f['request'].zero_()
    _,braking=compute_reward(f,h)
    assert not braking['raw']['sustained_error'].any()
    torch.testing.assert_close(braking['weighted']['shortfall'], -braking['raw']['shortfall']*.02)


def test_height_quality_transition():
    import numpy as np
    from src.tasks.velocity.watch_your_step.common.gait import measure_gait
    feet=np.full((400,4),.06)
    for span,expected in [(.029,1.),(.030186,.9814),(.035,.5),(.041,0.)]:
        z=np.full(400,.4)
        z[:100]+=span
        result=measure_gait(z,feet,np.zeros_like(feet),np.ones_like(feet),np.ones((400,12)),{})
        assert result['quality']==pytest.approx(expected)
        assert result['passed']==(span<.04)


def test_ppo_assessment_keeps_worlds_and_trace(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from src.tasks.velocity.watch_your_step import training,budget
    p=Policy()
    f=Predictor();f.version.fill_(12)
    state=dict(phase='ppo',round=1150,assessed=1100,
               curriculum=Curriculum(5,0).state_dict(),num_envs=32,fpm_refit_at=1100,
               reward_version=training.REWARD_VERSION)
    save_checkpoint(tmp_path,p,f,Learner(p),state)
    seen=[]
    class Env:
        def __init__(self,*a,**kw):
            seen.append(self)
            self.closed=False
        def state_dict(self):
            return dict(saved=True)
        def close(self):
            self.closed=True
    def grade(*a,**kw):
        assert len(seen)==1 and not seen[0].closed
        seen[0].fpm_trace.phases.append([1])
        rows=a[4]
        return dict(passed=False,invalid_count=0,manifest_sha256=cases.digest(rows),
                    checkpoint_sha256=training.sha256(a[0]),level=5,complete_suite=True,
                    watch_your_step_suite='development',denominator=len(rows),successes=len(rows)//20*3,
                    summaries={r['group_id']:dict(denominator=20,successes=3) for r in rows})
    def collect(self,env,*a,**kw):
        assert len(seen)==1 and seen[0] is env and not env.closed
        assert len(env.fpm_trace.phases)==1
        raise StopIteration
    monkeypatch.setattr(budget,'plan',lambda *a:{})
    monkeypatch.setattr(training,'Environment',Env)
    monkeypatch.setattr(training,'evaluate',grade)
    monkeypatch.setattr(Learner,'collect',collect)
    with pytest.raises(StopIteration):
        training.train(SimpleNamespace(output=tmp_path,device='cpu',num_envs=32,stop_after=None))
    assert json.loads((tmp_path/'latest.json').read_text())['state']['assessed']==1150


def test_v9_distribution_only_dampens_stationary_exploration():
    from src.tasks.velocity.watch_your_step.learning import behavior_distribution
    p = Policy()
    obs = observation()
    obs['proprio'][0,6:9] = 0.
    dist = p.distribution(obs)
    new = behavior_distribution(p,obs)
    torch.testing.assert_close(new.mean,dist.mean)
    torch.testing.assert_close(new.stddev[0],.5*dist.stddev[0])
    torch.testing.assert_close(new.stddev[1:],dist.stddev[1:])


def test_core_ppo_rollout_uses_one_actor_and_replays_exact_distribution(tmp_path):
    from types import SimpleNamespace
    from src.tasks.velocity.watch_your_step.learning import behavior_distribution
    torch.manual_seed(42)
    n=8
    obs=observation(n)
    cmd=obs['proprio'][:,6:9]
    cmd.zero_()
    cmd[:4,0]=torch.tensor([.3,.6,-.3,-.5])
    zero=torch.zeros(n)
    feet=torch.ones(n,4)
    frame=dict(command=cmd,v_body=cmd.clone(),yaw_rate=zero,phase=['WALK']*n,
               stable=zero.bool(),safe_support=feet.bool(),target_gravel=zero.bool(),
               pitch_deg=zero,roll_deg=zero)
    info=dict(nonfinite_env=zero.bool(),frame=frame,episodes=[],reward_terms=dict(weighted={'tracking_x':zero}),
              hold_drift_m=zero,contact_diagnostics=dict(raw_upward=feet),stand=zero.bool(),late_hold=zero.bool())
    actions=[]
    def step(a):
        actions.append(a.clone())
        return obs,zero,zero.bool(),info
    env=SimpleNamespace(num_envs=n,predictor=SimpleNamespace(version=1),observe=lambda:obs,step=step)
    p=Policy()
    learner=Learner(p)
    rng=torch.get_rng_state()
    batch=learner.collect(env,Ledger(tmp_path/'cost','ppo',n),horizon=1)
    torch.set_rng_state(rng)
    dist=behavior_distribution(p,obs)
    torch.testing.assert_close(actions[0],dist.sample())
    torch.testing.assert_close(batch['log_prob'],dist.log_prob(batch['actions']).sum(-1))
    assert batch['rollout_metrics']['nonfinite_resets']==0
    assert 'teacher_mask' not in batch
    metrics=learner.update(batch,env.predictor)
    assert math.isfinite(metrics['kl']) and math.isfinite(metrics['loss'])
    assert not any('mirror' in k or 'teacher' in k for k in metrics)


def test_v10_uneven_pair_with_both_feet_lifted():
    import numpy as np
    from src.tasks.velocity.watch_your_step.common.gait import measure_gait
    feet=np.tile([.03,.03,.1244,.0453],(400,1))+.032
    result=measure_gait(np.full(400,.4),feet,np.zeros_like(feet),np.ones_like(feet),np.zeros((400,12)),{})
    assert result['reasons']==['uneven_swing']
    assert result['legacy_quality']==1. and result['quality']==0.


@pytest.fixture
def two_worlds():
    """Run the control step, task clocks, contact filter and rewards on CPU with a fake solver."""
    from types import SimpleNamespace as NS
    import numpy as np
    from src.tasks.velocity.watch_your_step.common import physics
    from src.tasks.velocity.watch_your_step.common.tasks import TaskState
    from src.tasks.velocity.watch_your_step.common.evaluation import EpisodeMetrics
    from src.tasks.velocity.watch_your_step.rewards import compute_reward

    env = object.__new__(physics.PhysicalEnvironment)
    env.num_envs, env.device, env.auto_reset = 2, torch.device('cpu'), True
    env.control_steps = env.physics_step_id = 0
    env.physics = NS(_sim_step_counter=0, common_step_counter=0)
    env.scene = NS(write_data_to_sim=lambda:None, update=lambda dt:None)
    env.terminal_done = torch.zeros(2,dtype=torch.bool)
    env.terminal_records = {}
    env.episode_tensor = torch.zeros(2,dtype=torch.long)
    env.episode_ids = [0,0]
    env.current_cases = [cases.case_from_group(lesson_groups(0)[0],i) for i in range(2)]
    env.states = list(map(TaskState,env.current_cases))
    env.metrics = list(map(EpisodeMetrics,env.current_cases))
    env.tile_ids = torch.zeros(2,dtype=torch.long)
    env.terrains = [physics.geometry.terrain_from_case(env.current_cases[0])]
    env.ground = env.gravel_plane = None
    env.gravel_index = torch.tensor([-1])
    env.widths = torch.full((2,),4.)
    env.origins = torch.zeros(1,3)
    env.g_level = torch.ones(2)
    env.command = torch.tensor([[.3,0.,0.]]*2)
    env.request = env.command.clone()
    env.joint_ids,env.foot_ids = list(range(12)),list(range(4))
    joints = torch.zeros(2,12)
    env.previous_qdot = joints.clone()
    env.action_term = NS(_processed_actions=joints)
    env.action_manager = NS(action=joints,process_action=lambda a:None,apply_action=lambda:None)
    env.query_surface = lambda xy,ids:(torch.zeros(xy.shape[:-1]),torch.ones(xy.shape[:-1],dtype=torch.bool))
    pos = torch.tensor([[0.,0.,.4,1.,0.,0.,0.]]*2)
    vel = torch.zeros(2,6)
    data = NS(qpos=pos,qvel=vel,qfrc_actuator=joints.clone())
    d = NS(root_link_pos_w=pos[:,:3],root_link_quat_w=pos[:,3:],root_link_lin_vel_w=vel[:,:3],
           root_link_ang_vel_w=vel[:,3:],root_link_lin_vel_b=vel[:,:3],root_link_ang_vel_b=vel[:,3:],
           joint_pos=joints,default_joint_pos=joints,joint_vel=joints,projected_gravity_b=torch.zeros(2,3),
           site_pos_w=torch.zeros(2,4,3),site_lin_vel_w=torch.zeros(2,4,3))
    env.robot = NS(data=d,indexing=NS(joint_ids=torch.arange(12),joint_v_adr=torch.arange(12)))
    def reset(ids):
        pos[ids]=0.
        vel[ids]=0.
    env.sim = NS(data=data,mj_model=NS(jnt_range=np.zeros((12,2))),reset=reset,
                 step=lambda:None,forward=lambda:None,sense=lambda:None)
    env.contacts = c = object.__new__(physics.ActualContacts)
    c.sample = lambda *a,**kw:None
    c.body_link_mask = torch.tensor([True])
    c.link_force,c.nonfoot_duration = torch.zeros(2,1,3),torch.zeros(2,1)
    c.touchdown_sample = dict(total_upward=torch.zeros(2,4),load_upward=torch.zeros(2,4),
                              point=torch.zeros(2,4,3))
    for name in ('foot_force','point','normal'):
        setattr(c,name,torch.zeros(2,4,3))
    for name in ('upward','platform_force','bottom_force','found','support_geom','tread'):
        setattr(c,name,torch.zeros(2,4))
    env.touchdowns = physics.TouchdownEvents(2)
    env.filter = physics.ContactFilter(2,'cpu')
    def reward(frame):
        frame['hold_drift_m']=torch.zeros(2)
        return compute_reward(frame)
    env.compute_reward=reward
    env._build_observation=lambda advance:None
    env._observation=dict(pos=pos,vel=vel,torque=data.qfrc_actuator)
    env.reset_calls=[]
    env._reset_ids=lambda ids:env.reset_calls.append(ids.tolist())
    return env


@pytest.mark.parametrize('field,value',[('qpos',float('nan')),('qvel',float('inf'))])
def test_nonfinite_training_isolated_terminal(two_worlds,field,value):
    env=two_worlds
    def corrupt():
        env.sim.sense=lambda:None
        getattr(env.sim.data,field)[1,0]=value
        env.sim.data.qfrc_actuator[1]=float('nan')
        env.contacts.point[1]=float('nan')
        env.contacts.foot_force[1]=float('nan')
    env.sim.sense=corrupt
    obs,reward,done,info=env.step(torch.zeros(2,12))
    assert env.reset_calls==[[1]] and done.tolist()==[False,True]
    assert torch.equal(info['frame']['physical_failure'],done)
    assert torch.equal(info['nonfinite_env'],done) and torch.equal(info['fpm_done'],done)
    assert info['episodes'][0]['env_id']==1 and info['episodes'][0]['physical_failure']
    assert reward[1]==-20 and reward[0]>0 and torch.isfinite(reward).all()
    assert obs['pos'][0,2]==pytest.approx(.4)
    for group in (obs,info['terminal_observation'],info['contact_diagnostics'],info['reward_terms']['weighted']):
        assert all(torch.isfinite(t).all() for t in group.values())


def test_nonfinite_evaluation_stays_strict(two_worlds):
    env=two_worlds
    env.auto_reset=False
    env.sim.data.qvel[0,2]=float('nan')
    with pytest.raises(FloatingPointError,match='nonfinite physics state'):
        env.step(torch.zeros(2,12))
    assert not env.reset_calls and torch.isnan(env.sim.data.qvel[0,2])


@pytest.mark.parametrize('args,expected', [([], '1'), (['--device','cuda:0'], '0'),
                                           (['--device=cuda:0'], '0'), (['--device','cuda:1'], '1')])
def test_launcher_egl_matches_device(tmp_path,args,expected):
    import os
    import subprocess
    probe=tmp_path/'probe'
    probe.write_text('#!/bin/bash\necho "$MUJOCO_EGL_DEVICE_ID"\n')
    probe.chmod(0o700)
    subprocess.run(['bash',str(ROOT/'scripts/run_watch_your_step.sh'),'--output',str(tmp_path),*args],
                   env=dict(os.environ,A2_PYTHON=str(probe)),check=True)
    assert (tmp_path/'train.log').read_text().strip()==expected
