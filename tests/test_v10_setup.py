"""Transition protocol tests run entirely on CPU; no small GPU trial."""
import json
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
import torch
from torch import nn
from src.tasks.velocity.v10 import cases
from src.tasks.velocity.v10.tasks import TaskState
from src.tasks.velocity.v10.setup_policy import SetupPolicy,PROTOCOL,CONFIG
from src.tasks.velocity.v10.setup_budget import SetupBudget,SetupBudgetExhausted
from src.tasks.velocity.v10.evaluation import EpisodeMetrics,grade_case,grade_absolute_group


def route(mode='walk'):
    return next(c for c in cases.suite('D3','A',20) if c['task']=='S_ROUTE' and c['stop_mode']==mode)


def topped(course='D3',tail=False):
    s=TaskState(route(),course,-1.,setup_enabled=True,setup_tail_only=tail)
    s.advance(2.1,True,False);s.advance(2.2,True,False)
    return s


def test_single_direction_handoff_requires_five_consecutive_ready_frames():
    s=topped();assert s.phase=='SETUP' and s.teacher=='setup' and s.g_level==1
    for _ in range(4):s.advance(2.4,True,False,setup_ready=True)
    s.advance(2.5,True,False,setup_ready=False)
    for _ in range(4):assert not s.advance(2.5,True,False,setup_ready=True)['handoff']
    result=s.advance(2.6,True,False,setup_ready=True)
    assert result['handoff'] and s.teacher=='blind' and s.segment_x==2.2
    assert not s.advance(12.19,False,False)['done']
    assert s.advance(12.2,False,False)['finished']


def test_setup_timeout_never_forces_blind_handoff_and_d1_unchanged():
    s=topped()
    for _ in range(49):assert not s.advance(2.4,True,False)['done']
    result=s.advance(2.4,True,False)
    assert result['failure'] and result['timeout'] and s.teacher=='setup' and s.handoff_x is None
    legacy=topped('D1');assert legacy.done and legacy.teacher=='blind' and legacy.phase=='CLIMB'


def test_physical_failure_cannot_handoff_on_fifth_ready_frame():
    s=topped()
    for _ in range(4):s.advance(2.5,True,False,setup_ready=True)
    result=s.advance(2.6,True,True,setup_ready=True)
    assert result['failure'] and not result['handoff'] and s.teacher=='setup'


def test_training_tail_exactly_two_seconds_and_no_segment_reset():
    s=topped(tail=True)
    for _ in range(5):s.advance(2.5,True,False,setup_ready=True)
    for _ in range(99):assert not s.advance(2.6,True,False)['done']
    assert s.advance(2.6,True,False)['finished']


def row(phase,x,*,bad=False,top=False,handoff=False,ready=False):
    return dict(phase=phase,command=.3,position=[x,0.],v_body=[1.5 if bad else .3,0.],
                v_world=[.3,0.],roll_deg=0.,pitch_deg=-12. if bad else 0.,clearance=.4,
                safe_support=[True]*4,stable=True,top_event=top,handoff_event=handoff,setup_ready=ready,
                failure=False,timeout=False)


def test_transition_quality_separate_and_total_distance_unchanged():
    case=dict(route(),speed=.3,transition_protocol=PROTOCOL)
    trace=[row('CLIMB',2.2,bad=True,top=True)]
    trace += [row('SETUP',2.2+.01*i,bad=i<5,ready=i>=5,handoff=i==9) for i in range(10)]
    trace += [row('POST_WALK',2.29+.006*(i+1)) for i in range(1652)]
    result=grade_case(case,trace,completed=True)
    assert result['passed'],result['reasons']
    assert result['windows']['first_meter']['rmse']==0
    truncated=grade_case(case,trace[:-10],completed=True)
    assert 'missing_net_distance' in truncated['reasons']
    metric=EpisodeMetrics(case)
    for r in trace:metric.update(r)
    assert metric.rows.shape[1]==22 and metric.finish(completed=True)['passed']
    assert EpisodeMetrics(route()).rows.shape[1]==20


class ZeroBlind(nn.Module):
    def __init__(self):super().__init__();self.weight=nn.Parameter(torch.tensor(0.))
    def forward(self,obs):return torch.zeros(len(obs['proprio']),12)+self.weight


def observation(n=2):
    return dict(proprio=torch.zeros(n,45),history=torch.zeros(n,5,45),route_error=torch.zeros(n,3),
                privileged=torch.zeros(n,35),heightmap=torch.zeros(n,3,40,30))


def test_actor_initially_exact_eth_frozen_and_critic_has_privilege_time():
    model=SetupPolicy(ZeroBlind());obs=observation()
    assert model.features(obs).shape==(2,273)
    assert model.features(obs,torch.ones(2)).shape==(2,309)
    assert torch.equal(model(obs),model.blind(obs))
    assert not any(p.requires_grad for p in model.blind.parameters())
    model(obs).sum().backward()
    assert model.actor[-1].bias.grad is not None and model.blind.weight.grad is None
    with torch.no_grad():model.log_std.fill_(10)
    assert torch.allclose(model.distribution(model.features(obs)).stddev,torch.full((2,12),.15))


def test_budget_resume_never_resets_and_crash_time_is_charged(tmp_path):
    time=[100.];clock=lambda:time[0];path=tmp_path/'clock.json'
    budget=SetupBudget(path,clock=clock);time[0]+=50;budget.close()
    time[0]+=500
    budget=SetupBudget(path,clock=clock);assert budget.consumed==50
    time[0]+=10 # Simulated crash; active interval remains durable.
    recovered=SetupBudget(path,clock=clock);assert recovered.consumed==60
    time[0]+=7140
    with pytest.raises(SetupBudgetExhausted):recovered.check()
    recovered.close()
    with pytest.raises(ValueError):SetupBudget(path,limit=8000,clock=clock)


def test_absolute_missing_reference_is_explicit_and_final_minimum_unchanged():
    results=[dict(case_sha256=str(i),passed=i<94,windows={},expected_windows=[]) for i in range(100)]
    grade=grade_absolute_group(results,final=True)
    assert not grade['passed'] and grade['reference_status']=='unavailable'
    assert not grade['relative_comparison_performed']
    results[94]['passed']=True;assert grade_absolute_group(results,final=True)['passed']


def test_setup_training_and_a_b_have_disjoint_initial_states():
    from src.tasks.velocity.v10.setup_training import training_groups
    assert len(training_groups())==27
    suites={name:[c for c in cases.suite('D3',name,20) if c['task']=='S_ROUTE'] for name in ('A','B','TRAIN')}
    assert all(len(v)==1620 and len({c['group_id'] for c in v})==81 for v in suites.values())
    for a,b in (('A','B'),('A','TRAIN'),('B','TRAIN')):
        assert not {c['seed'] for c in suites[a]} & {c['seed'] for c in suites[b]}


class PrefixEnv:
    """Different prefix lengths; one prefix fails, one has padding, two learn."""
    def __init__(self):
        self.num_envs=3;self.device=torch.device('cpu');self.t=0
        self.states=[SimpleNamespace(phase='CLIMB',phase_steps=0,done=False,handoff_x=None) for _ in range(3)]
        self.terminal_done=torch.zeros(3,dtype=torch.bool)
    def observe(self):return observation(3)
    def step(self,action):
        reward=torch.zeros(3);self.t+=1
        for i,s in enumerate(self.states):
            if s.done:continue
            if i==2:s.done=True
            elif s.phase=='CLIMB':
                if self.t>=i+1:s.phase='SETUP';s.phase_steps=0
            elif s.phase=='SETUP':
                reward[i]=1;s.phase_steps+=1
                if s.phase_steps==2:s.phase='POST_WALK';s.phase_steps=0;s.handoff_x=1.
            else:
                reward[i]=2;s.phase_steps+=1
                if s.phase_steps==100:s.done=True
        self.terminal_done=torch.tensor([s.done for s in self.states])
        info=dict(reward_terms={'weighted':{'top':torch.zeros(3),'success':torch.zeros(3)}})
        return self.observe(),reward,self.terminal_done,info


def test_only_completed_setup_actions_learn_and_tail_credits_last_action(monkeypatch):
    from src.tasks.velocity.v10 import setup_training as st
    model=SetupPolicy(ZeroBlind())
    for p in model.critic.parameters():nn.init.zeros_(p)
    monkeypatch.setattr(st,'_physical_step',lambda env,action,*args,**kwargs:env.step(action))
    env=PrefixEnv();budget=SimpleNamespace(path='/tmp/unused',consumed=0)
    monkeypatch.setattr(st,'append_json',lambda *args:None)
    torch.manual_seed(42)
    batch,info=st.collect(env,model,ZeroBlind(),None,budget,None)
    assert len(batch['returns'])==4 and info['trajectories']==2 and info['counts']['setup']==4
    assert info['counts']['blind_tail']==200 and info['counts']['padding']>0
    assert sum(info['counts'].values())==info['physical_samples']
    expected=1+.99*2*(1-.99**100)/(1-.99)
    assert torch.allclose(batch['returns'][-2:],torch.full((2,),expected),atol=.01)
    assert batch['returns'][0]>1 and info['tail_completed']==2


def test_explicit_teacher_source_routing_does_not_turn_setup_into_blind():
    from src.tasks.velocity.v10.teachers import TransitionTeachers
    class Fixed(nn.Module):
        def __init__(self,value):super().__init__();self.value=value
        def forward(self,obs):return torch.full((len(obs['proprio']),12),self.value,dtype=torch.float)
    model=TransitionTeachers.__new__(TransitionTeachers);nn.Module.__init__(model)
    model.stairs=Fixed(1);model.setup=Fixed(2);model.blind=Fixed(3)
    result=model.label_sources(observation(3),['stairs','setup','blind'])
    assert result[:,0].tolist()==[1,2,3]
    with pytest.raises(ValueError):model.label_sources(observation(3),['stairs','invalid','blind'])


def test_missing_teacher_reference_keeps_absolute_gate_and_no_physics():
    from src.tasks.velocity.v10.orchestration import compare_results
    candidate=dict(sds_sha256='s',suite_sha256='cases',physical_sha256='p',model_sha256='student',
        groups={'g':[dict(case_sha256=str(i),passed=i<17,windows={},expected_windows=[]) for i in range(20)]})
    reference=dict(candidate,groups={},model_sha256='teachers',reuse_only=True,protocol=PROTOCOL,missing_reference_policy='absolute_gates_only')
    grade=compare_results(candidate,reference)
    assert not grade['passed'] and not grade['teacher_resampling']
    assert grade['groups']['g']['reference_status']=='unavailable'
    candidate['groups']['g'][17]['passed']=True
    assert compare_results(candidate,reference)['passed']


def test_setup_ppo_updates_only_new_weights_with_accumulated_microbatches():
    from src.tasks.velocity.v10.setup_training import update
    torch.set_num_threads(2);torch.manual_seed(11)
    model=SetupPolicy(ZeroBlind());n=1100;features=torch.randn(n,309)
    with torch.no_grad():
        dist=model.distribution(features);latent=dist.sample();logp=dist.log_prob(latent).sum(-1)
        values=model.critic(features).flatten()
    batch=dict(features=features,latent=latent,logp=logp,values=values,
               advantages=torch.randn(n),returns=values+torch.randn(n))
    optimizer=torch.optim.Adam(model.trainable_parameters(),lr=CONFIG['lr'])
    before=model.actor[-1].weight.detach().clone()
    result=update(model,optimizer,batch,SimpleNamespace(check=lambda:None))
    assert result['optimizer_steps']==20 and result['samples']==n
    assert not torch.equal(before,model.actor[-1].weight)
    assert model.blind.weight.item()==0 and model.blind.weight.grad is None
    assert .02<=model.log_std.exp().min()<=model.log_std.exp().max()<=.15


def historical_run(root):
    from src.tasks.velocity.v10 import dynamic_execution as d
    from src.tasks.velocity.v10.setup_execution import HISTORICAL_SOURCE
    from src.tasks.velocity.v10.teachers import teacher_identity
    from src.tasks.velocity.v10.checkpoint import BudgetLedger,atomic_json
    root.mkdir();learning=root/'learning_costs.jsonl';learning.touch()
    evaluation=root/'evaluation_costs.jsonl'
    BudgetLedger(evaluation).charge('ALL',20,limit=1000,kind='evaluation')
    profile=root/'execution_profile_N8096.json'
    document=d.build_execution_profile(profile,num_envs=8096,learning_ledger_path=learning,
        evaluation_ledger_path=evaluation,fresh=True)
    document['code_sha256']=HISTORICAL_SOURCE;atomic_json(profile,document)
    run=root/'dynamic_N8096';run.mkdir()
    atomic_json(run/'controller_state.json',dict(phase='prepare',status='stopped',operations={},teacher_admitted=False))
    manifest=cases.suite('D3','A',20);groups={}
    for group in dict.fromkeys(c['group_id'] for c in manifest):
        groups[group]=[dict(case_sha256=c['case_sha256'],group_id=group,passed=True,windows={},expected_windows=[]) for c in manifest if c['group_id']==group]
    result=dict(code_sha256=HISTORICAL_SOURCE,sds_sha256=d.spec.SDS_SHA256,physical_sha256=document['physical_sha256'],
        model_sha256=cases.digest(teacher_identity()),course='D3',suite='A',suite_sha256=cases.digest(manifest),complete=False,groups=groups)
    atomic_json(run/'evaluation/teacher_admission_D3_A/result_unadmitted.json',result)
    return profile


def test_transition_migration_preserves_costs_and_failed_evidence_and_never_resamples(tmp_path):
    from src.tasks.velocity.v10 import setup_execution as se
    root=tmp_path/'run';profile=historical_run(root)
    old=profile.read_bytes();cost=(root/'evaluation_costs.jsonl').read_bytes()
    preview=se.prepare_profile(root,8096,check_only=True)
    assert preview['migration_required'] and profile.read_bytes()==old
    current=se.prepare_profile(root,8096)
    archive=root/'transition_migrations'/f'{PROTOCOL}_N8096'
    assert (archive/profile.name).read_bytes()==old
    assert (root/'evaluation_costs.jsonl').read_bytes()==cost
    assert (archive/'dynamic_N8096/controller_state.json').exists()
    evidence=se.validate_extension(current['document'])
    assert len(evidence['reports'])==1 and not evidence['reports'][0]['source_complete']
    reference=se.reused_reference(current,'D3','A')
    assert len(reference['groups'])==91 and reference['physical_samples_executed']==0
    assert not se.reused_reference(current,'D3','B')['groups']
    assert not se.reused_reference(current,'D3','DAGGER_FINAL')['groups']
    o=se.SetupOrchestrator(root/'dynamic_N8096',current,runner=lambda *a,**k:pytest.fail('teacher reuse must not launch physics'))
    result=o.evaluate('any','D3','A',None,'teachers')
    assert result['groups']==reference['groups'] and not o.state.get('teacher_admitted')
    assert se.prepare_profile(root,8096)['sha256']==current['sha256']
    path=se.checked(evidence['reports'][0]);path.write_text('{}')
    with pytest.raises(ValueError,match='evidence changed'):se.validate_extension(current['document'])


def test_migration_refuses_any_student_learning_progress(tmp_path):
    from src.tasks.velocity.v10 import setup_execution as se
    from src.tasks.velocity.v10.checkpoint import BudgetLedger
    root=tmp_path/'run';profile=historical_run(root)
    before=profile.read_bytes()
    BudgetLedger(root/'learning_costs.jsonl').charge('D1',8096,limit=10000,kind='learning')
    with pytest.raises(RuntimeError,match='no_learning_progress'):se.prepare_profile(root,8096)
    assert profile.read_bytes()==before


def test_setup_stage_saves_stops_on_b_failure_and_cannot_retune(tmp_path,monkeypatch):
    from contextlib import nullcontext
    from src.tasks.velocity.v10 import setup_training as st,env,runtime,resources,gpu_lock
    created=[];evaluated=[]
    class FakeEnv(PrefixEnv):
        def __init__(self,*args,**kwargs):
            super().__init__();created.append(self)
            self.current_cases=[dict(case_sha256=str(i)) for i in range(3)]
        def close(self):pass
        def state_dict(self):return {'stub_rng':42}
        def load_state_dict(self,state):pass
    class Monitor:
        def __init__(self,*args):self.rows=[dict(sample='cpu-only')]
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def summary(self):return dict(enforcement='observe_only',telemetry_complete=False,telemetry_errors=['unavailable'],gpu_task_peak_mib=23000,host_available_min_bytes=1)
    def evaluate(policy,stairs,name,root,checkpoint,ident,*args):
        from src.tasks.velocity.v10.checkpoint import atomic_json,sha256
        evaluated.append(name);path=root/f'acceptance_{name}'/'result.json'
        report=dict(passed=name=='A',identity=ident)
        atomic_json(path,report)
        return report,dict(path=str(path),sha256=sha256(path))
    monkeypatch.setattr(env,'V10Env',FakeEnv)
    monkeypatch.setattr(runtime,'frozen_teachers',lambda device:SimpleNamespace(blind=ZeroBlind(),stairs=ZeroBlind()))
    monkeypatch.setattr(st,'physical_contract',lambda env:dict(sha256='physics'))
    monkeypatch.setattr(resources,'ResourceMonitor',Monitor)
    monkeypatch.setattr(gpu_lock,'gpu_execution_lock',lambda **kw:nullcontext())
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda *a:None)
    monkeypatch.setattr(st,'evaluate',evaluate)
    monkeypatch.setitem(CONFIG,'acceptance_every_updates',1)
    first=st.train_setup(tmp_path/'setup',num_envs=3,device='cpu',expected_physical='physics')
    assert not first['passed'] and first['reason']=='independent_setup_B_failed'
    assert evaluated==['A','B'] and len(created)==1
    assert first['cost']['updated']['setup:SETUP']==4
    assert (tmp_path/'setup/latest.pt').exists() and not (tmp_path/'setup/certificate.json').exists()
    second=st.train_setup(tmp_path/'setup',num_envs=3,device='cpu',expected_physical='physics')
    assert not second['passed'] and 'already_opened' in second['reason']
    assert len(created)==1 and evaluated==['A','B']
