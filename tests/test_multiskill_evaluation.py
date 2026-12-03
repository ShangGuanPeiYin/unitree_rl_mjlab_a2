"""Physical-evidence counterexamples for R3, not training-success claims."""
import copy
from collections import Counter
import json
import math
import random

import numpy as np
import pytest

from src.tasks.velocity.multiskill import cases
from src.tasks.velocity.multiskill.evaluation import (
    EpisodeMetrics,grade_case,summarize_group,support_bands,wilson_interval,run_evaluation,
    load_policy,
)


def frame(phase='STAND',command=(0.,0.,0.),position=(0.,0.,.4),yaw=0.,**extra):
    c=np.asarray(command,float)
    co,si=math.cos(yaw),math.sin(yaw)
    velocity=[co*c[0]-si*c[1],si*c[0]+co*c[1],0.]
    out=dict(phase=phase,command=list(c),request=list(c),position=list(position),
             v_world=velocity,angular_velocity=[0.,0.,c[2]],yaw_rate=c[2],
             action_yaw=yaw,yaw=yaw,roll_deg=0.,pitch_deg=0.,relative_attitude_deg=[0.,0.],
             safe_support=[True]*4,foot_tangent_speed=[0.]*4,clearance=.4,
             failure=False,timeout=False,top_event=False,bottom_event=False,
             support_tread_index=[-1]*4,foot_position_local=[[-.9,0.,0.]]*4,
             foot_bottom_contact=[False]*4)
    out.update(extra)
    return out


def find_case(task,kind='flat',suite='final',**params):
    group=next(g for g in cases.groups(suite) if g['task']==task and g['terrain']['kind']==kind
               and all(g.get(k)==v for k,v in params.items()))
    return cases.case_from_group(group,0,suite=suite)


def test_frozen_matrix_and_case_identity():
    final=cases.groups('final');dev=cases.groups('dev')
    assert len(final)==234 and len(dev)==198
    assert Counter(g['task'] for g in final)==dict(UP=63,DOWN=27,FLAT=12,ROUGH=60,STOP=30,STAND=15,CHAIN=27)
    groups=cases._up_groups('final')
    assert cases.legacy_up_case(groups[0],'final',0)['case_sha256']=='613cf15a9209deeca02a7f1ca68a401521eb04e5ce66d4433cdf20bbc04a289c'
    assert cases.legacy_up_case(groups[-1],'final',99)['case_sha256']=='9248ddb274f6ffd2c3db9b652dc3e5fc1f9bd6847faca30f01cb70279fbe3f85'


def test_geometry_streams_are_disjoint_and_final_cases_are_distinct():
    group=next(g for g in cases.groups('final') if g['task']=='ROUGH')
    streams={s:{cases.case_from_group(group,i,suite=s)['terrain']['terrain_seed'] for i in range(100)}
             for s in ('train','dev','final')}
    assert all(len(v)==100 for v in streams.values())
    assert not streams['train']&streams['dev'] and not streams['dev']&streams['final']
    assert not streams['train']&streams['final']
    t=cases.terrain('rough',amplitude=.08)
    assert len(set(cases.training_seed_pool(t)))==8
    assert not set(cases.training_seed_pool(t))&streams['final']


def test_training_commands_have_exact_straight_atoms_and_frozen_schedule():
    rng=random.Random(42);commands=[cases.sample_command(rng) for _ in range(10000)]
    count=sum(c[0]>0 and c[1]==c[2]==0 for c in commands)
    assert 2300<count<2700
    case=cases.training_case('ROUGH','C',3,random.Random(42),9)
    assert len(case['command_schedule'])==5 and case['command_schedule'][0]==case['command']
    assert case['terrain']['terrain_seed'] in cases.training_seed_pool(case['terrain'])
    assert cases.digest({k:v for k,v in case.items() if k!='case_sha256'})==case['case_sha256']


@pytest.mark.parametrize('n,expected',[(2,((2,),(1,))),(4,((4,3),(2,),(1,))),
                                      (10,((10,9,8,7),(6,5,4),(3,2,1)))])
def test_nonempty_short_stair_bands(n,expected):
    assert support_bands(n)==expected


def test_stand_passes_but_middle_rotation_and_vertical_hop_cannot_hide():
    case=find_case('STAND')
    good=[frame(position=(case['spawn_x'],0.,.4)) for _ in range(1000)]
    assert grade_case(case,good)['passed']
    bad=copy.deepcopy(good);bad[100]['angular_velocity']=[0.,0.,.4]
    result=grade_case(case,bad)
    assert not result['passed'] and 'hold_continuity' in result['reasons']
    bad=copy.deepcopy(good);bad[200]['v_world']=[0.,0.,.11]
    assert 'hold_continuity' in grade_case(case,bad)['reasons']


def test_stand_missing_physics_is_invalid_not_silent_success():
    case=find_case('STAND');rows=[frame() for _ in range(1000)]
    del rows[20]['angular_velocity']
    result=grade_case(case,rows)
    assert not result['valid'] and not result['passed']


def test_rough_stand_uses_current_support_normal():
    case=find_case('STAND','slope')
    rows=[frame(pitch_deg=12.,relative_attitude_deg=[0.,2.],clearance=.29) for _ in range(1000)]
    assert grade_case(case,rows)['passed']
    flat=find_case('STAND','flat')
    assert not grade_case(flat,rows)['passed']


def motion_trace(case,rotation=0.,actual_scale=1.):
    p=np.array([case['spawn_x'],0.,.4]);yaw=rotation;rows=[]
    c=np.asarray(case['command']);dt=.02
    for _ in range(1000):
        actual=c*actual_scale;co,si=math.cos(yaw),math.sin(yaw)
        vw=np.array([co*actual[0]-si*actual[1],si*actual[0]+co*actual[1],0.])
        p+=dt*vw
        rows.append(frame('WALK',c,p,yaw,v_world=vw,angular_velocity=[0.,0.,actual[2]],yaw_rate=actual[2]))
        yaw+=actual[2]*dt
    return rows


def test_motion_scoring_is_rotation_invariant_for_curved_body_commands():
    group=next(g for g in cases.groups('final') if g['task']=='FLAT' and g['command']==[.3,.2,.3])
    case=cases.case_from_group(group,suite='final')
    a=grade_case(case,motion_trace(case,0.));b=grade_case(case,motion_trace(case,math.pi/2))
    assert a['passed'] and b['passed']
    assert a['segments'][0]['actual']==pytest.approx(b['segments'][0]['actual'])


@pytest.mark.parametrize('drift_after_warmup', [False, True])
def test_turn_drift_is_local_to_each_continuous_turn(drift_after_warmup):
    case = dict(find_case('FLAT'), resample_commands=True)
    position = np.array([case['spawn_x'], 0., .4])
    yaw = 0.
    rows = []
    for step in range(1000):
        turning = step < 200 or 400 <= step < 600
        command = (0., 0., .5) if turning else (.3, 0., 0.)
        velocity = np.array([math.cos(yaw)*command[0], math.sin(yaw)*command[0], 0.])
        # Initial warmup drift is excluded. A later scored drift remains
        # a failure even if the final movement window is a straight walk.
        if step < 100 or (drift_after_warmup and 400 <= step < 600):
            velocity[1] += .15
        position += .02 * velocity
        rows.append(frame('WALK', command, position, yaw, v_world=velocity))
        yaw += .02 * command[2]
    result = grade_case(case, rows)
    assert result['passed'] == (not drift_after_warmup)
    assert result['reasons'] == (['turn_drift:WALK'] if drift_after_warmup else [])
    assert result['segments'][0]['turn_drift'] == pytest.approx(.6 if drift_after_warmup else 0.)


def test_small_command_stall_cannot_pass_rmse_only():
    group=next(g for g in cases.groups('final') if g['task']=='FLAT' and g['command']==[-.15,0.,0.])
    case=cases.case_from_group(group,suite='final')
    result=grade_case(case,motion_trace(case,actual_scale=.5))
    assert result['segments'][0]['rmse_xy']<.1
    assert not result['passed'] and 'missing_directional_motion:WALK' in result['reasons']


@pytest.mark.parametrize('task,kind,steps', [('FLAT','flat',240), ('ROUGH','rough',400)])
def test_motion_lesson_grades_the_training_duration_and_tracking(task,kind,steps):
    case = dict(find_case(task,kind), suite='train', training_profile='recovery-v1',
                training_episode_steps=steps, max_steps=steps)
    good = grade_case(case,motion_trace(case)[:steps])
    assert good['passed'] and good['expected_steps'] == steps and good['grading_scope'] == 'recovery-v1-training-lesson'
    bad = grade_case(case,motion_trace(case,actual_scale=0.)[:steps])
    assert not bad['passed'] and 'missing_directional_motion:WALK' in bad['reasons']
    short = grade_case(case,motion_trace(case)[:steps-1])
    assert short['reasons'] == ['motion_duration']


def test_short_stand_lesson_scores_the_last_half_and_requires_timely_stability():
    case = dict(find_case('STAND'), suite='train', training_profile='recovery-v1',
                training_episode_steps=241, max_steps=241)
    rows = [frame(position=(case['spawn_x'],0.,.4)) for _ in range(241)]
    good = grade_case(case,rows)
    assert good['passed'] and good['segments'][0]['hold_scored'] == 121
    # Missing one support on 13 of the final 121 steps puts four-foot support under 90%.
    for row in rows[-13:]:
        row['safe_support'][0] = False
    assert grade_case(case,rows)['reasons'] == ['hold_mean_quality']
    for row in rows[-13:]:
        row['safe_support'][0] = True
    for row in rows[:95]:
        row['angular_velocity'] = [.3,0.,0.]
    assert grade_case(case,rows)['passed']  # 25 consecutive stable steps end at step 120.
    rows[95]['angular_velocity'] = [.3,0.,0.]
    assert grade_case(case,rows)['reasons'] == ['late_stabilization']


@pytest.mark.parametrize('suite,profile', [('dev','recovery-v1'),('final','recovery-v1'),
                                          ('qualification','recovery-v1'),('train','legacy')])
def test_short_lesson_fields_do_not_override_other_grading_contracts(suite,profile):
    case = dict(find_case('STAND'),suite=suite,training_profile=profile,training_episode_steps=241)
    rows = [frame(position=(case['spawn_x'],0.,.4)) for _ in range(1000)]
    short = grade_case(case,rows[:241])
    assert not short['passed'] and 'hold_duration' in short['reasons'] and 'grading_scope' not in short
    assert grade_case(case,rows)['passed']


def test_failure_wins_over_top_event_and_legacy_up_has_no_stand_requirement():
    case=find_case('UP','stairs')
    row=frame('CLIMB',case['command'],top_event=True)
    assert grade_case(case,[row])['passed']
    row['failure']=True
    assert not grade_case(case,[row])['passed']


def test_two_step_descent_and_missing_high_band_counterexample():
    group=next(g for g in cases.groups('dev','A',0) if g['task']=='DOWN' and g['terrain']['N']==2)
    case=cases.case_from_group(group)
    rows=[frame('DOWN',case['command'],position=(.3,0.,.4),support_tread_index=[2,2,-1,-1]),
          frame('DOWN',case['command'],position=(.1,0.,.4),support_tread_index=[1,1,-1,-1])]
    rows += [frame('DOWN',case['command'],position=(-.81,0.,.4),
                   foot_bottom_contact=[True]*4,bottom_event=i==4) for i in range(5)]
    assert grade_case(case,rows)['passed']
    result=grade_case(case,rows[1:])
    assert not result['passed'] and 'missing_bottom_endpoint' in result['reasons']
    for field in ('command','request'):
        altered=copy.deepcopy(rows)
        altered[-1][field]=[0.,0.,0.]
        assert grade_case(case,altered)['reasons']==['command_timing:DOWN']


@pytest.mark.parametrize('phase', ['DOWN','RETURN'])
def test_chain_reverse_phases_bind_both_commands_to_down_speed(phase):
    case=find_case('CHAIN','chain')
    reverse=[case['down_speed'],0.,0.]
    for command,request,matched in ((reverse,reverse,True),(case['command'],reverse,False),
                                    (reverse,case['command'],False)):
        result=grade_case(case,[frame(phase,command,request=request)],completed=False)
        assert result['segments'][0]['command_match'] == matched


def test_final_strata_cannot_hide_two_failures_in_one_stop_mode():
    results=[dict(case_sha256=str(i),task='CHAIN',passed=i not in (0,2),valid=True,reasons=[],
                  stratum_id='instant' if i%2==0 else 'ramp_2s') for i in range(100)]
    result=summarize_group(results)
    assert result['successes']==98 and not result['passed']
    results[2]['passed']=True;results[3]['passed']=False
    assert summarize_group(results)['passed']


def test_wilson_is_not_a_98_percent_population_guarantee():
    lower,upper=wilson_interval(98,100)
    assert lower==pytest.approx(.9299882,abs=1e-6)
    assert upper<1 and lower<.98


def test_physical_case_bound_includes_padding_for_unequal_length_lanes():
    group=next(g for g in cases.groups('final') if g['task']=='CHAIN')
    manifest=[cases.case_from_group(group,i,suite='final') for i in range(20)]
    summary=cases.manifest_summary(manifest)
    assert summary['max_physical_samples']==20*max(c['max_steps'] for c in manifest)
    assert summary['max_effective_samples']==sum(c['max_steps'] for c in manifest)
    assert summary['max_padding_samples']>0


def test_distinct_case_seeds_do_not_excuse_reused_compiled_rough_geometry():
    group=next(g for g in cases.groups('dev') if g['task']=='ROUGH' and g['terrain']['kind']=='rough')
    expected=[cases.case_from_group(group,i) for i in range(2)]
    results=[dict(case_sha256=c['case_sha256'],task='ROUGH',passed=True,valid=True,reasons=[],
                  compiled_heightfield_sha256='a'*64) for c in expected]
    report=summarize_group(results,suite='dev',expected_cases=expected,require_geometry=True)
    assert report['invalid_count']==1 and not report['passed']
    assert report['distinct_compiled_heightfields']==1
    results[1]['compiled_heightfield_sha256']='b'*64
    assert summarize_group(results,suite='dev',expected_cases=expected,require_geometry=True)['passed']


def test_worker_preserves_first_failure_charges_padding_and_binds_cache(tmp_path):
    import torch
    group=next(g for g in cases.groups('dev') if g['task']=='STAND' and g['terrain']['kind']=='flat')
    manifest=[cases.case_from_group(group,i,suite='dev') for i in range(2)]
    instances=[]
    class FakeEnv:
        fail_second=True
        def __init__(self,*,num_envs,cases,**kwargs):
            self.num_envs=num_envs;self.cases=cases;self.steps=0;self.terrain_hashes={}
            instances.append(self)
        def observe(self):return dict(proprio=torch.zeros(self.num_envs,45))
        def step(self,actions):
            self.steps+=1
            rows=[frame(position=(c['spawn_x'],0.,.4),failure=(self.fail_second and i==1 and self.steps==10))
                  for i,c in enumerate(self.cases)]
            packed={key:[r[key] for r in rows] for key in rows[0]}
            done=torch.tensor([self.steps>=1000,self.steps>=(10 if self.fail_second else 1000)])
            return self.observe(),torch.zeros(2),done,dict(frame=packed)
        def close(self):pass
    args=dict(suite='dev',device='cpu',code_sha256='f'*64,manifest=manifest,
              policy=lambda obs:torch.zeros(len(obs['proprio']),12),policy_identity='test-constant-zero',
              env_factory=FakeEnv)
    result=run_evaluation(None,tmp_path/'eval',**args)
    assert result['denominator']==2 and result['successes']==1 and not result['passed']
    assert result['accounting']['charged_samples']==2000
    assert result['accounting']['executed_samples']==2000
    assert len(instances)==1
    assert run_evaluation(None,tmp_path/'eval',**args)==result
    assert len(instances)==1
    args['code_sha256']='e'*64
    with pytest.raises(ValueError,match='identity'):
        run_evaluation(None,tmp_path/'eval',**args)
    FakeEnv.fail_second=False
    args.update(suite='final',code_sha256='f'*64)
    partial=run_evaluation(None,tmp_path/'partial_final',**args)
    assert partial['successes']==2
    assert all(s['passed'] for s in partial['summaries'].values())
    assert not partial['formal_eligible'] and not partial['passed']


def test_worker_recovery_never_resamples_a_recorded_failure(tmp_path):
    import torch
    group=next(g for g in cases.groups('dev') if g['task']=='STAND' and g['terrain']['kind']=='flat')
    manifest=[cases.case_from_group(group,i,suite='dev') for i in range(2)]
    attempts=[]
    class InterruptedEnv:
        def __init__(self,*,num_envs,cases,**kwargs):
            self.cases=cases;self.num_envs=num_envs;self.steps=0
            self.first_attempt=not attempts
            attempts.append([c['case_sha256'] for c in cases])
        def observe(self):return dict(proprio=torch.zeros(self.num_envs,45))
        def step(self,actions):
            self.steps+=1
            if self.first_attempt and self.steps==20:
                raise RuntimeError('simulated interrupted batch')
            rows=[frame(position=(c['spawn_x'],0.,.4),failure=self.first_attempt and i==0 and self.steps==10)
                  for i,c in enumerate(self.cases)]
            packed={key:[r[key] for r in rows] for key in rows[0]}
            terminal=torch.tensor([self.steps>=(10 if self.first_attempt and i==0 else 1000)
                                   for i in range(self.num_envs)])
            return self.observe(),torch.zeros(self.num_envs),terminal,dict(frame=packed)
        def close(self):pass
    args=dict(suite='dev',device='cpu',code_sha256='f'*64,manifest=manifest,
              policy=lambda obs:torch.zeros(len(obs['proprio']),12),policy_identity='test-constant-zero',
              env_factory=InterruptedEnv)
    output=tmp_path/'resume'
    with pytest.raises(RuntimeError,match='interrupted batch'):
        run_evaluation(None,output,**args)
    partial=json.loads(next(output.glob('*.partial.json')).read_text())
    assert len(partial['results'])==1 and not partial['results'][0]['passed']
    result=run_evaluation(None,output,**args)
    assert attempts==[[c['case_sha256'] for c in manifest],[manifest[1]['case_sha256']]]
    assert result['denominator']==2 and result['successes']==1 and not result['passed']
    assert {k:result['accounting'][k] for k in ('charged_samples','executed_samples','uncertain_samples')}==dict(
        charged_samples=1040,executed_samples=1038,uncertain_samples=2)


def test_r4_evaluation_configures_the_frozen_perception_pair_before_observation(tmp_path):
    import torch
    case=find_case('STAND',suite='dev')
    pair=dict(arm='fpm',alpha=1.,version=7,fpm_hash='a'*64,contract='b'*64)
    configured=[]
    class Policy:
        def perception_state(self):return pair
        def __call__(self,obs):return torch.zeros(len(obs['proprio']),12)
    class Env:
        def __init__(self,*,perception,cases,num_envs,**kwargs):
            assert perception=='fpm' and num_envs==1
            self.configured=False
        def configure_perception(self,state):
            assert state==pair;self.configured=True;configured.append(state)
        def observe(self):
            assert self.configured
            return dict(proprio=torch.zeros(1,45))
        def step(self,action):
            row=frame(failure=True)
            return self.observe(),torch.zeros(1),torch.ones(1,dtype=torch.bool),dict(frame={k:[v] for k,v in row.items()})
        def close(self):pass
    result=run_evaluation(None,tmp_path/'paired',suite='dev',device='cpu',code_sha256='a'*64,
        manifest=[case],policy=Policy(),policy_identity=pair,env_factory=Env)
    assert configured==[pair] and result['denominator']==1
    assert result['accounting']['charged_samples']==1


def test_r4_checkpoint_loader_rejects_torn_pair_and_legacy_state(tmp_path):
    import torch
    from src.tasks.velocity.multiskill.model import MultiskillActorCritic
    model=MultiskillActorCritic('fpm').eval()
    state=dict(model=model.state_dict(),perception=model.checkpoint_metadata())
    path=tmp_path/'paired.pt';torch.save(state,path)
    loaded=load_policy(path)
    assert loaded.checkpoint_metadata()==model.checkpoint_metadata()
    state['perception']['alpha']=1.
    torch.save(state,path)
    with pytest.raises(ValueError,match='paired'):load_policy(path)
    torch.save(dict(model=model.state_dict()),path)
    with pytest.raises(ValueError,match='paired'):load_policy(path)
