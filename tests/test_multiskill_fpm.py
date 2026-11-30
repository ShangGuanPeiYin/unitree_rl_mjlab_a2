"""R4 causal labels, sensor-only inputs, exact migration, and paired restoration."""
import copy
import math

import pytest
import torch

from src.tasks.velocity.multiskill.fpm import FootPredictor,label_trajectory,masked_loss
from src.tasks.velocity.multiskill.fpm_data import CompactRing,sufficient_validation
from src.tasks.velocity.multiskill.fpm_training import publication_gate
from src.tasks.velocity.multiskill.fpm_training import fit_predictor
from src.tasks.velocity.multiskill.fpm_supervision import PerceptionSupervisor
from src.tasks.velocity.multiskill.model import create_models,load_inference_policy
from src.tasks.velocity.multiskill.learning import MultiskillLearner
from src.tasks.velocity.multiskill import spec


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def trajectory(t=8,n=1):
    return dict(position=torch.zeros(t,n,3),yaw=torch.zeros(t,n),
        episode=torch.zeros(t,n,dtype=torch.long),request=torch.zeros(t,n,3),
        version=torch.zeros(t,n,dtype=torch.long),physics_step=torch.arange(t)[:,None].expand(-1,n)*4,
        event_step=torch.zeros(t,n,4,dtype=torch.long),event_position=torch.zeros(t,n,4,3),
        event_episode=torch.zeros(t,n,4,dtype=torch.long))


def test_fixed_feet_simultaneous_events_use_source_pose_and_strict_first_time():
    data=trajectory();data['position'][:,:,0]=torch.arange(8)[:,None]*.01
    data['yaw'][0]=math.pi/2
    data['event_step'][2,0,[0,3]]=10
    data['event_position'][2,0,0]=torch.tensor([1.,2.,.4])
    data['event_position'][2,0,3]=torch.tensor([-1.,-2.,.3])
    out=label_trajectory(**data,horizon=12)
    assert out['xy_mask'][0,0].tolist()==[True,False,False,True]
    assert torch.allclose(out['xy'][0,0,0],torch.tensor([2.,-1.]),atol=1e-6)
    assert torch.allclose(out['xy'][1,0,0],torch.tensor([.99,2.]),atol=1e-6)
    assert not out['xy_mask'][3,0].any() # first contact is in the past


@pytest.mark.parametrize('boundary',('episode','request','version'))
def test_censor_boundaries_keep_observed_positives_but_never_invent_negative(boundary):
    data=trajectory()
    data[boundary][4:]=1
    data['event_step'][2,0,0]=10;data['event_position'][2,0,0,0]=.4
    data['event_step'][5,0,1]=22;data['event_position'][5,0,1,0]=.8
    if boundary=='episode':data['event_episode'][5,0,1]=1
    out=label_trajectory(**data,horizon=20)
    assert out['xy_mask'][0,0,0]
    assert not out['event_mask'][0,0,1: ].any()
    assert not out['complete_window'][0,0].any()
    assert not out['xy_mask'][0,0,1]


def test_standstill_has_true_negative_scores_without_xy_targets_and_tail_is_censored():
    out=label_trajectory(**trajectory(),horizon=12)
    assert out['event_mask'][:5].all()
    assert not out['event'].any() and not out['xy_mask'].any()
    assert not out['event_mask'][5:].any()
    assert torch.count_nonzero(out['xy'])==0


def test_fpm_masked_gradient_never_trains_censored_coordinates():
    prediction=torch.randn(3,12,requires_grad=True)
    target=dict(xy=torch.full((3,4,2),100.),xy_mask=torch.zeros(3,4,dtype=torch.bool),
        event=torch.zeros(3,4),event_mask=torch.ones(3,4,dtype=torch.bool))
    loss=masked_loss(prediction,target,torch.tensor([0,0,4]));loss.backward()
    assert torch.count_nonzero(prediction.grad[:,:8])==0
    assert prediction.grad[:,8:].abs().sum()>0
    target['event_mask'].zero_();prediction.grad=None
    masked_loss(prediction,target,torch.tensor([0,0,4])).backward()
    assert torch.count_nonzero(prediction.grad)==0


def test_fpm_normalization_fixes_commands_and_exposes_only_history():
    model=FootPredictor();history=torch.randn(31,5,45)
    history[:,:,6:9]=0
    model.fit_normalizer(history)
    for frame in range(5):
        assert torch.equal(model.input_mean[frame*45+6:frame*45+9],torch.zeros(3))
        assert torch.equal(model.input_std[frame*45+6:frame*45+9],torch.tensor([1.,.5,1.]))
    xy,p=model.predict(history)
    assert xy.shape==(31,4,2) and p.shape==(31,4)
    assert ((p>=0)&(p<=1)).all()
    with pytest.raises(ValueError):model(torch.zeros(31,36))


def observations(n=4):
    p=torch.randn(n,45)*.1
    return dict(proprio=p,history=p[:,None].repeat(1,5,1),heightmap=torch.rand(n,3,40,30),
        full_heightmap=torch.rand(n,3,48,30),published_heightmap=torch.rand(n,3,48,30),
        route_error=torch.tensor([0.,0.,1.]).expand(n,3).clone(),privileged=torch.randn(n,35),
        future_xy=torch.randn(n,4,2)*.1,support_xy=torch.randn(n,4,2)*.1,event_score=torch.ones(n,4),
        future_patches=torch.rand(n,4,3,7,7),support_patches=torch.rand(n,4,3,5,5))


@pytest.mark.skipif(not spec.S1_PATH.exists(),reason='immutable local S1 artifact unavailable')
@pytest.mark.parametrize('arm',('full','heuristic','fpm'))
def test_three_arm_exact_source_and_shadow_adapter_gradient(arm):
    model,teacher=create_models(perception_arm=arm)
    obs=observations()
    with torch.no_grad():assert torch.equal(model(obs),teacher(obs))
    model.set_training_round(6)
    loss=(model.shadow_action(obs)-teacher(obs).detach()-.05).square().mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.actor.new_perception.parameters())
    assert all(p.grad is None for name,p in model.named_parameters()
               if not name.startswith('actor.new_perception.'))
    assert all(p.grad is None and not p.requires_grad for p in model.fpm.parameters())


@pytest.mark.skipif(not spec.S1_PATH.exists(),reason='immutable local S1 artifact unavailable')
def test_local_alpha_one_never_reads_full_map_and_checkpoint_pair_cannot_drift():
    model,_=create_models();model.publish_perception(alpha=1.,predictor=model.fpm.frozen_copy())
    obs=observations();expected=model(obs)
    sparse={k:v for k,v in obs.items() if 'heightmap' not in k and k!='privileged'}
    assert torch.equal(model(sparse),expected)
    state=dict(model=copy.deepcopy(model.state_dict()),perception=model.checkpoint_metadata())
    restored=load_inference_policy(state)
    assert torch.equal(restored(sparse),expected)
    state['perception']['version']+=1
    with pytest.raises(ValueError,match='disagrees'):load_inference_policy(state)


def test_gate_requires_all_active_feet_and_never_calls_insufficient_a_failure():
    counts={k:dict(positive=[300]*4,complete=[300]*4,negative=[300]*4) for k in ('UP','DOWN','STOP')}
    assert sufficient_validation(counts,['UP','DOWN','STOP'])['sufficient']
    counts['DOWN']['positive'][3]=199
    result=sufficient_validation(counts,['UP','DOWN','STOP'])
    assert not result['sufficient'] and result['missing']==['DOWN/3/positive']
    metric={f'UP/{f}':dict(brier=.02,coverage=.95,in_fov_xy_rate=1.,recall=.97) for f in range(4)}
    assert publication_gate(metric,metric,metric,metric,['UP'])['passed']
    candidate=copy.deepcopy(metric);candidate['UP/2']['recall']=.94
    assert not publication_gate(candidate,metric,metric,metric,['UP'])['passed']


def compact_evidence():
    ring=CompactRing(rounds=3,horizon=48)
    n=4
    for frame in range(150):
        snapshot=dict(proprio=torch.full((n,45),frame/100.),base_position=torch.zeros(n,3),
            yaw=torch.zeros(n),episode_id=torch.zeros(n,dtype=torch.long),
            physics_step_id=torch.full((n,),frame*4,dtype=torch.long),request=torch.zeros(n,3),
            terrain_seed=torch.arange(n),initial_seed=torch.arange(101,105),
            history_steps=torch.full((n,),frame,dtype=torch.long),
            support_xy=torch.zeros(n,4,2),task=['UP']*n,phase=['CLIMB']*n,
            terrain_pool_index=torch.tensor([0,6,1,7]))
        events={}
        if frame%20==0:
            events=dict(world=torch.arange(n).repeat_interleave(4),foot=torch.arange(4).repeat(n),
                first_step=torch.full((n*4,),frame*4+1),confirmed_step=torch.full((n*4,),frame*4+2),
                position=torch.ones(n*4,3)*.1,episode_id=torch.zeros(n*4,dtype=torch.long))
        ring.append(snapshot,events,policy_version=frame//48,perception_version='stable')
    return ring


def test_compact_ring_bounds_history_and_geometry_split_without_full_maps():
    ring=compact_evidence();report=ring.report()
    assert report['frames']==report['capacity_frames']==144 and report['full']
    assert all('history' not in row and not any('map' in k for k in row) for row in ring.frames)
    dataset=ring.dataset();train,val=dataset.select(torch.Generator().manual_seed(42))
    assert len(train) and len(val)
    assert set(dataset.ids[train,1].tolist())=={0,2}
    assert set(dataset.ids[val,1].tolist())=={1,3}
    h,target,_=dataset.batch(train[:2])
    assert torch.allclose(h[:,1:,0]-h[:,:-1,0],torch.full((2,4),.01),atol=1e-6)
    assert target['xy_mask'].all()
    assert torch.allclose(target['xy'],torch.full_like(target['xy'],.1))


def test_fit_has_independent_rng_train_only_norm_and_reproducible_parameters(monkeypatch):
    dataset=compact_evidence().dataset()
    train,_=dataset.select(torch.Generator().manual_seed(42))
    def forbidden_seed(*args,**kwargs):
        raise AssertionError('FPM fit must never reseed policy CUDA generators')
    monkeypatch.setattr(torch,'manual_seed',forbidden_seed)
    monkeypatch.setattr(torch.cuda,'manual_seed_all',forbidden_seed)
    before=torch.get_rng_state().clone()
    a,report=fit_predictor(dataset,train,seed=19,epochs=2,batch_size=64)
    assert torch.equal(before,torch.get_rng_state())
    b,other=fit_predictor(dataset,train,seed=19,epochs=2,batch_size=64)
    assert report==other and report['optimizer_updates']>0
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    history,_,_=dataset.batch(train)
    assert torch.allclose(a.input_mean[0],history.reshape(len(history),225)[:,0].mean(),atol=1e-6)
    assert not any(p.requires_grad for p in a.parameters())


def test_combined_fpm_and_alpha_gate_catches_interaction_and_restores_old_alpha():
    class Model(torch.nn.Module):
        perception_arm='fpm'
        def __init__(self):
            super().__init__();self.std=torch.nn.Parameter(torch.ones(12)*.1)
            self.register_buffer('perception_alpha',torch.tensor(0.))
            self.register_buffer('perception_version',torch.tensor(0))
            self.fpm=FootPredictor()
        @property
        def alpha(self):return float(self.perception_alpha)
        def forward(self,obs):return obs['event_score'][:,:1].expand(-1,12)*self.perception_alpha
    class Env:
        @staticmethod
        def local_perception_for(snapshot,fpm=None,arm='fpm'):
            return dict(event_score=torch.ones(len(snapshot['history']),4)*(fpm is not None))
    supervisor=PerceptionSupervisor(Model(),42)
    supervisor.active_tasks={'UP'}
    supervisor.shadows['UP'].append(dict(history=torch.zeros(1,5,45),event_score=torch.zeros(1,4)))
    assert supervisor.shadow_gate(Env(),object(),0.)['passed']
    assert supervisor.shadow_gate(Env(),None,.04)['passed']
    combined=supervisor.shadow_gate(Env(),object(),.04)
    assert not combined['passed'] and combined['mean_kl']>.01
    assert supervisor.model.alpha==0.


@pytest.mark.skipif(not spec.S1_PATH.exists(),reason='immutable local S1 artifact unavailable')
def test_paired_learner_restore_keeps_rng_but_discards_unfinished_evidence():
    model,_=create_models();learner=MultiskillLearner(model)
    learner.supervisor.ring=compact_evidence()
    learner.supervisor.ring_peak_steps=144
    learner.supervisor.shadows['UP'].append(observations(1))
    state=copy.deepcopy(learner.state_dict())
    assert state['perception_supervisor']['pending_evidence_saved'] is False
    restored_model=copy.deepcopy(model);restored=MultiskillLearner(restored_model,seed=99)
    restored.load_state_dict(state)
    assert not restored.supervisor.ring.frames and not restored.supervisor.shadows
    assert restored.supervisor.evidence_pending and restored.supervisor.ring_peak_steps==144
    assert torch.equal(restored.supervisor.rng.get_state(),learner.supervisor.rng.get_state())


@pytest.mark.skipif(not spec.S1_PATH.exists(),reason='immutable local S1 artifact unavailable')
def test_statistical_candidate_pass_with_shadow_rejection_never_enables_bootstrap(monkeypatch):
    from src.tasks.velocity.multiskill import fpm_supervision as module
    model,_=create_models();supervisor=PerceptionSupervisor(model,42)
    supervisor.ring=compact_evidence()
    supervisor.active_tasks={'UP'};supervisor.rounds_in_context=3
    class Dataset:
        def select(self,rng):return torch.tensor([0,1]),torch.tensor([2,3])
        def counts(self,ids):return {'UP':dict(positive=[200]*4,complete=[200]*4,negative=[0]*4)}
    monkeypatch.setattr(supervisor.ring,'dataset',lambda:Dataset())
    monkeypatch.setattr(module,'fit_predictor',lambda *a,**k:(model.fpm.frozen_copy(),{}))
    monkeypatch.setattr(module,'predictor_metrics',lambda *a,**k:{})
    monkeypatch.setattr(module,'publication_gate',lambda *a,**k:dict(passed=True))
    monkeypatch.setattr(supervisor,'shadow_gate',lambda *a,**k:dict(passed=False,samples=100,mean_kl=.2))
    report=supervisor.after_round(object(),52)
    assert report['fit_executed'] and report['shadow_checked']
    assert report['fit_ring_steps']==144
    assert not report['evidence_ready'] and model.alpha==0. and int(model.perception_version)==0
    report=supervisor.after_round(object(),56)
    assert not report['fit_executed'] and report['fit_ring_steps']==0
    assert not report['evidence_ready'] and model.alpha==0.


@pytest.mark.skipif(not spec.S1_PATH.exists(),reason='immutable local S1 artifact unavailable')
def test_first_alpha_one_round_survives_restore_and_evidence_clear(monkeypatch):
    model,_=create_models(perception_arm='full')
    model.publish_perception(alpha=.96)
    supervisor=PerceptionSupervisor(model,42);supervisor.rounds_in_context=3
    monkeypatch.setattr(supervisor,'shadow_gate',lambda *a,**k:dict(passed=True,samples=10))
    class Env:
        def configure_perception(self,state):pass
    report=supervisor.after_round(Env(),52)
    assert model.alpha==1. and report['first_alpha_one_round']==52
    supervisor.clear('curriculum')
    restored=PerceptionSupervisor(model,99)
    restored.load_state_dict(copy.deepcopy(supervisor.state_dict()))
    assert restored.first_alpha_one_round==52
    assert restored.after_round(Env(),60)['first_alpha_one_round']==52
