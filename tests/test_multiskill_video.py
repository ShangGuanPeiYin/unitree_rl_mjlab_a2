"""CPU replay checks: causal annotations, paired environment and play ledger."""
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.tasks.velocity.multiskill import cases,video
from src.tasks.velocity.multiskill.evaluation import EvaluationCosts


PAIR=dict(architecture='test-r4',arm='fpm',alpha=1.,version=2,fpm_hash='a'*64,contract='b'*64)


def observations():
    support=torch.tensor([[[.3,.2],[.3,-.2],[-.3,.2],[-.3,-.2]]])
    obs=dict(proprio=torch.zeros(1,45),history=torch.zeros(1,5,45),route_error=torch.zeros(1,3),
             future_xy=support+torch.tensor([.1,0.]),support_xy=support,event_score=torch.ones(1,4))
    for name,size in (('future',7),('support',5)):
        obs[name+'_patches']=torch.zeros(1,4,3,size,size);obs[name+'_patches'][:,:,1]=1.
    snapshot=dict(base_position=torch.tensor([[10.,20.,.4]]),yaw=torch.tensor([math.pi/2]),
        map_frame=dict(height=torch.full((1,48,30),.2),valid=torch.ones(1,48,30,dtype=torch.bool),
            position=torch.tensor([[10.,20.,.4]]),yaw=torch.zeros(1),sample_step=torch.tensor([0]),
            episode_id=torch.tensor([1]),current_step=torch.tensor([0])))
    return obs,snapshot


def feet_world(obs,snapshot):
    xy=video._rotate(obs['support_xy'][0].numpy(),float(snapshot['yaw'][0]))+snapshot['base_position'][0,:2].numpy()
    return np.c_[xy,np.full(4,.232)]


def test_overlay_uses_action_time_yaw_and_never_mutates_observations():
    obs,snapshot=observations();original={k:v.clone() for k,v in obs.items()}
    predicted=video.prediction_overlay(obs,snapshot,PAIR,0)
    assert predicted['future_world_xy'][0]==pytest.approx([9.8,20.4],abs=1e-6)
    assert predicted['future_surface_height']==pytest.approx([.2]*4)
    assert np.ptp(predicted['future_patch_corners_xy'][0],axis=0)==pytest.approx([.35,.35])
    assert np.ptp(predicted['support_patch_corners_xy'][0],axis=0)==pytest.approx([.25,.25])
    events=dict(world=torch.tensor([0]),foot=torch.tensor([2]),position=torch.tensor([[9.8,19.7,.2]]),
                first_step=torch.tensor([3]),confirmed_step=torch.tensor([4]),episode_id=torch.tensor([1]))
    actual=video.observed_overlay(predicted,feet_world(obs,snapshot),events,1)
    assert predicted['touchdowns']==[] and actual['touchdowns'][0]['foot']==2
    assert actual['prediction_control_step']==0 and actual['actual_control_step']==1
    assert all(torch.equal(v,original[k]) for k,v in obs.items())
    obs['future_xy']+=5
    assert actual['future_xy'][0]==pytest.approx([.4,.2])
    events['confirmed_step']=torch.tensor([8])
    with pytest.raises(ValueError,match='not observed'):video.observed_overlay(predicted,feet_world(original,snapshot),events,1)


def test_invalid_map_does_not_invent_surface_markers_and_scene_is_decorative():
    import mujoco
    obs,snapshot=observations();snapshot['map_frame']['valid'][:]=False
    predicted=video.prediction_overlay(obs,snapshot,PAIR,0)
    assert predicted['future_surface_height']==[None]*4
    actual=video.observed_overlay(predicted,feet_world(obs,snapshot),None,0)
    scene=mujoco.MjvScene(mujoco.MjModel.from_xml_string('<mujoco><worldbody/></mujoco>'),maxgeom=20)
    assert video.append_scene_markers(scene,actual)==4
    assert scene.ngeom==4
    for i in range(4):
        assert np.asarray(scene.geoms[i].pos)==pytest.approx(actual['actual_feet_world'][i])
        assert scene.geoms[i].category==mujoco.mjtCatBit.mjCAT_DECOR
    case=dict(task='DOWN',case_sha256='c'*64)
    image=video.draw_overlay(np.zeros((480,640,3),dtype=np.uint8),actual,case=case,
                             checkpoint_sha='d'*64,phase='DOWN',terminal=False)
    assert image.shape==(480,640,3) and image.dtype==np.uint8 and image.any()


def test_play_freezes_pair_counts_one_physical_step_and_preserves_first_terminal(tmp_path,monkeypatch):
    obs,snapshot=observations();instances=[];writers=[]
    class Policy:
        def perception_state(self):return dict(PAIR)
        def __call__(self,observation):
            assert 'touchdown_events' not in observation and 'perception_overlay' not in observation
            return torch.zeros(1,12)
    class Env:
        def __init__(self,*,perception,num_envs,auto_reset,**kwargs):
            assert perception=='fpm' and num_envs==1 and not auto_reset
            self.configured=False;self.steps=0;self.closed=False;instances.append(self)
            self.foot_ids=torch.arange(4)
            self.robot=SimpleNamespace(data=SimpleNamespace(site_pos_w=torch.tensor(feet_world(obs,snapshot))[None],
                root_link_pos_w=snapshot['base_position']))
            self.sim=SimpleNamespace(data=SimpleNamespace(qpos=torch.zeros(1,19),qvel=torch.zeros(1,18)))
        def configure_perception(self,state):assert state==PAIR;self.configured=True
        def observe(self):assert self.configured;return copy.deepcopy(obs)
        def shadow_snapshot(self):return copy.deepcopy(snapshot)
        def step(self,action):
            self.steps+=1
            if self.steps>1:raise AssertionError('must stop at first terminal')
            row=dict(phase='STAND',command=[0.,0.,0.],request=[0.,0.,0.],position=[0.,0.,.4],
                v_world=[0.,0.,0.],angular_velocity=[0.,0.,0.],action_yaw=0.,yaw_rate=0.,roll_deg=0.,
                pitch_deg=0.,relative_attitude_deg=[0.,0.],safe_support=[True]*4,foot_tangent_speed=[0.]*4,
                clearance=.4,failure=True,timeout=False,top_event=False,bottom_event=False)
            return self.observe(),torch.zeros(1),torch.tensor([True]),dict(frame={k:[v] for k,v in row.items()})
        def close(self):self.closed=True
    class Renderer:
        def __init__(self,env,width,height):self.width=width;self.height=height
        def render(self,step,record):return np.zeros((self.height,self.width,3),np.uint8),8
        def save_model(self,path):Path(path).write_bytes(b'render geometry')
        def close(self):pass
    class Writer:
        def __init__(self,path,**kwargs):self.path=path;self.finished=False;self.frames=0;writers.append(self)
        def write(self,array):self.frames+=1
        def finish(self):self.finished=True;self.path.write_bytes(b'encoded video');return dict(frames=self.frames)
        def abort(self):self.finished=True
    monkeypatch.setattr(video,'load_policy',lambda *args,**kwargs:Policy())
    checkpoint=tmp_path/'paired.pt';checkpoint.write_bytes(b'paired checkpoint')
    group=next(g for g in cases.groups('dev') if g['task']=='STAND' and g['terrain']['kind']=='flat')
    case=cases.case_from_group(group)
    ledger=tmp_path/'project'/'evaluation_costs.jsonl'
    costs=EvaluationCosts(ledger);prior=costs.reserve(5,dict(kind='evaluation'));costs.commit(prior)
    output=tmp_path/'play.mp4'
    result=video.play_case(checkpoint,output,case=case,device='cpu',code_sha256='f'*64,ledger_path=ledger,
        width=640,height=480,env_factory=Env,renderer_factory=Renderer,writer_factory=Writer)
    assert result['perception']==PAIR
    assert result['first_terminal_step']==1 and result['first_terminal_pre_reset']
    assert not result['result']['passed']
    assert result['play_charged_samples']==1 and result['costs']['charged_samples']==6
    assert instances[0].steps==1 and instances[0].closed
    assert writers[0].frames==77  # reset, first terminal, 3s of repeated terminal RGB
    trace=[json.loads(line) for line in output.with_suffix('.trace.jsonl').read_text().splitlines()]
    assert len(trace)==1 and trace[0]['perception_overlay']['prediction_control_step']==0
    assert result['overlay']['future_labels_in_policy'] is False
    with pytest.raises(FileExistsError):
        video.play_case(checkpoint,output,case=case,device='cpu',code_sha256='f'*64,ledger_path=ledger)


def test_play_cannot_create_a_separate_unaccounted_default_ledger(tmp_path):
    with pytest.raises(ValueError,match='shared project'):
        video.play_case(tmp_path/'checkpoint.pt',tmp_path/'play.mp4',code_sha256='f'*64,ledger_path=None)
