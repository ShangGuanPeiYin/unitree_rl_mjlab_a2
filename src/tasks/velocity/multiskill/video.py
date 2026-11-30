"""Causal R4 replay with paired perception, first terminal, and shared cost.

Predictions are captured before the action. Actual feet and confirmed
touchdowns are post-action display evidence and never enter the policy.
"""
from pathlib import Path
import copy
import json
import math

import numpy as np
import torch

from src.tasks.velocity.v10.checkpoint import atomic_json, sha256
from . import cases
from .evaluation import EvaluationCosts, EpisodeMetrics, frame_rows, load_policy

FOOT_NAMES=('FL','FR','RL','RR')
FUTURE_COLOR=(244,90,210)
SUPPORT_COLOR=(80,170,255)
ACTUAL_COLOR=(70,240,150)
TOUCHDOWN_COLOR=(255,188,65)


def _json(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def _numpy(value):
    if hasattr(value,'detach'):value=value.detach().cpu().numpy()
    return np.asarray(value).copy()


def _rotate(points,yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return np.asarray(points)@np.array([[c,s],[-s,c]])


def _world_surface(frame,world_xy):
    """Display source-map height only; never raycast new observations."""
    xy=_rotate(np.asarray(world_xy)-frame['position'][:2],-float(frame['yaw']))
    x=np.rint((xy[:,0]+1.175)/.05).astype(int)
    y=np.rint((xy[:,1]+.725)/.05).astype(int)
    inside=(x>=0)&(x<48)&(y>=0)&(y<30)
    result=np.full(len(x),np.nan)
    for i in np.flatnonzero(inside):
        if frame['sample_step']>=0 and frame['valid'][x[i],y[i]]:
            result[i]=frame['height'][x[i],y[i]]
    return result


def prediction_overlay(obs,snapshot,perception,control_step):
    """Detach action-time predictions without any post-action/label inputs."""
    base=_numpy(snapshot['base_position'])[0];yaw=float(_numpy(snapshot['yaw'])[0])
    if base.shape!=(3,) or not np.isfinite(base).all() or not math.isfinite(yaw):
        raise ValueError('invalid replay reference pose')
    result=dict(prediction_control_step=int(control_step),actual_control_step=int(control_step),
        base_position=base,yaw=yaw,foot_order=list(FOOT_NAMES),arm=perception['arm'],
        alpha=float(perception['alpha']),version=int(perception['version']),
        predictor='fpm' if perception['arm']=='fpm' and int(perception['version'])>0 else 'heuristic',
        local_actor_active=perception['arm'] in ('heuristic','fpm') and float(perception['alpha'])>0,
        actual_feet_world=np.empty((0,3)),touchdowns=[])
    frame={key:_numpy(value)[0] for key,value in snapshot['map_frame'].items()}
    result['map_sample_step']=int(frame['sample_step'])
    result['map_age_seconds']=None if frame['sample_step']<0 else .02*(int(control_step)-int(frame['sample_step']))
    for name,size in (('future',7),('support',5)):
        xy=_numpy(obs[name+'_xy'])[0];patch=_numpy(obs[name+'_patches'])[0]
        if xy.shape!=(4,2) or patch.shape!=(4,3,size,size) or not np.isfinite(xy).all():
            raise ValueError('invalid replay patch contract')
        half=size*.05/2
        offsets=np.array([[-half,-half],[half,-half],[half,half],[-half,half]])
        world=_rotate(xy,yaw)+base[:2];height=_world_surface(frame,world)
        result[name+'_xy']=xy;result[name+'_world_xy']=world
        result[name+'_surface_height']=[None if not np.isfinite(z) else float(z) for z in height]
        result[name+'_patch_corners_xy']=xy[:,None,:]+offsets
        result[name+'_patch_corners_world_xy']=_rotate(xy[:,None,:]+offsets,yaw)+base[:2]
        result[name+'_valid_fraction']=patch[:,1].mean(axis=(1,2))
    score=_numpy(obs['event_score'])[0]
    if score.shape!=(4,) or not np.isfinite(score).all():raise ValueError('invalid replay event scores')
    result['event_score']=score
    return result


def observed_overlay(prediction,feet_world,events,control_step):
    """Attach observed evidence to a detached record; never modify policy obs."""
    result=copy.deepcopy(prediction);feet=_numpy(feet_world)
    if feet.shape!=(4,3) or not np.isfinite(feet).all():raise ValueError('invalid measured foot positions')
    result['actual_feet_world']=feet;result['actual_control_step']=int(control_step)
    if events:
        packed={k:_numpy(v) for k,v in events.items()}
        for i,world in enumerate(packed['world']):
            if int(world)!=0:continue
            first,confirmed=int(packed['first_step'][i]),int(packed['confirmed_step'][i])
            if first>confirmed or confirmed>int(control_step)*4:
                raise ValueError('touchdown record is not observed by this display frame')
            result['touchdowns'].append(dict(foot=int(packed['foot'][i]),position=packed['position'][i],
                first_physics_step=first,confirmed_physics_step=confirmed,episode_id=int(packed['episode_id'][i])))
    return result


def draw_overlay(rgb,record,*,case,checkpoint_sha,phase,terminal):
    """Always-visible top view avoids camera occlusion and projection guesses."""
    from PIL import Image,ImageDraw
    image=Image.fromarray(rgb).convert('RGB');draw=ImageDraw.Draw(image);width,height=image.size
    draw.rectangle((0,0,width,67),fill=(12,15,19))
    draw.text((8,5),f"A2 R4 G | {case['task']} | {phase} | t={record['actual_control_step']*.02:.2f}s | terminal={terminal}",fill='white')
    draw.text((8,24),f"actor={record['arm']} alpha={record['alpha']:.2f} | {record['predictor']} v{record['version']} | checkpoint={checkpoint_sha[:12]}",fill='white')
    draw.text((8,43),f"prediction before action: {record['prediction_control_step']*.02:.2f}s | measured feet after action | case={case['case_sha256'][:12]}",fill='white')
    left,top,side=width-310,82,292
    draw.rectangle((left-5,top-5,left+side+5,min(height-5,top+side+105)),fill=(12,15,19))
    span=1.5
    def pixel(xy):return (left+side/2-float(xy[1])*side/(2*span),top+side/2-float(xy[0])*side/(2*span))
    center=pixel([0,0]);draw.line((center[0],top,center[0],top+side),fill=(55,60,70))
    draw.line((left,center[1],left+side,center[1]),fill=(55,60,70))
    draw.text((left+4,top+4),'ACTION-TIME YAW FRAME (+x up)',fill='white')
    draw.ellipse((center[0]-4,center[1]-4,center[0]+4,center[1]+4),fill='white')
    def visible(xy):return np.isfinite(xy).all() and np.abs(xy).max()<=span
    for name,color in (('support',SUPPORT_COLOR),('future',FUTURE_COLOR)):
        for i,xy in enumerate(record[name+'_xy']):
            if visible(xy):
                corners=[pixel(np.clip(p,-span,span)) for p in record[name+'_patch_corners_xy'][i]]
                draw.line(corners+[corners[0]],fill=color,width=2)
                p=pixel(xy);draw.ellipse((p[0]-3,p[1]-3,p[0]+3,p[1]+3),fill=color)
                if name=='future':draw.text((p[0]+4,p[1]-8),f'{FOOT_NAMES[i]} {record["event_score"][i]:.2f}',fill=color)
    actual=_rotate(record['actual_feet_world'][:,:2]-record['base_position'][:2],-record['yaw'])
    for xy in actual:
        if visible(xy):
            p=pixel(xy);draw.ellipse((p[0]-4,p[1]-4,p[0]+4,p[1]+4),outline=ACTUAL_COLOR,width=2)
    for event in record['touchdowns']:
        xy=_rotate(np.asarray(event['position'])[:2]-record['base_position'][:2],-record['yaw'])
        if visible(xy):
            p=pixel(xy);draw.rectangle((p[0]-4,p[1]-4,p[0]+4,p[1]+4),outline=TOUCHDOWN_COLOR,width=2)
    for i,(label,color) in enumerate([('future 7x7 / 0.35m',FUTURE_COLOR),('support 5x5 / 0.25m',SUPPORT_COLOR),
                                    ('measured feet',ACTUAL_COLOR),('confirmed touchdown',TOUCHDOWN_COLOR)]):
        draw.text((left+4,top+side+5+i*16),label,fill=color)
    if not record['local_actor_active']:
        draw.text((8,height-25),'Local overlay is diagnostic; actor uses the full/bridge map.',fill='white')
    return np.asarray(image).copy()


def append_scene_markers(scene,record):
    """Decorative world markers only; never modify physics/contact geometry."""
    import mujoco
    points=[]
    for xy,z in zip(record['future_world_xy'],record['future_surface_height']):
        if z is not None:points.append(([*xy,z+.025],.024,FUTURE_COLOR))
    points += [(p,.018,ACTUAL_COLOR) for p in record['actual_feet_world']]
    points += [(np.asarray(e['position'])+[0.,0.,.015],.022,TOUCHDOWN_COLOR) for e in record['touchdowns']]
    count=0
    for point,radius,color in points:
        if scene.ngeom>=scene.maxgeom:break
        geom=scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_SPHERE,np.array([radius,0.,0.]),
            np.asarray(point,dtype=float),np.eye(3).flatten(),np.array([*np.asarray(color)/255.,.9]))
        geom.category=mujoco.mjtCatBit.mjCAT_DECOR;scene.ngeom+=1;count+=1
    return count


class _ReplayRenderer:
    def __init__(self,env,width,height):
        import mujoco
        self.env=env;self.model=env.model_for_render(0);self.data=mujoco.MjData(self.model)
        self.model.vis.global_.offwidth=max(width,self.model.vis.global_.offwidth)
        self.model.vis.global_.offheight=max(height,self.model.vis.global_.offheight)
        self.renderer=mujoco.Renderer(self.model,width=width,height=height)
        self.camera=mujoco.MjvCamera();self.camera.type=mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance,self.camera.azimuth,self.camera.elevation=3.,45.,-25.
    def render(self,step,record):
        import mujoco
        self.data.qpos[:]=_numpy(self.env.sim.data.qpos[0]);self.data.qvel[:]=_numpy(self.env.sim.data.qvel[0])
        self.data.time=step*.02;mujoco.mj_forward(self.model,self.data)
        self.camera.lookat[:]=_numpy(self.env.robot.data.root_link_pos_w[0])
        self.renderer.update_scene(self.data,camera=self.camera)
        markers=append_scene_markers(self.renderer.scene,record)
        return self.renderer.render(),markers
    def save_model(self,path):
        import mujoco
        mujoco.mj_saveModel(self.model,str(path))
    def close(self):self.renderer.close()


def play_case(checkpoint,output_path,*,case=None,device='cuda:1',seed=42,code_sha256,
              ledger_path,width=1280,height=720,env_factory=None,renderer_factory=None,writer_factory=None):
    """One frozen case; rendering and the final 3s hold cost no physics."""
    if not ledger_path:raise ValueError('play requires the shared project evaluation ledger')
    if not isinstance(code_sha256,str) or len(code_sha256)!=64:raise ValueError('full code fingerprint required')
    if width<640 or height<480 or width%2 or height%2:raise ValueError('video requires even dimensions >=640x480')
    path=Path(output_path)
    artifacts=[path]+[path.with_suffix(s) for s in ('.trace.jsonl','.poses.npz','.model.mjb','.json','.error.json','.ffmpeg.log')]
    if any(p.exists() for p in artifacts):raise FileExistsError('replay artifact already exists: '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    if case is None:
        group=next(g for g in cases.groups('dev',stage='C',level=3) if g['task']=='DOWN' and g['terrain']['N']==10)
        case=cases.case_from_group(group,0,suite='dev',seed=seed)
    case=copy.deepcopy(case)
    if case.get('case_sha256')!=cases.digest({k:v for k,v in case.items() if k!='case_sha256'}):
        raise ValueError('replay case fingerprint mismatch')
    policy=load_policy(checkpoint,device);pair=policy.perception_state()
    metadata={k:pair[k] for k in ('architecture','arm','alpha','version','fpm_hash','contract')}
    sha=sha256(checkpoint);ledger=EvaluationCosts(ledger_path);before=ledger.report()
    if env_factory is None:
        from .env import MultiskillEnv
        env_factory=MultiskillEnv
    if writer_factory is None:
        from src.tasks.velocity.v09.video import FFmpegWriter
        writer_factory=FFmpegWriter
    renderer_factory=renderer_factory or _ReplayRenderer
    metrics=EpisodeMetrics(case);env=renderer=writer=None;poses=[];velocities=[];audit=[];step=0
    play_charged=play_executed=0
    try:
        env=env_factory(num_envs=1,seed=seed,device=device,cases=[case],auto_reset=False,perception=pair['arm'])
        env.configure_perception(pair);renderer=renderer_factory(env,width,height)
        writer=writer_factory(path,width=width,height=height,fps=25)
        def feet():return env.robot.data.site_pos_w[0,env.foot_ids]
        def capture(step,record,phase,terminal):
            rgb,markers=renderer.render(step,record)
            array=draw_overlay(rgb,record,case=case,checkpoint_sha=sha,phase=phase,terminal=terminal)
            writer.write(array)
            audit.append(dict(step=step,terminal=bool(terminal),simulation_time=step*.02,
                prediction_control_step=record['prediction_control_step'],world_markers=markers))
            return array
        initial=prediction_overlay(env.observe(),env.shadow_snapshot(),pair,0)
        initial=observed_overlay(initial,feet(),None,0)
        last=capture(0,initial,'RESET',False);ended=False
        with path.with_suffix('.trace.jsonl').open('x') as trace:
            for step in range(1,int(case['max_steps'])+1):
                obs=env.observe();prediction=prediction_overlay(obs,env.shadow_snapshot(),pair,step-1)
                with torch.no_grad():action=policy(obs)
                if action.shape!=(1,12) or not torch.isfinite(action).all():raise ValueError('invalid replay action')
                uid=ledger.reserve(1,dict(kind='play',case=case['case_sha256'],step=step,checkpoint_sha256=sha))
                play_charged+=1
                _,_,done,info=env.step(action);ledger.commit(uid);play_executed+=1
                row=frame_rows(info['frame'],1)[0];row['action']=_numpy(action[0]);metrics.update(row)
                overlay=observed_overlay(prediction,feet(),info.get('touchdown_events'),step)
                row['perception_overlay']=overlay
                trace.write(json.dumps(row,default=_json,allow_nan=False)+'\n');trace.flush()
                poses.append(_numpy(env.sim.data.qpos[0]));velocities.append(_numpy(env.sim.data.qvel[0]))
                ended=bool(done[0])
                if step%2==0 or ended:last=capture(step,overlay,row['phase'],ended)
                if ended:break
        if not ended:raise RuntimeError('case bound reached without a terminal frame')
        result=metrics.finish(completed=not bool(row.get('failure',False) or row.get('timeout',False)))
        for _ in range(75):writer.write(last)
        verification=writer.finish();np.savez_compressed(path.with_suffix('.poses.npz'),qpos=poses,qvel=velocities)
        renderer.save_model(path.with_suffix('.model.mjb'));after=ledger.report()
        report=dict(protocol='a2-multiskill-r4-replay-v1',checkpoint_sha256=sha,perception=metadata,
            code_sha256=code_sha256,case=case,result=result,video_path=str(path.resolve()),video_sha256=sha256(path),
            first_terminal_step=step,first_terminal_pre_reset=True,frame_audit=audit,
            overlay=dict(prediction_timing='before_action',actual_timing='after_action',foot_order=FOOT_NAMES,
                         future_patch_m=.35,support_patch_m=.25,future_labels_in_policy=False),
            geometry_path=str(path.with_suffix('.model.mjb')),cost_ledger=str(Path(ledger_path).resolve()),
            costs=after,play_charged_samples=play_charged,play_executed_samples=play_executed,
            project_charged_delta=after['charged_samples']-before['charged_samples'],verification=verification)
        atomic_json(path.with_suffix('.json'),report);return report
    except BaseException as error:
        atomic_json(path.with_suffix('.error.json'),dict(error=repr(error),step=step,checkpoint_sha256=sha,
            perception=metadata,case_sha256=case['case_sha256'],costs=ledger.report(),
            play_charged_samples=play_charged,play_executed_samples=play_executed))
        raise
    finally:
        if writer is not None and not writer.finished:writer.abort()
        if renderer is not None:renderer.close()
        if env is not None:env.close()
