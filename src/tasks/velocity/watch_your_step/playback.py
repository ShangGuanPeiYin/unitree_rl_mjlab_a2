"""Render the actual FPM queries and export the local-only deployment pair."""
import json
from pathlib import Path
import numpy as np
import torch
from .common.checkpoint import atomic_json, sha256
from .common.video import FFmpegWriter
from .common.evaluation import EvaluationCosts
from .curriculum import manifest
from .environment import Environment
from .model import ARCHITECTURE
from .perception import rotate


def play(args,policy,predictor):
    import mujoco
    from PIL import Image,ImageDraw
    case=manifest(args.level)[args.case_index]
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    path=out/f'case_{args.case_index:04d}.mp4'
    if path.exists():raise FileExistsError(path)
    env=Environment(1,predictor=predictor,device=args.device,fixed_cases=[case],training=False)
    model=env.model_for_render(0)
    model.vis.global_.offwidth=max(model.vis.global_.offwidth,960)
    model.vis.global_.offheight=max(model.vis.global_.offheight,540)
    renderer=mujoco.Renderer(model,width=960,height=540)
    data=mujoco.MjData(model)
    camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance=3.;camera.azimuth=110.;camera.elevation=-26.
    writer=FFmpegWriter(path,width=1360,height=540,fps=25)
    ledger=EvaluationCosts(out/'evaluation_costs.jsonl',limit=50_000_000)
    try:
        with torch.no_grad():
            for step in range(case['max_steps']):
                obs=env.observe()
                if step%2==0:
                    data.qpos[:]=env.sim.data.qpos[0].cpu().numpy()
                    data.qvel[:]=env.sim.data.qvel[0].cpu().numpy()
                    mujoco.mj_forward(model,data)
                    camera.lookat[:]=env.robot.data.root_link_pos_w[0].cpu().numpy()
                    renderer.update_scene(data,camera=camera)
                    cells=env.latest_scan['cells'][0].cpu().numpy()
                    valid=env.latest_scan['valid'][0].cpu().numpy()
                    heights=env.map_cache.map[0,0].flatten().cpu().numpy()
                    xy=env.map_cache.sample_points_world[0].reshape(-1,2).cpu().numpy()
                    base=float(env.map_cache.sample_position[0,2])
                    colors=np.array([[.95,.3,.3,1],[.3,.85,.3,1],[.3,.55,1.,1],[1.,.75,.15,1]],dtype=np.float32)
                    scene=renderer.scene
                    for foot,indices in enumerate(cells):
                        for index in indices[valid[foot]]:
                            if abs(heights[index])>=.99999:continue
                            if scene.ngeom>=scene.maxgeom:raise RuntimeError('render marker capacity')
                            pos=np.array([*xy[index],base+heights[index]*1.5+.015])
                            mujoco.mjv_initGeom(scene.geoms[scene.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,
                                np.array([.014,.014,.014]),pos,np.eye(3).ravel(),colors[foot])
                            scene.ngeom+=1
                    panel=Image.new('RGB',(1360,540),(25,28,35))
                    panel.paste(Image.fromarray(renderer.render()),(0,0))
                    draw=ImageDraw.Draw(panel)
                    draw.text((980,12),'Actual actor input / FPM four feet',fill='white')
                    scan=obs['foothold_scan'][0].reshape(4,51).cpu().numpy()
                    for foot,name in enumerate(('FL','FR','RL','RR')):
                        x=980+(foot%2)*185;y=55+(foot//2)*230
                        tile=((scan[foot,2:].reshape(7,7)[::-1,::-1]+1)*127.5).clip(0,255).astype('uint8')
                        panel.paste(Image.fromarray(tile).convert('RGB').resize((168,168),Image.Resampling.NEAREST),(x,y))
                        draw.text((x,y+176),f'{name}  XY {scan[foot,0]:.2f}, {scan[foot,1]:.2f}',fill='white')
                    draw.text((12,12),f'{step*.02:.2f}s  {env.states[0].phase}  FPM {int(predictor.version)}',fill='white')
                    writer.write(np.asarray(panel))
                uid=ledger.reserve(1,dict(kind='play',step=step))
                _,_,done,_=env.step(policy(obs));ledger.commit(uid)
                if bool(done[0]):break
        writer.finish()
        atomic_json(path.with_suffix('.json'),dict(checkpoint_sha256=sha256(args.checkpoint),
                    fpm_version=int(predictor.version),case=case,result=env.terminal_records.get(0)))
    finally:
        if not writer.finished:writer.abort()
        renderer.close();env.close()


def export(args,policy,predictor):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    example=dict(proprio=torch.zeros(1,45,device=args.device),history=torch.zeros(1,5,45,device=args.device),
                 route_error=torch.tensor([[0.,0.,1.]],device=args.device),
                 foothold_scan=torch.zeros(1,204,device=args.device))
    actor=torch.jit.trace(policy.actor.eval(),(example,),strict=False)
    fpm=torch.jit.trace(predictor.eval(),torch.zeros(1,36,device=args.device))
    actor.save(str(out/'actor.pt'));fpm.save(str(out/'fpm.pt'))
    atomic_json(out/'deployment.json',dict(architecture=ARCHITECTURE,checkpoint_sha256=sha256(args.checkpoint),
                fpm_version=int(predictor.version),feet=['FL','FR','RL','RR'],patch_size=7,
                resolution=.05,map_shape=[40,30],map_origin=[-.8,-.75],height_reference=.4,
                actor_sha256=sha256(out/'actor.pt'),fpm_sha256=sha256(out/'fpm.pt')))
