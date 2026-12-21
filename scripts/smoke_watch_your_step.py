#!/usr/bin/env python3
"""32-world GPU integration test; results are engineering evidence, not skill acceptance."""
import os
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
if '--runtime-ready' not in sys.argv:
 from with_matched_cuda_driver import select_runtime
 env,_=select_runtime(os.environ)
 os.execve(sys.executable,[sys.executable,'-u',__file__,'--runtime-ready'],env)
from with_safe_cuda_capture import install_capture_guard
install_capture_guard()
import json
from pathlib import Path
import torch
from src.tasks.velocity.watch_your_step.runtime import ROOT,Ledger,save_checkpoint,load_checkpoint
from src.tasks.velocity.watch_your_step.conversion import initialize
from src.tasks.velocity.watch_your_step.perception import Predictor
from src.tasks.velocity.watch_your_step.curriculum import adaptation_manifest
from src.tasks.velocity.watch_your_step.environment import Environment,Domain
from src.tasks.velocity.watch_your_step.training import refit
from src.tasks.velocity.watch_your_step.learning import Learner
from src.tasks.velocity.watch_your_step.common.resources import resolve_gpu,execution_lease
out=ROOT/'logs/watch_your_step/smoke_v3';out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
device=os.environ.get('WYS_SMOKE_DEVICE','cuda:1')
with execution_lease(resolve_gpu(device)):
 p,t,report=initialize(ROOT/'weights/watch_your_step/full175.pt',device)
 f=Predictor().to(device).eval().requires_grad_(False)
 env=Environment(32,predictor=f,device=device,adaptation_cases=adaptation_manifest(ROOT/'weights/watch_your_step/source_evidence'),training=True,domain=Domain(push_interval=4))
 try:
  fit=refit(env,p,f,Ledger(out/'fpm.jsonl','fpm',100000),42,teacher=t,samples=256)
  print('FPM',json.dumps(fit),flush=True)
  learner=Learner(p,microbatch=16)
  ledger=Ledger(out/'learn.jsonl','smoke',100000)
  data=learner.collect(env,ledger,horizon=4,teacher=t,adaptation_round=1)
  adaptation=learner.update(data,f,1)
  print('ADAPT',adaptation,flush=True)
  data=learner.collect(env,ledger,horizon=4)
  ppo=learner.update(data,f)
  print('PPO',ppo,flush=True)
  state=dict(phase='ppo',round=1)
  path=save_checkpoint(out,p,f,learner,state,env)
  q,ff,saved=load_checkpoint(path,device)
  env.load_state_dict(saved['sampler'])
  obs=env.observe()
  torch.testing.assert_close(q(obs),p(obs),atol=0,rtol=0)
  assert torch.isfinite(q(obs)).all()
  from src.tasks.velocity.watch_your_step.common.checkpoint import atomic_json
 finally:env.close()
 from src.tasks.velocity.watch_your_step.curriculum import lesson_groups
 from src.tasks.velocity.watch_your_step.common import cases
 groups=lesson_groups(0)
 samples=[groups[i] for i in (0,3,5,10)]+[lesson_groups(4)[1]]
 fixed=[cases.case_from_group(samples[i%5],i,suite='train') for i in range(32)]
 env=Environment(32,predictor=f,device=device,fixed_cases=fixed,training=True)
 try:
  assert env.sim.model.body_mass.std(dim=0).max()>0
  assert env.sim.model.geom_friction[:,:,0].std(dim=0).max()>0
  for state in env.states:
   if state.task=='STOP':
    state.phase_steps=148  # Exercise the walk-to-braking transition in a short trace.
  with torch.no_grad():
   for _ in range(16):
    _,reward,done,info=env.step(p(env.observe()))
    assert torch.isfinite(reward).all()
  assert [s.phase for s in env.states[:5]]==['WALK','WALK','DECEL','STAND','CLIMB']
  print('MIXED_OK',[(s.task,s.phase,s.command[0]) for s in env.states[:5]],'done',done.sum().item())
 finally:env.close()
 # Short engineering traces exercise the real grader, caches and physical ledger.
 from src.tasks.velocity.watch_your_step.common.evaluation import run_evaluation
 from src.tasks.velocity.watch_your_step.runtime import fingerprint
 def factory(num_envs, device, seed, cases, auto_reset):
  worker=Environment(num_envs,predictor=ff,device=device,seed=seed,fixed_cases=cases)
  assert worker.domain is None
  return worker
 traces=[]
 for group in (groups[0],groups[3]):
  for i in range(16):
   case=cases.case_from_group(group,i)
   case['max_steps']=24
   case['case_sha256']=cases.digest({k:v for k,v in case.items() if k!='case_sha256'})
   traces.append(case)
 timings={}
 for batch in (16,32):
  result=run_evaluation(path,out/path.stem/str(batch),manifest=traces,policy=q,
     policy_identity='engineering',code_sha256=fingerprint(),device=device,
     batch_size=batch,env_factory=factory)
  assert result['denominator']==32 and not result['invalid_count']
  timings[batch]=result['elapsed_seconds']
  print('BENCH',batch,timings[batch],result['accounting'])
 print('SPEEDUP',timings[16]/timings[32])

 atomic_json(out/'result.json',dict(passed=True,num_envs=32,fpm=fit,adaptation=adaptation,ppo=ppo,
      checkpoint=str(path),source_sha256=report['source_sha256'],engineering_only=True,eval_seconds=timings))
 print('SMOKE_OK',path,flush=True)
