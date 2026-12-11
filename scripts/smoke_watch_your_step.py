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
from src.tasks.velocity.watch_your_step.environment import Environment
from src.tasks.velocity.watch_your_step.training import refit
from src.tasks.velocity.watch_your_step.learning import Learner
from src.tasks.velocity.watch_your_step.common.resources import resolve_gpu,execution_lease
out=ROOT/'logs/watch_your_step/smoke';out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
device='cuda:1'
with execution_lease(resolve_gpu(device)):
 p,t,report=initialize(ROOT/'weights/watch_your_step/full175.pt',device)
 f=Predictor().to(device).eval().requires_grad_(False)
 env=Environment(32,predictor=f,device=device,adaptation_cases=adaptation_manifest(ROOT/'weights/watch_your_step/source_evidence'),training=True)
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
  atomic_json(out/'result.json',dict(passed=True,num_envs=32,fpm=fit,adaptation=adaptation,ppo=ppo,
      checkpoint=str(path),source_sha256=report['source_sha256'],engineering_only=True))
  print('SMOKE_OK',path,flush=True)
 finally:env.close()
