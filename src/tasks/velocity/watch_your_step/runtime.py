"""Atomic, version-bound checkpoints and independent physical sample budgets."""
import hashlib
import json
import os
from pathlib import Path
import random
import uuid
import numpy as np
import torch
from .common.checkpoint import BudgetLedger, atomic_json, sha256
from .model import ARCHITECTURE, Policy
from .perception import Predictor

ROOT=Path(__file__).resolve().parents[4]


def fingerprint():
    digest=hashlib.sha256()
    paths=list((ROOT/'src').rglob('*.py')) + list((ROOT/'scripts').glob('*watch_your_step*'))
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


SESSION_CODE = fingerprint()


class Ledger:
    def __init__(self,path,category,limit):
        self.ledger=BudgetLedger(path)
        self.category=category
        self.limit=limit
        self.ledger.reconcile_uncertain()

    def reserve(self,n,details):
        uid=uuid.uuid4().hex
        self.ledger.reserve(uid,self.category,n,limit=self.limit,kind='learning',details=details)
        return uid

    def commit(self,uid):
        self.ledger.mark_executed(uid)

    def report(self):
        return self.ledger.report()


def random_state(device):
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if str(device).startswith('cuda') else None)


def restore_random(state,device):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:torch.cuda.set_rng_state(state['cuda'],device)


def save_checkpoint(output, policy, predictor, learner, state, env=None):
    if fingerprint()!=SESSION_CODE:
        raise RuntimeError('source changed during the process; refusing mislabeled checkpoint')
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    path=output/f"{state['phase']}_{state['round']:06d}_fpm{int(predictor.version):04d}_{uuid.uuid4().hex[:12]}.pt"
    payload=dict(architecture=ARCHITECTURE,code=SESSION_CODE,policy=policy.state_dict(),
                 fpm=predictor.state_dict(),optimizer=learner.optimizer.state_dict(),
                 learner_rng=learner.rng.get_state(),updates=learner.updates,state=state,
                 rng=random_state(learner.device),sampler=env.state_dict() if env else None)
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        torch.save(payload,stream);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)
    atomic_json(output/'latest.json',dict(path=path.name,sha256=sha256(path),state=state))
    return path


def load_checkpoint(path,device,check_code=True):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if saved.get('architecture')!=ARCHITECTURE:
        raise ValueError('expected a Watch Your Step checkpoint')
    if check_code and saved['code']!=fingerprint():
        raise ValueError('checkpoint source fingerprint differs')
    policy=Policy().to(device)
    policy.load_state_dict(saved['policy'],strict=True)
    predictor=Predictor().to(device).eval().requires_grad_(False)
    predictor.load_state_dict(saved['fpm'],strict=True)
    if int(predictor.version)<1:
        raise ValueError('checkpoint has no trained FPM')
    return policy,predictor,saved
