"""Frozen teachers enabled by measured qualifications or explicit user trust.

No legacy V10 admission file is consulted.  Labels are auxiliary targets on
the learner's actual observations and never control a PPO sampling lane.
"""
from __future__ import annotations

import copy
from collections import defaultdict
import json
from pathlib import Path

import torch
from torch import nn

from . import cases, spec
from .evaluation import PROTOCOL as GRADER_PROTOCOL
from ..v10.teachers import BlindTeacher, blind_adapter_configuration
from ..v10.checkpoint import atomic_json, sha256

PROTOCOL = 'a2-multiskill-r4-teacher-qualification-v1'
TRUST_PROTOCOL = 'a2-multiskill-r4-user-trusted-teachers-v1'
OBSERVATION_CONTRACT = dict(proprio=45,history=[5,45],heightmap=[3,40,30],route_error=3,
    free_route='neutral_0_0_1',platform_route='external_fixed_reference_odometry',
    map='clean_legacy_crop_48x30_x8_to48_native_encoding',chain_labels='disabled',
    private_eth_command='v10-positive-forward-yaw-adapter',
    zero_scope='isolated_static_start_or_qualified_positive_straight_stop_only')


def qualification_identity(code_sha256, seed=42):
    if not isinstance(code_sha256,str) or len(code_sha256)!=64:
        raise ValueError('qualification requires full code fingerprint')
    manifest=cases.build_manifest('qualification',seed=seed)
    return dict(protocol=PROTOCOL,code_sha256=code_sha256,seed=int(seed),
                s1_sha256=spec.S1_SHA256,eth_sha256=spec.ETH_SHA256,
                manifest_sha256=cases.digest(manifest),grader_protocol=GRADER_PROTOCOL,
                observation_contract=copy.deepcopy(OBSERVATION_CONTRACT),
                adapter=blind_adapter_configuration(),geometry_contract='r4-rise-run-scene-contact-heightfield-v1')


def load_stairs(device='cpu'):
    from ..v10.model import V10ActorCritic
    if sha256(spec.S1_PATH)!=spec.S1_SHA256:raise ValueError('S1 source identity mismatch')
    state=torch.load(spec.S1_PATH,map_location='cpu',weights_only=False)['model']
    model=V10ActorCritic();model.load_state_dict(state,strict=True)
    return model.to(device).eval().requires_grad_(False)


def _check_receipt(receipt,identity=None):
    if not isinstance(receipt,dict) or receipt.get('protocol') not in (PROTOCOL,TRUST_PROTOCOL):
        raise ValueError('no current multiskill qualification receipt')
    binding=receipt.get('binding')
    if not isinstance(binding,dict) or binding.get('protocol')!=PROTOCOL:
        raise ValueError('invalid qualification binding')
    expected=qualification_identity(binding.get('code_sha256'),binding.get('seed',42))
    if binding!=expected or identity is not None and binding!=identity:
        raise ValueError('qualification identity/configuration mismatch')
    payload={k:v for k,v in receipt.items() if k!='receipt_sha256'}
    if receipt.get('receipt_sha256')!=cases.digest(payload):
        raise ValueError('qualification receipt digest mismatch')
    expected_groups=defaultdict(set)
    for group in cases.qualification_groups():
        expected_groups[cases.qualification_domain(group)].add(group['group_id'])
    if receipt['protocol']==TRUST_PROTOCOL:
        allowed={'protocol','source','evaluated','binding','enabled_domains',
                 'evaluation_physical_samples','receipt_sha256'}
        if (set(receipt)!=allowed or receipt.get('source')!='user_assertion'
            or receipt.get('evaluated') is not False or receipt.get('evaluation_physical_samples')!=0
            or receipt.get('enabled_domains')!=sorted(expected_groups)):
            raise ValueError('invalid user-trusted teacher receipt; it cannot claim evaluation evidence')
        return set(receipt['enabled_domains'])
    domains=receipt.get('domains',{})
    if set(domains)!=set(expected_groups):raise ValueError('missing qualification domains')
    actual=sorted(key for key,row in domains.items() if row.get('passed',False))
    if sorted(receipt.get('qualified_domains',[]))!=actual:
        raise ValueError('qualified domain list differs from evidence')
    for key,row in domains.items():
        if set(row.get('groups',{}))!=expected_groups[key] or row.get('passed')!=all(
                g.get('passed',False) and g.get('denominator')==20 and not g.get('invalid_count',0)
                for g in row['groups'].values()):
            raise ValueError(f'incomplete qualification evidence: {key}')
    if receipt.get('s1_passed')!=domains['S1/up']['passed']:
        raise ValueError('S1 qualification status differs from evidence')
    return set(actual)


def trust_teachers(output,*,code_sha256,seed=42):
    """Enable existing teacher domains at the user's request without sampling.

    The receipt records an explicit assumption, never synthetic qualification
    scores. Existing measured and partial evaluation artifacts are preserved.
    """
    for name,path,expected in (('S1',spec.S1_PATH,spec.S1_SHA256),
                               ('ETH',spec.ETH_PATH,spec.ETH_SHA256)):
        if not Path(path).is_file() or sha256(path)!=expected:
            raise ValueError(f'{name} source identity mismatch')
    binding=qualification_identity(code_sha256,seed)
    output=Path(output)
    path=output/'trusted_teachers.json'
    if path.exists():
        receipt=json.loads(path.read_text())
        if receipt.get('protocol')!=TRUST_PROTOCOL:
            raise ValueError('trusted teacher cache has a different source')
        _check_receipt(receipt,binding)
        return receipt
    receipt=dict(protocol=TRUST_PROTOCOL,source='user_assertion',evaluated=False,
                 binding=binding,enabled_domains=sorted({cases.qualification_domain(group)
                     for group in cases.qualification_groups()}),evaluation_physical_samples=0)
    receipt['receipt_sha256']=cases.digest(receipt)
    _check_receipt(receipt,binding)
    atomic_json(path,receipt)
    return receipt


class TeacherBank(nn.Module):
    """Same-snapshot labels, with 0=none, 1=S1, 2=ETH domain codes."""
    def __init__(self,s1=None,qualification=None,device='cpu',identity=None):
        super().__init__()
        self.s1=load_stairs('cpu') if s1 is None else copy.deepcopy(s1).cpu()
        if s1 is not None:
            if sha256(spec.S1_PATH)!=spec.S1_SHA256:raise ValueError('S1 file identity mismatch')
            source=torch.load(spec.S1_PATH,map_location='cpu',weights_only=False)['model']
            current=self.s1.state_dict()
            if any(key not in current or not torch.equal(value,current[key])
                   for key,value in source.items() if key.startswith('actor.') or key=='std'):
                raise ValueError('supplied frozen S1 actor is not the approved source')
        self.eth=BlindTeacher(spec.ETH_PATH,spec.ETH_SHA256)
        self.qualified=set() if qualification is None else _check_receipt(qualification,identity)
        self.binding=None if qualification is None else copy.deepcopy(qualification['binding'])
        self.eval().requires_grad_(False);self.to(device)

    @torch.no_grad()
    def label_batch(self,obs,case_rows):
        n=len(case_rows);device=obs['proprio'].device
        if obs['proprio'].shape!=(n,45):raise ValueError('teacher snapshot/case batch mismatch')
        if not torch.isfinite(obs['proprio']).all():raise ValueError('nonfinite teacher snapshot')
        commands=obs['proprio'][:,6:9].detach().cpu().tolist()
        domain=torch.zeros(n,dtype=torch.long,device=device)
        for i,(case,c) in enumerate(zip(case_rows,commands)):
            task=case['task'];kind=case['terrain']['kind']
            if task=='CHAIN':continue
            if task=='UP':
                if ('S1/up' in self.qualified and c[0]>0 and abs(c[1])+abs(c[2])<=1e-7
                    and abs(case['terrain']['rise']-.2)<1e-8):domain[i]=1
                continue
            if kind not in ('flat','platform') or task not in ('FLAT','STOP','STAND'):continue
            straight=c[0]>0 and abs(c[1])+abs(c[2])<=1e-7
            zero=max(abs(v) for v in c)<=1e-7
            key=cases.qualification_domain(case)
            if key not in self.qualified:continue
            if task=='FLAT' and straight:domain[i]=2
            elif task=='STAND' and zero:domain[i]=2
            elif task=='STOP':
                pre=case.get('pre_command',case.get('fixed_pre_command',case['command']))
                positive_origin=pre[0]>0 and abs(pre[1])+abs(pre[2])<=1e-7
                if positive_origin and (straight or zero):domain[i]=2
        targets=torch.zeros(n,12,device=device,dtype=obs['proprio'].dtype)
        for code,teacher in ((1,self.s1),(2,self.eth)):
            ids=(domain==code).nonzero().flatten()
            if ids.numel():targets[ids]=teacher({k:v.index_select(0,ids) for k,v in obs.items()})
        if not torch.isfinite(targets).all():raise FloatingPointError('nonfinite teacher labels')
        return targets,domain

    batch_labels=label_batch


def qualify_teachers(output,*,device='cuda:1',code_sha256,seed=42,batch_size=20,
                     ledger_path=None,env_factory=None,progress=None):
    """Evaluate current adapters and all mandatory groups before enabling BC."""
    from .evaluation import run_evaluation
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    binding=qualification_identity(code_sha256,seed)
    receipt_path=output/'qualification.json'
    if receipt_path.exists():
        receipt=json.loads(receipt_path.read_text());_check_receipt(receipt,binding)
        return receipt
    binding_path=output/'binding.json'
    if binding_path.exists():
        if json.loads(binding_path.read_text())!=binding:raise ValueError('teacher qualification binding changed')
    elif any(output.iterdir()):raise ValueError('unidentified teacher qualification directory')
    else:atomic_json(binding_path,binding)
    manifest=cases.build_manifest('qualification',seed=seed)
    grouped=defaultdict(list)
    reports={}
    for kind,path,model in (('S1',spec.S1_PATH,load_stairs(device)),
                            ('ETH',spec.ETH_PATH,BlindTeacher(spec.ETH_PATH,spec.ETH_SHA256).to(device))):
        selected=[c for c in manifest if (c['task']=='UP')==(kind=='S1')]
        report=run_evaluation(path,output/kind.lower(),suite='qualification',device=device,
            code_sha256=code_sha256,manifest=selected,batch_size=batch_size,policy=model,
            policy_identity=dict(kind=kind,binding=binding),ledger_path=ledger_path or output/'evaluation_costs.jsonl',
            env_factory=env_factory,progress=progress,seed=seed)
        reports[kind]=report
        for g in cases.qualification_groups():
            if (g['task']=='UP')!=(kind=='S1'):continue
            grouped[cases.qualification_domain(g)].append((g['group_id'],report['summaries'][g['group_id']]))
        del model
    domains={key:dict(passed=all(s['passed'] and not s['invalid_count'] for _,s in rows),
                      groups=dict(rows)) for key,rows in grouped.items()}
    receipt=dict(protocol=PROTOCOL,binding=binding,domains=domains,
                 qualified_domains=sorted(k for k,v in domains.items() if v['passed']),
                 s1_passed=domains['S1/up']['passed'],reports={k:dict(
                    passed=r['passed'],manifest_sha256=r['manifest_sha256'],checkpoint_sha256=r['checkpoint_sha256'])
                    for k,r in reports.items()})
    receipt['receipt_sha256']=cases.digest(receipt)
    _check_receipt(receipt,binding)
    atomic_json(receipt_path,receipt)
    return receipt


QualifiedTeachers=TeacherBank
