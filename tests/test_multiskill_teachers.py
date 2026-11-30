import copy

import pytest
import torch
from torch import nn

from src.tasks.velocity.multiskill import cases
from src.tasks.velocity.multiskill.teachers import (
    TeacherBank,PROTOCOL,qualification_identity,_check_receipt,
)


def receipt():
    domains={}
    for g in cases.qualification_groups():
        domain=cases.qualification_domain(g)
        domains.setdefault(domain,dict(passed=True,groups={}))['groups'][g['group_id']]=dict(
            passed=True,successes=20,denominator=20,invalid_count=0)
    result=dict(protocol=PROTOCOL,binding=qualification_identity('a'*64),domains=domains,
                qualified_domains=sorted(domains),s1_passed=True)
    result['receipt_sha256']=cases.digest(result)
    return result


def test_qualification_cannot_reuse_old_adapter_or_incomplete_groups():
    original=receipt()
    assert 'S1/up' in _check_receipt(original)
    wrong=copy.deepcopy(original)
    wrong['binding']['observation_contract']['free_route']='old-world-centerline'
    wrong['receipt_sha256']=cases.digest({k:v for k,v in wrong.items() if k!='receipt_sha256'})
    with pytest.raises(ValueError,match='identity'):_check_receipt(wrong)
    wrong=copy.deepcopy(original)
    wrong['domains']['S1/up']['groups'].pop(next(iter(wrong['domains']['S1/up']['groups'])))
    wrong['receipt_sha256']=cases.digest({k:v for k,v in wrong.items() if k!='receipt_sha256'})
    with pytest.raises(ValueError,match='incomplete'):_check_receipt(wrong)


class ConstantTeacher(nn.Module):
    def __init__(self,value):
        super().__init__();self.value=value
    def forward(self,obs):
        return torch.full((len(obs['proprio']),12),float(self.value),device=obs['proprio'].device)


def test_labels_are_domain_guarded_and_do_not_modify_actual_history():
    # Test the gating protocol with unmistakable targets, independently of
    # heavyweight checkpoint availability or any claimed teacher capability.
    bank=TeacherBank.__new__(TeacherBank);nn.Module.__init__(bank)
    bank.s1=ConstantTeacher(1);bank.eth=ConstantTeacher(2)
    bank.qualified=set(receipt()['qualified_domains'])
    samples=[
        dict(task='UP',terrain=cases.terrain('stairs',N=10),command=[.3,0.,0.]),
        dict(task='FLAT',terrain=cases.terrain(),command=[.3,0.,0.]),
        dict(task='FLAT',terrain=cases.terrain(),command=[-.3,0.,0.]),
        dict(task='FLAT',terrain=cases.terrain(),command=[0.,.2,0.]),
        dict(task='ROUGH',terrain=cases.terrain('rough'),command=[.3,0.,0.]),
        dict(task='CHAIN',terrain=cases.terrain('chain',N=10),command=[.3,0.,0.]),
        dict(task='STOP',terrain=cases.terrain(),command=[0.,0.,0.],pre_command=[-.3,0.,0.],stop_mode='instant'),
        dict(task='STOP',terrain=cases.terrain(),command=[0.,0.,0.],pre_command=[.3,0.,0.],stop_mode='instant'),
        dict(task='STAND',terrain=cases.terrain(),command=[0.,0.,0.]),
    ]
    obs=dict(proprio=torch.zeros(len(samples),45),history=torch.randn(len(samples),5,45))
    obs['proprio'][:,6:9]=torch.tensor([s['command'] for s in samples])
    before={k:v.clone() for k,v in obs.items()}
    labels,domains=bank.label_batch(obs,samples)
    assert domains.tolist()==[1,2,0,0,0,0,0,2,2]
    assert labels[:,0].tolist()==[1,2,0,0,0,0,0,2,2]
    assert all(torch.equal(obs[k],v) for k,v in before.items())
    bank.qualified=set()
    targets,domains=bank.label_batch(obs,samples)
    assert not domains.any() and not targets.any()
