import copy
import hashlib
import json

import pytest
import torch
from torch import nn

from src.tasks.velocity.multiskill import cases, teachers
from src.tasks.velocity.multiskill.teachers import (
    TeacherBank,PROTOCOL,TRUST_PROTOCOL,qualification_identity,_check_receipt,trust_teachers,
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


@pytest.fixture
def trusted_sources(tmp_path,monkeypatch):
    for name in ('S1','ETH'):
        path=tmp_path/(name+'.pt')
        data=(name+' immutable source').encode();path.write_bytes(data)
        monkeypatch.setattr(teachers.spec,name+'_PATH',path)
        monkeypatch.setattr(teachers.spec,name+'_SHA256',hashlib.sha256(data).hexdigest())
    return tmp_path/'teacher_qualification'


def test_user_trust_records_assumption_without_evaluating_or_changing_old_results(trusted_sources,monkeypatch):
    from src.tasks.velocity.multiskill import evaluation
    def unexpected(*args,**kwargs):
        raise AssertionError('user requested no teacher evaluation')
    monkeypatch.setattr(evaluation,'run_evaluation',unexpected)
    trusted_sources.mkdir()
    old=trusted_sources/'qualification.json';old.write_text('{"historical": true}')
    result=trust_teachers(trusted_sources,code_sha256='a'*64)
    assert result['protocol']==TRUST_PROTOCOL
    assert result['source']=='user_assertion' and result['evaluated'] is False
    assert result['evaluation_physical_samples']==0
    assert not {'passed','s1_passed','qualified_domains','domains','reports','results'}.intersection(result)
    expected={cases.qualification_domain(g) for g in cases.qualification_groups()}
    assert _check_receipt(result,result['binding'])==expected
    assert json.loads(old.read_text())==dict(historical=True)
    cached=trusted_sources/'trusted_teachers.json'
    before=cached.read_bytes();modified=cached.stat().st_mtime_ns
    assert trust_teachers(trusted_sources,code_sha256='a'*64)==result
    assert cached.read_bytes()==before and cached.stat().st_mtime_ns==modified
    with pytest.raises(ValueError,match='identity'):
        trust_teachers(trusted_sources,code_sha256='b'*64)
    teachers.spec.ETH_PATH.write_bytes(b'changed teacher')
    with pytest.raises(ValueError,match='ETH source identity'):
        trust_teachers(trusted_sources,code_sha256='a'*64)


def test_user_trust_rejects_fake_evidence_and_tampered_domains(trusted_sources):
    original=trust_teachers(trusted_sources,code_sha256='a'*64)
    altered=copy.deepcopy(original);altered['enabled_domains'].pop()
    with pytest.raises(ValueError,match='digest'):
        _check_receipt(altered)
    for updates in (dict(evaluated=True),dict(passed=True),dict(qualified_domains=[]),
                    dict(enabled_domains=original['enabled_domains'][:-1]),
                    dict(evaluation_physical_samples=20),dict(source='measured')):
        altered=copy.deepcopy(original);altered.update(updates)
        altered['receipt_sha256']=cases.digest({k:v for k,v in altered.items() if k!='receipt_sha256'})
        with pytest.raises(ValueError,match='user-trusted'):
            _check_receipt(altered)


def test_trusted_bank_preserves_teacher_label_scope(trusted_sources,monkeypatch):
    trusted=trust_teachers(trusted_sources,code_sha256='a'*64)
    monkeypatch.setattr(teachers,'load_stairs',lambda device:ConstantTeacher(1))
    monkeypatch.setattr(teachers,'BlindTeacher',lambda *args:ConstantTeacher(2))
    bank=TeacherBank(qualification=trusted,identity=trusted['binding'])
    samples=[
        dict(task='UP',terrain=cases.terrain('stairs',N=10),command=[.3,0.,0.]),
        dict(task='FLAT',terrain=cases.terrain(),command=[.3,0.,0.]),
        dict(task='STAND',terrain=cases.terrain(),command=[0.,0.,0.]),
        dict(task='STOP',terrain=cases.terrain(),command=[0.,0.,0.],pre_command=[.3,0.,0.],stop_mode='instant'),
        dict(task='DOWN',terrain=cases.terrain('stairs',N=10),command=[-.3,0.,0.]),
        dict(task='ROUGH',terrain=cases.terrain('rough'),command=[.3,0.,0.]),
        dict(task='CHAIN',terrain=cases.terrain('chain',N=10),command=[.3,0.,0.]),
        dict(task='FLAT',terrain=cases.terrain(),command=[0.,.2,0.]),
        dict(task='FLAT',terrain=cases.terrain(),command=[-.3,0.,0.]),
        dict(task='FLAT',terrain=cases.terrain(),command=[0.,0.,.5]),
    ]
    obs=dict(proprio=torch.zeros(len(samples),45),history=torch.randn(len(samples),5,45))
    obs['proprio'][:,6:9]=torch.tensor([s['command'] for s in samples])
    before={k:v.clone() for k,v in obs.items()}
    labels,domains=bank.label_batch(obs,samples)
    assert domains.tolist()==[1,2,2,2,0,0,0,0,0,0]
    assert labels[:,0].tolist()==[1,2,2,2,0,0,0,0,0,0]
    assert all(torch.equal(obs[k],v) for k,v in before.items())
