"""Promoted S1 stair weights in every caller, S2 student and ETH unchanged."""
import hashlib
import torch
import pytest
from src.tasks.velocity.v10 import spec
from src.tasks.velocity.v10.model import V10ActorCritic
from src.tasks.velocity.v10.teachers import DualTeacher,teacher_identity


def test_actual_s1_teacher_preserves_s2_student():
    torch.set_num_threads(1)
    student=V10ActorCritic.from_stairs(device='cpu')
    before={k:v.clone() for k,v in student.state_dict().items()}
    teacher=DualTeacher(student)
    s1=torch.load(spec.STAIRS_PATH,map_location='cpu',weights_only=False)['model']
    s2=torch.load(spec.INITIAL_PATH,map_location='cpu',weights_only=False)['model']
    assert all(torch.equal(v,s1[k]) for k,v in teacher.stairs.state_dict().items())
    assert all(torch.equal(v,s2[k]) and torch.equal(v,before[k]) for k,v in student.state_dict().items())
    assert not any(p.requires_grad for p in teacher.parameters())
    expected='96ba85a5885dbadf407f5d16af56b0b162e688f9c322bd984eae2d2d784098e6'
    assert teacher_identity()['stairs']==expected
    assert hashlib.sha256(spec.STAIRS_PATH.read_bytes()).hexdigest()==expected
    assert spec.INITIAL_SHA256=='b3f31d1e7197654984a513ec6d9c38030a92852a09061aa748c9615670684831'
    assert teacher_identity()['blind']=='8ee1ee1d3513e57c4348eb3b23977d21f380701fd17ac08c073f8a311a4d6722'
    assert not teacher.training and not teacher.stairs.training and not teacher.blind.training


def test_wrong_teacher_bytes_rejected(tmp_path,monkeypatch):
    path=tmp_path/'wrong.pt';path.write_bytes(b'not S1')
    monkeypatch.setattr(spec,'STAIRS_PATH',path)
    with pytest.raises(ValueError,match='stairs teacher identity mismatch'):
        DualTeacher(torch.nn.Linear(1,1))
