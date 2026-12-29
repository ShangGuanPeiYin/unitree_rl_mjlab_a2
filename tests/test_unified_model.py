"""A route-free single actor can be trained and shipped without its teachers."""
import inspect

import pytest
import torch

from src.tasks.unified.model import Student, TEACHER_PATH, load_teachers
from src.tasks.velocity.v10.model import V10ActorCritic
from src.tasks.velocity.v10.spec import BLIND_PATH


def inputs(n=4):
    proprio = torch.randn(n, 45)
    history = torch.randn(n, 5, 45)
    heightmap = torch.rand(n, 3, 40, 30)
    heightmap[:, 1].round_()
    heightmap[:, 0].mul_(heightmap[:, 1])
    heightmap[:, 2].masked_fill_(heightmap[:, 1] == 0, 1.)
    return proprio, history, heightmap


@pytest.fixture
def teacher():
    model = V10ActorCritic().eval().requires_grad_(False)
    # The empty legacy constructor initializes both fusions to zero.
    for layer in (model.actor.fusion, model.actor.route_fusion):
        layer.weight.normal_(std=.02)
        layer.bias.normal_(std=.02)
    return model


def test_shared_grid_and_folded_neutral_route(teacher):
    student = Student.from_teacher(teacher)
    assert tuple(inspect.signature(student.forward).parameters) == ('proprio', 'history', 'heightmap')
    assert not any('route' in name for name in student.state_dict())
    p, h, m = inputs()
    observed = []
    handle = student.map_encoder.register_forward_pre_hook(lambda _, args: observed.append(args[0]))
    y = student(p, h, m)
    handle.remove()
    native = torch.cat((m[:, :, 4:], m[:, :, -1:].repeat(1, 1, 4, 1)), 2)
    torch.testing.assert_close(observed[0], native, rtol=0, atol=0)
    expected = teacher(dict(proprio=p, history=h, heightmap=native,
                            route_error=torch.tensor([[0., 0., 1.]]).repeat(len(p), 1)))
    torch.testing.assert_close(y, expected, rtol=1e-5, atol=1e-6)


def test_reject_aliasing_shapes():
    actor = Student()
    p, h, m = inputs()
    for bad in ((p[:1], h, m), (p, h.flatten(1), m), (p, h, m[:, :, :-1])):
        with pytest.raises(ValueError, match='matched'):
            actor(*bad)


def test_backpropagation_and_restore(teacher):
    student = Student.from_teacher(teacher)
    saved = {name: t.clone() for name, t in teacher.actor.state_dict().items()}
    opt = torch.optim.Adam(student.parameters(), lr=1e-4)
    x = inputs()
    student(*x).square().mean().backward()
    for layer in (student.align, student.map_encoder[0], student.history_encoder[1][0],
                  student.fusion, student.mlp[-1]):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().max() > 0
    assert student.align.weight.grad[:, 0, 0].abs().max() > 0
    opt.step()
    p, h, m = x
    # Training can use the extra 20 cm of rear view, including the last row.
    grad = torch.autograd.grad(student(p, h, m.requires_grad_()).sum(), m)[0]
    assert grad[:, :, 0].abs().max() > 0
    assert all(torch.equal(saved[k], v) for k, v in teacher.actor.state_dict().items())
    clone = Student()
    clone.load_state_dict(student.state_dict(), strict=True)
    torch.testing.assert_close(clone(*x), student(*x))


def test_standalone_trace(teacher, tmp_path):
    student = Student.from_teacher(teacher).eval()
    path = tmp_path / 'student.pt'
    torch.jit.trace(student, inputs(1)).save(str(path))
    standalone = torch.jit.load(str(path))
    assert not any('teacher' in k or 'critic' in k or 'route' in k for k in standalone.state_dict())
    for n in (1, 5):
        x = inputs(n)
        y = standalone(*x)
        assert y.shape == (n, 12) and torch.isfinite(y).all()
        torch.testing.assert_close(y, student(*x))


def test_reject_changed_teacher_before_deserialization(tmp_path, monkeypatch):
    fake = tmp_path / 'fake.pt'
    fake.write_bytes(b'wrong teacher')
    monkeypatch.setitem(TEACHER_PATH, 'omni', fake)
    with pytest.raises(ValueError, match='omni teacher SHA256 mismatch'):
        load_teachers('cpu')


@pytest.mark.skipif(not all(f.is_file() for f in (*TEACHER_PATH.values(), BLIND_PATH)),
                    reason='requires local frozen checkpoints')
def test_real_omni_labels_and_frozen_candidates():
    models = load_teachers('cpu')
    assert set(models) == {'omni', 'B41', 'R500'}
    assert all(not model.training and not any(p.requires_grad for p in model.parameters())
               for model in models.values())
    omni = models['omni']
    with pytest.raises(ValueError, match='single P2'):
        Student.from_teacher(omni)
    p, h, m = inputs(2)
    p[:, 6:9] = torch.tensor([[.25, 0., 0.], [-.25, 0., 0.]])
    obs = dict(proprio=p, history=h, heightmap=m,
               route_error=torch.tensor([[0., 0., 1.]]).repeat(2, 1))
    y = omni(obs)
    torch.testing.assert_close(y[0], models['B41'](obs)[0])
    assert not torch.allclose(y[1], omni.actor(obs)[1])
    for key in ('B41', 'R500'):
        student = Student.from_teacher(models[key])
        assert torch.isfinite(student(p, h, m)).all()
