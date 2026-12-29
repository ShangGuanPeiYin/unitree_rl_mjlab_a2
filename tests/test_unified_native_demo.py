"""Native CPU demonstrations are complete, labelled, and distinct from audits."""
import numpy as np
import pytest
import torch

from src.tasks.stairs.audit import Route
from src.tasks.unified.distill import AscentTeacher, unpack
from src.tasks.unified.model import TEACHER_PATH, TEACHER_SHA, load_teachers
from src.tasks.unified.native_demo import STARTS, collect, save, stable
from src.tasks.velocity.v10.spec import BLIND_PATH


def test_reject_penetration_or_local_collapse():
    trace = np.zeros((2, 21))
    trace[0, [0, 9, 12, 15, 18]] = -3
    trace[1, [0, 9, 12, 15, 18]] = 7
    trace[0, 2] = .4
    trace[1, 2] = 4.4
    trace[0, 11::3] = .032
    trace[1, 11::3] = 4.032
    route = Route(1, 20, .2, .25)
    assert stable(trace, route)
    trace[1, 2] = 4.09
    assert not stable(trace, route)
    trace[1, 2], trace[1, 11] = 4.4, 3.97
    assert not stable(trace, route)


def test_no_empty_or_bad_seed(tmp_path):
    with pytest.raises(RuntimeError, match='no complete'):
        save(tmp_path, 'up15', 'B41_floor', [])
    with pytest.raises(ValueError, match='invalid packed'):
        save(tmp_path, 'up15', 'B41_floor', [torch.full((1, 3882), torch.nan)])
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not all(f.is_file() for f in (*TEACHER_PATH.values(), BLIND_PATH)),
                    reason='requires local teachers')
def test_native_ascent_teacher_labels(tmp_path):
    teacher = AscentTeacher(load_teachers('cpu'), 'B41_floor')
    collect(tmp_path, 'up20', 'B41_floor', teacher, STARTS[:1])
    trace = np.load(tmp_path / 'up20_0.npy')
    assert trace[0, 0] == -3 and trace[-1, 0] >= 7 and trace[-1, 2] > 4.25
    assert np.abs(trace[:, 10::3]).max() < .4
    data = torch.load(tmp_path / 'up20.pt', weights_only=True)
    assert data['success'] and data['teacher_sha'] == TEACHER_SHA
    assert data['physics_hz'] == 500 and data['action_clip'] is None
    assert data['lengths'] == [len(trace)-1]
    (p, h, m), actions = unpack(data['rows'])
    assert actions.abs().max() > 3
    assert (p[:, 6] == .25).all() and not p[:, 7:9].any()
    assert torch.equal(h[:, -1], p) and torch.equal(h[1:, :-1], h[:-1, 1:])
    assert torch.equal(p[1:, 33:45], actions[:-1]) and not p[0, 33:45].any()
    # Student retains true invalid pixels even though B41 sees the side floor.
    assert not m[0, 1, :, 0].any() and (m[0, 2, :, 0] == 1).all()
    torch.testing.assert_close(m[:6, 2, 20, 15], torch.tensor([0., .04, .08, .12, .16, 0.]))
