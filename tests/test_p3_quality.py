import torch
import pytest
from src.tasks.velocity.p3.quality import DescentQuality, qualified, through_tread


def test_steps_are_per_foot_and_strict_thresholds_apply():
    args = dict(completed=torch.ones(4, dtype=torch.bool), levels=torch.full((4,), 10),
                frames=torch.full((4,), 100), steps=torch.tensor([[5]*4, [7]*4, [0, 10, 10, 10], [9]*4]),
                under=torch.full((4,), .20), speed=torch.full((4,), .40), command=torch.full((4,), .3),
                slip=torch.full((4,), .12), penetration=torch.tensor([False, False, False, True]))
    assert qualified(**args).tolist() == [True, True, False, False]
    assert qualified(**args, final=True).tolist() == [False, True, False, False]
    for key, bad in [('under', .31), ('speed', .46), ('slip', .181), ('frames', 0), ('completed', False)]:
        assert not qualified(**dict(args, **{key: torch.full_like(args[key], bad)})).any()


@pytest.mark.parametrize('field,limit', [('roll', 3), ('pitch', 3), ('clearance', 3),
                                          ('speed', 10), ('support', 11)])
def test_continuous_unsafe_and_asynchronous_reset(field, limit):
    q = DescentQuality(2, 'cpu')
    z = torch.zeros(2)
    valid = torch.ones(2, dtype=torch.bool)
    args = dict(down=valid, flight=valid, roll=z, pitch=z, clearance=z+.4, speed=z+.3, vz=z,
                support=torch.ones(2, 4, dtype=torch.bool), slip_speed=torch.zeros(2, 4),
                penetration=valid)
    args[field] = torch.full_like(args[field], 0 if field in ('support', 'clearance') else 1.2)
    for _ in range(limit-1):
        assert not q.step(**args).any()
    q.reset([0])
    assert q.penetrated.tolist() == [False, True]
    assert q.step(**args).tolist() == [False, True]
    assert q.metrics()['frames'].tolist() == [1, limit]


def test_center_below_underside_not_sphere_compression():
    feet = torch.tensor([[[.1, 0., .185]], [[.1, 0., .205]], [[.1, .5, .185]]])
    assert through_tread(feet, torch.tensor([5]*3), .2).tolist() == [True, False, False]
