"""Synthetic signals verify the scoring contract, not policy performance."""
import numpy as np
import pytest
import torch

from src.tasks.stairs.audit import Route, evaluate
from src.tasks.stairs.env import scene_case, surface
from src.tasks.velocity.v10.geometry import terrain_from_case, query_local, primitives


def walk(route):
    x = np.arange(-3.01, route.length+3.015, .005)[::route.direction]
    a = np.zeros((len(x), 31))
    a[:, 0] = x
    a[:, 2] = .4+np.clip(x+.1, 0, route.length)*route.rise/.2
    a[:, 6] = route.direction*.25
    a[:, 8] = np.gradient(a[:, 2]) * 50
    for j, offset in enumerate([.25, .35, -.35, -.25]):
        phase = (x+offset)/.2
        k = np.floor(phase)
        u = phase-k
        swing = u > .6
        t = ((u-.6)/.4).clip(0, 1)
        a[:, 9+3*j] = (k+.5+t)*.2
        a[:, 10+3*j] = .15*(-1)**j
        a[:, 11+3*j] = .032 + route.rise*np.clip(k+1, 0, route.levels)
        start = np.clip(k+1, 0, route.levels)*route.rise
        stop = np.clip(k+2, 0, route.levels)*route.rise
        a[:, 11+3*j] = .032 + start + (stop-start)*np.clip((t-.15)/.35,0,1) + .09*np.sin(np.pi*t)
        a[:, 21+j] = np.where(swing, 0., 140.)
    return a


@pytest.mark.parametrize('n', [5, 10, 15, 20])
@pytest.mark.parametrize('s', [-1, 1])
def test_route(s, n):
    r = Route(s, n)
    report = evaluate(r, walk(r))
    assert report['passed'], report
    t = terrain_from_case(scene_case(r))
    assert len(primitives(t)) == n+2
    points = torch.rand(4096, 2, generator=torch.Generator().manual_seed(42))*torch.tensor([16., 1.]) - torch.tensor([6., .5])
    for measured, expected in zip(surface(points, r), query_local(points, t)):
        torch.testing.assert_close(measured, expected)


@pytest.mark.parametrize('reason', ['slide', 'nonfoot', 'drop', 'support_loss', 'short_exit',
                                    'edge', 'stall', 'missing_transfer', 'impact', 'exit_gait'])
def test_failures(reason):
    r = Route()
    a = walk(r)
    if reason == 'slide':
        a[:, 10] += np.arange(len(a)) % 10 * .01
    elif reason == 'nonfoot':
        a[700, 25] = 100
    elif reason == 'drop':
        a[700:, 2] -= .25
    elif reason == 'support_loss':
        a[700:715, 21:25] = 0
    elif reason == 'short_exit':
        a = a[:-450]
    elif reason == 'edge':
        a[700, 10] = .41
    elif reason == 'stall':
        a[200:300, 6] = 0
    elif reason == 'missing_transfer':
        a[550:850, 21:23] = 0
    elif reason == 'impact':
        a[700, 26] = 2000
    elif reason == 'exit_gait':
        a[-1, 6] = 0
    result = evaluate(r, a)
    if reason in {'slide', 'nonfoot', 'support_loss'}:
        assert result['passed'] and reason in result['diagnostics'], result
    else:
        assert reason in result['failures']


@pytest.mark.parametrize('rise', [.15, .20])
@pytest.mark.parametrize('direction', [-1, 1])
def test_descent_only_diagnostics(rise, direction):
    r = Route(direction, 20, rise)
    a = walk(r)
    a[0, 25] = 30
    a[:9, 21:25] = 0
    a[:, 10] += np.arange(len(a)) % 10 * .01
    # Retain unloaded periods, but never drop below 5 N on the stairs.
    stair = (a[:, 0] >= 0) & (a[:, 0] <= r.length)
    a[stair, 21:25] = np.maximum(a[stair, 21:25], 5.)
    result = evaluate(r, a)
    events = {'nonfoot', 'support_loss', 'slide', 'passive_transfer'}
    assert result['passed'] == (direction < 0), result
    assert events <= set(result['diagnostics' if direction < 0 else 'failures'])


def test_drag_with_brief_unloading():
    r = Route()
    a = walk(r)
    for j, offset in enumerate([.25, .25, -.25, -.25]):
        x = a[:, 0]+offset
        a[:, 9+3*j] = x
        a[:, 11+3*j] = .032 + .2*np.clip(np.floor(x/.2)+1, 0, Route.levels)
        a[:, 21+j] = 100
        a[j::6, 21+j] = 0
    assert {'slide', 'passive_transfer'} <= set(evaluate(r, a)['diagnostics'])


def test_physical_failure_veto():
    a = walk(Route())
    a[-1, 30] = 1
    assert 'physical_failure' in evaluate(Route(), a)['failures']


def test_exit_drag_cannot_hide_in_route_average():
    r = Route()
    a = walk(r)
    idx = a[:, 0] < -.9
    for j, offset in enumerate([.25, .35, -.35, -.25]):
        a[idx, 9+3*j] = a[idx, 0]+offset
        a[idx, 11+3*j] = .032
        a[idx, 21+j] = 100
        a[j::4, 21+j][idx[j::4]] = 0
        a[np.flatnonzero(idx)[:2], 21+j] = 0
    assert 'slide' in evaluate(r, a)['diagnostics']


def test_corrections():
    from src.tasks.stairs.env import steering
    v, omega = steering(torch.tensor([-.3, 0., .3]), torch.tensor([.4, 0., -.4]))
    torch.testing.assert_close(v, torch.tensor([.1, 0., -.1]))
    torch.testing.assert_close(omega, torch.tensor([-.15, 0., .15]))


def test_no_phantom_foot_clearance():
    a = walk(Route())
    a[:, 11] = .032 + .2*np.clip(np.floor((a[:, 9]+1e-7)/.2)+1, 0, Route.levels)
    assert 'passive_transfer' in evaluate(Route(), a)['diagnostics']


def test_independent_regrade(tmp_path):
    import json
    from dataclasses import asdict
    from scripts.evaluate_stairs import regrade
    r = Route()
    a = walk(r)
    a[:, 25] = 100
    b = a.copy()
    b[0, 26] = 1800
    np.savez(tmp_path/'traces.npz', frames=np.stack([a,b],1), lengths=[len(a), len(b)])
    (tmp_path/'results.json').write_text(json.dumps(dict(
        summary=dict(count=2, passed=2, route=asdict(r)))))
    assert [x['passed'] for x in regrade(tmp_path)] == [True, False]


def test_busy_gpu_not_selected(monkeypatch):
    from scripts import train_stairs

    def reply(args, **kwargs):
        if args[1].startswith('--query-compute-apps'):
            return 'GPU-A\n'
        return 'GPU-A, 100, 24576, 0\nGPU-B, 100, 24576, 0\nGPU-C, 9000, 24576, 0\n'

    monkeypatch.setattr(train_stairs.subprocess, 'check_output', reply)
    assert train_stairs.candidates() == ['GPU-B']


def test_original_foot_priority_on_solid_stairs():
    import mujoco
    from src.tasks.velocity.v10.env import _generator
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name='terrain')
    routes = [terrain_from_case(scene_case(Route(levels=20)))]
    cfg = _generator(routes, np.zeros((1, 3)), 42)
    cfg.sub_terrains['v07_atlas'].function(0., spec, np.random.default_rng(42))
    model = spec.compile()
    expected = {'v10_0_approach_ground', 'v10_0_platform'} | {
        f'v10_0_tread_{k}' for k in range(1, 21)}
    assert {model.geom(i).name for i in range(model.ngeom)} == expected
    assert (model.geom_priority == 0).all()
    np.testing.assert_allclose(model.geom_solref, np.tile([.02, 1.], (len(expected), 1)))
    np.testing.assert_allclose(model.geom_solimp, np.tile([.90, .95, .001, .5, 2.], (len(expected), 1)))
