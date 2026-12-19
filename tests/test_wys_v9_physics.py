"""Independent checks of gravel spawn geometry, load filtering and attitude."""
import math

import mujoco
import numpy as np
import pytest
import torch

from src.tasks.velocity.watch_your_step.common import geometry
from src.tasks.velocity.watch_your_step.common.contacts import reduce_contacts
from src.tasks.velocity.watch_your_step.common.contact_filter import ContactFilter
from src.tasks.velocity.watch_your_step.common.physical_utils import GravelPlane


def test_sphere_lift_includes_slope_and_neighbouring_vertex():
    grid = geometry.GroundHeights([geometry.Terrain(), geometry.Terrain('slope', slope_deg=10.)], 'cpu')
    feet = torch.zeros(2, 4, 3)
    feet[:, :, 2] = .032
    feet[1, 0, 2] = .03
    lift = grid.sphere_lift(feet, torch.tensor([0, 1]), .032, margin=0.)
    torch.testing.assert_close(lift, torch.tensor([0., .032/math.cos(math.radians(10.))-.03]))
    # The nearest foot has its centre 1 cm to the side of a sharp vertex.
    grid.heights[0, 160, 160] = .08
    feet[0, :, 0] = .01
    expected = .08 + math.sqrt(.032**2-.01**2) - .032
    assert grid.sphere_lift(feet[:1], torch.tensor([0]), .032, margin=0.).item() == pytest.approx(expected, abs=1e-6)
    with pytest.raises(ValueError):
        grid.sphere_lift(feet, torch.tensor([0,1]), .06)


def test_gravel_spawn_against_real_mujoco_collisions():
    terrain = geometry.Terrain('rough', gravel=True, terrain_seed=239, amplitude=.08)
    grid = geometry.GroundHeights([terrain], 'cpu')
    field = geometry.heightfield(terrain).heights
    assert field.shape == (321, 321)
    model = mujoco.MjModel.from_xml_string('''
        <mujoco>
          <asset><hfield name="ground" nrow="321" ncol="321" size="16 16 .08 .1"/></asset>
          <worldbody>
            <geom type="hfield" hfield="ground"/>
            <body><freejoint/><geom type="sphere" size=".032"/></body>
          </worldbody>
        </mujoco>''')
    model.hfield_data[:] = (field / .08).ravel()
    data = mujoco.MjData(model)
    # Multiple independent four-foot configurations near grid lines,
    # diagonal ridges and steep facets, all with positive foot centre z.
    rng = torch.Generator().manual_seed(42)
    centers = torch.rand(64, 4, 3, generator=rng)
    centers[..., :2] -= .5
    centers[..., 2] = .04 + .04*centers[..., 2]
    lift = grid.sphere_lift(centers, torch.zeros(64, dtype=torch.long), .032)
    def overlaps(positions):
        count = 0
        for point in positions.reshape(-1, 3):
            data.qpos[:3] = point.numpy()
            mujoco.mj_fwdPosition(model, data)
            count += any(c.dist < -1e-6 for c in data.contact)
        return count
    assert overlaps(centers) > 0
    corrected = centers.clone()
    corrected[..., 2] += lift[:, None]
    assert overlaps(corrected) == 0
    assert torch.isfinite(lift).all() and lift.min() >= 0.


def test_gravel_load_is_bounded_and_does_not_change_stair_support():
    # One foot with several contact orientations and both geom orderings.
    # Cases 0,1 gravel, 2 ordinary rough, 3,4 box, 5 vertical gravel,
    # 6 negative load, 7 weak load, 8 outside safe inset.
    surfaces = [1,1,2,3,3,1,1,1,1]
    geom = torch.tensor([[s,0] for s in surfaces])
    geom[1] = torch.tensor([0,1])
    n = len(surfaces)
    angles = torch.deg2rad(torch.tensor([45.,45.,45.,45.,0.,90.,0.,0.,0.]))
    normal = torch.stack([angles.sin(),torch.zeros(n),angles.cos()], -1)
    normal[1] *= -1
    force = torch.zeros_like(normal)
    force[:,2] = torch.tensor([15.,-15.,15.,15.,15.,15.,-15.,4.,15.])
    result = reduce_contacts(geom, torch.arange(n), torch.zeros_like(force), normal, force,
        torch.tensor([0,-1,-1,-1]), torch.full((4,),-1), torch.tensor([-1,0,0,0]),
        torch.zeros(4), torch.tensor([False,True,True,False]), torch.zeros(4,dtype=torch.long),
        torch.zeros(4), torch.zeros(n,dtype=torch.long), 1,
        geom_gravel=torch.tensor([False,True,False,False]))
    assert result['upward'][:,0].tolist() == [15.,15.,0.,0.,15.,0.,0.,4.,15.]
    filt = ContactFilter(n, 'cpu')
    inside = torch.ones(n,4,dtype=torch.bool)
    inside[-1] = False
    args = result['foot_force'], result['upward'], inside
    assert not filt.update(*args)['safe_support'].any()
    support = filt.update(*args)
    assert support['safe_support'][:,0].tolist() == [True,True,False,False,True,False,False,False,False]
    assert support['contact_raw'][5,0]
    filt.reset([0])
    assert not filt.update(*args)['safe_support'][0,0]


def test_gravel_plane_tracks_loaded_feet_and_resets_independently():
    estimator = GravelPlane(2, 'cpu')
    points = torch.tensor([[[.25,.15,.05], [.25,-.15,.05], [-.25,.15,0.], [-.25,-.15,0.]]]*2)
    support = torch.ones(2,4,dtype=torch.bool)
    support[0,0] = False
    points[0,0,2] = .8
    for _ in range(50):
        normal = estimator.update(points, support)
    expected = torch.tensor([[-.1,0.,1.]]*2)/math.sqrt(1.01)
    torch.testing.assert_close(normal, expected, atol=2e-6, rtol=0)
    support[:, :2] = False
    points[:,:,2] = 0.
    torch.testing.assert_close(estimator.update(points, support), normal)
    estimator.reset([1])
    output = estimator.update(points, support)
    torch.testing.assert_close(output[0], normal[0])
    torch.testing.assert_close(output[1], torch.tensor([0.,0.,1.]))
