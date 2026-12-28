import torch

from scripts.ablate_stairs import Route, intervene, surface
from src.tasks.velocity.v09.map import HeightMap


def test_interventions():
    route = Route(-1, 20, .15)
    cache = HeightMap(5, 'cpu', lambda p, ids: surface(p, route))
    cache.grid[..., 0] = ((torch.arange(40)+.5)*.05-1)[:, None]
    pos = torch.tensor([[3.51, 0., 3.10]]).repeat(5, 1)
    cache.reset(pos, torch.zeros(5), torch.zeros(5, dtype=torch.long))
    original = cache.map.clone()
    result = intervene(cache.map, pos, cache.sample_points_world, route)
    torch.testing.assert_close(cache.map, original)
    torch.testing.assert_close(result[:, 1:], original[:, 1:])
    invalid = ~original[:, 1].bool()
    torch.testing.assert_close(result[:, 0][invalid], original[:, 0][invalid])
    torch.testing.assert_close(result[0], original[0])
    torch.testing.assert_close(result[[1, 4], :, 20:], original[[1, 4], :, 20:])
    torch.testing.assert_close(result[2, :, :20], original[2, :, :20])
    h = result[:, 0, :, 15]*1.5+3.10
    for v in [h[1, :20], h[2, 20:], h[3]]:
        torch.testing.assert_close(v, torch.full_like(v, 2.7))
    torch.testing.assert_close(h[4, :20]-2.7, (h[0, :20]-2.7)/3)
    assert h[0].max()-h[0].min() > .8
