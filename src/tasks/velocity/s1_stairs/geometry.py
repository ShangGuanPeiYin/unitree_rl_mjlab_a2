"""Per-environment platform widths sharing the exact finite G collision layout.

The last tread and platform are one coplanar support union. Its inside seam is
never treated as an exposed edge, including the equal-width 0.8 m endpoint.
"""
import torch


def _width_like(width, points):
    width = torch.as_tensor(width, dtype=points.dtype, device=points.device)
    while width.ndim < points.ndim - 1:
        width = width.unsqueeze(-1)
    return width


def query_local(points, terrain, width):
    x, y = points.unbind(-1)
    if terrain.kind == 'flat':
        valid = (x >= -2) & (x <= 22) & (y.abs() <= 4)
        return torch.zeros_like(x), valid
    half = _width_like(width, points) / 2
    front = .2 * terrain.N if terrain.kind == 'stairs' else 0.
    high = front if terrain.kind == 'stairs' else terrain.H
    ground = (x >= (-2 if terrain.kind == 'stairs' else 0)) & (x <= front + 14) & (y.abs() <= 2)
    platform = (x >= front) & (x <= front + 14) & (y.abs() <= half)
    out = torch.where(platform, high, 0.)
    valid = ground | platform
    if terrain.kind == 'stairs':
        edges = torch.tensor([k * .2 for k in range(1, terrain.N + 1)], device=x.device, dtype=x.dtype)
        step = torch.searchsorted(edges, x.contiguous(), right=True).clamp(max=terrain.N - 1)
        stairs = (x >= 0) & (x <= front) & (y.abs() <= .4)
        out = torch.where(stairs, torch.maximum(out, edges[step]), out)
        valid |= stairs
    return out, valid


def corridor(points, terrain, width):
    x, y = points.unbind(-1)
    if terrain.kind == 'flat':
        return (x >= -2) & (x <= 22) & (y.abs() <= 4)
    half = _width_like(width, points) / 2
    if terrain.kind == 'platform':
        return (x >= 0) & (x <= 14) & (y.abs() <= half)
    front = .2 * terrain.N
    return (x >= -2) & (x <= front + 14) & torch.where(x < 0, y.abs() <= 2,
        torch.where(x < front, y.abs() <= .4, y.abs() <= half))


def _rectangle(points, x0, x1, half, inset):
    x, y = points.unbind(-1)
    return (x >= x0 + inset) & (x <= x1 - inset) & (y.abs() <= half - inset)


def _segment_distance2(x, y, x0, y0, x1, y1):
    # All segments are axis-aligned and endpoint-ordered.
    px = torch.maximum(torch.as_tensor(x0, device=x.device, dtype=x.dtype),
                       torch.minimum(x, torch.as_tensor(x1, device=x.device, dtype=x.dtype)))
    py = torch.maximum(torch.as_tensor(y0, device=y.device, dtype=y.dtype),
                       torch.minimum(y, torch.as_tensor(y1, device=y.device, dtype=y.dtype)))
    return (x - px).square() + (y - py).square()


def safe_top(points, height, terrain, width, inset=.042):
    x, y = points.unbind(-1)
    if terrain.kind == 'flat':
        return _rectangle(points, -2, 22, 4, inset) & (height.abs() < 1e-5)
    half = _width_like(width, points) / 2
    front = .2 * terrain.N if terrain.kind == 'stairs' else 0.
    high = front if terrain.kind == 'stairs' else terrain.H
    safe = _rectangle(points, -2 if terrain.kind == 'stairs' else 0, front + 14, 2, inset) & (height.abs() < 1e-5)
    if terrain.kind == 'platform':
        return safe | (_rectangle(points, 0, 14, half, inset) & ((height - high).abs() < 1e-5))
    # Intermediate stair tops are separate rectangles at different heights.
    k = torch.round(height / .2).long()
    stair_height = (height - k * .2).abs() < 1e-5
    safe |= ((k >= 1) & (k < terrain.N) & stair_height &
             _rectangle(points, (k - 1) * .2, k * .2, .4, inset))
    inside_union = (((x >= front - .2) & (x <= front) & (y.abs() <= .4)) |
                    ((x >= front) & (x <= front + 14) & (y.abs() <= half)))
    segments = [
        (front - .2, -.4, front - .2, .4),
        (front - .2, -.4, front, -.4),
        (front - .2, .4, front, .4),
        (front, -half, front + 14, -half),
        (front, half, front + 14, half),
        (front + 14, -half, front + 14, half),
    ]
    distance = torch.full_like(x, torch.inf)
    for segment in segments:
        distance = torch.minimum(distance, _segment_distance2(x, y, *segment))
    # At W=.8 these two zero-length segments do not exist in the boundary.
    for segment in ((front, -half, front, -.4), (front, .4, front, half)):
        d = _segment_distance2(x, y, *segment)
        distance = torch.minimum(distance, torch.where(half > .4, d, torch.inf))
    return safe | (((height - high).abs() < 1e-5) & inside_union & (distance >= inset ** 2 - 1e-9))


def update_box_width(model, env_ids, geom_ids, widths):
    """Update Warp box shape and both broad-phase bounds in the same reset."""
    model.geom_size[env_ids, geom_ids, 1] = widths / 2
    size = model.geom_size[env_ids, geom_ids]
    model.geom_rbound[env_ids, geom_ids] = size.norm(dim=-1)
    model.geom_aabb[env_ids, geom_ids, 1] = size
