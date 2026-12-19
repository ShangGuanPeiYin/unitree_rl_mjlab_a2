"""Collision geometry and three deliberately distinct queries.

Heightfields use MuJoCo's actual lower-left/upper-right triangulation.  No
bilinear interpolation, infinite planes, or task-specific invisible support is
introduced.  Platform widths are per-world reset parameters.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import math

import numpy as np
import torch

SAFE_INSET = .042
HF_RESOLUTION = .1


@dataclass(frozen=True)
class Terrain:
    kind: str = 'flat'
    N: int = 0
    rise: float = .2
    run: float = .2
    width: float = .8
    height: float = 0.
    amplitude: float = 0.
    slope_deg: float = 0.
    terrain_seed: int = 0

    gravel: bool = False
    gravel_density: float = .28
    landing_length: float = 0.

    first_steps: int = 0
    through: bool = False
    extended_ground: bool = False

    @property
    def split(self):
        return self.first_steps or self.N//2

    @property
    def exit_x(self):
        return 2*self.front + 14.

    def folded_x(self, x):
        return torch.minimum(x, self.exit_x-x) if self.through else x

    def __post_init__(self):
        if not 0. < self.gravel_density <= 1.:
            raise ValueError('invalid gravel density')
        if self.first_steps and not (self.landing_length and 0 < self.first_steps < self.N):
            raise ValueError('invalid intermediate landing index')
        if self.kind not in ('flat', 'rough', 'slope', 'stairs', 'platform', 'chain'):
            raise ValueError(f'unknown terrain kind {self.kind!r}')
        if self.landing_length and (self.kind != 'stairs' or self.N < 2 or self.landing_length <= 0):
            raise ValueError('intermediate landing requires two stair flights')
        if self.N < 0 or self.run <= 0 or self.rise <= 0:
            raise ValueError('invalid stair dimensions')
        if not .8 <= self.width <= 4.:
            raise ValueError('platform width outside [0.8,4]')
        if not 0 <= self.amplitude <= .08000001 or abs(self.slope_deg) > 10.000001:
            raise ValueError('terrain exceeds the approved roughness envelope')
        if self.kind in ('stairs', 'chain') and self.N < 1:
            raise ValueError('stairs need at least one tread')

    @property
    def front(self):
        return self.N * self.run + self.landing_length if self.kind in ('stairs', 'chain') else 0.

    @property
    def top(self):
        return self.N * self.rise if self.kind in ('stairs', 'chain') else self.height

    @property
    def bounds(self):
        if self.kind in ('flat', 'rough', 'slope'):
            return (-16., 16., -16., 16.)
        return (-14. if self.kind == 'chain' or self.landing_length or self.extended_ground else -2. if self.kind == 'stairs' else 0.,
                self.exit_x + 14. if self.through else self.front + 14., -2., 2.)


def terrain_from_case(case, *, canonical_width=False):
    row = dict(case.get('terrain', {}))
    if not row:
        task = case['task']
        row = dict(kind='stairs' if task in ('UP', 'DOWN', 'S_ROUTE') else
                   'chain' if task == 'CHAIN' else 'flat',
                   N=int(case.get('stairs', case.get('N', 0))),
                   width=float(case.get('width', .8)))
    # The public schema accepts exactly these names; unknown manifest metadata
    # must not silently change the physical terrain.
    row = {k: row[k] for k in Terrain.__dataclass_fields__ if k in row}
    terrain = Terrain(**row)
    if canonical_width:
        # A seed has physical meaning only for stochastic heightfields.  The
        # per-case seed of a flat or fixed staircase must not clone its atlas.
        terrain = replace(terrain, width=.8,
                          terrain_seed=terrain.terrain_seed if terrain.kind in ('rough', 'chain') else 0)
    return terrain


@dataclass(frozen=True)
class Box:
    name: str
    x0: float
    x1: float
    y0: float
    y1: float
    top: float
    thickness: float = .1
    tread: int = 0

    @property
    def center(self):
        return ((self.x0+self.x1)/2, (self.y0+self.y1)/2, self.top-self.thickness/2)

    @property
    def half(self):
        return ((self.x1-self.x0)/2, (self.y1-self.y0)/2, self.thickness/2)


@lru_cache(maxsize=512)
def boxes(t):
    if t.kind == 'flat':
        return (Box('ground', -16., 16., -16., 16., 0.),)
    if t.kind in ('rough', 'slope'):
        return ()
    result = []
    if t.kind == 'chain':
        result.extend((Box('approach_ground', -14., -10., -2., 2., 0.),
                       Box('entry_ground', -2., t.front, -2., 2., 0.)))
    elif t.kind == 'stairs':
        result.append(Box('approach_ground', t.bounds[0], t.front, -2., 2., 0.))
    if t.kind in ('stairs', 'chain'):
        split = t.split
        for k in range(1, t.N+1):
            left = (k-1)*t.run + (t.landing_length if k > split else 0.)
            right = k*t.run + (t.landing_length if k >= split else 0.)
            result.append(Box(f'tread_{k}', left, right, -.4, .4, k*t.rise, .01, k))
    if t.through:
        result.extend([replace(p, name='exit_'+p.name, x0=t.exit_x-p.x1, x1=t.exit_x-p.x0)
                       for p in result])
    result.append(Box('under_platform', t.front, t.front+14., -2., 2., 0.))
    result.append(Box('platform', t.front, t.front+14., -t.width/2, t.width/2,
                      t.top, .01, t.N+1 if t.N else 1))
    return tuple(result)


@dataclass
class HeightField:
    heights: np.ndarray  # rows=y, columns=x, physical metres
    x0: float
    x1: float
    y0: float
    y1: float

    @property
    def digest(self):
        return hashlib.sha256(self.heights.astype('<f4').tobytes()).hexdigest()

    @property
    def max_slope(self):
        h = self.heights.astype(float)
        dx = (self.x1-self.x0)/(h.shape[1]-1)
        dy = (self.y1-self.y0)/(h.shape[0]-1)
        a, b, c, d = h[:-1, :-1], h[:-1, 1:], h[1:, :-1], h[1:, 1:]
        return float(max(np.hypot((b-a)/dx, (d-b)/dy).max(),
                         np.hypot((d-c)/dx, (c-a)/dy).max()))


@lru_cache(maxsize=512)
def heightfield(t):
    if t.kind not in ('rough', 'slope', 'chain'):
        return None
    from scipy.ndimage import gaussian_filter
    x0, x1, y0, y1 = (-10., -2., -2., 2.) if t.kind == 'chain' else (-16., 16., -16., 16.)
    nx, ny = round((x1-x0)/HF_RESOLUTION)+1, round((y1-y0)/HF_RESOLUTION)+1
    x = np.linspace(x0, x1, nx)
    if t.kind == 'slope':
        h = np.broadcast_to(math.tan(math.radians(t.slope_deg))*x, (ny, nx)).copy()
        return HeightField(h.astype(np.float32), x0, x1, y0, y1)
    rng = np.random.default_rng(t.terrain_seed)
    amplitude = t.amplitude or (.08 if t.kind == 'chain' else .02)
    if t.gravel:
        # Angular exposed stones on a fixed bed. MuJoCo and the observation
        # query use the same triangulated facets, including their edges.
        heights = rng.uniform(0., .12 * amplitude, (ny, nx))
        peaks = rng.random((ny, nx)) < t.gravel_density
        heights[peaks] = rng.uniform(.35 * amplitude, amplitude, peaks.sum())
        return HeightField(heights.astype(np.float32), x0, x1, y0, y1)
    for _ in range(32):
        h = gaussian_filter(rng.standard_normal((ny, nx)), sigma=8., mode='reflect')
        h -= h.min()
        h /= max(float(h.max()), 1e-12)
        if t.kind == 'chain':
            # Every boundary vertex lies on the adjoining ground.  The 1 m
            # taper limits the boundary slope without overlapping a base plane.
            y = np.linspace(y0, y1, ny)
            tx = np.sin(np.minimum(np.minimum(x-x0, x1-x), 1.)*math.pi/2)**2
            ty = np.sin(np.minimum(np.minimum(y-y0, y1-y), 1.)*math.pi/2)**2
            h *= ty[:, None]*tx[None, :]
        h *= amplitude/max(float(h.max()), 1e-12)
        hf = HeightField(h.astype(np.float32), x0, x1, y0, y1)
        if hf.max_slope <= math.tan(math.radians(10.)) + 1e-7:
            return hf
    raise ValueError('failed to construct requested peak-to-valley heightfield within slope envelope')


def atlas_origins(terrains, gap=2.):
    """Translate real AABBs, including each free arena, with no overlap."""
    out = []
    previous_max = None
    for t in terrains:
        _, _, ymin, ymax = t.bounds
        y = 0. if previous_max is None else previous_max + gap - ymin
        out.append((0., y, 0.))
        previous_max = y+ymax
    return np.asarray(out, dtype=np.float64)


def _expand(value, points):
    value = torch.as_tensor(value, device=points.device, dtype=points.dtype)
    while value.ndim < points.ndim-1:
        value = value.unsqueeze(-1)
    return value


@lru_cache(maxsize=512)
def _hf_tensor(t, device, dtype):
    return torch.as_tensor(heightfield(t).heights, device=device, dtype=dtype)


def query_heightfield(points, t):
    """Exact piecewise planar surface used by MuJoCo's collision prisms."""
    return _interpolate(points, heightfield(t), _hf_tensor(t, points.device, points.dtype))


def _interpolate(points, hf, h, tiles=None):
    x, y = points.unbind(-1)
    dx, dy = (hf.x1-hf.x0)/(h.shape[-1]-1), (hf.y1-hf.y0)/(h.shape[-2]-1)
    u, v = (x-hf.x0)/dx, (y-hf.y0)/dy
    col = u.floor().long().clamp(0, h.shape[-1]-2)
    row = v.floor().long().clamp(0, h.shape[-2]-2)
    fx, fy = (u-col).clamp(0, 1), (v-row).clamp(0, 1)
    if tiles is None:
        z00, z10, z01, z11 = h[row, col], h[row, col+1], h[row+1, col], h[row+1, col+1]
    else:
        ids = tiles.view(-1, *([1]*(row.ndim-1)))
        z00, z10 = h[ids, row, col], h[ids, row, col+1]
        z01, z11 = h[ids, row+1, col], h[ids, row+1, col+1]
    lower = fy <= fx
    gx = torch.where(lower, z10-z00, z11-z01)/dx
    gy = torch.where(lower, z11-z10, z01-z00)/dy
    z = z00 + gx*fx*dx + gy*fy*dy
    normal = torch.stack((-gx, -gy, torch.ones_like(gx)), -1)
    normal = normal/normal.norm(dim=-1, keepdim=True)
    valid = (x >= hf.x0) & (x <= hf.x1) & (y >= hf.y0) & (y <= hf.y1)
    return torch.where(valid, z, 0.), valid, normal


class GroundHeights:
    """Batched lookup for the common 32 m ground grid across training seeds."""
    def __init__(self, terrains, device):
        self.grid = next(heightfield(t) for t in terrains if t.kind != 'flat')
        self.rough = torch.tensor([t.kind != 'flat' for t in terrains], device=device)
        self.heights = torch.stack([
            _hf_tensor(t, device, torch.float32) if t.kind != 'flat'
            else torch.zeros(self.grid.heights.shape, device=device) for t in terrains])

    def query(self, local_xy, tiles):
        return _interpolate(local_xy, self.grid, self.heights, tiles)

    def sphere_lift(self, centers, tiles, radius, margin=.001):
        """Minimum upward translation of all four balls at gravel reset.

        For each terrain triangle maximize h(p) + sqrt(r² - |p - xy|²).
        The maximizer lies on the face, an edge, or a vertex. The foot radius
        is less than half a grid spacing, so the four squares incident to
        the nearest grid vertex cover the entire circular footprint.
        """
        d = HF_RESOLUTION
        if not 0. < radius < d / 2 or margin < 0.:
            raise ValueError('unsupported foot radius or margin')
        x, y, z = centers.unbind(-1)
        x = (x - self.grid.x0) / d
        y = (y - self.grid.y0) / d
        col, row = x.round().long(), y.round().long()
        col = torch.stack((col-1, col-1, col, col), -1).clamp(0, self.heights.shape[-1]-2)
        row = torch.stack((row-1, row, row-1, row), -1).clamp(0, self.heights.shape[-2]-2)
        x, y = (x[..., None]-col)*d, (y[..., None]-row)*d
        ids = tiles[:, None, None]
        h = self.heights
        a, b = h[ids, row, col], h[ids, row, col+1]
        c, e = h[ids, row+1, col], h[ids, row+1, col+1]

        def face(x, y, mid):
            gx, gy = (mid-a)/d, (e-mid)/d
            scale = (1+gx.square()+gy.square()).sqrt()
            u, v = x+radius*gx/scale, y+radius*gy/scale
            return torch.where((v >= 0) & (u >= v) & (u <= d),
                               a+gx*x+gy*y+radius*scale, -torch.inf)

        def edge(along, across, start, end, length=d):
            # In the vertical plane containing the edge, the sphere section
            # is a circle. Clamping its tangent point also tests the vertices.
            r2 = radius**2 - across.square()
            slope = (end-start)/length
            u = (along+slope*r2.clamp_min(0).sqrt()/(1+slope.square()).sqrt()).clamp(0, length)
            dz2 = r2-(u-along).square()
            return torch.where(dz2 >= 0, start+slope*u+dz2.clamp_min(0).sqrt(), -torch.inf)

        diag = math.sqrt(2.)
        top = torch.stack((face(x,y,b), face(y,x,c),
                           edge(x,y,a,b), edge(y,x,a,c), edge(y,x-d,b,e), edge(x,y-d,c,e),
                           edge((x+y)/diag,(y-x)/diag,a,e,d*diag))).amax((0,-1))
        return (top+margin-z).amax(-1).clamp_min(0.)


def query_map(points, t, width=None):
    """Original S1 ideal upper-envelope map, now with true heightfields."""
    x, y = points.unbind(-1)
    result = torch.full_like(x, -torch.inf)
    if heightfield(t) is not None:
        h, valid, _ = query_heightfield(points, t)
        result = torch.where(valid, h, result)
    half = _expand(t.width if width is None else width, points)/2
    for p in boxes(t):
        inside = ((x >= p.x0) & (x <= p.x1) &
                  ((y.abs() <= half) if p.name == 'platform' else ((y >= p.y0) & (y <= p.y1))))
        result = torch.where(inside, torch.maximum(result, torch.full_like(result, p.top)), result)
    valid = torch.isfinite(result)
    return torch.where(valid, result, 0.), valid


def query_support(points_xyz, t, width=None, tolerance=.006):
    """Nearest top below a foot; only actual contacts make it support."""
    xy, z = points_xyz[..., :2], points_xyz[..., 2]
    x, y = xy.unbind(-1)
    result = torch.full_like(x, -torch.inf)
    normal = torch.zeros_like(points_xyz)
    normal[..., 2] = 1
    if heightfield(t) is not None:
        h, valid, n = query_heightfield(xy, t)
        valid &= h <= z+tolerance
        result = torch.where(valid, h, result)
        normal = torch.where(valid[..., None], n, normal)
    half = _expand(t.width if width is None else width, xy)/2
    for p in boxes(t):
        hit = ((x >= p.x0) & (x <= p.x1) & (p.top <= z+tolerance) &
               ((y.abs() <= half) if p.name == 'platform' else ((y >= p.y0) & (y <= p.y1))))
        use = hit & (p.top > result)
        result = torch.where(use, p.top, result)
        flat = torch.zeros_like(normal); flat[..., 2] = 1
        normal = torch.where(use[..., None], flat, normal)
    valid = torch.isfinite(result)
    return torch.where(valid, result, 0.), valid, normal


def query_landing(points_xy, t, command_world, width=None):
    future = points_xy + .2*command_world[..., :2]
    return query_map(future, t, width)


def corridor(points, t, width=None):
    x, y = points.unbind(-1)
    if t.kind in ('flat', 'rough', 'slope'):
        return (x >= -16.) & (x <= 16.) & (y.abs() <= 16.)
    half = _expand(t.width if width is None else width, points)/2
    x = t.folded_x(x)
    left = t.bounds[0]
    allowed = torch.where(x < 0, torch.full_like(x, 2.),
                         torch.where(x < t.front, torch.full_like(x, .4), half))
    return (x >= left) & (x <= t.front+14.) & (y.abs() <= allowed)


def route_height(x, t):
    if t.kind in ('stairs', 'chain'):
        x = t.folded_x(x)
        if t.landing_length:
            boundary = t.split*t.run
            x = torch.where(x >= boundary, torch.maximum(x-t.landing_length, torch.full_like(x, boundary-t.run/2)), x)
        return torch.where(x < 0, 0., t.rise*(torch.floor(x/t.run)+1).clamp(max=t.N))
    if t.kind == 'platform':
        return torch.full_like(x, t.height)
    return torch.zeros_like(x)


def safe_top(points, height, t, width=None, inset=SAFE_INSET):
    """Foot-radius erosion; coplanar last tread/platform seam stays internal."""
    x, y = points.unbind(-1)
    if t.kind in ('flat', 'rough', 'slope'):
        return (x >= -16+inset) & (x <= 16-inset) & (y.abs() <= 16-inset)
    half = _expand(t.width if width is None else width, points)/2
    x = t.folded_x(x)
    left = t.bounds[0]
    # Heightfields and connected ground share the same external boundary.
    ground = ((x >= left+inset) & (x <= t.front+14-inset) & (y.abs() <= 2-inset) &
              (height.abs() < .006))
    if t.kind == 'chain':
        ground |= (x >= -10) & (x <= -2) & (y.abs() <= 2-inset)
    if t.kind == 'platform':
        return ground | ((x >= inset) & (x <= 14-inset) & (y.abs() <= half-inset) &
                         ((height-t.height).abs() < .006))
    k = torch.round(height/t.rise).long()
    left_edge = (k-1)*t.run + (k > t.split)*t.landing_length
    right_edge = k*t.run + (k >= t.split)*t.landing_length
    intermediate = ((k >= 1) & (k < t.N) & ((height-k*t.rise).abs() < .006) &
                    (x >= left_edge+inset) & (x <= right_edge-inset) & (y.abs() <= .4-inset))
    union = (((x >= t.front-t.run) & (x <= t.front) & (y.abs() <= .4)) |
             ((x >= t.front) & (x <= t.front+14) & (y.abs() <= half)))
    segments = [(t.front-t.run, -.4, t.front-t.run, .4),
                (t.front-t.run, -.4, t.front, -.4), (t.front-t.run, .4, t.front, .4),
                (t.front, -half, t.front+14, -half), (t.front, half, t.front+14, half),
                (t.front+14, -half, t.front+14, half)]
    distance = torch.full_like(x, torch.inf)
    for x0, y0, x1, y1 in segments:
        px = torch.maximum(torch.as_tensor(x0, device=x.device), torch.minimum(x, torch.as_tensor(x1, device=x.device)))
        py = torch.maximum(torch.as_tensor(y0, device=x.device), torch.minimum(y, torch.as_tensor(y1, device=x.device)))
        distance = torch.minimum(distance, (x-px).square()+(y-py).square())
    for y0, y1 in ((-half, -.4), (.4, half)):
        py = torch.maximum(torch.as_tensor(y0, device=x.device), torch.minimum(y, torch.as_tensor(y1, device=x.device)))
        d = (x-t.front).square()+(y-py).square()
        distance = torch.minimum(distance, torch.where(half > .4, d, torch.inf))
    return ground | intermediate | (union & ((height-t.top).abs() < .006) & (distance >= inset*inset-1e-9))


def update_platform_width(model, env_ids, geom_id, widths):
    model.geom_size[env_ids, geom_id, 1] = widths/2
    size = model.geom_size[env_ids, geom_id]
    model.geom_rbound[env_ids, geom_id] = size.norm(dim=-1)
    model.geom_aabb[env_ids, geom_id, 1] = size


def support_bands(n):
    if n < 1:
        raise ValueError('at least one tread required')
    count = min(3, n)
    q, r = divmod(n, count)
    result = []
    upper = n
    for i in range(count):
        size = q+(i < r)
        result.append(tuple(range(upper-size+1, upper+1)))
        upper -= size
    return tuple(result)
