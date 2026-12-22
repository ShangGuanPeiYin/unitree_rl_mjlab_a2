"""Online swing shaping and diagnostics for the opt-in P3 gait curriculum."""
import torch
from ..v10.spec import DT


class ActiveFeet:
    def __init__(self, n, device):
        for name in ('age', 'lift', 'swing', 'distance', 'counts', 'heights',
                     'last_top', 'last_x', 'last_y', 'last_load', 'peak', 'air', 'armed', 'measured'):
            setattr(self, name, torch.zeros(n, 4, device=device))
        self.all_age = torch.zeros(n, device=device)
        self.all_ticks = torch.zeros_like(self.all_age)
        self.zone_ticks = torch.zeros_like(self.all_age)

    def reset(self, ids):
        for tensor in vars(self).values():
            tensor[ids] = 0

    def advance(self, gait, feet, raw, load, surface, flight, moving, speed, levels):
        # Call before FootTransfers.step mutates the takeoff and depth records.
        x, y, z = feet.unbind(2)
        active = flight[:, None]
        airborne = ~raw & gait.ready
        height = (z - .032 - gait.start_z).relu()
        self.air = (self.air + 1) * airborne
        self.armed = torch.where(load & raw & self.last_load.bool(), torch.ones_like(self.armed), self.armed)
        previous_peak = self.peak
        self.peak = torch.where(airborne, torch.maximum(self.peak, height), 0.)
        # Measure independent lifts even when the landing misses its target.
        lifted = active & self.armed.bool() & (self.air >= 3) & (self.peak >= .015)
        self.counts += lifted
        self.armed.masked_fill_(lifted, 0.)
        self.measured = torch.where(airborne, self.measured + lifted, 0.)
        self.heights += self.peak * lifted
        self.heights += (self.peak-previous_peak).relu() * self.measured * ~lifted
        # A single unloading sample cannot clear a sticky stance.
        clear = airborne & (gait.air >= 1) & (self.peak >= .01)
        self.age = torch.where(active & ~clear, self.age + load * DT, 0.)
        all_down = flight & (load | self.last_load.bool()).all(1)
        self.all_age = (self.all_age + DT) * all_down
        self.all_ticks += flight & load.all(1)
        self.zone_ticks += flight
        same = active & load & self.last_load.bool() & ((surface-self.last_top).abs() < .005)
        self.distance += same * torch.hypot(x-self.last_x, y-self.last_y)
        self.last_top.copy_(surface)
        self.last_x.copy_(x)
        self.last_y.copy_(y)
        self.last_load.copy_(load)

        # Only shape a swing towards the next lip. The high water marks survive
        # same-tread touchdowns, so tapping or rocking cannot repay progress.
        back = (gait.start_x - x).relu()
        eligible = (active & airborne & (gait.depth < levels[:, None])
                    & (gait.start_depth == gait.depth) & (gait.air >= 1)
                    & load.any(1, keepdim=True))
        lift = eligible * (self.peak/.025).clamp_max(1)
        swing = lift * (back/.10).clamp_max(1)
        dl = (lift-self.lift).relu()
        ds = (swing-self.swing).relu()
        front = lift.new_tensor([1.2, 1.2, 1., 1.])
        event = ((.10*dl + .15*ds)*front).sum(1)
        self.lift += dl
        self.swing += ds
        sticky = ((self.age-.48)/.27).clamp(0, 1).sum(1)
        four = ((self.all_age-.12)/.04).clamp(0, 1)
        loaded = (speed * load).sum(1)/load.sum(1).clamp_min(1)
        drag = ((loaded-.08)/.08).clamp(0, 1)
        gate = 1 - flight * torch.maximum(four, drag)
        cost = moving * flight * (.8*sticky + 1.5*four)
        return event, gate, cost, load

    def landed(self, changed):
        self.lift.masked_fill_(changed, 0.)
        self.swing.masked_fill_(changed, 0.)

    def report(self, ids, ticks):
        t = ticks[ids]
        return dict(zone_ticks=self.zone_ticks[ids], lifts=self.counts[ids], lift_sum=self.heights[ids],
                    same_distance=self.distance[ids], four_ticks=self.all_ticks[ids],
                    unsafe_flags=torch.cat((t[:, :3] >= 3, t[:, 3:4] > 10, t[:, 4:5] >= 10), 1))


def components(cfg, tracking, speed, under, excess, drop, shaping):
    event, gate, sticky, load = shaping
    slip = (speed-.03).relu()
    return dict(tracking=DT*(tracking - tracking.relu()*(1-gate)),
                slip=-DT*(load*(cfg['slip']*slip + 2*slip.square())).sum(1),
                support=-DT*cfg['support']*under, sticky=-DT*sticky,
                excess=-DT*cfg['excess']*(excess.square()+drop.square()), swing=event)
