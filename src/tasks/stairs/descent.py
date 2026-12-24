"""Training-only descent shaping. The offline judge never reads these counters."""
import torch

from .audit import Route


PROFILES = ('baseline', 'transfer', 'support', 'specialist')


def curriculum():
    return ([Route(-1, 5, h, .20 if h == .04 else .25)
             for h in (.04, .08, .12, .16, .18, .20)]
            + [Route(-1, n) for n in (10, 15, 20)])


def advance_streak(route, passed, count, streak):
    threshold = 90 if route.levels == 20 else 95
    return streak + 1 if 100 * passed >= threshold * count else 0


class Transfer:
    """Stable load -> two unloaded clearance samples -> three stable new loads."""
    def __init__(self, route, size, device):
        if route.direction != -1:
            raise ValueError('descent only')
        self.route = route
        self.last = torch.full((size, 4), -1, device=device, dtype=torch.long)
        self.stance = torch.zeros_like(self.last)
        self.air = torch.zeros_like(self.last)
        self.lifted = torch.zeros_like(self.last, dtype=torch.bool)
        self.anchor = torch.zeros(size, 4, 2, device=device)
        self.stable = torch.zeros_like(self.lifted)
        self.active_levels = torch.zeros(size, 4, route.levels, device=device, dtype=torch.bool)
        self.clean = torch.ones(size, device=device, dtype=torch.bool)
        self.under = torch.zeros(size, device=device, dtype=torch.long)
        self.filtered_vz = torch.zeros(size, device=device)

    def reset(self, ids):
        self.last[ids] = -1
        self.stance[ids] = self.air[ids] = 0
        self.lifted[ids] = self.stable[ids] = self.active_levels[ids] = False
        self.clean[ids] = True
        self.under[ids] = 0
        self.filtered_vz[ids] = 0

    def step(self, feet, load):
        r = self.route
        xy, z = feet[..., :2], feet[..., 2] - .032
        level = ((xy[..., 0]+1e-7)/.2).floor().long().add(1).clamp(0, r.levels)
        loaded = (load >= 15) & ((z - r.rise*level).abs() <= .012)
        start = loaded & (self.stance == 0)
        self.anchor = torch.where(start[..., None], xy, self.anchor)
        anchor_level = ((self.anchor[..., 0]+1e-7)/.2).floor().long().add(1).clamp(0, r.levels)
        slide = ((xy-self.anchor).norm(dim=-1) > .045) | (anchor_level != level)
        self.stable = (start | self.stable) & loaded & ~slide
        self.stance = (self.stance+1)*loaded
        landing = (self.stance == 3) & self.stable
        lifted = (self.last >= 0) & (load < 5) & (z > r.rise*self.last+.008)
        self.air = (self.air+1)*lifted
        self.lifted |= self.air >= 2
        changed = landing & (self.last >= 0) & (level != self.last)
        valid = changed & (level == self.last-1) & self.lifted
        passive = changed & ~valid
        # A bit per foot and destination. Oscillation cannot earn a second credit.
        idx = level.clamp_max(r.levels-1).unsqueeze(-1)
        seen = self.active_levels.gather(2, idx).squeeze(-1)
        active = valid & ~seen
        before = self.covered()
        self.active_levels.scatter_(2, idx, (active | seen).unsqueeze(-1))
        progress = self.covered() - before
        self.clean &= ~(passive | ((self.stance >= 3) & ~self.stable)
                        | (landing & (self.last < 0) & (level != r.levels))).any(1)
        self.last = torch.where(landing, level, self.last)
        self.lifted &= ~(loaded & (self.stance >= 3))
        return active.sum(1), passive.sum(1), progress, loaded.sum(1)

    def covered(self):
        # Common contiguous prefix, starting at the upper platform.
        both = self.active_levels[:, :2].any(1) & self.active_levels[:, 2:].any(1)
        return both.flip(1).long().cumprod(1).sum(1)

    def reward(self, profile, feet, load, velocity, near, slip, failed, reached, peak):
        active, passive, progress, support = self.step(feet, load)
        self.clean &= ~failed & (peak[:, 0] < 30) & (peak[:, 1] < 1800)
        self.under = (self.under+1)*(support < 2)
        self.clean &= (self.under < 9) & (velocity[:, 2].abs() <= 1.2)
        self.filtered_vz.lerp_(velocity[:, 2], .2)
        excess = (-self.filtered_vz - self.route.speed*self.route.rise/.2 - .1).relu()
        moving = (-velocity[:, 0] / self.route.speed).clamp(0, 1)
        events = .15*active + .30*progress - .20*passive
        # Existing env already charges .6 for slip and integrates rates at 50 Hz.
        quality = .02*(near*(.5*moving*(support >= 2) - 3.*(support < 2)
                             - 2*excess.square()) - .9*slip)
        finish = reached & self.clean & (self.last == 0).all(1) & (self.covered() == self.route.levels)
        if profile == 'transfer':
            quality = torch.zeros_like(quality)
        total = events + quality + 2*finish.float()
        return total, dict(active=active, passive=passive, paired=progress,
                           short_support=(support < 2).float(), slip=slip,
                           event_reward=events, quality_reward=quality,
                           finish_bonus=2*finish.float())
