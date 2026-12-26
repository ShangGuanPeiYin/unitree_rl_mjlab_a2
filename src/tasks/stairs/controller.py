"""Inference only. Keep native P3 observations separate from the rear expert."""
import torch


class StairController:
    def __init__(self, original, expert, size, device, *, planned_descent=False):
        self.original = original.eval().requires_grad_(False)
        self.expert = expert.eval().requires_grad_(False)
        self.confirm = torch.zeros(size, dtype=torch.long, device=device)
        self.clear = torch.zeros_like(self.confirm)
        self.enabled = torch.zeros_like(self.confirm, dtype=torch.bool)
        self.mix = torch.zeros(size, device=device)
        self.planned_descent = planned_descent
        self.start = torch.ones_like(self.enabled)
        self.approach = torch.zeros_like(self.enabled)

    def reset(self, ids):
        self.confirm[ids] = self.clear[ids] = 0
        self.enabled[ids] = False
        self.mix[ids] = 0
        self.start[ids] = True
        self.approach[ids] = False

    @torch.no_grad()
    def __call__(self, obs, original_map):
        # Check two consecutive 20 cm drops across the central strip. Only
        # fresh packets count. Hold through the last riser until it is ahead
        # of the front feet and the central footprint is flat.
        grid = obs['heightmap'][:, :, :, 12:18]
        valid = (grid[:, 1] > .5) & (grid[:, 2] == 0)
        rows = valid.sum(2) >= 3
        z = grid[:, 0].masked_fill(~valid, torch.nan).nanmedian(2).values * 1.5
        drop = z[:, 4:] - z[:, :-4]
        stairs = ((drop[:, :13] > .025) & (drop[:, 4:17] > .025)).any(1)
        level = z[:, 4:34]
        flat = level.amax(1) - level.amin(1) < .02
        cmd = obs['proprio'][:, 6:9]
        reverse = (cmd[:, 0] < -.08) & (cmd[:, 1].abs() <= .10) & (cmd[:, 2].abs() <= .15)
        self.confirm = torch.where(rows[:, :21].all(1), (self.confirm+1)*stairs, self.confirm)*reverse
        self.clear = torch.where(rows[:, 4:34].all(1), (self.clear+1)*flat, self.clear)*reverse
        # A planned flight can start with the expert from rest. Never switch
        # ordinary flat reverse commands just because vx is negative.
        if self.planned_descent:
            begin = self.start & reverse
            self.start.zero_()
            self.approach = (self.approach | begin) & reverse & (self.confirm < 2)
            self.mix[begin] = 1.
            self.clear[self.approach] = 0
        self.enabled = reverse & (self.approach | self.enabled | (self.confirm >= 2)) & (self.clear < 2)
        self.mix = (self.mix + torch.where(self.enabled, .1, -.1)).clamp(0, 1)*reverse
        base = self.original(dict(obs, heightmap=original_map))
        if not self.mix.any():
            return base
        return torch.where(self.mix[:, None] > 0,
                           torch.lerp(base, self.expert(obs), self.mix[:, None]), base)
