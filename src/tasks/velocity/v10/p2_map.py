"""Corrupt captured actor map packets, preserving the simulation and map timestamps."""
import random

import torch


class MapErrors:
    def __init__(self, cfg, num_envs, device):
        self.cfg = cfg
        self.x = torch.arange(40, device=device)[None, :, None]
        self.y = torch.arange(30, device=device)[None, None, :]
        # All stochastic choices are per-case and survive asynchronous neighboring resets.
        self.profiles = torch.zeros(num_envs, 8, device=device, dtype=torch.long)
        self.event_started = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.event_remaining = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.capture_count = torch.zeros_like(self.event_remaining)

    def reset(self, ids, samples, cases):
        profiles = []
        cfg = self.cfg
        for sample, case in zip(samples, cases, strict=True):
            rng = random.Random(sample.jitter_seed)
            enabled = sample.dynamics and sample.latency
            dx = cfg.map_shift_cells if enabled else 0
            dy = cfg.map_shift_y_cells if enabled else 0
            # Fixed body-frame blind spot in the forward half, recurring in short bursts.
            size = cfg.map_patch_cells if enabled else 0
            x0 = rng.randint(min(16, 40-size), 40-size)
            y0 = rng.randint(0, 30-size)
            event = 0
            if enabled and case['task'] == 'S_ROUTE' and rng.random() < cfg.stair_event_fraction:
                event = rng.choice((1, 2))  # first-step freeze or landing-edge occlusion
            profiles.append((rng.randint(-dx, dx), rng.randint(-dy, dy),
                             size, x0, y0, rng.randrange(20), event, case.get('stairs', 0)))
        self.profiles[ids] = torch.tensor(profiles, device=ids.device)
        self.event_started[ids] = False
        self.event_remaining[ids] = 0
        self.capture_count[ids] = 0

    def capture(self, ids, packet, local_x, cell_x):
        """Return surviving packets and their ids. local_x and cell_x are in terrain coordinates."""
        dx, dy, size, x0, y0, phase, event, stairs = self.profiles[ids].unbind(-1)
        frames = self.capture_count[ids]
        self.capture_count[ids] += 1
        front = stairs * .2
        trigger = (((event == 1) & (local_x >= -.45) & (local_x <= 0.2))
                   | ((event == 2) & (local_x >= front - .55) & (local_x <= front + .2)))
        trigger &= ~self.event_started[ids]
        self.event_started[ids] |= trigger
        remaining = torch.where(trigger, self.cfg.map_patch_frames, self.event_remaining[ids])
        self.event_remaining[ids] = (remaining - 1).clamp_min(0)

        sx = self.x - dx[:, None, None]
        sy = self.y - dy[:, None, None]
        valid = (sx >= 0) & (sx < 40) & (sy >= 0) & (sy < 30)
        indices = (sx.clamp(0, 39) * 30 + sy.clamp(0, 29)).flatten(1)
        shifted = packet.flatten(2).gather(2, indices[:, None].expand(-1, 2, -1)).reshape_as(packet)
        # Keep unknown borders unknown; never wrap a far edge into view.
        patch = ((self.x >= x0[:, None, None]) & (self.x < (x0 + size)[:, None, None])
                 & (self.y >= y0[:, None, None]) & (self.y < (y0 + size)[:, None, None]))
        patch &= (((frames + phase) % 20) < self.cfg.map_patch_frames)[:, None, None]
        edge = ((event == 2) & (remaining > 0))[:, None, None] & ((cell_x - front[:, None, None]).abs() <= .10)
        valid &= ~(patch | edge)
        shifted.masked_fill_(~valid[:, None], 0)
        publish = ~((event == 1) & (remaining > 0))
        return ids[publish], shifted[publish]
