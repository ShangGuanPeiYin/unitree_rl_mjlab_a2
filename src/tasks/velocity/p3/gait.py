"""Per-foot top-face transfers in FL, FR, RL, RR order."""
import torch


class FootTransfers:
    def __init__(self, n, device):
        shape = (n, 4)
        self.ready = torch.zeros(shape, dtype=torch.bool, device=device)
        self.pending = torch.zeros_like(self.ready)
        self.depth = torch.zeros(shape, dtype=torch.long, device=device)
        self.count = torch.zeros_like(self.depth)
        self.air = torch.zeros_like(self.depth)
        self.peak = torch.zeros(shape, device=device)
        self.start_x = torch.zeros_like(self.peak)
        self.start_z = torch.zeros_like(self.peak)
        self.start_depth = torch.zeros_like(self.depth)

    def reset(self, ids):
        for state in vars(self).values():
            state[ids] = 0

    def step(self, feet, raw, support, surface, levels, rise):
        # support is a debounced load on a real top face. A brush breaks
        # the air interval. Keep the peak until the second landing sample.
        x, z = feet[..., 0], feet[..., 2] - .032
        depth = (levels[:, None] - (surface / rise).round().long()).clamp_min(0)
        depth = torch.minimum(depth, levels[:, None])
        contact = support & ((z - surface).abs() < .03)
        new = contact & (depth > self.depth)
        valid = (new & self.ready & (depth > self.start_depth) & (self.air >= 3)
                 & (self.peak >= .015) & (self.start_x - x >= .05))
        self.count += valid.long()
        # A passive landing consumes that depth too. No re-lifting for credit.
        self.depth = torch.where(new, depth, self.depth)
        self.start_depth = torch.where(contact, depth, self.start_depth)
        self.start_x = torch.where(contact, x, self.start_x)
        self.start_z = torch.where(contact, surface, self.start_z)
        self.ready |= contact
        # A single unconfirmed contact is tolerated only while landing.
        restart = self.pending & ~contact
        self.air = torch.where(contact | restart, 0, self.air) + (~raw & self.ready).long()
        lift = torch.where(~raw & self.ready, z - self.start_z, 0.)
        self.peak = torch.maximum(torch.where(contact | restart, 0., self.peak), lift)
        self.pending = raw & ~contact
        return valid
