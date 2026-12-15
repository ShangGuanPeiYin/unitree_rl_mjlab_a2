"""Fixed-episode view of the V07 contact forces used by V10 grading.

The four physics substeps only need body hits and non-foot contact duration.
The final sample also feeds foot support and observations. Use dense masked
reductions, avoiding repeated device-to-host nonzero counts per contact type.
"""
import math

import torch


def accumulate(contacts, assigned, geom, world, point, normal, force, valid, control):
    # A padded entry can contain arbitrary indices or NaNs.
    geom = torch.where(valid[:, None], geom, 0).long()
    world = torch.where(valid, world, 0).long()
    links = contacts.link_force.view(-1, 3).zero_()
    if control:
        feet = contacts.foot_force.view(-1, 3).zero_()
        tops = contacts.top_forces.view(-1).zero_()
    for side in (0, 1):
        robot, terrain = geom[:, side], geom[:, 1-side]
        tile = contacts.tile_by_geom[terrain]
        selected = valid & (tile >= 0) & (tile == assigned[world])
        f = force if side else -force
        link = contacts.nonfoot_lookup[robot]
        idx = world * contacts.link_force.shape[1] + link.clamp_min(0)
        links.index_add_(0, idx, torch.where((selected & (link >= 0))[:, None], f, 0.))
        if control:
            foot = contacts.foot_lookup[robot]
            use = selected & (foot >= 0)
            idx = world * 4 + foot.clamp_min(0)
            feet.index_add_(0, idx, torch.where(use[:, None], f, 0.))
            nz = normal[:, 2] if side else -normal[:, 2]
            top = (use & ((point[:, 2] - contacts.geom_top[terrain]).abs() <= .005)
                   & (nz >= math.cos(math.pi/6)))
            tops.index_add_(0, idx * contacts.geom_top.numel() + terrain, torch.where(top, f[:, 2], 0.))


def sample(contacts, assigned, physics_dt=None, control=False):
    import mujoco_warp as mjw
    import warp as wp
    data = contacts.sim.wp_data
    count = int(wp.to_torch(data.nacon)[0])
    if count > contacts.ids.size:
        raise RuntimeError('contact buffer overflow')
    contacts.forces.zero_()
    mjw.contact_force(contacts.sim.wp_model, data, contacts.ids, True, contacts.forces)
    c = data.contact
    accumulate(contacts, assigned, wp.to_torch(c.geom)[:count], wp.to_torch(c.worldid)[:count],
               wp.to_torch(c.pos)[:count], wp.to_torch(c.frame)[:count, 0],
               wp.to_torch(contacts.forces)[:count, :3], (wp.to_torch(c.type)[:count] & 1) != 0, control)
    if physics_dt is not None:
        hit = contacts.link_force.norm(dim=-1) > 10
        contacts.nonfoot_duration = torch.where(hit, contacts.nonfoot_duration + physics_dt, 0.)
