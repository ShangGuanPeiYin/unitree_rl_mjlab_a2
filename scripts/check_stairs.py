"""Exercise real A2 contacts, timestep, state reset and historical false positive."""
from pathlib import Path
import json

import numpy as np
import torch

from src.tasks.stairs.audit import Route, archive498
from src.tasks.stairs.env import StairsEnv


def check_contacts(model):
    """Verify the compiled pair on every approach, step and platform."""
    feet = {f'robot/{leg}_foot_collision' for leg in ('FL', 'FR', 'RL', 'RR')}
    terrain = {model.geom(i).name for i in range(model.ngeom)
               if model.geom(i).name.startswith('terrain_')}
    if not terrain:
        raise RuntimeError('missing terrain')
    for name in terrain | feet:
        geom = model.geom(name)
        foot = name in feet
        if geom.priority.item() != int(foot) or geom.condim.item() != 3:
            raise RuntimeError(f'contact priority or dimension mismatch: {name}')
        np.testing.assert_allclose(geom.friction, [.6, .005, .0001])
        np.testing.assert_allclose(geom.solref, [.020, 1.])
        np.testing.assert_allclose(geom.solimp, [.90, .95, .023 if foot else .001, .5, 2.])


def check(device='cpu'):
    evidence = Path('logs/user_videos/P3_flight10_R375')
    report = archive498(evidence)
    if (not {'drop', 'overspeed'} <= set(report['failures'])
            or 'under_supported' not in report['diagnostics']):
        raise RuntimeError(report)
    print(json.dumps(report), flush=True)
    for hz in (200, 500, 1000):
        for sign in (-1, 1):
            route = Route(sign)
            env = StairsEnv(route, 4, physics_hz=hz, device=device)
            try:
                check_contacts(env.sim.mj_model)
                action = torch.zeros(4, 12, device=device)
                if abs(env.sim.mj_model.opt.timestep*hz - 1) > 1e-6:
                    raise RuntimeError("timestep mismatch")
                # Place one A2 over the first riser, the others remain on flat ground.
                root = env.robot.data.default_root_state[:1].clone()
                root[0, :3] = root.new_tensor([-.26, 0., .60])
                env.robot.write_root_state_to_sim(root, torch.tensor([0], device=device))
                env.scene.write_data_to_sim()
                env.sim.forward()
                frames = []
                for _ in range(30):
                    _, _, done, info = env.step(action, record=True)
                    frames.append(info['frame'])
                    if done[1:].any():
                        raise RuntimeError("flat stance terminated")
                frames = torch.stack(frames)
                if not torch.isfinite(frames).all() or not (frames[-1, 1:, 21:25].sum(1) > 100).all():
                    raise RuntimeError("invalid contact samples")
                env.age[1] = route.deadline-1
                obs, _, done, info = env.step(action, record=True)
                if not done[1] or env.age[1] != 0 or env.age[2] != 31 or obs['history'][1].std(0).max() > 1e-6:
                    raise RuntimeError("partial reset leaked state")
                print(json.dumps(dict(device=device, hz=hz, direction=sign,
                                      peak_N=float(frames[:, 0, 26].max()),
                                      flat_z=float(frames[-1, 2, 2]))), flush=True)
            finally:
                env.close()


if __name__ == '__main__':
    check()
