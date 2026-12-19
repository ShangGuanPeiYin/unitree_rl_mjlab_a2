"""Compile successful A2-mpc runs to a 5 mm path-indexed reward table."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def generate(folder, mode, mm, n):
    # Run from the A2-mpc checkout with its own interpreter.
    args = ('down_run --gait trot --rise' if mode == 'down' else
            'run --controller v4 --terrain lidar --target-speed .30 '
            '--delay-profile stress --scene-rise')
    subprocess.run([sys.executable, '-m', *('a2_stairs.' + args).split(),
                    str(mm / 1000), '--steps', str(n), '--out', str(folder)], check=True)


def relative_feet():
    """Forward kinematics in the MPC model, once per sampled frame, offline."""
    import mujoco
    from a2_stairs.model import build_model, LEGS

    model = build_model(0, robot_only=True)
    data = mujoco.MjData(model)
    sites = [model.site(f'{leg}_foot').id for leg in LEGS]

    def compute(frames):
        feet = np.empty((len(frames), 12))
        for i, frame in enumerate(frames):
            data.qpos[:] = frame
            mujoco.mj_fwdPosition(model, data)
            feet[i] = (data.site_xpos[sites] - frame[:3]).ravel()
        return feet
    return compute


def compile_path(folder, mode, n, fk):
    meta = json.loads((folder / 'summary.json').read_text())
    if not meta['completed' if mode == 'down' else 'success']:
        raise ValueError(f'unsuccessful MPC run {folder}')
    if mode == 'down':
        motion = np.load(folder / 'motion.npy')
        load = np.load(folder / 'loads.npz')['load'][::10]
        pose, joints = motion[:, :7], motion[:, 7:]
    else:
        data = np.load(folder / 'motion.npz')
        pose, joints, load = data['pose'], data['joints'], data['force']
    if len(pose) != len(load) or pose[:, 0].min() > 0 or pose[:, 0].max() < n * .2 - .2:
        raise ValueError(f'incomplete MPC path {folder}')
    w, x, y, z = pose[:, 3:7].T
    pitch = np.arcsin(np.clip(2 * (x*z - w*y), -1., 1.))
    target = np.column_stack((pitch, joints, load > 5))
    # Select whole frames, never interpolate contacts across a switch.
    order = pose[:, 0].argsort()
    distance = pose[order, 0]
    grid = np.arange(-100, 901) / 200
    hi = distance.searchsorted(grid).clip(1, len(distance)-1)
    idx = np.where(distance[hi] - grid < grid - distance[hi-1], hi, hi-1)
    if target.shape[1] != 17 or not np.isfinite(target).all():
        raise ValueError(f'invalid MPC data {folder}')
    frames, inverse = np.unique(order[idx], return_inverse=True)
    feet = fk(np.column_stack((pose[frames], joints[frames])))
    return np.column_stack((target[order[idx]], feet[inverse])).astype('float32')


def build(directory, regenerate=False):
    directory.mkdir(exist_ok=True, parents=True)
    course = json.loads(Path(__file__).with_name('curriculum.json').read_text())
    fk = relative_feet()
    tables = {}
    for stage in course['stages']:
        mm = round(stage['rise'] * 1000)
        for n in stage['levels']:
            for mode in ('down', 'up'):
                key = f'{mode}_{mm}_{n}'
                if key in tables:
                    continue
                folder = directory / key
                if regenerate:
                    generate(folder, mode, mm, n)
                tables[key] = compile_path(folder, mode, n, fk)
    np.savez_compressed(directory / 'targets.npz', **tables)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--generate', action='store_true')
    args = parser.parse_args()
    build(args.directory.resolve(), args.generate)
