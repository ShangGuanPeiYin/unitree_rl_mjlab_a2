"""CPU-only ascent BC seeds. Native MuJoCo is never a held-out evaluation."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from ..stairs.env import surface
from ..velocity.v09.map import HeightMap
from .distill import AscentTeacher, CANDIDATES, pack
from .env import make_env
from .model import TEACHER_SHA, load_teachers

LEGS = ('FL', 'FR', 'RL', 'RR')
STARTS = ((0., 0.), (.05, .03), (-.05, -.03), (.075, -.065), (-.075, .065),
          (.025, -.08), (-.025, .08), (.06, 0.), (-.06, 0.))


@torch.no_grad()
def attempt(model, default, route, actor, lateral, heading):
    """Record pre-action snapshots while driving one actual simulation to x=7."""
    x0, speed = -3., route.speed
    if route.direction != 1 or route.levels != 20 or speed != .25 or model.opt.timestep != .002:
        raise ValueError('expected 500 Hz full ascent at +0.25 m/s')
    data = mujoco.MjData(model)
    data.qpos[:] = np.r_[x0, lateral, .4, np.cos(heading/2), 0., 0., np.sin(heading/2), default]
    base = model.body('robot/base_link').id
    feet = [model.site('robot/'+leg).id for leg in LEGS]
    motors = model.jnt_qposadr[model.actuator_trnid[:, 0]] - 7
    if not np.array_equal(np.sort(motors), np.arange(12)):
        raise ValueError('invalid joint-to-motor mapping')
    ticks = round(.02 / model.opt.timestep)
    sensor = HeightMap(1, 'cpu', lambda pts, _: surface(pts, route))
    student = HeightMap(1, 'cpu', sensor.surface_query)
    student.grid[..., 0] = (torch.arange(40)[:, None]+.5)*.05-1
    ids = torch.zeros(1, dtype=torch.long)
    act = np.zeros(12)
    rows, frames = [], []
    reason = 'timeout'
    over_limit = 0
    for t in range(route.deadline + 1):
        mujoco.mj_forward(model, data)
        pos = data.qpos[:3]
        rot = data.xmat[base].reshape(3, 3)
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        roll = np.arctan2(rot[2, 1], rot[2, 2])
        pitch = np.arcsin(np.clip(-rot[2, 0], -1, 1))
        xyz = data.site_xpos[feet]
        frames.append(np.r_[pos, roll, pitch, yaw, data.qvel[:3], xyz.ravel()])
        if not np.isfinite(frames[-1]).all():
            raise FloatingPointError('nonfinite simulator state')
        if abs(pos[1]) > .30 or np.abs(xyz[:, 1]).max() >= .4:
            reason = 'edge'
            break
        if abs(roll) > .85 or abs(pitch) > 1.22 or abs(yaw) > .65 or pos[2] < .12:
            reason = 'pose'
            break
        if pos[0] >= route.length + 3:
            reason = 'reached' if (xyz[:, 0].min() > route.length and
                                    pos[2] > route.levels * route.rise + .25 and
                                    rot[2, 2] > .9 and data.qvel[0] > .05) else 'unstable'
            break
        if t == route.deadline:
            break
        p = torch.tensor(np.r_[data.qvel[3:6], -rot[2], speed, 0., 0.,
                               data.qpos[7:]-default, data.qvel[6:], act], dtype=torch.float32)[None]
        hist = p.repeat(5, 1) if t == 0 else torch.cat((hist[1:], p))
        args = (torch.tensor(pos, dtype=torch.float32)[None], torch.tensor([yaw], dtype=torch.float32), ids)
        obs = dict(proprio=p, history=hist[None],
                   heightmap=sensor.update(*args, force=t == 0),
                   student_map=student.update(*args, force=t == 0),
                   sample_z=sensor.sample_position[:, 2],
                   route_error=torch.tensor([[pos[1]/.2, np.sin(yaw), np.cos(yaw)]], dtype=torch.float32))
        # Original P2 action contract. Only the actuator's own limits apply.
        action = actor(obs)
        if action.shape != (1, 12) or not torch.isfinite(action).all():
            raise FloatingPointError('expected one finite P2 action')
        over_limit += int((action.abs() > 3).any())
        rows.append(pack(obs, action))
        act = action[0].numpy()
        data.ctrl[:] = (default + .25 * act)[motors]
        mujoco.mj_step(model, data, ticks)
    trace = np.stack(frames)
    if reason == 'reached' and not stable(trace, route):
        reason = 'unstable'
    stats = dict(reason=reason, steps=t, speed=speed, x0=x0, lateral=lateral, heading=heading,
                 physics_hz=ticks*50, over_limit_ticks=over_limit, end=trace[-1, :3].tolist(),
                 max_lateral=float(abs(trace[:, 1]).max()), max_foot_y=float(abs(trace[:, 10::3]).max()))
    return stats, trace, torch.cat(rows) if reason == 'reached' else None


def stable(trace, route):
    """Reject penetration or a fall relative to the local tread, even high up."""
    feet = trace[:, 9:].reshape(-1, 4, 3)

    def ground(x):
        return np.clip(np.floor((x+1e-7)/.20) + 1, 0, route.levels) * route.rise

    return (np.all(trace[:, 2] > ground(trace[:, 0]) + .12)
            and np.all(feet[:, :, 2] >= ground(feet[:, :, 0]) - .01))


def save(output, task, name, batches):
    if not batches:
        raise RuntimeError(f'no complete demonstrations for {task}')
    if any(t.ndim != 2 or t.shape[1] != 3882 or not len(t) or t.dtype != torch.float32
           for t in batches):
        raise ValueError('invalid packed demonstration')
    rows = torch.cat(batches)
    if not torch.isfinite(rows).all():
        raise ValueError('invalid packed demonstration')
    payload = dict(source='native_mujoco', task=task, teacher=name, teacher_sha=TEACHER_SHA,
                   success=True, physics_hz=500, control_hz=50, x0=-3., speed=.25,
                   seed=0, action_clip=None, episodes=len(batches), lengths=list(map(len, batches)),
                   rows=rows)
    with (output / f'{task}.pt').open('xb') as file:
        torch.save(payload, file)


def collect(output, task, name, actor, starts):
    env = make_env(task, 1, 42, 'cpu', evaluation=True)
    try:
        if list(env.joint_ids) != list(range(12)) or env.action_term._scale != .25:
            raise ValueError('A2 action contract changed')
        # Recover the configured decimal pose before float64 CPU integration.
        default = env.action_term._offset[0].double().numpy().round(6)
        batches = []
        with (output / f'{task}.jsonl').open('x') as log:
            for i, (lateral, heading) in enumerate(starts):
                result, trace, rows = attempt(env.sim.mj_model, default, env.route,
                                              actor, lateral, heading)
                result.update(task=task, teacher=name, attempt=i, success=rows is not None)
                np.save(output / f'{task}_{i}.npy', trace)
                if rows is not None:
                    batches.append(rows)
                print(json.dumps(result), file=log, flush=True)
                print(task, name, i, result['reason'], result['steps'], flush=True)
        save(output, task, name, batches)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new directory below project logs/')
    parser.add_argument('--teacher', choices=CANDIDATES, default='B41_floor')
    parser.add_argument('--center-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    actor = AscentTeacher(load_teachers('cpu'), args.teacher)
    args.output.mkdir(parents=True)
    for task in ('up15', 'up20'):
        collect(args.output, task, args.teacher, actor, STARTS[:1] if args.center_only else STARTS)


if __name__ == '__main__':
    main()
