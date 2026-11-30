"""Deterministic first-terminal replay with the exact collision model and trace."""
from pathlib import Path
import json

import numpy as np
import torch

from src.tasks.velocity.v10.checkpoint import atomic_json, sha256
from . import cases
from .evaluation import EvaluationCosts, EpisodeMetrics, frame_rows, load_policy


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def play_case(checkpoint, output_path, *, case=None, device='cuda:1', seed=42,
              code_sha256, width=1280, height=720):
    import mujoco
    from PIL import Image, ImageDraw
    from src.tasks.velocity.v09.video import FFmpegWriter
    from .env import MultiskillEnv

    path = Path(output_path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if case is None:
        group = next(g for g in cases.groups('dev', stage='C', level=3)
                     if g['task'] == 'DOWN' and g['terrain']['N'] == 10)
        case = cases.case_from_group(group, 0, suite='dev', seed=seed)
    policy = load_policy(checkpoint, device)
    ledger = EvaluationCosts(path.with_suffix('.costs.jsonl'))
    metrics = EpisodeMetrics(case)
    env = renderer = writer = None
    poses, velocities, audit = [], [], []
    try:
        env = MultiskillEnv(num_envs=1, seed=seed, device=device, cases=[case], auto_reset=False)
        cpu_model = env.model_for_render(0)
        data = mujoco.MjData(cpu_model)
        cpu_model.vis.global_.offwidth = max(width, cpu_model.vis.global_.offwidth)
        cpu_model.vis.global_.offheight = max(height, cpu_model.vis.global_.offheight)
        renderer = mujoco.Renderer(cpu_model, width=width, height=height)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance, camera.azimuth, camera.elevation = 3., 45., -25.
        writer = FFmpegWriter(path, width=width, height=height, fps=25)

        def capture(step, phase, terminal):
            data.qpos[:] = env.sim.data.qpos[0].detach().cpu().numpy()
            data.qvel[:] = env.sim.data.qvel[0].detach().cpu().numpy()
            data.time = step*.02
            mujoco.mj_forward(cpu_model, data)
            camera.lookat[:] = env.robot.data.root_link_pos_w[0].detach().cpu().numpy()
            renderer.update_scene(data, camera=camera)
            frame = Image.fromarray(renderer.render()).convert('RGB')
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, width, 48), fill=(12, 15, 19))
            draw.text((8, 6), f"A2 R3 G | {case['task']} | phase={phase} | t={data.time:.2f}s | terminal={terminal}", fill='white')
            draw.text((8, 26), f"checkpoint={sha[:12]} | case={case['case_sha256'][:12]}", fill='white')
            array = np.asarray(frame).copy()
            writer.write(array)
            audit.append(dict(step=step, terminal=terminal, simulation_time=data.time))
            return array

        sha = sha256(checkpoint)
        capture(0, 'RESET', False)
        ended = False
        with path.with_suffix('.trace.jsonl').open('x') as trace:
            for step in range(1, int(case['max_steps'])+1):
                obs = env.observe()
                with torch.no_grad():
                    action = policy(obs)
                uid = ledger.reserve(1, dict(kind='play', case=case['case_sha256'], step=step))
                _, _, done, info = env.step(action)
                ledger.commit(uid)
                row = frame_rows(info['frame'], 1)[0]
                row['action'] = action[0].detach().cpu().numpy()
                metrics.update(row)
                trace.write(json.dumps(row, default=_json) + '\n')
                poses.append(env.sim.data.qpos[0].detach().cpu().numpy().copy())
                velocities.append(env.sim.data.qvel[0].detach().cpu().numpy().copy())
                ended = bool(done[0])
                if step % 2 == 0 or ended:
                    last = capture(step, row['phase'], ended)
                if ended:
                    break
        if not ended:
            raise RuntimeError('case bound reached without a terminal frame')
        episode = info.get('episodes', [{}])[0]
        result = metrics.finish(completed=bool(episode.get('completed', episode.get('success', False))))
        for _ in range(75):
            writer.write(last)
        verification = writer.finish()
        np.savez_compressed(path.with_suffix('.poses.npz'), qpos=poses, qvel=velocities)
        mujoco.mj_saveModel(cpu_model, str(path.with_suffix('.model.mjb')))
        report = dict(checkpoint_sha256=sha, code_sha256=code_sha256, case=case,
            result=result, video_path=str(path.resolve()), video_sha256=sha256(path),
            first_terminal_step=step, first_terminal_pre_reset=True, frame_audit=audit,
            geometry_path=str(path.with_suffix('.model.mjb')), costs=ledger.report(), verification=verification)
        atomic_json(path.with_suffix('.json'), report)
        return report
    finally:
        if writer is not None and not writer.finished:
            writer.abort()
        if renderer is not None:
            renderer.close()
        if env is not None:
            env.close()
