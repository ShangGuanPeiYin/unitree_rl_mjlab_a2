#!/usr/bin/env python3
"""Reproduce one failed teacher group and render recorded poses without physics.

The original 20-case batch, teachers, source identity and physics are preserved.
New physical samples are charged to the existing evaluation ledger. Videos are
diagnostic artifacts and never replace the original admission result.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def collect(args):
    import mujoco
    import numpy as np
    import torch
    from src.tasks.velocity.v10 import cases, spec
    from src.tasks.velocity.v10.checkpoint import BudgetLedger, atomic_json, sha256
    from src.tasks.velocity.v10.env import V10Env
    from src.tasks.velocity.v10.eval_worker import BatchAccounting, _frame_rows
    from src.tasks.velocity.v10.evaluation import EpisodeMetrics
    from src.tasks.velocity.v10.evaluation_capacity import evaluation_capacity
    from src.tasks.velocity.v10.gpu_lock import gpu_execution_lock
    from src.tasks.velocity.v10.identity import code_fingerprint
    from src.tasks.velocity.v10.model import V10ActorCritic
    from src.tasks.velocity.v10.runtime import physical_contract
    from src.tasks.velocity.v10.teachers import DualTeacher, teacher_identity
    from src.tasks.velocity.v10.trace import TraceBatchV2, action_snapshot

    source = args.evaluation_dir.resolve()
    result_path = source / 'result_unadmitted.json'
    if not result_path.exists():
        result_path = source / 'result.json'
    original = json.loads(result_path.read_text())
    manifest = json.loads((source / 'cases.json').read_text())['cases']
    if (original['reference'] != 'teachers' or original['replicas'] != 20
            or original['code_sha256'] != code_fingerprint()
            or original['model_sha256'] != cases.digest(teacher_identity())
            or original['sds_sha256'] != spec.SDS_SHA256
            or original['suite_sha256'] != cases.digest(manifest)
            or original['rulings_sha256'] != sha256(ROOT / 'doc/sds/reviews/v10_execution_rulings.md')):
        raise ValueError('source, teacher or evaluation identity differs from the original run')
    offset = (args.group - 1) * 20
    batch = manifest[offset:offset + 20]
    if len(batch) != 20 or len({c['group_id'] for c in batch}) != 1:
        raise ValueError('requested group must contain the original 20 cases')
    group_id = batch[0]['group_id']
    prior_results = original['groups'][group_id]
    if sum(r['passed'] for r in prior_results) >= 18:
        raise ValueError('requested group is not a failed teacher admission group')
    selected = batch[args.case_index]
    if selected['task'] != 'S_ROUTE' or selected['stop_mode'] != 'walk':
        raise ValueError('this camera and quality-window view requires a stair walk case')
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('collection output directory must be empty')
    atomic_json(out / 'cases.json', dict(cases=batch, source=str(source), group=args.group))
    account = BatchAccounting([c['max_steps'] for c in batch])
    uid = 'failure-video:' + uuid.uuid4().hex
    ledger = BudgetLedger(args.ledger)
    env = None
    with gpu_execution_lock(blocking=False):
        with evaluation_capacity(args.ledger, uid, account.upper_bound, args.eval_limit):
            before = ledger.report()
            try:
                model = V10ActorCritic.from_stairs(device=args.device)
                model.eval().requires_grad_(False)
                teachers = DualTeacher(model).to(args.device)
                env = V10Env(num_envs=20, course=original['course'], seed=spec.SEED,
                             device=args.device, cases=batch, auto_reset=False)
                physical = physical_contract(env)
                if physical['sha256'] != original['physical_sha256']:
                    raise ValueError('recording physics differs from original evaluation')
                atomic_json(out / 'physical_contract.json', physical)
                metrics = [EpisodeMetrics(c) for c in batch]
                traces = TraceBatchV2(20, [c['max_steps'] for c in batch])
                qpos, qvel, root = [], [], []
                completed = {}
                obs = env.observe()
                while account.active:
                    active = set(account.active)
                    with torch.no_grad():
                        mask = [t == 'stairs' for t in env.metadata()['teacher']]
                        action_trace = action_snapshot(obs, mask)
                        action = teachers.label(obs, mask)
                        for i in range(20):
                            if i not in active:
                                action[i] = 0.
                    step_id = f'{uid}:{account.steps}'
                    if not ledger.reserve(step_id, 'ALL', 20, limit=args.eval_limit,
                                          kind='evaluation', details=dict(
                                              purpose='failure_video', group=group_id,
                                              source_suite=original['suite_sha256'])):
                        raise RuntimeError('refusing duplicate video physics step')
                    obs, _, _, info = env.step(action)
                    ledger.mark_executed(step_id)
                    rows = _frame_rows(info['frame'], 20)
                    traces.append(action_trace, info['frame'], active)
                    for i in active:
                        metrics[i].update(rows[i])
                    if args.case_index in active:
                        qpos.append(env.sim.data.qpos[args.case_index].detach().cpu().numpy().copy())
                        qvel.append(env.sim.data.qvel[args.case_index].detach().cpu().numpy().copy())
                        root.append(env.robot.data.root_link_pos_w[args.case_index].detach().cpu().numpy().copy())
                    terminals = [int(ep['env_id']) for ep in info['episodes']
                                 if int(ep['env_id']) in active]
                    for i in terminals:
                        completed[i] = metrics[i].finish(completed=True)
                        traces.save(i, out / f'trace_{batch[i]["case_sha256"]}.npz',
                                    metrics[i].rows[:metrics[i].count])
                    account.step(terminals)
                    if account.steps % 250 == 0:
                        print(json.dumps(dict(stage='collect', steps=account.steps,
                                              active=len(account.active))), flush=True)
                mujoco.mj_saveModel(env.sim.mj_model, str(out / 'scene.mjb'))
                np.savez_compressed(out / 'poses.npz', qpos=np.asarray(qpos),
                                    qvel=np.asarray(qvel), root=np.asarray(root))
                comparisons = []
                for i, c in enumerate(batch):
                    with np.load(source / f'trace_{c["case_sha256"]}.npz') as old:
                        with np.load(out / f'trace_{c["case_sha256"]}.npz') as new:
                            equal = old.files == new.files and all(
                                np.array_equal(old[k], new[k]) for k in old.files)
                            same_shape = old['rows'].shape == new['rows'].shape
                            delta = float(np.abs(old['rows'] - new['rows']).max()) if same_shape else None
                    comparisons.append(dict(case_sha256=c['case_sha256'], all_arrays_equal=equal,
                                            grading_rows_max_abs_difference=delta,
                                            same_result=completed[i] == prior_results[i]))
                report = dict(source=str(source), source_result_sha256=sha256(result_path),
                              code_sha256=original['code_sha256'], teachers=teacher_identity(),
                              recorder_sha256=sha256(__file__), group=args.group, group_id=group_id,
                              case=selected, case_index=args.case_index,
                              original_successes=sum(r['passed'] for r in prior_results),
                              reproduced_successes=sum(r['passed'] for r in completed.values()),
                              results=[completed[i] for i in range(20)], comparisons=comparisons,
                              exact_reproduction=all(c['all_arrays_equal'] and c['same_result'] for c in comparisons),
                              diagnostic_only=True, physical_samples=account.total,
                              effective_samples=account.effective, padding_samples=account.padding,
                              ledger_before=before, ledger_after=ledger.report())
                atomic_json(out / 'recording.json', report)
                print(json.dumps(dict(stage='collected', exact=report['exact_reproduction'],
                                      successes=report['reproduced_successes'],
                                      physical_samples=account.total)), flush=True)
            finally:
                if env is not None:
                    env.close()


def render(args):
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from src.tasks.velocity.v09.video import FFmpegWriter
    from src.tasks.velocity.v10.checkpoint import atomic_json, sha256
    from src.tasks.velocity.v10.gpu_lock import gpu_execution_lock

    out = args.output_dir.resolve()
    report = json.loads((out / 'recording.json').read_text())
    case = report['case']
    result = report['results'][report['case_index']]
    with np.load(out / 'poses.npz') as archive:
        poses = {k: archive[k].copy() for k in archive.files}
    with np.load(out / f'trace_{case["case_sha256"]}.npz') as archive:
        rows = archive['rows'].copy()
        is_stairs = archive['teacher_is_stairs'].copy()
        physical_failures = [k.removeprefix('failure_') for k in archive.files
                             if k.startswith('failure_') and archive[k].any()]
    top = int(np.flatnonzero(rows[:, 16])[0])
    crossing = top + int(np.flatnonzero(rows[top:, 2] - rows[top, 2] >= 1.)[0])
    slow_start, slow_end = max(0, top - 100), min(len(rows) - 1, crossing + 100)
    width, height, fps = 1280, 720, 25
    font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font = ImageFont.truetype(font_path, 22)
    small = ImageFont.truetype(font_path, 18)
    title = ImageFont.truetype(font_path, 25)
    video = out / f'teacher_failure_{case["course"]}_{case["suite"]}_group{report["group"]:03d}_hd.mp4'
    if video.exists():
        raise FileExistsError(video)
    with gpu_execution_lock(blocking=False):
        model = mujoco.MjModel.from_binary_path(str(out / 'scene.mjb'))
        model.vis.global_.offwidth = width
        model.vis.global_.offheight = height
        model.vis.headlight.ambient[:] = .25
        model.vis.headlight.diffuse[:] = .45
        model.light_diffuse[:] *= .6
        option = mujoco.MjvOption()
        option.geomgroup[5] = 0
        terrain_y = round(float(poses['root'][0, 1]) / 12.) * 12.
        # Only the independent render model changes: other atlas tiles are hidden
        # and surfaces are colored to make the feet and route easier to inspect.
        for geom in range(model.ngeom):
            if not (model.geom(geom).name or '').startswith('terrain'):
                continue
            if abs(model.geom_pos[geom, 1] - terrain_y) > .1:
                model.geom_group[geom] = 5
            else:
                model.geom_rgba[geom] = ((.19, .25, .32, 1.) if model.geom_pos[geom, 2] < 0
                                         else (.28, .48, .64, 1.))
        data = mujoco.MjData(model)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        scene = mujoco.Renderer(model, height=height, width=width)
        writer = FFmpegWriter(video, width=width, height=height, fps=fps)
        first_meter = result['windows']['first_meter']
        phases = ('WALK', 'STAND', 'DECEL', 'HOLD', 'RESTART', 'CLIMB', 'POST_WALK')

        def frame(index, slow=False):
            row = rows[index]
            data.qpos[:] = poses['qpos'][index]
            data.qvel[:] = poses['qvel'][index]
            data.time = (index + 1) * .02
            mujoco.mj_forward(model, data)
            camera.lookat[:] = poses['root'][index] + np.array((.25, 0., -.12))
            camera.distance = 3.5 if slow else 5.0
            camera.azimuth = 90 if slow else 125
            camera.elevation = -12 if slow else -20
            scene.update_scene(data, camera=camera, scene_option=option)
            for x in (rows[top, 2], rows[top, 2] + 1.):
                mujoco.mjv_initGeom(scene.scene.geoms[scene.scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_BOX, np.array((.012, case['width'] / 2., .002)),
                    np.array((x, terrain_y, .2 * case['stairs'] + .004)),
                    np.eye(3).ravel(), np.array((1., .65, .15, .85), dtype=np.float32))
                scene.scene.ngeom += 1
            picture = Image.fromarray(scene.render()).convert('RGB')
            draw = ImageDraw.Draw(picture)
            draw.rectangle((0, 0, width, 120), fill=(15, 20, 29))
            draw.text((22, 10), f'{case["course"]} / {case["suite"]} / GROUP {report["group"]:03d}   TEACHER ADMISSION: '
                      f'{report["reproduced_successes"]}/20 PASSED (required: 18/20)', font=title, fill=(255, 178, 116))
            draw.text((22, 47), f'{case["stairs"]} stairs  |  platform W={case["width"]:.2f} m  |  '
                      f'command={case["speed"]:.2f} m/s  |  G / walk  |  case {report["case_index"]} replay',
                      font=font, fill=(235, 240, 248))
            teacher = 'S1 stairs' if is_stairs[index] else 'ETH blind'
            speed = '0.25x SLOW MOTION' if slow else '1x FULL EPISODE'
            draw.text((22, 83), f'{speed}   t={data.time:5.2f}s   {phases[int(row[0])]}   teacher: {teacher}',
                      font=font, fill=(134, 215, 247))
            in_window = top <= index <= crossing
            draw.rectangle((0, height - 108, width, height), fill=(37, 26, 20) if in_window else (15, 20, 29))
            status = ('FIRST METER AFTER TOP: QUALITY CHECK WINDOW' if in_window else
                      'Before top arrival' if index < top else 'First-meter quality already FAILED')
            draw.text((22, height - 99), status, font=font,
                      fill=(255, 190, 96) if in_window else (225, 232, 242))
            draw.text((22, height - 65), f'vx={row[4]:+.3f}  vy={row[5]:+.3f} m/s   pitch={row[9]:+.2f} deg   '
                      f'distance from top={row[2] - rows[top, 2]:+.2f} m', font=small, fill=(235, 240, 248))
            rmse_status = 'FAIL' if first_meter['rmse'] > .1 else 'PASS'
            pitch_status = 'FAIL' if first_meter['pitch_p99'] > 10. else 'PASS'
            physical_status = ', '.join(physical_failures) if physical_failures else 'no fall / no timeout'
            draw.text((22, height - 35), f'First-meter RMSE {first_meter["rmse"]:.3f}/0.100 {rmse_status}   |   '
                      f'pitch P99 {first_meter["pitch_p99"]:.2f}/10.00 {pitch_status}   |   {physical_status}',
                      font=small, fill=(255, 170, 148))
            return np.asarray(picture).copy()

        try:
            end_frame = None
            for index in range(0, len(rows), 2):
                end_frame = frame(index)
                writer.write(end_frame)
                if index == top or (index > top and index - top < 2):
                    Image.fromarray(end_frame).save(out / 'top_arrival.png')
                if index % 500 == 0:
                    print(json.dumps(dict(stage='render_full', step=index, total=len(rows))), flush=True)
            if (len(rows) - 1) % 2:
                end_frame = frame(len(rows) - 1)
                writer.write(end_frame)
            for _ in range(fps * 2):
                writer.write(end_frame)
            for index in range(slow_start, slow_end + 1):
                picture = frame(index, slow=True)
                writer.write(picture)
                writer.write(picture)
                if index == top + 10:
                    Image.fromarray(picture).save(out / 'transition_closeup.png')
                if index % 200 == 0:
                    print(json.dumps(dict(stage='render_slow', step=index, end=slow_end)), flush=True)
            validation = writer.finish()
            summary = dict(video=str(video), sha256=sha256(video), bytes=video.stat().st_size,
                           renderer_source_sha256=sha256(__file__),
                           width=width, height=height, fps=fps, frames=writer.frames,
                           duration_seconds=writer.frames / fps, top_seconds=(top + 1) * .02,
                           first_meter_end_seconds=(crossing + 1) * .02,
                           exact_reproduction=report['exact_reproduction'],
                           render_annotations='active tile only; surface colors; gold lines delimit first-meter window',
                           validation=validation, diagnostic_only=True)
            atomic_json(out / 'video.json', summary)
            print(json.dumps(summary), flush=True)
        except BaseException:
            writer.abort()
            raise
        finally:
            scene.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('collect', 'render', 'all'), default='all')
    parser.add_argument('--evaluation-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--group', type=int, default=92)
    parser.add_argument('--case-index', type=int, choices=range(20), default=0)
    parser.add_argument('--ledger', type=Path)
    parser.add_argument('--eval-limit', type=int, default=1685390840)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    os.environ.setdefault('MUJOCO_GL', 'egl')
    if args.stage in ('collect', 'all'):
        if not args.evaluation_dir or not args.ledger or args.group < 1:
            parser.error('collection requires --evaluation-dir, --ledger and a positive --group')
        collect(args)
    if args.stage in ('render', 'all'):
        render(args)


if __name__ == '__main__':
    main()
