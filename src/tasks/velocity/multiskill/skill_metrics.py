"""Small CPU reductions of action-time recovery V2 telemetry, never policy inputs."""
from __future__ import annotations

from collections import Counter

import torch

from .spec import DT

_AXES = ('vx', 'vy', 'yaw_rate')


class _Gait:
    """Episode-local contact history persists across rollouts, never physical resets."""

    def __init__(self, n):
        self.support = torch.zeros(n, 4, dtype=torch.bool)
        self.last_landing = torch.zeros_like(self.support)
        self.has_lifted = torch.zeros(n, dtype=torch.bool)

    def update(self, step, support):
        reset = step == 1
        self.support[reset] = False
        self.last_landing[reset] = False
        self.has_lifted[reset] = False
        lift = (self.support & ~support).any(1) & ~self.has_lifted
        self.has_lifted |= lift
        landing = support & ~self.support
        # A different previously airborne foot touched down, after a prior
        # landing. Multiple contacts within one control tick count once.
        alternating = (landing & ~self.last_landing).any(1) & self.last_landing.any(1)
        touched = landing.any(1)
        self.last_landing[touched] = landing[touched]
        self.support.copy_(support)
        return lift, alternating


class SkillMeasurements:
    """Keep only skill IDs and sums. Reuse the CPU task-reward matrix each step."""

    def __init__(self, env, total):
        if not hasattr(env, '_v2_gait_metrics'):
            env._v2_gait_metrics = _Gait(env.num_envs)
        self.gait = env._v2_gait_metrics
        self.v3 = getattr(env, 'training_profile', None) == 'recovery-v3'
        self.env = env
        self.support_sums = Counter()
        self.dimensions = {}
        self.ids = torch.empty(total, dtype=torch.long)
        self.index = {}
        self.rows = {}
        self.sums = {}

    def snapshot(self, start, cases):
        if self.v3:
            labels = []
            for case, state in zip(cases, self.env.states, strict=True):
                terrain = case['terrain']
                ground = f"{terrain['kind']}:{terrain['amplitude']}:{terrain['slope_deg']}"
                segment = state.phase
                speed = case['speed_band']
                if case['role'] == 'TRANSITION':
                    segment = 'ramp' if state.in_ramp else f'hold{state.segment_index}'
                    speed = 'ramp' if state.in_ramp else ','.join(f'{x:g}' for x in state.command)
                fields = (case['role'], case['direction'], speed, case['variant'], ground, segment)
                label = '|'.join(map(str, fields))
                if label not in self.dimensions:
                    self.dimensions[label] = dict(zip(('role', 'direction', 'speed_band', 'variant',
                                                       'terrain', 'segment'), fields, strict=True))
                labels.append(label)
        else:
            labels = [c.get('skill', c['task']) for c in cases]
        for label, n in Counter(labels).items():
            if label not in self.index:
                self.index[label] = len(self.index)
                self.rows[label] = dict(physical_samples=0, completed=0, successful=0,
                    task_completed=0, physical_failure=0, timeout=0, termination_reasons=Counter(), level_samples=Counter())
            self.rows[label]['physical_samples'] += n
        ids = self.ids[start:start + len(cases)]
        ids.copy_(torch.tensor([self.index[s] for s in labels], dtype=torch.long))
        for (label, level), n in Counter((s, c.get('skill_level', 0)) for s, c in zip(labels, cases, strict=True)).items():
            self.rows[label]['level_samples'][level] += n
        return labels, ids

    def add(self, snapshot, info, values, reward_keys):
        labels, ids = snapshot
        frame = info['frame']
        step = torch.as_tensor(info['metadata']['control_step'], dtype=torch.long) + 1
        # The terminal observation is taken before automatic reset. Its first
        # four privileged contact bits are the unfiltered physical contacts.
        contacts = info['terminal_observation']['privileged'][:, 3:7]
        support = frame['safe_support']
        contact_data = torch.cat((contacts, support, frame['foot_tangent_speed'],
                                  frame['stable'][:, None], frame['in_ramp'][:, None]), dim=1).cpu().double()
        if self.v3:
            supported = torch.bincount(ids, weights=frame['valid_support'].cpu().double(), minlength=len(self.index))
            for label, index in self.index.items():
                self.support_sums[label] += int(supported[index])
        lift, alternating = self.gait.update(step, contact_data[:, :4].bool())
        safe = contact_data[:, 4:8]
        slip = (safe * contact_data[:, 8:12]).sum(1)
        # A single global signed mean hides opposing commands. Accumulate
        # requested distances and signed actual progress independently per axis.
        command, velocity = values[:, :3], values[:, 3:6]
        progress = torch.cat((command.abs(), velocity * command.sign()), dim=1) * DT
        early = (step <= 100)[:, None]
        starts = values[:, 9 + reward_keys.index('start_event')] > 0
        gait = torch.stack((lift, lift * step * DT, alternating, safe.sum(1), slip,
                            contact_data[:, 12], safe.all(1), starts), dim=1)
        # BACKWARD includes a forward plateau and an incoming ramp. Keep all
        # terms for the full lesson and report the reverse plateau separately.
        reverse = (command[:, 0] < 0) & ~contact_data[:, 13].bool()
        plateau = torch.stack((reverse, reverse * velocity[:, 0]), dim=1)
        packed = torch.cat((values, gait, progress * early, progress * ~early, plateau), dim=1)
        sums = packed.new_zeros((len(self.index), packed.shape[1]))
        sums.index_add_(0, ids, packed)
        for label, i in self.index.items():
            if label not in self.sums:
                self.sums[label] = sums[i].clone()
            else:
                self.sums[label] += sums[i]
        self.reward_keys = reward_keys
        for episode in info.get('episodes', ()):
            row = self.rows[labels[episode['env_id']]]
            row['completed'] += 1
            row['successful'] += int(episode['success'])
            for key in ('task_completed', 'physical_failure', 'timeout'):
                row[key] += int(episode[key])
            row['termination_reasons'].update(episode['reasons'])
            for segment in episode['segments']:
                if segment['phase'] in ('STAND', 'HOLD') and segment['established_at'] is not None:
                    row['established_count'] = row.get('established_count', 0) + 1
                    row['established_sum_s'] = row.get('established_sum_s', 0.) + segment['established_at'] * DT

    def publish(self, rollout):
        rollout.update(skill_ids=self.ids, skill_names=tuple(self.index))
        end = 9 + len(self.reward_keys)
        for name, row in self.rows.items():
            n = row['physical_samples']
            if self.v3:
                row.update(self.dimensions[name], valid_support_fraction=self.support_sums[name] / n)
            total = self.sums[name]
            means = total / n
            row['mean_command'] = dict(zip(_AXES, means[:3].tolist(), strict=True))
            row['mean_actual_velocity'] = dict(zip(_AXES, means[3:6].tolist(), strict=True))
            row['velocity_rmse'] = dict(zip(_AXES, means[6:9].sqrt().tolist(), strict=True))
            row['mean_reward_terms'] = dict(zip(self.reward_keys, means[9:end].tolist(), strict=True))
            row['reward_sum'] = float(total[9:end].sum())
            row['reward_per_second'] = row['reward_sum'] / (n * DT)
            lift, time, alternating, feet, slip, stable, four, starts = total[end:end+8].tolist()
            row.update(start_events=int(starts), first_lift_count=int(lift), first_lift_mean_s=time / lift if lift else None,
                       alternating_touchdowns_hz=alternating / (n * DT),
                       supported_foot_slip_mps=slip / feet if feet else None,
                       stable_fraction=stable / n, four_support_fraction=four / n)
            count = row.get('established_count', 0)
            row['established_mean_s'] = row.pop('established_sum_s') / count if count else None
            row['termination_reasons'] = dict(row['termination_reasons'])
            row['level_samples'] = dict(row['level_samples'])
            if name == 'BACKWARD':
                samples, vx = total[-2:].tolist()
                row['target_samples'] = int(samples)
                row['target_mean_vx'] = vx / samples if samples else None
            early, late = total[end+8:-2].reshape(2, 6)
            for key, totals in (('first_2s', early), ('after_2s', late), ('all', early + late)):
                request, actual = totals[:3].tolist(), totals[3:].tolist()
                row[key] = {axis: dict(requested=d, actual=a, completion=a/d if d > 1e-8 else None)
                            for axis, d, a in zip(_AXES, request, actual, strict=True)}
        return self.rows
