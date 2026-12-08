"""Causal task clocks; skill boundaries never reset a continuous route."""
from __future__ import annotations

from copy import deepcopy
from enum import StrEnum
import math

from .geometry import support_bands
from .curriculum_v2 import motion_at

DT = .02


class Phase(StrEnum):
    WALK = 'WALK'
    STAND = 'STAND'
    CLIMB = 'CLIMB'
    APPROACH = 'APPROACH'
    POST_WALK = 'POST_WALK'
    DECEL = 'DECEL'
    HOLD = 'HOLD'
    DOWN = 'DOWN'
    RETURN = 'RETURN'
    RESTART = 'RESTART'


PHASES = tuple(p.value for p in Phase)
MOVING_PHASES = ('WALK', 'CLIMB', 'APPROACH', 'POST_WALK', 'DOWN', 'RETURN', 'RESTART')


class TaskState:
    def __init__(self, case):
        self.case = deepcopy(case)
        self.task = case['task']
        self.N = int(case['terrain'].get('N', 0))
        self.front = self.N*float(case['terrain'].get('run', .2))
        self.initial_command = list(case.get('command', (case.get('speed', .3), 0., 0.)))
        self.command = self.initial_command.copy()
        self.request = self.command.copy()
        self.phase = ('CLIMB' if self.task == 'UP' else 'DOWN' if self.task == 'DOWN' else
                      'APPROACH' if self.task == 'CHAIN' else 'STAND' if self.task == 'STAND' else 'WALK')
        if self.phase == 'STAND':
            self.command = self.request = [0., 0., 0.]
        self.step = self.phase_steps = 0
        self.done = False
        self.top_count = self.bottom_count = 0
        self.top_latched = self.bottom_latched = False
        self.band_next = 0
        self.bands = support_bands(self.N) if self.N else ()
        self.bottom_seen = [-10**9]*4
        self.segment_x = float(case.get('spawn_x', 0.))
        self.hold_index = 0
        self.hold_destination = None
        self.brake_command = None
        self.down_start_x = None
        self.down_start_step = None
        self.max_steps = int(case['max_steps'])
        self.episode_steps = 1000
        self.segment_index = 0
        self.in_ramp = False
        self.motion_segments = None
        if (case.get('suite') == 'train' and case.get('training_profile') in ('recovery-v1', 'recovery-v2', 'recovery-v3')
                and self.task in ('FLAT', 'ROUGH', 'STAND')
                and 'training_episode_steps' in case):
            self.episode_steps = case['training_episode_steps']
            if type(self.episode_steps) is not int or not 1 <= self.episode_steps <= self.max_steps:
                raise ValueError('training episode length must fit the case step budget')

            if case['training_profile'] in ('recovery-v2', 'recovery-v3') and self.task in ('FLAT','ROUGH'):
                self.motion_segments = self.case.get('motion_segments')

    def _enter(self, phase, x, command=None):
        if phase not in PHASES:
            raise ValueError(f'unknown phase {phase!r}, task={self.task}, step={self.step}')
        self.phase, self.phase_steps, self.segment_x = phase, 0, float(x)
        if command is not None:
            self.command = list(command)
            self.request = list(command)

    def _stop(self, x, destination):
        self.hold_destination = destination
        self.hold_index += 1
        self.brake_command = self.command.copy()
        if self.case.get('stop_mode') == 'ramp_2s':
            self._enter('DECEL', x)
            self.request = [0., 0., 0.]
        else:
            self._enter('HOLD', x, [0., 0., 0.])

    def _start_down(self, x):
        self._enter('DOWN', x, [float(self.case['down_speed']), 0., 0.])
        self.down_start_x, self.down_start_step = float(x), self.step
        self.band_next = self.bottom_count = 0
        self.bottom_seen = [-10**9]*4

    def _down_event(self, row):
        observed = {int(k) for k in row.get('support_tread_index', ()) if int(k) > 0}
        # One physical frame can contain feet in consecutive bands.  Consume
        # only nonempty bands in descending order, never skip an absent one.
        while self.band_next < len(self.bands) and observed.intersection(self.bands[self.band_next]):
            self.band_next += 1
        for foot, contact in enumerate(row.get('foot_bottom_contact', (False,)*4)):
            if contact:
                self.bottom_seen[foot] = self.step
        feet = row.get('foot_position_local', ((1., 0., 0.),)*4)
        condition = (float(row['position'][0]) <= -.8 and all(float(p[0]) < 0. for p in feet)
                     and sum(bool(x) for x in row.get('foot_bottom_contact', ())) >= 2
                     and all(self.step-t <= 50 for t in self.bottom_seen)
                     and self.band_next == len(self.bands)
                     and abs(float(row.get('yaw', 0.))) <= math.radians(30.))
        self.bottom_count = self.bottom_count+1 if condition else 0
        return self.bottom_count >= 5

    def advance(self, row):
        if self.done:
            raise RuntimeError('completed task must be reset before advancing')
        self.step += 1
        self.phase_steps += 1
        x = float(row['position'][0])
        failure = bool(row.get('failure', False))
        timeout = top = bottom = finished = stop_event = False
        descent_band_reward = 0.
        old_phase = self.phase
        if self.phase in ('CLIMB',):
            self.top_count = self.top_count+1 if row.get('top_condition', False) else 0
            if self.top_count >= 2 and not self.top_latched:
                top = self.top_latched = True
                if self.task == 'UP':
                    finished = True
                else:
                    self._enter('POST_WALK', x, self.initial_command)
            elif x > self.front+1. and not self.top_latched:
                failure = True
        elif self.phase == 'DOWN':
            previous_band = self.band_next
            descent_distance = self.segment_x - x
            if abs(float(row.get('yaw', 0.))) > math.radians(30.):
                failure = True
            if self._down_event(row) and not self.bottom_latched:
                bottom = self.bottom_latched = True
                if self.task == 'DOWN':
                    finished = True
                else:
                    self._enter('RETURN', x)
            if (self.down_start_step is not None and self.step-self.down_start_step >= 400
                    and self.down_start_x-x < .6):
                failure = True
            if descent_distance >= .1 and self.band_next > previous_band:
                descent_band_reward = (self.band_next-previous_band) / len(self.bands)
        elif self.phase == 'APPROACH':
            aligned = abs(float(row['position'][1])) <= .05 and abs(float(row.get('yaw', 0.))) <= math.radians(5.)
            if x >= -.8 and aligned:
                self._enter('CLIMB', x, self.initial_command)
            elif x >= 0. and not aligned:
                failure = True
        elif self.phase == 'POST_WALK':
            if x >= self.front+1.2:
                self._stop(x, 'DOWN')
        elif self.phase == 'RETURN':
            if x <= -12.:
                self._stop(x, 'FINISH')
        elif self.phase == 'WALK':
            if self.task == 'STOP' and self.phase_steps >= 500:
                self._stop(x, 'RESTART')
            elif self.task in ('FLAT', 'ROUGH') and self.phase_steps >= self.episode_steps:
                finished = True
            elif self.motion_segments:
                self.segment_index, self.in_ramp, cmd = motion_at(
                    self.motion_segments, self.segment_index, self.phase_steps)
                self.command = list(cmd)
                self.request = self.command.copy()
            elif (self.case.get('suite') == 'train' and self.task in ('FLAT', 'ROUGH')
                  and self.phase_steps % 200 == 0):
                schedule = self.case.get('command_schedule', [])
                index = self.phase_steps//200
                if index < len(schedule):
                    self.command = list(schedule[index])
                    self.request = self.command.copy()
        elif self.phase == 'DECEL':
            if self.phase_steps >= 100:
                self._enter('HOLD', x, [0., 0., 0.])
            else:
                self.command = [c*(1-self.phase_steps/100) for c in self.brake_command]
                self.request = [0., 0., 0.]
        elif self.phase in ('HOLD', 'STAND'):
            if self.phase_steps >= self.episode_steps:
                stop_event = True
                if self.phase == 'STAND' or self.hold_destination == 'FINISH':
                    finished = True
                elif self.hold_destination == 'DOWN':
                    self._start_down(x)
                else:
                    self._enter('RESTART', x, self.initial_command)
        elif self.phase == 'RESTART' and self.phase_steps >= 250:
            finished = True
        if not finished and self.step >= self.max_steps:
            timeout = True
        # Per-moving-segment time budgets stop an indefinitely stalled chain.
        if self.task == 'CHAIN' and self.phase == old_phase and old_phase in MOVING_PHASES:
            targets = dict(APPROACH=-.8, CLIMB=self.front+.8,
                           POST_WALK=self.front+1.2, DOWN=-.8, RETURN=-12.)
            target = targets.get(old_phase)
            if target is not None:
                speed = max(abs(self.command[0]), .01)
                limit = math.ceil((abs(target-self.segment_x)/speed+15.)/DT)
                timeout |= self.phase_steps >= limit
        failure |= timeout
        if failure:
            finished = top = bottom = stop_event = False
        self.done = bool(finished or failure)
        return dict(done=self.done, success=bool(finished), failure=bool(failure), timeout=bool(timeout),
                    top_event=bool(top), bottom_event=bool(bottom), stop_event=bool(stop_event),
                    descent_band_reward=0. if failure else descent_band_reward,
                    support_band_index=self.band_next-1)

    def state_dict(self):
        return deepcopy(self.__dict__)
