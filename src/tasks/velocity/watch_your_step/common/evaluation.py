"""Independent, constant-memory physical graders and immutable evaluation.

The scorer consumes action-time commands and post-action measurements.  It
does not trust a training episode's success bit, discard failed episodes, or
select a model on the final suite.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import copy
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import time
import uuid

import numpy as np

from ..budget import EVALUATION_LIMIT
from . import cases
from .gait import GaitBatch, gait_case
from .physical_utils import motion_at

PROTOCOL = 'a2-watch-your-step-grader-v1'
DT = .02
PHASES = ('WALK','STAND','CLIMB','APPROACH','POST_WALK','DECEL','HOLD',
          'DOWN','RETURN','RESTART')
MOVING_PHASES = ('WALK','APPROACH','POST_WALK','RETURN','RESTART')


def wilson_interval(successes, denominator, z=1.959963984540054):
    if denominator <= 0 or not 0 <= successes <= denominator:
        raise ValueError('invalid binomial counts')
    p = successes/denominator
    d = 1+z*z/denominator
    center = (p+z*z/(2*denominator))/d
    radius = z*math.sqrt(p*(1-p)/denominator+z*z/(4*denominator**2))/d
    return [0. if successes==0 else max(0.,center-radius),
            1. if successes==denominator else min(1.,center+radius)]


def _array(row,key,shape,*,default=None):
    if key not in row:
        if default is None:
            raise ValueError(f'missing physical trace field: {key}')
        value = default
    else:
        value = row[key]
    result = np.asarray(value,dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f'invalid physical trace {key}: expected {shape}')
    return result


def _scalar(row,key,default=None):
    if key not in row and default is None:
        raise ValueError(f'missing physical trace field: {key}')
    value = float(row.get(key,default))
    if not math.isfinite(value):
        raise ValueError(f'nonfinite physical trace {key}')
    return value


def support_bands(n):
    """High-to-low nonempty tread-ID bands, with remainder at the high end."""
    if type(n) is not int or n < 1:
        raise ValueError('positive stair count required')
    k = min(3,n)
    base,remainder = divmod(n,k)
    ids = list(range(n,0,-1)); result=[]; offset=0
    for i in range(k):
        size = base + (i<remainder)
        result.append(tuple(ids[offset:offset+size])); offset += size
    return tuple(result)


class EpisodeMetrics:
    """Streaming independent grader; memory is bounded per environment."""
    def __init__(self,case):
        self.case = copy.deepcopy(case)
        self.training_lesson = False
        self.short_stop = cases.short_training_stop(case)
        self.expected_steps = 300 if self.short_stop else 1000
        self.motion_segments = None
        self.start_window = None
        self.start_step = None
        self.motion_index = 0
        self.hold_warmup_steps = self.expected_steps // 2
        self.hold_scoring_steps = self.expected_steps - self.hold_warmup_steps
        self.count = 0
        self.reasons = set()
        self.invalid = set()
        self.segments = []
        self.segment = None
        self.previous_position = np.array([case.get('spawn_x',0.),case.get('spawn_y',0.),0.])
        self.planar_bad = 0
        self.top_x = self.post_end_x = None
        self.restart_distance = 0.
        self.top_seen = False
        self.bottom_seen = False
        self.bottom_x = self.return_end_x = None
        self.landing_contact = False
        self.slip_sum = self.support_samples = 0
        self.last_phase = None
        terrain = case['terrain']
        front = terrain['N']*terrain['run'] + terrain.get('landing_length', 0.)
        self.exit_x = 2*front+14. if terrain.get('through') else None
        self.band_next = 0
        self.bands = support_bands(int(case['terrain']['N'])) if case['task'] in ('DOWN','CHAIN') else ()
        self.bottom_last = np.full(4,-100000,dtype=np.int64)
        self.bottom_streak = 0
        self.last_top = False
        self.physical_failure = False
        self.timeout = False
        self.task_completed = None
        self.finished = None

    def _enter(self,phase):
        self._close_segment()
        self.segment = dict(phase=phase,count=0,scored=0,error_xy2=0.,error_yaw2=0.,
            actual=np.zeros(3),requested=np.zeros(3),turn_origin=None,turn_drift=0.,
            abs_pitch_sum=0.,abs_roll_sum=0.,max_abs_pitch_deg=0.,max_abs_roll_deg=0.,
            stable_streak=0,stable_bits=0,bad_bits=0,established_at=None,anchor=None,mean_speed_sum=0.,
            tangent_sum=0.,four_support=0,hold_scored=0,last_command=None,
            command_zero=True,command_match=True,max_drift=0.,down_start=None,
            direction_verified=False)
        if phase in ('HOLD','STAND'):
            self.segment.update(bad_counts={},first_bad_at={},continuity_failed_at=None)

    def _close_segment(self):
        s=self.segment
        if s is None:return
        phase=s['phase']
        if s['count']:
            s['mean_abs_pitch_deg']=s.pop('abs_pitch_sum')/s['count']
            s['mean_abs_roll_deg']=s.pop('abs_roll_sum')/s['count']
        if phase in MOVING_PHASES:
            minimum = 10 if phase=='POST_WALK' else 25 if self.motion_segments else 50
            if s['scored'] < minimum:
                self.reasons.add(f'missing_motion_window:{phase}')
            else:
                s['rmse_xy']=math.sqrt(s['error_xy2']/s['scored'])
                s['rmse_yaw']=math.sqrt(s['error_yaw2']/s['scored'])
                if s['rmse_xy'] > .10+1e-9 or s['rmse_yaw'] > .15+1e-9:
                    self.reasons.add(f'motion_tracking:{phase}')
                nonzero=s['requested']>1e-6
                if np.any(s['actual'][nonzero]+1e-8 < .8*s['requested'][nonzero]):
                    self.reasons.add(f'missing_directional_motion:{phase}')
                if s['turn_drift']>.2+1e-9:
                    self.reasons.add(f'turn_drift:{phase}')
        if phase in ('HOLD','STAND'):
            if s['count']!=self.expected_steps:self.reasons.add('hold_duration')
            if s['established_at'] is None or s['established_at']>min(150,self.hold_warmup_steps):
                self.reasons.add('late_stabilization')
            if not s['command_zero']:self.reasons.add('hold_nonzero_command')
            if s['hold_scored']!=self.hold_scoring_steps:self.reasons.add('missing_hold_window')
            elif (s['mean_speed_sum']/self.hold_scoring_steps>.05+1e-9 or s['tangent_sum']/self.hold_scoring_steps>.05+1e-9
                  or s['four_support']/self.hold_scoring_steps<.90-1e-9):
                self.reasons.add('hold_mean_quality')
        if phase=='DECEL' and s['count']!=100:self.reasons.add('decel_duration')
        if not s['command_match']:self.reasons.add(f'command_timing:{phase}')
        summary={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in s.items()}
        self.segments.append(summary)
        self.segment=None

    def update(self,row):
        if self.finished is not None:
            raise RuntimeError('cannot append to finished episode metrics')
        self.count += 1
        if self.count > int(self.case['max_steps']):
            self.invalid.add('trace_exceeds_case_bound')
        try:
            self._update(row)
        except (ValueError,TypeError,KeyError,IndexError,OverflowError) as error:
            self.invalid.add(type(error).__name__+':'+str(error))

    def _update(self,row):
        phase=row.get('phase')
        if phase not in PHASES:raise ValueError(f'unknown action-time phase {phase!r}')
        if self.motion_segments:
            # One assessment per plateau. Verify even the unscored ramp commands
            # against the episode schedule, rather than trusting a phase flag.
            index, _, target = motion_at(self.motion_segments, self.motion_index, self.count-1)
            if index != self.motion_index:
                self._close_segment()
                self.motion_index = index
        if self.segment is None or self.segment['phase']!=phase:
            self._enter(phase)
            if self.motion_segments:
                self.segment['segment_index'] = self.motion_index
        s=self.segment;s['count']+=1
        c=_array(row,'command',(3,))
        request=_array(row,'request',(3,),default=c)
        p=_array(row,'position',(3,))
        vw=_array(row,'v_world',(3,))
        omega=_array(row,'angular_velocity',(3,))
        yaw=_scalar(row,'action_yaw')
        co,si=math.cos(yaw),math.sin(yaw)
        vb=np.array([co*vw[0]+si*vw[1],-si*vw[0]+co*vw[1]])
        delta=p-self.previous_position
        db=np.array([co*delta[0]+si*delta[1],-si*delta[0]+co*delta[1]])
        yaw_rate=_scalar(row,'yaw_rate',omega[2])
        roll=_scalar(row,'roll_deg');pitch=_scalar(row,'pitch_deg')
        support=_array(row,'safe_support',(4,)).astype(bool)
        tangent=_array(row,'foot_tangent_speed',(4,))
        clearance=_scalar(row,'clearance')
        if support.any():
            self.slip_sum += float(tangent[support].sum())
            self.support_samples += int(support.sum())
        self.last_phase = phase
        speed=float(np.linalg.norm(vw)); angular=float(np.linalg.norm(omega))
        rough=self.case['terrain']['kind'] in ('rough','slope') or bool(row.get('on_rough',False))
        relative=_array(row,'relative_attitude_deg',(2,),default=(roll,pitch))
        s['abs_pitch_sum']+=abs(pitch)
        s['abs_roll_sum']+=abs(roll)
        s['max_abs_pitch_deg']=max(s['max_abs_pitch_deg'],abs(pitch))
        s['max_abs_roll_deg']=max(s['max_abs_roll_deg'],abs(roll))
        bad_roll=abs(roll)>10.+1e-7
        bad_pitch=abs(pitch)>10.+1e-7
        if rough:
            bad_roll=abs(relative[0])>10.+1e-7 or abs(roll)>20.+1e-7
            bad_pitch=abs(relative[1])>10.+1e-7 or abs(pitch)>20.+1e-7
        low=clearance < (.28 if rough else .30)-1e-7
        pose_ok=not (bad_roll or bad_pitch or low)
        zero=bool(np.max(np.abs(c))<=1e-7 and np.max(np.abs(request))<=1e-7)
        stable=bool(zero and speed<=.05+1e-9 and angular<=.25+1e-9 and pose_ok
                    and support.all() and tangent.mean()<=.05+1e-9)
        self.physical_failure |= bool(row.get('physical_failure',row.get('failure',False)))
        self.timeout |= bool(row.get('timeout',False))
        if 'task_completed' in row:
            self.task_completed=bool(row['task_completed'])
        if self.physical_failure or self.timeout:
            self.reasons.add('terminal_failure')
        if self.timeout:
            self.reasons.add('timeout')
        for key in ('contact_overflow','nonfinite','engineering_invalid'):
            if bool(row.get(key,False)):self.invalid.add(key)
        top=bool(row.get('top_event',False));self.top_seen |= top;self.last_top=top
        if self.case['task']=='UP' and (phase=='CLIMB' or not self.case.get('post_walk_m')):
            if phase!='CLIMB':self.reasons.add('phase_order')
            if abs(c[0]-self.case['command'][0])>1e-6 or np.max(np.abs(c[1:]))>1e-6:
                self.reasons.add('command_timing:CLIMB')
            planar=bool(row.get('planar',False))
            self.planar_bad=self.planar_bad+1 if planar and abs(pitch)>15 else 0
            if self.planar_bad>=10:self.reasons.add('continuous_pitch_violation')
        if self.case.get('post_walk_m') and top:
            self.top_x = float(p[0])
        if self.case.get('post_walk_m') and phase=='POST_WALK':
            s['command_match'] &= bool(np.allclose(c,self.case['command'],atol=1e-6,rtol=0))
            if not pose_ok:
                self.reasons.add('unstable_platform_walk')
            self.post_end_x = float(p[0])
        if phase=='RESTART':
            self.restart_distance += float(db[0] if self.case['task']=='STOP' and self.case['terrain']['kind']!='platform' else delta[0])
        if phase in MOVING_PHASES:
            # New motion commands are yaw-frame horizontal velocities.  Use the
            # action-time frame for both velocity errors and integrated progress.
            warmup = 0 if phase=='POST_WALK' or self.case['terrain'].get('landing_length') else 100
            if self.motion_segments:
                segment = self.motion_segments[self.motion_index]
                warmup = segment['hold_start']-segment['start']+25
            if self.start_window is not None and self.count <= 100 and self.start_step is None:
                # Measure the first supported start independently of the policy
                # and reward buffers. Leave the original 900 scored steps intact.
                axis = int(np.argmax(np.abs(c)))
                projected = float(np.sign(c[axis]) * (db[axis] if axis < 2 else yaw_rate*DT))
                supported = bool(support.any() and tangent[support].mean() <= .10)
                self.start_window.append((projected if supported else min(0., projected), supported))
                if (len(self.start_window) == 15 and supported and not self.physical_failure and not self.timeout
                        and sum(ok for _, ok in self.start_window) >= 12
                        and sum(d for d, _ in self.start_window) >= .30 * abs(c[axis]) * DT * 15):
                    self.start_step = self.count
            if s['count']>warmup:
                s['scored']+=1
                s['error_xy2']+=float(np.square(vb-c[:2]).sum())
                s['error_yaw2']+=(yaw_rate-c[2])**2
                s['requested']+=np.abs(c)*DT
                s['actual'][:2]+=np.sign(c[:2])*db
                s['actual'][2]+=np.sign(c[2])*yaw_rate*DT
                if np.linalg.norm(c[:2])<=1e-7 and abs(c[2])>1e-7:
                    if s['turn_origin'] is None:s['turn_origin']=self.previous_position[:2].copy()
                    s['turn_drift']=max(s['turn_drift'],float(np.linalg.norm(p[:2]-s['turn_origin'])))
                else:
                    s['turn_origin']=None
            if self.motion_segments:
                s['command_match'] &= bool(np.allclose(c,target,rtol=0,atol=1e-6)
                                           and np.allclose(request,target,rtol=0,atol=1e-6))
            elif self.case['task'] in ('FLAT','ROUGH') and not self.case.get('resample_commands',False):
                s['command_match'] &= bool(np.allclose(c,self.case['command'],rtol=0,atol=1e-6))
            if self.case['task']=='STOP':
                s['command_match'] &= bool(np.allclose(c,self.case['pre_command'],rtol=0,atol=1e-6))
        if phase=='DECEL':
            prior=next((x for x in reversed(self.segments) if x['phase'] in MOVING_PHASES),None)
            pre=np.asarray(prior['last_command'] if prior else self.case.get('pre_command',self.case['command']))
            expected=pre*(1-(s['count']-1)/100)
            s['command_match'] &= bool(np.allclose(c,expected,rtol=0,atol=1e-6) and np.max(np.abs(request))<=1e-7)
        if phase in ('HOLD','STAND'):
            s['command_zero'] &= zero
            s['stable_streak']=s['stable_streak']+1 if stable else 0
            # Bounded rolling windows at 50 Hz.
            s['stable_bits']=((s['stable_bits']<<1)|int(stable)) & ((1<<25)-1)
            if s['established_at'] is None and s['count']>=25 and s['stable_bits'].bit_count()>=22:
                s['established_at']=s['count'];s['anchor']=p[:2].copy()
            if s['established_at'] is not None:
                drift=float(np.linalg.norm(p[:2]-s['anchor']))
                s['max_drift']=max(s['max_drift'],drift)
                violations=dict(speed=speed>.10+1e-9,angular=angular>.25+1e-9,roll=bad_roll,
                                pitch=bad_pitch,clearance=low,support=support.sum()<3,drift=drift>.10+1e-9)
                bad=any(violations.values())
                if bad:
                    for name,flag in violations.items():
                        if flag:
                            s['bad_counts'][name]=s['bad_counts'].get(name,0)+1
                            s['first_bad_at'].setdefault(name,s['count'])
                s['bad_bits']=((s['bad_bits']<<1)|int(bad)) & ((1<<50)-1)
                if s['bad_bits'].bit_count()>5:
                    self.reasons.add('hold_continuity')
                    if s['continuity_failed_at'] is None:s['continuity_failed_at']=s['count']
            if s['count']>self.hold_warmup_steps:
                s['hold_scored']+=1;s['mean_speed_sum']+=speed
                s['tangent_sum']+=float(tangent[support].mean()) if support.any() else float(tangent.mean())
                s['four_support']+=bool(support.all())
        if phase=='DOWN' or (self.case['task']=='CHAIN' and phase=='RETURN'):
            expected=(self.case['down_speed'],0.,0.) if self.case['task']=='CHAIN' else self.case['command']
            s['command_match'] &= bool(np.allclose(c,expected,rtol=0,atol=1e-6)
                                      and np.allclose(request,expected,rtol=0,atol=1e-6))
        if phase=='DOWN':
            down_x = p[0] if self.exit_x is None else self.exit_x-p[0]
            if s['down_start'] is None:s['down_start']=float(down_x)
            if s['down_start']-down_x>=.6-1e-8:s['direction_verified']=True
            if self.case['task']=='CHAIN' and s['count']>=400 and not s['direction_verified']:
                self.reasons.add('reverse_start_deadline')
            yaw_error=_scalar(row,'yaw_error',row.get('yaw',yaw))
            if abs(math.atan2(math.sin(yaw_error),math.cos(yaw_error)))>math.radians(30)+1e-8:
                self.reasons.add('descent_heading' if self.exit_x is not None else 'not_backward_descent')
            tids=_array(row,'support_tread_index',(4,)).astype(int)
            # Simultaneous feet can support adjacent bands; never skip a band
            # without a real current contact merely because a later band exists.
            while self.band_next<len(self.bands) and np.isin(tids,self.bands[self.band_next]).any():
                self.band_next+=1
            feet=_array(row,'foot_position_local',(4,3))
            ground=_array(row,'foot_bottom_contact',(4,)).astype(bool)
            self.bottom_last[ground]=self.count
            feet_x = feet[:,0] if self.exit_x is None else self.exit_x-feet[:,0]
            endpoint=(down_x<=-.8+1e-7 and (feet_x<0).all() and ground.sum()>=2
                      and (self.count-self.bottom_last<=50).all() and self.band_next==len(self.bands))
            self.bottom_streak=self.bottom_streak+1 if endpoint else 0
            if self.bottom_streak >= 5 and not self.bottom_seen:
                self.bottom_x = float(p[0])
            self.bottom_seen |= self.bottom_streak>=5
            terrain = self.case['terrain']
            if terrain.get('landing_length'):
                split = terrain.get('first_steps') or terrain['N']//2
                left = split*terrain['run']
                if left+.3 <= down_x <= left+terrain['landing_length']-.3 and split in tids:
                    self.landing_contact = True
            if bool(row.get('bottom_event',False)) and not self.bottom_seen:
                self.reasons.add('unverified_bottom_event')
        if phase=='RETURN' and self.case.get('bottom_walk_m'):
            self.return_end_x = float(p[0])
        if phase=='CLIMB' and self.case['task']=='CHAIN' and s['count']==1 and (not self.case.get('bottom_walk_m') or (self.segments and self.segments[-1]['phase']=='APPROACH')):
            lateral=_scalar(row,'route_lateral',p[1])
            error=_scalar(row,'yaw_error',row.get('yaw',yaw))
            if abs(lateral)>.05+1e-7 or abs(error)>math.radians(5)+1e-7:
                self.reasons.add('unaligned_stair_entry')
        s['last_command']=c.copy()
        self.previous_position=p.copy()

    def finish(self,*,completed):
        if self.finished is not None:return copy.deepcopy(self.finished)
        self._close_segment()
        # New frames carry the task clock's verdict before quality grading.
        # Older trace producers provide only the caller's completion flag.
        if self.task_completed is not None:
            completed=self.task_completed
        completed=bool(completed and not self.physical_failure and not self.timeout)
        if not self.count or not completed:self.reasons.add('incomplete_task')
        phases=[s['phase'] for s in self.segments]
        task=self.case['task'];mode=self.case.get('stop_mode','none')
        ramp=['DECEL'] if mode=='ramp_2s' else []
        expected={'UP':['CLIMB'],'DOWN':['DOWN'],'FLAT':['WALK'],'ROUGH':['WALK'],
                  'STAND':['STAND'],'STOP':['WALK']+ramp+['HOLD','RESTART'],
                  'CHAIN':['APPROACH','CLIMB','POST_WALK']+ramp+['HOLD','DOWN','RETURN']+ramp+['HOLD']}[task]
        if self.case.get('post_walk_m'):
            flights = ['APPROACH','CLIMB','WALK','CLIMB'] if self.case['terrain'].get('landing_length') else ['CLIMB']
            expected = flights+['POST_WALK']+ramp+['HOLD']
            if self.case.get('restart_m'):
                expected += ['RESTART']
            if (self.top_x is None or self.post_end_x is None
                    or self.post_end_x-self.top_x < self.case['post_walk_m']-1e-5):
                self.reasons.add('insufficient_platform_walk')
        if self.case.get('bottom_walk_m'):
            descent = ['DOWN','RETURN']+ramp+['HOLD']
            expected = expected+descent if task=='CHAIN' else descent
            sign = 1 if self.exit_x is not None else -1
            if (self.bottom_x is None or self.return_end_x is None
                    or sign*(self.return_end_x-self.bottom_x) < self.case['bottom_walk_m']-1e-5):
                self.reasons.add('insufficient_bottom_walk')
            if self.case['terrain'].get('landing_length') and not self.landing_contact:
                self.reasons.add('missing_descent_landing_contact')
        if self.motion_segments:
            expected = ['WALK']*len(self.motion_segments)
        if phases!=expected:self.reasons.add('phase_order')
        if task in ('UP','CHAIN') and not self.top_seen:self.reasons.add('missing_top_endpoint')
        if task=='UP' and not self.case.get('post_walk_m') and not self.last_top:self.reasons.add('missing_top_endpoint')
        if task in ('DOWN','CHAIN') and not self.bottom_seen:self.reasons.add('missing_bottom_endpoint')
        if task in ('FLAT','ROUGH') and self.count!=self.expected_steps:self.reasons.add('motion_duration')
        if task=='STOP':
            for s in self.segments:
                if s['phase']=='WALK' and s['count']!=(150 if self.short_stop else 500):self.reasons.add('prestop_duration')
                if s['phase']=='RESTART' and not self.case.get('restart_m') and s['count']!=250:self.reasons.add('restart_duration')
        if self.case.get('restart_m'):
            sign=1 if self.case['command'][0]>0 else -1
            if sign*self.restart_distance < self.case['restart_m']-1e-5:
                self.reasons.add('insufficient_restart_distance')
        if task=='CHAIN' and not self.case.get('bottom_walk_m') and phases and self.previous_position[0]>-12.+.10:
            self.reasons.add('missing_chain_return')
        self.finished=dict(case_sha256=self.case['case_sha256'],group_id=self.case['group_id'],
            task=task,passed=bool(completed and not self.reasons and not self.invalid),
            task_completed=completed,physical_failure=self.physical_failure,timeout=self.timeout,
            valid=not self.invalid,reasons=sorted(self.reasons),invalid_reasons=sorted(self.invalid),
            stratum_id=self.case.get('stratum_id'),steps=self.count,segments=self.segments,
            terminal_phase=self.last_phase, mean_supported_foot_speed=(
                self.slip_sum/self.support_samples if self.support_samples else None),
            top_verified=self.top_seen,bottom_verified=self.bottom_seen,
            terrain_seed=self.case['terrain']['terrain_seed'])
        if self.start_window is not None:
            self.finished['start_step'] = self.start_step

        return copy.deepcopy(self.finished)


def grade_case(case,trace,*,completed=True):
    metric=EpisodeMetrics(case)
    for row in trace:metric.update(row)
    return metric.finish(completed=completed)


def summarize_group(results, *, suite='final', task=None, expected_cases=None,require_geometry=False):
    if not results or len({r['case_sha256'] for r in results})!=len(results):
        raise ValueError('empty or duplicate evaluation cases')
    if expected_cases is not None and {r['case_sha256'] for r in results}!={c['case_sha256'] for c in expected_cases}:
        raise ValueError('missing/unexpected evaluation cases')
    n=len(results);successes=sum(bool(r['passed']) and r.get('valid',True) for r in results)
    invalid_ids={i for i,r in enumerate(results) if not r.get('valid',True)}
    geometry_reasons=[]
    geometry_count=None
    if require_geometry and expected_cases is not None and expected_cases[0]['terrain']['kind'] in ('rough','chain'):
        observed=set()
        for i,r in enumerate(results):
            h=r.get('compiled_heightfield_sha256')
            if not isinstance(h,str) or len(h)!=64:
                invalid_ids.add(i);geometry_reasons.append('missing_compiled_heightfield')
            elif h in observed:
                invalid_ids.add(i);geometry_reasons.append('reused_evaluation_heightfield')
            else:observed.add(h)
        geometry_count=len(observed)
    invalid=len(invalid_ids)
    task=task or results[0]['task']
    threshold=(.98 if suite=='final' else .90 if suite.startswith('pressure_') else
               .95 if suite=='qualification' or task=='UP' or (expected_cases and expected_cases[0].get('bottom_walk_m')) else .90)
    strata=defaultdict(list)
    for row in results:
        if row.get('stratum_id') is not None:strata[row['stratum_id']].append(row)
    stratum_summary={key:dict(denominator=len(rows),successes=sum(bool(r['passed']) for r in rows))
                     for key,rows in strata.items()}
    stratified_ok=all(s['denominator']-s['successes']<=1 for s in stratum_summary.values()) if suite=='final' and task in ('STOP','CHAIN') else True
    passed=not invalid and successes>=math.ceil(threshold*n-1e-9) and stratified_ok
    return dict(passed=bool(passed),task=task,successes=successes,denominator=n,success_rate=successes/n,
                threshold=threshold,wilson_95=wilson_interval(successes,n),invalid_count=invalid,
                reasons=dict(Counter(x for row in results for x in row['reasons'])),strata=stratum_summary,
                distinct_compiled_heightfields=geometry_count,geometry_reasons=sorted(set(geometry_reasons)))


def frame_rows(frame,n,*,pack=False):
    """Transfer grading tensors once per dtype, preserving integer and bool fields."""
    values={}
    groups=defaultdict(list)
    for key,value in frame.items():
        if hasattr(value,'detach'):
            if pack and value.ndim and len(value)==n:
                groups[value.dtype].append((key,value.detach()))
                continue
            value=value.detach().cpu().numpy()
        if isinstance(value,(np.ndarray,list,tuple)) and np.ndim(value)>0 and len(value)==n:
            values[key]=value
    if groups:
        import torch
        for fields in groups.values():
            host=torch.cat([v.reshape(-1) for _,v in fields]).cpu().numpy()
            start=0
            for key,v in fields:
                end=start+v.numel()
                values[key]=host[start:end].reshape(v.shape)
                start=end
    return [{key:value[i] for key,value in values.items()} for i in range(n)]


ENGINEERING_LIMIT = 20_000_000


class EvaluationCosts:
    """Shared hard ceiling; append-only charges and no uncertainty refunds.

    Pending IDs alone stay resident: completed evaluations may contain millions
    of control steps.  A file lock serializes reservations across GPU workers.
    """
    def __init__(self,path,limit=500_000_000):
        if type(limit) is not int or not 0<limit<=EVALUATION_LIMIT:
            raise ValueError(f'evaluation ceiling must be 1..{EVALUATION_LIMIT}')
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.limit=limit;self.pending={};self.charged=0;self.executed=0;self.offset=0;self.sequence=0
        self.engineering_charged=0;self.engineering_executed=0
        self.report()
    def _read(self,f):
        f.seek(0,os.SEEK_END)
        if f.tell()<self.offset:raise ValueError('evaluation ledger was truncated')
        f.seek(self.offset)
        for line in f:
            row=json.loads(line);uid=row['id']
            if row.get('sequence',self.sequence+1)!=self.sequence+1:raise ValueError('evaluation ledger sequence mismatch')
            self.sequence+=1
            if row['event']=='reserve':
                if uid in self.pending or type(row['samples']) is not int or row['samples']<=0:
                    raise ValueError('invalid evaluation ledger')
                engineering=row.get('details',{}).get('kind')=='engineering'
                self.pending[uid]=(row['samples'],engineering);self.charged+=row['samples']
                if engineering:self.engineering_charged+=row['samples']
            elif row['event']=='executed':
                if uid not in self.pending:raise ValueError('invalid execution receipt')
                count,engineering=self.pending.pop(uid);self.executed+=count
                if engineering:self.engineering_executed+=count
            else:raise ValueError('unknown ledger event')
        self.offset=f.tell()
        if self.charged>self.limit:raise RuntimeError('evaluation physical budget already exceeded')
        if self.engineering_charged>ENGINEERING_LIMIT:raise RuntimeError('engineering physical budget already exceeded')
    def _write(self,f,row):
        row['sequence']=self.sequence+1
        f.seek(0,os.SEEK_END);f.write(json.dumps(row,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
        self._read(f)
    def reserve(self,samples,details):
        if type(samples) is not int or samples<=0:raise ValueError('positive integer physical sample count required')
        with self.path.open('a+') as f:
            fcntl.flock(f,fcntl.LOCK_EX);self._read(f)
            if self.charged+samples>self.limit:raise RuntimeError('evaluation physical budget exhausted')
            if details.get('kind')=='engineering' and self.engineering_charged+samples>ENGINEERING_LIMIT:
                raise RuntimeError('engineering physical budget exhausted')
            uid=uuid.uuid4().hex
            self._write(f,dict(id=uid,event='reserve',samples=samples,details=details,time=time.time()))
            return uid
    def commit(self,uid):
        with self.path.open('a+') as f:
            fcntl.flock(f,fcntl.LOCK_EX);self._read(f)
            if uid not in self.pending:raise ValueError('invalid evaluation receipt')
            self._write(f,dict(id=uid,event='executed',time=time.time()))
    def report(self):
        with self.path.open('a+') as f:
            fcntl.flock(f,fcntl.LOCK_SH);self._read(f)
        return dict(charged_samples=self.charged,executed_samples=self.executed,
                    uncertain_samples=self.charged-self.executed,
                    engineering_charged_samples=self.engineering_charged,
                    engineering_executed_samples=self.engineering_executed,
                    engineering_uncertain_samples=self.engineering_charged-self.engineering_executed)


def _file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def evaluation_identity(checkpoint,manifest,code_sha256,device,*,policy_identity=None):
    if not isinstance(code_sha256,str) or len(code_sha256)!=64:
        raise ValueError('full code SHA required')
    return dict(protocol=PROTOCOL,checkpoint_sha256=_file_sha(checkpoint) if checkpoint is not None else None,
                policy_identity=policy_identity,manifest_sha256=cases.digest(manifest),code_sha256=code_sha256,
                packages={p:version(p) for p in ('torch','mjlab','mujoco','mujoco-warp')},
                device=str(device),action_mode='deterministic_mean',control_dt=DT)




def verify_geometry_evidence(evidence,batch):
    """Bind every nonplanar case to its actually compiled collision surface."""
    needed=[c for c in batch if c['terrain']['kind'] in ('rough','slope','chain')]
    if not needed:return {}
    if not isinstance(evidence,dict) or not evidence.get('scenes') or not evidence.get('worlds'):
        raise ValueError('missing compiled terrain evidence')
    scenes=evidence['scenes']
    worlds={w['case_sha256']:w for w in evidence['worlds']}
    result={}
    for case in needed:
        world=worlds.get(case['case_sha256'])
        if world is None or world.get('terrain_seed')!=case['terrain']['terrain_seed']:
            raise ValueError('compiled terrain case/seed mismatch')
        sid=world.get('scene_id',world.get('scene'))
        scene=scenes.get(str(sid),scenes.get(sid))
        if not isinstance(scene,dict):raise ValueError('missing compiled scene')
        for field in ('source_heightfield_sha256','compiled_heightfield_sha256'):
            if not isinstance(scene.get(field),str) or len(scene[field])!=64:
                raise ValueError('missing heightfield hash: '+field)
        result[case['case_sha256']]=scene['compiled_heightfield_sha256']
    return result


def run_evaluation(checkpoint,output,*,suite='dev',stage='C',level=3,device='cuda:1',
                   code_sha256,manifest=None,batch_size=cases.EVAL_BATCH,policy=None,policy_identity=None,
                   ledger_path=None,env_factory=None,progress=None,seed=42,budget_limit=500_000_000,
                   check_gait=False):
    """Run fixed groups in bounded real environments; resumable matching identity.

    Every actual control step, including finished-lane padding, is charged.
    A caller-supplied policy requires an explicit immutable identity.
    """
    import torch
    from .checkpoint import atomic_json
    if batch_size<1 or batch_size>cases.EVAL_BATCH:raise ValueError('invalid evaluation batch size')
    if policy is not None and policy_identity is None:raise ValueError('external policy identity required')
    if manifest is None or policy is None or env_factory is None:
        raise ValueError('explicit WYS manifest, policy and environment required')
    manifest=copy.deepcopy(manifest)
    if not manifest:raise ValueError('empty evaluation manifest')
    complete_suite=False  # The WYS canonical-suite validator owns acceptance.
    identity=evaluation_identity(checkpoint,manifest,code_sha256,device,policy_identity=policy_identity)
    identity['worker_batch_size']=batch_size
    if check_gait:
        identity['gait_window'] = 'flat-stop-v4'
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    identity_path=output/'identity.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text())!=identity:raise ValueError('evaluation identity mismatch')
    elif any(output.iterdir()):raise ValueError('unidentified nonempty evaluation directory')
    else:
        atomic_json(identity_path,identity);atomic_json(output/'manifest.json',manifest)
    if (output/'result.json').exists():
        result=json.loads((output/'result.json').read_text())
        if result.get('identity')!=identity:raise ValueError('cached result identity mismatch')
        return result
    ledger=EvaluationCosts(ledger_path or output.parent/'evaluation_costs.jsonl',limit=budget_limit)
    grouped=defaultdict(list)
    for row in manifest:grouped[row['group_id']].append(row)
    model=policy
    results=[];summaries={};begin=time.monotonic()
    by_group=defaultdict(list)
    for index,rows in enumerate(cases.evaluation_pools(manifest)):
        gid=f'pool_{index}'
        path=output/(gid+'.json')
        if path.exists():
            cached=json.loads(path.read_text())
            if cached.get('identity')!=identity or cached.get('case_ids')!=[r['case_sha256'] for r in rows]:
                raise ValueError('group cache identity mismatch')
            records=cached['results']
        else:
            records=[]
            for offset in range(0,len(rows),batch_size):
                original_batch=rows[offset:offset+batch_size]
                case_ids=[c['case_sha256'] for c in original_batch]
                partial_path=output/(gid+f'.{offset}.partial.json')
                finished=[]
                if partial_path.exists():
                    partial=json.loads(partial_path.read_text())
                    if partial.get('identity')!=identity or partial.get('case_ids')!=case_ids:
                        raise ValueError('partial batch cache identity mismatch')
                    finished=partial['results']
                    saved_ids=[r['case_sha256'] for r in finished]
                    if len(saved_ids)!=len(set(saved_ids)) or not set(saved_ids)<=set(case_ids):
                        raise ValueError('invalid partial batch case IDs')
                finished_ids={r['case_sha256'] for r in finished}
                batch=[c for c in original_batch if c['case_sha256'] not in finished_ids]
                if not batch:
                    records.extend(finished)
                    continue
                def persist_finished():
                    atomic_json(partial_path,dict(identity=identity,case_ids=case_ids,results=finished))
                batch_start=time.monotonic()
                env=None;metrics=[EpisodeMetrics(c) for c in batch];done=np.zeros(len(batch),dtype=bool)
                gait = GaitBatch(batch if check_gait else [])
                try:
                    env=env_factory(num_envs=len(batch),device=device,seed=seed,cases=batch,auto_reset=False)
                    hashes=getattr(env,'terrain_hashes',None)
                    geometry_ids=verify_geometry_evidence(hashes,batch)
                    if hashes is not None:
                        atomic_json(output/(gid+f'.{offset}.{uuid.uuid4().hex}.geometry.json'),hashes)
                    sampling_start=time.monotonic()
                    with torch.no_grad():
                        for step in range(max(c['max_steps'] for c in batch)):
                            obs=env.observe();actions=model(obs)
                            if not isinstance(actions,torch.Tensor) or actions.shape!=(len(batch),12) or not torch.isfinite(actions).all():
                                raise ValueError('invalid evaluation policy actions')
                            uid=ledger.reserve(len(batch),dict(group=gid,offset=offset,step=step))
                            _,_,terminal,info=env.step(actions)
                            ledger.commit(uid)
                            frames=info.get('grading_rows')
                            if frames is None:
                                frames=frame_rows(info['frame'],len(batch))
                            gait.update(step, frames, info, done)
                            terminal=np.asarray(terminal.detach().cpu(),dtype=bool)
                            changed=False
                            for i,row in enumerate(frames):
                                if done[i]:continue
                                metrics[i].update(row)
                                if terminal[i]:
                                    completed=not bool(row.get('failure',False) or row.get('timeout',False))
                                    record=metrics[i].finish(completed=completed)
                                    if 'grading_rows' in info and not record['valid']:
                                        raise RuntimeError(f"invalid physical trace env={i} case={record['case_sha256']}: {record['invalid_reasons']}")
                                    gait.attach(i, record)
                                    record['compiled_heightfield_sha256']=geometry_ids.get(record['case_sha256'])
                                    finished.append(record);done[i]=True;changed=True
                            # Preserve the first observed terminal outcome even if
                            # another lane or a later batch crashes.  Recovery
                            # resamples only unfinished cases, including all
                            # already recorded failures in the fixed denominator.
                            if changed:persist_finished()
                            if done.all():break
                    for i in np.flatnonzero(~done):
                        metrics[i].reasons.add('timeout')
                        metrics[i].timeout=True
                        record=metrics[i].finish(completed=False)
                        gait.attach(i, record)
                        record['compiled_heightfield_sha256']=geometry_ids.get(record['case_sha256'])
                        finished.append(record)
                    persist_finished()
                    records.extend(finished)
                    elapsed=time.monotonic()-sampling_start
                    atomic_json(output/(gid+f'.{offset}.timing.json'),dict(
                        batch_size=len(batch), steps=step+1, samples=len(batch)*(step+1),
                        setup_seconds=sampling_start-batch_start, sampling_seconds=elapsed,
                        samples_per_second=len(batch)*(step+1)/elapsed,
                        completed_cases=sum(map(len,by_group.values()))+len(records),
                        total_cases=len(manifest), elapsed_seconds=time.monotonic()-begin))
                except BaseException as error:
                    atomic_json(output/(gid+f'.{offset}.error.json'),dict(error=repr(error),identity=identity,
                                accounting=ledger.report(),case_ids=[c['case_sha256'] for c in batch]))
                    raise
                finally:
                    if env is not None:env.close()
            order={c['case_sha256']:i for i,c in enumerate(rows)}
            records.sort(key=lambda r:order[r['case_sha256']])
            atomic_json(path,dict(identity=identity,case_ids=[r['case_sha256'] for r in rows],results=records))
        for record in records:
            by_group[record['group_id']].append(record)
    for gid,rows in grouped.items():
        records=by_group[gid]
        atomic_json(output/(gid+'.json'),dict(identity=identity,case_ids=[c['case_sha256'] for c in rows],results=records))
        summary=summarize_group(records,suite=suite,expected_cases=rows,require_geometry=True)
        if check_gait and gait_case(rows[0]):
            summary['gait'] = dict(successes=sum(r['gait']['passed'] for r in records),
                                   legacy_quality_sum=sum(r['gait'].get('legacy_quality',0.) for r in records),
                                   quality_sum=sum(r['gait'].get('quality',0.) for r in records),
                                   denominator=len(records), speed=rows[0]['command'][0],
                                   cases={r['case_sha256']:r['gait'] for r in records})
        summaries[gid]=summary;results.extend(records)
        event=dict(completed_groups=len(summaries),total_groups=len(grouped),group_id=gid,summary=summary,
                   accounting=ledger.report(),elapsed_seconds=time.monotonic()-begin)
        atomic_json(output/'progress.json',event)
        if progress is not None:progress(event)
    result=dict(identity=identity,protocol=PROTOCOL,suite=suite,stage=stage,level=level,
                passed=all(s['passed'] for s in summaries.values()) and (suite not in ('final','pressure_final') or complete_suite),summaries=summaries,
                complete_suite=complete_suite,formal_eligible=bool(suite=='final' and complete_suite),
                invalid_count=sum(s['invalid_count'] for s in summaries.values()),
                manifest_sha256=identity['manifest_sha256'],checkpoint_sha256=identity['checkpoint_sha256'],
                successes=sum(s['successes'] for s in summaries.values()),denominator=len(results),
                accounting=ledger.report(),elapsed_seconds=time.monotonic()-begin,
                rank=[min(s['success_rate'] for s in summaries.values()),
                      sum(s['success_rate'] for s in summaries.values())/len(summaries)])
    atomic_json(output/'result.json',result)
    return result
