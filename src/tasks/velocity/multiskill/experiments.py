"""Frozen R4 pilot, pressure suites, selection rules and physical cost plan.

The pilot is a stop-at-300 transaction inside an unchanged 4000-round run.
Diagnostics never qualify an arm; only the two complete A/0 reports do.
"""
from __future__ import annotations

import copy
import math
from collections import defaultdict

from . import cases
from .spec import FORMAL_ENV_COUNTS, PILOT_ROUNDS, PILOT_SAMPLE_CAP

PROTOCOL = 'a2-multiskill-r4-experiments-v1'
ARMS = ('full','heuristic','fpm')
WINNER_SAMPLE_CAP = 1_554_432_000
PROJECT_SAMPLE_CAP = 1_787_596_800
EVALUATION_SAMPLE_CAP = 500_000_000
ENGINEERING_SAMPLE_CAP = 2_000_000
C_PRESSURE_ROUNDS = (400,800,1200,1600,2000)


def _matching(groups,task,kind=None,**fields):
    for group in groups:
        if group['task'] != task or kind is not None and group['terrain']['kind'] != kind:
            continue
        if all(group.get(k,group['terrain'].get(k)) == v for k,v in fields.items()):
            return copy.deepcopy(group)
    raise ValueError(f'no frozen group for {task}/{kind}/{fields}')


def quick_groups():
    source=cases.groups('dev','A',0)
    result=[_matching(source,'UP','stairs',width=w,N=n,speed=.5)
            for w in (.8,4.) for n in (10,20,40)]
    result += [_matching(source,'DOWN','stairs',width=w,N=n,speed=-.15)
               for w in (.8,4.) for n in (2,4)]
    result += [_matching(source,'FLAT','flat',command=c)
               for c in ([.6,0.,0.],[-.15,0.,0.],[0.,.25,0.],[0.,0.,.5])]
    result += [_matching(source,'ROUGH','rough',amplitude=.02,command=c)
               for c in ([.6,0.,0.],[-.15,0.,0.])]
    result += [_matching(source,'STOP',kind,stop_mode=mode,**extra)
               for kind,extra in (('flat',{}),('platform',dict(width=.8,height=2.)))
               for mode in ('instant','ramp_2s')]
    result += [_matching(source,'STAND',kind,**extra) for kind,extra in
               (('flat',{}),('rough',dict(amplitude=.02)),
                ('platform',dict(width=.8,height=2.)),('platform',dict(width=4.,height=8.)))]
    assert len(result)==24
    return result


def sentinel_groups():
    source=cases.groups('dev','C',3)
    result=[_matching(source,'DOWN','stairs',width=.8,N=n,speed=-.3) for n in (10,20,40)]
    result += [_matching(source,'ROUGH','rough',amplitude=.08,command=c)
               for c in ([.6,0.,0.],[0.,.25,0.])]
    result += [_matching(source,'STOP','platform',width=.8,height=8.,stop_mode=m)
               for m in ('instant','ramp_2s')]
    result += [_matching(source,'STAND','platform',width=.8,height=8.)]
    result += [_matching(source,'CHAIN','chain',width=w,N=n,speed=.5,down_speed=-.3)
               for w in (.8,4.) for n in (10,40)]
    assert len(result)==12
    return result


def pressure_groups():
    bases=[cases._group('UP',cases.terrain('stairs',N=10,width=.8),(.3,0.,0.),stop_mode='top'),
           cases._group('DOWN',cases.terrain('stairs',N=10,width=.8),(-.3,0.,0.)),
           cases._group('STOP',cases.terrain('rough',amplitude=.08),(.3,0.,0.),
                        stop_mode='instant',fixed_pre_command=[.3,0.,0.]),
           cases._group('STOP',cases.terrain('platform',width=.8,height=2.),(.3,0.,0.),
                        stop_mode='ramp_2s',fixed_pre_command=[.3,0.,0.])]
    result=[]
    for base in bases:
        for setting in ('ideal','delay','shift_dropout'):
            row=copy.deepcopy(base);row['pressure_setting']=setting
            row['group_id']=cases.digest({k:v for k,v in row.items() if k!='group_id'})
            result.append(row)
    for task in ('UP','DOWN'):
        for width in (.8,4.):
            for rise,run in ((.16,.25),(.22,.18)):
                row=cases._group(task,cases.terrain('stairs',N=10,width=width,rise=rise,run=run),
                    (.5 if task=='UP' else -.3,0.,0.),stop_mode='top' if task=='UP' else 'none',
                    pressure_setting='ideal',ood_geometry=True)
                result.append(row)
    assert len(result)==20
    return result


def build_manifest(name,*,split='dev',replicas=None,seed=42):
    if name not in ('quick','sentinel','pressure') or split not in ('dev','final'):
        raise ValueError('unknown experiment suite or split')
    if name!='pressure' and split!='dev':raise ValueError('quick/sentinel are development diagnostics')
    source={'quick':quick_groups,'sentinel':sentinel_groups,'pressure':pressure_groups}[name]()
    suite='pressure_'+split if name=='pressure' else name
    replicas=(10 if name=='sentinel' else 20) if replicas is None else replicas
    if type(replicas) is not int or replicas<1:raise ValueError('positive integer replica count required')
    result=[]
    for group in source:
        for i in range(replicas):
            row=cases.case_from_group(group,i,suite=suite,seed=seed)
            setting=group.get('pressure_setting')
            if setting=='delay':row['perception']['delay_control_steps']=10
            elif setting=='shift_dropout':
                row['perception'].update(xy_drift=list(((.02,0.),(-.02,0.),(0.,.02),(0.,-.02))[i%4]),dropout=.05)
            row['case_sha256']=cases.digest({k:v for k,v in row.items() if k!='case_sha256'})
            result.append(row)
    return result


def build_quick_manifest(**kwargs):return build_manifest('quick',**kwargs)
def build_sentinel_manifest(**kwargs):return build_manifest('sentinel',**kwargs)
def build_pressure_manifest(split='dev',**kwargs):return build_manifest('pressure',split=split,**kwargs)


def pilot_schedule(round_number):
    if type(round_number) is not int or not 0<=round_number<=PILOT_ROUNDS:
        raise ValueError('pilot round must be 0..300')
    result=[]
    if round_number in (50,100,150,200):result.append('quick')
    if round_number in (250,300):result.append('a0')
    if round_number in (150,300):result.append('sentinel')
    if round_number==300:result.append('pressure_dev')
    return result


def pressure_due(stage_rounds,consecutive_core_passes,stage='C'):
    return bool(stage=='C' and stage_rounds in C_PRESSURE_ROUNDS and consecutive_core_passes>=2)


def _complete_report(report,manifest,denominator,*,threshold=.9):
    if not isinstance(report,dict):return False
    expected={c['group_id'] for c in manifest}
    summaries=report.get('summaries',{})
    return bool(report.get('passed') and report.get('invalid_count',0)==0
        and report.get('manifest_sha256')==cases.digest(manifest) and set(summaries)==expected
        and all(s.get('denominator')==denominator and s.get('invalid_count',0)==0
                and s.get('passed') and s.get('successes',-1)>=math.ceil(
                    denominator*(.95 if s.get('task')=='UP' and threshold==.95 else threshold)-1e-9)
                for s in summaries.values()))


def pilot_eligibility(report250,report300,alpha,resource_receipt,*,completed_rounds=300,
                      charged_samples=PILOT_SAMPLE_CAP,first_alpha_one_round=None,arm=None,
                      checkpoint250_sha256=None,checkpoint300_sha256=None):
    reasons=[];manifest=cases.build_manifest('dev',stage='A',level=0)
    for label,report in (('250',report250),('300',report300)):
        if not _complete_report(report,manifest,20):reasons.append('incomplete_or_failed_a0_'+label)
        elif any(s['task']=='UP' and s['successes']<19 for s in report['summaries'].values()):
            reasons.append('up_threshold_'+label)
    if not math.isfinite(float(alpha)) or abs(float(alpha)-1.)>1e-8:reasons.append('alpha_not_one')
    if type(first_alpha_one_round) is not int or not 1<=first_alpha_one_round<=240:
        reasons.append('alpha_deadline')
    for label,report,digest in (('250',report250,checkpoint250_sha256),('300',report300,checkpoint300_sha256)):
        if not isinstance(digest,str) or len(digest)!=64 or not isinstance(report,dict) or report.get('checkpoint_sha256')!=digest:
            reasons.append('checkpoint_binding_'+label)
    if checkpoint250_sha256==checkpoint300_sha256:reasons.append('duplicate_checkpoint_evidence')
    resource=resource_receipt or {}
    if (not resource.get('passed') or resource.get('diagnostic_only',True)
        or not resource.get('restore',{}).get('passed')
        or len(set(resource.get('measured_joint_rounds',[])))<5):
        reasons.append('missing_real_resource_admission')
    config=resource.get('identity',{}).get('config',{})
    num_envs=config.get('num_envs')
    valid_size=type(num_envs) is int and num_envs in FORMAL_ENV_COUNTS
    if (arm not in ARMS or config.get('perception')!=arm or not valid_size
        or config.get('rollout')!=48 or config.get('seed')!=42
        or resource.get('curriculum')!=dict(stage='A',level=0)):
        reasons.append('resource_identity')
    if completed_rounds!=PILOT_ROUNDS:reasons.append('pilot_not_300_rounds')
    if valid_size and not 0<charged_samples<=num_envs*48*PILOT_ROUNDS:
        reasons.append('pilot_physical_budget')
    return dict(eligible=not reasons,reasons=reasons)


def pilot_rank(report300,pressure_report,wall_seconds,inference_p95):
    by_task=defaultdict(list)
    for row in report300['summaries'].values():by_task[row['task']].append(row['success_rate'])
    means=[sum(v)/len(v) for v in by_task.values()]
    pressure=list(pressure_report['summaries'].values())
    if not means or not pressure:raise ValueError('ranking requires full reports')
    numbers=[wall_seconds,inference_p95]+means+[s['success_rate'] for s in pressure]
    if not all(math.isfinite(float(v)) for v in numbers) or min(wall_seconds,inference_p95)<0:
        raise ValueError('invalid measured ranking value')
    return [min(means),sum(means)/len(means),min(s['success_rate'] for s in pressure),
            sum(s['success_rate'] for s in pressure)/len(pressure),-wall_seconds,-inference_p95]


def select_pilot(candidates):
    if len(candidates)!=3 or {c['arm'] for c in candidates}!=set(ARMS):
        raise ValueError('selection requires exactly the three frozen arms')
    records=[]
    for candidate in candidates:
        c=candidate
        eligible=pilot_eligibility(c.get('report250'),c.get('report300'),c.get('alpha',0.),
            c.get('resource_receipt'),completed_rounds=c.get('completed_rounds',0),
            charged_samples=c.get('charged_samples',0),first_alpha_one_round=c.get('first_alpha_one_round'),
            arm=c['arm'],checkpoint250_sha256=c.get('checkpoint250_sha256'),
            checkpoint300_sha256=c.get('checkpoint300_sha256'))
        pressure=c.get('pressure_report')
        expected=build_pressure_manifest()
        # Pressure contributes rank, not pilot qualification.  Nevertheless its
        # denominator/identity must be complete, even if every case failed.
        valid_pressure=bool(isinstance(pressure,dict) and pressure.get('invalid_count',0)==0
            and pressure.get('manifest_sha256')==cases.digest(expected)
            and set(pressure.get('summaries',{}))=={r['group_id'] for r in expected}
            and all(s.get('denominator')==20 for s in pressure['summaries'].values()))
        if not valid_pressure:eligible=dict(eligible=False,reasons=eligible['reasons']+['missing_pressure_evidence'])
        if c.get('checkpoint_sha256')!=c.get('checkpoint300_sha256'):
            eligible=dict(eligible=False,reasons=eligible['reasons']+['selected_checkpoint_mismatch'])
        if pressure and pressure.get('checkpoint_sha256')!=c.get('checkpoint300_sha256'):
            eligible=dict(eligible=False,reasons=eligible['reasons']+['pressure_checkpoint_mismatch'])
        rank=pilot_rank(c['report300'],pressure,c['wall_seconds'],c['inference_p95']) if eligible['eligible'] else None
        records.append(dict(arm=c['arm'],**eligible,rank=rank,checkpoint=c.get('checkpoint'),
            checkpoint_sha256=c.get('checkpoint_sha256'),
            checkpoint250_sha256=c.get('checkpoint250_sha256'),
            checkpoint300_sha256=c.get('checkpoint300_sha256'),
            first_alpha_one_round=c.get('first_alpha_one_round'),
            report_sha256={k:cases.digest(c[k]) for k in ('report250','report300','pressure_report') if c.get(k)}))
    qualified=[r for r in records if r['eligible']]
    winner=max(qualified,key=lambda r:(r['rank'],-ARMS.index(r['arm']))) if qualified else None
    receipt=dict(protocol=PROTOCOL,passed=winner is not None,winner=winner,arms=records,
                 no_fallback_after_selection=True)
    receipt['selection_sha256']=cases.digest(receipt)
    return receipt


def candidate_eligible(core_report,pressure_report,*,stage_rounds,consecutive_core_passes):
    reasons=[]
    if not pressure_due(stage_rounds,consecutive_core_passes):reasons.append('not_due_or_missing_core_streak')
    if not _complete_report(core_report,cases.build_manifest('dev',stage='C',level=3),20):
        reasons.append('core_not_qualified')
    elif any(s['task']=='UP' and s['successes']<19 for s in core_report['summaries'].values()):
        reasons.append('up_threshold')
    if not _complete_report(pressure_report,build_pressure_manifest(),20):reasons.append('pressure_not_qualified')
    if isinstance(core_report,dict) and isinstance(pressure_report,dict) and (
        not core_report.get('checkpoint_sha256') or
        core_report.get('checkpoint_sha256')!=pressure_report.get('checkpoint_sha256')):
        reasons.append('checkpoint_pair_mismatch')
    return dict(eligible=not reasons,reasons=reasons)


def evaluation_budget_plan(batch_size=20):
    """No hidden early-stop assumption: every planned call may reach its bound."""
    definitions=[('qualification',1,cases.build_manifest('qualification')),
        ('quick',12,build_quick_manifest()),('full_a0',6,cases.build_manifest('dev',stage='A',level=0)),
        ('sentinel',6,build_sentinel_manifest()),('pilot_pressure',3,build_pressure_manifest()),
        ('winner_full_dev',37,cases.build_manifest('dev',stage='C',level=3)),
        ('candidate_pressure',5,build_pressure_manifest()),('final',1,cases.build_manifest('final')),
        ('pressure_final',1,build_pressure_manifest('final'))]
    rows={name:dict(calls=calls,**cases.manifest_summary(manifest,batch_size)) for name,calls,manifest in definitions}
    total=sum(r['calls']*r['max_physical_samples'] for r in rows.values())+ENGINEERING_SAMPLE_CAP
    result=dict(protocol=PROTOCOL,passed=total<=EVALUATION_SAMPLE_CAP,plans=rows,
        engineering_max_physical_samples=ENGINEERING_SAMPLE_CAP,max_physical_samples=total,
        limit=EVALUATION_SAMPLE_CAP,remaining_retry_allowance=EVALUATION_SAMPLE_CAP-total,
        retries_never_refunded=True)
    result['plan_sha256']=cases.digest(result)
    return result


def recovery_evaluation_budget_plan(historical_charged=0, batch_size=20, *, training_profile='recovery-v1'):
    """Upper bound for a single recovery arm, keeping every historical charge."""
    if training_profile not in ('recovery-v1', 'recovery-v2', 'recovery-v3'):
        raise ValueError('invalid recovery budget profile')
    v3 = training_profile == 'recovery-v3'
    v2 = training_profile == 'recovery-v2'
    definitions = [('recovery_A',6 if v3 else 7 if v2 else 10,cases.build_manifest('dev',stage='A',level=0)),
        ('recovery_B',15,cases.build_manifest('dev',stage='B',level=3)),
        ('recovery_C',20,cases.build_manifest('dev',stage='C',level=3)),
        ('candidate_pressure',5,build_pressure_manifest()),('final',1,cases.build_manifest('final')),
        ('pressure_final',1,build_pressure_manifest('final'))]
    rows = {name:dict(calls=n,**cases.manifest_summary(manifest,batch_size)) for name,n,manifest in definitions}
    if v3:
        rows['motor_diagnostic'] = dict(calls=24, cases=120, groups=6,
            evaluation_batch_size=batch_size, max_physical_samples=120_000,
            max_effective_samples=120_000, max_padding_samples=0, retries_charge_additional_samples=True)
    if v2:
        # Rounds 825..1500, including coincidence with formal development suites.
        rows['motor_diagnostic'] = dict(calls=28, cases=100, groups=5,
            evaluation_batch_size=batch_size, max_physical_samples=100_000,
            max_effective_samples=100_000, max_padding_samples=0, retries_charge_additional_samples=True)
    future = sum(r['calls']*r['max_physical_samples'] for r in rows.values()) + ENGINEERING_SAMPLE_CAP
    total = historical_charged + future
    result = dict(protocol=PROTOCOL, training_profile=training_profile, passed=total <= EVALUATION_SAMPLE_CAP,
        historical_charged=historical_charged, plans=rows, max_future_physical_samples=future,
        max_physical_samples=total, limit=EVALUATION_SAMPLE_CAP,
        remaining_retry_allowance=EVALUATION_SAMPLE_CAP-total, retries_never_refunded=True)
    result['plan_sha256'] = cases.digest(result)
    return result
