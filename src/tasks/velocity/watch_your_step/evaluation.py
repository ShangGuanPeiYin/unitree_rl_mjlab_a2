"""One frozen policy/FPM pair for development, final acceptance, and playback."""
import math
from .budget import EVALUATION_LIMIT
from pathlib import Path
from .common.evaluation import run_evaluation
from .common import cases
from .common.checkpoint import atomic_json
from .environment import Environment
from .model import ARCHITECTURE
from .runtime import fingerprint


def evaluate(checkpoint,output,policy,predictor,manifest,*,device,ledger_path,final=False,level=0,adaptation=False):
    from .curriculum import (manifest as canonical, adaptation_manifest, LEVELS,
                             development_pass, lesson_groups, gait_pass, GRAVEL_LEVEL)
    from .runtime import ROOT
    if final and (adaptation or level != len(LEVELS)-1):
        raise ValueError('formal final requires the entire last curriculum')
    expected_manifest=(adaptation_manifest(ROOT/'weights/watch_your_step/source_evidence')
                       if adaptation else canonical(level,final))
    if cases.digest(manifest)!=cases.digest(expected_manifest):
        raise ValueError('assessment requires the complete canonical manifest')
    if int(predictor.version)<1:
        raise ValueError('evaluation requires a trained FPM')
    def factory(num_envs,device,seed,cases,auto_reset):
        return Environment(num_envs,predictor=predictor,device=device,fixed_cases=cases,
                           seed=seed,training=False,grading=True,check_gait=check_gait)
    check_gait = not (adaptation or final) and level >= GRAVEL_LEVEL
    result=run_evaluation(checkpoint,output,policy=policy,level=level,check_gait=check_gait,
        policy_identity=dict(architecture=ARCHITECTURE,fpm_version=int(predictor.version)),
        manifest=manifest,suite='dev',code_sha256=fingerprint(),device=device,
        ledger_path=ledger_path,budget_limit=EVALUATION_LIMIT,env_factory=factory)
    count=100 if final else 20
    expected={c['group_id']:c['task'] for c in manifest}
    passed=result['invalid_count']==0 and set(result['summaries'])==set(expected)
    if not final:
        current=set() if adaptation else {g['group_id'] for g in lesson_groups(level)}
        passed &= development_pass(result['summaries'],current)
    for key,row in result['summaries'].items():
        threshold=.90 if expected[key] in ('FLAT','ROUGH','STOP','STAND') else .95
        if final:passed &= row['denominator']==count and row['successes']>=math.ceil(count*threshold-1e-9)
    task_passed = bool(passed)
    if check_gait:
        gait_ok = gait_pass(result['summaries'], level)
        atomic_json(Path(output)/'gait.json',dict(passed=gait_ok, level=level,
            checkpoint_sha256=result['checkpoint_sha256'], foot_order=['FL','FR','RL','RR'],
            groups={k:r['gait'] for k,r in result['summaries'].items() if 'gait' in r}))
        passed &= gait_ok
    report=dict(result,passed=bool(passed),task_passed=task_passed,
                gait_passed=gait_ok if check_gait else None,
                watch_your_step_suite='final' if final else 'development',
                complete_suite=True,formal_eligible=final)
    atomic_json(Path(output)/'watch_your_step_result.json',report)
    return report
