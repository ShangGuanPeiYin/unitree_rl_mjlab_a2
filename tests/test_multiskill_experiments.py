"""Frozen selection contracts and hard-budget counterexamples for R4."""
import copy
from collections import Counter

import pytest

from src.tasks.velocity.multiskill import cases, experiments as exp
from src.tasks.velocity.multiskill.evaluation import EvaluationCosts, summarize_group


@pytest.fixture(scope='module')
def manifests():
    return dict(a0=cases.build_manifest('dev',stage='A',level=0),
        c=cases.build_manifest('dev',stage='C',level=3),
        quick=exp.build_quick_manifest(),sentinel=exp.build_sentinel_manifest(),
        pressure=exp.build_pressure_manifest(),pressure_final=exp.build_pressure_manifest('final'))


def report(manifest,checkpoint='a'*64):
    grouped={}
    for row in manifest:grouped.setdefault(row['group_id'],[]).append(row)
    return dict(passed=True,invalid_count=0,checkpoint_sha256=checkpoint,
        manifest_sha256=cases.digest(manifest),summaries={key:dict(task=rows[0]['task'],
            passed=True,invalid_count=0,denominator=len(rows),successes=len(rows),success_rate=1.)
            for key,rows in grouped.items()})


def candidate(manifests,arm='full'):
    return dict(arm=arm,alpha=1.,completed_rounds=300,charged_samples=exp.PILOT_SAMPLE_CAP,
        first_alpha_one_round=152,checkpoint='round_000300_000.pt',checkpoint_sha256='b'*64,
        checkpoint250_sha256='a'*64,checkpoint300_sha256='b'*64,
        report250=report(manifests['a0'],'a'*64),report300=report(manifests['a0'],'b'*64),
        pressure_report=report(manifests['pressure'],'b'*64),wall_seconds=1000.,inference_p95=.001,
        resource_receipt=dict(passed=True,diagnostic_only=False,restore=dict(passed=True),
            measured_joint_rounds=[153,154,155,156,157],curriculum=dict(stage='A',level=0),
            identity=dict(config=dict(perception=arm,num_envs=8096,rollout=48,seed=42))))


def test_frozen_diagnostics_and_pressure_cells(manifests):
    assert [len({r['group_id'] for r in manifests[k]}) for k in ('quick','sentinel','pressure')]==[24,12,20]
    assert [len(manifests[k]) for k in ('quick','sentinel','pressure')]==[480,120,400]
    assert Counter(g['task'] for g in exp.quick_groups())==dict(UP=6,DOWN=4,FLAT=4,ROUGH=2,STOP=4,STAND=4)
    assert Counter(g['task'] for g in exp.sentinel_groups())==dict(DOWN=3,ROUGH=2,STOP=2,STAND=1,CHAIN=4)
    ood=[g for g in exp.pressure_groups() if g.get('ood_geometry')]
    assert len(ood)==8 and {(g['terrain']['rise'],g['terrain']['run']) for g in ood}=={(.16,.25),(.22,.18)}
    for group in exp.pressure_groups():
        rows=[r for r in manifests['pressure'] if r['group_id']==group['group_id']]
        if group['pressure_setting']=='shift_dropout':
            assert Counter(tuple(r['perception']['xy_drift']) for r in rows)=={(.02,0.):5,(-.02,0.):5,(0.,.02):5,(0.,-.02):5}
            assert all(r['perception']['dropout']==.05 for r in rows)
        elif group['pressure_setting']=='delay':
            assert all(r['perception']['delay_control_steps']==10 for r in rows)
        if group['task']=='STOP':assert all(r['pre_command']==[.3,0.,0.] for r in rows)
    for key in ('a0','c','quick','sentinel'):
        assert all(r['perception']['dropout']==0 and r['perception']['delay_control_steps']==0 for r in manifests[key])


def test_pressure_final_stream_is_frozen_independent_and_hashed(manifests):
    a,b=manifests['pressure'],manifests['pressure_final']
    assert not {r['terrain']['terrain_seed'] for r in a}&{r['terrain']['terrain_seed'] for r in b}
    assert not {r['perception']['map_seed'] for r in a}&{r['perception']['map_seed'] for r in b}
    assert all(r['case_sha256']==cases.digest({k:v for k,v in r.items() if k!='case_sha256'}) for r in a+b)
    assert cases.digest(b)==cases.digest(exp.build_pressure_manifest('final'))


def test_physical_plan_accounts_all_calls_and_padding():
    plan=exp.evaluation_budget_plan()
    assert plan['passed'] and plan['max_physical_samples']==458_155_160
    assert plan['remaining_retry_allowance']==41_844_840
    assert plan['plans']['winner_full_dev']['calls']==37
    assert plan['plans']['qualification']['cases']==2540
    assert plan['plans']['final']['cases']==23400
    assert sum(v['calls']*v['max_physical_samples'] for v in plan['plans'].values())+2_000_000==plan['max_physical_samples']


def test_schedule_never_uses_sentinel_as_admission():
    assert exp.pilot_schedule(150)==['quick','sentinel']
    assert exp.pilot_schedule(250)==['a0']
    assert exp.pilot_schedule(300)==['a0','sentinel','pressure_dev']
    assert exp.pilot_schedule(299)==[]
    assert [n for n in range(1,2001) if exp.pressure_due(n,2)]==[400,800,1200,1600,2000]
    assert not exp.pressure_due(400,1) and not exp.pressure_due(400,2,stage='B')


def test_budget_is_shared_concurrent_safe_and_uncertainty_is_not_refunded(tmp_path):
    path=tmp_path/'cost.jsonl';a=EvaluationCosts(path,limit=10);b=EvaluationCosts(path,limit=10)
    done=a.reserve(6,{});a.commit(done)
    b.reserve(4,{'crash_before_execution':True})
    assert {k:a.report()[k] for k in ('charged_samples','executed_samples','uncertain_samples')}==dict(
        charged_samples=10,executed_samples=6,uncertain_samples=4)
    with pytest.raises(RuntimeError,match='exhausted'):a.reserve(1,{})
    assert EvaluationCosts(path,limit=10).report()==a.report()
    with pytest.raises(ValueError,match='ceiling'):EvaluationCosts(path,limit=500_000_001)


def test_engineering_has_a_subcap_without_exempting_it_from_global_cost(tmp_path):
    ledger=EvaluationCosts(tmp_path/'engineering.jsonl')
    completed=ledger.reserve(1_900_000,dict(kind='engineering'));ledger.commit(completed)
    ledger.reserve(100_000,dict(kind='engineering'))
    with pytest.raises(RuntimeError,match='engineering'):ledger.reserve(1,dict(kind='engineering'))
    play=ledger.reserve(7,dict(kind='play'));ledger.commit(play)
    assert ledger.report()==dict(charged_samples=2_000_007,executed_samples=1_900_007,uncertain_samples=100_000,
        engineering_charged_samples=2_000_000,engineering_executed_samples=1_900_000,
        engineering_uncertain_samples=100_000)


def test_pressure_up_uses_eighteen_of_twenty_not_nineteen():
    rows=[dict(task='UP',case_sha256=str(i),passed=i<18,valid=True,reasons=[]) for i in range(20)]
    assert summarize_group(rows,suite='pressure_dev')['passed']
    assert not summarize_group(rows,suite='dev')['passed']


def test_pilot_tie_prefers_full_and_cannot_use_one_report_twice(manifests):
    rows=[candidate(manifests,a) for a in exp.ARMS]
    receipt=exp.select_pilot(list(reversed(rows)))
    assert receipt['passed'] and receipt['winner']['arm']=='full'
    wrong=copy.deepcopy(rows)
    for c in wrong:c['checkpoint250_sha256']='b'*64;c['report250']=c['report300']
    rejected=exp.select_pilot(wrong)
    assert not rejected['passed']
    assert all('duplicate_checkpoint_evidence' in r['reasons'] for r in rejected['arms'])
    wrong=copy.deepcopy(rows)
    for c in wrong:c['first_alpha_one_round']=244
    assert not exp.select_pilot(wrong)['passed']
    wrong=copy.deepcopy(rows)
    for c in wrong:c['resource_receipt']['identity']['config']['num_envs']=24
    assert not exp.select_pilot(wrong)['passed']


def test_pilot_budget_matches_admitted_environment_count(manifests):
    c=candidate(manifests)
    c['resource_receipt']['identity']['config']['num_envs']=4096
    evidence={k:c[k] for k in ('report250','report300','alpha','resource_receipt','arm',
                               'first_alpha_one_round','checkpoint250_sha256','checkpoint300_sha256')}
    cap=4096*48*300
    assert exp.pilot_eligibility(**evidence,charged_samples=cap)['eligible']
    assert exp.pilot_eligibility(**evidence,charged_samples=cap+1)['reasons']==['pilot_physical_budget']


def test_rank_is_task_balanced_and_pressure_does_not_qualify_failed_a0(manifests):
    rows=[candidate(manifests,a) for a in exp.ARMS]
    for c in rows:
        c['report250']['passed']=False
    assert not exp.select_pilot(rows)['passed']
    pressure=dict(summaries={'p':dict(success_rate=.9)})
    a=dict(summaries={'up'+str(i):dict(task='UP',success_rate=1.) for i in range(27)})
    a['summaries']['down']=dict(task='DOWN',success_rate=.9)
    assert exp.pilot_rank(a,pressure,5.,.001)[:2]==pytest.approx([.9,.95])


def test_c_candidate_requires_due_same_checkpoint_pressure_and_core(manifests):
    core=report(manifests['c']);pressure=report(manifests['pressure'])
    assert exp.candidate_eligible(core,pressure,stage_rounds=400,consecutive_core_passes=2)['eligible']
    assert not exp.candidate_eligible(core,pressure,stage_rounds=300,consecutive_core_passes=2)['eligible']
    pressure['checkpoint_sha256']='b'*64
    assert not exp.candidate_eligible(core,pressure,stage_rounds=400,consecutive_core_passes=2)['eligible']
