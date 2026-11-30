"""CPU-only proof that removing resource gates preserves the user's recovery."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

from src.tasks.velocity.v10 import resource_migration as m
from src.tasks.velocity.v10 import setup_execution as execution
from src.tasks.velocity.v10.checkpoint import atomic_json,sha256
from src.tasks.velocity.v10.setup_policy import identity


@pytest.fixture
def stopped(tmp_path):
    root=tmp_path/'run';root.mkdir()
    (root/'learning_costs.jsonl').touch();(root/'evaluation_costs.jsonl').touch()
    from src.tasks.velocity.v10.dynamic_execution import build_execution_profile,fresh_sources
    profile=root/'execution_profile_N8096.json';_,physical=fresh_sources()
    document=build_execution_profile(profile,num_envs=8096,learning_ledger_path=root/'learning_costs.jsonl',
        evaluation_ledger_path=root/'evaluation_costs.jsonl',fresh=True,write=False)
    from src.tasks.velocity.v10.setup_policy import PROTOCOL
    from src.tasks.velocity.v10.teachers import teacher_identity
    evidence=root/'evidence.json'
    atomic_json(evidence,dict(protocol=PROTOCOL,teachers=teacher_identity(),physical_sha256=physical,reports=[]))
    setup=root/'dynamic_N8096'/'setup';setup.mkdir(parents=True)
    document.update(code_sha256=m.ORIGIN_SOURCE,transition=dict(protocol=PROTOCOL,original_teacher_sampling='disabled',
        certificate=str(setup/'certificate.json'),evidence=execution.bound(evidence),
        authorization=dict(path=str(execution.AUTHORIZATION.resolve()),sha256=m.ORIGIN_AUTH)))
    atomic_json(profile,document)
    checkpoint=setup/'latest.pt';old_identity=dict(identity(8096,physical),code_sha256=m.ORIGIN_SOURCE)
    state=dict(identity=old_identity,round=0,consumed_seconds=19.3247,optimizer={'state':{},'param_groups':[]},
               cost=dict(charged={},executed={},uncertain={},pending=[],updated={}),model={'weight':torch.ones(3)},
               rng={'cpu':torch.get_rng_state()},env_rng={'state':42})
    torch.save(state,checkpoint)
    atomic_json(setup/'latest.json',dict(identity=old_identity,round=0,sha256=sha256(checkpoint),elapsed_seconds=19.3247))
    atomic_json(setup/'time_budget.json',dict(consumed_seconds=19.33186650276184,active_since=None,limit_seconds=7200))
    (setup/'setup_costs.jsonl').touch()
    return root,setup,profile,state


def tree(root):return {str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*') if p.is_file()}


def test_preview_reads_only_and_migration_preserves_raw_checkpoint_time_costs(stopped):
    root,setup,profile,state=stopped;before=tree(root)
    preview=execution.prepare_profile(root,8096,check_only=True)
    assert preview['migration_required'] and preview['physical_samples_executed']==0
    assert preview['consumed_seconds']==19.33186650276184 and tree(root)==before
    migrated=execution.prepare_profile(root,8096)
    assert migrated['document']['resource_status']=='monitoring_only'
    for name in ('latest.pt','latest.json','time_budget.json','setup_costs.jsonl'):
        assert (setup/name).read_bytes()==before[str((setup/name).relative_to(root))]
    assert (root/'learning_costs.jsonl').read_bytes()==before['learning_costs.jsonl']
    assert (root/'evaluation_costs.jsonl').read_bytes()==before['evaluation_costs.jsonl']
    bridge=m.validate_bridge(setup/'resource_source_bridge.json')
    assert Path(bridge['original_profile']['path']).read_bytes()==before[profile.name]
    m.check_recovery_identity(setup,setup/'latest.pt',state['identity'],identity(8096,state['identity']['physical_sha256']))
    assert execution.prepare_profile(root,8096)['sha256']==migrated['sha256']
    assert not (setup/'certificate.json').exists()


@pytest.mark.parametrize('changed',['samples','active_time','round','source','weights'])
def test_migration_refuses_changed_progress_or_identity(stopped,changed):
    root,setup,profile,state=stopped
    if changed=='samples':(setup/'setup_costs.jsonl').write_text('nonempty')
    elif changed=='active_time':
        row=m.read(setup/'time_budget.json');row['active_since']=123.;atomic_json(setup/'time_budget.json',row)
    elif changed=='round':
        row=m.read(setup/'latest.json');row['round']=1;atomic_json(setup/'latest.json',row)
    elif changed=='source':
        row=m.read(profile);row['code_sha256']='unapproved';atomic_json(profile,row)
    else:
        state['model']['weight'].add_(1);torch.save(state,setup/'latest.pt')
    before=tree(root)
    with pytest.raises(ValueError):execution.prepare_profile(root,8096)
    assert tree(root)==before


def test_source_bridge_cannot_adopt_other_checkpoint_or_env_count(stopped):
    root,setup,profile,state=stopped
    execution.prepare_profile(root,8096)
    with pytest.raises(ValueError):
        m.check_recovery_identity(setup,setup/'latest.pt',state['identity'],identity(2048,state['identity']['physical_sha256']))
    other=setup/'other.pt';other.write_bytes((setup/'latest.pt').read_bytes())
    with pytest.raises(ValueError):m.check_recovery_identity(setup,other,state['identity'],identity(8096,state['identity']['physical_sha256']))


def test_physics_reservation_not_blocked_by_telemetry():
    from src.tasks.velocity.v10.setup_training import _physical_step
    called=[]
    class Ledger:
        def reserve(self,*a,**k):called.append('reserve');return True
        def mark_executed(self,*a):called.append('executed')
    class Env:
        num_envs=8096
        def step(self,action):called.append('step');return 'physics result'
    class Monitor:
        def summary(self):raise AssertionError('resource data cannot gate physical execution')
    result=_physical_step(Env(),None,Ledger(),SimpleNamespace(check=lambda:None),Monitor(),'uid',0)
    assert result=='physics result' and called==['reserve','step','executed']


def test_evaluation_receipt_accepts_incomplete_telemetry_without_admission(tmp_path):
    from src.tasks.velocity.v10.orchestration import Orchestrator
    report=tmp_path/'resource.json'
    atomic_json(report,dict(enforcement='observe_only',telemetry_complete=False,telemetry_errors=['nvidia-smi failed'],
                            gpu_total_peak_mib=None,host_available_min_bytes=None))
    result=dict(resource_report_path=str(report),resource_report_sha256=sha256(report),resource_monitoring_only=True)
    Orchestrator._validate_receipt(object(),'gate_D3_A_candidate',result)
    assert 'resource_admitted' not in result
