"""R4 command routing, frozen selection, CPU checks and shared final accounting."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.tasks.velocity.multiskill.cases import digest
from src.tasks.velocity.multiskill.experiments import PROTOCOL
from src.tasks.velocity.multiskill.spec import ROOT, S1_PATH, TrainConfig
from src.tasks.velocity.v10.checkpoint import sha256

spec = importlib.util.spec_from_file_location('multiskill_cli_test', ROOT/'scripts/train_a2_multiskill.py')
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def selection(project, arm='full'):
    directory = project/'arms'/arm
    directory.mkdir(parents=True)
    checkpoint = directory/'round_000300_000.pt'
    checkpoint.write_bytes(b'frozen paired checkpoint stand-in for CLI routing')
    row = dict(protocol=PROTOCOL, passed=True, winner=dict(arm=arm, eligible=True,
        checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint)), arms=[], no_fallback_after_selection=True)
    row['selection_sha256'] = digest(row)
    (project/'pilot_selection.json').write_text(json.dumps(row))
    return row, directory, checkpoint


def save_selection(project, row):
    row['selection_sha256'] = digest({k:v for k,v in row.items() if k!='selection_sha256'})
    (project/'pilot_selection.json').write_text(json.dumps(row))


def test_default_cli_is_cpu_check_and_shared_r4_project():
    args = cli.validate_arguments(cli.parser().parse_args([]))
    assert args.mode == 'check' and args.perception is None
    assert args.output == ROOT/'logs/a2_multiskill/r4_N8096'
    assert (args.num_envs,args.rollout,args.rounds,args.seed,args.device) == (8096,48,4000,42,'cuda:1')
    assert args.skip_teacher_evaluation is False


def test_explicit_teacher_trust_reaches_config_and_is_not_an_eval_override(monkeypatch,capsys):
    seen=[]
    def check(config, project):
        seen.append(config)
        return dict(passed=True, teacher_evaluation_skipped=config.skip_teacher_evaluation)
    monkeypatch.setattr(cli,'check_report',check)
    assert cli.main(['--mode','check','--skip-teacher-evaluation']) == 0
    assert seen[0].skip_teacher_evaluation is True
    assert json.loads(capsys.readouterr().out)['teacher_evaluation_skipped']
    for mode in ('eval','play'):
        with pytest.raises(ValueError,match='check/pilot/train'):
            cli.validate_arguments(cli.parser().parse_args(['--mode',mode,'--skip-teacher-evaluation']))


@pytest.mark.parametrize('argv', [
    ['--mode','check','--pilot-only'],
    ['--mode','pilot','--perception','full'],
    ['--mode','pilot','--diagnostic'],
    ['--mode','pilot','--stop-after','100'],
    ['--mode','train','--checkpoint','random.pt'],
    ['--mode','eval','--stop-after','100'],
    ['--mode','eval','--case-json','case.json'],
    ['--mode','train','--diagnostic-stage','C'],
])
def test_cli_rejects_conflicting_or_identity_changing_switches(argv):
    with pytest.raises(ValueError):
        cli.validate_arguments(cli.parser().parse_args(argv))


def test_formal_training_requires_frozen_selection_before_cuda(tmp_path,monkeypatch):
    def forbidden():
        raise AssertionError('unqualified formal train must reject before CUDA access')
    monkeypatch.setattr(torch.cuda,'is_available',forbidden)
    with pytest.raises(ValueError,match='pilot_selection'):
        cli.main(['--mode','train','--output',str(tmp_path)])


def test_formal_resume_uses_winner_not_default_fpm_and_cannot_switch(tmp_path):
    selection(tmp_path,'heuristic')
    args = cli.parser().parse_args(['--mode','train','--output',str(tmp_path)])
    config, output, receipt = cli.training_target(args,TrainConfig())
    assert config.perception == 'heuristic' and config.rounds == 4000
    assert output == tmp_path/'arms'/'heuristic' and receipt['winner']['arm']=='heuristic'
    args.perception = 'fpm'
    with pytest.raises(ValueError,match='winner'):
        cli.training_target(args,TrainConfig())


def test_selection_hash_checkpoint_digest_and_arm_path_all_bind_resume(tmp_path):
    row, _, checkpoint = selection(tmp_path)
    row['winner']['arm']='fpm'
    (tmp_path/'pilot_selection.json').write_text(json.dumps(row))
    with pytest.raises(ValueError,match='identity'):
        cli.read_selection(tmp_path)
    save_selection(tmp_path,row)
    with pytest.raises(ValueError,match='bound arm'):
        cli.read_selection(tmp_path)
    row['winner']['arm']='full';save_selection(tmp_path,row)
    checkpoint.write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError,match='SHA256'):
        cli.read_selection(tmp_path)


def test_no_qualified_winner_cannot_be_replaced_by_a_cli_preference(tmp_path):
    row, _, _ = selection(tmp_path)
    row.update(passed=False,winner=None);save_selection(tmp_path,row)
    with pytest.raises(ValueError,match='no qualified winner'):
        cli.read_selection(tmp_path)


def test_diagnostics_use_isolated_arm_directory_and_do_not_enter_selected_project(tmp_path):
    args = cli.parser().parse_args(['--mode','train','--diagnostic','--perception','full','--output',str(tmp_path)])
    config, output, receipt = cli.training_target(args,TrainConfig(num_envs=24,diagnostic=True))
    assert config.perception == 'full' and output == tmp_path/'arms'/'full' and receipt is None
    selection(tmp_path)
    with pytest.raises(ValueError,match='separate project'):
        cli.training_target(args,config)


def test_final_requires_bound_development_best_and_rejects_other_checkpoint(tmp_path):
    _, arm, selected = selection(tmp_path)
    with pytest.raises(ValueError,match='best.json'):
        cli.frozen_best(tmp_path)
    best = arm/'round_003000_000.pt';best.write_bytes(b'frozen developed best')
    (arm/'best.json').write_text(json.dumps(dict(eligible=True,checkpoint=str(best),checkpoint_sha256=sha256(best))))
    assert cli.frozen_best(tmp_path) == (best,arm)
    with pytest.raises(ValueError,match='frozen qualified best'):
        cli.frozen_best(tmp_path,selected)


def test_final_runs_core_and_pressure_on_same_pair_and_project_ledger(tmp_path,monkeypatch):
    from src.tasks.velocity.multiskill import evaluation
    _, arm, checkpoint = selection(tmp_path)
    called=[]
    def run(path, output, **kwargs):
        called.append((path,output,kwargs))
        return dict(passed=kwargs['suite']=='final')
    monkeypatch.setattr(evaluation,'run_evaluation',run)
    args = cli.parser().parse_args(['--mode','eval','--suite','final','--output',str(tmp_path)])
    result=cli.evaluate(args,tmp_path,checkpoint,arm,'a'*64,SimpleNamespace(check=lambda:None))
    assert [row[2]['suite'] for row in called] == ['final','pressure_final']
    assert all(row[0]==checkpoint and row[2]['ledger_path']==tmp_path/'evaluation_costs.jsonl' for row in called)
    assert not result['passed'] and result['core_passed'] and not result['pressure_passed']
    assert json.loads((arm/'final_acceptance.json').read_text()) == result


@pytest.mark.parametrize('suite', ['final', 'pressure_final'])
def test_manual_acceptance_reuses_automatic_cache_and_cannot_make_another_trial(tmp_path,monkeypatch,suite):
    from src.tasks.velocity.multiskill import evaluation
    _, arm, checkpoint = selection(tmp_path)
    called = []
    def run(path, output, **kwargs):
        called.append((output, kwargs))
        return dict(passed=True)
    monkeypatch.setattr(evaluation, 'run_evaluation', run)
    args = cli.parser().parse_args(['--mode','eval','--suite',suite,'--output',str(tmp_path),
                                   '--stage','A','--level','0'])
    cli.evaluate(args,tmp_path,checkpoint,arm,'a'*64,SimpleNamespace(check=lambda:None))
    assert called[0][0] == arm/suite
    assert all(row[1]['stage']=='C' and row[1]['level']==3 for row in called)
    args.evaluation_output = tmp_path/'another_trial'
    called.clear()
    with pytest.raises(ValueError,match='frozen arm'):
        cli.evaluate(args,tmp_path,checkpoint,arm,'a'*64,SimpleNamespace(check=lambda:None))
    assert not called


@pytest.mark.skipif(not S1_PATH.exists(),reason='local immutable teacher artifact unavailable')
def test_check_validates_all_three_real_models_manifests_and_budget_without_cuda(monkeypatch,capsys):
    def forbidden(*args,**kwargs):
        raise AssertionError('CPU check attempted CUDA access')
    monkeypatch.setattr(torch.cuda,'is_available',forbidden)
    monkeypatch.setattr(torch.cuda,'set_device',forbidden)
    assert cli.main(['--mode','check','--threads','2']) == 0
    report=json.loads(capsys.readouterr().out)
    assert set(report['models']) == {'full','heuristic','fpm'}
    assert not report['executed_training'] and report['executed_physical_samples']==0
    assert report['suites']['final']['groups']==234
    assert report['suites']['quick']['groups']==24 and report['suites']['sentinel']['groups']==12
    assert report['suites']['pressure']['groups']==20
    assert report['evaluation_budget']['passed'] and report['evaluation_budget']['max_physical_samples']<=500_000_000
