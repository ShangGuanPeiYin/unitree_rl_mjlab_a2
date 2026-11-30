"""User-trusted teachers enter learning without running qualification physics."""
from dataclasses import replace
import json

import pytest

from src.tasks.velocity.multiskill import train as controller
from src.tasks.velocity.multiskill.spec import TrainConfig


class Monitor:
    def __init__(self,*args,**kwargs):pass
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def check(self):return dict(passed=True)


@pytest.mark.parametrize('arm', ['full','heuristic','fpm'])
def test_formal_pilot_trust_skips_qualification_before_initializing_learning(tmp_path,monkeypatch,capsys,arm):
    from src.tasks.velocity.multiskill import teachers,learning,evaluation
    def forbidden(*args,**kwargs):
        raise AssertionError('user disabled teacher evaluation')
    def training_reached(**kwargs):
        assert kwargs['perception_arm']==arm
        raise RuntimeError('learning_initialization_reached')
    monkeypatch.setattr(teachers,'qualify_teachers',forbidden)
    monkeypatch.setattr(evaluation,'run_evaluation',forbidden)
    monkeypatch.setattr(controller,'ResourceMonitor',Monitor)
    monkeypatch.setattr(controller,'seed_selected',lambda *args:None)
    monkeypatch.setattr(learning,'create_models',training_reached)
    config=TrainConfig(perception=arm,skip_teacher_evaluation=True)
    with pytest.raises(RuntimeError,match='learning_initialization_reached'):
        controller.train(config,tmp_path/'arms'/arm,project=tmp_path,pilot=True)
    receipt=json.loads((tmp_path/'teacher_qualification/trusted_teachers.json').read_text())
    assert receipt['source']=='user_assertion' and receipt['evaluated'] is False
    assert 'passed' not in receipt and 'reports' not in receipt
    assert not (tmp_path/'teacher_qualification/qualification.json').exists()
    assert not (tmp_path/'evaluation_costs.jsonl').exists()
    assert (tmp_path/'learning_costs.jsonl').stat().st_size==0
    events=[json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{')]
    skipped=next(row for row in events if row['event']=='teacher_evaluation_skipped')
    assert skipped['physical_samples']==0 and skipped['evaluated'] is False
    project_identity=json.loads((tmp_path/'identity.json').read_text())
    assert project_identity['config']['skip_teacher_evaluation'] is True


def test_teacher_mode_is_bound_to_resume_identity(tmp_path):
    config=TrainConfig(skip_teacher_evaluation=True)
    controller.bind_project(config,tmp_path,None)
    controller.bind_project(replace(config,perception='full'),tmp_path,None)
    with pytest.raises(ValueError,match='identity changed'):
        controller.bind_project(replace(config,skip_teacher_evaluation=False),tmp_path,None)
