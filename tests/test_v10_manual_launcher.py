"""Manual dynamic-N entry wiring; no simulation or physical samples."""
import importlib.util
from pathlib import Path
import sys
import types
import pytest
ROOT=Path(__file__).resolve().parents[1]

def launcher(monkeypatch):
    calls=[]
    fake=types.ModuleType('src.tasks.velocity.v10.dynamic_execution')
    def run(**kwargs):calls.append(kwargs);return {'passed':True,'executed':False}
    fake.run_dynamic_execution=run
    monkeypatch.setitem(sys.modules,fake.__name__,fake)
    spec=importlib.util.spec_from_file_location('manual_launcher',ROOT/'scripts/run_a2_v10_formal.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module,calls

def test_check_is_explicit_no_training(monkeypatch):
    module,calls=launcher(monkeypatch)
    assert module.main(['--mode','check','--num-envs','2048'])==0
    assert calls[0]['check_only'] is True and calls[0]['num_envs']==2048

def test_all_passes_configurable_env_count_and_fresh_root(monkeypatch):
    module,calls=launcher(monkeypatch)
    assert module.main(['--mode','all','--num-envs','2048'])==0
    assert calls[0]['run_dir']==ROOT/'logs/a2_v10/server_fresh'
    assert calls[0]['profile_path'].name=='execution_profile_N2048.json'
    assert calls[0]['teachers_only'] is False
    assert calls[0]['fresh'] is True

def test_too_small_env_count_rejected(monkeypatch):
    module,calls=launcher(monkeypatch)
    with pytest.raises(SystemExit):module.main(['--num-envs','0'])
    assert not calls


@pytest.mark.parametrize('mode', ['check', 'all', 'teachers'])
def test_explicit_teacher_reevaluation_is_forwarded(monkeypatch,mode):
    module,calls=launcher(monkeypatch)
    assert module.main(['--mode',mode,'--reevaluate-teachers','--num-envs','8096'])==0
    assert calls[0]['reevaluate_teachers'] is True
    assert calls[0]['check_only'] is (mode=='check')
    assert calls[0]['teachers_only'] is (mode=='teachers')


def test_resume_reason_does_not_request_reevaluation(monkeypatch):
    module,calls=launcher(monkeypatch)
    module.main(['--resume-reason','retry after failure'])
    assert calls[0]['reevaluate_teachers'] is False


def test_live_log_starts_at_zero_after_reevaluation_recreates_path(tmp_path):
    import shutil
    import subprocess
    scripts=tmp_path/'scripts';scripts.mkdir()
    shutil.copy2(ROOT/'scripts/run_sds_manual.sh',scripts/'run_sds_manual.sh')
    log=tmp_path/'logs/a2_v10/server_fresh/dynamic_N8096/operations/teacher_admission_D1_A/attempt_1.log'
    log.parent.mkdir(parents=True)
    log.write_text('old evaluation output that must not be repeated\n')
    (scripts/'run_a2_v10_formal.py').write_text('''
from pathlib import Path
import time
root=Path('logs/a2_v10/server_fresh')
(root/'dynamic_N8096').rename(root/'archived')
log=root/'dynamic_N8096/operations/teacher_admission_D1_A/attempt_1.log'
log.parent.mkdir(parents=True)
log.write_text('fresh-log-start: ' + 'new sampling ' * 20 + '\\n')
time.sleep(.6)
''')
    import os
    result=subprocess.run(['bash',str(scripts/'run_sds_manual.sh')],cwd=tmp_path,
        env=dict(os.environ,A2_PYTHON=sys.executable),text=True,capture_output=True,timeout=15)
    assert result.returncode==0,result.stderr
    assert 'fresh-log-start:' in result.stdout
    assert 'old evaluation output' not in result.stdout
