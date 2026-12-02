"""Runtime-only checks; actual CPU child processes exercise watchdog cleanup."""
import gc
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def launcher():
    path = Path(__file__).resolve().parents[1]/'scripts/run_main_with_watchdog.py'
    spec = importlib.util.spec_from_file_location('main_guard_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('enabled', [True, False])
@pytest.mark.parametrize('raises', [True, False])
def test_gc_state_return_and_original_exception(launcher, enabled, raises):
    old = gc.isenabled()
    error = RuntimeError('original error')
    seen = []

    class Simulation:
        def create_graph(self, depth=1):
            seen.append(gc.isenabled())
            if depth:
                self.create_graph(depth-1)
            if raises:
                raise error
            return 'graph'

    try:
        (gc.enable if enabled else gc.disable)()
        assert launcher.wrap_create_graph(Simulation)
        assert not launcher.wrap_create_graph(Simulation)
        if raises:
            with pytest.raises(RuntimeError) as caught:
                Simulation().create_graph()
            assert caught.value is error
        else:
            assert Simulation().create_graph() == 'graph'
        assert seen == [False, False]
        assert gc.isenabled() is enabled
    finally:
        (gc.enable if old else gc.disable)()


def test_dependency_fails_closed(launcher, tmp_path, monkeypatch):
    source = tmp_path/'sim.py'
    source.write_text('reviewed')
    monkeypatch.setattr(launcher, 'APPROVED_MJLAB_SOURCES', {('1.2.0', launcher.sha256(source))})
    assert launcher.verify_dependency(source, '1.2.0')['path'] == str(source)
    with pytest.raises(RuntimeError, match='unreviewed'):
        launcher.verify_dependency(source, '1.3.0')
    source.write_text('changed')
    with pytest.raises(RuntimeError, match='unreviewed'):
        launcher.verify_dependency(source, '1.2.0')


def test_heartbeat_tracks_real_calls_and_preserves_failures(launcher, tmp_path):
    path = tmp_path/'heartbeat.json'
    observed = []

    class Env:
        def __init__(self, num_envs=20, course='D1', cases=None, device='cuda:0'):
            observed.append(json.loads(path.read_text())['phase'])

        def step(self, action):
            observed.append(json.loads(path.read_text())['phase'])
            if action == 'error':
                raise ValueError('physics failed')
            return ('same', action)

    tracker = launcher.install_env_heartbeat(path, token='own', env_class=Env)
    env = Env(num_envs=20, course='D2', cases=[dict(group_id='g', task='S_ROUTE')])
    assert observed == ['environment_init_begin']
    assert tracker.row['phase'] == 'environment_init_end'
    assert env.step('action') == ('same', 'action')
    after = json.loads(path.read_text())
    assert after['phase'] == 'step_end' and after['completed_steps'] == 1
    assert after['group_id'] == 'g' and after['course'] == 'D2'
    with pytest.raises(ValueError, match='physics failed'):
        env.step('error')
    assert tracker.row['phase'] == 'step_error'
    assert tracker.row['started_steps'] == 2 and tracker.row['completed_steps'] == 1
    assert launcher.read_heartbeat(path, pid=os.getpid(), token='wrong') is None
    assert launcher.read_heartbeat(path, pid=os.getpid()+1, token='own') is None


@pytest.mark.parametrize('argv', [['--help'], ['-h'], ['--mode', 'check'], ['--mode=check'], ['--mod', 'check']])
def test_check_and_help_never_install_guard_or_create_receipt(launcher, monkeypatch, argv):
    seen = []
    monkeypatch.setattr(launcher, '_load_entrypoint', lambda: SimpleNamespace(main=lambda args: seen.append(args) or 9))
    monkeypatch.setattr(launcher, 'install_capture_guard', lambda: pytest.fail('CPU CLI installed guard'))
    monkeypatch.setattr(launcher, 'write_receipt', lambda *a, **k: pytest.fail('CPU CLI wrote receipt'))
    assert launcher.main(argv) == 9
    assert seen == [argv]


def test_only_exact_owned_worker_commands_are_intercepted(launcher, tmp_path, monkeypatch):
    passed, monitored = [], []
    marker = object()

    def original(command, *args, **kwargs):
        passed.append((command, args, kwargs))
        return marker

    def monitor(command, **kwargs):
        monitored.append((command, kwargs))
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(launcher, 'monitor_process', monitor)
    runner = launcher.WorkerRunner(original, tmp_path/'runtime.json')
    unrelated = [sys.executable, '-m', 'some_other.module']
    assert runner(unrelated, cwd=tmp_path, check=True) is marker
    assert passed == [(unrelated, (), dict(cwd=tmp_path, check=True))]
    command = [sys.executable, '-m', launcher.EVAL_MODULE, '--course', 'D1']
    result = runner(command, cwd=launcher.ROOT, stderr=subprocess.STDOUT)
    assert result.args == command and result.returncode == 7
    rewritten, options = monitored[-1]
    assert rewritten[-2:] == ['--course', 'D1']
    assert options['is_evaluation'] is True
    assert options['run_kwargs'] == dict(cwd=launcher.ROOT, stderr=subprocess.STDOUT)
    worker = [sys.executable, launcher.ROOT/'scripts/run_a2_v10.py', 'worker', '--stop-round', '50']
    runner(worker)
    assert monitored[-1][1]['is_evaluation'] is False
    assert monitored[-1][0][-3:] == ['worker', '--stop-round', '50']
    probe = [sys.executable, launcher.ROOT/'scripts/run_a2_v10.py', 'probe']
    assert runner(probe) is marker


def test_interception_restores_global_run_after_exception(launcher, tmp_path):
    original = subprocess.run
    with pytest.raises(ValueError):
        with launcher.child_interception(tmp_path/'runtime.json'):
            assert subprocess.run is not original
            raise ValueError('stop')
    assert subprocess.run is original


def test_runtime_receipt_is_exclusive_and_outside_experiment(launcher, tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, 'runtime_metadata', lambda: dict(code_sha256='a'*64, packages={}))
    path = tmp_path/'runtime.json'
    launcher.write_receipt(path, ['--mode', 'all'], dict(sha256='b'*64))
    row = json.loads(path.read_text())
    assert row['launcher']['sha256'] == launcher.sha256(launcher.__file__)
    assert row['code_sha256'] == 'a'*64 and row['stall_seconds'] == 300
    with pytest.raises(FileExistsError):
        launcher.write_receipt(path, [], {})


@pytest.fixture
def cpu_worker(tmp_path):
    path = tmp_path/'worker.py'
    path.write_text('''import faulthandler, json, os, signal, subprocess, sys, time
from pathlib import Path
heartbeat, token, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
faulthandler.register(signal.SIGUSR1, all_threads=True)
if mode == 'hang': signal.signal(signal.SIGTERM, signal.SIG_IGN)
if mode == 'tree':
    descendant = heartbeat.with_suffix('.descendant')
    child_code = "import os,signal,sys,time;from pathlib import Path;signal.signal(signal.SIGTERM,signal.SIG_IGN);Path(sys.argv[1]).write_text(str(os.getpid()));time.sleep(30)"
    subprocess.Popen([sys.executable, '-c', child_code, str(descendant)])
    while not descendant.exists(): time.sleep(.005)
def progress(sequence):
    row = dict(protocol='a2-main-runtime-watchdog-v1', pid=os.getpid(), token=token,
               sequence=sequence, phase='environment_init_begin' if mode == 'warmup' else 'step_begin',
               group_id='cpu-fixture', group_step=sequence,
               completed_steps=sequence-1, trace_dump_registered=True)
    temp = heartbeat.with_suffix('.tmp');temp.write_text(json.dumps(row));temp.replace(heartbeat)
progress(1)
if mode in ('hang', 'tree'):
    while True: time.sleep(1)
if mode == 'progress':
    for step in range(2, 13):
        time.sleep(.07);progress(step)
else: time.sleep(.35)
print('finished', flush=True)
sys.exit(7)
''')
    return path


def monitor_fixture(launcher, cpu_worker, tmp_path, mode, *, is_evaluation=True, display=None):
    events = []
    completed = launcher.monitor_process(
        [sys.executable, str(cpu_worker), str(tmp_path/'heartbeat.json'), 'owned-token', mode],
        heartbeat_path=tmp_path/'heartbeat.json', token='owned-token', diagnostic_path=tmp_path/'stalled.json',
        is_evaluation=is_evaluation, stall_seconds=.25, startup_stall_seconds=.6,
        status_seconds=.05, poll_seconds=.01,
        term_grace=.1, trace_grace=.02, run_kwargs=dict(capture_output=True, text=True),
        display=display or (lambda text, **kw: events.append(json.loads(text))))
    return completed, events


def test_actual_cpu_progress_survives_and_exit_code_is_preserved(launcher, cpu_worker, tmp_path):
    completed, events = monitor_fixture(launcher, cpu_worker, tmp_path, 'progress')
    assert completed.returncode == 7 and completed.stdout.strip() == 'finished'
    assert not (tmp_path/'stalled.json').exists()
    assert any(row['event'] == 'worker_progress' and row['group_id'] == 'cpu-fixture' for row in events)


def test_actual_cpu_stall_dumps_then_term_kill_only_owned_child(launcher, cpu_worker, tmp_path):
    unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'], start_new_session=True)
    try:
        completed, events = monitor_fixture(launcher, cpu_worker, tmp_path, 'hang')
        assert completed.returncode == 124
        assert 'worker.py' in completed.stderr
        assert unrelated.poll() is None
        diagnostic = json.loads((tmp_path/'stalled.json').read_text())
        assert diagnostic['reason'] == 'evaluation_no_progress'
        assert diagnostic['trace_dump_requested'] is True
        assert diagnostic['termination']['signals'] == ['SIGTERM', 'SIGKILL']
        assert diagnostic['termination']['returncode'] == -signal.SIGKILL
        assert diagnostic['termination']['still_alive'] is False
        # Repeated watchdog status messages did not refresh real progress.
        assert sum(row['event'] == 'worker_progress' for row in events) >= 2
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=2)


def test_actual_learning_child_is_not_subject_to_eval_stall_limit(launcher, cpu_worker, tmp_path):
    completed, _ = monitor_fixture(launcher, cpu_worker, tmp_path, 'sleep', is_evaluation=False)
    assert completed.returncode == 7
    assert not (tmp_path/'stalled.json').exists()


def test_actual_initialization_gets_longer_budget_than_stepping(launcher, cpu_worker, tmp_path):
    completed, events = monitor_fixture(launcher, cpu_worker, tmp_path, 'warmup')
    assert completed.returncode == 7
    assert not (tmp_path/'stalled.json').exists()
    assert any(row.get('phase') == 'environment_init_begin' and row.get('stall_seconds') == .6 for row in events)


def test_actual_timeout_kills_descendant_after_leader_exits_on_term(launcher, cpu_worker, tmp_path):
    completed, _ = monitor_fixture(launcher, cpu_worker, tmp_path, 'tree')
    assert completed.returncode == 124
    row = json.loads((tmp_path/'stalled.json').read_text())
    assert row['termination']['returncode'] == -signal.SIGTERM
    assert row['termination']['signals'] == ['SIGTERM', 'SIGKILL']
    assert row['termination']['still_alive'] is False
    descendant = int((tmp_path/'heartbeat.descendant').read_text())
    try:
        state = Path(f'/proc/{descendant}/stat').read_text().rsplit(')', 1)[1].split()[0]
    except FileNotFoundError:
        state = 'gone'
    assert state in ('gone', 'Z', 'X')


@pytest.mark.parametrize('event_name', ['worker_watchdog_started', 'worker_progress'])
def test_actual_ctrl_c_cleans_child_even_during_initial_status(launcher, cpu_worker, tmp_path, event_name):
    def interrupt(text, **kwargs):
        if json.loads(text)['event'] == event_name:
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        monitor_fixture(launcher, cpu_worker, tmp_path, 'hang', display=interrupt)
    row = json.loads((tmp_path/'interrupted.json').read_text())
    assert row['termination']['still_alive'] is False
    assert row['termination']['returncode'] is not None


@pytest.mark.parametrize('code', [None, 0, 3])
def test_child_system_exit_zero_is_recorded_as_completion(launcher, tmp_path, monkeypatch, code):
    monkeypatch.setattr(launcher.faulthandler, 'register', lambda *a, **kw: None)
    monkeypatch.setattr(launcher, 'install_capture_guard', lambda: {})
    monkeypatch.setattr(launcher, 'write_receipt', lambda *a, **kw: tmp_path/'runtime.json')
    def exit_code(*args, **kwargs):
        raise SystemExit(code)
    monkeypatch.setattr(launcher.runpy, 'run_path', exit_code)
    with pytest.raises(SystemExit) as caught:
        launcher.child_main(['--runtime-child', 'worker', '--heartbeat', str(tmp_path/'heartbeat.json'),
                             '--token', 't', '--parent-receipt', str(tmp_path/'parent.json'), '--', 'worker'])
    assert caught.value.code == code
    expected = 'worker_completed' if code in (None, 0) else 'worker_exception'
    assert json.loads((tmp_path/'heartbeat.json').read_text())['phase'] == expected
