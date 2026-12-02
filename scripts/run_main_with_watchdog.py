#!/usr/bin/env python3
"""Run the unchanged main controller with scoped CUDA and evaluation liveness guards.

This runtime launcher is deliberately outside the scientific source fingerprint.
Every invocation records its own source, dependency and experiment provenance.
"""
from __future__ import annotations

import argparse
import ctypes
from contextlib import contextmanager
from datetime import datetime, timezone
import faulthandler
import functools
import gc
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'a2-main-runtime-watchdog-v1'
EVAL_MODULE = 'src.tasks.velocity.v10.eval_worker'
APPROVED_MJLAB_SOURCES = frozenset({
    ('1.2.0', 'a7064df06cc51f702a8f45053d1adf7c784d463b5ef35d6be0633a3f53692d94'),
})
STALL_SECONDS = 300.
STARTUP_STALL_SECONDS = 900.
STATUS_SECONDS = 30.
TERM_GRACE_SECONDS = 15.


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, row):
    """Atomically replace transient status; do not fsync every physics step."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as handle:
            temporary = handle.name
            json.dump(row, handle, ensure_ascii=False, sort_keys=True)
            handle.write('\n')
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def verify_dependency(source, package_version):
    source = Path(source).resolve()
    digest = sha256(source)
    if (package_version, digest) not in APPROVED_MJLAB_SOURCES:
        raise RuntimeError('Runtime guard refuses unreviewed mjlab source: '
                           f'version={package_version}, sha256={digest}, path={source}')
    return dict(path=str(source), sha256=digest, version=package_version)


def wrap_create_graph(simulation_class):
    original = simulation_class.create_graph
    if getattr(original, '_a2_gc_guard', None) == PROTOCOL:
        return False

    @functools.wraps(original)
    def guarded(*args, **kwargs):
        enabled = gc.isenabled()
        gc.disable()
        try:
            return original(*args, **kwargs)
        finally:
            if enabled:
                gc.enable()

    guarded._a2_gc_guard = PROTOCOL
    simulation_class.create_graph = guarded
    return True


def install_capture_guard():
    distribution = importlib.metadata.distribution('mjlab')
    source = Path(distribution.locate_file('mjlab/sim/sim.py')).resolve()
    dependency = verify_dependency(source, distribution.version)
    from mjlab.sim.sim import Simulation
    original = inspect.unwrap(Simulation.create_graph)
    if Path(inspect.getsourcefile(original) or '').resolve() != source:
        raise RuntimeError('Simulation.create_graph does not come from verified mjlab source')
    dependency['installed_this_invocation'] = wrap_create_graph(Simulation)
    return dependency


class Heartbeat:
    """Only actual main-thread initialization/step transitions count as progress."""
    def __init__(self, path, *, token='standalone', trace_dump_registered=False):
        self.path = Path(path)
        self.row = dict(protocol=PROTOCOL, token=token, pid=os.getpid(), sequence=0,
                       trace_dump_registered=trace_dump_registered, environments=0,
                       started_steps=0, completed_steps=0, group_id=None, phase='starting')

    def publish(self, phase, **fields):
        self.row.update(fields)
        self.row.update(phase=phase, sequence=self.row['sequence'] + 1,
                        monotonic=time.monotonic(), time_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(self.path, self.row)


def install_env_heartbeat(path, *, token='standalone', trace_dump_registered=False,
                          env_class=None, heartbeat=None):
    """Instrument only V10Env; exposed for bounded recovery diagnostics."""
    if env_class is None:
        from src.tasks.velocity.v10.env import V10Env
        env_class = V10Env
    tracker = heartbeat or Heartbeat(path, token=token,
                                    trace_dump_registered=trace_dump_registered)
    original_init, original_step = env_class.__init__, env_class.step
    if getattr(original_init, '_a2_heartbeat', False):
        raise RuntimeError('V10Env heartbeat already installed in this process')
    signature = inspect.signature(original_init)

    @functools.wraps(original_init)
    def initialize(self, *args, **kwargs):
        values = signature.bind_partial(self, *args, **kwargs).arguments
        cases = values.get('cases') or []
        first = cases[0] if cases else {}
        tracker.publish('environment_init_begin',
            environments=tracker.row['environments'] + 1, group_step=0,
            group_id=first.get('group_id'), task=first.get('task'),
            num_envs=values.get('num_envs'), course=values.get('course'),
            device=str(values.get('device', 'cuda:0')))
        try:
            result = original_init(self, *args, **kwargs)
        except BaseException as error:
            tracker.publish('environment_init_error', error=repr(error))
            raise
        tracker.publish('environment_init_end')
        return result

    @functools.wraps(original_step)
    def step(self, *args, **kwargs):
        tracker.publish('step_begin', started_steps=tracker.row['started_steps'] + 1,
                        group_step=tracker.row['group_step'] + 1)
        try:
            result = original_step(self, *args, **kwargs)
        except BaseException as error:
            tracker.publish('step_error', error=repr(error))
            raise
        tracker.publish('step_end', completed_steps=tracker.row['completed_steps'] + 1)
        return result

    initialize._a2_heartbeat = True
    env_class.__init__, env_class.step = initialize, step
    return tracker


def runtime_metadata():
    from src.tasks.velocity.v10.identity import code_fingerprint
    return dict(code_sha256=code_fingerprint(), packages={
        name: importlib.metadata.version(name)
        for name in ('torch', 'mjlab', 'mujoco', 'mujoco-warp', 'warp-lang')})


def write_receipt(path, argv, dependency, **fields):
    """Unique durable provenance outside bound experiment directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(protocol=PROTOCOL, pid=os.getpid(), time_utc=datetime.now(timezone.utc).isoformat(),
        launcher=dict(path=str(Path(__file__).resolve()), sha256=sha256(__file__)),
        dependency=dependency, argv=list(argv), stall_seconds=STALL_SECONDS,
        initialization_stall_seconds=STARTUP_STALL_SECONDS,
        status_seconds=STATUS_SECONDS, term_grace_seconds=TERM_GRACE_SECONDS,
        scope='Runtime GC guard and evaluation liveness only; no model/physics/grader/identity changes',
        **runtime_metadata(), **fields)
    with path.open('x') as handle:
        json.dump(row, handle, indent=2, ensure_ascii=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    return path


def worker_kind(command, *, cwd=None):
    if not isinstance(command, (list, tuple)) or not command:
        return None
    words = [os.fspath(word) for word in command]
    if Path(words[0]).resolve() != Path(sys.executable).resolve():
        return None
    if len(words) >= 3 and words[1:3] == ['-m', EVAL_MODULE]:
        return 'eval', words[3:]
    if len(words) >= 3:
        script = Path(words[1])
        script = script if script.is_absolute() else Path(cwd or os.getcwd()) / script
        if script.resolve() == ROOT / 'scripts/run_a2_v10.py' and words[2] == 'worker':
            return 'worker', words[2:]
    return None


def read_heartbeat(path, *, pid, token):
    try:
        row = json.loads(Path(path).read_text())
        if (row.get('protocol') == PROTOCOL and row.get('pid') == pid and
            row.get('token') == token and type(row.get('sequence')) is int and row['sequence'] > 0):
            return row
    except (OSError, ValueError):
        pass
    return None


def process_group_running(pgid):
    """Include orphaned descendants; zombies have no executing work to stop."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    if sys.platform.startswith('linux'):
        found = False
        for entry in Path('/proc').iterdir():
            if not entry.name.isdigit():
                continue
            try:
                fields = (entry/'stat').read_text().rsplit(')', 1)[1].split()
                if int(fields[2]) == pgid:
                    found = True
                    if fields[0] not in ('Z', 'X'):
                        return True
            except (OSError, ValueError, IndexError):
                continue
        if found:
            return False
    # Fail conservatively when /proc evidence races or is unavailable.
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def terminate_owned_child(process, *, grace=TERM_GRACE_SECONDS):
    """The caller created this process with its own session; never use broad pkill."""
    signals = []
    # A second terminal Ctrl+C must not interrupt cleanup and orphan this child.
    protect = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN) if protect else None
    try:
        for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 5.)):
            process.poll()
            if not process_group_running(process.pid):
                break
            try:
                os.killpg(process.pid, sig)
                signals.append(signal.Signals(sig).name)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + wait
            while time.monotonic() < deadline:
                process.poll()  # Reap the leader even if its descendants remain.
                if not process_group_running(process.pid):
                    break
                time.sleep(min(.05, max(0., deadline-time.monotonic())))
    finally:
        if protect:
            signal.signal(signal.SIGINT, previous)
    return dict(signals=signals, returncode=process.poll(), process_group=process.pid,
                still_alive=process.poll() is None or process_group_running(process.pid))


def allow_parent_debugger():
    """Linux Yama allows the named parent and its descendants to collect stacks."""
    if not sys.platform.startswith('linux'):
        return False
    libc = ctypes.CDLL(None)
    return libc.prctl(0x59616D61, os.getppid(), 0, 0, 0) == 0  # PR_SET_PTRACER


def collect_native_stack(pid, path):
    try:
        with path.open('w') as output:
            result = subprocess.run(
                ['/usr/bin/gdb', '-nx', '-nh', '-batch', '-iex', 'set auto-load off',
                 '-iex', 'set debuginfod enabled off', '-ex', f'attach {pid}',
                 '-ex', 'thread apply all bt 24', '-ex', 'detach'],
                stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                timeout=20, check=False)
        return dict(path=str(path), returncode=result.returncode)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(path=str(path), error=str(exc))


def monitor_process(command, *, heartbeat_path, token, diagnostic_path, is_evaluation,
                    run_kwargs=None, stall_seconds=STALL_SECONDS, status_seconds=STATUS_SECONDS,
                    startup_stall_seconds=STARTUP_STALL_SECONDS,
                    poll_seconds=.5, term_grace=TERM_GRACE_SECONDS, trace_grace=1.,
                    display=print):
    """Independent parent timeout works even when CUDA holds the child's GIL."""
    kwargs = dict(run_kwargs or {})
    check = kwargs.pop('check', False)
    timeout = kwargs.pop('timeout', None)
    input_data = kwargs.pop('input', None)
    capture = kwargs.pop('capture_output', False)
    if capture:
        if kwargs.get('stdout') is not None or kwargs.get('stderr') is not None:
            raise ValueError('stdout/stderr cannot be combined with capture_output')
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if input_data is not None:
        if kwargs.get('stdin') is not None:
            raise ValueError('stdin cannot be combined with input')
        kwargs['stdin'] = subprocess.PIPE
    if kwargs.pop('start_new_session', True) is not True or kwargs.get('preexec_fn') is not None or 'process_group' in kwargs:
        raise ValueError('guarded workers require a dedicated process session')
    kwargs['start_new_session'] = True
    process = subprocess.Popen(command, **kwargs)
    start = last_progress = last_display = time.monotonic()
    sequence = 0
    latest = None
    stepping_started = False
    output = error_output = None

    def event(name, **fields):
        display(json.dumps(dict(event=name, pid=process.pid, **fields), ensure_ascii=False), flush=True)

    try:
        event('worker_watchdog_started', kind='evaluation' if is_evaluation else 'learning',
              stall_seconds=stall_seconds if is_evaluation else None,
              initialization_stall_seconds=startup_stall_seconds if is_evaluation else None,
              heartbeat=str(heartbeat_path))
        while True:
            try:
                output, error_output = process.communicate(input=input_data, timeout=poll_seconds)
                break
            except subprocess.TimeoutExpired:
                input_data = None
            now = time.monotonic()
            row = read_heartbeat(heartbeat_path, pid=process.pid, token=token)
            if row is not None and row['sequence'] > sequence:
                latest, sequence, last_progress = row, row['sequence'], now
                stepping_started = stepping_started or row.get('phase') in ('step_begin', 'step_end', 'step_error') or row.get('started_steps', 0) > 0
            age = now - last_progress
            limit = stall_seconds if stepping_started else startup_stall_seconds
            if now - last_display >= status_seconds:
                event('worker_progress', kind='evaluation' if is_evaluation else 'learning',
                      phase=(latest or {}).get('phase', 'worker_startup'),
                      group_id=(latest or {}).get('group_id'), group_step=(latest or {}).get('group_step'),
                      completed_steps=(latest or {}).get('completed_steps'),
                      no_progress_seconds=round(age, 1) if is_evaluation else None,
                      stall_seconds=limit if is_evaluation else None,
                      elapsed_seconds=round(now-start, 1))
                last_display = now
            reason = ('evaluation_no_progress' if is_evaluation and age >= limit else
                      'subprocess_timeout' if timeout is not None and now-start >= timeout else None)
            if reason is not None:
                diagnostic = dict(protocol=PROTOCOL, reason=reason, command=list(map(str, command)),
                    pid=process.pid, heartbeat=latest, no_progress_seconds=age,
                    elapsed_seconds=now-start, phase_budget_seconds=limit,
                    stepping_started=stepping_started, trace_dump_requested=False)
                atomic_json(diagnostic_path, diagnostic)
                event('worker_stalled', reason=reason, no_progress_seconds=round(age, 1),
                      phase=(latest or {}).get('phase'), diagnostic=str(diagnostic_path))
                # SIGUSR1 is only safe after this exact child confirms registration.
                if latest and latest.get('trace_dump_registered') is True and process.poll() is None:
                    try:
                        os.kill(process.pid, signal.SIGUSR1)
                        diagnostic['trace_dump_requested'] = True
                        time.sleep(trace_grace)
                    except ProcessLookupError:
                        pass
                if (is_evaluation and latest and latest.get('native_stack_enabled')
                        and process.poll() is None):
                    diagnostic['native_stack'] = collect_native_stack(
                        process.pid, Path(diagnostic_path).with_name('native_stack.log'))
                diagnostic['termination'] = terminate_owned_child(process, grace=term_grace)
                atomic_json(diagnostic_path, diagnostic)
                if not diagnostic['termination']['still_alive']:
                    # Drain any captured traceback/output after all owned writers stop.
                    try:
                        output, error_output = process.communicate(timeout=.2)
                    except subprocess.TimeoutExpired:
                        pass
                result = subprocess.CompletedProcess(command, 124, output, error_output)
                if reason == 'subprocess_timeout':
                    raise subprocess.TimeoutExpired(command, timeout, output=output, stderr=error_output)
                if check:
                    raise subprocess.CalledProcessError(result.returncode, command, output, error_output)
                return result
    except BaseException as error:
        termination = terminate_owned_child(process, grace=term_grace)
        atomic_json(Path(diagnostic_path).with_name('interrupted.json'), dict(protocol=PROTOCOL,
            pid=process.pid, error=repr(error), heartbeat=latest, termination=termination))
        raise
    finally:
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()
    result = subprocess.CompletedProcess(command, process.returncode, output, error_output)
    event('worker_exited', returncode=result.returncode)
    if check:
        result.check_returncode()
    return result


class WorkerRunner:
    def __init__(self, original_run, receipt):
        self.original_run, self.receipt = original_run, Path(receipt)

    def __call__(self, command, *args, **kwargs):
        matched = None if kwargs.get('shell') else worker_kind(command, cwd=kwargs.get('cwd'))
        if matched is None:
            return self.original_run(command, *args, **kwargs)
        if args:
            raise ValueError('guarded worker subprocess arguments must be keyword arguments')
        kind, worker_args = matched
        token = uuid.uuid4().hex
        directory = self.receipt.parent / 'children' / token
        directory.mkdir(parents=True)
        heartbeat = directory / 'heartbeat.json'
        rewritten = [os.fspath(command[0]), str(Path(__file__).resolve()), '--runtime-child', kind,
                     '--heartbeat', str(heartbeat), '--token', token,
                     '--parent-receipt', str(self.receipt), '--', *worker_args]
        completed = monitor_process(rewritten, heartbeat_path=heartbeat, token=token,
            diagnostic_path=directory/'stalled.json', is_evaluation=kind == 'eval', run_kwargs=kwargs)
        # Keep the public subprocess.run return contract bound to the caller's command.
        completed.args = command
        return completed


@contextmanager
def child_interception(receipt):
    original = subprocess.run
    adapter = WorkerRunner(original, receipt)
    subprocess.run = adapter
    try:
        yield adapter
    finally:
        subprocess.run = original


def _load_entrypoint():
    path = ROOT / 'scripts/run_a2_v10_formal.py'
    spec = importlib.util.spec_from_file_location('_a2_original_main_cli', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def child_main(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--runtime-child', choices=('eval', 'worker'), required=True)
    parser.add_argument('--heartbeat', type=Path, required=True)
    parser.add_argument('--token', required=True)
    parser.add_argument('--parent-receipt', type=Path, required=True)
    parser.add_argument('worker_args', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    worker_args = args.worker_args[1:] if args.worker_args[:1] == ['--'] else args.worker_args
    # Register before heavyweight imports; the parent never signals an unregistered child.
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True, chain=False)
    tracker = Heartbeat(args.heartbeat, token=args.token, trace_dump_registered=True)
    tracker.publish('runtime_initializing', native_stack_enabled=(
        args.runtime_child == 'eval' and allow_parent_debugger()))
    sys.path.insert(0, str(ROOT))
    dependency = install_capture_guard()
    entrypoint = (ROOT/'src/tasks/velocity/v10/eval_worker.py' if args.runtime_child == 'eval'
                  else ROOT/'scripts/run_a2_v10.py')
    receipt = write_receipt(args.heartbeat.parent/'runtime.json', worker_args, dependency,
                            role=args.runtime_child, parent_receipt=str(args.parent_receipt),
                            entrypoint=dict(path=str(entrypoint), sha256=sha256(entrypoint)))
    if args.runtime_child == 'eval':
        install_env_heartbeat(args.heartbeat, heartbeat=tracker)
    tracker.publish('worker_entering', runtime_receipt=str(receipt))
    try:
        if args.runtime_child == 'eval':
            sys.argv = [EVAL_MODULE, *worker_args]
            runpy.run_module(EVAL_MODULE, run_name='__main__', alter_sys=True)
        else:
            script = ROOT / 'scripts/run_a2_v10.py'
            sys.argv = [str(script), *worker_args]
            runpy.run_path(str(script), run_name='__main__')
    except SystemExit as error:
        if error.code is None or error.code == 0:
            tracker.publish('worker_completed')
        else:
            tracker.publish('worker_exception', error=repr(error))
        raise
    except BaseException as error:
        tracker.publish('worker_exception', error=repr(error))
        raise
    tracker.publish('worker_completed')
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['--runtime-child']:
        return child_main(argv)
    entrypoint = _load_entrypoint()
    mode_parser = argparse.ArgumentParser(add_help=False)
    mode_parser.add_argument('--mode', default='all')
    mode, _ = mode_parser.parse_known_args(argv)
    if '--help' in argv or '-h' in argv or mode.mode == 'check':
        return entrypoint.main(argv)
    os.environ.pop('DISPLAY', None)
    os.environ.setdefault('MUJOCO_GL', 'egl')
    dependency = install_capture_guard()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ') + '_' + uuid.uuid4().hex
    receipt = write_receipt(ROOT/'logs/main_runtime_guard'/stamp/'runtime.json', argv, dependency,
                            role='controller', entrypoint=dict(path=str(ROOT/'scripts/run_a2_v10_formal.py'),
                                sha256=sha256(ROOT/'scripts/run_a2_v10_formal.py')))
    print(json.dumps(dict(event='main_runtime_guard', receipt=str(receipt),
                         evaluation_stall_seconds=STALL_SECONDS,
                         initialization_stall_seconds=STARTUP_STALL_SECONDS)), flush=True)
    with child_interception(receipt):
        return entrypoint.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
