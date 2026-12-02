#!/usr/bin/env python3
"""Recover the completed D1/200/B candidate groups from their original traces.

Default is read-only. --apply adds independently audited caches; it never edits
the controller, checkpoint, traces, grading code, or either cost ledger.
"""
from contextlib import ExitStack
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tasks.velocity.v10 import cases, spec
from src.tasks.velocity.v10.checkpoint import sha256
from src.tasks.velocity.v10.evaluation import EpisodeMetrics
from src.tasks.velocity.v10.identity import code_fingerprint
from src.tasks.velocity.v10.setup_policy import validate_certificate

OPERATION = 'gate_D1_200_B_candidate'
LEARNING = 'learning_D1_200'
SCHEMA = 'a2-main-terminal-trace-recovery-v1'
COMPLETED_GROUPS = 56
REPLICAS = 20
RULINGS = ROOT / 'doc/sds/reviews/v10_execution_rulings.md'


def read(path):
    return json.loads(Path(path).read_text())


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2) + '\n').encode()


def bound(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha256(path), bytes=path.stat().st_size)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_identity():
    require(sha256(spec.SDS_PATH) == spec.SDS_SHA256, 'SDS document changed')
    return dict(code_sha256=code_fingerprint(), sds_sha256=spec.SDS_SHA256,
                rulings_sha256=sha256(RULINGS))


def grade_trace(path, case):
    """Use the original grader, retaining failed terminal outcomes as well."""
    before = bound(path)
    with np.load(path, allow_pickle=False) as data:
        require(int(data['schema_version']) == 2 and
                str(data['schema_name']) == 'a2-v10-trace-v2', 'unsupported terminal trace schema')
        require(str(data['timing']) ==
                'action=pre-step observation; measurement=post-step; first-terminal-inclusive',
                'trace timing identity changed')
        rows = data['rows'].copy()
        require(rows.ndim == 2 and rows.shape[1] == 20 and
                0 < len(rows) <= case['max_steps'] and np.isfinite(rows).all(),
                'invalid terminal grading rows')
        require(np.isin(rows[:, 0], range(len(EpisodeMetrics.PHASES))).all() and
                np.isin(rows[:, 11:20], (0, 1)).all(), 'invalid trace phase or boolean fields')
        require(not rows[:-1, 17:19].any(), 'trace continues after a failure/timeout terminal')
        shapes = dict(requested_command=(3,), teacher_command=(3,), action_yaw=(),
                      teacher_is_stairs=(), teacher_command_valid=(), action_route_error=(3,),
                      yaw_next=(), foot_position_local=(4, 3), contact_raw=(4,), top_upward_force=(4,))
        shapes.update({f'failure_{name}': () for name in
                       ('body_hit', 'long_hit', 'attitude', 'route_fall', 'bounds', 'timeout')})
        for key, shape in shapes.items():
            value = data[key]
            require(value.shape == (len(rows), *shape) and np.isfinite(value).all(),
                    'invalid terminal trace channel: ' + key)
    require(bound(path) == before, 'trace changed while reading')
    metric = EpisodeMetrics(case)
    metric.rows, metric.count = rows, len(rows)
    return metric.finish(completed=True), before


def prepare(run_dir):
    run_dir = Path(run_dir).expanduser().resolve()
    out = run_dir / 'evaluation' / OPERATION
    operation_dir = run_dir / 'operations' / OPERATION
    require(not (out / 'result.json').exists(), 'evaluation already completed; no recovery needed')
    paths = dict(snapshot=operation_dir / 'controller_snapshot.json',
                 progress=out / 'progress.json', manifest=out / 'cases.json',
                 physics=out / 'physical_contract.json', memory=out / 'memory_groups.jsonl',
                 learning=run_dir / 'operations' / LEARNING / 'result.json')
    sources = {key: bound(path) for key, path in paths.items()}
    snapshot, progress, document, physical = (read(paths[k]) for k in
                                              ('snapshot', 'progress', 'manifest', 'physics'))
    current = source_identity()
    require(all(snapshot.get(k) == v for k, v in current.items()), 'snapshot source/SDS/rulings mismatch')
    require(snapshot.get('worker_operation_id') == OPERATION, 'wrong interrupted operation')
    operation = snapshot['operations'][OPERATION]
    require(operation['status'] == 'running' and operation['attempts'] == 1,
            'only the original interrupted first attempt is supported')
    command = operation['command']
    require(command[1:3] == ['-m', 'src.tasks.velocity.v10.eval_worker'] and
            len(command[3:]) % 2 == 0, 'unexpected worker command')
    arguments = dict(zip(command[3::2], command[4::2]))
    require(len(arguments) * 2 == len(command[3:]), 'duplicate worker arguments')
    expected_args = {'--course': 'D1', '--suite': 'B', '--replicas': '20',
                     '--reference': 'candidate', '--output-dir': str(out), '--device': 'cuda:0'}
    require(all(arguments.get(k) == v for k, v in expected_args.items()), 'worker target mismatch')
    checkpoint = Path(snapshot['learning_checkpoint']).resolve()
    require(arguments['--model-path'] == str(checkpoint), 'worker model differs from saved checkpoint')
    learned = read(paths['learning'])
    require(snapshot['operations'][LEARNING].get('status') == 'succeeded' and
            snapshot['operations'][LEARNING]['result_sha256'] == sources['learning']['sha256'],
            'learning receipt changed')
    require(learned['round'] == 200 and learned['course'] == 'D1' and learned['gate_reached'] is True and
            learned['checkpoint'] == str(checkpoint), 'wrong learning boundary')
    sources['checkpoint'] = bound(checkpoint)
    require(learned['checkpoint_sha256'] == sources['checkpoint']['sha256'], 'checkpoint SHA mismatch')
    require(physical['sha256'] == cases.digest(physical['contract']) == snapshot['physical_sha256'] ==
            learned['physical_sha256'], 'physical contract mismatch')
    certificate = Path(snapshot['setup_certificate']['path']).resolve()
    sources['setup'] = bound(certificate)
    require(arguments['--setup-certificate'] == str(certificate) and
            sources['setup']['sha256'] == snapshot['setup_certificate']['sha256'], 'setup certificate changed')
    validate_certificate(certificate)
    manifest = document['cases']
    require(document['sds_sha256'] == spec.SDS_SHA256 and
            document['sha256'] == cases.digest(manifest) and
            manifest == cases.suite('D1', 'B', REPLICAS), 'fixed suite manifest mismatch')
    require(progress['completed_groups'] == COMPLETED_GROUPS, 'unexpected completed group count')
    require(len(manifest) > COMPLETED_GROUPS * REPLICAS, 'no unfinished groups in manifest')
    completed = manifest[:COMPLETED_GROUPS * REPLICAS]
    expected_traces = {f'trace_{case["case_sha256"]}.npz' for case in completed}
    require({p.name for p in out.glob('trace_*.npz')} == expected_traces,
            'missing completed trace or unexpected partial/later trace')
    memory = [json.loads(line) for line in paths['memory'].read_text().splitlines()]
    require(all(any(row.get('group_offset') == offset and row.get('stage') == 'after_collection'
                    for row in memory) for offset in range(0, len(completed), REPLICAS)),
            'completed groups lack recorded cleanup boundaries')
    groups, traces = [], []
    effective = total = 0
    for offset in range(0, len(completed), REPLICAS):
        batch = completed[offset:offset+REPLICAS]
        results = []
        for case in batch:
            result, evidence = grade_trace(out / f'trace_{case["case_sha256"]}.npz', case)
            results.append(result)
            traces.append(dict(evidence, case_sha256=case['case_sha256']))
        effective += sum(r['steps'] for r in results)
        total += REPLICAS * max(r['steps'] for r in results)
        key = cases.digest(dict(model=sources['checkpoint']['sha256'], cases=cases.digest(batch),
                                protocol=spec.SDS_SHA256, code=current['code_sha256'],
                                rulings=current['rulings_sha256'], physics=physical['sha256'],
                                setup=sources['setup']['sha256']))
        groups.append(dict(key=key, results=results))
    require((total, effective, total-effective) ==
            (progress['physical_samples'], progress['effective_samples'], progress['padding_samples']),
            'trace accounting differs from completed progress')
    require(all(bound(paths[k]) == sources[k] for k in paths), 'source evidence changed during recovery')
    require(source_identity() == current, 'grading source changed during recovery')
    recovery = operation_dir / 'trace_recovery'
    receipt_path, report_path = recovery / 'receipt.json', recovery / 'resource_report.json'
    receipt = dict(schema=SCHEMA, tool=bound(__file__), identity=current, sources=sources,
                   snapshot=snapshot, original_progress=progress, traces=traces,
                   recovered_groups=len(groups), recovered_cases=len(completed),
                   physical_samples_reconstructed=total, effective_samples_reconstructed=effective,
                   padding_samples_reconstructed=total-effective, new_physical_samples=0,
                   costs_refunded=0, first_terminal_source='original TraceBatchV2.save at terminal',
                   successes=sum(r['passed'] for g in groups for r in g['results']))
    report = dict(resource_protocol='recovered-host-boundary-observations-v1', enforcement='observe_only',
                  telemetry_complete=False, telemetry_errors=['continuous GPU telemetry lost with interrupted worker'],
                  gpu_total_peak_mib=None, gpu_task_peak_mib=None, gpu_capacity_mib=None,
                  host_available_min_bytes=min(row['host_available_bytes'] for row in memory),
                  process_rss_peak_bytes=max(max(row['process_rss_bytes'], row['process_peak_rss_bytes']) for row in memory),
                  resource_samples=len(memory), original_memory_log=sources['memory'],
                  recovery_receipt_path=str(receipt_path),
                  recovery_receipt_sha256=hashlib.sha256(encoded(receipt)).hexdigest())
    documents = {receipt_path: receipt, report_path: report}
    report_sha = hashlib.sha256(encoded(report)).hexdigest()
    for group in groups:
        documents[run_dir / 'evaluation/cache' / (group['key'] + '.json')] = dict(group,
            resource_report_path=str(report_path), resource_report_sha256=report_sha,
            recovered_from_terminal_traces=True, recovery_receipt_path=str(receipt_path))
    return documents, dict(recovered_groups=len(groups), recovered_cases=len(completed),
        successes=receipt['successes'], physical_samples_reconstructed=total,
        new_physical_samples=0, costs_refunded=0, recovery_receipt=str(receipt_path))


def write_new(path, document):
    if path.exists():
        require(path.read_bytes() == encoded(document), 'existing recovery artifact conflicts: ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.trace_recovery_', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(encoded(document)); handle.flush(); os.fsync(handle.fileno())
        os.link(temporary, path)  # Atomic no-clobber publication.
    finally:
        os.unlink(temporary)


def recover(run_dir, apply=False):
    run_dir = Path(run_dir).expanduser().resolve()
    with ExitStack() as stack:
        if apply:
            # Do not race an active controller or its isolated GPU worker.
            for path in (run_dir.parent / 'controller.lock', run_dir / 'controller.lock'):
                lock = stack.enter_context(path.open('r+'))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            from src.tasks.velocity.v10.gpu_lock import gpu_execution_lock
            stack.enter_context(gpu_execution_lock(blocking=False))
        documents, summary = prepare(run_dir)
        # Check ALL conflicts before adding even one artifact.
        for path, document in documents.items():
            if path.exists():
                require(path.read_bytes() == encoded(document), 'existing recovery artifact conflicts: ' + str(path))
        if apply:
            for path, document in documents.items():
                write_new(path, document)
        return dict(summary, applied=bool(apply), artifacts=len(documents))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path,
                        default=ROOT / 'logs/a2_v10/server_fresh/dynamic_N8096')
    parser.add_argument('--apply', action='store_true', help='Add verified recovery artifacts; default only checks')
    args = parser.parse_args(argv)
    print(json.dumps(recover(args.run_dir, args.apply), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
