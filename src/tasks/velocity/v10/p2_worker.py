"""Disposable CUDA processes for P2 capacity tests, diagnostics and gates."""
import os
from pathlib import Path
import sys
import time

import torch

from .checkpoint import atomic_json, release_host_memory, sha256
from .identity import code_fingerprint
from .model import V10ActorCritic
from .p2_env import P2Env, StageConfig
from .p2_eval import evaluate_gate
from .p2_train import P2Tuning, _load, _read, _sample_update, _save, _start_models, _worker
from .runtime import seed_all


def _preflight(path, manifest, device, output, config):
    from .resources import ResourceMonitor
    destination = output/'preflight.json'
    seed_all(manifest['seed'])
    start = time.monotonic()
    free_before, total = torch.cuda.mem_get_info(device)
    with ResourceMonitor(device) as monitor:
        model, baseline, learner, bank = _start_models(path, device, manifest['seed'], P2Tuning(**manifest['tuning']),
                                                       manifest.get('warm_start_p2'))
        env = P2Env(num_envs=manifest['num_envs'], seed=manifest['seed'], stage='C', mode='train', device=device,
                    config=config, max_stairs=(manifest['focus'] or {}).get('max_stairs'))
        try:
            t = time.monotonic()
            update = _sample_update(env, model, baseline, learner, bank)
            torch.cuda.synchronize(device)
            duration = time.monotonic() - t
            cycles = []
            for cycle in range(3):
                # The live C environment and optimizer survive three independent GPU evaluations.
                probe = output/'probe.pt'
                _save(probe, model.state_dict())
                torch.cuda.empty_cache()
                _worker(output, device, 'probe', cycle, sha256(probe))
                resume = _sample_update(env, model, baseline, learner, bank)
                torch.cuda.synchronize(device)
                record = _read(output/f'probe_{cycle}.json')
                record.update(std_mean=resume['std_mean'], entropy=resume['losses']['entropy'], lr=resume['lr'],
                              resumed_samples=resume['samples'], free_after_resume=torch.cuda.mem_get_info(device)[0])
                cycles.append(record)
                print(f'preflight cycle {cycle+1}/3 {record}', flush=True)
            probe.unlink()
            free_after, _ = torch.cuda.mem_get_info(device)
        finally:
            env.close()
    del env, model, baseline, learner, bank
    release_host_memory()
    torch.cuda.empty_cache()
    atomic_json(destination, dict(passed=True, manifest_sha256=sha256(output/'manifest.json'),
                                  pid=os.getpid(), cycles=cycles, stage='C', samples=update['samples'], losses=update['losses'],
                                  total_seconds=time.monotonic()-start, rollout_and_update_seconds=duration,
                                  samples_per_second=update['samples']/duration, gpu_total_bytes=total,
                                  free_bytes_before=free_before, free_bytes_after=free_after,
                                  resource_report=monitor.summary()))


def _diagnostic(output, run_id, latest, rounds, model, baseline, config, device, eval_n):
    from .p2_eval import evaluate_diagnostic
    path = output/'diagnostics'/f'{rounds:06d}.json'
    checkpoint_sha = sha256(latest)
    if path.exists():
        report = _read(path)
        if report['checkpoint_sha256'] != checkpoint_sha or report['manifest_sha256'] != run_id:
            raise ValueError('cached P2 diagnostic differs from the committed round')
        return
    report = evaluate_diagnostic(model, baseline, config, device, eval_n, output/'eval_cache', rounds)
    atomic_json(path, dict(report, checkpoint_sha256=checkpoint_sha, manifest_sha256=run_id))


def _model(weights, device):
    model = V10ActorCritic()
    model.load_state_dict(weights)
    return model.to(device).eval().requires_grad_(False)


def _probe(output, device, config, size, cycle, digest):
    from . import cases
    from .p2_eval import _evaluate_batch
    path = output/'probe.pt'
    if sha256(path) != digest:
        raise ValueError('preflight probe candidate changed')
    model = _model(_load(path), device)
    batch = cases.suite('PPO', 'P2_DIAGNOSTIC', size)[:size]
    mode = 'nominal' if cycle == '1' else 'perturbed'
    rows = _evaluate_batch(model, batch, 'C', mode, device, config)
    atomic_json(output/f'probe_{cycle}.json', dict(pid=os.getpid(), mode=mode, cases=len(rows),
                passed_cases=sum(row['passed'] for row in rows), peak_bytes=torch.cuda.max_memory_reserved(device)))


def main(output, device, run_id, kind, *args):
    from scripts.run_main_with_watchdog import install_capture_guard
    output = Path(output)
    manifest = _read(output/'manifest.json')
    source = manifest['source']
    release = output/'eval_release.json'
    if kind in ('gate', 'final') and release.exists():
        record = _read(release)
        if record['manifest_sha256'] != run_id:
            raise ValueError('P2 evaluator release belongs to another run')
        source = record['source']
    if sha256(output/'manifest.json') != run_id or source != code_fingerprint():
        raise ValueError('P2 worker manifest or code changed')
    install_capture_guard()
    print(f'P2 {kind} pid={os.getpid()} device={device}', flush=True)
    config = {k: StageConfig(**v) for k, v in manifest['curriculum'].items()}
    size = manifest['eval_batch']
    if kind == 'probe':
        return _probe(output, device, config['C'], size, *args)
    path = Path(manifest['p1_checkpoint'])
    if sha256(path) != manifest['p1_sha256']:
        raise ValueError('P1 checkpoint changed')
    if kind == 'preflight':
        return _preflight(path, manifest, device, output, config['C'])
    if kind == 'diagnostic':
        number, digest = args
        candidate = output/'latest.pt'
        stage = 'A'
    elif kind == 'narrow':
        stage, number, digest = args
        candidate = output/'latest.pt'
    elif kind in ('gate', 'final'):
        stage, directory, digest = args
        candidate = Path(directory)/'candidate.pt'
    else:
        raise ValueError('unknown P2 worker operation')
    state = _load(candidate)
    if (sha256(candidate) != digest or state['manifest_sha256'] != run_id
            or state['progress']['stage'] != stage):
        raise ValueError('P2 worker candidate changed')
    model = _model(state['model'], device)
    if kind == 'narrow':
        from .p2_eval import evaluate_narrow
        if state['progress']['round'] != int(number):
            raise ValueError('wrong narrow diagnostic round')
        report = evaluate_narrow(model, stage, device, size, output/'eval_cache',
                                 (manifest['focus'] or {}).get('max_stairs'))
        atomic_json(output/'diagnostics'/'narrow'/stage/f'{int(number):06d}.json',
                    dict(report, stage=stage, round=int(number), checkpoint_sha256=digest, manifest_sha256=run_id))
        print(f"P2 {stage} R{number} narrow nominal {report['passed_cases']}/{report['total']}", flush=True)
        return
    baseline = _model(_load(path)['model'], device)
    if kind == 'diagnostic':
        if state['progress']['round'] != int(number):
            raise ValueError('wrong diagnostic round')
        return _diagnostic(output, run_id, candidate, int(number), model, baseline, config[stage], device, size)
    final = kind == 'final'
    report = evaluate_gate(actor=model, baseline=baseline, stage=stage, final=final, device=device,
                           num_envs=size, output_dir=candidate.parent/('final' if final else 'development'),
                           config=config[stage], p1_root=manifest['p1_root'], cache_dir=output/'eval_cache',
                           focus=manifest['focus'])
    print(f"P2 evaluator={source} {stage} {kind} passed={report['passed']} score={report['score']}", flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
