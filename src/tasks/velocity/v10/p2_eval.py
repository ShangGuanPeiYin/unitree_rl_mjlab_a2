"""Paired P2 gates. Each finished physical episode counts once, including failures."""
from collections import Counter, defaultdict
from dataclasses import asdict
import json
import time
from pathlib import Path

import torch

from . import cases, spec
from .checkpoint import atomic_json, release_host_memory, sha256, state_fingerprint
from .evaluation import SCORING_VERSION, grade_absolute_group, grade_group, ordered_results
from .identity import code_fingerprint
from .orchestration import EventJournal


class BatchRunner:
    """One fixed-size Warp scene per compatible suite, shared across policies."""

    def __init__(self, capacity, stage, mode, device, config):
        if capacity <= 0 or mode not in ('nominal', 'perturbed', 'p2_nominal'):
            raise ValueError('invalid evaluation size or mode')
        self.capacity, self.stage, self.mode = capacity, stage, mode
        self.device, self.config = device, config
        self.env = None
        self.batches = self.steps = self.builds = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.env is not None:
            self.env.close()
            self.env = None
            release_host_memory()
            if torch.device(self.device).type == 'cuda':
                torch.cuda.empty_cache()

    def _build(self, batch):
        from .p2_env import P2Env
        from .env import V10Env
        options = dict(seed=spec.SEED, device=self.device, cases=batch, num_envs=self.capacity,
                       auto_reset=False, capture_metrics=True)
        self.builds += 1
        if self.mode == 'nominal':
            return V10Env(course='PPO', setup_enabled=True, **options)
        mode = 'nominal' if self.mode == 'p2_nominal' else self.mode
        return P2Env(stage=self.stage, mode=mode, config=self.config, **options)

    @torch.no_grad()
    def run(self, model, batch):
        count = len(batch)
        if not 0 < count <= self.capacity:
            raise ValueError('invalid evaluation batch length')
        # Keep the captured graph shape even for the tail. Padding slots are
        # outside the scheduled ID space and can never enter scores or caches.
        slots = batch + [batch[-1]] * (self.capacity - count)
        if self.env is None:
            self.env = self._build(slots)
            self.env.prepare_evaluation()
            obs = self.env.observe()
        else:
            obs = self.env.reset_evaluation(slots)
        self.batches += 1
        records = {}
        started = time.monotonic()
        for step in range(1, 1 + max(c['max_steps'] for c in batch)):
            obs, _, _, info = self.env.step(model(obs))
            self.steps += 1
            if step % 500 == 0:
                print(f'{self.mode} batch={self.batches} steps={step} completed={len(records)}/{count} '
                      f'seconds={time.monotonic()-started:.1f}', flush=True)
            for episode in info['episodes']:
                i = episode['env_id']
                if not 0 <= i < self.capacity or i in records:
                    raise RuntimeError('invalid or duplicate terminal episode')
                if i >= count:
                    continue
                quality = episode['quality']
                if quality['case_sha256'] != batch[i]['case_sha256']:
                    raise ValueError('evaluation case identity changed')
                flags = info['frame']['failure_masks']
                records[i] = dict(quality, terminal_phase=info['frame']['phase'][i],
                                  physical_failures=[name for name, mask in flags.items() if bool(mask[i])])
            if len(records) == count:
                return ordered_results(batch, records.values())
        raise RuntimeError('evaluation did not terminate every scheduled case')


def _evaluate_batch(model, batch, stage, mode, device, config):
    with BatchRunner(len(batch), stage, mode, device, config) as runner:
        return runner.run(model, batch)


def _measure(model, manifest, stage, mode, device, batch_size, cache, config, *, runner=None):
    if runner is None:
        with BatchRunner(min(batch_size, len(manifest)), stage, mode, device, config) as local:
            return _measure(model, manifest, stage, mode, device, batch_size, cache, config, runner=local)
    profile = asdict(config) if mode != 'nominal' else None
    key = cases.digest(dict(domain=profile, weights=state_fingerprint(model.state_dict()), source=code_fingerprint(),
                            manifest=cases.digest(manifest), stage=stage if mode != 'nominal' else None,
                            mode=mode, batch_size=batch_size, seed=spec.SEED))
    folder = Path(cache) / key
    results = []
    # Similar time limits reduce idle slots. Restore frozen order before grading.
    planned = sorted(manifest, key=lambda c: c['max_steps'])
    for start in range(0, len(planned), batch_size):
        batch = planned[start:start + batch_size]
        path = folder / f'{start:06d}.json'
        if path.exists():
            entry = json.loads(path.read_text())
            rows = entry['rows']
            if entry['digest'] != cases.digest(rows):
                raise ValueError('damaged evaluation cache')
        else:
            rows = ordered_results(batch, runner.run(model, batch))
            print(f'P2 {stage} {mode} {start+len(batch)}/{len(manifest)}', flush=True)
            atomic_json(path, dict(digest=cases.digest(rows), rows=rows))
        results.extend(ordered_results(batch, rows))
    return ordered_results(manifest, results)


def diagnostic_cases():
    """Two deterministic independent replicas of each of three complete route types."""
    rows = cases.suite('PPO', 'P2_DIAGNOSTIC', 2)
    return [row for row in rows if row['speed'] == .5 and (
        row['task'] == 'F_WALK' or
        row['task'] == 'F_STOP' and row['stop_mode'] == 'instant' or
        row['task'] == 'S_ROUTE' and row['stairs'] == 10 and row['width'] == .8
        and row['stop_mode'] == 'instant')]


def evaluate_diagnostic(actor, baseline, config, device, batch_size, cache, round_number):
    manifest = diagnostic_cases()
    modes = ['nominal', 'perturbed']
    if round_number == 0:
        modes.append('p2_nominal')  # Compare the zero-delay path with original P1 physics.
    comparisons = {}
    for mode in modes:
        reports = {}
        for label, model in (('p1', baseline), ('candidate', actor)):
            rows = _measure(model, manifest, 'A', mode, device, min(batch_size, len(manifest)), cache, config)
            tasks = defaultdict(list)
            for case, row in zip(manifest, rows, strict=True):
                tasks[case['task']].append({key: row[key] for key in (
                    'case_sha256', 'passed', 'reasons', 'expected_windows', 'windows',
                    'terminal_phase', 'physical_failures')})
            reports[label] = {task: dict(passed=sum(row['passed'] for row in results),
                                         total=len(results), cases=results) for task, results in tasks.items()}
        comparisons[mode] = reports
    return dict(round=round_number, suite='P2_DIAGNOSTIC', suite_sha256=cases.digest(manifest),
                modes=comparisons)


def evaluate_narrow(actor, stage, device, batch_size, cache, max_stairs):
    """Fixed 0.8 m nominal diagnostic, separate from development and final suites."""
    manifest = [c for c in cases.suite('PPO', 'P2_DIAGNOSTIC', 1) if c.get('width') == .8
                and (max_stairs is None or c.get('stairs', 0) <= max_stairs)]
    rows = _measure(actor, manifest, stage, 'nominal', device, min(batch_size, len(manifest)), cache, None)
    tasks = defaultdict(list)
    for case, row in zip(manifest, rows, strict=True):
        tasks[case['task']].append(row)
    return dict(suite_sha256=cases.digest(manifest), total=len(rows), passed_cases=sum(r['passed'] for r in rows),
                tasks={task: dict(total=len(group), passed=sum(r['passed'] for r in group),
                                  rmse_failures=sum(any(w.get('rmse', 0) > .10 for w in r['windows'].values())
                                                    for r in group), cases=group)
                       for task, group in tasks.items()})


def _failure_segments(case, row):
    """Attribute scored windows even when the endpoint is several phases later."""
    end_phase = row['terminal_phase']
    phase_names = dict(CLIMB='climb', SETUP='platform_transition', POST_WALK='platform_walk',
                       DECEL='stop', HOLD='stop', STAND='stand', RESTART='restart',
                       WALK='platform_walk' if case['task'].startswith('P_') else 'flat_walk')
    # Truncated episodes cannot attempt any later required windows.
    if 'incomplete_task' in row['reasons']:
        return {phase_names[end_phase]}
    stages = set()
    for reason in row['reasons']:
        kind, _, window = reason.partition(':')
        if kind in ('missing_top', 'missing_top_endpoint'):
            stages.add('climb')
        elif kind in ('missing_handoff', 'setup_handoff_failed'):
            stages.add('platform_transition')
        elif window in ('first_meter', 'post_meter') or kind == 'missing_first_meter':
            stages.add('platform_walk')
        elif window == 'walk_0':
            stages.add(phase_names['WALK'])
        elif window == 'walk_1':
            stages.add('restart')
        elif window.startswith('stand_') or kind in ('hold_duration', 'decel_duration'):
            stages.add('stand' if case['task'] == 'F_STAND' else 'stop')
    return stages or {'episode_quality'}


def _summary(manifest, rows):
    if len(manifest) != len(rows):
        raise ValueError('incomplete evaluation denominator')
    case_ids = [case['case_sha256'] for case in manifest]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError('duplicated case in evaluation denominator')
    counts, failures = defaultdict(list), Counter()
    segments, physical = Counter(), Counter()
    for case, row in zip(manifest, rows, strict=True):
        if (row['case_sha256'] != case['case_sha256'] or row['group_id'] != case['group_id']
                or type(row['passed']) is not bool):
            raise ValueError('case grade does not match evaluation manifest')
        counts[case['task']].append(row['passed'])
        if case['task'] == 'S_ROUTE' and case['width'] == .8:
            counts['narrow_stairs'].append(row['passed'])
        if not row['passed']:
            segments.update(_failure_segments(case, row))
            physical.update(row['physical_failures'])
            for reason in row['reasons']:
                failures[f"{case['task']}/{row['terminal_phase']}/{reason}"] += 1
    if set(counts) != set(spec.ROLES) | {'narrow_stairs'}:
        raise ValueError('missing P2 evaluation task')
    return dict(rates={k:sum(v)/len(v) for k,v in counts.items()},
                counts={k:dict(passed=sum(v), total=len(v)) for k,v in counts.items()},
                failures=dict(failures), failed_cases_by_segment=dict(segments),
                physical_failures=dict(physical))


def _formal_nominal(manifest, rows, p1_root):
    # The accepted P1 run already evaluated the immutable DAgger reference on PPO_FINAL.
    # Its evaluation journal binds those physical results and their case identifiers.
    root = Path(p1_root)
    events = {e['id']: e['payload'] for e in EventJournal(root/'controller_events.jsonl').read()}
    event = events['acceptance:V10_DAGGER_PPO_ACCEPTED']
    p1 = event['certificate']
    dagger = events['acceptance:V10_DAGGER_ACCEPTED']['certificate']
    refs = event['references']
    paths = [Path(p) for p in refs if Path(p).parent.name == 'final_PPO_FINAL_dagger'
             and Path(p).name == 'result.json']
    if len(paths) != 1 or sha256(paths[0]) != refs[str(paths[0])]:
        raise ValueError('P1 nominal DAgger final reference receipt missing or changed')
    ref = json.loads(paths[0].read_text())
    if (not ref['complete'] or ref['reference'] != 'dagger' or ref['suite'] != 'PPO_FINAL'
            or ref['course'] != 'PPO' or ref['replicas'] != 100
            or ref['planned_case_count'] != len(manifest) or ref['tested_case_count'] != len(manifest)
            or ref['model_sha256'] != dagger['model_sha256'] or ref['code_sha256'] != p1['code_sha256']
            or ref['physical_sha256'] != p1['physical_sha256'] or ref['sds_sha256'] != spec.SDS_SHA256
            or ref['suite_sha256'] != cases.digest(manifest) or ref['suite_sha256'] != p1['suite_sha256']):
        raise ValueError('incompatible nominal DAgger reference suite')
    return _nominal_grades(manifest, rows, ref['groups'])


def _nominal_grades(manifest, rows, references):
    groups = defaultdict(list)
    for case,row in zip(manifest,rows,strict=True):
        groups[case['group_id']].append(row)
    if set(groups) != set(references):
        raise ValueError('nominal group set changed')
    grades = {}
    for k, group in groups.items():
        reference = references[k]
        if (len(reference) != 100 or {r['case_sha256'] for r in reference} != {r['case_sha256'] for r in group}
                or any(r['group_id'] != k for r in reference)):
            raise ValueError('nominal reference case identifiers differ')
        absolute = grade_absolute_group(group, final=True)
        relative = grade_group(group, reference, final=True)
        grades[k] = dict(absolute=absolute, relative=relative, passed=absolute['passed'] and relative['passed'],
                         warnings=relative['warnings'], reasons=sorted(set(absolute['reasons'] + relative['reasons'])))
    return grades


def _retention_rate(candidate, baseline):
    """Fraction of the frozen P1 successes still successful on the same cases."""
    retained = eligible = 0
    for current, reference in zip(candidate, baseline, strict=True):
        if current['case_sha256'] != reference['case_sha256']:
            raise ValueError('nominal retention requires paired cases')
        if reference['passed']:
            eligible += 1
            retained += int(current['passed'])
    if not eligible:
        raise ValueError('nominal P1 baseline has no successful cases')
    return retained / eligible


def evaluate_gate(*, actor, baseline, stage, final, device, num_envs, output_dir, p1_root, cache_dir, config=None, focus=None):
    from .p2_env import STAGES, StageConfig
    if config is None:
        config = STAGES[stage]
    elif isinstance(config, dict):
        config = StageConfig(**config)
    output_dir = Path(output_dir)
    modes = {}
    formal = {}
    for mode in ('nominal','perturbed'):
        suite, replicas = ('P2_DEV', 10)
        if final:
            suite, replicas = ('PPO_FINAL', 100) if mode == 'nominal' else ('P2_ROBUST_FINAL', 20)
        manifest = cases.suite('PPO', suite, replicas)
        if focus:
            manifest = [c for c in manifest if c.get('stairs', 0) <= focus['max_stairs']]
        comparison = {}
        with BatchRunner(min(num_envs, len(manifest)), stage, mode, device, config) as runner:
            for name, model in [('candidate', actor), ('p1', baseline)]:
                rows = _measure(model, manifest, stage, mode, device, num_envs, cache_dir, config, runner=runner)
                comparison[name] = _summary(manifest, rows)
                if mode == 'nominal':
                    if name == 'candidate':
                        nominal_rows = rows
                    else:
                        retention_rate = _retention_rate(nominal_rows, rows)
                if final and mode == 'nominal' and name == 'candidate':
                    if focus and 'dagger_checkpoint' in focus:
                        # A+B waiver supplies no measured FINAL reference. Evaluate
                        # the original frozen DAgger only at the P2 nominal final.
                        from .model import V10ActorCritic
                        path = Path(focus['dagger_checkpoint'])
                        if sha256(path) != focus['dagger_sha256']:
                            raise ValueError('focus DAgger checkpoint changed')
                        dagger = V10ActorCritic()
                        dagger.load_state_dict(torch.load(path, weights_only=False, map_location='cpu', mmap=True)['keep'])
                        references = defaultdict(list)
                        for row in _measure(dagger.eval().to(device), manifest, stage, mode, device, num_envs, cache_dir, config, runner=runner):
                            references[row['group_id']].append(row)
                        formal = _nominal_grades(manifest, rows, references)
                    elif focus:
                        path = Path(focus['final_path'])
                        if sha256(path) != focus['final_sha256']:
                            raise ValueError('accepted focus reference changed')
                        ref = json.loads(path.read_text())
                        if ref['suite_sha256'] != cases.digest(manifest):
                            raise ValueError('focus nominal suite changed')
                        formal = _nominal_grades(manifest, rows, ref['dagger'])
                    else:
                        formal = _formal_nominal(manifest, rows, p1_root)
            comparison['simulation'] = dict(builds=runner.builds, batches=runner.batches, steps=runner.steps)
        comparison['delta'] = {k:v-comparison['p1']['rates'][k] for k,v in comparison['candidate']['rates'].items()}
        modes[mode] = comparison
    nominal_ok = all(modes['nominal']['delta'][task] >= -.03-1e-12 for task in spec.ROLES)
    rates = modes['perturbed']['candidate']['rates']
    worst = min(rates[k] for k in spec.ROLES)
    passed = nominal_ok and worst >= (.90 if final else .85)
    if final:
        passed = passed and rates['narrow_stairs'] >= .85 and all(g['passed'] for g in formal.values())
    report = dict(stage=stage, evaluator_source=code_fingerprint(), eval_num_envs=num_envs,
                  configuration=asdict(config), final=final, passed=passed, score=worst,
                  p1_score=min(modes['perturbed']['p1']['rates'][k] for k in spec.ROLES),
                  nominal_retention=nominal_ok, nominal_retention_rate=retention_rate, scoring=SCORING_VERSION,
                  modes=modes, formal_nominal=formal)
    atomic_json(output_dir/'evaluation.json', report)
    return report
