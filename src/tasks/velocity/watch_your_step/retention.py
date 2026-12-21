"""Protect mastered terrain/command groups and gait using complete development reports."""
import json
from collections import Counter
from pathlib import Path

import torch

from .common import cases
from .common.gait import uneven_pair
from .common.checkpoint import sha256
from .curriculum import GRAVEL_LEVEL, manifest, lesson_groups
from .runtime import save_checkpoint


FORWARD_GAIT = ('gait:+0.30', 'gait:+0.60', 'legacy:gait:+0.30', 'legacy:gait:+0.60')
MAX_DROP = .15
MAX_STRIKES = 3
RECOVERY_LR = 2e-5


def ground_rates(report, expected):
    # The non-gravel ground groups are fixed from the gravel lesson onward.
    # Keep flat and rough separate so successful rough trials cannot hide
    # complete loss of one command on level ground.
    groups = {c['group_id']: c for c in expected}
    summaries = report['summaries']
    if (report['invalid_count'] or report['manifest_sha256'] != cases.digest(expected)
            or groups.keys() != summaries.keys()):
        raise ValueError('incomplete retention assessment')
    wins, counts = Counter(), Counter()
    for gid, case in groups.items():
        row = summaries[gid]
        if row['denominator'] != 20 or not 0 <= row['successes'] <= 20:
            raise ValueError('invalid retention group')
        terrain = case['terrain']
        if terrain['kind'] in ('flat', 'rough') and not terrain.get('gravel'):
            key = f"{terrain['kind']}:{case['command'][0]:+.2f}"
            wins[key] += row['successes']
            counts[key] += row['denominator']
    return {key: wins[key]/count for key, count in counts.items()}


def skill_rates(report, level, *, include_current=False):
    """Compare independent groups, including stairs after their promotion.

    Keep per-speed flat gait quality measurements distinct from the
    task success bit. Never baseline an unmastered group in the current lesson.
    """
    active = set() if include_current else {g['group_id'] for g in lesson_groups(level)}
    rates = {}
    for gid, row in report['summaries'].items():
        if gid not in active:
            rates['group:'+gid] = row['successes'] / row['denominator']
        if 'gait' in row:
            gait = row['gait']
            if gait['denominator'] != 20 or not 0 <= gait['quality_sum'] <= 20:
                raise ValueError('invalid gait retention evidence')
            key = f"gait:{gait['speed']:+.2f}"
            rates[key] = min(gait['successes'],gait['quality_sum']) / 20
            if 'legacy_quality_sum' in gait:
                rates['legacy:'+key] = gait['legacy_quality_sum']/20
    return rates


def protect_promotion(state, report, path):
    # Always preserve the exact pair that passed. A subsequent predictor
    # refit may change it, and a later lesson can have more total cases.
    guard = state.get('retention')
    if guard is not None and report['level'] >= GRAVEL_LEVEL:
        if not report['passed'] or not report['gait_passed'] or report['checkpoint_sha256'] != sha256(path):
            raise ValueError('promotion requires a verified passing pair')
        promoted = skill_rates(report, report['level'], include_current=True)
        guard['skills'] = {k:max(v,guard['skills'].get(k,0.)) for k,v in promoted.items()}
        guard['anchor'] = _anchor(path,report,state['round'])
        guard.pop('repair_anchor', None)


def _verify_report(report, expected, digest, level):
    if (not report['complete_suite'] or report['watch_your_step_suite'] != 'development'
            or report['level'] != level or report['checkpoint_sha256'] != digest
            or report['denominator'] != len(expected)
            or report['successes'] != sum(row['successes'] for row in report['summaries'].values())):
        raise ValueError('retention report identity mismatch')


def _anchor(path, report, number):
    return dict(path=str(path.resolve()), sha256=sha256(path), round=number,
                level=report['level'], successes=report['successes'])


def migrated_skills(report, level, previous):
    """Regrade v9 windows without comparing stricter scores with legacy peaks."""
    skills = skill_rates(report, level)
    for row in report['summaries'].values():
        gait = row.get('gait')
        if gait is None:
            continue
        key = f"gait:{gait['speed']:+.2f}"
        windows = gait['cases']
        if len(windows) != 20:
            raise ValueError('incomplete parent gait windows')
        skills['legacy:'+key] = skills[key]
        skills[key] = sum(w['quality'] for w in windows.values()
                          if w['passed'] and not uneven_pair(w['foot_peak_m'])) / 20
    for key, peak in previous.get('skills', {}).items():
        dest = 'legacy:'+key if key.startswith('gait:') else key
        skills[dest] = max(peak, skills.get(dest, 0.))
    return skills


def seed_from_parent(parent, out, saved, state, policy, predictor, learner):
    """Use an already graded import only when both networks match its evaluated file."""
    number, level = state['round'], state['curriculum']['level']
    if level < GRAVEL_LEVEL or number != state['assessed'] or 'retention' in state:
        return
    result = parent.parent/'evaluations'/f'ppo_{number:06d}'/'watch_your_step_result.json'
    if not result.exists():
        return  # Older exports without reports must earn protection at the next gate.
    report = json.loads(result.read_text())
    if report['level'] == level-1 and report['passed']:
        return  # A promotion may have refitted the predictor after this report.
    expected = manifest(level)
    rates = ground_rates(report, expected)
    # The post-assessment snapshot differs from the file that the grader hashed.
    # A same-round filename alone is not evidence of policy identity.
    graded = next((p for p in parent.parent.glob(f'ppo_{number:06d}_*.pt')
                   if sha256(p) == report['checkpoint_sha256']), None)
    if graded is None:
        raise ValueError('missing evaluated parent checkpoint')
    _verify_report(report, expected, sha256(graded), level)
    source = torch.load(graded, map_location='cpu', weights_only=False)
    if (source['code'] != saved['code'] or source['code'] != report['identity']['code_sha256']
            or source['state']['round'] != number or
            any(saved[key].keys() != source[key].keys() or
                any(not torch.equal(v, source[key][k]) for k,v in saved[key].items())
                for key in ('policy','fpm'))):
        raise ValueError('parent networks differ from evaluated checkpoint')
    if min(rates.values()) >= .90 and report['gait_passed']:
        # Capture the new reward version's clean Adam state on a reward migration.
        skills = skill_rates(report,level)
        if saved['state']['reward_version'] == 'wys-task-v9':
            previous = saved['state'].get('retention', {})
            skills = migrated_skills(report, level, previous)
            rates = {k:max(v,previous.get('best',{}).get(k,0.)) for k,v in rates.items()}
        path = save_checkpoint(out/'protected', policy, predictor, learner, state)
        anchor = _anchor(path, report, number)
        anchor['forward'] = {k:skills.get(k,0.) for k in FORWARD_GAIT}
        state['retention'] = dict(best=rates, anchor=anchor, strikes=0, skills=skills)


def assess(state, report, expected, path):
    """Return dropped command buckets. Never promote or replace the anchor on a drop."""
    level = state['curriculum']['level']
    if level < GRAVEL_LEVEL:
        return {}
    rates = ground_rates(report, expected)
    guard = state.get('retention')
    if not guard and (min(rates.values()) < .90 or not report['gait_passed']):
        return {}
    _verify_report(report, expected, sha256(path), level)
    if not guard:
        guard = state['retention'] = dict(best=rates, anchor=_anchor(path,report,state['round']), strikes=0)
    best = guard['best']
    if rates.keys() != best.keys():
        raise ValueError('retention command buckets changed')
    dropped = {k:dict(best=best[k], actual=v) for k,v in rates.items()
               if best[k]-v >= MAX_DROP-1e-9}
    current = skill_rates(report,level)
    skills = guard.setdefault('skills',current)
    if not skills.keys() <= current.keys():
        raise ValueError('missing protected task or gait group')
    for key, ref in skills.items():
        # 20 trials per group: tolerate a few misses. Recover a collapse
        # even when the larger family of terrain/speed trials still passes.
        if current[key] < .8 and ref-current[key] >= .20-1e-9:
            dropped[key] = dict(best=ref, actual=current[key])
    if dropped:
        guard['strikes'] += 1
        return dropped
    guard['strikes'] = 0
    guard['best'] = {k:max(best[k],v) for k,v in rates.items()}
    prior = guard['anchor']
    # Moving the restorable anchor must not ratchet down previously measured
    # performance or forget a single high-speed gait probe.
    guard['skills'] = {k:max(v,skills.get(k,0.)) for k,v in current.items()}
    # The v9 anchor can have zero on both stricter probes. Protect progress
    # even on a tied aggregate, before both probes qualify for promotion.
    restored = guard.get('repair_anchor', prior).get('forward', {})
    repair = any(restored.get(k, skills.get(k, 0.)) < min(.8, current.get(k, 0.))
                 for k in FORWARD_GAIT)
    better = (level, report['successes']) > (prior['level'], prior['successes'])
    if (all(v >= best[k]-.05-1e-9 for k,v in rates.items())
            and all(current[k] >= min(.8,ref) for k,ref in skills.items())):
        if report['gait_passed'] and better:
            guard['anchor'] = _anchor(path, report, state['round'])
            guard.pop('repair_anchor', None)
        elif repair:
            guard['repair_anchor'] = dict(_anchor(path, report, state['round']),
                                          forward={k:current.get(k,0.) for k in FORWARD_GAIT})
    return {}


def rollback(state, policy, predictor, learner):
    """Restore the protected pair and matching Adam moments, never clocks or costs."""
    guard = state['retention']
    anchor = guard.get('repair_anchor', guard['anchor'])
    path = Path(anchor['path'])
    if sha256(path) != anchor['sha256']:
        raise ValueError('protected checkpoint hash mismatch')
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if (saved['state']['reward_version'] != state['reward_version']
            or saved['state'].get('flat_options') != state.get('flat_options')
            or saved['state']['round'] != anchor['round']):
        raise ValueError('incompatible protected checkpoint')
    policy.load_state_dict(saved['policy'])
    predictor.load_state_dict(saved['fpm'])
    learner.optimizer.load_state_dict(saved['optimizer'])
    for group in learner.optimizer.param_groups:
        group['lr'] = max(1e-5, min(RECOVERY_LR, group['lr']*.5))
    state['fpm_refit_at'] = state['round']
    guard['low_progress_rounds'] = 0
    if guard['strikes'] >= MAX_STRIKES:
        state['phase'] = 'regression_stopped'


def after_update(state, learner, metrics):
    guard = state.get('retention')
    if not guard:
        return False
    if guard['strikes']:
        for group in learner.optimizer.param_groups:
            group['lr'] = min(group['lr'], RECOVERY_LR)
        metrics['learning_rate'] = learner.optimizer.param_groups[0]['lr']
    ratio = metrics.get('backward_progress_ratio')
    guard['low_progress_rounds'] = (guard.get('low_progress_rounds', 0)+1
                                    if ratio is not None and ratio < .80 else 0)
    return guard['low_progress_rounds'] == 3
