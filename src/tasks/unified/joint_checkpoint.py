"""Two distinct inputs: a pinned student actor, or a full post-probe PPO state."""
from dataclasses import asdict, dataclass, field
import json
import random

import numpy as np
import torch

from ..velocity.v10.checkpoint import sha256, state_fingerprint
from .evaluate import GROUPS, retention


R5000_SHA256 = '41658920bdf30b04bac55a3f7c4af70626a8410f5e41477921fe108540d61404'
E100_SHA256 = '5827a3697ccae60f807dcd2fe0f4a6ba34cd2faf1375a110d08098277161549f'
E100_REPORT_SHA256 = 'd65872f1ff7b286dbe2cd5d198dfcbda50927f0e6136d6ef943a25fbe4a9dfce'
RANK_KEYS = ('accepted', 'common_3', 'common_1', 'front_first', 'timely')
RESUME_SCHEMA = 'a2-joint-probe-1'


def warm_start(learner, path, source, profile='A'):
    """Only copy the trainable student (including normalization), never PPO or the anchor."""
    support = profile == 'support'
    name, iteration, expected = ('E100', 100, E100_SHA256) if support else ('R5000', 5000, R5000_SHA256)
    digest = sha256(path)
    if digest != expected:
        raise ValueError(f'expected the verified {name} file')
    state = torch.load(path, map_location='cpu', weights_only=True)
    archived = json.loads((path.parent / 'manifest.json').read_text())
    proof = path.parent / f'probe_s0_{iteration:05d}' / 'retention.json'
    if support and (sha256(proof) != E100_REPORT_SHA256
                    or archived['args']['reward_profile'] != 'C+pitch'
                    or not archived['args']['screen'] or archived['args']['seed'] != 1042
                    or archived['warm']['sha256'] != R5000_SHA256
                    or archived['anchor_actor'] != state_fingerprint(learner.anchor.state_dict())
                    or archived['source_report'] != source['source_report']):
        raise ValueError('incompatible E100 profile, report or anchor')
    report = json.loads(proof.read_text())
    # The embedded manifest includes tuple-valued progress, serialized as JSON arrays.
    if (state['schema'] != 'a2-unified-joint-1' or state['smoke']
            or state['stage'] != 0 or state['iteration'] != iteration
            or json.loads(json.dumps(state['manifest'])) != archived or archived['args']['smoke']
            or archived['anchor_sha256'] != source['sha256']
            or archived['physics_hz'] != 500 or archived['control_hz'] != 50
            or archived['action_clip'] is not None
            or archived['count'] != source['count'] or archived['eval_seed'] != source['eval_seed']
            or report['source_sha256'] != source['sha256'] or not report['eligible']
            or not retention(source['baseline'], report['student'], source['count'])['eligible']):
        raise ValueError(f'incompatible {name} evidence or anchor')
    fingerprint = state_fingerprint(state['student'])
    rows = {**report['student'], 'down15': report['descents']['down15']}
    if (set(rows) != {*GROUPS, 'down15'}
            or any(r['policy_sha256'] != fingerprint or r['count'] != source['count']
                   or r['seed'] != source['eval_seed'] for r in rows.values())
            or not all(torch.isfinite(t).all() for t in state['student'].values())):
        raise ValueError(f'invalid {name} student or unpaired archived probe')
    learner.student.load_state_dict(state['student'], strict=True)
    if state_fingerprint(learner.student.state_dict()) != fingerprint:
        raise ValueError(f'inexact {name} actor load')
    return dict(sha256=digest, student_sha256=fingerprint, commit=archived['commit'],
                report_sha256=sha256(proof), iteration=iteration, profile=archived['args'].get('reward_profile'),
                groups={k: {m: r[m] for m in ('initial_sha256', 'passed', 'physical', 'accepted',
                                               'front_first', 'rear_first', 'timely',
                                               'common_1', 'common_3') if m in r}
                        for k, r in rows.items()})


@dataclass
class Progress:
    """The next block and cumulative charged iterations (never rewound on rollback)."""
    stage: int = 0
    used: list = field(default_factory=lambda: [0, 0])
    attempt: int = 0
    streak: int = 0
    bad: int = 0
    low_bad: int = 0
    low_rollbacks: int = 0
    stale: int = 0
    best_common: float = 0.
    best_timely: int = 0
    best_rank: tuple = ()
    support_rank: tuple = ()
    support_iteration: int = 0
    support_bad: int = 0
    support_rollbacks: int = 0

    def advance(self):
        self.stage += 1
        self.streak = self.bad = self.low_bad = self.stale = 0
        self.best_common = self.best_timely = 0
        self.best_rank = self.support_rank = ()
        self.support_bad = self.support_iteration = 0

    def record_progress(self, row, *, deeper=False):
        better = row['common_mean'] > self.best_common or row['timely'] > self.best_timely
        self.best_common = max(self.best_common, row['common_mean'])
        self.best_timely = max(self.best_timely, row['timely'])
        self.stale = 0 if row['accepted'] or better or deeper else self.stale + 1

    def guard_support(self, row):
        """At 15 cm prefer demonstrably deeper steps over second-rear-foot timing."""
        rank = tuple(row[k] for k in RANK_KEYS)
        # A rare deeper outcome is kept as a diagnostic. Only >=4 paired cases
        # can supersede the protected policy, e.g. the 97/128 timely E100 actor.
        reliable = tuple(x if x >= 4 else 0 for x in rank[:-1]) + (rank[-1],)
        if reliable >= self.support_rank:
            self.support_rank = reliable
            self.support_iteration = self.used[0]
            self.support_bad = 0
            return False
        previous, current = self.support_rank[-1], rank[-1]
        # Give a new rare outcome one more probe, without forgetting the fallback.
        deeper = rank[:-1] > self.best_rank[:-1]
        dropped = previous - current >= 8 and 4 * current < 3 * previous
        # A deeper gait can bypass the original rear timing entirely. If it
        # disappears, losing the most advanced protected milestone also counts.
        lost_depth = next((rank[i] == 0 for i, n in enumerate(self.support_rank[:-1]) if n), False)
        self.support_bad = self.support_bad + 1 if (dropped or lost_depth) and not deeper else 0
        if self.support_bad < 2:
            return False
        self.support_bad = self.streak = 0
        self.support_rollbacks += 1
        return True

    def action(self, eligible, descents, screen):
        """One decision per evaluation. Old-skill regression takes priority."""
        action, self.streak = decision({'eligible': eligible}, descents, self.streak)
        if action == 'rollback':
            self.low_bad = self.support_bad = 0
            self.bad += 1
            return 'rollback'
        self.bad = 0
        if self.support_rank and action != 'promote' and self.guard_support(descents['down15']):
            return 'rollback_support'
        low_ok = sufficient(descents['down15'])
        self.low_bad = self.low_bad + 1 if self.stage and not low_ok else 0
        if self.low_bad >= 2:
            self.low_bad = self.streak = 0
            self.low_rollbacks += 1
            return 'rollback_low'
        return 'qualified' if screen and action == 'promote' else action


def decision(report, descents, streak):
    if not report['eligible']:
        return 'rollback', 0
    streak = streak + 1 if descents and all(map(sufficient, descents.values())) else 0
    return ('promote' if streak >= 2 else 'continue'), streak


def sufficient(row):
    return row['count'] >= 128 and 100 * row['accepted'] >= 90 * row['count']


def boundary(learner, manifest, progress, last_good, last_low, stopped=None, *, promote=False):
    """Serialize only after closing all environments and deciding any rollback."""
    numpy = np.random.get_state()
    rng = dict(torch=torch.get_rng_state(), python=random.getstate(),
               numpy=(numpy[0], numpy[1].tolist(), *numpy[2:]),
               cuda=torch.cuda.get_rng_state() if learner.device.type == 'cuda' else None)
    current = learner.state()
    if promote:
        # A screen can qualify before its final block. Keep the qualifying optimizer
        # and weights but never roll back exploration, shuffle, or global RNG state.
        for key in ('student', 'critic', 'optimizer', 'keep'):
            current[key] = last_good[key]
    bundle = dict(schema=RESUME_SCHEMA, manifest=manifest, learner=current, rng=rng,
                  progress=asdict(progress), last_good=last_good, last_low=last_low, stopped=stopped)
    bundle['fingerprint'] = state_fingerprint(bundle)
    return bundle


def resume(learner, path, manifest):
    """Reject incompatible branches or changed PPO settings before restoring state."""
    data = torch.load(path, map_location='cpu', weights_only=True)
    if data.get('schema') != RESUME_SCHEMA or data.pop('fingerprint', '') != state_fingerprint(data):
        raise ValueError('invalid joint probe boundary')
    prior = data['manifest']
    if data['stopped'] or prior['args']['smoke']:
        raise ValueError('cannot resume a stopped or smoke run')
    for name in ('schema', 'source_sha', 'anchor_sha256', 'anchor_actor', 'source_report',
                 'device', 'std', 'count', 'eval_seed', 'physics_hz', 'control_hz', 'action_clip'):
        if prior[name] != manifest[name]:
            raise ValueError(f'resume mismatch: {name}')
    for name in ('worlds', 'steps', 'lr', 'seed', 'probe_every', 'reward_profile'):
        if prior['args'][name] != manifest['args'][name]:
            raise ValueError(f'resume mismatch: {name}')
    progress = Progress(**data['progress'])
    args = manifest['args']
    if (progress.stage not in (0, 1) or (progress.stage and args['screen'])
            or progress.used[0] > args['stage_budget'] or progress.used[1] > args['high_stage_budget']
            or (progress.stage and data['last_low'] is None)):
        raise ValueError('incompatible stage or spent budget')
    if args['reward_profile'] == 'support':
        if (prior['warm']['sha256'] != E100_SHA256 or prior['warm']['report_sha256'] != E100_REPORT_SHA256
                or (not progress.stage and (not progress.support_rank or data['last_low'] is None))):
            raise ValueError('missing E100 provenance or support protection')
    learner.restore(data['learner'])
    rng = data['rng']
    torch.set_rng_state(rng['torch'])
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    if rng['cuda'] is not None:
        torch.cuda.set_rng_state(rng['cuda'])
    manifest['warm'] = prior['warm']
    manifest['resume_sha256'] = sha256(path)
    return progress, data['last_good'], data['last_low']
