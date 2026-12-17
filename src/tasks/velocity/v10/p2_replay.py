"""P2 retention targets come from frozen P1, including on nominal rollout observations."""
from collections import defaultdict

import torch

from .replay import TASKS


class RetentionSampler:
    """One rollout only. The original P1 bank has task IDs but no width or phase."""

    def __init__(self, bank):
        self.bank = bank
        self.indices = defaultdict(list)

    def before_step(self, env, offset):
        # Automatic resets in step() replace both the case and the episode domain.
        for i, (case, state, domain) in enumerate(zip(env.current_cases, env.states,
                                                       env.domain.episodes, strict=True)):
            if domain.dynamics or domain.latency:
                continue
            if state.phase == 'RESTART':
                self.indices[(state.task, 'restart')].append(offset + i)
            elif case.get('width') == .8 and state.phase in ('WALK', 'POST_WALK'):
                self.indices[(state.task, 'narrow')].append(offset + i)

    def bind(self, rollout):
        self.rollout = rollout
        self.pools = {key: torch.tensor(ids, dtype=torch.long) for key, ids in self.indices.items()}
        return {f'{task}/{kind}': len(pool) for (task, kind), pool in self.pools.items()}

    def sample_per_task(self, n):
        # Keep task balance. Each available stratum replaces at most 1/4 of its
        # task's draws. Leave missing slots uniform and never mutate bank storage.
        old = self.bank.sample_per_task(n)
        result = dict(obs=old['obs'], actions=old['actions'])
        for (task, kind), pool in self.pools.items():
            count = min(n // 4, len(pool))
            start = TASKS.index(task) * n + (n // 4 if kind == 'restart' else 0)
            dst = slice(start, start + count)
            ids = pool[torch.randperm(len(pool), generator=self.bank.rng)[:count]]
            for key, tensor in result['obs'].items():
                tensor[dst] = self.rollout['obs'][key][ids]
            result['actions'][dst] = self.rollout['actions'][ids]
        return result
