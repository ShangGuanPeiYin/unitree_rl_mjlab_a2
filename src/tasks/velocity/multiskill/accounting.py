"""One durable learning journal enforces project, arm and stage ceilings together."""
import json
from pathlib import Path

from src.tasks.velocity.v10.checkpoint import BudgetLedger
from .spec import STAGE_LIMITS, PILOT_ROUNDS, PROJECT_SAMPLE_CAP, ENGINEERING_SAMPLE_CAP, stage_limits


class LearningBudget(BudgetLedger):
    def __init__(self, project, config, *, pilot=False):
        super().__init__(Path(project) / 'learning_costs.jsonl')
        self.config, self.arm, self.pilot = config, config.perception, bool(pilot)
        self.per_round = config.num_envs * config.rollout
        self.arm_limit = min(config.rounds, PILOT_ROUNDS if pilot else config.rounds) * self.per_round
        self.stage_limits = {stage: rounds * self.per_round
                             for stage, rounds in stage_limits(config.training_profile).items()}
        receipt_path = Path(project) / 'continuation.json'
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt.get('kind') == 'r4-checkpoint-continuation':
                recorded = receipt['config']
                if (self.pilot or receipt['arm'] != self.arm or recorded['num_envs'] != config.num_envs
                        or recorded.get('training_profile', 'legacy') != config.training_profile
                        or recorded['rounds'] != config.rounds):
                    raise ValueError('continuation budget belongs to a different training configuration')
                offsets = receipt['budget_offsets']
                self.arm_limit += offsets['arm']
                for stage, extra in offsets['stage'].items():
                    self.stage_limits[stage] += extra
        self.project_limit = PROJECT_SAMPLE_CAP
        if config.diagnostic:
            self.arm_limit = min(self.arm_limit, ENGINEERING_SAMPLE_CAP)
            self.project_limit = ENGINEERING_SAMPLE_CAP

    def course(self, stage):
        if stage not in STAGE_LIMITS:
            raise ValueError('unknown charged stage')
        return f'{self.arm}/{stage}'

    def charged(self, stage=None):
        totals = self.totals()
        if stage is not None:
            return totals.get('learning:' + self.course(stage), 0)
        return sum(value for key, value in totals.items() if key.startswith(f'learning:{self.arm}/'))

    def limits(self, totals, stage):
        key = 'learning:' + self.course(stage)
        limits = dict(
            stage=(totals.get(key, 0), self.stage_limits[stage]),
            arm=(sum(v for k, v in totals.items() if k.startswith(f'learning:{self.arm}/')), self.arm_limit),
            project=(sum(v for k, v in totals.items() if k.startswith('learning:')), self.project_limit))

        if self.config.training_profile == 'recovery-v3' and stage != 'C' and not self.config.diagnostic:
            limits['C_reserve'] = (limits['project'][0], self.project_limit - 2000 * self.per_round)
        return limits

    def remaining(self, stage):
        return {key: cap - spent for key, (spent, cap) in self.limits(self.totals(), stage).items()}

    def can_reserve(self, samples, stage):
        return all(spent + samples <= limit for spent, limit in self.limits(self.totals(), stage).values())

    def reserve_step(self, uid, samples, stage, *, details=None):
        if type(samples) is not int or samples <= 0:
            raise ValueError('positive integer physical reservation required')
        key = 'learning:' + self.course(stage)

        def perform(handle, totals, confirmed, entries, seq):
            if uid in entries:
                prior = entries[uid]
                if prior['key'] != key or prior['samples'] != samples:
                    raise ValueError('reservation ID reused with a different physical identity')
                return False
            if self._pending:
                raise RuntimeError('physical reservation still unresolved')
            for label, (spent, limit) in self.limits(totals, stage).items():
                if spent + samples > limit:
                    raise RuntimeError(f'{label} charged physical budget exhausted: {spent}+{samples}>{limit}')
            self._write(handle, dict(seq=seq+1, op='reserve', id=uid, key=key, samples=samples,
                                     details=dict(details or {}, arm=self.arm, stage=stage, pilot=self.pilot)))
            return True
        return self._locked(perform)

    def record_round_update(self, uid, stage, samples):
        return self.record_update(uid, self.course(stage), samples)
