"""S1-compatible Actor with an explicitly calibrated, separately owned Critic.

The neural state_dict keeps the original native 40x30 S1 keys. Calibration
accumulators and phase metadata belong to the learner checkpoint, so importing
a policy into an evaluation model never changes the observation contract.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import torch
from torch import nn

from src.tasks.velocity.rl.ideal_heightmap_actor_critic import CriticNormalizer
from src.tasks.velocity.v10.model import V10ActorCritic
from . import spec

CALIBRATION_ROUNDS = 5
CRITIC_WARMUP_ROUNDS = 50
VARIANCE_FLOOR = 1e-4


def phase_for_round(number: int) -> str:
    if type(number) is not int or number < 1:
        raise ValueError('training round must be a positive integer')
    return 'CALIBRATE' if number <= CALIBRATION_ROUNDS else (
        'CRITIC' if number <= CRITIC_WARMUP_ROUNDS else 'PPO')


class CalibratingCriticNormalizer(CriticNormalizer):
    """Explicit Welford statistics, independent of Module.train()/eval().

    ``update`` stays disabled: only the short, auditable calibration stage can
    change population moments. Accumulation uses FP64 on the CPU, and forward
    retains the original FP32 buffers and current/history normalization.
    """

    def __init__(self):
        super().__init__()
        self.calibration_enabled = False
        self._acc_mean = torch.zeros(80, dtype=torch.float64)
        self._acc_m2 = torch.zeros(80, dtype=torch.float64)
        self._acc_count = 0
        self._command_mean = torch.zeros(3, dtype=torch.float64)
        self._command_var = torch.ones(3, dtype=torch.float64)

    def update(self, value):
        raise RuntimeError('use explicit calibrate_critic; implicit statistics updates are forbidden')

    @torch.no_grad()
    def begin_calibration(self, actor_normalizer):
        self._acc_mean.zero_()
        self._acc_m2.zero_()
        self._acc_count = 0
        self._command_mean = actor_normalizer._mean.detach().flatten()[6:9].double().cpu().clone()
        self._command_var = actor_normalizer._std.detach().flatten()[6:9].double().cpu().square().clone()
        if (not torch.isfinite(self._command_mean).all()
                or not torch.isfinite(self._command_var).all()
                or (self._command_var <= 0).any()):
            raise ValueError('invalid frozen actor command statistics')
        self.mean.zero_()
        self.var.fill_(1.)
        self.count.zero_()
        self.mean[6:9].copy_(self._command_mean)
        self.var[6:9].copy_(self._command_var)
        self.calibration_enabled = True

    @torch.no_grad()
    def calibrate(self, value):
        if not self.calibration_enabled:
            raise RuntimeError('critic calibration is closed')
        if value.ndim != 2 or value.shape[1] != 80 or not torch.isfinite(value).all():
            raise ValueError('critic calibration requires finite [B,80] observations')
        if not len(value):
            return
        value = value.detach().to(device='cpu', dtype=torch.float64)
        n = len(value)
        mean = value.mean(0)
        m2 = ((value-mean).square()).sum(0)
        delta = mean-self._acc_mean
        total = self._acc_count+n
        self._acc_m2.add_(m2 + delta.square() * (self._acc_count*n/total))
        self._acc_mean.add_(delta * (n/total))
        self._acc_count = total
        self._publish_statistics()

    @torch.no_grad()
    def _publish_statistics(self):
        if not self._acc_count:
            return
        mean = self._acc_mean.clone()
        var = (self._acc_m2/self._acc_count).clamp_min(VARIANCE_FLOOR)
        mean[6:9] = self._command_mean
        var[6:9] = self._command_var
        continuous = self.continuous.cpu()
        mean[~continuous] = 0.
        var[~continuous] = 1.
        self.mean.copy_(mean)
        self.var.copy_(var)
        self.count.fill_(self._acc_count)

    def freeze_calibration(self):
        if not self._acc_count:
            raise RuntimeError('cannot freeze an uncalibrated critic')
        self.calibration_enabled = False
        self.eval()

    def calibration_state_dict(self):
        return dict(schema='a2-multiskill-critic-calibration-v1', enabled=self.calibration_enabled,
                    count=self._acc_count, mean=self._acc_mean.clone(), m2=self._acc_m2.clone(),
                    command_mean=self._command_mean.clone(), command_var=self._command_var.clone(),
                    variance_floor=VARIANCE_FLOOR)

    @torch.no_grad()
    def load_calibration_state_dict(self, state):
        if state.get('schema') != 'a2-multiskill-critic-calibration-v1' or state.get('variance_floor') != VARIANCE_FLOOR:
            raise ValueError('critic calibration identity mismatch')
        if type(state.get('count')) is not int or state['count'] < 0 or type(state.get('enabled')) is not bool:
            raise ValueError('invalid critic calibration counters')
        for key, size in (('mean', 80), ('m2', 80), ('command_mean', 3), ('command_var', 3)):
            value = state.get(key)
            if not isinstance(value, torch.Tensor) or value.shape != (size,) or not torch.isfinite(value).all():
                raise ValueError('invalid critic calibration tensor: '+key)
        if (state['m2'] < 0).any() or (state['command_var'] <= 0).any():
            raise ValueError('invalid critic calibration variance')
        self._acc_count = state['count']
        self._acc_mean = state['mean'].double().cpu().clone()
        self._acc_m2 = state['m2'].double().cpu().clone()
        self._command_mean = state['command_mean'].double().cpu().clone()
        self._command_var = state['command_var'].double().cpu().clone()
        self.calibration_enabled = state['enabled']
        # A checkpoint must contain both identical published moments and the
        # sufficient statistics needed to continue an interrupted calibration.
        before = {key: getattr(self, key).detach().clone() for key in ('mean', 'var', 'count')}
        self._publish_statistics()
        if self._acc_count and any(not torch.equal(before[key], getattr(self, key)) for key in before):
            raise ValueError('model moments disagree with saved calibration statistics')


class MultiskillActorCritic(V10ActorCritic):
    architecture_version = 'a2-multiskill-r3-native40x30'

    def __init__(self):
        super().__init__()
        self.critic_normalizer = CalibratingCriticNormalizer()
        self.training_round = 1
        self.learning_phase = 'CALIBRATE'
        self.source_std = self.std.detach().cpu().clone()
        self.set_training_round(1)

    def set_training_round(self, number):
        phase = phase_for_round(number)
        for name, parameter in self.named_parameters():
            parameter.requires_grad_((phase == 'PPO' and (name.startswith('actor.') or name == 'std'))
                                     or (phase in ('CRITIC', 'PPO') and name.startswith('critic')))
        self.training_round = number
        self.learning_phase = phase
        self.phase = phase
        self.actor.normalizer.eval()
        self.critic_normalizer.eval()

    def update_critic_statistics(self, obs):
        raise RuntimeError('use explicit calibrate_critic in the calibration phase')

    @torch.no_grad()
    def calibrate_critic(self, raw):
        if self.learning_phase != 'CALIBRATE':
            raise RuntimeError('critic statistics are frozen outside calibration rounds')
        self.critic_normalizer.calibrate(raw)


def create_models(checkpoint=None, device='cpu'):
    """Return a strict S1 transfer and its immutable, unmodified source teacher."""
    path = Path(spec.S1_PATH if checkpoint is None else checkpoint)
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != spec.S1_SHA256:
        raise ValueError('S1 round400 checkpoint SHA256 mismatch')
    source = torch.load(path, map_location='cpu', weights_only=False)
    state = source.get('model') if isinstance(source, dict) else None
    if not isinstance(state, dict) or any(not isinstance(value, torch.Tensor)
            or not torch.isfinite(value).all() for value in state.values()):
        raise ValueError('S1 checkpoint requires a complete finite model state')
    with torch.random.fork_rng(devices=[]):
        model = MultiskillActorCritic()
    model.load_state_dict(state, strict=True)
    model.source_std = model.std.detach().cpu().clone()
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    head = model.critic[-1]
    if not isinstance(head, nn.Linear) or head.out_features != 1:
        raise ValueError('unexpected S1 critic value head')
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    model.critic_normalizer.begin_calibration(model.actor.normalizer)
    model.set_training_round(1)
    model.train()
    return model.to(device), teacher.to(device)
