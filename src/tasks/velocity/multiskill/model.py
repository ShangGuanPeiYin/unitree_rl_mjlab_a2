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

from src.tasks.velocity.rl.ideal_heightmap_actor_critic import CriticNormalizer, map_encoder
from src.tasks.velocity.v10.model import V10ActorCritic
from . import spec
from .fpm import FootPredictor, CONTRACT_SHA256, tensor_digest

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


ARMS = ('full','heuristic','fpm')


class LocalPerception(nn.Module):
    def __init__(self):
        super().__init__()
        self.future=nn.Sequential(nn.Linear(149,64),nn.ELU(),nn.Linear(64,32),nn.ELU())
        self.support=nn.Sequential(nn.Linear(77,32),nn.ELU(),nn.Linear(32,16),nn.ELU())
        self.fusion=nn.Sequential(nn.Linear(196,128),nn.ELU(),nn.Linear(128,64),nn.ELU())

    def forward(self,obs):
        score=obs['event_score']
        future=torch.cat((obs['future_xy'],obs['future_patches'].flatten(2)),-1)
        support=torch.cat((obs['support_xy'],obs['support_patches'].flatten(2)),-1)
        a=self.future(future)*score[...,None]
        b=self.support(support)
        return self.fusion(torch.cat((a.flatten(1),b.flatten(1),score),-1))


class MultiskillActorCritic(V10ActorCritic):
    architecture_version = 'a2-multiskill-r4-perfoot-local-v1'

    def __init__(self,perception_arm='fpm', training_profile='legacy'):
        if perception_arm not in ARMS:
            raise ValueError('unknown R4 perception arm')
        if training_profile not in ('legacy', 'recovery-v1', 'recovery-v2', 'recovery-v3'):
            raise ValueError('unknown R4 training profile')
        super().__init__()
        self.training_profile = training_profile
        self.actor.new_perception = map_encoder() if perception_arm=='full' else LocalPerception()
        self.critic_map_encoder = map_encoder()
        self.critic_normalizer = CalibratingCriticNormalizer()
        self.fpm = FootPredictor().eval().requires_grad_(False)
        if training_profile != 'legacy':
            self.critic_task_fusion = nn.Linear(16, self.critic[0].out_features, bias=False)
            nn.init.zeros_(self.critic_task_fusion.weight)
        self.register_buffer('perception_alpha',torch.tensor(0.))
        self.register_buffer('perception_version',torch.tensor(0,dtype=torch.long))
        self.register_buffer('perception_arm_code',torch.tensor(ARMS.index(perception_arm),dtype=torch.long))
        self.register_buffer('feature_mean',torch.zeros(64,dtype=torch.float64))
        self.register_buffer('feature_m2',torch.zeros(64,dtype=torch.float64))
        self.register_buffer('feature_count',torch.tensor(0,dtype=torch.long))
        self.training_round = 1
        self.learning_phase = 'CALIBRATE'
        self.source_std = self.std.detach().cpu().clone()
        self.set_training_round(1)

    @property
    def perception_arm(self):
        return ARMS[int(self.perception_arm_code)]

    @property
    def alpha(self):
        return float(self.perception_alpha)

    def checkpoint_metadata(self):
        return dict(architecture=self.architecture_version,arm=self.perception_arm,
                    alpha=self.alpha,version=int(self.perception_version),
                    fpm_hash=tensor_digest(self.fpm.state_dict()),contract=CONTRACT_SHA256)

    def perception_state(self):
        return dict(self.checkpoint_metadata(),fpm=self.fpm if int(self.perception_version)>0 else None,
                    training_round=self.training_round)

    def learning_observation_keys(self):
        """Inputs used by each training consumer while this rollout's policy is fixed."""
        common = ('proprio', 'history', 'route_error')
        critic = common + ('privileged', 'full_heightmap')
        if self.training_profile != 'legacy':
            critic += ('task_context',)
        legacy = ('heightmap',)
        new = (('published_heightmap',) if self.perception_arm == 'full' else
               ('future_xy', 'future_patches', 'support_xy', 'support_patches', 'event_score'))
        alpha = self.alpha
        calibrating = self.learning_phase == 'CALIBRATE'
        source = legacy if alpha < 1. else ()

        # During calibration only the sampled policy and S1 feature moments are evaluated.
        collection = (common + legacy) if calibrating else (critic + source)
        if alpha > 0.:
            collection += new

        # Before full migration, feature fitting and shadow imitation also read
        # the new encoder inputs even when the executed actor still uses alpha=0.
        replay = critic
        if self.learning_phase == 'PPO' or alpha < 1.:
            replay += source + new
        imitation = common + (source if self.learning_phase == 'PPO' else ()) + new
        return dict(collection=collection, replay=() if calibrating else replay, critic=critic,
                    imitation=imitation, saturation=common + ('privileged', 'heightmap'))

    @torch.no_grad()
    def publish_perception(self, *, predictor=None, alpha=None):
        if predictor is not None:
            self.fpm.load_state_dict(predictor.state_dict(),strict=True)
            self.perception_version.add_(1)
            self.fpm.eval().requires_grad_(False)
        if alpha is not None:
            if not 0.<=alpha<=1.:
                raise ValueError('invalid perception interpolation')
            self.perception_alpha.fill_(alpha)

    def new_features(self,obs):
        value=obs['published_heightmap'] if self.perception_arm=='full' else obs
        return self.actor.new_perception(value)

    def source_features(self,obs):
        with torch.no_grad():
            return self.actor.map_encoder(obs['heightmap'])

    @torch.no_grad()
    def calibrate_features(self,obs):
        if self.learning_phase!='CALIBRATE':
            raise RuntimeError('source feature scales are frozen after calibration')
        z=self.source_features(obs).double()
        n=len(z);mean=z.mean(0);delta=mean-self.feature_mean
        count=int(self.feature_count);total=count+n
        self.feature_m2.add_(((z-mean).square()).sum(0)+delta.square()*(count*n/total))
        self.feature_mean.add_(delta*(n/total));self.feature_count.fill_(total)

    def feature_scale(self):
        return (self.feature_m2/self.feature_count.clamp_min(1)).sqrt().clamp_min(.1).float()

    def train(self,mode=True):
        super().train(mode)
        self.actor.map_encoder.eval()
        if hasattr(self,'fpm'):self.fpm.eval()
        return self

    def _mean_with_feature(self,obs,z,*,frozen_common=False):
        actor=self.actor
        p=actor.normalizer(obs['proprio'])
        if frozen_common:
            with torch.no_grad():
                history=actor.history_encoder(actor.normalizer(obs['history']))
            linear=lambda layer,x:nn.functional.linear(x,layer.weight.detach(),
                                                       layer.bias.detach() if layer.bias is not None else None)
            hidden=linear(actor.mlp[0],p)+linear(actor.fusion,torch.cat((z,history),-1))
            hidden=hidden+linear(actor.route_fusion,obs['route_error'])
            for layer in actor.mlp[1:]:
                hidden=linear(layer,hidden) if isinstance(layer,nn.Linear) else layer(hidden)
            return hidden
        history=actor.history_encoder(actor.normalizer(obs['history']))
        hidden=actor.mlp[0](p)+actor.fusion(torch.cat((z,history),-1))+actor.route_fusion(obs['route_error'])
        return actor.mlp[2:](actor.mlp[1](hidden))

    def forward(self,obs):
        # No full-map validation or lookup is allowed on a local alpha=1 actor.
        if self.alpha==0.:
            z=self.source_features(obs)
        elif self.alpha==1.:
            z=self.new_features(obs)
        else:
            z=(1-self.perception_alpha)*self.source_features(obs)+self.perception_alpha*self.new_features(obs)
        return self._mean_with_feature(obs,z)

    def act(self,obs,deterministic=False):
        return self(obs) if deterministic else self.action_distribution(obs).sample()

    def shadow_action(self,obs):
        return self._mean_with_feature(obs,self.new_features(obs),frozen_common=True)

    def evaluate(self,obs):
        raw=self.critic_normalizer(torch.cat((obs['proprio'],obs['privileged']),-1))
        history=((obs['history']-self.critic_normalizer.mean[:45])/
                 self.critic_normalizer.var[:45].sqrt().clamp_min(1e-5)).clamp(-5,5)
        inputs = torch.cat((raw,self.critic_map_encoder(obs['full_heightmap']),
            self.critic_history_encoder(history),obs['route_error']),-1)
        if self.training_profile == 'legacy':
            return self.critic(inputs)
        context = obs.get('task_context')
        if context is None or context.shape != (len(inputs), 16):
            raise ValueError('recovery critic requires a [batch,16] task_context')
        hidden = self.critic[0](inputs) + self.critic_task_fusion(context)
        for index in range(1, len(self.critic)):
            hidden = self.critic[index](hidden)
        return hidden

    def set_training_round(self, number):
        phase = phase_for_round(number)
        for name, parameter in self.named_parameters():
            trainable=((phase=='PPO' and (name.startswith('actor.') or name=='std')) or
                       (phase in ('CRITIC','PPO') and name.startswith(('critic','actor.new_perception.'))))
            parameter.requires_grad_(trainable and not name.startswith(('fpm.','actor.map_encoder.')))
        self.training_round = number
        self.learning_phase = phase
        self.phase = phase
        self.actor.normalizer.eval()
        self.critic_normalizer.eval()
        self.fpm.eval()

    def update_critic_statistics(self, obs):
        raise RuntimeError('use explicit calibrate_critic in the calibration phase')

    @torch.no_grad()
    def calibrate_critic(self, raw):
        if self.learning_phase != 'CALIBRATE':
            raise RuntimeError('critic statistics are frozen outside calibration rounds')
        self.critic_normalizer.calibrate(raw)


def create_models(checkpoint=None, device='cpu',perception_arm='fpm', training_profile='legacy'):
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
        model = MultiskillActorCritic(perception_arm, training_profile)
        teacher = V10ActorCritic()
    teacher.load_state_dict(state,strict=True)
    target=model.state_dict()
    copied={key:value for key,value in state.items() if key in target and value.shape==target[key].shape}
    if set(state)-set(copied) != {'critic_map_encoder.7.weight'}:
        raise ValueError('unexpected incompatible source layers in R4 transfer')
    target.update(copied);model.load_state_dict(target,strict=True)
    model.source_std = model.std.detach().cpu().clone()
    teacher.eval().requires_grad_(False)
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


def load_inference_policy(state,device='cpu'):
    metadata=state.get('perception')
    if not isinstance(metadata,dict) or metadata.get('architecture')!=MultiskillActorCritic.architecture_version:
        raise ValueError('checkpoint is not a paired R4 perception policy')
    if metadata.get('contract')!=CONTRACT_SHA256 or metadata.get('arm') not in ARMS:
        raise ValueError('R4 perception sampling contract mismatch')
    with torch.random.fork_rng(devices=[]):
        model=MultiskillActorCritic(metadata['arm'], state.get('config', {}).get('training_profile', 'legacy'))
    model.load_state_dict(state['model'],strict=True)
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError('nonfinite paired R4 checkpoint')
    if (model.fpm.input_std<=0).any() or (model.std<=0).any():
        raise ValueError('invalid paired R4 normalization/distribution')
    if model.checkpoint_metadata()!=metadata:
        raise ValueError('paired FPM/alpha/arm metadata disagrees with model state')
    return model.to(device).eval().requires_grad_(False)
