"""Local-only A2 actor, asymmetric critic, and checkpoint-compatible components."""
import torch
from torch import nn
from torch.distributions import Normal
from .common.components import (
    FrozenETHNormalizer, CriticNormalizer, history_encoder, map_encoder, mlp,
)

ARCHITECTURE = 'a2-watch-your-step-four-feet-v1'
ACTOR_KEYS = ('proprio', 'history', 'route_error', 'foothold_scan')
CRITIC_KEYS = ACTOR_KEYS + ('privileged', 'critic_heightmap')


def native_map_encoder():
    encoder = map_encoder()
    encoder[7] = nn.Linear(640, 64)
    return encoder


class LocalActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.normalizer = FrozenETHNormalizer()
        self.history_encoder = history_encoder()
        self.mlp = mlp([45, 512, 256, 128, 12])
        self.fusion = nn.Linear(128, 512)
        self.route_fusion = nn.Linear(3, 512)
        self.local_encoder = mlp([204, 128, 64])

    def features(self, obs):
        return self.local_encoder(obs['foothold_scan'])

    def forward(self, obs):
        z = self.features(obs)
        history = self.history_encoder(self.normalizer(obs['history']))
        hidden = self.mlp[0](self.normalizer(obs['proprio']))
        hidden = hidden + self.fusion(torch.cat((z, history), -1))
        hidden = hidden + self.route_fusion(obs['route_error'])
        return self.mlp[2:](self.mlp[1](hidden))


class VelocityAwareCriticNormalizer(CriticNormalizer):
    """Keep imported moments and resolve different reverse commands in the clipped tail."""

    def forward(self, value):
        # Current observations contain 45 proprioceptive and 35 privileged
        # features. Each history frame carries only the proprioceptive prefix.
        width = value.shape[-1]
        z = (value - self.mean[:width]) / self.var[:width].sqrt().clamp_min(1e-5)
        normalized = z.clamp(-5., 5.)
        # Only command vx (6) and observed vx (45) need more dynamic range.
        # Keep all |z| <= 5 unchanged, with a bounded extension to +/-6 so
        # the first PPO rollout can reuse the existing value function.
        for i in (6, 45):
            if i < width:
                x = z[..., i]
                normalized[..., i] += x.sign() * torch.tanh((x.abs() - 5.).clamp_min(0.) / 4.)
        return torch.where(self.continuous[:width], normalized, value)


class Policy(nn.Module):
    architecture_version = ARCHITECTURE

    def __init__(self):
        super().__init__()
        self.actor = LocalActor()
        self.critic_normalizer = VelocityAwareCriticNormalizer()
        self.critic_map_encoder = native_map_encoder()
        self.critic_history_encoder = history_encoder()
        self.critic = mlp([211, 512, 256, 128, 1])
        self.critic_local = nn.Linear(204, 512, bias=False)
        nn.init.zeros_(self.critic_local.weight)
        self.std = nn.Parameter(torch.full((12,), .1))

    def forward(self, obs):
        return self.actor({k: obs[k] for k in ACTOR_KEYS})

    def evaluate(self, obs):
        raw = self.critic_normalizer(torch.cat((obs['proprio'], obs['privileged']), -1))
        history = self.critic_normalizer(obs['history'])
        z = torch.cat((raw, self.critic_map_encoder(obs['critic_heightmap']),
                       self.critic_history_encoder(history), obs['route_error']), -1)
        hidden = self.critic[0](z) + self.critic_local(obs['foothold_scan'])
        return self.critic[1:](hidden).squeeze(-1)

    def distribution(self, obs):
        return Normal(self(obs), self.std.clamp(.05, .30))

    @torch.no_grad()
    def constrain_std(self):
        self.std.clamp_(.05, .30)

    def adaptation_parameters(self, round_number):
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith('actor.') and
                                     (round_number > 50 or name.startswith('actor.local_encoder.')))
        return [p for p in self.parameters() if p.requires_grad]

    def enable_ppo(self):
        self.requires_grad_(True)


def transfer_state(source, target):
    """Copy every compatible tensor, explicitly accounting for each source key."""
    state = target.state_dict()
    copied, replaced = [], []
    for key, value in source.items():
        if key.startswith('actor.map_encoder.'):
            replaced.append(key)
            continue
        if key not in state or state[key].shape != value.shape or state[key].dtype != value.dtype:
            raise ValueError('incompatible source parameter: ' + key)
        if not torch.isfinite(value).all():
            raise ValueError('nonfinite source parameter: ' + key)
        state[key] = value.clone()
        copied.append(key)
    new = sorted(set(state) - set(copied))
    if any(not k.startswith(('actor.local_encoder.', 'critic_local.')) for k in new):
        raise ValueError('unaccounted target parameters')
    target.load_state_dict(state, strict=True)
    return dict(copied=copied, replaced=replaced, initialized=new)
