"""Isolated full175 source reader. Only adaptation imports this module."""
from pathlib import Path
import hashlib
import torch
from .model import Policy, transfer_state, native_map_encoder
from .common.components import FrozenETHNormalizer, history_encoder, mlp, CriticNormalizer
from torch import nn

SOURCE_SHA256 = 'a9e52486bda04b3c95ee60f33c3b5971ebcd0f41680320e1c0a6877f88bbb376'


class SourceActor(nn.Module):
    """Read-only round175 actor, unavailable to PPO or deployment."""
    def __init__(self):
        super().__init__()
        self.normalizer = FrozenETHNormalizer()
        self.map_encoder = native_map_encoder()
        self.history_encoder = history_encoder()
        self.mlp = mlp([45,512,256,128,12])
        self.fusion = nn.Linear(128,512)
        self.route_fusion = nn.Linear(3,512)

    def forward(self, obs):
        features = torch.cat((self.map_encoder(obs['heightmap']),
                              self.history_encoder(self.normalizer(obs['history']))), -1)
        hidden = self.mlp[0](self.normalizer(obs['proprio'])) + self.fusion(features)
        return self.mlp[2:](self.mlp[1](hidden + self.route_fusion(obs['route_error'])))


class SourceCheckpoint(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = SourceActor()
        self.critic_map_encoder = native_map_encoder()
        self.critic_history_encoder = history_encoder()
        self.critic_normalizer = CriticNormalizer()
        self.critic = mlp([211,512,256,128,1])
        self.std = nn.Parameter(torch.full((12,),.1))

    def forward(self, obs):
        return self.actor(obs)


def load_teacher(path, device='cpu'):
    path = Path(path)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError('full175 source SHA256 mismatch')
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved['round'] != 175:
        raise ValueError('expected source round 175')
    teacher = SourceCheckpoint().eval()
    teacher.load_state_dict(saved['model'], strict=True)
    return teacher.to(device).requires_grad_(False)


def initialize(path, device='cpu'):
    teacher = load_teacher(path, device)
    policy = Policy().to(device)
    report = transfer_state(teacher.state_dict(), policy)
    report['source_sha256'] = SOURCE_SHA256
    report['source_round'] = 175
    report['copied_equal'] = all(torch.equal(policy.state_dict()[k], teacher.state_dict()[k])
                                 for k in report['copied'])
    return policy, teacher, report
