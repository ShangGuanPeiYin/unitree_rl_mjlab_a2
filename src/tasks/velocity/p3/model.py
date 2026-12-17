"""Preserve the original controller exactly on its command domain."""
import copy

import torch

from ..v10.model import V10ActorCritic
from ..v10.teachers import BlindTeacher


SCHEMA = 'a2-p3-mobility-v1'


def blend_weight(command):
    # Smoothly hand back to P2 near a pure nonnegative longitudinal command.
    departure = torch.stack(((-command[:, 0]).relu(), command[:, 1].abs(),
                             .5 * command[:, 2].abs()), 1).amax(1, keepdim=True)
    t = (departure / .08).clamp(0, 1)
    return t.square() * (3 - 2 * t)


class P3Model(V10ActorCritic):
    """Fine-tune a copy of P2 with a frozen ETH gait prior for new commands.

    At initialization actor - reference is identically zero. Both actors see
    the same map, history and route. No privileged input enters the mean.
    """
    def __init__(self, p2_state):
        super().__init__()
        if p2_state is not None:
            self.load_state_dict(p2_state, strict=True)
        self.reference = copy.deepcopy(self.actor).eval().requires_grad_(False)
        self.gait = BlindTeacher()
        # P2's frozen critic had zero variance on vy and yaw requests.
        self.critic_normalizer.mean[6:9].zero_()
        self.critic_normalizer.var[6:9].copy_(self.actor.normalizer._var[0, 6:9])
        self.set_phase('P1')

    @classmethod
    def from_checkpoint(cls, path, device='cpu'):
        """Load either a P3 stage best or a resumable latest for inference."""
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state.get('schema') != SCHEMA:
            raise ValueError('expected a P3 checkpoint')
        model = cls(None)
        model.load_state_dict(state['model'], strict=True)
        return model.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def flat_target(self, obs):
        # The legacy BlindTeacher.forward adapter explicitly zeros vx <= 0.
        return self.gait.mlp(self.gait.normalizer(obs['proprio']))

    def forward(self, obs):
        self._validate(obs)
        cmd = obs['proprio'][:, 6:9]
        base = self.reference(obs)
        adapted = self.flat_target(obs) + (self.actor(obs) - base)
        return torch.lerp(base, adapted, blend_weight(cmd))
