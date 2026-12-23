"""Single policy. Only initialize the proprioceptive MLP from the A2 flat gait."""
import torch
from torch import nn
from torch.distributions import Normal

from ..velocity.v10.teachers import BlindTeacher
from ..velocity.v10.model import V10ActorCritic


def initialize():
    model = V10ActorCritic()
    gait = BlindTeacher()
    model.actor.mlp.load_state_dict(gait.mlp.state_dict())
    model.actor.normalizer.load_state_dict(gait.normalizer.state_dict())
    model.set_phase('P1')
    with torch.no_grad():
        model.std.fill_(.12)
        model.critic_normalizer.var[52:64] = 200**2
        model.critic_normalizer.var[68:80] = 60**2
        model.critic_normalizer.var[21:33] = 5**2
        nn.init.zeros_(model.critic[-1].weight)
        nn.init.zeros_(model.critic[-1].bias)
    return model


def distribution(model, obs):
    return Normal(model.actor(obs), model.std.clamp(.05, .20))
