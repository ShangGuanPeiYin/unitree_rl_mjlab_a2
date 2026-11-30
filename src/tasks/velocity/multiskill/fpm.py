"""R4 blind four-foot predictor and explicitly censored touchdown supervision.

Coordinates are in the *source state's yaw frame*. Event scores predict an
event within two seconds, not safety, contact correctness, or XY confidence.
"""
from __future__ import annotations

import copy
import hashlib
import json

import torch
from torch import nn

CONTRACT = dict(schema='a2-r4-foot-prediction-v1', feet=['FL', 'FR', 'RL', 'RR'],
    history=[5,45], horizon_seconds=2., horizon_physics_steps=400,
    target='next_touchdown_per_foot_in_source_yaw_frame',
    event_score='probability_of_next_touchdown_within_horizon',
    future_patch=[4,3,7,7], support_patch=[4,3,5,5],
    boundary='episode_request_perception_curriculum', normalization='train_only_command_fixed')
CONTRACT_SHA256 = hashlib.sha256(json.dumps(CONTRACT, sort_keys=True).encode()).hexdigest()
TASKS = ('UP', 'DOWN', 'FLAT', 'ROUGH', 'STOP')


def tensor_digest(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(key.encode()+str(value.dtype).encode()+str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class FootPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('input_mean', torch.zeros(225))
        self.register_buffer('input_std', torch.ones(225))
        self.net = nn.Sequential(nn.Linear(225,128), nn.LayerNorm(128), nn.LeakyReLU(.1),
            nn.Linear(128,128), nn.LayerNorm(128), nn.LeakyReLU(.1), nn.Linear(128,12))
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, history):
        if history.shape[1:] not in ((5,45), (225,)):
            raise ValueError('FPM requires five 45-dimensional causal observations')
        x = history.reshape(len(history),225)
        return self.net((x-self.input_mean)/self.input_std)

    @torch.no_grad()
    def predict(self, history):
        result = self(history)
        if not torch.isfinite(result).all():
            raise FloatingPointError('nonfinite frozen FPM prediction')
        return result[:,:8].reshape(-1,4,2), result[:,8:].sigmoid()

    @torch.no_grad()
    def fit_normalizer(self, histories):
        x = histories.reshape(-1,225).double().cpu()
        if len(x) < 2 or not torch.isfinite(x).all():
            raise ValueError('FPM normalization requires finite training data')
        mean, std = x.mean(0), x.std(0, unbiased=False).clamp_min(.001)
        for frame in range(5):
            mean[frame*45+6:frame*45+9] = 0.
            std[frame*45+6:frame*45+9] = torch.tensor([1.,.5,1.])
        self.input_mean.copy_(mean)
        self.input_std.copy_(std)

    def frozen_copy(self, device='cpu'):
        return copy.deepcopy(self).to(device).eval().requires_grad_(False)


def semantic_task(task, phase):
    if task == 'CHAIN':
        return {'CLIMB':'UP','DOWN':'DOWN','HOLD':'STOP','DECEL':'STOP',
                'APPROACH':'ROUGH','RETURN':'ROUGH'}.get(phase, 'FLAT')
    if task in ('STOP','STAND'):
        return 'STOP' if phase in ('HOLD','STAND') else 'FLAT'
    return task


def episode_split(initial_seed):
    """Stable episode assignment, never independent adjacent-frame splitting."""
    return int.from_bytes(hashlib.sha256(str(int(initial_seed)).encode()).digest()[:8], 'big') % 5 == 0


def label_trajectory(*, position, yaw, episode, request, version, physics_step,
                     event_step, event_position, event_episode, horizon=400):
    """Label aligned [T,N] source frames from sparse, confirmed raw events.

    Event arrays are dense [T,N,4] only for this bounded labeling operation;
    each event belongs to the last source frame strictly before first contact.
    No endpoint coordinate is ever substituted for an unobserved touchdown.
    An event before a censor boundary stays positive. Fully observed negatives
    require the complete horizon in one episode/request/perception version.
    """
    tmax, n = episode.shape
    shapes = ((position,(tmax,n,3)),(yaw,(tmax,n)),(request,(tmax,n,3)),
              (version,(tmax,n)),(physics_step,(tmax,n)),
              (event_step,(tmax,n,4)),(event_position,(tmax,n,4,3)),
              (event_episode,(tmax,n,4)))
    if any(tuple(x.shape) != shape for x,shape in shapes):
        raise ValueError('misaligned FPM source/event arrays')
    if tmax < 1 or (physics_step[1:] <= physics_step[:-1]).any():
        raise ValueError('FPM physical timestamps must increase monotonically')
    xy = torch.zeros(tmax,n,4,2)
    xy_mask = torch.zeros(tmax,n,4,dtype=torch.bool)
    event = torch.zeros(tmax,n,4)
    event_mask = torch.zeros_like(xy_mask)
    complete_window = torch.zeros_like(xy_mask)
    infinity = torch.iinfo(torch.long).max
    next_step = torch.full((n,4),infinity,dtype=torch.long)
    next_position = torch.zeros(n,4,3)
    end = physics_step[-1].clone()
    final_end = torch.ones(n,dtype=torch.bool)
    for t in range(tmax-1,-1,-1):
        if t+1 < tmax:
            boundary = ((episode[t] != episode[t+1]) | (version[t] != version[t+1]) |
                        (request[t] != request[t+1]).any(-1))
            end[boundary] = physics_step[t+1, boundary]
            final_end[boundary] = False
            next_step[boundary] = infinity
        known = (event_step[t] > physics_step[t,:,None]) & (event_episode[t] == episode[t,:,None])
        earlier = known & (event_step[t] < next_step)
        next_step = torch.where(earlier,event_step[t],next_step)
        next_position = torch.where(earlier[...,None],event_position[t],next_position)
        before_end=(next_step<end[:,None])|((next_step==end[:,None])&final_end[:,None])
        positive = ((next_step > physics_step[t,:,None]) &
                    (next_step <= physics_step[t,:,None]+horizon) & before_end)
        complete = physics_step[t]+horizon < end
        # At the final recorded source time the interval is observed through
        # that instant; a boundary itself belongs to the new context.
        complete |= (final_end & (physics_step[t]+horizon == end))
        delta = next_position-position[t,:,None]
        c,s = yaw[t].cos()[:,None],yaw[t].sin()[:,None]
        target = torch.stack((c*delta[...,0]+s*delta[...,1],-s*delta[...,0]+c*delta[...,1]),-1)
        xy[t] = torch.where(positive[...,None],target,0.)
        xy_mask[t] = positive
        event[t] = positive.float()
        event_mask[t] = positive | complete[:,None]
        complete_window[t] = complete[:,None]
    return dict(xy=xy,xy_mask=xy_mask,event=event,event_mask=event_mask,complete_window=complete_window)


def masked_loss(prediction, target, task):
    """Equal active-task weight; each foot owns its valid denominator."""
    result = prediction.sum()*0.
    active = 0
    for index in torch.unique(task).tolist():
        rows = task == index
        pieces = []
        for foot in range(4):
            coordinate_mask = rows & target['xy_mask'][:,foot]
            score_mask = rows & target['event_mask'][:,foot]
            terms = []
            if coordinate_mask.any():
                terms.append(nn.functional.huber_loss(
                    prediction[coordinate_mask,2*foot:2*foot+2],
                    target['xy'][coordinate_mask,foot],delta=.01)/.01)
            if score_mask.any():
                terms.append(.05*nn.functional.binary_cross_entropy_with_logits(
                    prediction[score_mask,8+foot],target['event'][score_mask,foot]))
            if terms:
                pieces.append(sum(terms))
        if pieces:
            result = result+sum(pieces)/len(pieces)
            active += 1
    return result/max(active,1)
