"""S1-only PPO: bounded GPU batches and separate frozen-teacher retention.

Rollouts live on the CPU. Stair samples alone enter PPO and GAE normalization;
retention samples are executed by the immutable S1 mean and enter only BC.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Callable

import torch

from src.tasks.velocity.v10.model import V10ActorCritic
from src.tasks.velocity.v10.ppo import gae


S1_SHA256 = 'efa9caa8ce99e2cdff967212063e198b7ae68a6415727083b1db027f615ead24'
S1_CHECKPOINT = Path(__file__).resolve().parents[4] / 'logs/good/s1_latest.pt'
CRITIC_WARMUP_ROUNDS = 50
PPO_SETTINGS = dict(learning_rate=3e-5, epochs=5, minibatches=4,
                    gamma=.99, gae_lambda=.95, clip=.2, value_clip=.2,
                    value_coefficient=1., entropy_coefficient=.003,
                    retention_coefficient=.1, max_grad_norm=1., max_kl=.02,
                    adam_betas=(.9, .999), adam_eps=1e-8, weight_decay=0.)


def set_training_round(model, round_number: int):
    if type(round_number) is not int or round_number < 1:
        raise ValueError('round_number must be a positive integer')
    model.set_phase('P0' if round_number <= CRITIC_WARMUP_ROUNDS else 'P1')


def create_models(checkpoint=S1_CHECKPOINT, device='cpu'):
    """Strict S1 transfer; retain all critic layers except the zero value head.

    The checkpoint's optimizer, course, RNG and accounting are intentionally
    ignored. The immutable teacher is copied before zeroing the learner head.
    """
    path = Path(checkpoint)
    if hashlib.sha256(path.read_bytes()).hexdigest() != S1_SHA256:
        raise ValueError('S1 source checkpoint SHA256 mismatch')
    source = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(source, dict) or not isinstance(source.get('model'), dict):
        raise ValueError('S1 source has no complete model state')
    state = source['model']
    if any(not isinstance(t, torch.Tensor) or not torch.isfinite(t).all()
           for t in state.values()):
        raise ValueError('S1 source contains invalid model tensors')
    # Constructor randomness must not consume rollout sampling RNG.
    with torch.random.fork_rng(devices=[]):
        model = V10ActorCritic()
    model.load_state_dict(state, strict=True)
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    head = model.critic[-1]
    if not isinstance(head, torch.nn.Linear) or head.out_features != 1:
        raise ValueError('S1 critic output head is not the expected scalar Linear')
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    set_training_round(model, 1)
    model.train()
    return model.to(device), teacher.to(device)


def _obs_at(obs, indices, device):
    """Index only one microbatch; never materialize a logical observation batch."""
    return {key: value[indices.to(value.device)].to(device)
            for key, value in obs.items()}


def _finite(tensor, label):
    if not torch.isfinite(tensor).all():
        raise ValueError(f'nonfinite {label}')


class _RolloutTelemetry:
    """Bounded stair diagnostics; one small device-to-host copy per rollout."""
    def __init__(self, stair_mask, link_names=()):
        # Cache integer indices once; repeated CUDA boolean indexing would
        # synchronize the host to discover a dynamic output length each step.
        self.indices = stair_mask.nonzero().flatten()
        self.link_names = list(link_names)
        self.penalty = torch.zeros((), device=stair_mask.device)
        self.links = None
        self.link_samples = 0
        self.feet = {}

    def add(self, frame):
        penalty = frame.get('s1_contact_penalty')
        if penalty is not None:
            self.penalty += penalty.index_select(0, self.indices).sum()
        force = frame.get('nonfoot_link_force_peak')
        duration = frame.get('nonfoot_link_duration_peak')
        if force is not None and duration is not None:
            force, duration = force.index_select(0, self.indices), duration.index_select(0, self.indices)
            if self.links is None:
                self.links = torch.zeros(3, force.shape[-1], device=force.device)
                if not self.link_names:
                    self.link_names = [f'link_{i}' for i in range(force.shape[-1])]
                if len(self.link_names) != force.shape[-1]:
                    raise ValueError('nonfoot telemetry link names/shape mismatch')
            self.links[0] = torch.maximum(self.links[0], force.amax(0))
            self.links[1] = torch.maximum(self.links[1], duration.amax(0))
            self.links[2] += (force > 10.).sum(0)
            self.link_samples += force.shape[0]
        for key in ('foot_clearance', 'foot_next_edge_distance'):
            if key not in frame:
                continue
            value = frame[key].index_select(0, self.indices)
            finite = torch.isfinite(value)
            if key not in self.feet:
                # count, sum, minimum, maximum; absent surfaces have NaN and
                # contribute neither a zero height nor a false finite sample.
                self.feet[key] = torch.tensor([0., 0., torch.inf, -torch.inf],
                                               device=value.device)
            summary = self.feet[key]
            summary[0] += finite.sum()
            summary[1] += torch.where(finite, value, 0.).sum()
            summary[2] = torch.minimum(summary[2], torch.where(finite, value, torch.inf).amin())
            summary[3] = torch.maximum(summary[3], torch.where(finite, value, -torch.inf).amax())

    def finish(self):
        pieces = [self.penalty.reshape(1)]
        if self.links is not None:
            pieces.append(self.links.flatten())
        pieces.extend(self.feet.values())
        packed = torch.cat(pieces).detach().cpu().tolist()
        cursor = 1
        links = {}
        if self.links is not None:
            n = len(self.link_names)
            for i, name in enumerate(self.link_names):
                links[name] = dict(peak_force_n=packed[cursor+i],
                                  peak_duration_s=packed[cursor+n+i],
                                  control_sample_fraction_force_gt_10n=packed[cursor+2*n+i]/self.link_samples)
            cursor += 3*n
        feet = {}
        for key in self.feet:
            count, total, minimum, maximum = packed[cursor:cursor+4]
            cursor += 4
            feet[key] = dict(finite_count=int(count), mean_m=total/count if count else None,
                             min_m=minimum if count else None, max_m=maximum if count else None)
        return dict(contact_penalty_sum=packed[0],
                    stair_telemetry=dict(nonfoot_links=links,
                        link_control_samples=self.link_samples, **feet))


@torch.no_grad()
def collect_rollout(env, model, teacher, horizon=48, microbatch=256,
                    before_step: Callable[[int, int], None] | None = None,
                    on_step: Callable[[int, int], None] | None = None):
    """Collect time-major CPU storage while keeping physical episodes alive.

    ``before_step(control, N)`` reserves cost durably before physics;
    ``on_step(control, N)`` confirms execution immediately after physics. Both
    use zero-based control indices within this rollout. Callback errors abort.
    """
    if type(horizon) is not int or horizon < 1 or microbatch < 1:
        raise ValueError('positive horizon and microbatch required')
    n = int(env.num_envs)
    mask = torch.as_tensor(env.stair_mask, dtype=torch.bool, device='cpu').clone()
    if mask.shape != (n,) or not mask.any():
        raise ValueError('stair_mask must contain at least one stair environment')
    stair_ids = mask.nonzero().flatten()
    keep_ids = (~mask).nonzero().flatten()
    device = next(model.parameters()).device
    total = horizon * n
    rollout = dict(obs={}, actions=torch.empty(total, 12),
                   retention_targets=torch.zeros(total, 12),
                   stair_mask=mask.repeat(horizon))
    values = torch.zeros(horizon, n)
    log_probs = torch.zeros(horizon, n)
    rewards = torch.empty(horizon, n)
    dones = torch.empty(horizon, n, dtype=torch.bool)
    completed = successful = 0
    task_results = {}
    telemetry = _RolloutTelemetry(mask.to(device),
                                  getattr(getattr(env, 'contacts', None), 'link_names', ()))
    for control in range(horizon):
        obs = env.observe()
        start = control * n
        # Snapshot before step(), even for environments whose observe returns
        # aliases into buffers that step/reset will mutate.
        for key, value in obs.items():
            if control == 0:
                rollout['obs'][key] = torch.empty((total, *value.shape[1:]),
                                                 dtype=torch.float32)
            rollout['obs'][key][start:start+n].copy_(value)
        action = torch.empty(n, 12, device=device)
        for ids in stair_ids.split(microbatch):
            part = _obs_at(obs, ids, device)
            dist = model.action_distribution(part)
            sampled = dist.sample()
            action[ids.to(device)] = sampled
            values[control, ids] = model.evaluate(part).flatten().cpu()
            log_probs[control, ids] = dist.log_prob(sampled).sum(-1).cpu()
        for ids in keep_ids.split(microbatch):
            target = teacher(_obs_at(obs, ids, device))
            action[ids.to(device)] = target
            rollout['retention_targets'][start+ids] = target.cpu()
        _finite(action, 'sampled actions')
        _finite(values[control], 'sampled values')
        _finite(log_probs[control], 'sampled log probabilities')
        rollout['actions'][start:start+n].copy_(action)
        if before_step is not None:
            before_step(control, n)
        _, reward, done, info = env.step(action)
        if on_step is not None:
            on_step(control, n)
        _finite(reward, 'physics reward')
        rewards[control].copy_(reward)
        dones[control].copy_(done)
        for episode in info.get('episodes', []):
            completed += 1
            success = bool(episode['success'])
            successful += success
            role = episode.get('task', 'unknown')
            row = task_results.setdefault(role, dict(completed=0, successful=0))
            row['completed'] += 1
            row['successful'] += success
        telemetry.add(info.get('frame', {}))
    last_value = torch.zeros(n)
    final_obs = env.observe()
    for ids in stair_ids.split(microbatch):
        last_value[ids] = model.evaluate(_obs_at(final_obs, ids, device)).flatten().cpu()
    _finite(last_value, 'bootstrap values')
    # Retention entries remain zero, so they never get advantages even before
    # the learner selects stair rows for normalization and PPO losses.
    advantages = torch.zeros_like(values)
    returns = torch.zeros_like(values)
    a, r = gae(rewards[:, mask], values[:, mask], dones[:, mask], last_value[mask],
               gamma=PPO_SETTINGS['gamma'], lam=PPO_SETTINGS['gae_lambda'])
    advantages[:, mask] = a
    returns[:, mask] = r
    rollout.update(values=values.flatten(), log_prob=log_probs.flatten(),
                   returns=returns.flatten(), advantages=advantages.flatten())
    stats = dict(physical_samples=total, stair_samples=horizon*len(stair_ids),
                 retention_samples=horizon*len(keep_ids), completed_episodes=completed,
                 successful_episodes=successful, per_task=task_results,
                 mean_stair_reward=float(rewards[:, mask].mean()),
                 **telemetry.finish())
    return rollout, stats


class S1PPOLearner:
    """One fresh Adam; critic warmup followed by PPO with 0.1 retention BC."""
    def __init__(self, model, seed=42, microbatch=256):
        if type(microbatch) is not int or microbatch < 1:
            raise ValueError('microbatch must be a positive integer')
        self.model = model
        self.microbatch = microbatch
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=PPO_SETTINGS['learning_rate'],
            betas=PPO_SETTINGS['adam_betas'], eps=PPO_SETTINGS['adam_eps'], weight_decay=0.)
        self.rng = torch.Generator(device='cpu').manual_seed(seed)
        self.last_round = 0

    def update(self, rollout, round_number):
        set_training_round(self.model, round_number)
        joint = round_number > CRITIC_WARMUP_ROUNDS
        device = next(self.model.parameters()).device
        mask = rollout['stair_mask'].to(device='cpu', dtype=torch.bool)
        if mask.ndim != 1 or len(mask) != len(rollout['actions']):
            raise ValueError('invalid rollout stair mask')
        stair_ids = mask.nonzero().flatten()
        keep_ids = (~mask).nonzero().flatten()
        if not len(stair_ids):
            raise ValueError('PPO requires stair samples')
        for key in ('actions', 'values', 'returns', 'advantages', 'log_prob'):
            _finite(rollout[key][stair_ids], f'PPO {key}')
        _finite(rollout['retention_targets'][keep_ids], 'retention targets')
        # A compact scalar vector is fine; copying the 6 GB observation bank
        # into logical batches is specifically avoided below.
        adv = rollout['advantages'][stair_ids]
        adv_mean, adv_std = adv.mean(), adv.std(unbiased=False)
        totals = dict(policy=0., value=0., entropy=0., retention=0., kl=0., grad_norm=0.)
        updates = 0
        stopped = False
        stop_kl = None
        for _ in range(PPO_SETTINGS['epochs']):
            order = stair_ids[torch.randperm(len(stair_ids), generator=self.rng)]
            keep_order = keep_ids[torch.randperm(len(keep_ids), generator=self.rng)]
            for ids, retention_ids in zip(order.tensor_split(4), keep_order.tensor_split(4)):
                if not len(ids):
                    continue
                self.optimizer.zero_grad(set_to_none=True)
                batch = dict(policy=0., value=0., entropy=0., retention=0., kl=0.)
                count = len(ids)
                for micro_ids in ids.split(self.microbatch):
                    obs = _obs_at(rollout['obs'], micro_ids, device)
                    value = self.model.evaluate(obs).flatten()
                    target = rollout['returns'][micro_ids].to(device)
                    old_value = rollout['values'][micro_ids].to(device)
                    clipped_value = old_value + (value-old_value).clamp(-.2, .2)
                    value_loss = torch.maximum((value-target).square(),
                                               (clipped_value-target).square()).sum()/count
                    loss = value_loss
                    batch['value'] += float(value_loss.detach())
                    if joint:
                        dist = self.model.action_distribution(obs)
                        logp = dist.log_prob(rollout['actions'][micro_ids].to(device)).sum(-1)
                        log_ratio = logp-rollout['log_prob'][micro_ids].to(device)
                        ratio = log_ratio.exp()
                        advantage = ((rollout['advantages'][micro_ids]-adv_mean)/(adv_std+1e-8)).to(device)
                        policy = -torch.minimum(ratio*advantage,
                                                ratio.clamp(.8, 1.2)*advantage).sum()/count
                        entropy = dist.entropy().sum(-1).sum()/count
                        kl = ((ratio-1)-log_ratio).sum()/count
                        _finite(kl, 'approximate KL')
                        loss = loss + policy - .003*entropy
                        batch['policy'] += float(policy.detach())
                        batch['entropy'] += float(entropy.detach())
                        batch['kl'] += float(kl.detach())
                    loss.backward()
                if joint and batch['kl'] > PPO_SETTINGS['max_kl']:
                    # Discard this batch's accumulated gradient as well; no
                    # update is allowed once its measured KL exceeds the cap.
                    self.optimizer.zero_grad(set_to_none=True)
                    stopped, stop_kl = True, batch['kl']
                    break
                if joint and len(retention_ids):
                    for micro_ids in retention_ids.split(self.microbatch):
                        prediction = self.model(_obs_at(rollout['obs'], micro_ids, device))
                        target = rollout['retention_targets'][micro_ids].to(device)
                        bc = .1*(prediction-target).square().sum()/(12*len(retention_ids))
                        bc.backward()
                        batch['retention'] += float(bc.detach())
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.,
                                                           error_if_nonfinite=True)
                self.optimizer.step()
                if joint:
                    self.model.constrain_std()
                for key, value in batch.items():
                    totals[key] += value
                totals['grad_norm'] += float(grad_norm)
                updates += 1
            if stopped:
                break
        self.last_round = round_number
        metrics = {key: value/max(updates, 1) for key, value in totals.items()}
        metrics.update(updates=updates, kl_stopped=stopped, stop_kl=stop_kl,
                       phase='P1' if joint else 'P0', stair_samples=len(stair_ids),
                       retention_samples=len(keep_ids))
        return metrics

    def state_dict(self):
        return dict(schema='a2-s1-stairs-learner-v1', settings=dict(PPO_SETTINGS),
                    optimizer=self.optimizer.state_dict(), rng=self.rng.get_state(),
                    last_round=self.last_round, microbatch=self.microbatch)

    def load_state_dict(self, state):
        if (state.get('schema') != 'a2-s1-stairs-learner-v1'
                or state.get('settings') != PPO_SETTINGS
                or state.get('microbatch') != self.microbatch):
            raise ValueError('S1 PPO learner settings differ from checkpoint')
        for group in state['optimizer']['param_groups']:
            if (group['lr'] != PPO_SETTINGS['learning_rate']
                    or tuple(group['betas']) != PPO_SETTINGS['adam_betas']
                    or group['eps'] != PPO_SETTINGS['adam_eps'] or group['weight_decay'] != 0):
                raise ValueError('S1 Adam settings differ from checkpoint')
        for values in state['optimizer']['state'].values():
            for key, value in values.items():
                if isinstance(value, torch.Tensor):
                    _finite(value, f'Adam {key}')
        self.optimizer.load_state_dict(state['optimizer'])
        self.rng.set_state(state['rng'].cpu())
        self.last_round = int(state['last_round'])
