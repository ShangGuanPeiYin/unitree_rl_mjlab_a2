"""Three-domain PPO. Only the Student mean is used for deterministic inference."""
import copy
from collections import Counter

import torch
from torch import nn

from ..velocity.v10.ppo import gae, normalize_advantage
from .descent_rewards import REWARD_TERMS
from .env import DESCENTS

TASKS = ('flat', 'up15', 'up20', 'down15', 'down20')
# Fixed exploration noise is in raw joint-offset units, before the 0.25 scale.
STD = dict(flat=.075, up15=.075, up20=.075, down15=.18, down20=.18)
INPUTS = ('proprio', 'history', 'student_map')


def quotas(worlds, stage):
    if worlds < 10 or worlds % 10 or stage not in (0, 1):
        raise ValueError('use a positive multiple of ten worlds and stage 0 or 1')
    n = worlds // 10
    sizes = dict(flat=3*n, up15=n, up20=n, down15=5*n)
    if stage:
        sizes.update(down15=n, down20=4*n)
    return sizes


def critic_input(student, obs, task):
    # No critic feature or task code is passed to Student. Scale load and torque
    # channels explicitly rather than letting raw contact impulses saturate it.
    v, contact, force, clearance, torque = obs['privileged'].split((3, 4, 12, 4, 12), dim=1)
    code = v.new_zeros((len(v), len(TASKS)))
    code[:, TASKS.index(task)] = 1.
    grid = nn.functional.avg_pool2d(obs['student_map'][:, :1], 5).flatten(1)
    return torch.cat((student.normalizer(obs['proprio']), v, contact, force/100,
                      clearance, torque/40, grid, code), 1).clamp(-5., 5.)


def normal_kl(mean, target, std):
    return .5*((mean-target)/std).square().sum(-1)


class JointPPO:
    def __init__(self, student, lr, seed, keep=.2):
        self.student = student
        self.anchor = copy.deepcopy(student).eval().requires_grad_(False)
        self.device = next(student.parameters()).device
        self.critic = nn.Sequential(nn.Linear(80+48+len(TASKS), 256), nn.ELU(),
                                    nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1)).to(self.device)
        self.optimizer = torch.optim.Adam([dict(params=student.parameters(), lr=lr),
                                           dict(params=self.critic.parameters(), lr=3e-4)])
        self.keep = keep
        self.noise = torch.Generator(device=self.device).manual_seed(seed)
        self.shuffle = torch.Generator().manual_seed(seed+1)

    def state(self):
        return dict(student=self.student.state_dict(), critic=self.critic.state_dict(),
                    optimizer=self.optimizer.state_dict(), noise=self.noise.get_state(),
                    shuffle=self.shuffle.get_state(), keep=self.keep)

    def restore(self, state):
        """Resume at a completed probe, including both independent sampling streams."""
        self._restore_parameters(state)
        self.keep = state['keep']
        self.noise.set_state(state['noise'])
        self.shuffle.set_state(state['shuffle'])

    def _restore_parameters(self, state):
        self.student.load_state_dict(state['student'], strict=True)
        self.critic.load_state_dict(state['critic'], strict=True)
        # Adam can alias a CPU checkpoint's momentum buffers after load.
        self.optimizer.load_state_dict(copy.deepcopy(state['optimizer']))

    def rollback(self, state, *, old_regression=True, reduce_lr=False):
        # A rollback must never rewind the sampling streams or undo prior protection.
        lr = self.optimizer.param_groups[0]['lr']
        self._restore_parameters(state)
        if old_regression or reduce_lr:
            lr = min(lr, max(5e-7, lr*.5))
        self.optimizer.param_groups[0]['lr'] = lr
        if old_regression:
            self.keep = min(2., self.keep*2)

    @torch.no_grad()
    def collect(self, env, task, steps):
        obs = env.observe()
        n = env.num_envs
        # Copy the independent per-tick observations to host. No in-place simulator
        # view can then overwrite an earlier time step. Only a minibatch goes back.
        storage = {k: torch.empty((steps, *obs[k].shape)) for k in INPUTS}
        track = {k: [] for k in ('mean', 'action', 'value', 'features', 'target', 'reward', 'done')}
        metrics = Counter()
        old = task not in DESCENTS
        for t in range(steps):
            for k in INPUTS:
                storage[k][t].copy_(obs[k])
            x = [obs[k] for k in INPUTS]
            mean = self.student(*x)
            target = self.anchor(*x) if old else torch.zeros_like(mean)
            noise = torch.randn(mean.shape, device=self.device, generator=self.noise)
            action = mean + STD[task]*noise
            features = critic_input(self.student, obs, task)
            value = self.critic(features).squeeze(1)
            obs, reward, done, info = env.step(action)
            track['mean'].append(mean)
            track['action'].append(action)
            track['value'].append(value)
            track['features'].append(features)
            track['target'].append(target)
            track['reward'].append(reward)
            track['done'].append(done)
            for key, v in info.get('descent', {}).items():
                metrics[key] += v.sum()
            metrics['physical'] += info['physical' if task == 'flat' else 'failed'].sum()
            if task in DESCENTS:
                metrics['front_landed'] += env.transfer.active_landing[:, :2].sum()
                metrics['rear_landed'] += env.transfer.active_landing[:, 2:].sum()
        stacked = {k: torch.stack(v) for k, v in track.items()}
        reward, done = stacked.pop('reward'), stacked.pop('done')
        last = self.critic(critic_input(self.student, obs, task)).squeeze(1)
        adv, returns = gae(reward, stacked['value'], done, last)
        stacked.update(adv=normalize_advantage(adv), returns=returns,
                       task=torch.full_like(done, TASKS.index(task), dtype=torch.long),
                       std=torch.full_like(reward, STD[task]))
        if not all(torch.isfinite(v).all() for v in stacked.values()):
            raise FloatingPointError(f'nonfinite {task} rollout')
        storage.update({k: v.cpu() for k, v in stacked.items()})
        stats = dict(steps=n*steps, reward=reward.mean().item(), reward_sum=reward.sum().item(),
                     episodes=done.sum().item(),
                     physical=int(metrics.pop('physical')),
                     **{k: v.item()/(n*steps) for k, v in metrics.items()})
        if task in DESCENTS:
            residual = stats['reward'] - sum(stats[k] for k in REWARD_TERMS)
            if abs(residual) > 1e-5:
                raise FloatingPointError(f'{task} descent reward mismatch: {residual}')
            stats['reward_residual'] = residual
        return {k: v.flatten(0, 1) for k, v in storage.items()}, stats

    def update(self, batches, epochs=3, micro=512):
        # Shuffle a single combined rollout. Each sample receives its weight once.
        data = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
        size = len(data['action'])
        totals = torch.zeros((len(TASKS), 5), device=self.device)
        actor_grad = critic_grad = 0.
        updates = 0
        for _ in range(epochs):
            for ids in torch.randperm(size, generator=self.shuffle).chunk(4):
                self.optimizer.zero_grad(set_to_none=True)
                for chunk in ids.split(micro):
                    b = {k: v[chunk].to(self.device) for k, v in data.items()}
                    std = b['std'][:, None]
                    mean = self.student(*(b[k] for k in INPUTS))
                    # Difference of Gaussian log densities at identical fixed scale.
                    ratio = (normal_kl(b['action'], b['mean'], std)
                             - normal_kl(b['action'], mean, std)).exp()
                    policy = -torch.minimum(ratio*b['adv'], ratio.clamp(.8, 1.2)*b['adv'])
                    value = self.critic(b['features']).squeeze(1)
                    clipped = b['value']+(value-b['value']).clamp(-.2, .2)
                    error = torch.maximum((value-b['returns']).square(), (clipped-b['returns']).square())
                    old = b['task'] < TASKS.index('down15')
                    keep = normal_kl(mean, b['target'], std)*old
                    loss = policy + error + self.keep*keep
                    (loss.sum()/len(ids)).backward()
                    with torch.no_grad():
                        kl = normal_kl(mean, b['mean'], std)
                        sums = torch.stack((torch.ones_like(kl), policy, error, kl, keep), 1)
                        totals.index_add_(0, b['task'], sums)
                actor_grad += float(nn.utils.clip_grad_norm_(
                    self.student.parameters(), 1., error_if_nonfinite=True))
                critic_grad += float(nn.utils.clip_grad_norm_(
                    self.critic.parameters(), 1., error_if_nonfinite=True))
                self.optimizer.step()
                updates += 1
            # Bound repeated epochs if any individual skill domain drifts.
            if (totals[:, 3] > .025*totals[:, 0]).any():
                break
        if (not torch.isfinite(totals).all()
                or not all(torch.isfinite(p).all() for net in (self.student, self.critic)
                           for p in net.parameters())):
            raise FloatingPointError('nonfinite joint update')
        stats = {}
        for task, row in zip(TASKS, totals.tolist()):
            count, *values = row
            if count:
                stats[task] = dict(zip(('policy', 'value', 'kl', 'anchor_kl'),
                                       (v/count for v in values)))
        return dict(tasks=stats, optimizer_steps=updates, actor_grad=actor_grad/updates,
                    critic_grad=critic_grad/updates, lr=self.optimizer.param_groups[0]['lr'],
                    keep=self.keep)
