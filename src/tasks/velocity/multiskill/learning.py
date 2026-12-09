"""All-task on-policy PPO, independent teacher BC, and bounded CPU rollouts."""
from __future__ import annotations

from collections import Counter
import math
from typing import Callable

import torch

from .model import (CALIBRATION_ROUNDS, CRITIC_WARMUP_ROUNDS,
                    create_models, phase_for_round)
from .fpm_supervision import PerceptionSupervisor

PPO_SETTINGS = dict(learning_rate=3e-5, epochs=5, minibatches=4,
                    gamma=.99, gae_lambda=.95, clip=.2, value_clip=.2,
                    value_coefficient=1., entropy_coefficient=.003,
                    s1_bc_coefficient=.02, eth_bc_coefficient=.05,
                    max_grad_norm=1., max_kl=.02,
                    adam_betas=(.9, .999), adam_eps=1e-8, weight_decay=0.)
DOMAIN_NAMES = {0: 'none', 1: 'S1', 2: 'ETH'}


def upgrade_legacy_checkpoint(saved, model):
    """Adapt a verified legacy payload for one strict recovery-v1 restore, leaving the source intact."""
    learner = saved['learner']
    if model.training_profile != 'recovery-v1' or learner.get('training_profile', 'legacy') != 'legacy':
        raise ValueError('upgrade requires a legacy learner and a recovery-v1 target model')
    old_model = saved['model']
    new_weight = 'critic_task_fusion.weight'
    target = model.state_dict()
    if old_model.keys() != target.keys() - {new_weight}:
        raise ValueError('legacy model parameters or buffers differ from the recovery source architecture')
    for name, value in old_model.items():
        if value.shape != target[name].shape or value.dtype != target[name].dtype:
            raise ValueError('legacy tensor differs from the recovery parameter or buffer: ' + name)

    # Adam saves integer IDs rather than parameter names. Recover the legacy model's
    # parameter order from its state_dict, ignoring buffers, and map to the new order.
    new_ids = {name: index for index, (name, _) in enumerate(model.named_parameters())}
    old_names = [name for name in old_model if name in new_ids]
    if old_names != [name for name in new_ids if name != new_weight]:
        raise ValueError('legacy Adam parameter order changed')
    optimizer = learner['optimizer']
    groups = optimizer['param_groups']
    if len(groups) != 1 or groups[0]['params'] != list(range(len(old_names))):
        raise ValueError('invalid legacy Adam parameter group')
    migrated_moments = {}
    for key, moments in optimizer['state'].items():
        if type(key) is not int or not 0 <= key < len(old_names):
            raise ValueError('unknown legacy Adam parameter ID')
        name = old_names[key]
        if not all(k in moments and moments[k].shape == target[name].shape
                   for k in ('exp_avg', 'exp_avg_sq')):
            raise ValueError('invalid legacy Adam moments for ' + name)
        migrated_moments[new_ids[name]] = moments
    migrated_optimizer = dict(optimizer, state=migrated_moments,
                              param_groups=[dict(groups[0], params=list(new_ids.values()))])
    migrated_model = dict(old_model)
    migrated_model[new_weight] = torch.zeros_like(target[new_weight], device='cpu')
    return dict(saved, model=migrated_model, learner=dict(learner, training_profile='recovery-v1',
                                                         optimizer=migrated_optimizer))


def _finite(value, label):
    if not torch.isfinite(value).all():
        raise FloatingPointError('nonfinite '+label)


def _obs_at(observations, indices, device, keys=None):
    """Copy only one microbatch, never an entire logical observation batch."""
    selected = observations.keys() if keys is None else keys
    batch = {}
    for key in selected:
        value = observations[key]
        batch[key] = value.index_select(0, indices.to(value.device)).to(device)
    return batch


def generalized_advantages(rewards, values, done, last_value, *, truncated=None,
                           terminal_values=None, gamma=.99, lam=.95):
    """Task endings have zero bootstrap; explicit time-limit cuts bootstrap once.

    Both kinds end the GAE recurrence, so a reset episode can never contribute
    its value/advantage to the preceding trajectory. A rollout boundary alone
    does not terminate the physical task.
    """
    if rewards.shape != values.shape or rewards.shape != done.shape or rewards.ndim != 2:
        raise ValueError('GAE expects matching [T,N] arrays')
    if done.dtype != torch.bool or last_value.shape != rewards.shape[1:]:
        raise ValueError('invalid GAE done/bootstrap arrays')
    truncated = torch.zeros_like(done) if truncated is None else truncated
    terminal_values = torch.zeros_like(values) if terminal_values is None else terminal_values
    if truncated.shape != done.shape or truncated.dtype != torch.bool or terminal_values.shape != values.shape:
        raise ValueError('invalid time-limit bootstrap arrays')
    if (truncated & ~done).any():
        raise ValueError('truncation must end the physical episode')
    for name, value in (('rewards', rewards), ('values', values), ('last_value', last_value),
                        ('terminal_values', terminal_values)):
        _finite(value, 'GAE '+name)
    advantages = torch.empty_like(values)
    tail = torch.zeros_like(last_value)
    for t in range(len(rewards)-1, -1, -1):
        live = (~done[t]).to(values.dtype)
        next_value = last_value if t == len(rewards)-1 else values[t+1]
        bootstrap = next_value*live + torch.where(truncated[t], terminal_values[t], 0.)
        delta = rewards[t] + gamma*bootstrap - values[t]
        tail = delta + gamma*lam*live*tail
        advantages[t] = tail
    return advantages, advantages+values


@torch.no_grad()
def _evaluate_in_batches(model, obs, microbatch, ids=None, *, keys=None):
    device = next(model.parameters()).device
    n = len(obs['proprio'])
    ids = torch.arange(n) if ids is None else ids.cpu()
    values = torch.zeros(n)
    for part in ids.split(microbatch):
        values[part] = model.evaluate(_obs_at(obs, part, device, keys)).flatten().cpu()
    _finite(values, 'bootstrap value')
    return values


def _current_cases(env):
    accessor = getattr(env, 'teacher_cases', None)
    cases = accessor() if callable(accessor) else getattr(env, 'current_cases', None)
    if cases is None:
        return [{'task': 'unknown'} for _ in range(env.num_envs)]
    if len(cases) != env.num_envs:
        raise ValueError('teacher cases do not cover every environment')
    return cases


class _RecoveryMeasurements:
    """Accumulate measurements from the just-executed control step, before episode reset."""

    def __init__(self):
        self.reward_keys = None
        self.sums = {}

    def add(self, info, task_ids, task_names):
        frame = info['frame']
        command = frame['command']
        actual = torch.cat((frame['v_body'][:, :2], frame['yaw_rate'][:, None]), dim=1)
        weighted = info['reward_terms']['weighted']
        if self.reward_keys is None:
            self.reward_keys = tuple(sorted(weighted))
        if weighted.keys() != set(self.reward_keys):
            raise ValueError('weighted reward terms changed within the recovery rollout')
        terms = torch.stack([weighted[key] for key in self.reward_keys], dim=1)
        values = torch.cat((command, actual, (actual - command).square(), terms), dim=1)
        # Reduce a single small matrix on CPU, without per-role CUDA synchronizations.
        values = values.cpu().double()
        sums = values.new_zeros((len(task_names), values.shape[1]))
        sums.index_add_(0, task_ids, values)
        for task, row in zip(task_names, sums, strict=True):
            if task in self.sums:
                self.sums[task].add_(row)
            else:
                self.sums[task] = row.clone()
        return values

    def publish(self, per_task):
        axes = ('vx', 'vy', 'yaw_rate')
        for task, total in self.sums.items():
            row = per_task[task]
            means = total / row['physical_samples']
            row['mean_command'] = dict(zip(axes, means[:3].tolist(), strict=True))
            row['mean_actual_velocity'] = dict(zip(axes, means[3:6].tolist(), strict=True))
            row['velocity_rmse'] = dict(zip(axes, means[6:9].sqrt().tolist(), strict=True))
            row['mean_reward_terms'] = dict(zip(self.reward_keys, means[9:].tolist(), strict=True))
            row.setdefault('termination_reasons', {})
            for key in ('task_completed', 'physical_failure', 'timeout'):
                row.setdefault(key, 0)


@torch.no_grad()
def collect_rollout(env, model, teachers=None, horizon=48, microbatch=256,
                    before_step: Callable[[int, int], None] | None = None,
                    on_step: Callable[[int, int], None] | None = None,
                    round_number=None,fpm_collector=None):
    """Sample the current policy in *every* lane; teacher targets are auxiliary.

    Call ``learner.prepare_round(number)`` first. During calibration, only raw
    80-dimensional critic observations are retained; no unused 6-GB map bank is
    allocated. Callbacks reserve/confirm physical cost around each real step.
    """
    if type(horizon) is not int or horizon < 1 or type(microbatch) is not int or microbatch < 1:
        raise ValueError('positive rollout horizon and microbatch required')
    number = getattr(model, 'training_round', 1) if round_number is None else round_number
    phase = getattr(model, 'phase_for_round', phase_for_round)(number)
    if getattr(model, 'training_round', number) != number or getattr(model, 'learning_phase', phase) != phase:
        raise ValueError('prepare model training round before sampling')
    n = int(env.num_envs)
    if n < 1:
        raise ValueError('at least one physical environment is required')
    device = next(model.parameters()).device
    ids = torch.arange(n)
    total = n*horizon
    calibration = phase == 'CALIBRATE'
    get_keys = getattr(model, 'learning_observation_keys', None)
    keys = get_keys() if get_keys is not None else {}
    rollout = dict(phase=phase, round=number, physical_samples=total, horizon=horizon, num_envs=n)
    if hasattr(model,'checkpoint_metadata'):
        rollout['perception']=model.checkpoint_metadata()
    if calibration:
        rollout['calibration_raw'] = torch.empty(total, 80)
    else:
        rollout.update(obs={}, actions=torch.empty(total, 12),
                       bc_targets=torch.zeros(total, 12), bc_domains=torch.zeros(total, dtype=torch.long))
    rewards = torch.empty(horizon, n)
    values = torch.empty(horizon, n) if not calibration else None
    log_probs = torch.empty(horizon, n) if not calibration else None
    dones = torch.empty(horizon, n, dtype=torch.bool)
    truncations = torch.zeros_like(dones)
    terminal_values = torch.zeros(horizon, n)
    role_ids = torch.empty(total, dtype=torch.long)
    role_names = []
    per_task = {}
    profile = getattr(model, 'training_profile', 'legacy')
    measurements = _RecoveryMeasurements() if profile in ('recovery-v1', 'recovery-v2', 'recovery-v3') else None
    skills = None
    if profile in ('recovery-v2', 'recovery-v3'):
        from .skill_metrics import SkillMeasurements
        skills = SkillMeasurements(env, total)
    domain_counts = Counter()
    completed = successful = 0
    for control in range(horizon):
        obs = env.observe()
        recorded=fpm_collector.capture_before_step(env) if fpm_collector is not None else None
        teacher_obs = (env.teacher_observe() if not calibration and teachers is not None and
                       hasattr(env, 'teacher_observe') else obs)
        start = control*n
        cases = _current_cases(env)
        if skills is not None:
            snapshot = skills.snapshot(start, cases)
        roles = [str(c.get('task', 'unknown')) for c in cases]
        for role, count in Counter(roles).items():
            if role not in role_names:
                role_names.append(role)
            per_task.setdefault(role, dict(physical_samples=0, completed=0, successful=0))['physical_samples'] += count
        role_ids[start:start+n] = torch.tensor([role_names.index(role) for role in roles])
        if calibration:
            raw = torch.cat((obs['proprio'], obs['privileged']), -1)
            if raw.shape != (n, 80):
                raise ValueError('calibration observation shape differs from native S1')
            _finite(raw, 'critic calibration observation')
            rollout['calibration_raw'][start:start+n].copy_(raw)
        else:
            # Copy before step/reset can mutate views returned by observe().
            for key in keys.get('replay', obs):
                value = obs[key]
                if control == 0:
                    rollout['obs'][key] = torch.empty((total, *value.shape[1:]), dtype=value.dtype)
                rollout['obs'][key][start:start+n].copy_(value)
        action = torch.empty(n, 12, device=device)
        for part in ids.split(microbatch):
            batch = _obs_at(obs, part, device, keys.get('collection'))
            distribution = model.action_distribution(batch)
            if calibration and hasattr(model,'calibrate_features'):
                model.calibrate_features(batch)
            sampled = distribution.sample()
            action[part.to(device)] = sampled
            if not calibration:
                values[control, part] = model.evaluate(batch).flatten().cpu()
                log_probs[control, part] = distribution.log_prob(sampled).sum(-1).cpu()
            if not calibration and teachers is not None:
                labels, domains = teachers.label_batch(_obs_at(teacher_obs,part,device), [cases[i] for i in part.tolist()])
                if labels.shape != (len(part), 12) or domains.shape != (len(part),):
                    raise ValueError('teacher labels/domain batch shape mismatch')
                domains = domains.detach().long().cpu()
                if not torch.isin(domains, torch.tensor([0, 1, 2])).all():
                    raise ValueError('unknown teacher BC domain')
                _finite(labels, 'teacher labels')
                rollout['bc_targets'][start+part] = labels.detach().cpu()
                rollout['bc_domains'][start+part] = domains
                domain_counts.update(domains.tolist())
        _finite(action, 'sampled current-policy action')
        if not calibration:
            rollout['actions'][start:start+n].copy_(action)
            _finite(values[control], 'rollout values')
            _finite(log_probs[control], 'rollout log probabilities')
        if before_step is not None:
            before_step(control, n)
        _, reward, done, info = env.step(action)
        if fpm_collector is not None:
            fpm_collector.record_step(recorded,info,number)
        if on_step is not None:
            on_step(control, n)
        if measurements is not None:
            measured = measurements.add(info, role_ids[start:start+n], role_names)
            if skills is not None:
                skills.add(snapshot, info, measured, measurements.reward_keys)
        if reward.shape != (n,) or done.shape != (n,) or done.dtype != torch.bool:
            raise ValueError('environment reward/done shape or dtype mismatch')
        _finite(reward, 'physical reward')
        rewards[control].copy_(reward)
        dones[control].copy_(done)
        cut = info.get('truncated')
        if cut is not None:
            cut = torch.as_tensor(cut, device='cpu', dtype=torch.bool)
            if cut.shape != (n,) or (cut & ~dones[control]).any():
                raise ValueError('invalid explicit environment truncation')
            truncations[control].copy_(cut)
            if cut.any() and not calibration:
                terminal = info.get('terminal_observation')
                if terminal is None:
                    raise ValueError('truncated episode is missing pre-reset terminal observation')
                terminal_values[control] = _evaluate_in_batches(
                    model, terminal, microbatch, cut.nonzero().flatten(), keys=keys.get('critic'))
        for episode in info.get('episodes', ()):
            completed += 1
            success = bool(episode.get('success', False))
            successful += success
            role = str(episode.get('task', 'unknown'))
            row = per_task.setdefault(role, dict(physical_samples=0, completed=0, successful=0))
            row['completed'] += 1
            row['successful'] += int(success)
            if measurements is not None:
                reasons = row.setdefault('termination_reasons', {})
                for reason in episode['reasons']:
                    reasons[reason] = reasons.get(reason, 0) + 1
                for key in ('task_completed', 'physical_failure', 'timeout'):
                    row[key] = row.get(key, 0) + int(episode[key])
    if measurements is not None:
        measurements.publish(per_task)
    rollout.update(task_ids=role_ids, task_names=tuple(role_names))
    if not calibration:
        last_value = _evaluate_in_batches(model, env.observe(), microbatch, keys=keys.get('critic'))
        advantages, returns = generalized_advantages(
            rewards, values, dones, last_value, truncated=truncations, terminal_values=terminal_values,
            gamma=PPO_SETTINGS['gamma'], lam=PPO_SETTINGS['gae_lambda'])
        rollout.update(values=values.flatten(), log_prob=log_probs.flatten(),
                       advantages=advantages.flatten(), returns=returns.flatten())
    flat_rewards = rewards.flatten()
    for key, role in enumerate(role_names):
        selected = role_ids == key
        per_task[role]['mean_reward'] = float(flat_rewards[selected].mean())
    bc_counts = {name: int(domain_counts.get(key, 0)) for key, name in DOMAIN_NAMES.items()}
    if calibration or teachers is None:
        bc_counts['none'] = total
    saturation = {}
    if hasattr(model, 'normalizer_saturation'):
        sample = torch.linspace(0, n-1, min(n, microbatch)).long().unique()
        saturation = model.normalizer_saturation(_obs_at(env.observe(), sample, device, keys.get('saturation')))
    stats = dict(physical_samples=total, on_policy_samples=total, phase=phase,
                 completed_episodes=completed, successful_episodes=successful, per_task=per_task,
                 bc_counts=bc_counts, empty_bc_domains=[name for name in ('S1', 'ETH') if not bc_counts[name]],
                 teacher_labels_enabled=not calibration and teachers is not None,
                 normalizer_saturation=saturation)
    if skills is not None:
        stats['per_skill'] = skills.publish(rollout)
    return rollout, stats


class MultiskillLearner:
    """One Adam instance across calibrated Critic warmup and joint PPO phases."""

    def __init__(self, model, seed=42, microbatch=256):
        if type(microbatch) is not int or microbatch < 1:
            raise ValueError('positive GPU microbatch required')
        self.model = model
        self.training_profile = getattr(model, 'training_profile', 'legacy')
        self.microbatch = microbatch
        self.optimizer = torch.optim.Adam(model.parameters(), lr=PPO_SETTINGS['learning_rate'],
            betas=PPO_SETTINGS['adam_betas'], eps=PPO_SETTINGS['adam_eps'], weight_decay=0.)
        self.rng = torch.Generator(device='cpu').manual_seed(seed)
        self.last_round = 0
        self.policy_updates = 0
        self.value_updates = 0
        self.source_std = getattr(model, 'source_std', model.std).detach().float().cpu().clone()
        self.supervisor=PerceptionSupervisor(model,seed) if hasattr(model,'perception_state') else None
        if self.source_std.shape != (12,) or not torch.isfinite(self.source_std).all() or (self.source_std <= 0).any():
            raise ValueError('invalid immutable source action standard deviation')

    def before_rollout(self,env,number):
        self.prepare_round(number)
        if self.supervisor is not None:self.supervisor.before_rollout(env,number)

    def capture_before_step(self,env):
        return self.supervisor.capture(env) if self.supervisor is not None else None

    def record_step(self,snapshot,info,number):
        if self.supervisor is not None:self.supervisor.record(snapshot,info,number)

    def after_round(self,env,number):
        return self.supervisor.after_round(env,number) if self.supervisor is not None else {}

    def clear_perception_evidence(self,reason):
        if self.supervisor is not None:self.supervisor.clear(reason)

    def prepare_round(self, number):
        phase_for_round(number)
        if number != self.last_round+1:
            raise ValueError('training rounds must be consecutive; restore learner state to resume')
        if number > CALIBRATION_ROUNDS and self.model.critic_normalizer.calibration_enabled:
            raise RuntimeError('critic calibration has not been completed')
        self.model.set_training_round(number)
        return self.model.learning_phase

    def update(self, rollout, round_number):
        phase = self.prepare_round(round_number)
        if rollout.get('round') != round_number or rollout.get('phase') != phase:
            raise ValueError('rollout phase/round differs from prepared learning phase')
        if hasattr(self.model,'checkpoint_metadata') and rollout.get('perception')!=self.model.checkpoint_metadata():
            raise ValueError('rollout perception version changed before PPO update')
        if phase == 'CALIBRATE':
            raw = rollout['calibration_raw']
            if raw.shape != (rollout['physical_samples'], 80):
                raise ValueError('calibration samples do not match physical accounting')
            for part in raw.split(8192):
                self.model.calibrate_critic(part)
            if round_number == CALIBRATION_ROUNDS:
                self.model.critic_normalizer.freeze_calibration()
            self.last_round = round_number
            return dict(phase=phase, updates=0, policy_updates=0, value_updates=0,
                        calibration_samples=int(self.model.critic_normalizer.count.item()),
                        calibration_complete=not self.model.critic_normalizer.calibration_enabled)
        device = next(self.model.parameters()).device
        n = len(rollout['actions'])
        if n != rollout['physical_samples'] or n < 1:
            raise ValueError('all physical policy samples must enter PPO/value training')
        for key in ('actions', 'values', 'returns', 'advantages', 'log_prob', 'bc_targets'):
            _finite(rollout[key], key)
            if len(rollout[key]) != n:
                raise ValueError('rollout sample count differs: '+key)
        domains = rollout['bc_domains']
        if domains.shape != (n,) or domains.dtype != torch.long or not torch.isin(domains, torch.tensor([0, 1, 2])).all():
            raise ValueError('invalid rollout BC domains')
        adv = rollout['advantages']
        adv_mean, adv_std = adv.mean(), adv.std(unbiased=False)
        joint = phase == 'PPO'
        get_keys = getattr(self.model, 'learning_observation_keys', None)
        keys = get_keys() if get_keys is not None else {}
        missing = set(keys.get('replay', ())).difference(rollout['obs'])
        if missing:
            raise ValueError(f'rollout missing required {phase} observations: {sorted(missing)}')
        totals = dict(policy=0., value=0., entropy=0., s1_bc=0., eth_bc=0., kl=0., grad_norm=0.,
                      feature=0.,shadow=0.)
        v2 = self.training_profile in ('recovery-v2', 'recovery-v3')
        v3 = self.training_profile == 'recovery-v3'
        if v3:
            clip_counts = torch.zeros((n, 3), dtype=torch.long)
        recovery = v2 or self.training_profile == 'recovery-v1'
        if v2:
            totals.update(policy_clip_fraction=0., value_clip_fraction=0.)
        if recovery:
            policy_parameters = [p for name, p in self.model.named_parameters()
                                 if name == 'std' or name.startswith('actor.')]
            value_parameters = [p for name, p in self.model.named_parameters() if name.startswith('critic')]
            totals.update(policy_grad_norm=0., value_grad_norm=0.)
        updates = 0
        stop_kl = None
        sigma = self.source_std.to(device)
        for _ in range(PPO_SETTINGS['epochs']):
            for ids in torch.randperm(n, generator=self.rng).tensor_split(PPO_SETTINGS['minibatches']):
                if not len(ids):
                    continue
                self.optimizer.zero_grad(set_to_none=True)
                count = len(ids)
                batch = {key: 0. for key in totals if key != 'grad_norm'}
                if v3:
                    clipped_parts = []
                for part in ids.split(self.microbatch):
                    obs = _obs_at(rollout['obs'], part, device, keys.get('replay'))
                    prediction = self.model.evaluate(obs).flatten()
                    target = rollout['returns'][part].to(device)
                    old_value = rollout['values'][part].to(device)
                    clipped = old_value+(prediction-old_value).clamp(-PPO_SETTINGS['value_clip'], PPO_SETTINGS['value_clip'])
                    value_loss = torch.maximum((prediction-target).square(), (clipped-target).square()).sum()/count
                    loss = value_loss*PPO_SETTINGS['value_coefficient']
                    if hasattr(self.model,'new_features') and self.model.alpha<1.:
                        znew=self.model.new_features(obs);zold=self.model.source_features(obs)
                        feature=.1*(1-self.model.alpha)*((znew-zold)/self.model.feature_scale()).square().sum()/(count*64)
                        loss=loss+feature;batch['feature']+=float(feature.detach())
                    batch['value'] += float(value_loss.detach())
                    if joint:
                        dist = self.model.action_distribution(obs)
                        logp = dist.log_prob(rollout['actions'][part].to(device)).sum(-1)
                        log_ratio = logp-rollout['log_prob'][part].to(device)
                        ratio = log_ratio.exp()
                        if v3:
                            clipped_parts.append(torch.stack((
                                (ratio.detach() - 1).abs() > PPO_SETTINGS['clip'],
                                (prediction.detach() - old_value).abs() > PPO_SETTINGS['value_clip']), dim=1))
                        a = ((adv[part]-adv_mean)/(adv_std+1e-8)).to(device)
                        policy = -torch.minimum(ratio*a, ratio.clamp(1-PPO_SETTINGS['clip'], 1+PPO_SETTINGS['clip'])*a).sum()/count
                        entropy = dist.entropy().sum(-1).sum()/count
                        kl = ((ratio-1)-log_ratio).sum()/count
                        _finite(kl, 'approximate policy KL')
                        loss = loss+policy-PPO_SETTINGS['entropy_coefficient']*entropy
                        batch['policy'] += float(policy.detach())
                        batch['entropy'] += float(entropy.detach())
                        batch['kl'] += float(kl.detach())
                    loss.backward()
                if joint and batch['kl'] > PPO_SETTINGS['max_kl']:
                    self.optimizer.zero_grad(set_to_none=True)
                    stop_kl = batch['kl']
                    break
                if joint or (hasattr(self.model,'shadow_action') and self.model.alpha < 1.):
                    # Query labels were frozen during collection. Each qualified
                    # domain has its own denominator and can never bypass KL stop.
                    for domain, key, coefficient in ((1, 's1_bc', PPO_SETTINGS['s1_bc_coefficient']),
                                                      (2, 'eth_bc', PPO_SETTINGS['eth_bc_coefficient'])):
                        coefficient*=max(0.,(500-round_number)/449) if joint else 1.
                        if coefficient==0.:continue
                        selected = ids[domains[ids] == domain]
                        for part in selected.split(self.microbatch):
                            if not len(part):
                                continue
                            obs=_obs_at(rollout['obs'],part,device,keys.get('imitation'))
                            target = rollout['bc_targets'][part].to(device)
                            if joint:
                                prediction=self.model(obs)
                                bc=coefficient*((prediction-target).square()/(2*sigma.square())).sum()/(12*len(selected))
                                _finite(bc,'teacher BC loss');bc.backward();batch[key]+=float(bc.detach())
                            if hasattr(self.model,'shadow_action') and self.model.alpha<1.:
                                prediction=self.model.shadow_action(obs)
                                shadow=coefficient*((prediction-target).square()/(2*sigma.square())).sum()/(12*len(selected))
                                _finite(shadow,'shadow migration loss');shadow.backward();batch['shadow']+=float(shadow.detach())
                if recovery:
                    policy_norm = torch.nn.utils.clip_grad_norm_(policy_parameters, PPO_SETTINGS['max_grad_norm'], error_if_nonfinite=True)
                    value_norm = torch.nn.utils.clip_grad_norm_(value_parameters, PPO_SETTINGS['max_grad_norm'], error_if_nonfinite=True)
                    batch['policy_grad_norm'] = float(policy_norm)
                    batch['value_grad_norm'] = float(value_norm)
                    grad_norm = math.hypot(batch['policy_grad_norm'], batch['value_grad_norm'])
                    if v2:
                        batch['policy_clip_fraction'] = float(batch['policy_grad_norm'] > PPO_SETTINGS['max_grad_norm'])
                        batch['value_clip_fraction'] = float(batch['value_grad_norm'] > PPO_SETTINGS['max_grad_norm'])
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), PPO_SETTINGS['max_grad_norm'], error_if_nonfinite=True)
                if v3 and joint:
                    clip_counts[ids, :2] += torch.cat(clipped_parts).cpu().long()
                    clip_counts[ids, 2] += 1
                self.optimizer.step()
                if joint:
                    self.model.constrain_std()
                for key in batch:
                    totals[key] += batch[key]
                totals['grad_norm'] += float(grad_norm)
                updates += 1
            if stop_kl is not None:
                break
        self.last_round = round_number
        self.value_updates += updates
        self.policy_updates += updates if joint else 0
        metrics = {key: value/max(updates, 1) for key, value in totals.items()}
        counts = {name: int((domains == key).sum()) for key, name in DOMAIN_NAMES.items()}
        per_task = {}
        for index, name in enumerate(rollout.get('task_names', ())):
            selected = rollout['task_ids'] == index
            per_task[name] = dict(samples=int(selected.sum()), advantage_mean=float(adv[selected].mean()),
                return_mean=float(rollout['returns'][selected].mean()),
                old_value_mse=float((rollout['values'][selected]-rollout['returns'][selected]).square().mean()))
        metrics.update(phase=phase, updates=updates, policy_updates=updates if joint else 0,
                       value_updates=updates, total_policy_updates=self.policy_updates,
                       total_value_updates=self.value_updates, kl_stopped=stop_kl is not None, stop_kl=stop_kl,
                       on_policy_samples=n, bc_counts=counts,
                       empty_bc_domains=[name for name in ('S1', 'ETH') if not counts[name]], per_task=per_task)
        if v2:
            metrics['action_std'] = self.model.std.detach().cpu().tolist()
            metrics['per_skill'] = {}
            if v3:
                order = torch.argsort(rollout['skill_ids'])
                groups = order.split(torch.bincount(rollout['skill_ids']).tolist())
            for i, name in enumerate(rollout.get('skill_names', ())):
                mask = groups[i] if v3 else rollout['skill_ids'] == i
                group = adv[mask]
                metrics['per_skill'][name] = dict(samples=group.numel(),
                    advantage_mean=float(group.mean()), advantage_std=float(group.std(unbiased=False)),
                    sampled_action_std=rollout['actions'][mask].std(dim=0, unbiased=False).tolist())
                if v3:
                    policy, value, visits = clip_counts[mask].sum(0).tolist()
                    metrics['per_skill'][name].update(optimizer_visits=visits,
                        ratio_clip_fraction=policy / max(visits, 1), value_clip_fraction=value / max(visits, 1))
        return metrics

    def state_dict(self):
        state = dict(schema='a2-multiskill-learner-r4-v1', settings=dict(PPO_SETTINGS),
                    optimizer=self.optimizer.state_dict(), rng=self.rng.get_state(),
                    last_round=self.last_round, microbatch=self.microbatch,
                    policy_updates=self.policy_updates, value_updates=self.value_updates,
                    source_std=self.source_std.clone(),
                    calibration=self.model.critic_normalizer.calibration_state_dict(),
                    perception_supervisor=self.supervisor.state_dict() if self.supervisor is not None else None)
        if self.training_profile != 'legacy':
            state['training_profile'] = self.training_profile
        return state

    def load_state_dict(self, state):
        if (state.get('schema') != 'a2-multiskill-learner-r4-v1' or state.get('settings') != PPO_SETTINGS
                or state.get('microbatch') != self.microbatch
                or state.get('training_profile', 'legacy') != self.training_profile):
            raise ValueError('learner identity/settings differ from checkpoint')
        for key in ('last_round', 'policy_updates', 'value_updates'):
            if type(state.get(key)) is not int or state[key] < 0:
                raise ValueError('invalid learner counter: '+key)
        if state['policy_updates'] > state['value_updates']:
            raise ValueError('policy update count exceeds value updates')
        sigma = state.get('source_std')
        if not isinstance(sigma, torch.Tensor) or not torch.equal(sigma.cpu(), self.source_std):
            raise ValueError('immutable source action scale differs')
        for group in state['optimizer']['param_groups']:
            if (group['lr'] != PPO_SETTINGS['learning_rate'] or tuple(group['betas']) != PPO_SETTINGS['adam_betas']
                    or group['eps'] != PPO_SETTINGS['adam_eps'] or group['weight_decay'] != 0):
                raise ValueError('saved Adam settings differ')
        for values in state['optimizer']['state'].values():
            for key, value in values.items():
                if isinstance(value, torch.Tensor):
                    _finite(value, 'saved Adam '+key)
        calibration = state['calibration']
        if calibration['enabled'] != (state['last_round'] < CALIBRATION_ROUNDS):
            raise ValueError('calibration completion disagrees with completed rounds')
        self.model.critic_normalizer.load_calibration_state_dict(calibration)
        self.optimizer.load_state_dict(state['optimizer'])
        self.rng.set_state(state['rng'].cpu())
        self.last_round = state['last_round']
        self.policy_updates = state['policy_updates']
        self.value_updates = state['value_updates']
        self.model.set_training_round(max(1, self.last_round))
        if self.supervisor is not None:
            self.supervisor.load_state_dict(state['perception_supervisor'])
