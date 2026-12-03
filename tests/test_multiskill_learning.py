"""Learning semantics tested independently of GPU physics and training claims."""
import copy

import pytest
import torch
from torch import nn
from torch.distributions import Normal

from src.tasks.velocity.multiskill import spec
from src.tasks.velocity.multiskill.model import (
    CalibratingCriticNormalizer, MultiskillActorCritic, create_models, phase_for_round, load_inference_policy,
)
from src.tasks.velocity.multiskill.learning import (
    PPO_SETTINGS, MultiskillLearner, collect_rollout, generalized_advantages, upgrade_legacy_checkpoint,
)
from src.tasks.velocity.rl.ideal_heightmap_actor_critic import FrozenETHNormalizer


@pytest.fixture(autouse=True)
def small_cpu_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def observations(n=24):
    p = torch.randn(n, 45)*.1
    p[:, 6] = torch.linspace(-.5, .6, n)
    p[:, 7] = torch.linspace(-.25, .25, n)
    p[:, 8] = torch.linspace(-.5, .5, n)
    privileged = torch.randn(n, 35)
    privileged[:, 3:7] = torch.arange(n)[:, None].remainder(2).float()
    terrain = torch.rand(n, 3, 40, 30)
    terrain[:, 1] = 1.
    terrain[:, 2] = 0.
    full=torch.rand(n,3,48,30)
    return dict(proprio=p, history=p[:, None].repeat(1, 5, 1), heightmap=terrain,
                route_error=torch.tensor([0., 0., 1.]).expand(n, 3).clone(), privileged=privileged,
                full_heightmap=full,published_heightmap=full.clone(),
                future_patches=torch.rand(n,4,3,7,7),support_patches=torch.rand(n,4,3,5,5),
                future_xy=torch.zeros(n,4,2),support_xy=torch.zeros(n,4,2),event_score=torch.ones(n,4))


class TinyActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.normalizer = FrozenETHNormalizer()
        self.linear = nn.Linear(45, 12)

    def forward(self, obs):
        return self.linear(self.normalizer(obs['proprio']))


class TinyModel(nn.Module):
    """Small network with the real calibration and learner contracts."""
    def __init__(self):
        super().__init__()
        self.actor = TinyActor()
        self.critic = nn.Linear(80, 1)
        self.std = nn.Parameter(torch.full((12,), .2))
        self.source_std = self.std.detach().clone()
        self.critic_normalizer = CalibratingCriticNormalizer()
        self.critic_normalizer.begin_calibration(self.actor.normalizer)
        self.set_training_round(1)

    def forward(self, obs):
        return self.actor(obs)

    def evaluate(self, obs):
        raw = torch.cat((obs['proprio'], obs['privileged']), -1)
        return self.critic(self.critic_normalizer(raw))

    def action_distribution(self, obs):
        return Normal(self(obs), self.std.clamp(.05, .30))

    def set_training_round(self, number):
        self.training_round = number
        self.learning_phase = phase_for_round(number)
        for name, p in self.named_parameters():
            p.requires_grad_((self.learning_phase == 'PPO' and (name.startswith('actor.') or name == 'std'))
                             or (self.learning_phase in ('CRITIC', 'PPO') and name.startswith('critic')))

    def calibrate_critic(self, raw):
        self.critic_normalizer.calibrate(raw)

    @torch.no_grad()
    def constrain_std(self):
        self.std.clamp_(.05, .30)


def at_boundary(model=None, number=50, microbatch=7):
    """Construct an isolated phase boundary, without pretending to simulate it."""
    model = TinyModel() if model is None else model
    raw = observations(31)
    model.calibrate_critic(torch.cat((raw['proprio'], raw['privileged']), -1))
    model.critic_normalizer.freeze_calibration()
    learner = MultiskillLearner(model, microbatch=microbatch)
    learner.last_round = number-1
    learner.prepare_round(number)
    return model, learner


def rollout_for(model, number, n=61):
    obs = observations(n)
    with torch.no_grad():
        dist = model.action_distribution(obs)
        actions = dist.sample()
        value = model.evaluate(obs).flatten()
        target = model(obs)+.05
    return dict(phase=phase_for_round(number), round=number, physical_samples=n, obs=obs,
                actions=actions, values=value, returns=value+torch.randn(n),
                advantages=torch.randn(n), log_prob=dist.log_prob(actions).sum(-1).detach(),
                bc_targets=target, bc_domains=torch.arange(n).remainder(3),
                task_ids=torch.arange(n).remainder(6),
                task_names=('UP', 'DOWN', 'FLAT', 'ROUGH', 'STOP', 'CHAIN'))


@pytest.mark.skipif(not spec.S1_PATH.exists(), reason='local immutable teacher artifact unavailable')
def test_round400_loader_preserves_actor_and_source_identity():
    torch.manual_seed(7)
    rng = torch.get_rng_state().clone()
    model, teacher = create_models(device='cpu')
    assert torch.equal(rng, torch.get_rng_state())
    source = torch.load(spec.S1_PATH, map_location='cpu', weights_only=False)['model']
    assert set(source)<set(model.state_dict())
    for key, value in source.items():
        assert torch.equal(value, teacher.state_dict()[key]), key
        if key.startswith('actor.') or key == 'std':
            assert torch.equal(value, model.state_dict()[key]), key
        elif key.startswith('critic_normalizer.'):
            continue
        elif key in ('critic.6.weight', 'critic.6.bias'):
            assert torch.count_nonzero(model.state_dict()[key]) == 0
        elif key=='critic_map_encoder.7.weight':
            assert model.state_dict()[key].shape==(64,768)
        else:
            assert torch.equal(value, model.state_dict()[key]), key
    obs = observations(4)
    with torch.no_grad():
        assert torch.equal(model(obs), teacher(obs))
        assert torch.count_nonzero(model.evaluate(obs)) == 0
    assert not any(p.requires_grad for p in teacher.parameters())
    assert not any(p.requires_grad for p in model.actor.parameters())
    assert model.critic_normalizer.calibration_enabled


@pytest.mark.skipif(not spec.S1_PATH.exists(), reason='local immutable teacher artifact unavailable')
def test_real_calibration_updates_critic_and_uses_same_history_statistics():
    model, teacher = create_models()
    learner = MultiskillLearner(model)
    actor = copy.deepcopy(model.actor.state_dict())
    obs = observations(40)
    raw = torch.cat((obs['proprio'], obs['privileged']), -1)
    for number in range(1, 6):
        result = learner.update(dict(phase='CALIBRATE', round=number,
            physical_samples=len(raw), calibration_raw=raw,perception=model.checkpoint_metadata()), number)
        assert result['updates'] == 0
        assert result['calibration_samples'] == number*len(raw)
    norm = model.critic_normalizer
    assert not norm.calibration_enabled and not learner.optimizer.state
    assert all(torch.equal(value, model.actor.state_dict()[key]) for key, value in actor.items())
    assert torch.equal(norm.mean[6:9], teacher.actor.normalizer._mean.flatten()[6:9])
    assert torch.equal(norm.var[6:9], teacher.actor.normalizer._std.flatten()[6:9].square())
    assert torch.allclose(norm.mean[9:45], raw[:, 9:45].mean(0), atol=1e-7)
    assert norm.var.min() >= 1e-4
    normalized = norm(raw)
    assert torch.equal(normalized[:, 48:52], raw[:, 48:52])
    capture = {}
    handle = model.critic_history_encoder.register_forward_pre_hook(lambda _, args: capture.update(history=args[0].detach()))
    with torch.no_grad():
        model.evaluate(obs)
    handle.remove()
    assert torch.allclose(capture['history'][:, 0], normalized[:, :45])
    model.train()
    assert not model.actor.normalizer.training and not model.critic_normalizer.training
    with pytest.raises(RuntimeError, match='closed'):
        norm.calibrate(raw)
    with pytest.raises(RuntimeError, match='explicit'):
        model.update_critic_statistics(obs)


def test_population_moments_match_welford_across_chunks_and_eval_mode():
    actor = FrozenETHNormalizer()
    actor._mean[:, 6:9] = torch.tensor([.2, .01, -.02])
    actor._std[:, 6:9] = torch.tensor([.4, .3, .5])
    norm = CalibratingCriticNormalizer().eval()
    norm.begin_calibration(actor)
    data = torch.randn(103, 80)*3+2
    for batch in data.split(17):
        norm.calibrate(batch)
    selected = norm.continuous.clone()
    selected[6:9] = False
    assert torch.allclose(norm.mean[selected], data.mean(0)[selected], atol=1e-6)
    assert torch.allclose(norm.var[selected], data.var(0, unbiased=False)[selected], atol=2e-6)
    assert norm.count == 103
    assert torch.equal(norm.mean[6:9], actor._mean.flatten()[6:9])


def test_critic_warmup_freezes_actor_and_round51_updates_all_roles():
    torch.manual_seed(17)
    model, learner = at_boundary(number=50)
    actor = copy.deepcopy(model.actor.state_dict())
    critic = copy.deepcopy(model.critic.state_dict())
    std = model.std.detach().clone()
    metrics = learner.update(rollout_for(model, 50), 50)
    assert metrics['phase'] == 'CRITIC' and metrics['updates'] == 20
    assert metrics['policy_updates'] == 0
    assert all(torch.equal(value, model.actor.state_dict()[key]) for key, value in actor.items())
    assert any(not torch.equal(value, model.critic.state_dict()[key]) for key, value in critic.items())
    assert torch.equal(model.std, std)
    learner.prepare_round(51)
    metrics = learner.update(rollout_for(model, 51), 51)
    assert metrics['on_policy_samples'] == 61 and metrics['policy_updates'] > 0
    assert set(metrics['per_task']) == {'UP', 'DOWN', 'FLAT', 'ROUGH', 'STOP', 'CHAIN'}
    assert any(not torch.equal(value, model.actor.state_dict()[key]) for key, value in actor.items())
    assert model.std.min() >= .05 and model.std.max() <= .30


def test_teacher_labelled_lanes_are_still_policy_samples():
    model, learner = at_boundary(number=51)
    sample = rollout_for(model, 51)
    sample['actions'][sample['bc_domains'] == 1] = float('nan')
    with pytest.raises(FloatingPointError, match='actions'):
        learner.update(sample, 51)


def test_microbatch_gradients_match_with_two_separately_normalized_bc_domains():
    torch.manual_seed(5)
    a, la = at_boundary(number=51, microbatch=3)
    b = copy.deepcopy(a)
    lb = MultiskillLearner(b, microbatch=128)
    lb.last_round = 50
    sample = rollout_for(a, 51)
    ma, mb = la.update(sample, 51), lb.update(sample, 51)
    assert ma['updates'] == mb['updates']
    assert ma['bc_counts'] == mb['bc_counts'] == {'none': 21, 'S1': 20, 'ETH': 20}
    assert all(torch.allclose(pa, pb, atol=2e-6, rtol=2e-5) for pa, pb in zip(a.parameters(), b.parameters()))


def test_kl_stop_discards_all_gradients_and_cannot_be_bypassed_by_bc():
    model, learner = at_boundary(number=51)
    sample = rollout_for(model, 51)
    sample['log_prob'] += 1.
    sample['bc_targets'].fill_(100.)
    before = copy.deepcopy(model.state_dict())
    result = learner.update(sample, 51)
    assert result['kl_stopped'] and result['updates'] == 0 and result['stop_kl'] > .02
    assert not learner.optimizer.state
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in before.items())


def test_empty_teacher_domains_are_explicit_not_fake_retention():
    model, learner = at_boundary(number=51)
    sample = rollout_for(model, 51)
    sample['bc_domains'].zero_()
    result = learner.update(sample, 51)
    assert result['empty_bc_domains'] == ['S1', 'ETH']
    assert result['s1_bc'] == result['eth_bc'] == 0
    assert result['on_policy_samples'] == 61


def test_optimizer_rng_calibration_restore_exactly_and_validate_identity():
    a, la = at_boundary(number=51)
    la.update(rollout_for(a, 51), 51)
    b = copy.deepcopy(a)
    lb = MultiskillLearner(b, seed=999, microbatch=la.microbatch)
    state = copy.deepcopy(la.state_dict())
    lb.load_state_dict(state)
    la.prepare_round(52)
    lb.prepare_round(52)
    sample = rollout_for(a, 52)
    assert la.update(sample, 52) == lb.update(sample, 52)
    assert all(torch.equal(pa, pb) for pa, pb in zip(a.parameters(), b.parameters()))
    corrupt = copy.deepcopy(state)
    corrupt['optimizer']['param_groups'][0]['lr'] = 1.
    with pytest.raises(ValueError, match='Adam'):
        lb.load_state_dict(corrupt)
    corrupt = copy.deepcopy(state)
    corrupt['calibration']['mean'][0] += 1
    with pytest.raises(ValueError, match='moments disagree'):
        lb.load_state_dict(corrupt)


def test_interrupted_calibration_continues_exact_population_moments():
    torch.manual_seed(81)
    original = TinyModel()
    learner = MultiskillLearner(original, microbatch=7)
    raw = [torch.randn(19+i, 80)*(i+1)+i for i in range(5)]
    for number in (1, 2):
        learner.update(dict(phase='CALIBRATE', round=number,
            physical_samples=len(raw[number-1]), calibration_raw=raw[number-1]), number)
    restored = TinyModel()
    restored.load_state_dict(copy.deepcopy(original.state_dict()))
    resumed = MultiskillLearner(restored, seed=999, microbatch=7)
    resumed.load_state_dict(copy.deepcopy(learner.state_dict()))
    assert restored.critic_normalizer.calibration_enabled
    for number in (3, 4, 5):
        sample = dict(phase='CALIBRATE', round=number,
            physical_samples=len(raw[number-1]), calibration_raw=raw[number-1])
        assert learner.update(sample, number) == resumed.update(sample, number)
    assert not restored.critic_normalizer.calibration_enabled
    assert restored.critic_normalizer.count == sum(len(x) for x in raw)
    assert not resumed.optimizer.state
    assert all(torch.equal(value, restored.state_dict()[key])
               for key, value in original.state_dict().items())
    assert resumed.prepare_round(6) == 'CRITIC'


def test_gaes_distinguish_task_terminal_truncation_and_rollout_cutoff():
    reward = torch.tensor([[1., 1., 1.], [2., 2., 2.]])
    value = torch.tensor([[3., 3., 3.], [100., 100., 4.]])
    done = torch.tensor([[True, True, False], [False, False, False]])
    truncated = torch.tensor([[False, True, False], [False, False, False]])
    terminal = torch.tensor([[0., 10., 0.], [0., 0., 0.]])
    a, r = generalized_advantages(reward, value, done, torch.tensor([5., 5., 5.]),
                                  truncated=truncated, terminal_values=terminal, gamma=1., lam=1.)
    assert a[0].tolist() == [-2., 8., 5.]
    assert r[0].tolist() == [1., 11., 8.]
    assert a[1].tolist() == [-93., -93., 3.]


class AliasingEnv:
    num_envs = 6
    def __init__(self):
        self.obs = observations(self.num_envs)
        self.current_cases = [{'task': name} for name in ('UP', 'DOWN', 'FLAT', 'ROUGH', 'STOP', 'CHAIN')]
        self.actions = []
        self.control = 0

    def observe(self):
        return self.obs

    def teacher_cases(self):
        return self.current_cases

    def step(self, actions):
        self.actions.append(actions.detach().clone())
        self.obs['proprio'].add_(.1)
        self.obs['history'].copy_(self.obs['proprio'][:, None])
        done = torch.zeros(self.num_envs, dtype=torch.bool)
        done[1] = self.control == 0
        terminal = {k: v.clone() for k, v in self.obs.items()}
        if done[1]:
            self.obs['proprio'][1].fill_(10.)
        self.control += 1
        return self.obs, torch.ones(self.num_envs), done, dict(terminal_observation=terminal, episodes=[])


class DistinctTeacher:
    def label_batch(self, obs, cases):
        domains = torch.tensor([{'UP': 1, 'FLAT': 2, 'STOP': 2}.get(c['task'], 0) for c in cases])
        return torch.full((len(cases), 12), 99.), domains


def test_collector_all_roles_execute_current_policy_and_snapshot_before_mutation():
    model, learner = at_boundary(number=51)
    env = AliasingEnv()
    initial = copy.deepcopy(env.observe())
    callbacks = []
    rollout, stats = collect_rollout(env, model, DistinctTeacher(), horizon=2, microbatch=2,
        round_number=51, before_step=lambda step, n: callbacks.append(('before', step, n)),
        on_step=lambda step, n: callbacks.append(('after', step, n)))
    assert callbacks == [('before', 0, 6), ('after', 0, 6), ('before', 1, 6), ('after', 1, 6)]
    assert torch.equal(rollout['obs']['proprio'][:6], initial['proprio'])
    assert torch.equal(rollout['actions'], torch.cat(env.actions))
    assert not (rollout['actions'] == 99.).any()
    with torch.no_grad():
        logp = model.action_distribution(rollout['obs']).log_prob(rollout['actions']).sum(-1)
    assert torch.allclose(logp, rollout['log_prob'], atol=2e-6)
    assert rollout['returns'][1] == 1.  # A finite task endpoint never sees reset V.
    assert stats['on_policy_samples'] == stats['physical_samples'] == 12
    assert stats['bc_counts'] == {'none': 6, 'S1': 2, 'ETH': 4}


def test_calibration_collection_does_not_allocate_map_bank_or_optimizer_updates():
    model = TinyModel()
    learner = MultiskillLearner(model)
    learner.prepare_round(1)
    env = AliasingEnv()
    initial = copy.deepcopy(env.observe())
    rollout, stats = collect_rollout(env, model, None, horizon=2, microbatch=3, round_number=1)
    assert 'obs' not in rollout and 'actions' not in rollout
    assert rollout['calibration_raw'].shape == (12, 80)
    assert torch.equal(rollout['calibration_raw'][:6, :45], initial['proprio'])
    result = learner.update(rollout, 1)
    assert result['updates'] == 0 and result['calibration_samples'] == 12
    assert not learner.optimizer.state and stats['teacher_labels_enabled'] is False
    with pytest.raises(ValueError, match='consecutive'):
        learner.prepare_round(51)


@pytest.mark.parametrize('arm', ['full', 'heuristic', 'fpm'])
@pytest.mark.parametrize('alpha', [0., .5, 1.])
@pytest.mark.parametrize('number', [1, 6, 301], ids=['calibration', 'critic', 'ppo'])
def test_selected_rollout_fields_match_full_observation_training(arm, alpha, number, monkeypatch):
    # One genuine microbatched Adam update is sufficient to compare the effects
    # of the value, feature, policy, shadow and both qualified BC objectives.
    monkeypatch.setitem(PPO_SETTINGS, 'epochs', 1)
    monkeypatch.setitem(PPO_SETTINGS, 'minibatches', 1)
    torch.manual_seed(19)
    model = MultiskillActorCritic(arm)
    model.publish_perception(alpha=alpha)
    model.critic_normalizer.begin_calibration(model.actor.normalizer)
    if number > 1:
        model.critic_normalizer.calibrate(torch.randn(16, 80))
        model.critic_normalizer.freeze_calibration()
    reference = copy.deepcopy(model)
    # Exercise the previous all-fields path, also used by opaque custom models.
    monkeypatch.setattr(reference, 'learning_observation_keys', None)
    original = AliasingEnv()

    def train_step(policy, env):
        learner = MultiskillLearner(policy, seed=17, microbatch=3)
        learner.last_round = number - 1
        learner.prepare_round(number)
        torch.manual_seed(120)
        rollout, stats = collect_rollout(env, policy, DistinctTeacher(), horizon=2, microbatch=3)
        metrics = learner.update(rollout, number)
        return rollout, stats, metrics

    actual, stats, metrics = train_step(model, copy.deepcopy(original))
    expected, before_stats, before_metrics = train_step(reference, original)
    assert stats == before_stats and metrics == before_metrics
    assert metrics['updates'] == int(number > 1)
    for key in ('actions', 'log_prob', 'values', 'returns', 'advantages', 'bc_domains', 'bc_targets',
                'calibration_raw'):
        if key in expected:
            assert torch.equal(actual[key], expected[key]), key
    if number == 1:
        assert 'obs' not in actual
    else:
        wanted = {'proprio', 'history', 'route_error', 'privileged', 'full_heightmap'}
        if number == 301 or alpha < 1.:
            wanted.update({'published_heightmap'} if arm == 'full' else
                          {'future_xy', 'future_patches', 'support_xy', 'support_patches', 'event_score'})
        if alpha < 1.:
            wanted.add('heightmap')
        assert set(actual['obs']) == wanted
        assert all(torch.equal(actual['obs'][k], expected['obs'][k]) for k in wanted)
    for key, value in model.state_dict().items():
        assert torch.equal(value, reference.state_dict()[key]), key
    for a, b in zip(model.parameters(), reference.parameters(), strict=True):
        assert (a.grad is None) == (b.grad is None)
        if a.grad is not None:
            assert torch.equal(a.grad, b.grad)


def test_local_ppo_skips_unused_map_transfer_and_requires_critic_input():
    class LocalEnv(AliasingEnv):
        def observe(self):
            # Cloning, indexing or storing this sentinel as a tensor would fail.
            # The teacher and the end-of-rollout saturation metric read the
            # clean legacy crop, but neither uses the published full map.
            return dict(self.obs, published_heightmap=object())

        def teacher_observe(self):
            return {key: self.obs[key] for key in ('proprio', 'history', 'heightmap', 'route_error', 'privileged')}

    model = MultiskillActorCritic('heuristic')
    model.publish_perception(alpha=1.)
    learner = MultiskillLearner(model)
    learner.last_round = 300
    learner.prepare_round(301)
    sample, _ = collect_rollout(LocalEnv(), model, DistinctTeacher(), horizon=1, microbatch=3)
    assert 'heightmap' not in sample['obs'] and 'published_heightmap' not in sample['obs']
    del sample['obs']['full_heightmap']
    with pytest.raises(ValueError, match='missing required PPO observations.*full_heightmap'):
        learner.update(sample, 301)


def test_legacy_upgrade_preserves_actions_values_adam_rng_and_counters(monkeypatch):
    torch.manual_seed(24)
    monkeypatch.setitem(PPO_SETTINGS, 'epochs', 1)
    monkeypatch.setitem(PPO_SETTINGS, 'minibatches', 1)
    source = MultiskillActorCritic('heuristic')
    source.publish_perception(alpha=1)
    source.critic_normalizer.begin_calibration(source.actor.normalizer)
    _, learner = at_boundary(source, number=500, microbatch=4)
    sample = rollout_for(source, 500, n=12)
    sample['perception'] = source.checkpoint_metadata()
    learner.update(sample, 500)
    saved = dict(model=source.state_dict(), learner=learner.state_dict(), rng=torch.get_rng_state(),
                 config=dict(perception='heuristic'), perception=source.checkpoint_metadata())
    recovery = MultiskillActorCritic('heuristic', training_profile='recovery-v1')
    resumed = MultiskillLearner(recovery, seed=999, microbatch=4)
    adapted = upgrade_legacy_checkpoint(saved, recovery)
    recovery.load_state_dict(adapted['model'], strict=True)
    resumed.load_state_dict(adapted['learner'])
    assert 'training_profile' not in saved['learner']
    assert 'critic_task_fusion.weight' not in saved['model']
    assert not torch.count_nonzero(recovery.critic_task_fusion.weight)
    assert (resumed.last_round, resumed.policy_updates, resumed.value_updates) == (500, 1, 1)
    assert torch.equal(resumed.rng.get_state(), learner.rng.get_state())
    assert torch.equal(adapted['rng'], saved['rng'])
    assert resumed.state_dict()['training_profile'] == 'recovery-v1'

    parameters = dict(recovery.named_parameters())
    for name, old_parameter in source.named_parameters():
        new_parameter = parameters[name]
        if old_parameter not in learner.optimizer.state:
            assert new_parameter not in resumed.optimizer.state
            continue
        for key, value in learner.optimizer.state[old_parameter].items():
            assert torch.equal(resumed.optimizer.state[new_parameter][key], value), (name, key)
    assert recovery.critic_task_fusion.weight not in resumed.optimizer.state
    obs = sample['obs']
    context = torch.randn(12, 16)
    with torch.no_grad():
        assert torch.equal(source(obs), recovery(obs))
        assert torch.equal(source.evaluate(obs), recovery.evaluate(dict(obs, task_context=context)))
        assert torch.equal(load_inference_policy(saved)(obs), source(obs))
        inference = load_inference_policy(dict(adapted, config=dict(training_profile='recovery-v1')))
        assert torch.equal(inference(obs), source(obs))
    with pytest.raises(ValueError, match='legacy model parameters'):
        upgrade_legacy_checkpoint(dict(saved, model={}), recovery)
    with pytest.raises(ValueError, match='Adam parameter group'):
        broken = dict(saved['learner']['optimizer'], param_groups=[])
        upgrade_legacy_checkpoint(dict(saved, learner=dict(saved['learner'], optimizer=broken)), recovery)
    with pytest.raises(ValueError, match='identity/settings'):
        resumed.load_state_dict(saved['learner'])

    resumed.prepare_round(501)
    updated = dict(sample, round=501, perception=recovery.checkpoint_metadata())
    with pytest.raises(ValueError, match='missing required.*task_context'):
        resumed.update(updated, 501)
    with pytest.raises(ValueError, match='task_context'):
        recovery.evaluate(dict(obs, task_context=torch.zeros(12, 15)))
    updated['obs'] = dict(obs, task_context=context)
    updated['returns'] = sample['values'] + 300.  # Produce a large critic gradient independent of the policy.
    result = resumed.update(updated, 501)
    assert result['updates'] == 1
    assert result['value_grad_norm'] > 100 and result['policy_grad_norm'] > 1
    for params in ([p for name, p in parameters.items() if name.startswith('critic')],
                   [p for name, p in parameters.items() if name.startswith('actor.') or name == 'std']):
        norm = torch.cat([p.grad.flatten() for p in params if p.grad is not None]).norm()
        assert norm == pytest.approx(1., abs=1e-5)
    assert recovery.critic_task_fusion.weight in resumed.optimizer.state
    assert torch.count_nonzero(recovery.critic_task_fusion.weight.grad)
    with torch.no_grad():
        assert not torch.equal(recovery.evaluate(updated['obs']),
                               recovery.evaluate(dict(obs, task_context=-context)))


def test_recovery_rollout_reports_physical_signals_by_pre_step_task():
    class RecoveryEnv(AliasingEnv):
        def __init__(self):
            super().__init__()
            self.obs['task_context'] = torch.arange(16).float().repeat(self.num_envs, 1)

        def step(self, actions):
            obs, reward, done, info = super().step(actions)
            n = self.num_envs
            step = self.control
            numbers = torch.arange(n, dtype=torch.float)
            info['frame'] = dict(command=torch.zeros(n, 3), v_body=torch.stack((numbers, -numbers, numbers), 1),
                                 yaw_rate=torch.full((n,), 2. * step))
            info['reward_terms'] = dict(weighted=dict(tracking=numbers, terminal=-numbers))
            if step == 1:
                info['episodes'] = [dict(task='DOWN', success=False, task_completed=False,
                                         physical_failure=False, timeout=True, reasons=['timeout', 'missing_bottom_endpoint'])]
                self.current_cases[1] = dict(task='FLAT')
            return obs, reward, done, info

    model = MultiskillActorCritic('heuristic', training_profile='recovery-v1')
    model.publish_perception(alpha=1.)
    model.set_training_round(501)
    keys = model.learning_observation_keys()
    assert all('task_context' in keys[name] for name in ('collection', 'critic', 'replay'))
    assert 'task_context' not in keys['imitation']
    sample, stats = collect_rollout(RecoveryEnv(), model, horizon=2, microbatch=3)
    assert sample['obs']['task_context'].shape == (12, 16)
    down = stats['per_task']['DOWN']
    assert down['physical_samples'] == 1
    assert down['mean_actual_velocity'] == dict(vx=1., vy=-1., yaw_rate=2.)
    assert down['mean_command'] == dict(vx=0., vy=0., yaw_rate=0.)
    assert down['velocity_rmse'] == dict(vx=1., vy=1., yaw_rate=2.)
    assert down['mean_reward_terms'] == dict(tracking=1., terminal=-1.)
    assert down['termination_reasons'] == {'timeout': 1, 'missing_bottom_endpoint': 1}
    assert (down['timeout'], down['task_completed'], down['physical_failure']) == (1, 0, 0)
    flat = stats['per_task']['FLAT']
    assert flat['physical_samples'] == 3 and flat['timeout'] == 0
    assert flat['mean_actual_velocity']['vx'] == pytest.approx(5 / 3)
    assert flat['velocity_rmse']['vx'] == pytest.approx(3 ** .5)
    assert flat['termination_reasons'] == {}
