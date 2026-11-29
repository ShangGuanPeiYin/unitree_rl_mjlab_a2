"""Learning contracts that catch mixed-policy PPO and transfer regressions."""
import copy

import pytest
import torch

from src.tasks.velocity.s1_stairs.learning import (
    S1_CHECKPOINT, S1PPOLearner, collect_rollout, create_models,
    set_training_round, _RolloutTelemetry,
)
from src.tasks.velocity.v09.model import synthetic_observations
from src.tasks.velocity.v10.ppo import gae


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


class SmallModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = torch.nn.Linear(3, 12)
        self.critic = torch.nn.Linear(3, 1)
        self.std = torch.nn.Parameter(torch.full((12,), .18))

    def forward(self, obs):
        return self.actor(obs['proprio'])

    def evaluate(self, obs):
        return self.critic(obs['proprio'])

    def action_distribution(self, obs):
        return torch.distributions.Normal(self(obs), self.std.clamp(.05, .30))

    def set_phase(self, phase):
        self.actor.requires_grad_(phase == 'P1')
        self.critic.requires_grad_(True)
        self.std.requires_grad_(phase == 'P1')

    @torch.no_grad()
    def constrain_std(self):
        self.std.clamp_(.05, .30)


def small_rollout(model, n=64, n_keep=8):
    obs = {'proprio': torch.randn(n, 3)}
    with torch.no_grad():
        dist = model.action_distribution(obs)
        action = dist.sample()
        value = model.evaluate(obs).flatten()
    return dict(obs=obs, actions=action, values=value,
                returns=value+torch.randn(n), advantages=torch.randn(n),
                log_prob=dist.log_prob(action).sum(-1).detach(),
                stair_mask=torch.arange(n) < n-n_keep,
                retention_targets=model(obs).detach()+.05)


def test_strict_s1_actor_and_only_value_head_reset(tmp_path):
    torch.manual_seed(9)
    before_rng = torch.get_rng_state().clone()
    model, teacher = create_models(device='cpu')
    assert torch.equal(before_rng, torch.get_rng_state())
    source = torch.load(S1_CHECKPOINT, map_location='cpu', weights_only=False)['model']
    for name, value in model.state_dict().items():
        if name in ('critic.6.weight', 'critic.6.bias'):
            assert torch.count_nonzero(value) == 0
        else:
            assert torch.equal(value, source[name]), name
        assert torch.equal(teacher.state_dict()[name], source[name]), name
    obs = synthetic_observations(batch=3)
    with torch.no_grad():
        assert torch.equal(model(obs), teacher(obs))
        assert torch.equal(model.evaluate(obs), torch.zeros(3, 1))
    assert all(not p.requires_grad for p in model.actor.parameters())
    assert all(not p.requires_grad for p in teacher.parameters())
    assert not model.std.requires_grad
    before = copy.deepcopy(model.actor.normalizer.state_dict())
    model.train()
    model(obs)
    assert not model.actor.normalizer.training
    assert not model.critic_normalizer.training
    assert all(torch.equal(value, before[name]) for name, value in model.actor.normalizer.state_dict().items())
    bad_source = tmp_path/'s2.pt'
    torch.save({'model': source}, bad_source)
    with pytest.raises(ValueError, match='S1 source checkpoint SHA256'):
        create_models(bad_source)


def test_warmup_only_critic_and_round_51_unfreezes_actor():
    torch.manual_seed(2)
    model = SmallModel()
    learner = S1PPOLearner(model, microbatch=7)
    rollout = small_rollout(model)
    actor = copy.deepcopy(model.actor.state_dict())
    critic = copy.deepcopy(model.critic.state_dict())
    std = model.std.detach().clone()
    stats = learner.update(rollout, 50)
    assert stats['phase'] == 'P0' and stats['updates'] == 20
    assert all(torch.equal(value, actor[name]) for name, value in model.actor.state_dict().items())
    assert any(not torch.equal(value, critic[name]) for name, value in model.critic.state_dict().items())
    assert torch.equal(model.std, std)
    stats = learner.update(small_rollout(model), 51)
    assert stats['phase'] == 'P1'
    assert any(not torch.equal(value, actor[name]) for name, value in model.actor.state_dict().items())
    assert model.std.requires_grad
    assert .05 <= model.std.min() <= model.std.max() <= .30


def test_retention_values_actions_advantages_never_enter_ppo():
    torch.manual_seed(3)
    a = SmallModel()
    b = copy.deepcopy(a)
    clean = small_rollout(a)
    poisoned = copy.deepcopy(clean)
    keep = ~clean['stair_mask']
    # PPO data is undefined for teacher-controlled samples. Making it absurd
    # must leave every parameter update identical, including advantage stats.
    for name in ('values', 'returns', 'advantages', 'log_prob', 'actions'):
        poisoned[name][keep] = float('nan')
    la, lb = S1PPOLearner(a), S1PPOLearner(b)
    sa, sb = la.update(clean, 51), lb.update(poisoned, 51)
    assert sa == sb
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))


def test_microbatch_gradient_equivalence_including_retention():
    torch.manual_seed(4)
    a = SmallModel()
    b = copy.deepcopy(a)
    rollout = small_rollout(a, n=69, n_keep=9)
    sa = S1PPOLearner(a, microbatch=3).update(rollout, 51)
    sb = S1PPOLearner(b, microbatch=128).update(rollout, 51)
    assert sa['updates'] == sb['updates'] == 20
    assert all(torch.allclose(x, y, atol=2e-6, rtol=2e-5)
               for x, y in zip(a.parameters(), b.parameters()))


def test_kl_cap_discards_gradients_and_stops_remaining_updates():
    torch.manual_seed(5)
    model = SmallModel()
    rollout = small_rollout(model)
    rollout['log_prob'][rollout['stair_mask']] += 1.
    original = copy.deepcopy(model.state_dict())
    learner = S1PPOLearner(model, microbatch=4)
    stats = learner.update(rollout, 51)
    assert stats['kl_stopped'] and stats['updates'] == 0
    assert stats['stop_kl'] > .02
    assert all(torch.equal(value, original[name]) for name, value in model.state_dict().items())
    assert not learner.optimizer.state


def test_optimizer_and_batch_rng_restore_exactly():
    torch.manual_seed(6)
    a = SmallModel()
    la = S1PPOLearner(a, microbatch=7)
    la.update(small_rollout(a), 50)
    b = copy.deepcopy(a)
    lb = S1PPOLearner(b, seed=999, microbatch=7)
    lb.load_state_dict(copy.deepcopy(la.state_dict()))
    rollout = small_rollout(a)
    assert la.update(rollout, 51) == lb.update(rollout, 51)
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
    corrupt = copy.deepcopy(la.state_dict())
    corrupt['optimizer']['param_groups'][0]['lr'] = 1.
    with pytest.raises(ValueError, match='Adam settings'):
        lb.load_state_dict(corrupt)


class MutatingEnv:
    """Observation aliases exercise snapshots; terminal row exercises GAE."""
    num_envs = 3
    stair_mask = torch.tensor([True, True, False])

    def __init__(self):
        self.obs = {'proprio': torch.arange(9).reshape(3, 3).float()/10}
        self.actions = []
        self.control = 0

    def observe(self):
        return self.obs

    def step(self, action):
        self.actions.append(action.clone())
        self.obs['proprio'].add_(.1)
        self.control += 1
        return self.obs, torch.tensor([1., 2., 100.]), torch.tensor([self.control == 1, False, False]), {'episodes': []}


def test_collection_actions_on_policy_teacher_retention_and_true_bootstrap():
    torch.manual_seed(7)
    model = SmallModel()
    teacher = copy.deepcopy(model).requires_grad_(False)
    with torch.no_grad():
        teacher.actor.bias.add_(.2)
    env = MutatingEnv()
    initial = env.obs['proprio'].clone()
    events = []
    rollout, stats = collect_rollout(
        env, model, teacher, horizon=2, microbatch=1,
        before_step=lambda step, n: events.append(('before', step, n, env.control)),
        on_step=lambda step, n: events.append(('after', step, n, env.control)))
    assert events == [('before', 0, 3, 0), ('after', 0, 3, 1),
                      ('before', 1, 3, 1), ('after', 1, 3, 2)]
    assert stats['physical_samples'] == 6 and stats['stair_samples'] == 4
    assert torch.equal(rollout['obs']['proprio'][:3], initial)
    assert torch.allclose(rollout['obs']['proprio'][3:], initial+.1)
    keep = ~rollout['stair_mask']
    with torch.no_grad():
        expected = teacher({'proprio': rollout['obs']['proprio'][keep]})
        assert torch.equal(rollout['actions'][keep], expected)
        assert torch.equal(rollout['retention_targets'][keep], expected)
        d = model.action_distribution({'proprio': rollout['obs']['proprio'][~keep]})
        assert torch.allclose(rollout['log_prob'][~keep], d.log_prob(rollout['actions'][~keep]).sum(-1), atol=2e-6)
        last_value = model.evaluate(env.observe()).flatten()[:2]
    a, r = gae(torch.tensor([[1., 2.], [1., 2.]]), rollout['values'].reshape(2, 3)[:, :2],
               torch.tensor([[True, False], [False, False]]), last_value)
    assert torch.equal(rollout['returns'].reshape(2, 3)[:, :2], r)
    assert torch.equal(rollout['advantages'].reshape(2, 3)[:, :2], a)
    assert torch.count_nonzero(rollout['returns'][keep]) == 0
    assert torch.count_nonzero(rollout['advantages'][keep]) == 0
    assert all(t.device.type == 'cpu' for t in rollout['obs'].values())


def test_invalid_round_rejected():
    with pytest.raises(ValueError, match='positive integer'):
        set_training_round(SmallModel(), 0)


def test_rollout_telemetry_ignores_retention_and_invalid_surfaces():
    telemetry = _RolloutTelemetry(torch.tensor([True, True, False]), ['base', 'thigh'])
    frame = dict(s1_contact_penalty=torch.tensor([-.02, -.04, -100.]),
        nonfoot_link_force_peak=torch.tensor([[11., 10.], [9., 20.], [999., 999.]]),
        nonfoot_link_duration_peak=torch.tensor([[.03, 0.], [0., .05], [9., 9.]]),
        foot_clearance=torch.tensor([[.1, float('nan')], [.3, float('inf')], [-999., 999.]]),
        foot_next_edge_distance=torch.full((3, 2), float('nan')))
    telemetry.add(frame)
    frame['nonfoot_link_force_peak'] = torch.tensor([[0., 30.], [12., 0.], [999., 999.]])
    frame['nonfoot_link_duration_peak'] = torch.tensor([[0., .06], [.02, 0.], [9., 9.]])
    telemetry.add(frame)
    result = telemetry.finish()
    assert result['contact_penalty_sum'] == pytest.approx(-.12)
    stats = result['stair_telemetry']
    assert stats['link_control_samples'] == 4
    assert stats['nonfoot_links']['base']['peak_force_n'] == 12.
    assert stats['nonfoot_links']['thigh']['peak_force_n'] == 30.
    assert stats['nonfoot_links']['thigh']['peak_duration_s'] == pytest.approx(.06)
    assert all(row['control_sample_fraction_force_gt_10n'] == .5
               for row in stats['nonfoot_links'].values())
    assert stats['foot_clearance'] == pytest.approx(dict(finite_count=4, mean_m=.2, min_m=.1, max_m=.3))
    assert stats['foot_next_edge_distance'] == dict(finite_count=0, mean_m=None, min_m=None, max_m=None)
    empty = _RolloutTelemetry(torch.tensor([True]))
    empty.add({})
    assert empty.finish()['stair_telemetry']['nonfoot_links'] == {}
