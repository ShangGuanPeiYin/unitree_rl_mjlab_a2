"""Small CPU regressions for action noise, retention and rollback persistence."""
import copy
from dataclasses import asdict

import pytest
import torch

from src.tasks.velocity.v10 import p2_eval, p2_train as train, spec
from src.tasks.velocity.v10.model import V10ActorCritic
from src.tasks.velocity.v10.ppo import PPOLearner
from src.tasks.velocity.v10.replay import TaskReservoir


class Policy(torch.nn.Module):
    action_distribution = V10ActorCritic.action_distribution
    constrain_std = V10ActorCritic.constrain_std

    def __init__(self):
        super().__init__()
        self.std = torch.nn.Parameter(torch.full((12,), .1))
        self.mean = torch.nn.Parameter(torch.zeros(12))
        self.value = torch.nn.Parameter(torch.zeros(1))

    def forward(self, obs):
        return self.mean.expand(len(obs['x']), -1)

    def evaluate(self, obs):
        return self.value.expand(len(obs['x']), 1)

    def set_phase(self, phase):
        assert phase == 'P1'


class Replay:
    def sample_per_task(self, n):
        return dict(obs={'x': torch.ones(8)}, actions=torch.zeros(8, 12))


def flat_batch(model):
    obs = {'x': torch.ones(8)}
    actions = torch.zeros(8, 12)
    logp = model.action_distribution(obs).log_prob(actions).sum(-1).detach()
    return dict(obs=obs, actions=actions, log_prob=logp, values=torch.zeros(8),
                advantages=torch.zeros(8), returns=torch.zeros(8))


def test_cli_and_startup_noise_preserve_frozen_p1(monkeypatch):
    argv = ['--checkpoint', 'p1.pt', '--output-dir', 'p2']
    args, defaults = train._parse_args(argv)
    assert args.num_envs == 4096 and args.eval_batch == 1024
    assert asdict(defaults) == dict(lr=7.5e-6, init_std=.1, max_std=.15, entropy_coef=0, keep_coef=2)
    _, custom = train._parse_args(argv + ['--lr', '1e-5', '--init-std', '.09', '--max-std', '.12',
                                          '--entropy-coef', '.001', '--keep-coef', '3'])
    p1 = Policy()
    with torch.no_grad():
        p1.std.fill_(.27)
        p1.std[0] = .07
    bank = TaskReservoir(1)
    bank.seen = dict.fromkeys(spec.ROLES, 1)
    monkeypatch.setattr(train, 'V10ActorCritic', Policy)
    monkeypatch.setattr(train, '_load', lambda _: dict(course='P1', rounds={'PPO':50},
                                                       reservoir=bank.state_dict(), model=p1.state_dict()))
    policy, baseline, learner, _ = train._start_models(None, 'cpu', 42, custom)
    torch.testing.assert_close(baseline.std, p1.std)
    assert not baseline.std.requires_grad
    torch.testing.assert_close(policy.std, torch.full_like(p1.std, .09))
    assert (learner.lr, learner.entropy_coef, learner.keep_coef, learner.max_std) == (1e-5, .001, 3., .12)
    with torch.no_grad():
        policy.std.fill_(.25)
    torch.testing.assert_close(learner.action_distribution({'x':torch.zeros(1)}).scale,
                               torch.full((1,12), .12))
    learner.update(flat_batch(policy), baseline, Replay(), 'P1')
    assert policy.std.max() <= .12


@pytest.mark.parametrize('option,value', [('--lr','0'),('--max-std','.07'),('--init-std','.01'),
                                           ('--entropy-coef','nan'),('--keep-coef','-1')])
def test_reject_invalid_ppo_settings(option, value):
    with pytest.raises(SystemExit):
        train._parse_args(['--checkpoint','x','--output-dir','y',option,value])


def test_zero_entropy_disables_std_pressure_without_hiding_entropy():
    for enabled in (False, True):
        model = Policy()
        learner = PPOLearner(model) if enabled else PPOLearner(model, entropy_coef=0.)
        assert learner.lr == spec.LR and learner.keep_coef == 1. and learner.max_std == .30
        before = model.std.detach().clone()
        losses = learner.update(flat_batch(model), copy.deepcopy(model), Replay(), 'P1')
        assert losses['entropy'] < -10 and losses['policy'] == 0.
        if enabled:
            assert learner.entropy_coef == .003 and (model.std > before).all()
        else:
            assert torch.equal(model.std, before)


def test_retention_multiplier_scales_gradient_before_clipping():
    gradients = []
    for coef in (1., 2.):
        model = Policy()
        target = copy.deepcopy(model)
        with torch.no_grad():
            target.mean.fill_(.1)
        learner = PPOLearner(model, entropy_coef=0., keep_coef=coef)
        model.mean.register_hook(lambda grad: gradients.append(grad.clone()) if grad.any() else None)
        learner.update(flat_batch(model), target, Replay(), 'P1')
    assert len(gradients) == 40
    torch.testing.assert_close(gradients[20], gradients[0]*2)


def test_retention_uses_only_paired_p1_successes():
    def rows(outcomes):
        return [dict(case_sha256=str(i), passed=x) for i,x in enumerate(outcomes)]
    baseline = rows([True,True,False])
    assert p2_eval._retention_rate(rows([True,False,True]), baseline) == .5
    with pytest.raises(ValueError, match='paired'):
        p2_eval._retention_rate(baseline[::-1], baseline)


def test_nominal_replay_strata_use_action_time_metadata_and_fallback():
    from types import SimpleNamespace as Obj
    from src.tasks.velocity.v10.p2_replay import RetentionSampler
    from src.tasks.velocity.v10.replay import TASKS
    bank = TaskReservoir(1)
    bank.add(dict(task=list(TASKS), actions=torch.zeros(6,12), obs={'x':torch.zeros(6)}))
    sampler = RetentionSampler(bank)
    env = Obj(current_cases=[dict(width=w) for w in (.8, 1.2, .8, .8, .8)],
              states=[Obj(task='P_STOP', phase='WALK') for _ in range(5)],
              domain=Obj(episodes=[Obj(dynamics=i == 2, latency=i == 3) for i in range(5)]))
    env.states[4].phase = 'HOLD'
    sampler.before_step(env, 0)
    env.states[0].phase = 'RESTART'
    sampler.before_step(env, 5)
    pool = sampler.bind(dict(actions=torch.ones(10,12), obs={'x':torch.arange(1.,11.)}))
    assert pool == {'P_STOP/narrow':1, 'P_STOP/restart':1}
    old = sampler.sample_per_task(8)
    x = old['obs']['x'].view(6,8)
    assert x[TASKS.index('P_STOP')].tolist() == [1,0,6,0,0,0,0,0]
    assert (x > 0).sum() == 2 and old['actions'].shape == (48,12)
    assert not bank.data['P_STOP']['obs']['x'].any()


@pytest.mark.parametrize('passed', [False, True])
def test_zero_gate_preserves_p1_and_commits_next_stage(tmp_path, monkeypatch, passed):
    monkeypatch.setattr(train, 'V10ActorCritic', Policy)
    p1 = tmp_path/'p1.pt'
    bank = TaskReservoir(1)
    bank.seen = dict.fromkeys(spec.ROLES, 1)
    model = Policy()
    train._save(p1, dict(course='P1', rounds={'PPO':50}, reservoir=bank.state_dict(), model=model.state_dict()))
    context = dict(p1_root='p1', checkpoint_sha256=train.sha256(p1), certificate_sha256=None, acceptance_event='ab')
    source = tmp_path/'old'
    candidate = source/'gates/A/000500/candidate.pt'
    train.atomic_json(source/'manifest.json', dict(p1_sha256=context['checkpoint_sha256']))
    old_id = train.sha256(source/'manifest.json')
    with torch.no_grad():
        model.mean.fill_(.3)
        model.std.fill_(.08)
        model.value.fill_(.7)
    train._save(candidate, dict(schema=train.SCHEMA, manifest_sha256=old_id, model=model.state_dict(),
                                progress=dict(stage='A', round=500)))
    train.atomic_json(candidate.with_name('gate_result.json'),
                      dict(stage='A', manifest_sha256=old_id, checkpoint_sha256=train.sha256(candidate)))
    with pytest.raises(ValueError, match='differs'):
        train._warm_source(candidate, 'different')
    warm = train._warm_source(candidate, context['checkpoint_sha256'])
    current, baseline, learner, _ = train._start_models(p1, 'cpu', 42, warm=warm)
    assert torch.equal(current.mean, model.mean) and torch.equal(current.value, model.value)
    assert current.std.eq(.1).all() and not baseline.mean.any() and not baseline.value.any()
    assert not learner.optimizer.state
    calls = []
    def evaluate(output, stage, final, device, gate_dir, digest):
        calls.append((stage, gate_dir.name))
        return dict(passed=passed, score=.9 if passed else .7, nominal_retention_rate=1.)
    monkeypatch.setattr(train, '_evaluate', evaluate)
    monkeypatch.setattr(train, '_preflight', lambda *a: pytest.fail('no preflight updates in evaluation'))
    out = tmp_path/'new'
    for _ in range(2):
        assert train.train(p1, out, context, device='cpu', warm_start_p2=candidate, evaluate_only=True)
    assert calls == [('A', '000000')]
    progress = train._load(out/'latest.pt')['progress']
    assert progress['stage'] == ('B' if passed else 'A') and progress['phase'] == 'train'
    assert progress['total_round'] == 0 and progress['best']['A']['round'] == 0
    assert not (out/'updates').exists()
    candidate.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='changed'):
        train._start_models(p1, 'cpu', 42, warm=warm)


def test_rollback_thresholds_limits_and_resume(tmp_path):
    model = Policy()
    learner = PPOLearner(model, lr=1.5e-5)
    progress = dict(stage='A', round=100, total_round=100, best={}, rollbacks=[])
    bank = TaskReservoir(1)

    def gate(n, score, rate, passed=False):
        progress.update(round=n, total_round=progress['total_round']+100)
        path = tmp_path/f"{progress['stage']}-{n}.pt"
        train._snapshot(path, 'run', model, learner, bank, progress)
        record = dict(round=n, checkpoint=str(path), sha256=train.sha256(path),
                      score=score, nominal_retention_rate=rate)
        return train._record_gate(progress, record, passed, model, learner, 'run')

    assert gate(100, .8, .99) is None
    assert gate(200, .72, .92) is None
    learner.update(flat_batch(model), copy.deepcopy(model), Replay(), 'P1')
    assert learner.optimizer.state
    with torch.no_grad():
        model.mean.fill_(.8)
    rng = learner.rng.get_state()
    event = gate(300, .719, .99)
    assert event['reasons'] == ['score_drop'] and event['best_round'] == 100
    assert not model.mean.any() and not learner.optimizer.state and learner.lr == 7.5e-6
    assert torch.equal(rng, learner.rng.get_state())
    assert progress['round'] == 300 and progress['total_round'] == 400
    train._snapshot(tmp_path/'latest.pt', 'run', model, learner, bank, progress)
    restored = train._load(tmp_path/'latest.pt')
    learner = PPOLearner(model)
    learner.load_state_dict(restored['optimizer'])
    progress = restored['progress']
    assert learner.lr == 7.5e-6 and progress['rollbacks'] == [event]
    assert gate(400, .83, .919)['reasons'] == ['nominal_retention']
    assert progress['best']['A']['round'] == 100 and learner.lr == 3.75e-6
    assert gate(500, .1, .1) is None and len(progress['rollbacks']) == 2
    assert gate(600, .83, .99) is None
    assert gate(700, .5, .99)['best_round'] == 600
    assert learner.lr == 1.875e-6
    progress['stage'] = 'B'
    assert gate(100, .9, .99) is None
    assert gate(200, .75, .99)['stage'] == 'B'
    assert gate(300, .8, .91, passed=True) is None
    assert len(progress['rollbacks']) == 4
    (tmp_path/'B-100.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='digest'):
        gate(400, .1, .1)
