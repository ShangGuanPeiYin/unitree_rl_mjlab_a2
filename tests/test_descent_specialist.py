import pytest
import torch

from src.tasks.stairs.audit import Route
from src.tasks.stairs.controller import StairController
from src.tasks.stairs.descent import Transfer, curriculum, advance_streak
from src.tasks.stairs.env import StairsEnv


def pose(level, lift=0.):
    return torch.tensor([.2*level-.1, 0., .032+.04*level+lift]).expand(2, 4, 3).clone()


def stance(tracker, level):
    for _ in range(3):
        result = tracker.step(pose(level), torch.full((2, 4), 20.))
    return result


def test_transfer_sequence_and_reset():
    t = Transfer(Route(-1, 5, .04), 2, 'cpu')
    stance(t, 5)
    for i in range(2):
        feet = pose(5, .01)
        if i:
            feet[1] = pose(5)[1]
        t.step(feet, torch.zeros(2, 4))
    active, passive, paired, loads = stance(t, 4)
    assert active.tolist() == [4, 0] and passive.tolist() == [0, 4]
    assert paired.tolist() == [1, 0] and loads.tolist() == [4, 4]
    assert stance(t, 4)[0].sum() == 0
    t.reset(torch.tensor([1]))
    assert t.last[:, 0].tolist() == [4, -1] and t.clean.all()
    t.step(pose(4, .02), torch.zeros(2, 4))
    t.step(pose(4, .02), torch.zeros(2, 4))
    assert stance(t, 2)[0].sum() == 0
    assert not t.clean.any()


def test_block_passive_drop_and_repeated_credit():
    t = Transfer(Route(-1, 5, .04), 2, 'cpu')
    stance(t, 5)
    assert stance(t, 4)[0].sum() == 0  # dragging a loaded foot
    assert not t.clean.any()
    t.reset(slice(None))
    stance(t, 5)
    for level in [4, 5, 4]:
        for _ in range(2):
            t.step(pose(5, .02), torch.zeros(2, 4))
        active, _, _, _ = stance(t, level)
    assert not active.any() and t.covered().tolist() == [1, 1]


def shaped(t, feet, load, peak=(0., 0.), speed=(0., 0.), command=-.20):
    return t.reward(feet, load, torch.zeros(2, 3), torch.tensor([False, True]),
                    torch.zeros(2), torch.tensor([peak, (0., 0.)]).T,
                    torch.full((2, 3), command), torch.full((2, 4), 5*t.route.rise),
                    torch.tensor(speed))[1]


def test_support_loss_full_route():
    t = Transfer(Route(-1, 5, .04), 2, 'cpu')
    for frame in range(1, 10):
        metrics = shaped(t, pose(5, .02), torch.zeros(2, 4))
        assert metrics['under_event'].tolist() == [frame >= 9]*2
        assert metrics['support_cost'].tolist() == pytest.approx([-.12 if frame >= 5 else -.06]*2)
    assert not t.clean.any()
    t.reset(torch.tensor([0]))
    assert t.under.tolist() == [0, 9]
    shaped(t, pose(5), torch.full((2, 4), 20.))
    assert not t.under.any()


def test_impact_and_slip():
    t = Transfer(Route(-1, 5, .04), 2, 'cpu')
    load = torch.full((2, 4), 20.)
    m = shaped(t, pose(5), load, peak=(15., 30.), speed=(.15, .30))
    assert m['nonfoot_cost'].tolist() == pytest.approx([0., -.25])
    assert m['linear_slip'].tolist() == pytest.approx([-.0075, -.015])
    feet = pose(5)
    feet[:, 0, 1] = .035
    m = shaped(t, feet, load, peak=(29.99, 30.))
    assert m['nonfoot_event'].tolist() == [False, True]
    assert m['anchor_slip'].tolist() == pytest.approx([-.001]*2)
    assert 'finish_bonus' not in m


def test_swing_target_clipping_and_command_gate():
    t = Transfer(curriculum()[1], 2, 'cpu')
    feet = pose(5)
    feet[..., 2] = 1.032
    feet[:, 0, 2] += .05
    load = torch.full((2, 4), 20.)
    load[:, 0] = 0
    assert shaped(t, feet, load)['swing_reward'].tolist() == pytest.approx([.002, .001])
    feet[:, 0, 2] += .3
    assert shaped(t, feet, load)['swing_reward'].tolist() == pytest.approx([.002]*2)
    assert not shaped(t, feet, load, command=0.)['swing_reward'].any()


def test_course():
    routes = curriculum()
    assert routes == [Route(-1, 20, .15), Route(-1, 20, .20)]
    for route in routes:
        assert advance_streak(route, 115, 128, 1) == 0
        assert advance_streak(route, 116, 128, 1) == 2
    with pytest.raises(ValueError):
        StairsEnv(Route(1), 1, device='cpu', profile='specialist')


class Original(torch.nn.Module):
    def forward(self, obs):
        return obs['heightmap'][:, 0, 0, :12]


class Expert(torch.nn.Module):
    def forward(self, obs):
        return torch.ones(len(obs['proprio']), 12)


def test_switch_preserves_legacy_commands_and_packets():
    cmd = torch.tensor([[-.25, 0, 0], [.25, 0, 0], [0, .25, 0], [0, -.25, 0],
                        [.2, .2, 0], [0, 0, .4], [.3, 0, -.3], [-.35, 0, 0]])
    n = len(cmd)
    ctrl = StairController(Original(), Expert(), n, 'cpu')
    m = torch.zeros(n, 3, 40, 30)
    original = torch.full_like(m, -.5)
    m[:, 1] = 1
    m[:-1, 0] = (torch.arange(40)//4)[:, None]*.04/1.5
    m[:, 1, :, 12:14] = 0
    obs = dict(proprio=torch.zeros(n, 45), heightmap=m)
    obs['proprio'][:, 6:9] = cmd
    assert (ctrl(obs, original) == -.5).all()
    m[:, 2] = .04
    assert (ctrl(obs, original) == -.5).all()
    for _ in range(10):
        m[:, 2] = 0
        action = ctrl(obs, original)
    assert (action[0] == 1).all() and (action[1:] == -.5).all()
    ctrl.reset(torch.tensor([1]))
    assert ctrl.enabled[0]
    m[:, 0] = 0
    for _ in range(12):
        action = ctrl(obs, original)
    assert (action == -.5).all()


def test_guard_threshold_and_high_water_reset():
    from scripts.train_stairs import StageGuard
    guard = StageGuard(110)

    def probe(passed):
        return guard.observe(curriculum()[0], dict(passed=passed, count=128))

    assert probe(92) == probe(93) == 'keep'
    for i in range(3):
        assert probe(92) == 'keep'
        assert probe(92) == 'rollback'
        assert guard.rollbacks == i+1
    assert probe(111) == 'best' and guard.rollbacks == 0
    guard = StageGuard(31)
    assert probe(0) == probe(0) == 'keep'


def test_resume_and_rollback(tmp_path):
    from scripts.train_stairs import restore, rollback, parse_args, stage_limit
    import hashlib
    from src.tasks.velocity.v10.model import V10ActorCritic
    model = V10ActorCritic()
    path = tmp_path/'test.pt'
    model.std.data.fill_(.19)
    torch.save(dict(model=model.state_dict()), path)
    args = parse_args(['out', '--hz', '500', '--resume', str(path), '--reset-optimizer',
                       '--stage-budget', '7', '--start-stage', '1', '--end-stage', '1'])
    assert (args.start_stage, args.end_stage, args.reset_optimizer) == (1, 1, True)
    assert stage_limit(16, 10, 100, args.stage_budget) is None
    assert stage_limit(17, 10, 100, args.stage_budget) == 'stage_budget'
    assert stage_limit(15, 10, 15, args.stage_budget) == 'total_budget'
    with pytest.raises(ValueError):
        restore(model, args.resume, 'wrong')
    model.std.data.zero_()
    restore(model, args.resume, hashlib.sha256(path.read_bytes()).hexdigest())
    assert model.std.max().item() == pytest.approx(.19)
    lr, cap = 3e-5, .20
    for expected_lr, expected_cap in [(1.5e-5, .14), (7.5e-6, .10), (5e-6, .10)]:
        opt, lr, cap = rollback(model, path, lr, cap)
        assert (lr, cap) == (expected_lr, expected_cap)
        assert model.std.max().item() == pytest.approx(cap)
        assert not opt.state and opt.param_groups[0]['lr'] == lr
    for flags in [['--stage-budget', '0'], ['--start-stage', '1', '--end-stage', '0'],
                  ['--end-stage', '2'], ['--rounds', '10001']]:
        with pytest.raises(SystemExit):
            parse_args(['out', '--hz', '500', *flags])


def test_passive_event_cost():
    t = Transfer(Route(-1, 5, .04), 2, 'cpu')
    stance(t, 5)
    t.step(pose(5), torch.zeros(2, 4))
    for _ in range(3):
        m = shaped(t, pose(4), torch.full((2, 4), 20.))
    assert m['passive'].tolist() == [4, 4]
    assert m['event_reward'].tolist() == [-2., -2.]


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.std = torch.nn.Parameter(torch.tensor([.19]))

    def constrain_std(self, cap):
        with torch.no_grad():
            self.std.clamp_(.05, cap)


def test_adam_warm_start(tmp_path):
    from scripts.train_stairs import warm_start
    model = TinyModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-5)
    model.std.sum().backward()
    opt.step()
    path = tmp_path/'resume.pt'
    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), stage=0,
                    max_std=.14, update=1300), path)
    opt, lr, cap, source = warm_start(TinyModel(), path, None, False)
    assert opt.state and (lr, cap, source['update']) == (1e-5, .14, 1300)
    opt, lr, cap, _ = warm_start(TinyModel(), path, None, True)
    assert not opt.state and (lr, cap) == (3e-5, .20)


@pytest.mark.parametrize('scores,budget,updates,reason', [
    ([90, 80], 7, 7, 'stage_budget'),
    ([110]+[80]*6, 1000, 300, 'rollback_limit'),
    ([120, 116, 116], 50, 50, None),
])
def test_stage_loop(monkeypatch, tmp_path, scores, budget, updates, reason):
    from types import SimpleNamespace
    from src.tasks.stairs import learn
    from scripts.train_stairs import run_stage
    sequence = iter(scores)
    resets = []
    env = SimpleNamespace(route=curriculum()[0], reset=lambda: resets.append(True))
    model = TinyModel()
    opt = torch.optim.Adam(model.parameters(), lr=3e-5)
    monkeypatch.setattr(learn, 'collect', lambda *args: (None, None, {}))
    monkeypatch.setattr(learn, 'update', lambda *args, **kwargs: {})
    monkeypatch.setattr(learn, 'probe', lambda *args: dict(
        count=128, passed=next(sequence), reasons={'edge': 2}))
    manifest = dict(max_updates=5000, end_stage=0, stage_budget=budget)
    end, _, lr, cap, passed, stop, report = run_stage(
        env, None, model, opt, tmp_path, manifest, 0, 12, 3e-5, .20)
    assert end == updates+12 and stop == reason and passed == (reason is None)
    assert report['reasons'] == {'edge': 2}
    if reason == 'rollback_limit':
        assert len(resets) == 3 and (lr, cap) == (5e-6, .10)
        assert torch.load(tmp_path/'candidate_0.pt', weights_only=True)['update'] == 12


def test_planned_descent_starts_on_platform_and_releases_after_exit():
    ctrl = StairController(Original(), Expert(), 2, 'cpu', planned_descent=True)
    m = torch.zeros(2, 3, 40, 30)
    m[:, 1] = 1
    legacy = torch.full_like(m, -.5)
    obs = dict(proprio=torch.zeros(2, 45), heightmap=m)
    obs['proprio'][:, 6] = torch.tensor([-.35, .35])
    for _ in range(12):
        act = ctrl(obs, legacy)
        assert (act[0] == 1).all() and (act[1] == -.5).all()
    assert ctrl.approach.tolist() == [True, False]
    m[:, 0] = (torch.arange(40)//4)[:, None]*.04/1.5
    for _ in range(2):
        ctrl(obs, legacy)
    assert not ctrl.approach.any()
    m[:, 0] = 0
    for _ in range(15):
        act = ctrl(obs, legacy)
    assert (act == -.5).all()
    ctrl.reset(torch.tensor([0]))
    act = ctrl(obs, legacy)
    assert (act[0] == 1).all() and (act[1] == -.5).all()


def test_contact_and_support_are_diagnostic_but_body_hit_terminates(monkeypatch):
    env = StairsEnv(curriculum()[0], 3, seed=42, device='cpu', physics_hz=500,
                    profile='specialist', training=True)
    try:
        simulate = env._simulate

        def inject(actions):
            result = simulate(actions)
            env.peak[0, 0] = 400.
            result[0][1] = True  # base contact
            env.contacts.top_forces[2] = 0
            return result

        monkeypatch.setattr(env, '_simulate', inject)
        env.transfer.under[2] = 8
        _, _, done, info = env.step(torch.zeros(3, 12), record=True)
        assert done.tolist() == [False, True, False]
        assert info['descent']['nonfoot_event'][0]
        assert info['descent']['under_event'][2]
        assert torch.equal(info['failed'], done)
        assert torch.equal(info['frame'][:, 30].bool(), done)
        assert env.age.tolist() == [1, 0, 1]
        assert env.transfer.under[2] == 9
    finally:
        env.close()


def test_promotion_after_rollback_refreshes_optimizer(tmp_path):
    from scripts.train_stairs import StageGuard, next_stage_optimizer, rollback
    model = TinyModel()
    candidate = tmp_path/'candidate_0.pt'
    torch.save(dict(model=model.state_dict()), candidate)
    guard = StageGuard(110)
    route = curriculum()[0]
    for passed in (60, 60):
        action = guard.observe(route, dict(passed=passed, count=128))
    assert action == 'rollback'
    old, lr, cap = rollback(model, candidate, 3e-5, .20)
    assert (lr, cap) == (1.5e-5, .14)
    model.std.sum().backward()
    old.step()
    assert old.state
    for passed in (116, 117):
        guard.observe(route, dict(passed=passed, count=128))
    assert guard.streak == 2
    promoted = model.std.detach().clone()
    new, lr, cap = next_stage_optimizer(model)
    assert (lr, cap) == (3e-5, .20)
    assert new is not old and not new.state and new.param_groups[0]['lr'] == lr
    torch.testing.assert_close(model.std, promoted)


def test_shared_gpu_options_and_gate(monkeypatch):
    from scripts import train_stairs as trainer
    uuid = 'GPU-f948f612-bdc7-7c1c-0e5f-a2bb0584c03d'
    base = ['out', '--hz', '500']
    flags = ['--gpu-uuid', uuid, '--memory-fraction']
    default = trainer.parse_args(base)
    assert (default.start_stage, default.end_stage) == (0, len(curriculum())-1)
    assert (default.stage_budget, default.rounds, default.num_envs) == (5000, 10000, 4096)
    assert default.gpu_uuid is default.memory_fraction is None
    assert trainer.parse_args(base+flags+['.9']).memory_fraction == .9
    for args in [flags[:2], flags[2:]+['.42'], ['--gpu-uuid', '../other', '--memory-fraction', '.42'],
                 *(flags+[v] for v in ['nan', 'inf', '0', '-.1', '.901'])]:
        with pytest.raises(SystemExit):
            trainer.parse_args(base+args)
    minimum = int(24564*.42)+2048
    for free in [minimum-1, minimum]:
        monkeypatch.setattr(trainer.subprocess, 'check_output',
                            lambda *a, **kw: f'{uuid}, {free}, 24564')
        if free < minimum:
            with pytest.raises(RuntimeError, match='insufficient'):
                trainer.shared_memory_gate(uuid, .42)
        else:
            assert trainer.shared_memory_gate(uuid, .42)['required_mib'] == minimum
    with pytest.raises(RuntimeError, match='UUID mismatch'):
        trainer.shared_memory_gate(uuid[:-1]+'a', .42)
