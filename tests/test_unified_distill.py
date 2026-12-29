from pathlib import Path

import pytest
import torch

from scripts import train_unified as runner
from src.tasks.unified import distill as bc
from src.tasks.unified.model import Student, TEACHER_SHA


def test_packed_input_excludes_privileged_coordinates():
    obs = dict(proprio=torch.randn(3, 45), history=torch.randn(3, 5, 45),
               student_map=torch.randn(3, 3, 40, 30),
               heightmap=torch.full((3, 3, 40, 30), torch.nan),
               route_error=torch.full((3, 3), torch.nan))
    target = torch.full((3, 12), 4.5)
    data = bc.pack(obs, target)
    assert data.shape == (3, 3882) and torch.isfinite(data).all()
    inputs, label = bc.unpack(data)
    assert all(torch.equal(a, b) for a, b in zip(inputs, bc.student_inputs(obs)))
    torch.testing.assert_close(label, target)


def test_four_candidates_use_the_correct_grid_and_teacher():
    def actor(fixed):
        return lambda obs: (obs['heightmap'][:, 1, 0, 0] + fixed)[:, None].expand(-1, 12)
    obs = dict(proprio=torch.zeros(8, 45), sample_z=torch.ones(8),
               heightmap=torch.zeros(8, 3, 40, 30))
    labels = bc.teacher_action('up20', {'B41': actor(0), 'R500': actor(5)}, obs, None)
    assert labels[:, 0].tolist() == [0, 0, 5, 5, 1, 1, 6, 6]
    assert obs['heightmap'].sum() == 0


def test_per_skill_replay_and_mixed_bc_dagger_update():
    demos = {k: torch.full((2, 3882), .15) for k in bc.SKILLS}
    new = {k: -v for k, v in demos.items()}
    data, counts = bc.sample_replay(demos, new, 2, torch.Generator())
    assert counts == [4]*7 + [14, 14]
    assert all(torch.isclose(x.mean(), torch.tensor(0.), atol=1e-6) for x in data.split(counts))
    s = Student()
    opt = torch.optim.Adam(s.parameters(), lr=1e-4)
    before = s.mlp[-1].weight.clone()
    reports = []
    for bank in ({}, new):
        bc.fit(s, opt, demos, bank, updates=1, per_skill=2, seed=5, log=reports.append)
    assert not torch.equal(before, s.mlp[-1].weight)
    assert len(reports) == 2 and all(0 <= x['loss'] < 1e5 for x in reports)
    demos['reverse'] = demos['reverse'][:0]
    with pytest.raises(ValueError, match='reverse'):
        bc.sample_replay(demos, {}, 2, torch.Generator())


def test_demo_contract_and_heldout_seeds(tmp_path):
    f = tmp_path/'up15.pt'
    metadata = dict(task='up15', teacher='B41_floor', success=True, physics_hz=500, seed=99,
                    speed=.25, control_hz=50, action_clip=None, teacher_sha=TEACHER_SHA,
                    episodes=1, rows=torch.ones(1, 3882))
    runner.save(f, metadata)
    rows, stats = runner.read_demo(f, 'up15')
    assert stats['seed'] == 99 and len(rows['up15']) == 1
    for wrong in [dict(task='up20'), dict(action_clip=3.), dict(success=False),
                  dict(teacher_sha={}), dict(physics_hz=200), dict(rows=torch.zeros(0, 3882))]:
        runner.save(f, dict(metadata, **wrong))
        with pytest.raises(ValueError):
            runner.read_demo(f, 'up15')
    args = runner.parse([str(tmp_path/'fresh'), '--evaluate-only', str(f), '--eval-seed', '99'])
    runner.save(f, dict(schema=runner.SCHEMA, teachers=TEACHER_SHA, smoke=False, seeds=[99],
                        action_clip=None))
    with pytest.raises(ValueError, match='invalid checkpoint'):
        runner.verify(args, f, {}, 'cpu')


@pytest.mark.parametrize('flags', [
    ['--eval-seed', '43'], ['--gpu-uuid', 'bad'], ['--memory-fraction', '.1'],
    ['--worlds', '0'], ['--dagger-steps', '0'], ['--lr', 'nan'], ['--count', '0'],
])
def test_invalid_runs_are_rejected_before_allocation(tmp_path, flags):
    with pytest.raises(SystemExit):
        runner.parse([str(tmp_path/'new'), *flags])


def test_archive_isolation(tmp_path):
    with pytest.raises(SystemExit):
        runner.parse([str(tmp_path)])
    args = runner.parse([str(tmp_path/'new'), '--smoke'])
    assert args.output == Path(tmp_path/'new') and args.final_ascent_steps == 3
    assert runner.TASKS == ('flat', 'up15', 'up20')


def test_bc_to_dagger_preserves_adam_and_refuses_swapped_archives(tmp_path, monkeypatch):
    from src.tasks.velocity.v10.model import V10ActorCritic

    teachers = {'B41': V10ActorCritic().eval()}
    bank = {k: torch.randn(3, 3882)*.05 for k in bc.SKILLS}
    chosen = dict(flat='omni', up15='B41_floor', up20='B41_floor')
    digests = {k: str(i) for i, k in enumerate(runner.TASKS)}
    monkeypatch.setattr(runner, 'demonstrations',
                        lambda *args: (bank, chosen, {1234}, digests))
    args = runner.parse([str(tmp_path/'bc'), '--bc-only', '--bc-updates', '2', '--batch-unit', '2'])
    args.output.mkdir()
    saved = runner.train(args, teachers, 'cpu')
    assert runner.verify(args, saved, teachers, 'cpu')['eligible'] is False
    visits = []

    def collect(task, teachers, worlds, seed, device, **opts):
        visits.append((task, seed, opts['steps']))
        return {k: x for k, x in bank.items() if (k in bc.FLAT_SKILLS if task == 'flat' else k == task)}, {}

    monkeypatch.setattr(bc, 'collect', collect)
    args = runner.parse([str(tmp_path/'dagger'), '--from-bc', str(saved),
                         '--dagger-rounds', '1', '--dagger-updates', '1', '--batch-unit', '2',
                         '--flat-demo', 'flat', '--up15-demo', 'up15', '--up20-demo', 'up20'])
    args.output.mkdir()
    final = runner.train(args, teachers, 'cpu')
    state = torch.load(final, map_location='cpu', weights_only=True)
    assert state['updates'] == 3 and state['seeds'] == [42, 43, 44, 45, 46, 47, 1234]
    assert all(float(p['step']) == 3 for p in state['optimizer']['state'].values())
    assert visits == [('flat', 45, 640), ('up15', 46, 2000), ('up20', 47, 2000)]
    digests['up15'] = 'different'
    with pytest.raises(ValueError, match='incompatible BC'):
        runner.train(args, teachers, 'cpu')
