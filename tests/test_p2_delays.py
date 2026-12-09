import torch

from src.tasks.velocity.v10.p2_delay import P2Delay


def sample(n, tag):
    prop = torch.full((n, 45), float(tag))
    height = torch.zeros((n, 3, 40, 30))
    height[:, 0] = tag
    height[:, 1] = 1
    height[:, 0, 0, 0] = 0
    height[:, 1, 0, 0] = 0
    height[:, 2, 0, 0] = 1
    return prop, height


def setup(delays):
    link = P2Delay(len(delays), 'cpu')
    prop, height = sample(len(delays), 0)
    link.reset(link.ids, prop, height, delays, [40, 60, 100], [0, 0, 0], link.ids + 7)
    return link


def test_zero_and_sub_control_tick_delays():
    link = setup([[0, 0, 0], [7, 20, 60]])
    assert link.heightmap[0, 1, 1, 1] == 1
    assert link.heightmap[1, 2].min() == 1
    issued = torch.ones((2, 12))
    link.issue(issued)
    for tick in range(4):
        expected = 1 if tick >= 2 else 0
        assert link.action_for_substep(tick)[:, 0].tolist() == [1, expected]
    for tag in range(1, 9):
        prop, height = sample(2, tag)
        link.advance(prop, height, torch.tensor([tag % 5 == 0] * 2))
        assert link.proprio[:, 0].tolist() == [tag, tag - 1]
        assert link.proprio[:, 6].tolist() == [tag] * 2
        assert link.proprio[:, 33:].eq(issued).all()
        assert link.heightmap[0, 0, 1, 1] == tag // 5 * 5
        assert abs(link.heightmap[0, 2, 1, 1].item() - tag % 5 * .04) < 1e-6
        if tag < 3:
            assert link.heightmap[1, 2].min() == 1
        else:
            latest_tag = (tag - 3) // 5 * 5
            assert link.heightmap[1, 0, 1, 1] == latest_tag
            assert abs(link.heightmap[1, 2, 1, 1].item() - (tag - latest_tag) * .04) < 1e-6
        assert link.heightmap[:, 2, 0, 0].eq(1).all()


def test_reordered_action_stale_packet_and_reset_isolation():
    link = setup([[40, 0, 100], [40, 0, 100]])
    prop, height = sample(2, 0)
    link.issue(torch.ones((2, 12)))
    link.advance(prop, height, torch.tensor([False, False]))
    link.base[:, 0] = 0  # newer packet overtakes the first
    link.issue(torch.full((2, 12), 2.))
    assert link.action_for_substep(0).eq(2).all()
    link.advance(prop, height, torch.tensor([False, False]))
    assert link.action_for_substep(0).eq(2).all()
    prop, height = sample(2, 9)
    link.reset(torch.tensor([0]), prop, height, [40, 60, 100], [40, 60, 100], [0, 0, 0], [105])
    assert link.now.tolist() == [0, 40]
    assert link.action_for_substep(0)[:, 0].tolist() == [0, 2]
    assert link.proprio[0, 0] == 9
    assert link.proprio[0, 33:].eq(0).all()
    assert link.heightmap[0, 1].eq(0).all()


def test_maximum_delay_delivers_exact_boundary_not_one_packet_early():
    link = setup([[40, 60, 100]])
    for tick in range(12):
        link.issue(torch.full((1, 12), float(tick + 1)))
        assert link.action_for_substep(0)[0, 0] == max(0, tick - 1)
        prop, height = sample(1, tick + 1)
        link.advance(prop, height, torch.tensor([(tick + 1) % 5 == 0]))
        assert link.proprio[0, 0] == max(0, tick - 2)
        if tick >= 4:
            assert link.heightmap[0, 0, 1, 1] == ((tick + 1) // 5 - 1) * 5


def test_per_episode_jitter_is_reproducible_and_clipped():
    link = setup([[5, 35, 80], [5, 35, 80]])
    link.seed[:] = 5581
    link.jitter[:] = torch.tensor([5, 20, 20])
    values = []
    for tick in range(60):
        link.now[:] = tick * 20
        row = torch.stack([link._packet_delay(link.ids, k) for k in range(3)])
        assert torch.equal(row[:, 0], row[:, 1])
        values.append(row[:, 0])
    values = torch.stack(values)
    assert (values.max(0).values <= torch.tensor([10, 55, 100])).all()
    assert (values.min(0).values >= torch.tensor([0, 15, 60])).all()
    assert values.unique(dim=0).size(0) > 10
