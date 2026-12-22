import torch
from src.tasks.velocity.p3.gait import FootTransfers


def test_each_foot_must_swing_and_cannot_farm_the_same_depth():
    tracker = FootTransfers(2, 'cpu')
    levels = torch.tensor([5, 5])

    def step(x, z, raw, support):
        feet = torch.zeros(2, 4, 3)
        feet[..., 0] = x
        feet[..., 2] = torch.as_tensor(z) + .032
        return tracker.step(feet, torch.full((2, 4), raw), torch.full((2, 4), support),
                            torch.full((2, 4), .5 if x >= 1 else .4), levels, .1)

    step(1.1, .5, True, True)
    for _ in range(3):
        step(1., [.52, .51, .53, .50], False, False)
    step(.9, .4, True, False)
    assert step(.9, .4, True, True)[0].tolist() == [True, False, True, False]
    for _ in range(5):
        step(.85, .50, False, False)
    assert not step(.8, .4, True, True).any()
    step(1.1, .5, True, True)
    for _ in range(4):
        step(1., .54, False, False)
    assert not step(.9, .4, True, True).any()
    tracker.reset([0])
    assert tracker.count.tolist() == [[0]*4, [1, 0, 1, 0]]
    assert not tracker.ready[0].any()


def test_no_credit_for_drop_drag_or_brushing_edge():
    g = FootTransfers(1, 'cpu')
    feet = torch.zeros(1, 4, 3)
    def tick(z, raw, top):
        feet[..., 2] = z + .032
        return g.step(feet, torch.tensor([raw], dtype=torch.bool),
                      torch.full((1, 4), top), torch.full((1, 4), z), torch.tensor([5]), .1)
    tick(.5, [1]*4, True)
    for _ in range(3):
        tick(.54, [0, 1, 0, 0], False)
    tick(.45, [1, 1, 0, 0], False)
    tick(.44, [1, 1, 0, 0], False)
    feet[0, :, 0] = torch.tensor([-.2, -.2, -.02, -.2])
    assert tick(.4, [1]*4, True).tolist() == [[False, False, False, True]]


def test_alternating_diagonal_descent_is_accepted():
    from src.tasks.velocity.p3.quality import DescentQuality, qualified
    tracker = FootTransfers(1, 'cpu')
    q = DescentQuality(1, 'cpu')
    levels = torch.tensor([10])
    surface = torch.ones(1, 4)
    feet = torch.zeros(1, 4, 3)
    feet[..., 0] = 2.1
    z = torch.zeros(1)
    valid = torch.ones(1, dtype=torch.bool)

    def tick(air, pending=False):
        support = ~air
        raw = support if not pending else torch.ones_like(support)
        feet[..., 2] = surface + .032 + (.025 * air if not pending else 0.)
        tracker.step(feet, raw, support, surface, levels, .1)
        assert not q.step(valid, valid, z, z, z+.4, z+.35, z-.175, support,
                          torch.zeros_like(surface), ~valid).any()

    grounded = torch.zeros(1, 4, dtype=torch.bool)
    tick(grounded)
    for _ in range(10):
        for diag in ([True, False, False, True], [False, True, True, False]):
            moving = torch.tensor([diag])
            for _ in range(8):
                feet[..., 0] -= .025*moving
                tick(moving)
            surface -= .1*moving
            tick(moving, pending=True)
            tick(grounded)
    assert tracker.count.tolist() == [[10]*4]
    assert qualified(valid, tracker.count, levels, command=z+.35, **q.metrics(), final=True).all()
