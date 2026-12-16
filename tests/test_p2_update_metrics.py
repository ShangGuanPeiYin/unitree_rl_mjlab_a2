from types import SimpleNamespace

import torch

from src.tasks.velocity.v10 import p2_train


def test_update_separates_timeouts_from_other_failures(monkeypatch):
    stats = dict(focus_sampling={}, rollout_id='unit', samples=48,
                 episodes=[dict(task='P_STOP', timeout=True), dict(task='P_STOP', timeout=False)],
                 per_task={'P_STOP': dict(collected_samples=24, completed_episodes=2, failures=2),
                           'P_WALK': dict(collected_samples=24, completed_episodes=0, failures=0)})
    model = SimpleNamespace(std=torch.full((12,), .10))
    learner = SimpleNamespace(lr=1.5e-5, max_std=.15, action_distribution=object(),
                              update=lambda *args: dict(value=.5, entropy=-10.6))

    def collect(*args, **kwargs):
        assert kwargs['action_distribution'] is learner.action_distribution
        return {}, stats

    monkeypatch.setattr(p2_train, 'collect_rollout', collect)
    row = p2_train._sample_update(None, model, None, learner, None)
    assert row['per_task']['P_STOP']['timeouts'] == 1
    assert row['per_task']['P_STOP']['failures'] == 2
    assert row['per_task']['P_WALK']['timeouts'] == 0
    assert row['std_min'] == row['std_max'] == model.std[0].item()
