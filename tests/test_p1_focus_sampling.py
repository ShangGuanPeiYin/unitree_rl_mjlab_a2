from types import SimpleNamespace

import torch

from src.tasks.velocity.v10.runtime import FocusSamplingCounts


def test_action_time_counts_survive_auto_reset_and_keep_short_practice_separate():
    env = SimpleNamespace(slot_pools=['F_WALK', 'S_ROUTE', 'S_ROUTE_SHORT', 'S_ROUTE'],
                          num_envs=4, device='cpu')
    counts = FocusSamplingCounts(env)
    for phases, clocks, tops, handoffs, episodes in (
        (['WALK', 'CLIMB', 'SETUP', 'CLIMB'], [0, 70, 10, 80],
         [0, 1, 0, 0], [0, 0, 1, 0], [dict(env_id=3, success=False)]),
        (['WALK', 'SETUP', 'POST_WALK', 'CLIMB'], [1, 71, 11, 0],
         [0, 0, 0, 0], [0, 1, 0, 0], []),
    ):
        counts.update(dict(control_step=clocks), dict(
            frame=dict(phase=phases, top_event=torch.tensor(tops, dtype=torch.bool),
                       handoff_event=torch.tensor(handoffs, dtype=torch.bool)),
            episodes=episodes))
    result = counts.report()
    assert result['S_ROUTE'] == dict(phase_steps={'CLIMB': 3, 'SETUP': 1},
                                     episode_starts=1, failures_by_phase={'CLIMB': 1},
                                     tops=1, handoffs=1)
    assert result['S_ROUTE_SHORT']['tops'] == 0
    assert result['S_ROUTE_SHORT']['handoffs'] == 1
    assert sum(sum(row['phase_steps'].values()) for row in result.values()) == 8
