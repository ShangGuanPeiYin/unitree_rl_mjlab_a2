"""Retiring U must preserve G cases while excluding U from every active course."""
import pytest
from src.tasks.velocity.v10 import cases, spec
from src.tasks.velocity.v10.tasks import combinations


@pytest.mark.parametrize('course', ['D1', 'D2', 'D3', 'PPO', 'P0', 'P1'])
def test_every_training_role_has_only_grounded_variants(course):
    for role in spec.ROLES:
        rows = combinations(role, course)
        assert rows and all(r['task'] == role for r in rows)
        assert all(r.get('encoding', 'G') == 'G' for r in rows)


@pytest.mark.parametrize('course,name,replicas,expected', [
    # Hashes of the original G subset before removing U: seeds, spawn states,
    # timeouts and group/case identities must remain byte-for-byte equivalent.
    ('D1', 'A', 20, '638ff42c8139e7ab65de2933da215045d66d59f4449b6e7c6346a03566d4ada5'),
    ('D2', 'B', 20, '2386d4c04873cb091afe9d38d4d733422d526387a8245053431ad98dfbee5496'),
    ('D3', 'DAGGER_FINAL', 100, 'bf1ccc84a50f5b34fe04d430d2f38687c5d88d0f0281e24502092564ca72c008'),
    ('PPO', 'PPO_FINAL', 100, '9bcf6a32d6aec693511b74dc69a78955f72c143483f032846d7ba5288291a6a7'),
    ('D3', 'TRAIN', 1, '7d01e2b3c99ee6c065a254c1f0bff30520fdfb768d71df8b487b952fecb8d34a'),
])
def test_retained_g_cases_are_identical(course, name, replicas, expected):
    assert cases.digest(cases.suite(course, name, replicas)) == expected


def test_smaller_evaluation_schedule_preserves_global_cap_and_gate_coverage():
    plan = cases.evaluation_plan()
    assert len(plan['runs']) == 71
    assert plan['max_samples'] == sum(r['max_samples'] for r in plan['runs']) == 855631980
    assert plan['expected_cache_saving'] == 262956960
    assert plan['global_cap'] == 1685390840
    assert plan['scenario_encodings'] == ['G']
    assert {(r['course'], r['suite']) for r in plan['runs'] if r['kind'] == 'teacher_admission'} == {
        (c, s) for c in ('D1', 'D2', 'D3') for s in ('A', 'B')}
    assert all(r['replicas'] == (100 if r['kind'].endswith('final') else 20) for r in plan['runs'])


def test_checkpoint_with_retired_recipe_is_rejected(tmp_path):
    import torch
    from src.tasks.velocity.v10.checkpoint import checkpoint_save, checkpoint_load
    path = tmp_path / 'old.pt'
    checkpoint_save(path, dict(num_envs=512, physical_sha256='physics'))
    state = torch.load(path, weights_only=False)
    state['recipe'] = 'v10-dual-teacher-dagger-ppo-v1.1'
    torch.save(state, path)
    with pytest.raises(ValueError, match='identity'):
        checkpoint_load(path, num_envs=512, physical_sha256='physics', restore_random=False)
