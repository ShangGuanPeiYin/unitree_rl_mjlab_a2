from collections import Counter
import pytest
import torch

from src.tasks.velocity.multiskill import ground_first as gf
from src.tasks.velocity.multiskill import cases
from src.tasks.velocity.v10.model import V10ActorCritic
from test_multiskill_learning import observations
from test_multiskill_v3_rewards import frame, step, rate


def test_source_equivalence():
    if not gf.SOURCE.exists():
        pytest.skip("D3 artifact available on training host")
    policy = gf.load_source()
    source = V10ActorCritic().eval()
    source.load_state_dict(torch.load(gf.SOURCE, mmap=True, map_location='cpu', weights_only=False)['model'])
    with torch.inference_mode():
        obs = observations(32)
        assert torch.equal(policy(obs), source(obs))
        assert torch.equal(policy.evaluate(obs), source.evaluate(obs))


def test_stairs_gate():
    assert set(Counter(gf.lane_roles(8096,0)).values()) == {2024}
    m = gf.manifest(0)
    assert len(m)==200 and all(c['task'] in ('FLAT','ROUGH') for c in m)
    rows={c['group_id']:dict(passed=True,successes=18,denominator=20) for c in m}
    report=dict(summaries=rows,invalid_count=0,manifest_sha256=cases.digest(m))
    assert gf.assess(report,0,0)==(0,1,False)
    assert gf.assess(report,0,1)==(1,0,False)
    next(iter(rows.values()))['successes']=17
    assert gf.assess(report,0,1)==(0,0,False)
    assert Counter(gf.lane_roles(8096,1))['UP']==2024
    for level in (1,2,3):
        assert {g['terrain']['N'] for g in gf.groups(level)['UP']}==set(gf.STAIRS[:level])


@pytest.mark.parametrize('q',[-1.,0.,.5,1.,2.])
def test_forward_backward_same_reward(q):
    values=[rate(step(gf.V3RewardState(2,include_forward=True),frame(q,(speed,0.,0.)),15))
            for speed in (.3,-.3)]
    assert values[0]==pytest.approx(values[1])
