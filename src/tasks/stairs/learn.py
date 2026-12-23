"""Single-expert PPO. No reference action, teacher loss or phase switch."""
from collections import Counter
from dataclasses import asdict
import json
import math
import numpy as np
import torch

from ..velocity.v10.ppo import gae, normalize_advantage
from .audit import evaluate
from .policy import distribution


@torch.no_grad()
def collect(env, model, steps=24):
    obs = env.observe()
    # Store maps on host; 8196 x 24 full observations occupy ~3 GiB.
    size = (steps, env.num_envs)
    storage = {k: torch.empty((*size, *v.shape[1:]), device='cpu') for k, v in obs.items()}
    actions, logp, values, rewards, dones = [], [], [], [], []
    for t in range(steps):
        for k in storage:
            storage[k][t].copy_(obs[k])
        dist = distribution(model, obs)
        action = dist.sample()
        actions.append(action)
        logp.append(dist.log_prob(action).sum(-1))
        values.append(model.evaluate(obs).flatten())
        obs, reward, done, _ = env.step(action)
        rewards.append(reward)
        dones.append(done)
    reward, done, value = map(torch.stack, (rewards, dones, values))
    adv, returns = gae(reward, value, done, model.evaluate(obs).flatten())
    batch = dict(actions=torch.stack(actions), logp=torch.stack(logp), value=value,
                 advantages=normalize_advantage(adv), returns=returns)
    if not all(torch.isfinite(t).all() for t in batch.values()):
        raise FloatingPointError("nonfinite rollout")
    return ({k: v.flatten(0, 1) for k, v in storage.items()},
            {k: v.flatten(0, 1) for k, v in batch.items()},
            dict(mean_reward=float(reward.mean()), episodes=int(done.sum())))


def update(model, optimizer, storage, batch, *, epochs=4, micro=2048):
    count = len(batch['actions'])
    device = batch['actions'].device
    stats = torch.zeros(3, device=device)
    for _ in range(epochs):
        for ids in torch.randperm(count, device='cpu').chunk(4):
            optimizer.zero_grad(set_to_none=True)
            for chunk in ids.split(micro):
                obs = {k: v[chunk].to(device) for k, v in storage.items()}
                b = {k: v[chunk.to(device)] for k, v in batch.items()}
                dist = distribution(model, obs)
                delta = dist.log_prob(b['actions']).sum(-1)-b['logp']
                ratio = delta.exp()
                advantage = b['advantages']
                policy = -torch.minimum(ratio*advantage, ratio.clamp(.8, 1.2)*advantage).mean()
                value = model.evaluate(obs).flatten()
                clipped = b['value']+(value-b['value']).clamp(-.2, .2)
                critic = torch.maximum((value-b['returns']).square(),
                                       (clipped-b['returns']).square()).mean()
                loss = policy + critic - .001*dist.entropy().sum(-1).mean()
                (loss * (len(chunk)/len(ids))).backward()
                stats += torch.stack((policy, critic, (ratio-1-delta).mean())).detach()*len(chunk)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            model.constrain_std(.20)
    out = dict(zip(('policy', 'value', 'kl'), (stats/(count*epochs)).tolist()))
    if not all(map(math.isfinite, out.values())):
        raise FloatingPointError(out)
    return out


@torch.no_grad()
def probe(env, model, directory, seed=4711, count=128):
    """One first episode per fixed world, no retries, no policy updates."""
    if not 0 < count <= env.num_envs:
        raise ValueError("invalid probe size")
    directory.mkdir()
    rng = env.gen.get_state()
    env.gen.manual_seed(seed)
    obs = env.reset()
    lengths = torch.zeros(count, dtype=torch.long, device=env.device)
    rows = []
    for t in range(env.route.deadline):
        obs, _, done, info = env.step(model.actor(obs), record=True)
        rows.append(info['frame'][:count].clone())
        lengths[(lengths == 0) & done[:count]] = t+1
        if lengths.all():
            break
    if not lengths.all():
        raise RuntimeError("missing evaluation episodes")
    data = torch.stack(rows).cpu().numpy()
    lengths = lengths.cpu().numpy()
    results = [evaluate(env.route, data[:n, i]) for i, n in enumerate(lengths)]
    summary = dict(seed=seed, route=asdict(env.route), count=count,
                   passed=sum(r['passed'] for r in results),
                   reasons=dict(Counter(k for r in results for k in r['failures'])))
    np.savez_compressed(directory/'traces.npz', frames=data, lengths=lengths)
    (directory/'results.json').write_text(json.dumps(dict(summary=summary, cases=results)))
    env.gen.set_state(rng)
    env.reset()
    return summary
