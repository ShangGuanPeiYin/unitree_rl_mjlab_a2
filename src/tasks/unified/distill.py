"""Old skills only. One shared action target per observable student state."""
from collections import Counter

import torch

from ..stairs.audit import evaluate as audit
from .env import FLAT_SKILLS, make_env, native_teacher_obs
from .evaluate import _covered

ASCENTS = ('up15', 'up20')
SKILLS = (*FLAT_SKILLS, *ASCENTS)
CANDIDATES = ('B41', 'R500', 'B41_floor', 'R500_floor')


def student_inputs(obs):
    return obs['proprio'], obs['history'], obs['student_map']


def pack(obs, action):
    # Never put world coordinates, route_error or the teacher map into replay.
    return torch.cat([x.flatten(1) for x in (*student_inputs(obs), action)], dim=1)


def unpack(rows):
    p, h, m, a = rows.split((45, 225, 3600, 12), dim=1)
    return (p, h.reshape(-1, 5, 45), m.reshape(-1, 3, 40, 30)), a


class AscentTeacher(torch.nn.Module):
    """The optional P2 side-floor reconstruction is never part of Student."""
    def __init__(self, teachers, name):
        super().__init__()
        if name not in CANDIDATES:
            raise ValueError('unknown ascent teacher')
        self.policy = teachers[name.removesuffix('_floor')]
        self.floor = name.endswith('_floor')
        self.eval()

    def forward(self, obs):
        return self.policy(native_teacher_obs(obs) if self.floor else obs)


def teacher_action(task, teachers, obs, selected):
    if task == 'flat':
        return teachers['omni'](obs)  # the complete P3 output, including the gait prior
    if selected:
        return selected(obs)
    n = len(obs['proprio']) // len(CANDIDATES)
    # Each P2 evaluates its direct and floor-adapted views in one call.
    obs = dict(obs)
    split = 2*n
    floor = native_teacher_obs({k: v[split:] for k, v in obs.items()})
    obs['heightmap'] = torch.cat((obs['heightmap'][:split], floor['heightmap']))
    actions = []
    for i, key in enumerate(CANDIDATES[:2]):
        group = {k: torch.cat((v[i*n:(i+1)*n], v[(i+2)*n:(i+3)*n])) for k, v in obs.items()}
        actions.append(teachers[key](group).chunk(2))
    return torch.cat([a[j] for j in range(2) for a in actions])


def grade_candidates(env, frames, lengths, reached):
    """Select on training rollouts only. Never use held-out evaluation for labels."""
    traces = torch.stack(frames).cpu().numpy()
    n = len(lengths) // len(CANDIDATES)
    scores = {}
    usable = torch.zeros_like(reached)
    for i, name in enumerate(CANDIDATES):
        ids = range(i*n, (i+1)*n)
        cases = [audit(env.route, traces[:int(lengths[j]), j]) for j in ids]
        for j, case in zip(ids, cases):
            usable[j] = _covered(env.route, dict(case, reached=bool(reached[j])))
        scores[name] = dict(count=n, reached=int(reached[i*n:(i+1)*n].sum()),
                            covered=int(usable[i*n:(i+1)*n].sum()),
                            strict=sum(c['passed'] for c in cases),
                            reasons=dict(Counter(k for c in cases for k in c['failures'])))
    best = max(CANDIDATES, key=lambda k: (scores[k]['strict'], scores[k]['covered']))
    return best, scores, usable


@torch.no_grad()
def collect(task, teachers, worlds, seed, device, *, student=None, selected=None,
            steps=None, smoke=False, speed=.25):
    """BC takes only successful first episodes. DAgger labels student states online.

    Downsample time with a stride coprime to the five-tick map refresh. The
    label always corresponds to the observation *before* the executed action.
    """
    if task not in ('flat', *ASCENTS) or worlds < 1:
        raise ValueError('expected a positive old-skill batch')
    flat = task == 'flat'
    bc = student is None
    if not bc and (not steps or (not flat and selected not in CANDIDATES)):
        raise ValueError('DAgger requires a horizon and a selected teacher')
    paired = bc and not flat
    n = worlds * (len(FLAT_SKILLS) if flat else len(CANDIDATES) if paired else 1)
    env = make_env(task, n, seed, device, evaluation=paired, speed=speed)
    try:
        obs = env.reset_pairs(copies=len(CANDIDATES)) if paired else env.reset()
        limit = env.flat_steps if flat else env.route.deadline
        horizon = limit if bc and not smoke else steps
        stride = 1 if smoke else 3 if flat else 7
        rows, frames = [], []
        chosen = AscentTeacher(teachers, selected) if not flat and selected else None
        lengths = torch.zeros(n, dtype=torch.long, device=device)
        success = torch.zeros(n, dtype=torch.bool, device=device)
        completed = failed = clipped = episodes = 0
        for t in range(horizon):
            target = teacher_action(task, teachers, obs, chosen)
            action = target if bc else student(*student_inputs(obs))
            outside = (target.abs() > 3).any(1)
            clipped += (outside & (lengths == 0)).sum() if bc else outside.sum()
            if t % stride == 0:
                rows.append(pack(obs, target).cpu())
            obs, _, done, info = env.step(action)
            if paired:
                frames.append(info['frame'].cpu())
            if flat:
                ids = info['ids']
                first = lengths[ids] == 0
                success[ids[first]] = info['success'][first]
                keep = first if bc else slice(None)
                completed += info['success'][keep].sum()
                failed += info['physical'][keep].sum()
            else:
                first = done & (lengths == 0)
                success[first] = info['reached'][first]
                keep = first if bc else slice(None)
                completed += info['reached'][keep].sum()
                failed += info['failed'][keep].sum()
            episodes += first.sum() if bc else done.sum()
            lengths[(lengths == 0) & done] = t + 1
            if bc and lengths.all():
                break
            if (t+1) % 250 == 0:
                print(f'collect task={task} step={t+1} first_done={int((lengths>0).sum())}/{n}',
                      flush=True)
        stats = dict(task=task, seed=seed, worlds=n, ticks=t+1,
                     episodes=int(episodes), completed=int(completed), physical=int(failed),
                     labels_outside_3=int(clipped), stride=stride)
        if bc and not smoke and not lengths.all():
            raise RuntimeError('incomplete first episodes')
        lengths, success = lengths.cpu(), success.cpu()
        if paired:
            if smoke:
                selected = CANDIDATES[0]
            else:
                selected, stats['candidates'], success = grade_candidates(env, frames, lengths, success)
            stats['teacher'] = selected
            stats['speed'] = speed
    finally:
        env.close()
    storage = torch.stack(rows)
    keep = torch.ones(storage.shape[:2], dtype=torch.bool)
    if bc and not smoke:
        keep &= success & (torch.arange(len(rows))[:, None] * stride < lengths)
    if paired:
        keep &= (torch.arange(n) // worlds == CANDIDATES.index(selected))
    names = FLAT_SKILLS if flat else (task,)
    bank = {name: storage[:, i::len(names)][keep[:, i::len(names)]]
            for i, name in enumerate(names)}
    stats['samples'] = {k: len(v) for k, v in bank.items()}
    return bank, stats


def sample_replay(demos, corrections, per_skill, generator):
    # Half the batch is flat. Each height receives one quarter. Rounding
    # is avoided by allocating two units per flat skill, seven per height.
    rows, counts = [], []
    for skill in SKILLS:
        size = per_skill * (7 if skill in ASCENTS else 2)
        correction = size // 2 if corrections else 0
        for source, take in ((demos, size-correction), (corrections, correction)):
            if take:
                pool = source[skill]
                if not len(pool):
                    raise ValueError(f'no usable labels for {skill}')
                ids = torch.randint(len(pool), (take,), generator=generator)
                rows.append(pool[ids])
        counts.append(size)
    return torch.cat(rows), counts


def fit(student, optimizer, demos, corrections, *, updates, per_skill, seed, log):
    """One Adam update across all nine skills. Teachers are never optimized."""
    device = next(student.parameters()).device
    rng = torch.Generator().manual_seed(seed)
    student.train()
    sums = torch.zeros(len(SKILLS), device=device)
    for step in range(1, updates+1):
        batch, counts = sample_replay(demos, corrections, per_skill, rng)
        inputs, target = unpack(batch.to(device))
        per_row = (student(*inputs) - target).square().mean(1)
        loss = per_row.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite distillation loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        sums += torch.stack([x.mean() for x in per_row.detach().split(counts)])
        if step == 1 or step % 50 == 0 or step == updates:
            log(dict(step=step, loss=float(loss.detach()), grad_norm=float(norm),
                     mean_mse=dict(zip(SKILLS, (sums/step).tolist()))))
    student.eval()
