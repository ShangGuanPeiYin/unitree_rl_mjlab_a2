"""Episode-separated four-foot supervised fits from actual policy trajectories."""
from collections import deque
import random

import torch

from .common.cases import training_seed_pool
from .common.tasks import PHASES
from .curriculum import GRAVEL_LEVEL
from .perception import Predictor, future_labels

FIELDS = ('system_state','root_position','root_quaternion','feet','contact','episode')


def confirmed_landings(contact, episode, touchdown=None):
    """Reject chatter and truncated swings. Label the first loaded frame.

    At 50 Hz require two frames airborne and two loaded in one episode.
    For simulator traces also require the 200 Hz upward-load detector to
    have fired. A first contact on the last substep confirms one tick later.
    """
    landed = torch.zeros_like(contact)
    same = episode[1:] == episode[:-1]
    consecutive = same[:-2] & same[1:-1] & same[2:]
    landed[2:-1] = (~contact[:-3] & ~contact[1:-2] & contact[2:-1] & contact[3:]
                    & consecutive[..., None])
    if touchdown is not None:
        landed[2:-1] &= touchdown[2:-1] | touchdown[3:]
    return landed


class Trajectories:
    def __init__(self):
        self.rows = {k:[] for k in FIELDS}
        self.touchdowns = []

    def append(self, obs):
        for k in FIELDS:
            self.rows[k].append(obs[k].detach().cpu().clone())
        if 'touchdown' in obs:
            self.touchdowns.append(obs['touchdown'].detach().cpu().clone())

    def dataset(self, *, max_lead=None):
        values = {k:torch.stack(list(v)) for k,v in self.rows.items()}
        events = torch.stack(list(self.touchdowns)) if self.touchdowns else None
        landings = confirmed_landings(values['contact'], values['episode'], events)
        targets, mask = future_labels(values['contact'], values['root_position'],
                                      values['root_quaternion'], values['feet'], values['episode'],
                                      max_lead=max_lead, landings=landings)
        # Episode IDs are local to each world. Hash both world and episode.
        n = values['episode'].shape[1]
        worlds = torch.arange(n)[None].expand_as(values['episode'])
        split = ((values['episode'] * 1103515245 + worlds * 12345) % 100) < 20
        return dict(state=values['system_state'].flatten(0,1), target=targets.flatten(0,1),
                    mask=mask.flatten(0,1), validation=split.flatten())


class RolloutTrace(Trajectories):
    """One complete eight-lane block from each of the eight curriculum slots."""
    def __init__(self, n, seed, capacity=250*48):
        rng = torch.Generator().manual_seed(seed)
        self.seed = seed
        self.lesson = None
        self.ids = []
        if n <= 64:
            self.ids = list(range(n))
        else:
            for slot in range(8):
                choices = list(range(slot, n // 8, 8))
                block = choices[torch.randint(len(choices), (), generator=rng).item()]
                self.ids.extend(range(8*block, 8*block+8))
        self.rows = {k:deque(maxlen=capacity) for k in FIELDS}
        self.touchdowns = deque(maxlen=capacity)
        self.phases = deque(maxlen=capacity)
        self.terrain = deque(maxlen=capacity)
        self.seeds = deque(maxlen=capacity)
        self._seed_metadata = {}

    def _terrain_seed(self, terrain):
        # Flat and box stairs have no random field. Keep their episode split.
        if terrain['kind'] not in ('rough', 'chain') or 'terrain_seed' not in terrain:
            return -1
        seed = terrain['terrain_seed']
        if seed not in self._seed_metadata:
            target = bool(terrain.get('gravel') and terrain.get('gravel_density', .28) >= .28)
            for i, key in enumerate(training_seed_pool(terrain)):
                # Hold out the same quarter of each geometry pool at every refit.
                self._seed_metadata[key] = (i % 4 == 0, target)
            if seed not in self._seed_metadata:
                raise ValueError('FPM trace contains terrain outside the training pool')
        return seed

    def _route_ids(self, env):
        # After gravel, even lanes train the route and odd lanes review the
        # cumulative course. Stratify once at trace start to retain continuity.
        rng = random.Random(self.seed)
        review = {}
        for i in range(1, env.num_envs, 2):
            t = env.current_cases[i]['terrain']
            kind = 'gravel' if t.get('gravel') else t['kind']
            review.setdefault(kind, []).append(i)
        ids = rng.sample(range(0, env.num_envs, 2), 32)
        for lanes in review.values():
            rng.shuffle(lanes)
        while len(ids) < 64:
            for lanes in review.values():
                if lanes and len(ids) < 64:
                    ids.append(lanes.pop())
        return ids

    def record(self, env, obs):
        if not self.phases:
            self.lesson = getattr(env, 'lesson', None)
            if self.lesson is not None and self.lesson > GRAVEL_LEVEL and env.num_envs > 64:
                self.ids = self._route_ids(env)
        for k in FIELDS:
            self.rows[k].append(obs[k][self.ids].detach().cpu())
        if 'touchdown' in obs:
            self.touchdowns.append(obs['touchdown'][self.ids].detach().cpu())
        self.phases.append([PHASES.index(env.states[i].phase) for i in self.ids])
        terrain = [env.current_cases[i]['terrain'] for i in self.ids]
        self.seeds.append([self._terrain_seed(t) for t in terrain])
        self.terrain.append([2 if t.get('gravel') else
                             {'flat':0, 'rough':1}.get(t['kind'],3) for t in terrain])

    def dataset(self):
        data=super().dataset(max_lead=75)
        data['lesson'] = self.lesson
        data['phase']=torch.tensor(list(self.phases)).flatten()
        data['terrain']=torch.tensor(list(self.terrain)).flatten()
        seeds = data['terrain_seed'] = torch.tensor(list(self.seeds)).flatten()
        heldout = [k for k, (held, _) in self._seed_metadata.items() if held]
        target = [k for k, (_, hard) in self._seed_metadata.items() if hard]
        data['validation'] = torch.where(seeds >= 0, torch.isin(seeds, seeds.new_tensor(heldout)),
                                         data['validation'])
        data['target_gravel'] = torch.isin(seeds, seeds.new_tensor(target))
        return data


def error_metrics(predictor, data, ids, device):
    errors=[]
    for part in ids.split(1024):
        with torch.no_grad():
            error=(predictor(data['state'][part].to(device)).cpu()-data['target'][part]).norm(dim=-1)
        errors.append(error)
    errors=torch.cat(errors)
    mask=data['mask'][ids]
    values=errors[mask]
    if not values.numel():
        raise ValueError('FPM validation has no observed future landings')
    def summary(x):
        return dict(mean_error_m=float(x.mean()), median_error_m=float(x.median()),
                    p90_error_m=float(x.quantile(.9)), targets=len(x))
    result=summary(values)
    if 'phase' in data:
        for key,names in [('phase',PHASES),('terrain',('flat','rough','gravel','route'))]:
            groups=data[key][ids]
            result[key]={name:summary(errors[mask & (groups==i)[:,None]])
                         for i,name in enumerate(names) if (groups==i).any()}
        result['feet']={name:summary(errors[mask[:,i],i]) for i,name in enumerate(
            ('FL','FR','RL','RR')) if mask[:,i].any()}
        # Bucket the continuous braking ramp in 0.05 m/s increments.
        speed=(data['state'][ids,9]*20).round().long()
        result['speed']={str(int(s)/20):summary(errors[mask & (speed==s)[:,None]])
                         for s in speed.unique()}
        if 'target_gravel' in data:
            target = data['target_gravel'][ids]
            seeds = data['terrain_seed'][ids]
            result['target_gravel'] = {}
            slices = {'all':target}
            for v in (-.5, -.3, -.15, .3, .6):
                slices[str(v)] = target & (speed == round(v*20))
            for name in ('HOLD', 'RESTART', 'WALK'):
                slices[name] = target & (data['phase'][ids] == PHASES.index(name))
            for name, rows in slices.items():
                if rows.any():
                    result['target_gravel'][name] = dict(
                        summary(errors[mask & rows[:, None]]), seeds=int(seeds[rows].unique().numel()))
    return result


def rejection_reasons(new, old):
    """Do not trade away a high-error tail for a lower pooled mean."""
    reasons = []
    if new['mean_error_m'] > old['mean_error_m']:
        reasons.append('mean')
    if new['p90_error_m'] > old['p90_error_m'] + .002:
        reasons.append('p90')
    for group in ('terrain', 'feet', 'speed', 'phase', 'target_gravel'):
        for name, stats in new.get(group, {}).items():
            if group == 'speed' and name not in ('-0.5', '-0.3', '0.6'):
                continue
            previous = old[group][name]['p90_error_m']
            if stats['targets'] >= 128 and stats['p90_error_m'] > previous + max(.005, .05*previous):
                reasons.append(f'{group}/{name}')
    return reasons


def fit(data, current, *, seed, device, epochs=25):
    valid = data['mask'].any(-1)
    train_ids = (valid & ~data['validation']).nonzero().flatten()
    val_ids = (valid & data['validation']).nonzero().flatten()
    missing = []
    if len(train_ids)<2 or not len(val_ids):
        missing.append('split')
    # Sparse gravel review during stair lessons must not permanently block
    # refits. Measured regressions still count in every lesson.
    if int(current.version) and data.get('lesson') == GRAVEL_LEVEL:
        target = data['target_gravel'][val_ids]
        seeds = data['terrain_seed'][val_ids]
        speed = data['state'][val_ids, 9]
        for v in (-.5, -.3, .6):
            rows = target & torch.isclose(speed, speed.new_tensor(v))
            if (seeds[rows].unique().numel() < 2 or data['mask'][val_ids[rows]].sum() < 128
                    or not (data['target_gravel'][train_ids]
                            & torch.isclose(data['state'][train_ids, 9], speed.new_tensor(v))).any()):
                missing.append(f'target_gravel/{v}/coverage')
    if missing:
        if not int(current.version):
            raise ValueError('FPM requires distinct training and validation episodes')
        return dict(accepted=False, version=int(current.version), rejected=missing,
                    training_rows=len(train_ids), validation_rows=len(val_ids), epochs=0)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        candidate=Predictor().to(device)
    state=data['state'][train_ids].double()
    candidate.input_mean.copy_(state.mean(0).float())
    candidate.input_std.copy_(state.std(0,unbiased=False).clamp_min(.001).float())
    optimizer=torch.optim.Adam(candidate.parameters(),lr=.005)
    rng=torch.Generator().manual_seed(seed)
    weights=None
    if 'phase' in data:
        phase=data['phase']
        counts=torch.bincount(phase[train_ids],minlength=len(PHASES))
        weights=(counts.max()/counts.clamp_min(1)).sqrt().clamp_max(3.)[phase]
    for _ in range(epochs):
        order=train_ids[torch.randperm(len(train_ids),generator=rng)]
        for ids in order.split(1024):
            mask=data['mask'][ids].to(device)
            prediction=candidate(data['state'][ids].to(device))
            error=torch.nn.functional.huber_loss(prediction,data['target'][ids].to(device),
                                                 delta=.01,reduction='none').mean(-1)
            weight=mask.float()
            if weights is not None:
                weight=weight*weights[ids,None].to(device)
            loss=(error*weight).sum()/weight.sum()
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite FPM loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(candidate.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
    candidate.eval().requires_grad_(False)
    new_metrics=error_metrics(candidate,data,val_ids,device)
    old_metrics=error_metrics(current,data,val_ids,device) if int(current.version) else None
    rejected = rejection_reasons(new_metrics, old_metrics) if old_metrics else []
    accepted = not rejected
    if accepted:
        candidate.version.copy_(current.version+1)
        current.load_state_dict(candidate.state_dict())
    return dict(accepted=accepted,rejected=rejected,version=int(current.version),candidate=new_metrics,previous=old_metrics,
                training_rows=len(train_ids),validation_rows=len(val_ids),epochs=epochs)
