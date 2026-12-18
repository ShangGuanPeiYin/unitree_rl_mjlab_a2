"""Episode-separated four-foot supervised fits from actual policy trajectories."""
from collections import deque
from .common.tasks import PHASES
import torch
from .perception import Predictor, future_labels

FIELDS = ('system_state','root_position','root_quaternion','feet','contact','episode')


class Trajectories:
    def __init__(self):
        self.rows = {k:[] for k in FIELDS}

    def append(self, obs):
        for k in FIELDS:
            self.rows[k].append(obs[k].detach().cpu().clone())

    def dataset(self, *, max_lead=None):
        values = {k:torch.stack(list(v)) for k,v in self.rows.items()}
        targets, mask = future_labels(values['contact'], values['root_position'],
                                      values['root_quaternion'], values['feet'], values['episode'],
                                      max_lead=max_lead)
        # Episode IDs are local to each world. Hash both world and episode.
        n = values['episode'].shape[1]
        worlds = torch.arange(n)[None].expand_as(values['episode'])
        split = ((values['episode'] * 1103515245 + worlds * 12345) % 100) < 20
        return dict(state=values['system_state'].flatten(0,1), target=targets.flatten(0,1),
                    mask=mask.flatten(0,1), validation=split.flatten())


class RolloutTrace(Trajectories):
    """Contiguous PPO trajectories from blocks of eight terrain lanes."""
    def __init__(self, n, seed, capacity=250*48):
        rng = torch.Generator().manual_seed(seed)
        blocks = torch.randperm(n//8, generator=rng)[:8]
        self.ids = ((blocks[:, None]*8 + torch.arange(8)).flatten().tolist()
                    if n > 64 else list(range(n)))
        self.rows = {k:deque(maxlen=capacity) for k in FIELDS}
        self.phases = deque(maxlen=capacity)
        self.terrain = deque(maxlen=capacity)

    def record(self, env, obs):
        for k in FIELDS:
            self.rows[k].append(obs[k][self.ids].detach().cpu())
        self.phases.append([PHASES.index(env.states[i].phase) for i in self.ids])
        terrain = [env.current_cases[i]['terrain'] for i in self.ids]
        self.terrain.append([2 if t.get('gravel') else
                             {'flat':0, 'rough':1}.get(t['kind'],3) for t in terrain])

    def dataset(self):
        data=super().dataset(max_lead=75)
        data['phase']=torch.tensor(list(self.phases)).flatten()
        data['terrain']=torch.tensor(list(self.terrain)).flatten()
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
    return result


def fit(data, current, *, seed, device, epochs=25):
    valid = data['mask'].any(-1)
    train_ids = (valid & ~data['validation']).nonzero().flatten()
    val_ids = (valid & data['validation']).nonzero().flatten()
    if len(train_ids)<2 or not len(val_ids):
        raise ValueError('FPM requires distinct training and validation episodes')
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
    accepted=old_metrics is None or new_metrics['mean_error_m']<=1.1*old_metrics['mean_error_m']
    if accepted:
        candidate.version.copy_(current.version+1)
        current.load_state_dict(candidate.state_dict())
    return dict(accepted=accepted,version=int(current.version),candidate=new_metrics,previous=old_metrics,
                training_rows=len(train_ids),validation_rows=len(val_ids),epochs=epochs)
