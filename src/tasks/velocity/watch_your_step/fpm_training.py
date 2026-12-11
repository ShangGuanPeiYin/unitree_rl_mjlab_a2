"""Episode-separated four-foot supervised fits from actual policy trajectories."""
import copy
import torch
from .perception import Predictor, future_labels

FIELDS = ('system_state','root_position','root_quaternion','feet','contact','episode')


class Trajectories:
    def __init__(self):
        self.rows = {k:[] for k in FIELDS}

    def append(self, obs):
        for k in FIELDS:
            self.rows[k].append(obs[k].detach().cpu().clone())

    def dataset(self):
        values = {k:torch.stack(v) for k,v in self.rows.items()}
        targets, mask = future_labels(values['contact'], values['root_position'],
                                      values['root_quaternion'], values['feet'], values['episode'])
        # Episode IDs are local to each world. Hash both world and episode.
        n = values['episode'].shape[1]
        worlds = torch.arange(n)[None].expand_as(values['episode'])
        split = ((values['episode'] * 1103515245 + worlds * 12345) % 100) < 20
        return dict(state=values['system_state'].flatten(0,1), target=targets.flatten(0,1),
                    mask=mask.flatten(0,1), validation=split.flatten())


def error_metrics(predictor, data, ids, device):
    errors=[]
    for part in ids.split(1024):
        with torch.no_grad():
            error=(predictor(data['state'][part].to(device)).cpu()-data['target'][part]).norm(dim=-1)
        errors.append(error[data['mask'][part]])
    values=torch.cat(errors)
    if not values.numel():
        raise ValueError('FPM validation has no observed future landings')
    return dict(mean_error_m=float(values.mean()), median_error_m=float(values.median()),
                p90_error_m=float(values.quantile(.9)), targets=len(values))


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
    for _ in range(epochs):
        order=train_ids[torch.randperm(len(train_ids),generator=rng)]
        for ids in order.split(1024):
            mask=data['mask'][ids].to(device)
            prediction=candidate(data['state'][ids].to(device))
            loss=torch.nn.functional.huber_loss(prediction[mask],data['target'][ids].to(device)[mask],delta=.01)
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
