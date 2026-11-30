"""Independent supervised fits and same-holdout publication measurements."""
from __future__ import annotations

import torch

from .fpm import FootPredictor, TASKS, masked_loss


def fit_predictor(dataset, train_ids, *, seed, device='cpu', epochs=25, batch_size=1024):
    if len(train_ids)<2:
        raise ValueError('at least two real training starts are required')
    generator=torch.Generator().manual_seed(int(seed))
    with torch.random.fork_rng(devices=[]):
        # Initialization is CPU-only. torch.manual_seed also reseeds every
        # CUDA generator, whose state this CPU-only fork does not restore.
        torch.random.default_generator.manual_seed(int(seed))
        model=FootPredictor()
    # FP64 streaming moments: never concatenate all 500k expanded histories.
    count=0;mean=torch.zeros(225,dtype=torch.float64);m2=torch.zeros_like(mean)
    for part in train_ids.split(batch_size):
        history,_,_=dataset.batch(part)
        x=history.reshape(-1,225).double()
        bm=x.mean(0);delta=bm-mean;total=count+len(x)
        m2 += ((x-bm).square()).sum(0)+delta.square()*(count*len(x)/total)
        mean += delta*(len(x)/total);count=total
    std=(m2/count).sqrt().clamp_min(.001)
    for frame in range(5):
        mean[frame*45+6:frame*45+9]=0.
        std[frame*45+6:frame*45+9]=torch.tensor([1.,.5,1.])
    model.input_mean.copy_(mean);model.input_std.copy_(std)
    model=model.to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.005)
    final_loss=0.;updates=0
    for _ in range(epochs):
        order=train_ids[torch.randperm(len(train_ids),generator=generator)]
        total_loss=0.
        for part in order.split(batch_size):
            history,target,task=dataset.batch(part,device)
            loss=masked_loss(model(history),target,task)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite FPM supervised loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError('nonfinite FPM gradient')
            optimizer.step();updates+=1
            total_loss += float(loss.detach())*len(part)
        final_loss=total_loss/len(train_ids)
    return model.eval().requires_grad_(False),dict(train_samples=len(train_ids),epochs=epochs,
        optimizer_updates=updates,train_loss=final_loss,seed=int(seed),normalizer_samples=count)


def heuristic_prediction(dataset, ids):
    source=dataset.ids[ids];t,n=source[:,0],source[:,1]
    foot=dataset.data['support_xy'][t,n]
    command=dataset.data['proprio'][t,n,6:9]
    tangent=torch.stack((-foot[...,1],foot[...,0]),-1)
    xy=foot+.25*(command[:,None,:2]+command[:,None,2:3]*tangent)
    score=((command[:,:2].norm(dim=-1)>.05)|(command[:,2].abs()>.1)).float()
    return xy,score[:,None].expand(-1,4)


@torch.no_grad()
def predictor_metrics(dataset, ids, predictor=None, *, device='cpu', batch_size=1024):
    records={}
    for part in ids.split(batch_size):
        history,target,tasks=dataset.batch(part,device if predictor is not None else 'cpu')
        if predictor is None:
            xy,score=heuristic_prediction(dataset,part)
        else:
            xy,score=predictor.predict(history)
        xy,score=xy.cpu(),score.cpu()
        target={k:v.cpu() for k,v in target.items()};tasks=tasks.cpu()
        for task,name in enumerate(TASKS):
            selected=tasks==task
            for foot in range(4):
                key=f'{name}/{foot}'
                row=records.setdefault(key,dict(positive=0,window=0,in_fov=0,
                    in_fov_positive=0,covered=0,recalled=0,brier_sum=0.,errors=[]))
                pos=selected&target['xy_mask'][:,foot]
                valid=selected&target['event_mask'][:,foot]
                row['window']+=int(valid.sum());row['positive']+=int(pos.sum())
                row['brier_sum']+=float((score[valid,foot]-target['event'][valid,foot]).square().sum())
                row['recalled']+=int((score[pos,foot]>=.5).sum())
                pred=xy[pos,foot];truth=target['xy'][pos,foot]
                inside=(pred[:,0]>=-1.2)&(pred[:,0]<=1.2)&(pred[:,1]>=-.75)&(pred[:,1]<=.75)
                truth_inside=(truth[:,0]>=-1.2)&(truth[:,0]<=1.2)&(truth[:,1]>=-.75)&(truth[:,1]<=.75)
                row['in_fov']+=int(inside.sum());row['in_fov_positive']+=int(truth_inside.sum())
                # Cell-centre convention, no edge replication. Coverage never
                # selects on predicted event score or published-map dropout.
                origin=torch.tensor([-1.2,-.75])
                pi=torch.round((pred-origin)/.05-.5)
                ti=torch.round((truth-origin)/.05-.5)
                cover=((pi-ti).abs().amax(-1)<=3)&truth_inside&inside
                row['covered']+=int(cover.sum())
                row['errors'].append((pred-truth).norm(dim=-1))
    for row in records.values():
        errors=torch.cat(row.pop('errors')) if row['errors'] else torch.empty(0)
        row.update(in_fov_xy_rate=row['in_fov']/row['positive'] if row['positive'] else None,
            coverage=row['covered']/row['in_fov_positive'] if row['in_fov_positive'] else None,
            recall=row['recalled']/row['positive'] if row['positive'] else None,
            brier=row['brier_sum']/row['window'] if row['window'] else None,
            error_p50=float(errors.quantile(.5)) if len(errors) else None,
            error_p95=float(errors.quantile(.95)) if len(errors) else None)
    return records


def publication_gate(candidate,current,reference,heuristic,active_tasks):
    failures=[]
    for task in active_tasks:
        task='STOP' if task=='STAND' else task
        for foot in range(4):
            key=f'{task}/{foot}';row=candidate.get(key,{})
            comparators=[x.get(key,{}) for x in (current,reference,heuristic)]
            if row.get('brier') is None or any(x.get('brier') is None for x in comparators[:2]):
                failures.append(key+'/missing_brier');continue
            if row['brier']>min(x['brier'] for x in comparators[:2])+.02:
                failures.append(key+'/brier')
            if task=='STOP':
                continue
            if row.get('in_fov_xy_rate') is None or row['in_fov_xy_rate']<.99:
                failures.append(key+'/in_fov')
            floors=[.90]
            if all(x.get('coverage') is not None for x in comparators):
                floors += [max(comparators[1]['coverage'],comparators[2]['coverage'])-.02,
                           comparators[0]['coverage']-.02]
            else:
                failures.append(key+'/missing_coverage')
            if row.get('coverage') is None or row['coverage']<max(floors):
                failures.append(key+'/coverage')
            if row.get('recall') is None or row['recall']<.95:
                failures.append(key+'/recall')
    return dict(passed=not failures,failures=failures,metrics=candidate,
        in_fov_definition='predicted_xy_on_positive_targets_geometric_rectangle',
        coverage_definition='all_target_in_fov_positives_independent_of_score_and_dropout',
        published_valid_availability=None,layer_height_consistency=None)
