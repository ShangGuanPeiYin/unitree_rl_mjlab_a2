"""Local observation distillation and on-policy PPO with bounded GPU batches."""
from collections import Counter
import torch
from .model import ACTOR_KEYS, CRITIC_KEYS
from .symmetry import mirror_actor, mirror_joints

MIRROR_WEIGHT = .05
FLAT_TEACHER_WEIGHT = .1
FLAT_SPEEDS = (.3, .6)
PPO_MAX_LR = 5e-5
ENTROPY_WEIGHT = .001
# Hip, thigh, calf. Leave the imported R1250 distribution intact, but prevent
# exploration growing indefinitely on already learned commands.
PPO_STD_LIMITS = (.15, .22, .13)


def teacher_error(mean, mirrored):
    target = (mean.detach() + mirror_joints(mirrored.detach())) * .5
    return (mean - target).square().mean(-1)


def teacher_mask(frame, ready, done):
    error = frame['v_body'][:, :2] - frame['command'][:, :2]
    return (ready & ~done & (error[:, 0].abs() <= .15) & (error[:, 1].abs() <= .10)
            & (frame['yaw_rate'].abs() <= .15))


def behavior_distribution(policy, obs):
    """Use the same state-dependent exploration in rollout and PPO ratios."""
    dist = policy.distribution(obs)
    stopped = (obs['proprio'][:, 6:9] == 0).all(-1, keepdim=True)
    return torch.distributions.Normal(dist.mean, dist.stddev * torch.where(stopped, .5, 1.))


def select(obs, ids, device, keys):
    return {k:obs[k][ids].to(device) for k in keys}


def advantages(rewards, values, done, bootstrap):
    result=torch.zeros_like(rewards)
    carry=torch.zeros_like(bootstrap)
    for t in range(len(rewards)-1,-1,-1):
        following=bootstrap if t==len(rewards)-1 else values[t+1]
        live=(~done[t]).float()
        delta=rewards[t]+.99*live*following-values[t]
        carry=delta+.99*.95*live*carry
        result[t]=carry
    return result, result+values


class Learner:
    def __init__(self, policy, seed=42, microbatch=256, teacher_weight=FLAT_TEACHER_WEIGHT):
        self.teacher_weight=teacher_weight
        self.policy=policy
        self.device=next(policy.parameters()).device
        self.microbatch=microbatch
        self.optimizer=torch.optim.Adam(policy.parameters(),lr=1e-4)
        self.std_limits=policy.std.new_tensor(PPO_STD_LIMITS * 4)
        self.rng=torch.Generator().manual_seed(seed)
        self.updates=0

    @torch.no_grad()
    def constrain_exploration(self):
        self.policy.constrain_std()
        self.policy.std.copy_(torch.minimum(self.policy.std, self.std_limits))

    @torch.no_grad()
    def collect(self, env, ledger, *, horizon=48, teacher=None, adaptation_round=0):
        if int(env.predictor.version)<1:
            raise RuntimeError('student sampling requires a trained FPM')
        version=int(env.predictor.version)
        n=env.num_envs
        adapting=teacher is not None
        keys=ACTOR_KEYS if adapting else CRITIC_KEYS
        store={}
        actions=[]; logs=[]; values=[]; rewards=[]; dones=[]
        totals = {}
        episodes = {}
        targets=[]; features=[]; teacher_masks=[]
        for step in range(horizon):
            obs=env.observe()
            if not adapting and getattr(env,'fpm_trace',None) is not None:
                env.fpm_trace.record(env,obs)
            for k in keys:
                if step==0:store[k]=torch.empty((horizon*n,*obs[k].shape[1:]),dtype=obs[k].dtype)
                store[k][step*n:(step+1)*n].copy_(obs[k])
            a=[]; lp=[]; val=[]; target=[]; feat=[]
            for ids in torch.arange(n).split(self.microbatch):
                local=select(obs,ids,self.device,keys)
                if adapting:
                    source=select(env.teacher_observe(),ids,self.device,('proprio','history','heightmap','route_error'))
                    target.append(teacher(source).cpu())
                    feat.append(teacher.actor.map_encoder(source['heightmap']).cpu())
                    a.append(target[-1].to(self.device) if adaptation_round <= 50 else self.policy(local))
                else:
                    distribution=behavior_distribution(self.policy,local)
                    sample=distribution.sample()
                    a.append(sample)
                    lp.append(distribution.log_prob(sample).sum(-1).cpu())
                    val.append(self.policy.evaluate(local).cpu())
            action=torch.cat(a)
            if not torch.isfinite(action).all():raise FloatingPointError('nonfinite action')
            uid=ledger.reserve(n,dict(kind='adaptation' if adapting else 'ppo',step=step))
            _, reward, done, info=env.step(action)
            ledger.commit(uid)
            if not adapting:
                frame = info['frame']
                cmd = frame['command'][:, 0]
                for record in info['episodes']:
                    if 'training_bucket' in record:
                        summary = episodes.setdefault(record['training_bucket'], Counter())
                        summary['completed'] += 1
                        summary['successes'] += int(record['success'])
                        summary['quality_sum'] += record['stage_quality']
                        summary.update(record['reasons'])
                weighted = info['reward_terms']['weighted']
                stats = {'reward_'+name:value.sum() for name,value in weighted.items()}
                ready = info['reward_terms']['flat_ready']
                mask = teacher_mask(frame, ready, done)
                teacher_masks.append(mask.cpu())
                for speed in FLAT_SPEEDS:
                    prefix = f'flat_{speed:.1f}_'
                    group = ready & (cmd == speed)
                    stats[prefix+'frames'] = group.sum()
                    stats[prefix+'teacher_frames'] = (group & mask).sum()
                    stats[prefix+'vx_error'] = ((frame['v_body'][:,0]-cmd)*group).sum()
                    for term in ('peak_skew','body_span','missing_lift','low_swing'):
                        stats[prefix+term] = (weighted[term]*group).sum()
                for name,mask in [('forward', cmd >= .05), ('backward', cmd <= -.05)]:
                    stats[name+'_distance_m'] = (frame['v_body'][:,0]*cmd.sign()*mask).sum()*.02
                    stats[name+'_requested_m'] = (cmd.abs()*mask).sum()*.02
                hold = torch.tensor([phase in ('STAND','HOLD') for phase in frame['phase']],device=cmd.device)
                stats.update(hold_steps=hold.sum(), hold_drift_m=info['hold_drift_m'].sum(),
                             stable_steps=(frame['stable'] & hold).sum(),
                             supported_steps=(frame['safe_support'].all(-1) & hold).sum())
                target = frame['target_gravel']
                standing = target & hold
                moving = target & torch.tensor([phase in ('WALK','RESTART')
                                                for phase in frame['phase']],device=cmd.device)
                raw = info['contact_diagnostics']['raw_upward'] > 5.
                stats.update(target_frames=target.sum(), target_hold_frames=standing.sum(),
                             target_hold_raw=(standing & raw.all(-1)).sum(),
                             target_hold_safe=(standing & frame['safe_support'].all(-1)).sum(),
                             target_motion_frames=moving.sum(),
                             target_motion_x=((frame['v_body'][:,0]-cmd).square()*moving).sum(),
                             target_motion_y=(frame['v_body'][:,1].square()*moving).sum())
                pitch = frame['pitch_deg'].abs()
                roll = frame['roll_deg'].abs()
                for name, mask in (('forward',cmd >= .05), ('backward',cmd <= -.05),
                                   ('stand',info['stand']), ('stop_hold',hold & ~info['stand']),
                                   ('late_hold',info['late_hold'])):
                    stats[name+'_frames'] = mask.sum()
                    stats[name+'_abs_pitch_deg'] = (pitch*mask).sum()
                    stats[name+'_abs_roll_deg'] = (roll*mask).sum()
                for name,value in stats.items():
                    totals[name] = totals.get(name,0) + value
            del info
            rewards.append(reward.cpu());dones.append(done.cpu())
            if adapting:
                targets.append(torch.cat(target));features.append(torch.cat(feat))
            else:
                actions.append(action.cpu());logs.append(torch.cat(lp));values.append(torch.cat(val))
        if version!=int(env.predictor.version):raise RuntimeError('FPM changed during rollout')
        batch=dict(obs=store,version=version,samples=n*horizon)
        if adapting:
            batch.update(target=torch.cat(targets),features=torch.cat(features))
        else:
            last=torch.cat([self.policy.evaluate(select(env.observe(),ids,self.device,keys)).cpu()
                            for ids in torch.arange(n).split(self.microbatch)])
            value=torch.stack(values)
            adv,returns=advantages(torch.stack(rewards),value,torch.stack(dones),last)
            batch.update(teacher_mask=torch.cat(teacher_masks),actions=torch.cat(actions),log_prob=torch.cat(logs),values=value.flatten(),
                         advantages=adv.flatten(),returns=returns.flatten())
        if totals:
            stats = {k:float(v) for k,v in totals.items()}
            metrics = {k:v/(horizon*n) for k,v in stats.items() if k.startswith('reward_')}
            for direction in ('forward','backward'):
                target = stats[direction+'_requested_m']
                metrics[direction+'_progress_ratio'] = stats[direction+'_distance_m']/target if target else None
            for key in ('hold_drift_m','stable_steps','supported_steps'):
                metrics['hold_mean_'+key] = stats[key]/stats['hold_steps'] if stats['hold_steps'] else None
            for name in ('forward','backward','stand','stop_hold','late_hold'):
                count = stats[name+'_frames']
                metrics[name+'_frames'] = int(count)
                for axis in ('pitch','roll'):
                    key = name+'_abs_'+axis+'_deg'
                    metrics[key] = stats[key]/count if count else None
            for speed in FLAT_SPEEDS:
                prefix = f'flat_{speed:.1f}_'
                count = stats[prefix+'frames']
                for key,value in stats.items():
                    if key.startswith(prefix):
                        metrics[key] = int(value) if key.endswith('frames') else (value/count if count else None)
            metrics['gravel_episodes'] = {k:dict(v) for k,v in episodes.items()}
            metrics['target_gravel_frame_fraction'] = stats['target_frames'] / (n*horizon)
            for key in ('target_hold_raw','target_hold_safe'):
                metrics[key] = stats[key]/stats['target_hold_frames'] if stats['target_hold_frames'] else None
            for key in ('target_motion_x','target_motion_y'):
                metrics[key+'_all_frames_rmse'] = ((stats[key]/stats['target_motion_frames'])**.5
                                        if stats['target_motion_frames'] else None)
            batch['rollout_metrics'] = metrics
        return batch

    def update(self,batch,predictor,adaptation_round=0):
        if int(predictor.version)!=batch['version']:
            raise ValueError('rollout FPM version mismatch')
        adapting=adaptation_round>0
        if adapting:self.policy.adaptation_parameters(adaptation_round)
        else:
            self.policy.enable_ppo()
            for group in self.optimizer.param_groups:
                group['lr']=min(group['lr'],PPO_MAX_LR)
        count=batch['samples']
        losses=[];kls=[];mirror_errors=[]
        teach = not adapting and self.teacher_weight > 0
        teacher_sum = torch.zeros((), device=self.device)
        teacher_count = 0
        grouped = torch.zeros(len(FLAT_SPEEDS), 2, device=self.device)
        for epoch in range(5):
            order=torch.randperm(count,generator=self.rng)
            for mini in order.tensor_split(4):
                self.optimizer.zero_grad(set_to_none=True)
                total_loss=0.; total_kl=0.
                if not adapting:
                    if teach:
                        selected = int(batch['teacher_mask'][mini].sum())
                        teacher_count += selected
                    adv_mean=batch['advantages'][mini].mean().to(self.device)
                    adv_std=batch['advantages'][mini].std(unbiased=False).clamp_min(1e-8).to(self.device)
                for ids in mini.split(self.microbatch):
                    obs=select(batch['obs'],ids,self.device,ACTOR_KEYS if adapting else CRITIC_KEYS)
                    if adapting:
                        action_loss=(self.policy(obs)-batch['target'][ids].to(self.device)).square().mean()
                        feature_loss=(self.policy.actor.features(obs)-batch['features'][ids].to(self.device)).square().mean()
                        loss=action_loss+.1*feature_loss
                    else:
                        dist=behavior_distribution(self.policy,obs)
                        log=dist.log_prob(batch['actions'][ids].to(self.device)).sum(-1)
                        log_ratio=log-batch['log_prob'][ids].to(self.device)
                        ratio=log_ratio.exp()
                        adv=batch['advantages'][ids].to(self.device)
                        adv=(adv-adv_mean)/adv_std
                        policy_loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
                        value=self.policy.evaluate(obs)
                        old=batch['values'][ids].to(self.device)
                        target=batch['returns'][ids].to(self.device)
                        clipped=old+(value-old).clamp(-.2,.2)
                        value_loss=torch.maximum((value-target).square(),(clipped-target).square()).mean()
                        loss=policy_loss+value_loss-ENTROPY_WEIGHT*dist.entropy().sum(-1).mean()
                        # Reflected actions were not sampled by the old policy.
                        # Apply symmetry to means only, outside the PPO ratio.
                        mirrored=self.policy(mirror_actor(obs))
                        symmetry=(mirrored-mirror_joints(dist.mean.detach())).square().mean()
                        loss=loss+MIRROR_WEIGHT*symmetry
                        if teach and selected:
                            mask = batch['teacher_mask'][ids].to(self.device)
                            errors = teacher_error(dist.mean, mirrored)*mask
                            error = errors.sum()
                            for i,speed in enumerate(FLAT_SPEEDS):
                                group = mask & (obs['proprio'][:,6] == speed)
                                grouped[i,0] += (errors.detach()*group).sum()
                                grouped[i,1] += group.sum()
                            # Backward below weights each slice by len(ids)/len(mini).
                            loss = loss + self.teacher_weight*error*len(mini)/(selected*len(ids))
                            teacher_sum += error.detach()
                        mirror_errors.append(symmetry.detach()*len(ids)/len(mini))
                        total_kl+=float(((ratio-1)-log_ratio).mean().detach())*len(ids)/len(mini)
                    if not torch.isfinite(loss):raise FloatingPointError('nonfinite learning loss')
                    (loss*len(ids)/len(mini)).backward()
                    total_loss+=float(loss.detach())*len(ids)/len(mini)
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(),1.,error_if_nonfinite=True)
                self.optimizer.step()
                if not adapting:
                    self.constrain_exploration()
                self.updates+=1
                losses.append(total_loss);kls.append(total_kl)
            if not adapting and sum(kls[-4:])/4 > .02:
                break
        if not adapting:
            kl=sum(kls)/len(kls)
            for group in self.optimizer.param_groups:
                if kl>.02:group['lr']=max(1e-5,group['lr']/1.5)
                elif 0<kl<.005:group['lr']=min(PPO_MAX_LR,group['lr']*1.5)
        group_mse = {f'flat_{speed:.1f}_teacher_mse':total/n if n else None
                     for speed,(total,n) in zip(FLAT_SPEEDS, grouped.tolist())}
        return dict(**group_mse,loss=sum(losses)/len(losses),kl=sum(kls)/len(kls),updates=self.updates,
                    flat_teacher_weight=self.teacher_weight,
                    flat_teacher_mse=float(teacher_sum)/teacher_count if teacher_count else None,
                    action_std_mean=float(self.policy.std.detach().mean()),
                    mirror_mse=float(torch.stack(mirror_errors).sum()/len(losses)) if mirror_errors else None,
                    learning_rate=self.optimizer.param_groups[0]['lr'])
