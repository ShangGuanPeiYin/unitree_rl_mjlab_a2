"""Frozen ETH plus a bounded, separately trained transition residual."""
from pathlib import Path
import torch
from torch import nn
from .teachers import BlindTeacher, teacher_identity
from .checkpoint import sha256
from .identity import code_fingerprint

PROTOCOL = 'a2-v10-stairs-setup-blind-v1'
SOURCES = ('stairs', 'setup', 'blind')
CONFIG = dict(actor=[273, 256, 128, 12], critic=[309, 256, 128, 1],
              lr=3e-5, gamma=.99, gae_lambda=.95, clip=.2, epochs=5,
              minibatches=4, microbatch=256, initial_std=.05, std_bounds=[.02, .15],
              max_steps=50, ready_frames=5, tail_steps=100, residual_penalty=.01,
              cumulative_seconds=7200, acceptance_every_updates=5,
              training_seed=810042)


def network(sizes):
    layers=[]
    for i,(a,b) in enumerate(zip(sizes,sizes[1:])):
        layers.append(nn.Linear(a,b))
        if i<len(sizes)-2:layers.append(nn.ELU())
    return nn.Sequential(*layers)


class SetupPolicy(nn.Module):
    def __init__(self, blind=None):
        super().__init__()
        self.blind=blind if blind is not None else BlindTeacher()
        self.blind.eval().requires_grad_(False)
        self.actor=network(CONFIG['actor']);self.critic=network(CONFIG['critic'])
        nn.init.zeros_(self.actor[-1].weight);nn.init.zeros_(self.actor[-1].bias)
        self.log_std=nn.Parameter(torch.full((12,),float(torch.tensor(.05).log())))

    @staticmethod
    def features(obs, remaining=None):
        actor=torch.cat((obs['proprio'],obs['history'].flatten(1),obs['route_error']),-1)
        if remaining is None:return actor
        return torch.cat((actor,obs['privileged'],remaining.reshape(-1,1)),-1)

    def distribution(self, features):
        return torch.distributions.Normal(self.actor(features[:,:273]),self.log_std.exp().clamp(.02,.15))

    def forward(self,obs):
        return self.blind(obs)+torch.tanh(self.actor(self.features(obs)))

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


def identity(num_envs,physical_sha256):
    return dict(protocol=PROTOCOL,configuration=CONFIG,teachers=teacher_identity(),
                code_sha256=code_fingerprint(),num_envs=num_envs,physical_sha256=physical_sha256)


def load_policy(path,device='cpu',certificate=None):
    state=torch.load(path,map_location='cpu',weights_only=False)
    saved=state['identity']
    if saved!=identity(saved['num_envs'],saved['physical_sha256']):
        raise ValueError('setup checkpoint identity changed; no automatic retraining or teacher reevaluation')
    if certificate is not None:validate_certificate(certificate,checkpoint=path)
    policy=SetupPolicy().to(device);policy.load_state_dict(state['model'],strict=True)
    return policy.eval(),state


def validate_certificate(path,checkpoint=None,*,grading_migration=None):
    import json
    row=json.loads(Path(path).read_text())
    if row.get('protocol')!=PROTOCOL or row.get('passed') is not True:
        raise ValueError('setup certificate required')
    ref=row['checkpoint'];cp=Path(ref['path'])
    if checkpoint is not None and cp.resolve()!=Path(checkpoint).resolve():raise ValueError('setup certificate checkpoint mismatch')
    if sha256(cp)!=ref['sha256']:raise ValueError('setup checkpoint changed')
    expected=identity(row['identity']['num_envs'],row['identity']['physical_sha256'])
    if grading_migration is not None:
        from .grading_migration import validate_ref
        migration = validate_ref(grading_migration)
        # The archived P0 controller binds the accepted certificate by path and digest.
        prior_ref = migration['prior_controller']
        if sha256(prior_ref['path']) != prior_ref['sha256']:
            raise ValueError('archived grading migration controller changed')
        prior = json.loads(Path(prior_ref['path']).read_text())
        reference = prior['setup_certificate']
        if Path(path).resolve() != Path(reference['path']).resolve() or sha256(path) != reference['sha256']:
            raise ValueError('grading migration requires the original accepted setup certificate')
        expected = dict(expected, code_sha256=migration['from_code_sha256'])
    if row['identity']!=expected:raise ValueError('setup certificate source identity changed')
    from .evaluation import grade_absolute_group
    from . import cases
    for name in ('A','B'):
        ref=row['suites'][name];p=Path(ref['path'])
        if sha256(p)!=ref['sha256']:raise ValueError('setup acceptance evidence changed')
        report=json.loads(p.read_text())
        manifest=[c for c in cases.suite('D3',name,20) if c['task']=='S_ROUTE']
        expected_groups={c['group_id'] for c in manifest}
        if (report.get('passed') is not True or report.get('model_sha256')!=row['checkpoint']['sha256']
            or report.get('identity')!=expected or report.get('suite_sha256')!=cases.digest(manifest)
            or set(report.get('groups',{}))!=expected_groups or len(expected_groups)!=81):
            raise ValueError('incomplete setup acceptance evidence')
        for group in expected_groups:
            results=report['groups'][group]
            ids={c['case_sha256'] for c in manifest if c['group_id']==group}
            if {r['case_sha256'] for r in results}!=ids or not grade_absolute_group(results,final=False)['passed']:
                raise ValueError('setup group did not pass')
    return row
