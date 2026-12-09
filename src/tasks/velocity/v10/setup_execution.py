"""Explicit transition authorization, immutable teacher reuse and main integration."""
import json
from pathlib import Path
import sys
from . import cases,spec
from .checkpoint import atomic_json,sha256,BudgetLedger
from .identity import code_fingerprint
from .teachers import teacher_identity
from .dynamic_execution import DynamicOrchestrator,build_execution_profile,validate_execution_profile,fresh_sources
from .orchestration import StopTraining,read_json
from .setup_policy import PROTOCOL,CONFIG,validate_certificate

AUTHORIZATION=spec.ROOT/'doc/sds/reviews/v10_setup_user_override_20261130.md'
HISTORICAL_SOURCE='339d552679a0846fdee2dd77e5331e406aa6c9c5481888438558f4e39a6fe1f6'


def bound(path):return dict(path=str(Path(path).resolve()),sha256=sha256(path))


def checked(ref):
    path=Path(ref['path'])
    if not path.is_absolute() or sha256(path)!=ref['sha256']:raise ValueError('transition evidence changed')
    return path


def build_evidence(archive,physical):
    """Reuse only actual immutable, same-teacher/same-case physical evidence.

    Old resource conclusions are deliberately not promoted to new GPU admission.
    D3 S_ROUTE windows predate setup and are incompatible; retain as history only.
    """
    refs=[]
    for path in sorted(Path(archive).glob('dynamic_N*/evaluation/teacher_admission_*/result_unadmitted.json')):
        row=read_json(path)
        if (row.get('code_sha256')!=HISTORICAL_SOURCE or row.get('sds_sha256')!=spec.SDS_SHA256
            or row.get('physical_sha256')!=physical or row.get('model_sha256')!=cases.digest(teacher_identity())):
            raise ValueError('historical teacher source identity is incompatible')
        manifest=cases.suite(row['course'],row['suite'],20)
        if row['suite_sha256']!=cases.digest(manifest):raise ValueError('historical case manifest changed')
        compatible={}
        for group,results in row['groups'].items():
            expected=[c for c in manifest if c['group_id']==group]
            if len(expected)!=20 or len(results)!=20 or {r['case_sha256'] for r in results}!={c['case_sha256'] for c in expected}:
                raise ValueError('historical teacher group incomplete or mismatched')
            if expected[0]['task']=='S_ROUTE' and row['course'] in ('D3','PPO'):continue
            compatible[group]=[c['case_sha256'] for c in expected]
        refs.append(dict(**bound(path),course=row['course'],suite=row['suite'],compatible_groups=compatible,
                         resource_status='historical_only',source_complete=bool(row.get('complete'))))
    return dict(protocol=PROTOCOL,teachers=teacher_identity(),physical_sha256=physical,reports=refs,
                missing_reference='absolute_gates_only; no original teacher sampling',historical_source=HISTORICAL_SOURCE)


def validate_extension(document):
    ext=document.get('transition')
    if not ext or ext.get('protocol')!=PROTOCOL or ext.get('original_teacher_sampling')!='disabled':
        raise ValueError('explicit transition protocol and reuse-only authorization required')
    if checked(ext['authorization'])!=AUTHORIZATION.resolve():raise ValueError('transition authorization mismatch')
    evidence=read_json(checked(ext['evidence']))
    if (evidence.get('protocol')!=PROTOCOL or evidence.get('teachers')!=teacher_identity()
        or evidence.get('physical_sha256')!=document['physical_sha256']):raise ValueError('teacher reuse evidence identity mismatch')
    for ref in evidence['reports']:checked(ref)
    migration = ext.get('grading_migration')
    if migration:
        from .grading_migration import validate_ref
        receipt = validate_ref(migration)
        historical = read_json(receipt['original_profile']['path'])
        expected = dict(historical, code_sha256=receipt['to_code_sha256'],
                        transition=dict(historical['transition'], grading_migration=migration))
        if document != expected:
            raise ValueError('grading migration changed unrelated execution settings')
    if ext.get('resource_source_bridge'):
        from .resource_migration import validate_bridge
        validate_bridge(checked(ext['resource_source_bridge']), grading_migration=migration)
    certificate=Path(ext['certificate'])
    if certificate.exists():
        receipt=validate_certificate(certificate, grading_migration=migration)
        if (receipt['identity']['num_envs']!=document['num_envs']
            or receipt['identity']['physical_sha256']!=document['physical_sha256']):
            raise ValueError('setup certificate execution profile differs')
    return evidence


def prepare_profile(root,n,*,check_only=False):
    from .teacher_reevaluation import plan_reevaluation
    root=Path(root).resolve();profile=root/f'execution_profile_N{n}.json'
    for other in root.glob('execution_profile_N*.json'):
        row=read_json(other)
        if row.get('transition') and row.get('num_envs')!=n:
            raise StopTraining('setup_N_change_requires_explicit_migration; time and costs cannot reset')
    if profile.exists() and read_json(profile).get('transition'):
        if read_json(profile)['code_sha256']!=code_fingerprint():
            from .grading_migration import OLD_SOURCE, prepare
            if n == 8096 and read_json(profile)['code_sha256'] == OLD_SOURCE:
                return prepare(root, check_only=check_only)
            from .resource_migration import migrate
            migration=migrate(root,n,check_only=check_only)
            if check_only:return migration
        result=validate_execution_profile(profile,num_envs=n);validate_extension(result['document']);return result
    plan=plan_reevaluation(root,profile,n)
    sources,physical=fresh_sources()
    if (root/f'dynamic_N{n}').exists():build_evidence(root,physical)
    if check_only:return dict(migration_required=True,num_envs=n,teacher_sampling='disabled',plan=plan,physical_sha256=physical)
    # Caller holds the same parent/controller + GPU leases as the old launcher.
    archive=root/'transition_migrations'/f'{PROTOCOL}_N{n}';pending=archive/'migration.json'
    archive.mkdir(parents=True,exist_ok=True)
    if pending.exists():record=read_json(pending)
    else:
        record=dict(protocol=PROTOCOL,num_envs=n,entries=plan['entries'],costs=plan['historical_evaluation_charged'],refund=0)
        atomic_json(pending,record)
    if record['protocol']!=PROTOCOL or record['num_envs']!=n:raise ValueError('transition migration identity mismatch')
    for name in record['entries']:
        if name not in (profile.name,f'dynamic_N{n}'):raise ValueError('invalid migration entry')
        source=root/name;target=archive/name
        if target.exists():
            if source.exists():raise ValueError('ambiguous transition migration')
        else:source.rename(target)
    evidence=archive/'teacher_evidence.json'
    if not evidence.exists():atomic_json(evidence,build_evidence(archive,physical))
    learning=root/'learning_costs.jsonl';learning.touch(exist_ok=True)
    document=build_execution_profile(profile,num_envs=n,learning_ledger_path=learning,
        evaluation_ledger_path=root/'evaluation_costs.jsonl',fresh=True,write=False)
    document['resource_status']='monitoring_only'
    document['transition']=dict(protocol=PROTOCOL,authorization=bound(AUTHORIZATION),evidence=bound(evidence),resource_enforcement='observe_only',
        original_teacher_sampling='disabled',certificate=str(root/f'dynamic_N{n}'/'setup'/'certificate.json'))
    atomic_json(profile,document)
    return validate_execution_profile(profile,num_envs=n)


def reused_reference(profile,course,suite):
    evidence=validate_extension(profile['document']);groups={}
    for ref in evidence['reports']:
        if (ref['course'],ref['suite'])!=(course,suite):continue
        report=read_json(checked(ref))
        for group,ids in ref['compatible_groups'].items():
            rows=report['groups'][group]
            if {r['case_sha256'] for r in rows}!=set(ids):raise ValueError('reused teacher case mismatch')
            groups[group]=rows
    replicas=100 if suite.endswith('FINAL') else 20
    return dict(reuse_only=True,protocol=PROTOCOL,sds_sha256=spec.SDS_SHA256,
        suite_sha256=cases.digest(cases.suite(course,suite,replicas)),physical_sha256=evidence['physical_sha256'],
        groups=groups,model_sha256=cases.digest(teacher_identity()),physical_samples_executed=0,
        missing_reference_policy='absolute_gates_only',evidence=profile['document']['transition']['evidence'])


class SetupOrchestrator(DynamicOrchestrator):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.state['resource_status']='monitoring_only'

    def teacher_admission(self):
        evidence=validate_extension(self.profile['document'])
        extension = self.profile['document']['transition']
        certificate = extension['certificate']
        row = validate_certificate(certificate, grading_migration=extension.get('grading_migration'))
        if self.state.get('setup_certificate') and self.state['setup_certificate']!=bound(certificate):
            raise StopTraining('accepted setup changed on resume')
        # Explicit new authorization. Never set the old six-suite admission bit.
        self.state.update(teacher_admitted=False,teacher_reuse_authorized=True,setup_certificate=bound(certificate),
                          setup_checkpoint=row['checkpoint'],teacher_reuse_evidence=self.profile['document']['transition']['evidence'])
        self.persist()

    def _finalize_formal_handoff(self):
        from .execution_restore import validate_admission
        validate_admission(self.profile,dict(self.state,worker_operation_id='setup_ready'))

    def _teacher_receipts(self):return {}

    def _stage_capacity(self,stage_id,course,suites,model_paths,operation_prefix):
        return super()._stage_capacity(stage_id,course,suites,{k:v for k,v in model_paths.items() if k!='teachers'},operation_prefix)

    def evaluate(self,key,course,suite,model_path,reference):
        if reference=='teachers':
            result=reused_reference(self.profile,course,suite)
            print(json.dumps(dict(phase='teacher_reference_reused',course=course,suite=suite,
                compatible_groups=len(result['groups']),physical_samples_executed=0,missing='absolute gates remain')),flush=True)
            return result
        out=self._evaluation_root()/key;replicas=100 if suite.endswith('FINAL') else 20
        command=[sys.executable,'-m','src.tasks.velocity.v10.eval_worker','--course',course,'--suite',suite,
                 '--replicas',str(replicas),'--reference',reference,'--model-path',model_path,'--output-dir',out,
                 '--ledger',self.evaluation_ledger,'--eval-limit',str(self.state['evaluation_max_samples']),
                 '--device',self.device,'--setup-certificate',self.profile['document']['transition']['certificate']]
        migration = self.profile['document']['transition'].get('grading_migration')
        if migration:
            command += ['--grading-migration', migration['path'], '--grading-migration-sha256', migration['sha256']]
        result=self._launch(key,command,out/'result.json')
        if not self._evaluation_identity_matches(result,course,suite,reference,model_path):raise StopTraining('setup evaluation identity mismatch')
        return result

    def _evaluation_identity_matches(self,row,*args,**kwargs):
        return (row.get('setup_certificate_sha256')==sha256(self.profile['document']['transition']['certificate'])
                and super()._evaluation_identity_matches(row,*args,**kwargs))


def run_setup_execution(*,run_dir,num_envs=8096,device='cuda:0',mode='all',resume_reason=None):
    import fcntl
    from .gpu_lock import gpu_execution_lock
    root=Path(run_dir).resolve()
    if mode=='check':
        profile=prepare_profile(root,num_envs,check_only=True)
        return dict(passed=True,executed=False,num_envs=num_envs,setup_protocol=PROTOCOL,
                    teacher_sampling='disabled',cumulative_setup_seconds=CONFIG['cumulative_seconds'],
                    migration_required=profile.get('migration_required',False),resource_status='monitoring_only')
    root.mkdir(parents=True,exist_ok=True)
    with (root/'controller.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with gpu_execution_lock(blocking=False):profile=prepare_profile(root,num_envs)
        if mode=='teachers':
            evidence=validate_extension(profile['document'])
            return dict(passed=True,teacher_admitted=False,reuse_authorized=True,reports=len(evidence['reports']),physical_samples_executed=0)
        from .setup_training import train_setup
        dynamic=root/f'dynamic_N{num_envs}'
        result=train_setup(dynamic/'setup',num_envs=num_envs,device=device,
            evaluation_ledger=profile['evaluation_ledger_path'],expected_physical=profile['document']['physical_sha256'],
            grading_migration=profile['document']['transition'].get('grading_migration'))
        if not result['passed'] or mode=='setup':return result
        return SetupOrchestrator(dynamic,profile,device,resume_reason).run()
