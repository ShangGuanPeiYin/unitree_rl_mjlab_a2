"""Validate the immutable P1 acceptance chain without changing the P1 run."""
import json
from pathlib import Path

from . import spec
from .checkpoint import sha256
from .orchestration import EventJournal


def verify_accepted(checkpoint: Path):
    checkpoint = Path(checkpoint).resolve(strict=True)
    root = checkpoint.parents[2]
    if checkpoint.parent != root / 'learning/P1':
        raise ValueError('P2 requires a P1 learning checkpoint')
    state = json.loads((root / 'controller_state.json').read_text())
    token = 'V10_DAGGER_PPO_ACCEPTED'
    certificate_path = root / (token + '.json')
    certificate = json.loads(certificate_path.read_text())
    verdict_path = root / 'final_results/PPO_FINAL.json'
    verdict = json.loads(verdict_path.read_text())
    digest = sha256(checkpoint)
    if (state.get('status') != 'complete' or state.get('accepted_ppo') != str(checkpoint)
            or certificate.get('token') != token or certificate.get('passed') is not True
            or certificate.get('model_sha256') != digest or certificate.get('sds_sha256') != spec.SDS_SHA256
            or certificate.get('code_sha256') != state.get('code_sha256')
            or certificate.get('result_sha256') != sha256(verdict_path)
            or verdict.get('status') != 'passed' or verdict.get('candidate_sha256') != digest):
        raise ValueError('P1 final acceptance, controller, and checkpoint must agree')
    events = EventJournal(root / 'controller_events.jsonl').read()
    event = next((e for e in events if e['id'] == 'acceptance:' + token), None)
    if not event or event['payload'].get('certificate') != certificate:
        raise ValueError('P1 acceptance journal does not bind this certificate')
    refs = event['payload']['references']
    if refs.get(str(checkpoint)) != digest or refs.get(str(verdict_path)) != certificate['result_sha256']:
        raise ValueError('P1 acceptance journal references differ')
    return dict(p1_root=str(root), checkpoint_sha256=digest,
                certificate_sha256=sha256(certificate_path), acceptance_event=event['sha256'],
                dagger_checkpoint=state['accepted_dagger'])
