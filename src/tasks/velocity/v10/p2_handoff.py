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


def verify_focus(checkpoint, certificate_path):
    """Bind the 20-stair P2 scope to three complete, same-policy P1 reports."""
    from . import cases
    from .evaluation import SCORING_VERSION
    from .identity import code_fingerprint
    certificate_path = Path(certificate_path).resolve()
    cert = json.loads(certificate_path.read_text())
    checkpoint = Path(checkpoint).resolve()
    digest = sha256(checkpoint)
    if (cert['checkpoint_sha256'] != digest or cert['scoring'] != SCORING_VERSION
            or cert['manifest_sha256'] != sha256(checkpoint.parent/'manifest.json')
            or checkpoint.name != f"P1_focus_{cert['round']:06d}.pt"
            or cert['source'] != code_fingerprint() or cert['max_stairs'] != 20):
        raise ValueError('focus acceptance provenance differs')
    for suite, size in [('A', 20), ('B', 20), ('PPO_FINAL', 100)]:
        path = certificate_path.parent/'gates'/str(cert['round'])/(suite+'.json')
        if sha256(path) != cert['reports'][suite]:
            raise ValueError('focus report changed')
        report = json.loads(path.read_text())
        manifest = [r for r in cases.suite('PPO', suite, size) if r.get('stairs', 0) <= 20]
        groups = {c['group_id'] for c in manifest}
        checks = report['groups']
        if (report['passed'] is not True or report['checkpoint_sha256'] != digest
                or report['source'] != cert['source'] or report['scoring'] != SCORING_VERSION
                or report['suite_sha256'] != cases.digest(manifest)
                or len(groups) != 145 or groups != set(checks)
                or any(len(gs) < 2 or not all(g['passed'] is True and g['denominator'] == size
                                             for g in gs) for gs in checks.values())
                or [r['case_sha256'] for r in report['candidate']] != [c['case_sha256'] for c in manifest]):
            raise ValueError('missing or incomplete focus acceptance')
    if set(report['dagger']) != groups or any(
            [r['case_sha256'] for r in report['dagger'][manifest[i]['group_id']]]
            != [c['case_sha256'] for c in manifest[i:i+size]] for i in range(0, len(manifest), size)):
        raise ValueError('incomplete focus DAgger reference')
    receipt = sha256(certificate_path)
    return dict(p1_root=str(certificate_path.parent), checkpoint_sha256=digest,
                certificate_sha256=receipt, acceptance_event='focus20:'+receipt,
                focus=dict(max_stairs=20, final_path=str(path), final_sha256=cert['reports']['PPO_FINAL']))
