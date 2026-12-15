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
    path, report, groups, manifest, _ = _verify_reports(
        certificate_path.parent, cert, digest, [('A', 20), ('B', 20), ('PPO_FINAL', 100)])
    size = 100
    if set(report['dagger']) != groups or any(
            [r['case_sha256'] for r in report['dagger'][manifest[i]['group_id']]]
            != [c['case_sha256'] for c in manifest[i:i+size]] for i in range(0, len(manifest), size)):
        raise ValueError('incomplete focus DAgger reference')
    receipt = sha256(certificate_path)
    return dict(p1_root=str(certificate_path.parent), checkpoint_sha256=digest,
                certificate_sha256=receipt, acceptance_event='focus20:'+receipt,
                focus=dict(max_stairs=20, final_path=str(path), final_sha256=cert['reports']['PPO_FINAL']))


def _verify_reports(root, cert, digest, suites):
    from . import cases
    from .evaluation import SCORING_VERSION
    import hashlib
    hashes = {}
    for suite, size in suites:
        path = root/'gates'/str(cert['round'])/(suite+'.json')
        data = path.read_bytes()
        hashes[suite] = hashlib.sha256(data).hexdigest()
        if 'reports' in cert and hashes[suite] != cert['reports'][suite]:
            raise ValueError('focus report changed')
        report = json.loads(data)
        manifest = [r for r in cases.suite('PPO', suite, size) if r.get('stairs', 0) <= 20]
        groups = {c['group_id'] for c in manifest}
        checks = report['groups']
        if (len(manifest) != 145 * size or report['passed'] is not True or report['checkpoint_sha256'] != digest
                or report['source'] != cert['source'] or report['scoring'] != SCORING_VERSION
                or report['suite_sha256'] != cases.digest(manifest)
                or len(groups) != 145 or groups != set(checks)
                or any(len(gs) < 2 or not all(g['passed'] is True and g['denominator'] == size
                                             for g in gs) for gs in checks.values())
                or any(r['group_id'] != c['group_id'] for r, c in zip(report['candidate'], manifest))
                or [r['case_sha256'] for r in report['candidate']] != [c['case_sha256'] for c in manifest]):
            raise ValueError('missing or incomplete focus acceptance')
    return path, report, groups, manifest, hashes


def approve_focus_ab(checkpoint, root, output):
    """Explicit operator waiver for P1 FINAL. Never issue a strict certificate."""
    from .checkpoint import atomic_json
    from .evaluation import SCORING_VERSION
    import torch
    checkpoint = Path(checkpoint).resolve()
    root = Path(root).resolve()
    digest = sha256(checkpoint)
    state = torch.load(checkpoint, weights_only=False, map_location='cpu', mmap=True)
    focus = state['extra']['p1_focus']
    number = focus['round']
    if (state['course'] != 'P1' or checkpoint.name != f'P1_focus_{number:06d}.pt'
            or focus['manifest_sha256'] != sha256(checkpoint.parent/'manifest.json')):
        raise ValueError('focus checkpoint provenance differs')
    source = json.loads((root/'gates'/str(number)/'A.json').read_text())['source']
    if not source:
        raise ValueError('missing focus grading source')
    _, _, _, _, reports = _verify_reports(root, dict(round=number, source=source),
                                          digest, [('A', 20), ('B', 20)])
    receipt = Path(output)/'focus_ab_approval.json'
    record = dict(**focus, checkpoint_sha256=digest, source=source, scoring=SCORING_VERSION,
                  root=str(root), reports=reports, max_stairs=20, skipped=['PPO_FINAL'],
                  decision='operator_approved_p2_training')
    if receipt.exists():
        if json.loads(receipt.read_text()) != record:
            raise ValueError('operator-approved A+B evidence changed')
    else:
        atomic_json(receipt, record)
    token = sha256(receipt)
    return dict(p1_root=str(root), checkpoint_sha256=digest, certificate_sha256=None,
                acceptance_event='operator_focus_ab:'+token,
                focus=dict(max_stairs=20, dagger_checkpoint=str(checkpoint), dagger_sha256=digest))
