"""Pinned, one-time import of the stopped V2 arm. No simulation or CUDA here."""
import json

from ..v10.checkpoint import sha256, state_fingerprint
from .spec import Curriculum
from .state import load_checkpoint

GPU = 'GPU-f948f612-bdc7-7c1c-0e5f-a2bb0584c03d'
SOURCE = '51a520648e271b4b5d01f1775e906b65ffb07b480b41ef8f61b3b85c1caa498a'
EVALUATED = 'e7639853bab59713a4b5a82ddf0721929c1e800dbbce74160be2abf1101ce12b'
CODE = 'b0a4cb539dc544c6b54c067e2abfeaa3aac0e312d16a57b1cb6b1fba9b484709'
JOURNAL_HASHES = {
    'learning_costs.jsonl': 'c16bc154f627f6e04e632f0c6d93e6c64fe52e5aaed63f6e5dab2978fcb550c6',
    'evaluation_costs.jsonl': '6d96d0771a99a661417d270af9332d9bfff12e89334b21477054bfb9a6a302ca',
}
OFFSETS = dict(arm=-115_200_000, stage=dict(A=-115_200_000))


def validate_receipt(receipt):
    if (receipt['source_sha256'] != SOURCE or receipt['source_code_sha256'] != CODE
            or receipt['budget_offsets'] != OFFSETS or receipt['completed_rounds'] != 900
            or receipt['baseline']['evaluated_sha256'] != EVALUATED
            or {k: v['sha256'] for k, v in receipt['journals'].items()} != JOURNAL_HASHES):
        raise ValueError('V3 source, budgets or inherited journal changed')


def baseline(source, state, old, ledger):
    from .curriculum_v3 import initial_levels, migrate_sampler
    from .diagnostics_v3 import verify_v2_evidence
    from .continuation import migration_fingerprints

    arm = source.parent
    course = Curriculum.from_state(state['curriculum'], 'recovery-v2')
    if (old['gpu_uuid'] != GPU or old['code_sha256'] != CODE
            or (course.stage, course.level, course.completed_rounds, course.stage_rounds,
                course.last_evaluation_round, course.last_diagnostic_round) != ('A', 0, 900, 900, 900, 900)
            or not course.guard_stop or len(course.mastered_groups) != 29
            or state['learner']['last_round'] != 900 or state['learner']['training_profile'] != 'recovery-v2'
            or state['perception']['alpha'] != 1. or state['perception']['arm'] != 'heuristic'
            or state['accounting'] != ledger.report() or state['note'] != 'stopped'):
        raise ValueError('expected stopped, evaluated A/0 V2 round 900')
    path = arm / 'round_000900_000.pt'
    directory = arm / 'evaluations/round_000900'
    binding = json.loads((directory / 'checkpoint.json').read_text())
    completed = json.loads((directory / 'complete.json').read_text())
    if (sha256(path) != EVALUATED or binding['round'] != 900 or binding['checkpoint'] != str(path)
            or binding['checkpoint_sha256'] != EVALUATED
            or completed != dict(checkpoint=str(path), suites=['dev'])):
        raise ValueError('wrong V2 evaluation binding')
    graded = load_checkpoint(path, old, ledger)
    if (graded['curriculum'] != binding['curriculum'] or graded['completed_rounds'] != 900
            or graded['perception'] != state['perception']
            or state_fingerprint(graded['model']) != state_fingerprint(state['model'])):
        raise ValueError('V2 policy differs from evaluated checkpoint')
    evidence = verify_v2_evidence(arm, EVALUATED, CODE, course.mastered_groups)
    if evidence['curriculum'] != state['curriculum']:
        raise ValueError('stopped V2 curriculum differs from replayed evaluations')
    course.training_profile = 'recovery-v3'
    course.guard_stop = False
    course.skill_levels = initial_levels()
    env = state['env']
    fingerprints = migration_fingerprints(state)
    expanded = migrate_sampler(env, course.environment_config())
    cursors = expanded['role_cursors']
    if (expanded['episode_ids'] != env['episode_ids'] + [-1] * 4000
            or expanded['rng'] != env['rng']
            or any(cursors.get(k) != v for k, v in env['role_cursors'].items())
            or any(v for k, v in cursors.items() if k not in env['role_cursors'])):
        raise ValueError('invalid sampler expansion')
    return dict(evaluated_sha256=EVALUATED, evidence=evidence,
                initial_course=course.state_dict(), source_fingerprints=fingerprints,
                old_cursors=env['role_cursors'], expanded_cursors=cursors,
                expanded_sampler_sha256=state_fingerprint(expanded),
                rules='keep first 4096 IDs, append 4000 at -1, zero new cursors, reset terrain streaks')


def migration_proof(state, receipt):
    from .continuation import migration_fingerprints
    validate_receipt(receipt)
    base = receipt['baseline']
    env = state['env']
    prefix = dict(env, episode_ids=env['episode_ids'][:4096],
                  role_cursors={k: env['role_cursors'].get(k) for k in base['old_cursors']})
    actual = migration_fingerprints(dict(state, env=prefix))
    checks = dict(invariants=actual == base['source_fingerprints'],
                  new_ids=env['episode_ids'][4096:] == [-1] * 4000,
                  cursors=env['role_cursors'] == base['expanded_cursors'],
                  sampler=state_fingerprint(env) == base['expanded_sampler_sha256'],
                  course=state['curriculum'] == base['initial_course'],
                  config=state['config'] == receipt['config'],
                  learner=state['learner']['training_profile'] == 'recovery-v3')
    return dict(passed=all(checks.values()), checks=checks, source=base['source_fingerprints'], restored=actual)
