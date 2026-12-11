"""Explicit finite new-run budgets; historical expenses remain in source evidence."""
from .curriculum import manifest, LEVELS, adaptation_manifest
from .common.cases import manifest_summary


def plan(source_evidence, num_envs=8096):
    development = [manifest_summary(manifest(level)) for level in range(len(LEVELS))]
    final = manifest_summary(manifest(len(LEVELS)-1, True))
    adaptation = manifest_summary(adaptation_manifest(source_evidence))
    optimistic_schedule_upper_bound = (2*adaptation['max_physical_samples'] +
        2*sum(row['max_physical_samples'] for row in development) + final['max_physical_samples'])
    return dict(adaptation_physical_limit=200*num_envs*48, ppo_physical_limit=4000*num_envs*48,
        fpm_physical_limit=50_000_000, evaluation_physical_limit=50_000_000,
        final_suite=final, development_suites=development, adaptation_suite=adaptation,
        minimum_assessment_schedule_max_physical_samples=optimistic_schedule_upper_bound,
        full_schedule_fits_worst_case=False,
        exhaustion_behavior='Stop and persist budget_exhausted; never claim acceptance or increase caps.')
