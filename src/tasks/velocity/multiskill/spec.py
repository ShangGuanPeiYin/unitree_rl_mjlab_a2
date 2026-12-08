"""Reviewed R4 defaults; no mutable V10/S1 run state is imported."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
from copy import deepcopy

from . import curriculum_v2 as v2

ROOT = Path(__file__).resolve().parents[4]
RECIPE = 'a2-multiskill-r4-anticipated-grounded-v1'
SCHEMA = 'a2-multiskill-checkpoint-v2'
REFERENCE_COMMIT = '20009c33639a55c100c21e0c4747bec13b22f161'
PERCEPTIONS = ('full', 'heuristic', 'fpm')
FORMAL_ENV_COUNTS = (4096, 8096)
PILOT_ROUNDS = 300
PILOT_SAMPLE_CAP = 116_582_400
WINNER_SAMPLE_CAP = 1_554_432_000
PROJECT_SAMPLE_CAP = 1_787_596_800
EVALUATION_SAMPLE_CAP = 500_000_000
ENGINEERING_SAMPLE_CAP = 2_000_000
S1_PATH = ROOT / 'weights/a2_v10/s1_stairs_round000400_96ba85a5.pt'
S1_SHA256 = '96ba85a5885dbadf407f5d16af56b0b162e688f9c322bd984eae2d2d784098e6'
ETH_PATH = ROOT / 'weights/a2_v10/model_2000.pt'
ETH_SHA256 = '8ee1ee1d3513e57c4348eb3b23977d21f380701fd17ac08c073f8a311a4d6722'
DT, PHYSICS_DT = .02, .005
MAP_SHAPE = (3, 40, 30)
FULL_MAP_SHAPE = (3, 48, 30)
ROLES = ('UP', 'DOWN', 'FLAT', 'ROUGH', 'STOP', 'CHAIN')
ROLE_WEIGHTS = {'A': (.30, .10, .35, .10, .15, 0.),
                'B': (.25, .25, .20, .15, .15, 0.),
                'C': (.16, .20, .16, .16, .12, .20)}
STAGE_LIMITS = {'A': 500, 'B': 1500, 'C': 2000}
TRAINING_PROFILES = ('legacy', 'recovery-v1', 'recovery-v2', 'recovery-v3')


def stage_limits(training_profile='legacy'):
    if training_profile not in TRAINING_PROFILES:
        raise ValueError('unknown training profile')
    return dict(STAGE_LIMITS, A=1500) if training_profile != 'legacy' else dict(STAGE_LIMITS)


DOWN_LEVELS = {
    0: dict(rise=.08, counts=(2, 4), speeds=(-.15,), amplitude=.02, slope_deg=3.),
    1: dict(rise=.12, counts=(4, 8), speeds=(-.15, -.3), amplitude=.04, slope_deg=6.),
    2: dict(rise=.16, counts=(10, 20), speeds=(-.15, -.3, -.5), amplitude=.08, slope_deg=10.),
    3: dict(rise=.20, counts=(10, 20, 40), speeds=(-.15, -.3, -.5), amplitude=.08, slope_deg=10.),
}


def role_counts(n, stage='A', *, training_profile='legacy', unlocks=None):
    if n < 1 or stage not in ROLE_WEIGHTS or training_profile not in TRAINING_PROFILES:
        raise ValueError('invalid environment count/stage')
    if training_profile == 'recovery-v3' and stage == 'A':
        from .curriculum_v3 import foundation_counts
        return foundation_counts(n, unlocks)
    if training_profile == 'recovery-v2' and stage == 'A':
        return v2.foundation_counts(n, unlocks)
    raw = [n * w for w in ROLE_WEIGHTS[stage]]
    counts = [math.floor(v) for v in raw]
    for i in sorted(range(len(counts)), key=lambda i: (-(raw[i]-counts[i]), i))[:n-sum(counts)]:
        counts[i] += 1
    result = dict(zip(ROLES, counts))
    if training_profile in ('recovery-v2', 'recovery-v3'):
        result['STAND'] = result['STOP']//5
        result['STOP'] -= result['STAND']
    return result


@dataclass(frozen=True)
class TrainConfig:
    num_envs: int = 8096
    rollout: int = 48
    seed: int = 42
    rounds: int = 4000
    device: str = 'cuda:1'
    microbatch: int = 256
    diagnostic: bool = False
    perception: str = 'fpm'
    skip_teacher_evaluation: bool = False
    training_profile: str = 'legacy'

    def validate(self):
        if type(self.num_envs) is not int or self.num_envs < 6:
            raise ValueError('at least six environments are required')
        if self.rollout != 48 or self.microbatch != 256 or self.seed != 42 or self.rounds < 1:
            raise ValueError('R4 requires rollout=48, microbatch=256, seed=42, positive rounds')
        if self.perception not in PERCEPTIONS:
            raise ValueError('unknown R4 perception mode')
        if type(self.skip_teacher_evaluation) is not bool:
            raise ValueError('skip_teacher_evaluation must be a boolean')
        if not self.device.startswith('cuda:') or not self.device[5:].isdigit():
            raise ValueError('select an explicit CUDA logical device')
        ceiling = sum(stage_limits(self.training_profile).values())
        if not self.diagnostic and (self.num_envs not in FORMAL_ENV_COUNTS or self.rounds != ceiling):
            raise ValueError(f'formal R4 requires 4096 or 8096 environments and a {ceiling}-round ceiling')
        if self.training_profile == 'recovery-v3' and not self.diagnostic and (
                self.num_envs != 8096 or self.device != 'cuda:1' or self.perception != 'heuristic'):
            raise ValueError('formal V3 requires 8096 heuristic environments on cuda:1')
        return self

    @property
    def sample_cap(self):
        return self.num_envs * self.rollout * self.rounds


@dataclass
class Curriculum:
    stage: str = 'A'
    level: int = 0
    stage_rounds: int = 0
    completed_rounds: int = 0
    qualifying_streak: int = 0
    last_evaluation_round: int = -1
    exhausted: bool = False
    history: list = field(default_factory=list)
    training_profile: str = 'legacy'
    motor_level: int = 0
    skill_levels: dict = field(default_factory=v2.initial_levels)
    unlocks: dict = field(default_factory=v2.initial_unlocks)
    last_diagnostic_round: int = -1
    mastered_groups: list = field(default_factory=list)
    guard_stop: bool = False

    def __post_init__(self):
        if self.training_profile == 'recovery-v3' and self.skill_levels == v2.initial_levels():
            from .curriculum_v3 import initial_levels
            self.skill_levels = initial_levels()

    def environment_config(self):
        result = dict(stage=self.stage, level=self.level)
        if self.training_profile == 'recovery-v1':
            result['motor_level'] = self.motor_level
        if self.training_profile in ('recovery-v2', 'recovery-v3'):
            result.update(skill_levels=deepcopy(self.skill_levels), unlocks=self.unlocks.copy())
        return result

    def assess_diagnostic(self, successes, round_number):
        """Each 25-round diagnostic advances each qualifying direction once."""
        if (self.training_profile not in ('recovery-v2', 'recovery-v3') or type(round_number) is not int
                or round_number <= 0 or round_number % 25 or round_number != self.completed_rounds
                or round_number <= self.last_diagnostic_round):
            raise ValueError('invalid or duplicate recovery-v2 diagnostic')
        if self.training_profile == 'recovery-v3':
            from .curriculum_v3 import update_levels
            if self.stage != 'A' or round_number < 925 or round_number != self.last_diagnostic_round + 25:
                raise ValueError('V3 diagnostic out of sequence')
            changed = update_levels(self.skill_levels, successes)
            self.last_diagnostic_round = round_number
            return changed
        if (not isinstance(successes, dict) or set(successes) != set(v2.DIRECTIONS)
                or any(type(v) is not int or not 0 <= v <= 20 for v in successes.values())):
            raise ValueError('diagnostic requires five valid 20-case counts')
        changed = []
        for key in v2.DIRECTIONS:
            if successes[key] >= 16 and self.skill_levels[key] < 4:
                self.skill_levels[key] += 1
                changed.append(key)
        self.last_diagnostic_round = round_number
        return changed

    def assess_motor(self, report):
        """Unlock descent only from the unchanged full development suite."""
        if self.training_profile == 'recovery-v3':
            from .curriculum_v3 import update_unlocks
            return update_unlocks(self.unlocks, report, self.stage, self.level)
        if self.training_profile == 'recovery-v2':
            return v2.update_unlocks(self.unlocks, report, self.stage, self.level)
        if self.training_profile != 'recovery-v1' or self.stage != 'A' or self.motor_level:
            return False
        from .cases import groups, build_manifest, digest
        expected = groups('dev', 'A', 0)
        required = {g['group_id'] for g in expected
                    if g['task'] == 'FLAT' and g['command'] in
                    ([-.15,0.,0.],[-.5,0.,0.],[0.,.25,0.],[0.,-.25,0.],[0.,0.,.5],[0.,0.,-.5])}
        rows = report.get('summaries', {})
        if (report.get('complete_suite') is True and report.get('invalid_count') == 0
                and (report.get('suite'),report.get('stage'),report.get('level')) == ('dev','A',0)
                and report.get('manifest_sha256') == digest(build_manifest('dev',stage='A',level=0))
                and set(rows) == {g['group_id'] for g in expected}
                and report.get('denominator') == 20 * len(expected)
                and all(s.get('denominator') == 20 and s.get('invalid_count') == 0 for s in rows.values())
                and all(rows[g].get('passed') is True and rows[g].get('task') == 'FLAT'
                        and rows[g].get('successes', 0) >= 18 for g in required)):
            self.motor_level = 1
            return True
        return False

    def advance_round(self):
        self.completed_rounds += 1
        self.stage_rounds += 1

    def assess(self, passed, round_number=None):
        """One unique development result may advance exactly one difficulty."""
        r = self.completed_rounds if round_number is None else round_number
        if r != self.completed_rounds or r <= self.last_evaluation_round:
            raise ValueError('development result is stale, duplicated, or ahead of training')
        self.last_evaluation_round = r
        self.qualifying_streak = self.qualifying_streak + 1 if passed else 0
        old = self.environment_config()
        eligible = self.qualifying_streak >= 2
        changed = False
        if eligible and self.stage != 'C':
            if self.stage == 'A':
                self.stage, self.level, self.stage_rounds = 'B', 1, 0
            elif self.level < 3:
                self.level += 1
            else:
                self.stage, self.level, self.stage_rounds = 'C', 3, 0
            self.qualifying_streak = 0
            changed = True
        self.history.append(dict(round=r, before=old, after=self.environment_config(), passed=bool(passed)))
        self.exhausted = self.stage_rounds >= stage_limits(self.training_profile)[self.stage]
        return dict(changed=changed, eligible=eligible, exhausted=self.exhausted)

    def state_dict(self):
        state = asdict(self)
        if self.training_profile not in ('recovery-v2', 'recovery-v3'):
            for key in ('skill_levels', 'unlocks', 'last_diagnostic_round', 'mastered_groups', 'guard_stop'):
                del state[key]
        return state

    @classmethod
    def from_state(cls, state, training_profile=None):
        result = cls(**state)
        if training_profile is not None and result.training_profile != training_profile:
            raise ValueError('saved curriculum training profile differs')
        limits = stage_limits(result.training_profile)
        if result.training_profile in ('recovery-v2', 'recovery-v3'):
            required = {'skill_levels', 'unlocks', 'last_diagnostic_round', 'mastered_groups', 'guard_stop'}
            if not required <= state.keys():
                raise ValueError('missing V2 diagnostic or guard state')
            if result.training_profile == 'recovery-v3':
                from .curriculum_v3 import validate_config
                validate_config(state['skill_levels'], result.unlocks)
                if not set(result.state_dict()) <= state.keys() or len(set(result.mastered_groups)) != len(result.mastered_groups):
                    raise ValueError('missing or duplicated V3 curriculum state')
                if result.completed_rounds >= 900:
                    r = result.completed_rounds
                    if (result.last_evaluation_round not in (r // 100 * 100, (r - 1) // 100 * 100)
                            or result.last_evaluation_round < 900 or len(result.mastered_groups) < 29
                            or result.last_diagnostic_round < 900
                            or (result.stage == 'A' and r - result.last_diagnostic_round > 25)):
                        raise ValueError('inconsistent V3 evaluation cursors or protection state')
            else:
                v2.validate_config(result.skill_levels, result.unlocks)
            last = result.last_diagnostic_round
            if (type(last) is not int or (last != -1 and (last <= 0 or last % 25 or last > result.completed_rounds))
                    or not isinstance(result.mastered_groups, list)
                    or any(not isinstance(g, str) for g in result.mastered_groups)
                    or type(result.guard_stop) is not bool):
                raise ValueError('invalid recovery-v2 diagnostic/guard state')
        if type(result.motor_level) is not int or result.motor_level not in (0, 1):
            raise ValueError('invalid motor curriculum level')
        if result.stage not in STAGE_LIMITS or result.level not in DOWN_LEVELS:
            raise ValueError('invalid saved curriculum')
        if (result.stage == 'A' and result.level != 0) or (result.stage == 'C' and result.level != 3):
            raise ValueError('stage/difficulty mismatch')
        if not 0 <= result.stage_rounds <= limits[result.stage] or result.completed_rounds < result.stage_rounds:
            raise ValueError('invalid saved curriculum counters')
        return result
