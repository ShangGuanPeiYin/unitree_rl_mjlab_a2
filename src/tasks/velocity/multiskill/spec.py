"""Reviewed R4 defaults; no mutable V10/S1 run state is imported."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import math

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
DOWN_LEVELS = {
    0: dict(rise=.08, counts=(2, 4), speeds=(-.15,), amplitude=.02, slope_deg=3.),
    1: dict(rise=.12, counts=(4, 8), speeds=(-.15, -.3), amplitude=.04, slope_deg=6.),
    2: dict(rise=.16, counts=(10, 20), speeds=(-.15, -.3, -.5), amplitude=.08, slope_deg=10.),
    3: dict(rise=.20, counts=(10, 20, 40), speeds=(-.15, -.3, -.5), amplitude=.08, slope_deg=10.),
}


def role_counts(n, stage='A'):
    if n < 1 or stage not in ROLE_WEIGHTS:
        raise ValueError('invalid environment count/stage')
    raw = [n * w for w in ROLE_WEIGHTS[stage]]
    counts = [math.floor(v) for v in raw]
    for i in sorted(range(len(counts)), key=lambda i: (-(raw[i]-counts[i]), i))[:n-sum(counts)]:
        counts[i] += 1
    return dict(zip(ROLES, counts))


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
        if not self.diagnostic and (self.num_envs not in FORMAL_ENV_COUNTS or self.rounds != 4000):
            raise ValueError('formal R4 requires 4096 or 8096 environments and a 4000-round ceiling')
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

    def environment_config(self):
        return dict(stage=self.stage, level=self.level)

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
        self.exhausted = self.stage_rounds >= STAGE_LIMITS[self.stage]
        return dict(changed=changed, eligible=eligible, exhausted=self.exhausted)

    def state_dict(self):
        return asdict(self)

    @classmethod
    def from_state(cls, state):
        result = cls(**state)
        if result.stage not in STAGE_LIMITS or result.level not in DOWN_LEVELS:
            raise ValueError('invalid saved curriculum')
        if (result.stage == 'A' and result.level != 0) or (result.stage == 'C' and result.level != 3):
            raise ValueError('stage/difficulty mismatch')
        if not 0 <= result.stage_rounds <= STAGE_LIMITS[result.stage] or result.completed_rounds < result.stage_rounds:
            raise ValueError('invalid saved curriculum counters')
        return result
