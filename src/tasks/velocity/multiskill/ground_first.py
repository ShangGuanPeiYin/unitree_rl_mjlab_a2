"""Ground-first curriculum for the native V10 D3 policy."""
from pathlib import Path

import torch

from ..v10.model import V10ActorCritic
from ..v10.checkpoint import sha256
from . import cases
from .curriculum_v3 import _draw
from .env import MultiskillEnv
from .learning import MultiskillLearner
from .reward_v3 import V3RewardState

SOURCE = Path('/home/xingshenxu/research/unitree_rl_mjlab_a2/logs/a2_v10/server_fresh/dynamic_N8096/learning/D3/D3_001200_boundary.pt')
SOURCE_SHA = '3edb9e39786d6295d061f536e018133df2bbb0abcae5a1c81fca5f67455cbeb6'
GROUND = ('flat_forward', 'flat_backward', 'rough_forward', 'rough_backward')
STAIRS = (10, 20, 40)


def lane_roles(n, level):
    if level not in range(4) or n % 16:
        raise ValueError('expected ground level 0..3 and lanes divisible by 16')
    stairs = n // 4 if level else 0
    return [role for role in GROUND for _ in range((n-stairs)//4)] + ['UP']*stairs


def groups(level):
    result = {}
    for role in GROUND:
        rough = role.startswith('rough')
        ground = cases.terrain('rough', amplitude=.02) if rough else cases.terrain()
        speeds = (.3, .6) if role.endswith('forward') else (-.15, -.3, -.5)
        result[role] = [cases._group('ROUGH' if rough else 'FLAT', ground, (speed, 0., 0.))
                        for speed in speeds]
    if level:
        result['UP'] = [g for g in cases.groups('dev', 'A', 0)
                        if g['task'] == 'UP' and g['terrain']['N'] in STAIRS[:level]]
    return result


def manifest(level):
    return [cases.case_from_group(g, i, suite='dev', seed=42)
            for rows in groups(level).values() for g in rows for i in range(20)]


def assess(report, level, streak):
    rows = report['summaries']
    expected = {g['group_id']: g['task'] for part in groups(level).values() for g in part}
    if (report['manifest_sha256'] != cases.digest(manifest(level)) or rows.keys() != expected.keys()
            or report['invalid_count'] or any(r['denominator'] != 20 for r in rows.values())):
        raise ValueError('incomplete ground-first evaluation')
    passed = all(r['passed'] and r['successes'] >= (19 if expected[k] == 'UP' else 18)
                 for k, r in rows.items())
    streak = streak + 1 if passed else 0
    if streak < 2:
        return level, streak, False
    return min(level+1, 3), 0, level == 3


class GroundEnv(MultiskillEnv):
    def __init__(self, n, device, level):
        self.lesson = level
        self.lessons = groups(level)
        templates = [dict(g, terrain=dict(g['terrain'], terrain_seed=seed))
                     for rows in self.lessons.values() for g in rows
                     for seed in cases.training_seed_pool(g['terrain'])]
        super().__init__(n, device, seed=42, training_profile='recovery-v3', perception='legacy',
                         terrain_templates=templates)
        self.v2_rewards = V3RewardState(n, device, include_forward=True)

    def _allocate_roles(self):
        super()._allocate_roles()
        self.roles = lane_roles(self.num_envs, self.lesson)

    def _new_case(self, i):
        role = self.roles[i]
        # Reuse distinct existing sampler cursors so saved V3 sampler states remain valid.
        key = dict(zip(GROUND, ('FORWARD','BACKWARD','ROUGH_FORWARD','ROUGH_LATERAL'))).get(role, role)
        index = self.role_cursors[key]
        self.role_cursors[key] += 1
        choices = self.lessons[role]
        visit, offset = divmod(index, len(choices))
        row = _draw(choices[offset], index, visit, self.rng)
        if role != 'UP':
            row['training_episode_steps'] = row['max_steps'] = self.rng.randint(300,400)
        row.update(training_profile='recovery-v3', skill_level=4, role=role, skill=role,
                   direction=role, variant='pure' if role != 'UP' else 'task',
                   speed_band=str(row['command'][0]))
        row['case_sha256'] = cases.digest({k:v for k,v in row.items() if k!='case_sha256'})
        return row


class GroundPolicy(V10ActorCritic):
    # This policy uses the source's 40x30 native map for both actor and critic.
    training_profile = 'recovery-v3'

    @staticmethod
    def phase_for_round(number):
        return 'PPO'

    def learning_observation_keys(self):
        keys = ('proprio','history','route_error','heightmap','privileged')
        return dict.fromkeys(('collection','critic','replay','saturation'), keys)


def load_source():
    if sha256(SOURCE) != SOURCE_SHA:
        raise ValueError('D3 checkpoint digest mismatch')
    source = torch.load(SOURCE, mmap=True, map_location='cpu', weights_only=False)
    if source['course'] != 'D3' or source['rounds']['D3'] != 1200:
        raise ValueError('expected D3 round 1200')
    policy = GroundPolicy().eval()
    policy.load_state_dict(source['model'], strict=True)
    if not all(torch.isfinite(t).all() for t in policy.state_dict().values()):
        raise ValueError('nonfinite source parameters')
    return policy


class GroundLearner(MultiskillLearner):
    def prepare_round(self, number):
        if number != self.last_round + 1:
            raise ValueError('round does not follow latest update')
        self.model.set_phase('P1')
        self.model.training_round = number
        self.model.learning_phase = 'PPO'
        return 'PPO'
