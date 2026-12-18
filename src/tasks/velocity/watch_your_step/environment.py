"""A2 physical environment with official-style four-foot local observations."""
from dataclasses import dataclass
import copy
import torch
from .common.physics import PhysicalEnvironment
from .common import cases
from .common.gait import gait_case, WINDOW
from .curriculum import training_groups, cumulative_groups, gravel_slots, GRAVEL_LEVEL
from .curriculum import GRAVEL_TIERS, gravel_terrain
from .perception import gather_scan
from .rewards import compute_reward, GaitHistory


@dataclass(frozen=True)
class Domain:
    mass: float = .03
    friction: float = .10
    push_interval: int = 400
    push_speed: float = .06
    encoder_noise: float = .003


class Environment(PhysicalEnvironment):
    def __init__(self, num_envs, *, predictor, device='cuda:1', level=0, fixed_cases=None,
                 adaptation_cases=None, seed=42, training=False, domain=Domain(), gravel_rounds=0,
                 grading=False, check_gait=False):
        if grading and (training or not fixed_cases):
            raise ValueError('grading requires fixed evaluation cases')
        self.grading = grading
        # Include the warmup so the audited rewards see the same gait history.
        self.reward_steps = (WINDOW.stop if grading and check_gait and
                             any(map(gait_case, fixed_cases)) else 0)
        self.domain = domain if training else None
        self.predictor = predictor
        self.lesson = level
        self.gravel_rounds = gravel_rounds
        self.gravel_tiers = [(i//32)%4 for i in range(num_envs)]
        self.gait = GaitHistory(num_envs, device)
        self.training = training
        self.adaptation_cases = (list({c['group_id']: c for c in adaptation_cases}.values())
                                 if adaptation_cases is not None else None)
        self.sample_cursor = [0] * num_envs
        self.xy_drift = torch.zeros(num_envs,2,device=device)
        self.z_drift = torch.zeros(num_envs,1,device=device)
        self.hold_anchor = torch.zeros(num_envs,2,device=device)
        self.was_holding = torch.zeros(num_envs,dtype=torch.bool,device=device)
        self.latest_scan = None
        self.current_groups, self.review_groups = training_groups(level)
        if level == GRAVEL_LEVEL:
            self.flat_groups = [g for g in self.review_groups if g['terrain']['kind'] == 'flat']
            self.rough_groups = [g for g in self.review_groups if g['terrain']['kind'] == 'rough']
        templates = ([dict(c, terrain=dict(c['terrain'], terrain_seed=seed))
                      for c in self.adaptation_cases for seed in cases.training_seed_pool(c['terrain'])]
                     if adaptation_cases is not None else
                     [dict(g, terrain=dict(g['terrain'], terrain_seed=s))
                      for g in cumulative_groups(level)
                      for s in cases.training_seed_pool(g['terrain'])])
        if training and level == GRAVEL_LEVEL and fixed_cases is None and adaptation_cases is None:
            for tier in range(len(GRAVEL_TIERS)-1):
                terrain=gravel_terrain(self.current_groups[0]['terrain'],tier)
                templates.extend(dict(terrain=dict(terrain,terrain_seed=s))
                                 for s in cases.training_seed_pool(terrain))
        super().__init__(num_envs, device=device, seed=seed, cases=fixed_cases,
                         auto_reset=training,
                         terrain_templates=None if fixed_cases else templates)

    def _proprio(self):
        obs = super()._proprio()
        if self.domain:
            eps = self.domain.encoder_noise
            obs[:,9:21] += torch.empty_like(obs[:,9:21]).uniform_(-eps,eps)
        return obs

    def step(self, actions):
        if self.domain and (self.control_steps+1) % self.domain.push_interval == 0:
            d = self.robot.data
            velocity = torch.cat((d.root_link_lin_vel_w, d.root_link_ang_vel_w), -1)
            speed = self.domain.push_speed
            velocity[:,:2] += torch.empty_like(velocity[:,:2]).uniform_(-speed,speed)
            self.robot.write_root_link_velocity_to_sim(velocity)
        return super().step(actions)

    def _allocate_roles(self):
        self.roles = ['watch_your_step'] * self.num_envs

    def _new_case(self, i):
        if self.fixed_cases is not None:
            return copy.deepcopy(self.fixed_cases[i])
        index = self.sample_cursor[i]
        self.sample_cursor[i] += 1
        if self.adaptation_cases is not None:
            group = self.adaptation_cases[(index*self.num_envs+i) % len(self.adaptation_cases)]
            case = cases.case_from_group(group, index*self.num_envs+i, suite='train', seed=self.seed)
            seeds = cases.training_seed_pool(group['terrain'])
            case['terrain']['terrain_seed'] = seeds[index % len(seeds)]
            case['case_sha256'] = cases.digest({k:v for k,v in case.items() if k!='case_sha256'})
            return case
        if self.lesson == GRAVEL_LEVEL:
            # Assign a fixed number of worlds, independent of episode duration.
            slot, lane = divmod(i, 8)
            if lane < 2:
                pool = self.flat_groups
            elif lane < 2 + gravel_slots(self.gravel_rounds):
                pool = self.current_groups
            else:
                pool = self.rough_groups
            slot += lane
        else:
            pool = self.review_groups if self.review_groups and i%2 else self.current_groups
            slot = i//2 if self.review_groups else i
        group = pool[(index + slot) % len(pool)]
        case = cases.case_from_group(group, index*self.num_envs+i, suite='train', seed=42)
        if self.lesson == GRAVEL_LEVEL and case['terrain'].get('gravel'):
            # One block in four stays at target difficulty even during warmup.
            tier=len(GRAVEL_TIERS)-1 if i//8%4==0 else self.gravel_tiers[i]
            case['terrain']=gravel_terrain(case['terrain'],tier)
        seeds = cases.training_seed_pool(case['terrain'])
        # Avoid synchronizing thousands of worlds on a single heightfield.
        case['terrain']['terrain_seed'] = seeds[(case['seed'] >> 1) % len(seeds)]
        if group['task'] == 'STOP':
            # Independent, reproducible 50/50 draw. Keep fast restart practice
            # and expose late instability after a full ten-second approach.
            case['full_stop'] = bool(case['seed'] & 1)
        case['case_sha256'] = cases.digest({k:v for k,v in case.items() if k!='case_sha256'})
        return case

    def _advance_task(self, i, row):
        out,record=super()._advance_task(i,row)
        if (record is not None and self.training and self.fixed_cases is None
                and self.lesson==GRAVEL_LEVEL and i//8%4!=0
                and self.current_cases[i]['terrain'].get('gravel')):
            step=1 if record['success'] else -1
            self.gravel_tiers[i]=min(len(GRAVEL_TIERS)-1,max(0,self.gravel_tiers[i]+step))
        return out,record

    def _reset_ids(self, ids):
        super()._reset_ids(ids)
        self.gait.reset(ids)
        self.was_holding[ids] = False
        if self.training:
            self.xy_drift[ids] = torch.empty(len(ids),2,device=self.device).uniform_(-.05,.05)
            self.z_drift[ids] = torch.empty(len(ids),1,device=self.device).uniform_(-.05,.05)

    @torch.no_grad()
    def _build_observation(self, advance):
        super()._build_observation(advance)
        native = self._observation
        self._teacher_observation = native
        d = self.robot.data
        state = torch.cat((d.root_link_lin_vel_b, d.root_link_ang_vel_b, d.projected_gravity_b,
                           self.command, d.joint_pos[:,self.joint_ids]-d.default_joint_pos[:,self.joint_ids],
                           d.joint_vel[:,self.joint_ids]), -1)
        if int(self.predictor.version) == 0:
            # Only the teacher-data bootstrap may use measured feet as anchors.
            from .perception import rotate_inverse
            delta = d.site_pos_w[:,self.foot_ids] - d.root_link_pos_w[:,None]
            predicted = rotate_inverse(delta, d.root_link_quat_w[:,None])[...,:2]
        else:
            predicted = self.predictor(state)
        scan, cells, valid = gather_scan(native['heightmap'], self.map_cache.sample_position,
            self.map_cache.sample_yaw, d.root_link_pos_w, d.root_link_quat_w, predicted,
            self.xy_drift if self.training else None, self.z_drift if self.training else None)
        if self.training:
            noise = torch.empty_like(scan).uniform_(-.1,.1)
            scan = scan + noise
        scan = scan.clamp(-1,1)
        if self.grading:
            self._observation = {k:native[k] for k in ('proprio','history','route_error')}
            self._observation['foothold_scan'] = scan
            return
        self.latest_scan = dict(predicted_xy=predicted.clone(), cells=cells, valid=valid,
                                observation=scan.clone())
        self._observation = {k:native[k] for k in ('proprio','history','route_error','privileged')}
        self._observation.update(foothold_scan=scan, critic_heightmap=native['heightmap'],
            system_state=state.clone(), root_position=d.root_link_pos_w.clone(),
            root_quaternion=d.root_link_quat_w.clone(), feet=d.site_pos_w[:,self.foot_ids].clone(),
            contact=self.contact_state['contact_raw'].clone(), episode=self.episode_tensor.clone())

    def teacher_observe(self):
        return self._teacher_observation

    def refresh_predictor(self):
        self._build_observation(False)

    def compute_reward(self, frame):
        holding = frame['hold_phase']
        entering = holding & ~self.was_holding
        xy = frame['position'][:, :2]
        self.hold_anchor[entering] = frame['pre_action_xy'][entering]
        self.was_holding.copy_(holding)
        frame['hold_drift_m'] = (xy-self.hold_anchor).norm(dim=-1) * holding
        return compute_reward(frame, self.gait)

    def state_dict(self):
        # Restart from a fresh episode, retaining the next unconsumed case.
        # Physics is not serialized: this is an explicit rollout-boundary resume.
        return dict(schema='wys-fresh-episode-resume-v1', wys_cursor=list(self.sample_cursor),
                    gravel_tiers=list(self.gravel_tiers),
                    episode_ids=list(self.episode_ids), lesson=self.lesson,
                    rng=self.rng.getstate(), control_steps=self.control_steps,
                    physics_step_id=self.physics_step_id)

    def load_state_dict(self, state):
        if state['schema'] != 'wys-fresh-episode-resume-v1' or state['lesson'] != self.lesson:
            raise ValueError('saved sampler identity mismatch')
        if len(state['wys_cursor']) != self.num_envs:
            raise ValueError('saved sampler count mismatch')
        self.sample_cursor = list(state['wys_cursor'])
        tiers=state.get('gravel_tiers',self.gravel_tiers)
        if len(tiers)!=self.num_envs or any(not 0<=i<len(GRAVEL_TIERS) for i in tiers):
            raise ValueError('invalid gravel tiers')
        self.gravel_tiers=list(tiers)
        self.episode_ids = list(state['episode_ids'])
        self.rng.setstate(state['rng'])
        self.control_steps = state['control_steps']
        self.physics_step_id = state['physics_step_id']
        self.touchdowns.last_physics_step = self.physics_step_id
        return self.reset()
