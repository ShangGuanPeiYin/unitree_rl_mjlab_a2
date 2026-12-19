"""Initialize both action paths exactly at the parent P3 deterministic policy."""
import copy
import torch
from ..p3.model import P3Model, blend_weight

SCHEMA = 'a2-p4-stair-trot-v1'


class P4Model(P3Model):
    def __init__(self, parent):
        super().__init__(None)
        if parent is not None:
            self.load_state_dict(parent, strict=True)
        self.ascent = copy.deepcopy(self.reference)
        self.set_phase('P1')

    def set_phase(self, phase):
        super().set_phase(phase)
        if hasattr(self, 'ascent'):
            self.ascent.requires_grad_(phase == 'P1')
            if getattr(self, 'freeze_output', False):
                self.ascent.mlp[-1].requires_grad_(False)
            self.ascent.normalizer.eval().requires_grad_(False)

    def forward(self, obs):
        self._validate(obs)
        cmd = obs['proprio'][:, 6:9]
        base = self.reference(obs)
        adapted = self.flat_target(obs) + (self.actor(obs) - base)
        # Preserve the frozen stop action, and the original P3 residual baseline.
        forward = torch.where(cmd[:, :1] > 0, self.ascent(obs), base)
        return torch.lerp(forward, adapted, blend_weight(cmd))

    @classmethod
    def from_checkpoint(cls, path, device='cpu'):
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state['schema'] != SCHEMA:
            raise ValueError('expected P4 checkpoint')
        model = cls(None)
        model.load_state_dict(state['model'], strict=True)
        return model.to(device).eval().requires_grad_(False)
