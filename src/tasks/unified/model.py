"""Deployable single A2 policy and read-only sources for distillation."""
import hashlib
import io

import torch
from torch import nn

from ..velocity.p3.model import P3Model
from ..velocity.rl.ideal_heightmap_actor_critic import FusedActor
from ..velocity.v10.model import V10ActorCritic
from ..velocity.v10.spec import ROOT


TEACHER_PATH = {
    'omni': ROOT / 'logs/a2_v10/p3_omni_reverse_B41/omni/best.pt',
    'B41': ROOT / 'logs/a2_v10/p3_checks/p2_final.pt',
    'R500': ROOT / 'logs/a2_v10/p2_focus50_N4096_stable/gates/A/000500/candidate.pt',
}
TEACHER_SHA = {
    'omni': '647f6df5965215b1d97da30d6449b75ef4fb268ea0f83399c8b352302faad971',
    'B41': 'ca1edcb9061687b784ef85256a3d5d79a4f1c47ac5c9fd27fad71e8d0ad2019f',
    'R500': '9efee0a1d07b2af3958ced98620373abd6c12473434bdae7ddb536f848c0e2ae',
}


def load_teachers(device='cpu'):
    """Verify the exact bytes before loading the legacy training checkpoints."""
    models = {}
    for name, path in TEACHER_PATH.items():
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != TEACHER_SHA[name]:
            raise ValueError(f'{name} teacher SHA256 mismatch')
        if name == 'omni':
            # P3 also checks the ETH source digest in BlindTeacher.__init__.
            # Only P3.forward includes the frozen reference and gait correction.
            model = P3Model.from_checkpoint(io.BytesIO(raw), device)
        else:
            state = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=False)
            model = V10ActorCritic()
            model.load_state_dict(state['model'], strict=True)
        models[name] = model.to(device).eval().requires_grad_(False)
    return models


class Student(FusedActor):
    """One action head, no route input. Outputs raw joint offsets before scaling."""

    def __init__(self):
        super().__init__()
        self.map_encoder[7] = nn.Linear(640, 64)
        # Keep the full symmetric field trainable. Initially select x+4 cells
        # (-1.00 m -> -0.80 m) independently in height, validity and age.
        self.align = nn.Conv2d(3, 3, (5, 1), groups=3, bias=False)
        with torch.no_grad():
            self.align.weight.zero_()
            self.align.weight[:, 0, -1, 0] = 1.

    @classmethod
    @torch.no_grad()
    def from_teacher(cls, teacher: V10ActorCritic):
        """Initialize from one P2 actor evaluated at neutral [0, 0, 1]."""
        if isinstance(teacher, P3Model):
            raise ValueError('initialize from a single P2 actor')
        source = teacher.actor
        student = cls().to(source.fusion.weight.device)
        for name in ('normalizer', 'map_encoder', 'history_encoder', 'mlp', 'fusion'):
            getattr(student, name).load_state_dict(getattr(source, name).state_dict())
        student.fusion.bias.add_(source.route_fusion.bias + source.route_fusion.weight[:, 2])
        return student

    def forward(self, proprio, history, heightmap):
        # CNN strides and broadcasting can otherwise conceal malformed inputs.
        if not torch.jit.is_tracing():
            n = len(proprio)
            if (proprio.shape != (n, 45) or history.shape != (n, 5, 45)
                    or heightmap.shape != (n, 3, 40, 30)):
                raise ValueError('expected matched [B,45], [B,5,45], [B,3,40,30]')
        # Edge extension inside the encoder only. No new sensor measurements
        # are supplied beyond +1 m. Invalid boundary cells stay [0, 0, 1].
        edge = heightmap[:, :, -1:, :].expand(-1, -1, 4, -1)
        aligned = self.align(torch.cat((heightmap, edge), dim=2))
        return super().forward(dict(proprio=proprio, history=history, heightmap=aligned))
