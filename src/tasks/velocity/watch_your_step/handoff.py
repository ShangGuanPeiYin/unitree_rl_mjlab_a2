"""Import the evaluated WYS student into a fresh PPO optimizer."""
import json
from pathlib import Path

from .runtime import load_checkpoint
from .common.checkpoint import sha256
from .conversion import SOURCE_SHA256

ROUND100_SHA = 'c5a9774b028eedf0b273220283fc64aaad439833837c84428d5f10d2e3d65742'


def import_round100(path, device):
    path = Path(path).resolve()
    evaluation = path.parent/'evaluations/adaptation_000100/identity.json'
    identity = json.loads(evaluation.read_text())
    if sha256(path) != ROUND100_SHA or identity['checkpoint_sha256'] != ROUND100_SHA:
        raise ValueError('PPO handoff requires the evaluated round 100 checkpoint')
    policy, predictor, saved = load_checkpoint(path, device, check_code=False)
    state = saved['state']
    if (state['phase'] != 'adaptation' or state['round'] != 100 or
            state['source_sha256'] != SOURCE_SHA256 or saved['code'] != identity['code_sha256'] or
            int(predictor.version) != 4 or identity['policy_identity']['fpm_version'] != 4):
        raise ValueError('round 100 handoff provenance mismatch')
    policy.enable_ppo()
    return policy, predictor
