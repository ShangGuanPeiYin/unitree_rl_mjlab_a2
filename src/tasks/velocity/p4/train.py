"""P4 uses the same checkpoint, replay, PPO and rollback lifecycle as P3."""
import sys

from ..p3.train import main
from .course import DEFAULT, assess, load_course
from .env import P4Env
from .model import SCHEMA, P4Model

__all__ = ['DEFAULT', 'assess', 'load_course', 'P4Env', 'P4Model', 'SCHEMA']

if __name__ == '__main__':
    main(sys.modules[__name__])
