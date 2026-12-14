"""Quiz agent package: direct model backend, retrieval, solver and evaluation."""

from .config import CONFIG, DEFAULT_VARIANT, VARIANTS
from .solver import solve, warm_up

__all__ = ["CONFIG", "DEFAULT_VARIANT", "VARIANTS", "solve", "warm_up"]
