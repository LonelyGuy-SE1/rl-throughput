from .builders import BACKENDS
from .registry import Backend

BY_NAME = {backend.name: backend for backend in BACKENDS}

__all__ = ["BACKENDS", "BY_NAME", "Backend"]
