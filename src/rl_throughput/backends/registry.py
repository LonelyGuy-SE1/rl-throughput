from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Backend:
    name: str
    family: str
    build: Callable[[str, int, int], object]
    environments: frozenset[str] | None = None

    def supports(self, env_id: str) -> bool:
        return self.environments is None or env_id in self.environments
