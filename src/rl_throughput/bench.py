import time
from dataclasses import asdict, dataclass, field

import gymnasium as gym
import numpy as np

from .config import BenchConfig
from .stats import summarize


@dataclass
class Measurement:
    backend: str
    family: str
    env: str
    num_envs: int
    status: str = "ok"
    error: str = ""
    samples: list[float] = field(default_factory=list)
    mean: float = 0.0
    std: float = 0.0
    median: float = 0.0
    minimum: float = 0.0
    maximum: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


def single_space(vec, num_envs: int):
    space = getattr(vec, "single_action_space", None)
    if space is not None:
        return space
    space = vec.action_space
    shape = getattr(space, "shape", ())
    if len(shape) > 1 and shape[0] == num_envs:
        return gym.spaces.Box(low=space.low[0], high=space.high[0], dtype=space.dtype)
    return space


def sample_actions(vec, num_envs: int, rng: np.random.Generator) -> np.ndarray:
    space = single_space(vec, num_envs)
    if hasattr(space, "n"):
        return rng.integers(0, space.n, size=num_envs)
    low = np.broadcast_to(np.asarray(space.low), (num_envs, *space.shape))
    high = np.broadcast_to(np.asarray(space.high), (num_envs, *space.shape))
    return rng.uniform(low, high).astype(np.float32)


def spin(vec, actions: np.ndarray, seconds: float, chunk: int = 64) -> tuple[int, float]:
    batch = int(actions.shape[0])
    steps = 0
    start = time.perf_counter()
    while True:
        for _ in range(chunk):
            vec.step(actions)
        steps += batch * chunk
        elapsed = time.perf_counter() - start
        if elapsed >= seconds:
            return steps, elapsed


def measure(backend, env_id: str, cfg: BenchConfig) -> Measurement:
    vec = None
    try:
        vec = backend.build(env_id, cfg.num_envs, cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        vec.reset()
        actions = sample_actions(vec, cfg.num_envs, rng)
        spin(vec, actions, cfg.warmup)
        samples = []
        for _ in range(cfg.repeats):
            steps, elapsed = spin(vec, actions, cfg.seconds)
            samples.append(steps / elapsed)
        return Measurement(
            backend=backend.name,
            family=backend.family,
            env=env_id,
            num_envs=cfg.num_envs,
            samples=samples,
            **summarize(samples),
        )
    except Exception as exc:
        return Measurement(
            backend=backend.name,
            family=backend.family,
            env=env_id,
            num_envs=cfg.num_envs,
            status="error",
            error=f"{type(exc).__name__}: {exc}"[:200],
        )
    finally:
        if vec is not None:
            close(vec)


def close(vec) -> None:
    try:
        vec.close()
    except Exception:
        pass
