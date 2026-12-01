import os

from ..config import ENVPOOL_ENVS, GPU_NATIVE_ENVS
from ..envs import envpool_name, gym_creator, puffer_creator
from .registry import Backend


def gym_sync(env_id: str, num_envs: int, seed: int):
    from gymnasium.vector import SyncVectorEnv

    make = gym_creator(env_id)
    return SyncVectorEnv([make] * num_envs)


def gym_async(env_id: str, num_envs: int, seed: int):
    from gymnasium.vector import AsyncVectorEnv

    make = gym_creator(env_id)
    return AsyncVectorEnv([make] * num_envs, context="spawn")


def sb3_dummy(env_id: str, num_envs: int, seed: int):
    from stable_baselines3.common.vec_env import DummyVecEnv

    make = gym_creator(env_id)
    return DummyVecEnv([make] * num_envs)


def sb3_subproc(env_id: str, num_envs: int, seed: int):
    from stable_baselines3.common.vec_env import SubprocVecEnv

    make = gym_creator(env_id)
    return SubprocVecEnv([make] * num_envs, start_method="spawn")


def puffer_serial(env_id: str, num_envs: int, seed: int):
    return _puffer(env_id, num_envs, seed, "Serial", 0)


def puffer_multiproc(env_id: str, num_envs: int, seed: int):
    return _puffer(env_id, num_envs, seed, "Multiprocessing", _workers(num_envs))


def envpool_batch(env_id: str, num_envs: int, seed: int):
    import envpool

    return envpool.make(
        envpool_name(env_id), env_type="gymnasium", num_envs=num_envs, seed=seed
    )


def brax_vmap(env_id: str, num_envs: int, seed: int):
    from .jax_backend import BraxVec

    return BraxVec(env_id, num_envs, seed)


def _puffer(env_id: str, num_envs: int, seed: int, backend_name: str, num_workers: int):
    import pufferlib.vector

    make = puffer_creator(env_id)
    backend = getattr(pufferlib.vector, backend_name)
    kwargs = {"backend": backend, "num_envs": num_envs, "seed": seed}
    if num_workers:
        kwargs["num_workers"] = num_workers
    return pufferlib.vector.make(make, **kwargs)


def _workers(num_envs: int) -> int:
    cores = os.cpu_count() or num_envs
    for workers in range(min(num_envs, cores), 0, -1):
        if num_envs % workers == 0:
            return workers
    return 1


BACKENDS = (
    Backend("gymnasium-sync", "gymnasium", gym_sync),
    Backend("gymnasium-async", "gymnasium", gym_async),
    Backend("sb3-dummy", "stable-baselines3", sb3_dummy),
    Backend("sb3-subproc", "stable-baselines3", sb3_subproc),
    Backend("pufferlib-serial", "pufferlib", puffer_serial),
    Backend("pufferlib-multiproc", "pufferlib", puffer_multiproc),
    Backend("envpool-batch", "envpool", envpool_batch, environments=ENVPOOL_ENVS),
    Backend("brax-jax", "brax", brax_vmap, environments=GPU_NATIVE_ENVS),
)
