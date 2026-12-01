from dataclasses import dataclass, field

ENV_PRESETS = {
    "montezuma": "ALE/MontezumaRevenge-v5",
    "breakout": "ALE/Breakout-v5",
    "humanoid": "Humanoid-v4",
    "bipedal": "BipedalWalker-v3",
    "cartpole": "CartPole-v1",
    "pendulum": "Pendulum-v1",
    "stock-trading": "finance/Stocks-v0",
    "portfolio": "finance/TradingEnv-v0",
}

GPU_NATIVE_ENVS = frozenset({"Humanoid-v4"})

ENVPOOL_ENVS = frozenset(
    {
        "ALE/MontezumaRevenge-v5",
        "ALE/Breakout-v5",
        "Humanoid-v4",
        "BipedalWalker-v3",
        "CartPole-v1",
        "Pendulum-v1",
    }
)

SCALING_ENV = "Humanoid-v4"
SCALING_BACKENDS = ("envpool-batch", "pufferlib-multiproc", "brax-jax")
SCALING_COUNTS = (32, 128, 512, 2048)


@dataclass(frozen=True)
class BenchConfig:
    envs: tuple[str, ...] = field(default_factory=lambda: tuple(ENV_PRESETS))
    backends: tuple[str, ...] = ()
    num_envs: int = 32
    seconds: float = 3.0
    warmup: float = 1.0
    repeats: int = 3
    seed: int = 0

    def resolve(self, name: str) -> str:
        return ENV_PRESETS.get(name, name)
