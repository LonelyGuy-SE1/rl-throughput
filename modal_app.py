import json
from pathlib import Path

import modal

ENVS = (
    "montezuma",
    "breakout",
    "humanoid",
    "bipedal",
    "cartpole",
    "pendulum",
    "stock-trading",
    "portfolio",
)
SCALING_COUNTS = (32, 128, 512, 2048)

app = modal.App("rl-throughput")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "build-essential",
        "git",
        "swig",
        "cmake",
        "libegl1",
        "libgl1",
        "libopengl0",
        "libglx0",
        "libgles2",
    )
    .pip_install(
        "numpy==2.5.5",
        "gymnasium[atari,accept-rom-license,box2d,mujoco]==1.3.0",
        "ale-py==0.12.1",
        "stable-baselines3==2.9.2",
        "envpool==1.2.8",
        "torch==2.15.0",
        "jax[cuda12]==0.11.2",
        "brax==0.14.2",
        "pandas",
        "gym-anytrading==2.0.0",
        "gym-trading-env==0.3.5",
    )
    .run_commands(
        "pip install 'autorom[accept-rom-license]' && AutoROM --accept-license --quiet",
        "pip install --no-deps pufferlib==3.0.0 gym==0.26.2",
        "python -c \"import ale_py, gym, pufferlib.vector, envpool; print('stack ok')\"",
    )
    .env({"PYTHONPATH": "/root/src"})
    .add_local_dir("src", remote_path="/root/src")
)


@app.function(image=image, gpu="L4", timeout=7200, cpu=8, memory=16384)
def benchmark(preset: str, config: dict) -> dict:
    from rl_throughput.cli import run_env
    from rl_throughput.config import BenchConfig

    return run_env(preset, BenchConfig(**config))


@app.function(image=image, gpu="L4", timeout=7200, cpu=8, memory=16384)
def scaling(count: int, config: dict) -> dict:
    from rl_throughput.cli import run_scaling
    from rl_throughput.config import SCALING_ENV, BenchConfig

    return run_scaling(BenchConfig(**config), count, SCALING_ENV)


@app.function(image=image, timeout=900)
def combine(results: list[dict], scaling_results: list[dict], config: dict) -> dict:
    from rl_throughput.cli import build_payload
    from rl_throughput.config import BenchConfig

    return build_payload(BenchConfig(**config), results, scaling_results)


@app.local_entrypoint()
def main(
    envs: str = ",".join(ENVS),
    num_envs: int = 32,
    seconds: float = 3.0,
    warmup: float = 1.0,
    repeats: int = 3,
    seed: int = 0,
    out: str = "results",
) -> None:
    presets = [name for name in envs.split(",") if name]
    config = {
        "num_envs": num_envs,
        "seconds": seconds,
        "warmup": warmup,
        "repeats": repeats,
        "seed": seed,
    }
    results = list(benchmark.map(presets, [config] * len(presets)))
    counts = list(SCALING_COUNTS)
    scaling_results = list(scaling.map(counts, [config] * len(counts)))
    payload = combine.remote(results, scaling_results, config)

    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    (target / "results.json").write_text(json.dumps(payload, indent=2))
    (target / "summary.md").write_text(payload["markdown"] + "\n")
    print(payload["markdown"])
