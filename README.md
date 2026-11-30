# rl-throughput

A cross-framework throughput index for reinforcement learning environment vectorization.

Eight backends from five projects, six environments, measured on the same rented GPU container with the same dependency set. The question is not "which is fastest" but "which is fastest at what".

## Headline

At 32 parallel environments, PufferLib's multiprocessing backend leads on Atari and on cheap control tasks, and EnvPool leads on MuJoCo and Box2D. That ranking does not survive a change in batch size.

Scaling Humanoid from 32 to 2048 environments reverses it completely. Brax, the GPU-native backend, starts last at 4,072 steps/s and finishes first at 117,881 steps/s, 2.9x ahead of EnvPool and 5.2x ahead of PufferLib.

There is no single winner. The ordering is a function of per-step cost and of how much parallelism you can feed the hardware.

## Method

Each backend builds a vectorized environment and steps it with a fixed random action vector. Three timed windows of three seconds each are recorded per backend after a one second warmup, and the mean and standard deviation are reported. Episode termination does not interrupt timing; the measurement is pure stepping throughput, with no policy network and no optimizer in the loop.

All backends run inside one container with one resolved dependency set, so no backend benefits from a newer Gymnasium or NumPy than another. CPU-side backends receive 8 vCPU and 24 hardware cores; the GPU-native backend receives an L4.

| package | version |
| --- | --- |
| numpy | 2.5.5 |
| gymnasium | 1.3.0 |
| ale-py | 0.12.1 |
| stable-baselines3 | 2.9.2 |
| pufferlib | 3.0.0 |
| envpool | 1.2.8 |
| torch | 2.15.0 |
| jax | 0.11.2 |
| brax | 0.14.2 |

Gymnasium is held at 1.3.0 rather than 1.4.0 because PufferLib 3.0.0 requires `gymnasium<=0.29.1` and EnvPool's chain resolves below 1.4. PufferLib is installed with `--no-deps` so it runs against current NumPy instead of downgrading the whole stack, which is the only way to compare it fairly against the others.

## Results at 32 environments

Steps per second, mean of three 3s windows.

### ALE/MontezumaRevenge-v5

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| pufferlib-multiproc | pufferlib | 14,413 | 253 | 1.00x |
| envpool-batch | envpool | 13,330 | 379 | 0.92x |
| gymnasium-async | gymnasium | 8,848 | 96 | 0.61x |
| sb3-subproc | stable-baselines3 | 6,931 | 100 | 0.48x |
| sb3-dummy | stable-baselines3 | 1,543 | 23 | 0.11x |
| pufferlib-serial | pufferlib | 1,537 | 8 | 0.11x |
| gymnasium-sync | gymnasium | 1,488 | 17 | 0.10x |

### ALE/Breakout-v5

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| pufferlib-multiproc | pufferlib | 19,035 | 29 | 1.00x |
| envpool-batch | envpool | 16,985 | 52 | 0.89x |
| gymnasium-async | gymnasium | 9,849 | 515 | 0.52x |
| sb3-subproc | stable-baselines3 | 7,961 | 96 | 0.42x |
| pufferlib-serial | pufferlib | 1,689 | 10 | 0.09x |
| sb3-dummy | stable-baselines3 | 1,626 | 20 | 0.09x |
| gymnasium-sync | gymnasium | 1,623 | 16 | 0.09x |

### Humanoid-v4

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| envpool-batch | envpool | 13,922 | 2,022 | 1.00x |
| pufferlib-multiproc | pufferlib | 11,609 | 88 | 0.83x |
| gymnasium-async | gymnasium | 9,720 | 95 | 0.70x |
| sb3-subproc | stable-baselines3 | 9,110 | 90 | 0.65x |
| brax-jax | brax | 4,125 | 13 | 0.30x |
| pufferlib-serial | pufferlib | 1,560 | 16 | 0.11x |
| gymnasium-sync | gymnasium | 1,512 | 10 | 0.11x |
| sb3-dummy | stable-baselines3 | 1,473 | 12 | 0.11x |

### BipedalWalker-v3

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| envpool-batch | envpool | 52,244 | 313 | 1.00x |
| pufferlib-multiproc | pufferlib | 22,721 | 239 | 0.43x |
| gymnasium-async | gymnasium | 12,796 | 90 | 0.24x |
| sb3-subproc | stable-baselines3 | 11,303 | 55 | 0.22x |
| sb3-dummy | stable-baselines3 | 3,667 | 34 | 0.07x |
| gymnasium-sync | gymnasium | 3,602 | 70 | 0.07x |
| pufferlib-serial | pufferlib | 3,536 | 96 | 0.07x |

### CartPole-v1

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| pufferlib-multiproc | pufferlib | 633,466 | 2,203 | 1.00x |
| envpool-batch | envpool | 130,398 | 739 | 0.21x |
| pufferlib-serial | pufferlib | 82,686 | 136 | 0.13x |
| gymnasium-sync | gymnasium | 80,166 | 331 | 0.13x |
| sb3-dummy | stable-baselines3 | 65,960 | 186 | 0.10x |
| gymnasium-async | gymnasium | 28,079 | 107 | 0.04x |
| sb3-subproc | stable-baselines3 | 19,398 | 86 | 0.03x |

### Pendulum-v1

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| pufferlib-multiproc | pufferlib | 441,845 | 7,652 | 1.00x |
| envpool-batch | envpool | 175,402 | 6,267 | 0.40x |
| pufferlib-serial | pufferlib | 42,849 | 46 | 0.10x |
| gymnasium-sync | gymnasium | 41,842 | 688 | 0.09x |
| sb3-dummy | stable-baselines3 | 39,533 | 72 | 0.09x |
| gymnasium-async | gymnasium | 21,454 | 609 | 0.05x |
| sb3-subproc | stable-baselines3 | 17,045 | 736 | 0.04x |

### Relative throughput

| backend | Montezuma | Breakout | Humanoid | BipedalWalker | CartPole | Pendulum |
| --- | --- | --- | --- | --- | --- | --- |
| brax-jax | n/a | n/a | 0.30x | n/a | n/a | n/a |
| envpool-batch | 0.92x | 0.89x | 1.00x | 1.00x | 0.21x | 0.40x |
| gymnasium-async | 0.61x | 0.52x | 0.70x | 0.24x | 0.04x | 0.05x |
| gymnasium-sync | 0.10x | 0.09x | 0.11x | 0.07x | 0.13x | 0.09x |
| pufferlib-multiproc | 1.00x | 1.00x | 0.83x | 0.43x | 1.00x | 1.00x |
| pufferlib-serial | 0.11x | 0.09x | 0.11x | 0.07x | 0.13x | 0.10x |
| sb3-dummy | 0.11x | 0.09x | 0.11x | 0.07x | 0.10x | 0.09x |
| sb3-subproc | 0.48x | 0.42x | 0.65x | 0.22x | 0.03x | 0.04x |

Brax only supports the environments it ships, so its row is blank outside Humanoid.

## Scaling

Humanoid-v4, steps per second at increasing parallelism.

| backend | 32 | 128 | 512 | 2048 |
| --- | --- | --- | --- | --- |
| brax-jax | 4,072 | 15,307 | 55,374 | 117,881 |
| envpool-batch | 17,380 | 32,023 | 38,436 | 41,001 |
| pufferlib-multiproc | 11,954 | 18,502 | 21,183 | 22,758 |

EnvPool and PufferLib both flatten out once they saturate the 24 available cores. Brax keeps climbing because it is not using cores at all; it is batching the entire environment into a single XLA computation on the GPU, so throughput grows with batch size until the device saturates. At 32 environments that batch is too small to fill an L4, which is why the GPU backend looks slow in the table above.

## Reading it

The single-process backends from all three CPU families land within a few percent of each other on every environment. That is the expected result and a useful sanity check: with no parallelism they all call the same simulation code, and any large gap there would indicate a measurement problem rather than a real difference.

The interesting spread is entirely in the parallel backends, and it tracks per-step cost. On CartPole, where a step is microseconds of arithmetic, PufferLib's process pool wins by 4.8x over EnvPool and 22x over SB3's subprocess pool. On BipedalWalker, where a step is real rigid-body physics, EnvPool's C++ batching wins by 2.3x over PufferLib. Cheap steps reward low dispatch overhead; expensive steps reward staying inside one process.

None of this describes training throughput, which adds a policy forward pass and a backward pass on top. Environment stepping is the part these projects actually compete on.

## Layout

```
src/rl_throughput/
  config.py           experiment config, env presets, scaling plan
  envs.py             environment creators, ALE registration
  backends/
    registry.py       backend record and capability declaration
    builders.py       one builder per backend, plus the registry
    jax_backend.py    GPU-native adapter for Brax
  bench.py            timed stepping loop, action sampling, measurement record
  stats.py            summary statistics and relative throughput
  report.py           markdown tables and the full document
  cli.py              argument parsing, orchestration, output files
modal_app.py          Modal image, remote entrypoints, fan-out
tests/                unit tests for config, sampling, stats, reporting
results/              committed output of the last full run
```

Adding a backend means writing one function with the signature `(env_id, num_envs, seed) -> object with reset/step/close` and registering it in `BACKENDS`. A backend that raises is recorded with its error instead of aborting the run, and a backend that only supports certain environments declares them in its `environments` field and is skipped elsewhere.

## Reproduce

```bash
pip install -e ".[cloud,dev]"
modal run modal_app.py
```

Locally, without Modal:

```bash
rl-throughput --envs montezuma humanoid --num-envs 32
```

Outputs land in `results/` as `summary.md`, `results.json` and `results.csv`.

Presets: `montezuma`, `breakout`, `humanoid`, `bipedal`, `cartpole`, `pendulum`. Any Gymnasium environment id also works.

## License

MIT
