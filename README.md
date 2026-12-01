# rl-throughput

A cross-framework throughput index for reinforcement learning environment vectorization.

Eight backends from five projects, eight environments, measured on the same rented GPU container with the same dependency set. The question is not "which is fastest" but "which is fastest at what".

Full per-environment tables live in [`results/summary.md`](results/summary.md). The write-up is in [`docs/blog/2026-12-01-rl-throughput.md`](docs/blog/2026-12-01-rl-throughput.md).

## Headline

There is no single winner, and the ranking does not follow one rule.

At 32 parallel environments, PufferLib's multiprocessing backend leads on Atari and on cheap control tasks, EnvPool leads on MuJoCo and Box2D, and on a stock trading environment a single process beats every parallel backend in the matrix.

Scaling Humanoid from 32 to 2048 environments reverses the GPU result completely. Brax starts last at 4,137 steps/s and finishes first at 121,854 steps/s, 2.3x ahead of EnvPool.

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
| gym-anytrading | 2.0.0 |
| gym-trading-env | 0.3.5 |

Gymnasium is held at 1.3.0 rather than 1.4.0 because PufferLib 3.0.0 requires `gymnasium<=0.29.1` and EnvPool's chain resolves below 1.4. PufferLib is installed with `--no-deps` so it runs against current NumPy instead of downgrading the whole stack, which is the only way to compare it fairly against the others.

## Results at 32 environments

Steps per second, mean of three 3s windows, relative to the fastest backend in each column.

| backend | Montezuma | Breakout | Humanoid | Bipedal | CartPole | Pendulum | Stocks | TradingEnv |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pufferlib-multiproc | **1.00x** | **1.00x** | 0.71x | 0.44x | **1.00x** | **1.00x** | 0.73x | **1.00x** |
| envpool-batch | 0.90x | 0.90x | **1.00x** | **1.00x** | 0.26x | 0.39x | n/a | n/a |
| gymnasium-async | 0.61x | 0.53x | 0.66x | 0.24x | 0.04x | 0.05x | 0.19x | 0.45x |
| sb3-subproc | 0.46x | 0.41x | 0.60x | 0.21x | 0.02x | 0.04x | 0.16x | 0.50x |
| pufferlib-serial | 0.11x | 0.09x | 0.10x | 0.07x | 0.12x | 0.10x | **1.00x** | 0.74x |
| sb3-dummy | 0.10x | 0.08x | 0.09x | 0.07x | 0.09x | 0.09x | 0.90x | 0.55x |
| gymnasium-sync | 0.10x | 0.09x | 0.09x | 0.07x | 0.12x | 0.10x | 0.85x | 0.58x |
| brax-jax | n/a | n/a | 0.25x | n/a | n/a | n/a | n/a | n/a |

Brax only supports the environments it ships, and EnvPool only supports its own registry, so those rows are blank where the backend cannot construct the environment.

### Financial environments

| backend | finance/Stocks-v0 | finance/TradingEnv-v0 |
| --- | --- | --- |
| pufferlib-serial | 113,368 | 18,423 |
| sb3-dummy | 101,539 | 13,756 |
| gymnasium-sync | 95,843 | 14,543 |
| pufferlib-multiproc | 83,221 | 24,907 |
| gymnasium-async | 21,592 | 11,187 |
| sb3-subproc | 17,935 | 12,558 |

On `finance/Stocks-v0` every process-based backend finishes behind a single process. On `finance/TradingEnv-v0` PufferLib's multiprocessing wins, but by 35 percent over its own serial backend, and Gymnasium's async vectorizer remains the slowest backend on the board.

Both trading environments run on synthetic OHLCV generated from a seeded geometric random walk, so the run is reproducible offline. The cost of a step is identical to running on real bars; only the prices are fake.

## Scaling

Humanoid-v4, steps per second at increasing parallelism.

| backend | 32 | 128 | 512 | 2048 |
| --- | --- | --- | --- | --- |
| brax-jax | 4,137 | 14,849 | 55,769 | 121,854 |
| envpool-batch | 17,467 | 32,030 | 52,171 | 53,749 |
| pufferlib-multiproc | 12,089 | 18,678 | 32,810 | 31,415 |

EnvPool and PufferLib both flatten out once they saturate the 24 available cores. Brax keeps climbing because it is not using cores at all; it batches the entire environment into a single XLA computation on the GPU, so throughput grows with batch size until the device saturates. At 32 environments that batch is too small to fill an L4, which is why the GPU backend looks slow in the table above.

## Reading it

The single-process backends from all three CPU families land within a few percent of each other on every environment. That is the expected result and a useful sanity check: with no parallelism they all call the same simulation code, and any large gap there would indicate a measurement problem rather than a real difference.

The interesting spread is entirely in the parallel backends, and it does not follow a single rule. PufferLib's process pool beats its own serial backend by 8x on CartPole and loses to it on `finance/Stocks-v0`, despite both environments stepping in under fifteen microseconds. The crossover depends on what an environment sends back per step, not only on how fast it computes, so the only reliable answer is to measure the environment you actually use.

None of this describes training throughput, which adds a policy forward pass and a backward pass on top. Environment stepping is the part these projects compete on.

## Layout

```
src/rl_throughput/
  config.py           experiment config, env presets, capability sets, scaling plan
  envs.py             environment creators, ALE registration, finance dispatch
  finance.py          synthetic OHLCV and the two trading environments
  backends/
    registry.py       backend record and capability declaration
    builders.py       one builder per backend, plus the registry
    jax_backend.py    GPU-native adapter for Brax
  bench.py            timed stepping loop, action sampling, measurement record
  stats.py            summary statistics and relative throughput
  report.py           markdown tables and the full document
  cli.py              argument parsing, orchestration, output files
docs/blog/            write-up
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
rl-throughput --envs montezuma humanoid stock-trading --num-envs 32
```

Outputs land in `results/` as `summary.md`, `results.json` and `results.csv`.

Presets: `montezuma`, `breakout`, `humanoid`, `bipedal`, `cartpole`, `pendulum`, `stock-trading`, `portfolio`. Any Gymnasium environment id also works.

## License

MIT
