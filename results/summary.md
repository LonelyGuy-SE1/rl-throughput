# RL environment throughput index

32 parallel environments, 3 timed windows of 3s per backend after a 1s warmup.

## Versions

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

## ALE/MontezumaRevenge-v5

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| pufferlib-multiproc | pufferlib | 14,618 | 415 | 1.00x |
| envpool-batch | envpool | 13,117 | 435 | 0.90x |
| gymnasium-async | gymnasium | 8,914 | 121 | 0.61x |
| sb3-subproc | stable-baselines3 | 6,779 | 48 | 0.46x |
| pufferlib-serial | pufferlib | 1,561 | 13 | 0.11x |
| gymnasium-sync | gymnasium | 1,520 | 16 | 0.10x |
| sb3-dummy | stable-baselines3 | 1,511 | 16 | 0.10x |

## ALE/Breakout-v5

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| pufferlib-multiproc | pufferlib | 18,927 | 122 | 1.00x |
| envpool-batch | envpool | 17,060 | 15 | 0.90x |
| gymnasium-async | gymnasium | 10,067 | 67 | 0.53x |
| sb3-subproc | stable-baselines3 | 7,793 | 142 | 0.41x |
| pufferlib-serial | pufferlib | 1,674 | 6 | 0.09x |
| gymnasium-sync | gymnasium | 1,617 | 2 | 0.09x |
| sb3-dummy | stable-baselines3 | 1,586 | 35 | 0.08x |

## Humanoid-v4

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| envpool-batch | envpool | 16,659 | 116 | 1.00x |
| pufferlib-multiproc | pufferlib | 11,771 | 181 | 0.71x |
| gymnasium-async | gymnasium | 10,975 | 105 | 0.66x |
| sb3-subproc | stable-baselines3 | 10,010 | 123 | 0.60x |
| brax-jax | brax | 4,126 | 1 | 0.25x |
| pufferlib-serial | pufferlib | 1,583 | 14 | 0.10x |
| gymnasium-sync | gymnasium | 1,570 | 5 | 0.09x |
| sb3-dummy | stable-baselines3 | 1,540 | 8 | 0.09x |

## BipedalWalker-v3

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| envpool-batch | envpool | 52,036 | 201 | 1.00x |
| pufferlib-multiproc | pufferlib | 22,653 | 185 | 0.44x |
| gymnasium-async | gymnasium | 12,709 | 112 | 0.24x |
| sb3-subproc | stable-baselines3 | 11,158 | 72 | 0.21x |
| pufferlib-serial | pufferlib | 3,652 | 28 | 0.07x |
| gymnasium-sync | gymnasium | 3,623 | 27 | 0.07x |
| sb3-dummy | stable-baselines3 | 3,510 | 49 | 0.07x |

## CartPole-v1

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| pufferlib-multiproc | pufferlib | 624,358 | 10,959 | 1.00x |
| envpool-batch | envpool | 159,780 | 2,809 | 0.26x |
| pufferlib-serial | pufferlib | 77,756 | 423 | 0.12x |
| gymnasium-sync | gymnasium | 75,243 | 132 | 0.12x |
| sb3-dummy | stable-baselines3 | 55,346 | 123 | 0.09x |
| gymnasium-async | gymnasium | 24,506 | 111 | 0.04x |
| sb3-subproc | stable-baselines3 | 11,056 | 5,506 | 0.02x |

## Pendulum-v1

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| pufferlib-multiproc | pufferlib | 386,452 | 50,189 | 1.00x |
| envpool-batch | envpool | 152,417 | 26,549 | 0.39x |
| pufferlib-serial | pufferlib | 40,065 | 264 | 0.10x |
| gymnasium-sync | gymnasium | 39,684 | 177 | 0.10x |
| sb3-dummy | stable-baselines3 | 34,871 | 50 | 0.09x |
| gymnasium-async | gymnasium | 19,713 | 179 | 0.05x |
| sb3-subproc | stable-baselines3 | 16,030 | 264 | 0.04x |

## finance/Stocks-v0

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| pufferlib-serial | pufferlib | 113,368 | 529 | 1.00x |
| sb3-dummy | stable-baselines3 | 101,539 | 1,317 | 0.90x |
| gymnasium-sync | gymnasium | 95,843 | 28 | 0.85x |
| pufferlib-multiproc | pufferlib | 83,221 | 601 | 0.73x |
| gymnasium-async | gymnasium | 21,592 | 382 | 0.19x |
| sb3-subproc | stable-baselines3 | 17,935 | 72 | 0.16x |

## finance/TradingEnv-v0

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| pufferlib-multiproc | pufferlib | 24,907 | 102 | 1.00x |
| pufferlib-serial | pufferlib | 18,423 | 208 | 0.74x |
| gymnasium-sync | gymnasium | 14,543 | 66 | 0.58x |
| sb3-dummy | stable-baselines3 | 13,756 | 116 | 0.55x |
| sb3-subproc | stable-baselines3 | 12,558 | 542 | 0.50x |
| gymnasium-async | gymnasium | 11,187 | 41 | 0.45x |

## Relative throughput

| backend | ALE/MontezumaRevenge-v5 | ALE/Breakout-v5 | Humanoid-v4 | BipedalWalker-v3 | CartPole-v1 | Pendulum-v1 | finance/Stocks-v0 | finance/TradingEnv-v0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| brax-jax | n/a | n/a | 0.25x | n/a | n/a | n/a | n/a | n/a |
| envpool-batch | 0.90x | 0.90x | 1.00x | 1.00x | 0.26x | 0.39x | n/a | n/a |
| gymnasium-async | 0.61x | 0.53x | 0.66x | 0.24x | 0.04x | 0.05x | 0.19x | 0.45x |
| gymnasium-sync | 0.10x | 0.09x | 0.09x | 0.07x | 0.12x | 0.10x | 0.85x | 0.58x |
| pufferlib-multiproc | 1.00x | 1.00x | 0.71x | 0.44x | 1.00x | 1.00x | 0.73x | 1.00x |
| pufferlib-serial | 0.11x | 0.09x | 0.10x | 0.07x | 0.12x | 0.10x | 1.00x | 0.74x |
| sb3-dummy | 0.10x | 0.08x | 0.09x | 0.07x | 0.09x | 0.09x | 0.90x | 0.55x |
| sb3-subproc | 0.46x | 0.41x | 0.60x | 0.21x | 0.02x | 0.04x | 0.16x | 0.50x |

Best in each column is 1.00x.

## Throughput scaling on Humanoid-v4

| backend | 32 | 128 | 512 | 2048 |
| --- | --- | --- | --- | --- |
| brax-jax | 4,137 | 14,849 | 55,769 | 121,854 |
| envpool-batch | 17,467 | 32,030 | 52,171 | 53,749 |
| pufferlib-multiproc | 12,089 | 18,678 | 32,810 | 31,415 |

Environment steps per second at increasing parallelism.
