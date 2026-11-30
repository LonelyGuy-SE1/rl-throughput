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

## ALE/MontezumaRevenge-v5

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| pufferlib-multiproc | pufferlib | 14,413 | 253 | 1.00x |
| envpool-batch | envpool | 13,330 | 379 | 0.92x |
| gymnasium-async | gymnasium | 8,848 | 96 | 0.61x |
| sb3-subproc | stable-baselines3 | 6,931 | 100 | 0.48x |
| sb3-dummy | stable-baselines3 | 1,543 | 23 | 0.11x |
| pufferlib-serial | pufferlib | 1,537 | 8 | 0.11x |
| gymnasium-sync | gymnasium | 1,488 | 17 | 0.10x |

## ALE/Breakout-v5

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| pufferlib-multiproc | pufferlib | 19,035 | 29 | 1.00x |
| envpool-batch | envpool | 16,985 | 52 | 0.89x |
| gymnasium-async | gymnasium | 9,849 | 515 | 0.52x |
| sb3-subproc | stable-baselines3 | 7,961 | 96 | 0.42x |
| pufferlib-serial | pufferlib | 1,689 | 10 | 0.09x |
| sb3-dummy | stable-baselines3 | 1,626 | 20 | 0.09x |
| gymnasium-sync | gymnasium | 1,623 | 16 | 0.09x |

## Humanoid-v4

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

## BipedalWalker-v3

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| envpool-batch | envpool | 52,244 | 313 | 1.00x |
| pufferlib-multiproc | pufferlib | 22,721 | 239 | 0.43x |
| gymnasium-async | gymnasium | 12,796 | 90 | 0.24x |
| sb3-subproc | stable-baselines3 | 11,303 | 55 | 0.22x |
| sb3-dummy | stable-baselines3 | 3,667 | 34 | 0.07x |
| gymnasium-sync | gymnasium | 3,602 | 70 | 0.07x |
| pufferlib-serial | pufferlib | 3,536 | 96 | 0.07x |

## CartPole-v1

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| pufferlib-multiproc | pufferlib | 633,466 | 2,203 | 1.00x |
| envpool-batch | envpool | 130,398 | 739 | 0.21x |
| pufferlib-serial | pufferlib | 82,686 | 136 | 0.13x |
| gymnasium-sync | gymnasium | 80,166 | 331 | 0.13x |
| sb3-dummy | stable-baselines3 | 65,960 | 186 | 0.10x |
| gymnasium-async | gymnasium | 28,079 | 107 | 0.04x |
| sb3-subproc | stable-baselines3 | 19,398 | 86 | 0.03x |

## Pendulum-v1

| backend | family | steps/s | std | relative |
| --- | --- | --- | --- | --- |
| pufferlib-multiproc | pufferlib | 441,845 | 7,652 | 1.00x |
| envpool-batch | envpool | 175,402 | 6,267 | 0.40x |
| pufferlib-serial | pufferlib | 42,849 | 46 | 0.10x |
| gymnasium-sync | gymnasium | 41,842 | 688 | 0.09x |
| sb3-dummy | stable-baselines3 | 39,533 | 72 | 0.09x |
| gymnasium-async | gymnasium | 21,454 | 609 | 0.05x |
| sb3-subproc | stable-baselines3 | 17,045 | 736 | 0.04x |

## Relative throughput

| backend | ALE/MontezumaRevenge-v5 | ALE/Breakout-v5 | Humanoid-v4 | BipedalWalker-v3 | CartPole-v1 | Pendulum-v1 |
| --- | --- | --- | --- | --- | --- | --- |
| brax-jax | n/a | n/a | 0.30x | n/a | n/a | n/a |
| envpool-batch | 0.92x | 0.89x | 1.00x | 1.00x | 0.21x | 0.40x |
| gymnasium-async | 0.61x | 0.52x | 0.70x | 0.24x | 0.04x | 0.05x |
| gymnasium-sync | 0.10x | 0.09x | 0.11x | 0.07x | 0.13x | 0.09x |
| pufferlib-multiproc | 1.00x | 1.00x | 0.83x | 0.43x | 1.00x | 1.00x |
| pufferlib-serial | 0.11x | 0.09x | 0.11x | 0.07x | 0.13x | 0.10x |
| sb3-dummy | 0.11x | 0.09x | 0.11x | 0.07x | 0.10x | 0.09x |
| sb3-subproc | 0.48x | 0.42x | 0.65x | 0.22x | 0.03x | 0.04x |

Best in each column is 1.00x.

## Throughput scaling on Humanoid-v4

| backend | 32 | 128 | 512 | 2048 |
| --- | --- | --- | --- | --- |
| brax-jax | 4,072 | 15,307 | 55,374 | 117,881 |
| envpool-batch | 17,380 | 32,023 | 38,436 | 41,001 |
| pufferlib-multiproc | 11,954 | 18,502 | 21,183 | 22,758 |

Environment steps per second at increasing parallelism.
