# Posting copy

Canonical URL: https://www.lonelyguy.tech/articles/2026-12-01-rl-throughput
Repo: https://github.com/LonelyGuy-SE1/rl-throughput
Cover: https://www.lonelyguy.tech/assets/rl-throughput/cover.png

## X thread (@lonelyguyse1)

1/
I benchmarked 8 RL environment vectorization backends across 8 environments, including two trading sims.

On the stock trading one, every parallel backend lost to a single process.

1 process: 113,368 steps/s
16 workers: 83,221
Gymnasium async: 21,592

2/
A 5.2x spread on identical hardware, on an environment that steps in about 9 microseconds.

The cost of handing work to another process is larger than the work being handed off. Parallelism is a trade, not a free win.

3/
The usual advice comes from Atari and MuJoCo benchmarks. Those are the two easy cases.

On CartPole the same process pool that lost on trading wins by 8x.
On BipedalWalker, EnvPool's C++ batching wins by 2.3x.

Same backends. Opposite answers.

4/
The GPU result flips with batch size too.

Brax on an L4, Humanoid:
32 envs: 4,137 steps/s, last place
2048 envs: 121,854 steps/s, 2.3x ahead of EnvPool

Benchmark a GPU backend at 32 envs and you have benchmarked your batch size.

5/
What I would actually do:

Expensive step (physics, rendering): batching backend, EnvPool.
Thousands of cheap envs: GPU native, Brax.
Trading or portfolio sims on a pandas frame: test the single process path first.

6/
Full write-up with all 8 backends across 8 environments, plus the repo (19 tests, reproducible on Modal):

https://www.lonelyguy.tech/articles/2026-12-01-rl-throughput

https://github.com/LonelyGuy-SE1/rl-throughput

## LinkedIn

I benchmarked eight RL environment vectorization backends across eight environments, including two trading simulations, on the same GPU container with the same dependency set.

The result that surprised me: on a stock trading environment, every parallel backend finished behind a single process. One process hit 113,368 environment steps per second. Sixteen worker processes managed 83,221. Gymnasium's async vectorizer, the default in a lot of RL code, managed 21,592.

The step in that environment takes about nine microseconds. The overhead of moving work across a process boundary is larger than the work being moved.

The same backends give opposite answers elsewhere. On CartPole the process pool wins by 8x over serial. On BipedalWalker, EnvPool's C++ batching beats PufferLib by 2.3x. And on Humanoid, a GPU-native backend (Brax) goes from last place at 32 environments to 2.3x ahead of everything at 2048.

The practical takeaway: the "fastest vectorizer" is a property of your environment, not of the library. If you are building RL for trading, portfolio allocation, or anything else stepping through a pandas frame, test the single process path before adding workers. You are plumbing bound, not compute bound.

Write-up: https://www.lonelyguy.tech/articles/2026-12-01-rl-throughput
Code: https://github.com/LonelyGuy-SE1/rl-throughput

## Hacker News

Title: Parallel environments made my trading sim 27% slower
URL: https://www.lonelyguy.tech/articles/2026-12-01-rl-throughput

## Reddit (r/reinforcementlearning)

Title: I benchmarked 8 env vectorization backends across 8 envs. On a trading env, every parallel backend lost to a single process.

Body: link to canonical URL, plus one paragraph on method (32 envs, 3x3s windows, one container, same dependency set) and the scaling table.
