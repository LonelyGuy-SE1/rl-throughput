import gymnasium as gym

BRAX_ENVS = {
    "Humanoid-v4": "humanoid",
    "Pendulum-v1": "pendulum",
}


class BraxVec:
    def __init__(self, env_id: str, num_envs: int, seed: int):
        import brax.envs
        import jax

        self.env = brax.envs.create(BRAX_ENVS[env_id])
        self.num_envs = num_envs
        self.single_action_space = gym.spaces.Box(
            -1.0, 1.0, (self.env.action_size,), dtype="float32"
        )
        self.keys = jax.random.split(jax.random.PRNGKey(seed), num_envs)
        self._reset = jax.jit(jax.vmap(self.env.reset))
        self._step = jax.jit(jax.vmap(self.env.step))
        self.state = self._reset(self.keys)

    def reset(self):
        self.state = self._reset(self.keys)
        return self.state.obs

    def step(self, actions):
        import jax.numpy as jnp

        self.state = self._step(self.state, jnp.asarray(actions))
        return self.state.obs

    def close(self) -> None:
        pass
