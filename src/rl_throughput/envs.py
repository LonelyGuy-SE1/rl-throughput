import gymnasium as gym


def register_atari() -> None:
    import ale_py

    gym.register_envs(ale_py)


def gym_creator(env_id: str):
    def create():
        register_atari()
        return gym.make(env_id)

    return create


def puffer_creator(env_id: str):
    import pufferlib.emulation

    def create(buf=None, **kwargs):
        register_atari()
        env = gym.make(env_id)
        if buf is None:
            return pufferlib.emulation.GymnasiumPufferEnv(env=env)
        return pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf)

    return create


def envpool_name(env_id: str) -> str:
    return env_id.split("/", 1)[-1]
