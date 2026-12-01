import gymnasium as gym

STOCK_TRADING = "finance/Stocks-v0"
PORTFOLIO_TRADING = "finance/TradingEnv-v0"


def register_atari() -> None:
    import ale_py

    gym.register_envs(ale_py)


def make_env(env_id: str):
    register_atari()
    if env_id == STOCK_TRADING:
        from .finance import stock_trading

        return stock_trading()
    if env_id == PORTFOLIO_TRADING:
        from .finance import portfolio_trading

        return portfolio_trading()
    return gym.make(env_id)


def gym_creator(env_id: str):
    def create():
        return make_env(env_id)

    return create


def puffer_creator(env_id: str):
    import pufferlib.emulation

    def create(buf=None, **kwargs):
        env = make_env(env_id)
        if buf is None:
            return pufferlib.emulation.GymnasiumPufferEnv(env=env)
        return pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf)

    return create


def envpool_name(env_id: str) -> str:
    return env_id.split("/", 1)[-1]
