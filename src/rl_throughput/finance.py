import numpy as np
import pandas as pd

ROWS = 2000
WINDOW = 30


def ohlcv(rows: int = ROWS, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0004, 0.011, rows)
    close = 100 * np.exp(np.cumsum(steps))
    spread = np.abs(rng.normal(0.0, 0.004, rows)) + 0.001
    open_ = np.concatenate([[close[0]], close[:-1]])
    volume = rng.integers(1_000_000, 9_000_000, rows).astype(float)
    return pd.DataFrame(
        {
            "Date": pd.date_range("2010-01-01", periods=rows, freq="D"),
            "Open": open_,
            "High": close * (1 + spread),
            "Low": close * (1 - spread),
            "Close": close,
            "Volume": volume,
        }
    )


def stock_trading():
    from gym_anytrading.envs import StocksEnv

    df = ohlcv()
    return StocksEnv(df=df, window_size=WINDOW, frame_bound=(WINDOW, len(df) - 1))


def portfolio_trading():
    from gym_trading_env.environments import TradingEnv

    df = ohlcv().rename(columns=str.lower).set_index("date")
    return TradingEnv(df=df, positions=[-1, 0, 1], render_mode=None, verbose=0)
