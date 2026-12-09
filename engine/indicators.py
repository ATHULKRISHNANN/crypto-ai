import numpy as np
import pandas as pd


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def bb_width(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.Series:
    mid = close.rolling(n).mean()
    sd = close.rolling(n).std()
    return (2 * k * sd) / mid


def rolling_pct_rank(s: pd.Series, n: int) -> pd.Series:
    """Percentile of the current value within the previous n values (0 = lowest)."""
    return s.rolling(n).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)


def add_indicators(df: pd.DataFrame, a: dict) -> pd.DataFrame:
    df = df.copy()
    df["ema20"] = ema(df["close"], 20)
    df["ema50"] = ema(df["close"], 50)
    df["ema200"] = ema(df["close"], 200)
    df["rsi"] = rsi(df["close"], 14)
    df["atr"] = atr(df, a["atr_period"])
    df["vol_sma"] = df["volume"].rolling(a["volume_sma"]).mean()
    df["bbw"] = bb_width(df["close"])
    df["bbw_pct"] = rolling_pct_rank(df["bbw"], a["squeeze_lookback"])
    return df


def btc_regime(btc_daily: pd.DataFrame) -> pd.Series:
    """+1 bull, -1 bear, 0 neutral, indexed by daily timestamp (known at that day's close)."""
    c = btc_daily["close"]
    e50, e200 = ema(c, 50), ema(c, 200)
    reg = np.where((c > e200) & (e50 > e200), 1, np.where((c < e200) & (e50 < e200), -1, 0))
    return pd.Series(reg, index=btc_daily.index, name="btc_regime")
