"""Synthetic daily panel for research tests (no network)."""
import numpy as np
import pandas as pd


def derived(D):
    liq = D["quote_volume"].rolling(30, min_periods=20).median()
    ok = D["close"].notna()
    cnt = ok.cumsum()
    return {"liq": liq, "hist": cnt - cnt.where(~ok).ffill().fillna(0),
            "vol": np.log(D["close"]).diff().rolling(30, min_periods=20).std()}


def synthetic_D(n=500, k=25, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="1D")
    cols = [f"C{i}USDT" for i in range(k)]
    c = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.04, (n, k)), axis=0)), index=idx, columns=cols)
    qv = pd.DataFrame(rng.lognormal(17, 1, (n, k)), index=idx, columns=cols)
    D = {"close": c, "open": c.shift(1).fillna(c), "quote_volume": qv, "tb_quote": qv * rng.uniform(0.4, 0.6, (n, k))}
    D.update(derived(D))
    return D
