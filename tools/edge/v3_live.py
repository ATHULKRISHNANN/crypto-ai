"""Live builders for cycle-3 paper-only forward shadows (used by engine/shadow_v2 through strategies/registry.yaml).

combo_live = H3-3 construction (tools/edge/v3_features_combo.combo_weights) on the live daily panel, with the
7-day funding feature taken from OKX USDT-swap funding history (public endpoint; GitHub runners can reach OKX,
not Binance futures). Research used Binance funding: this is a documented live approximation. Coins without an
OKX perpetual have no funding and are excluded, exactly as coins without funding were excluded in research.
If the funding fetch fails the builder raises, and shadow_v2 keeps the previous weights and records the error."""
import time

import numpy as np
import pandas as pd


def okx_funding_daily(symbols, index, days=12):
    import ccxt
    ex = ccxt.okx({"enableRateLimit": True})
    since = int((pd.Timestamp(index[-1]) - pd.Timedelta(days=days)).timestamp() * 1000)
    out = {}
    for s in symbols:
        base = s[:-4] if s.endswith("USDT") else s
        try:
            rows = ex.fetch_funding_rate_history(f"{base}/USDT:USDT", since=since, limit=100)
        except Exception:
            continue
        if rows:
            f = pd.Series({pd.Timestamp(r["timestamp"], unit="ms"): float(r["fundingRate"]) for r in rows})
            out[s] = f.groupby(f.index.normalize()).sum()
        time.sleep(0.1)
    F = pd.DataFrame(out).reindex(index)
    return F


def combo_live(D, params=None):
    from tools.edge import v2_lowfreq as V
    from tools.edge.v3_features_combo import combo_weights
    D = dict(D)
    E = V.elig(D, 25)
    names = list(E.columns[E.iloc[-30:].any()])
    F = okx_funding_daily(names, D["close"].index)
    if F.notna().sum().sum() == 0:
        raise RuntimeError("no OKX funding data returned")
    D["funding"] = F.reindex(columns=D["close"].columns)
    return combo_weights(D)
