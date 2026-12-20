"""Shadow paper portfolios for the edge programme's 'promising but unvalidated' daily strategies
(docs/edge/RESULTS.md). This is the untouched forward test: only days from START onwards count.

Each run rebuilds the daily panel from the scanner's own 1d candles, runs the SAME lab code used in
research (tools/edge/lab.py: signals, sizing, costs), and appends any newly completed day to
state/portfolio_shadow.csv (append-only). Funding uses the conservative default (0.01%/8h on every
position) because live funding history is not in the panel.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, STATE_DIR

sys.path.insert(0, str(ROOT / "tools" / "edge"))
import lab as L  # noqa: E402

START = "2026-12-21"
STRATS = {   # name: (family, params, regime filter) - fixed before the forward test began
    "tsmom30_1d": ("tsmom", {"L": 30}, None),
    "volbreak_1d": ("volbreak", {"k": 1.5, "H": 10}, None),
    "volbreak_bull_1d": ("volbreak", {"k": 1.5, "H": 10}, "bull_longs"),
    "squeeze_1d": ("squeeze", {"p": 0.2, "N": 20}, None),
}
COLS = ["date", "strategy", "net", "gross", "cost", "turnover", "positions"]
LEDGER = "portfolio_shadow.csv"


def build_panel(daily_frames):
    cols = {k: {} for k in ("open", "high", "low", "close", "volume", "quote_volume")}
    for sym, df in daily_frames.items():
        if df is None or len(df) < 60:
            continue
        for k in ("open", "high", "low", "close", "volume"):
            cols[k][sym] = df[k]
        cols["quote_volume"][sym] = df["volume"] * df["close"]
    P = {k: pd.DataFrame(v).sort_index() for k, v in cols.items()}
    full = pd.date_range(P["close"].index.min(), P["close"].index.max(), freq="1D")
    return {k: v.reindex(full) for k, v in P.items()}


def context(P):
    liq = P["quote_volume"].rolling(30, min_periods=20).median()
    ctx = {"tf": "1d", "bars_per_day": 1, "ppy": 365, "vol_win": 30, "bars_per_week": 7,
           "elig": L.universe(P, liq, 50, min_hist=200), "slip": L.slippage_from_liq(liq),
           "funding_bar": pd.DataFrame(index=P["close"].index), "funding_default": 0.0003}
    btc = P["close"].get("BTCUSDT")
    if btc is None:
        btc = P["close"].iloc[:, 0]
    s50, s200 = btc.rolling(50).mean(), btc.rolling(200).mean()
    reg = pd.Series(np.where((btc > s200) & (s50 > s200), "bull", np.where((btc < s200) & (s50 < s200), "bear", "sideways")), index=btc.index)
    vol = np.log(btc).diff().rolling(30).std()
    hv = vol > vol.rolling(365, min_periods=180).quantile(0.8)
    ctx["btc_regime"], ctx["btc_highvol"] = reg.shift(1), hv.shift(1)   # known after the daily close
    return ctx


def update(daily_frames, store_root=STATE_DIR):
    """daily_frames: {'BTCUSDT': df, ...} of CLOSED daily candles. Returns newly recorded rows."""
    P = build_panel(daily_frames)
    if "BTCUSDT" not in P["close"].columns or len(P["close"]) < 250:
        return []
    ctx = context(P)
    path = Path(store_root) / LEDGER
    done = set()
    if path.exists():
        with open(path, newline="") as f:
            done = {(r["date"], r["strategy"]) for r in csv.DictReader(f)}
    new = []
    for name, (fam, prm, which) in STRATS.items():
        sig = L.signals(fam, P, prm, ctx)
        if which:
            sig = L.apply_regime(sig, ctx, which)
        bt = L.backtest(sig, P, ctx)
        # net[t] = open(t) -> open(t+1): complete only once day t+1 has opened, i.e. all but the last bar
        for t in bt["net"].index[:-1]:
            d = str(t.date())
            if d < START or (d, name) in done:
                continue
            new.append({"date": d, "strategy": name, "net": round(float(bt["net"][t]), 6),
                        "gross": round(float(bt["gross"][t]), 6), "cost": round(float(bt["cost"][t]), 6),
                        "turnover": round(float(bt["turnover"][t]), 4), "positions": int((bt["pos"].loc[t] != 0).sum())})
    if new:
        write_header = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            if write_header:
                w.writeheader()
            w.writerows(sorted(new, key=lambda r: (r["date"], r["strategy"])))
    return new


def summary(store_root=STATE_DIR):
    path = Path(store_root) / LEDGER
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    out = {}
    for name, g in df.groupby("strategy"):
        x = g.sort_values("date")["net"]
        days = len(x)
        sh = L.sharpe(x, 365) if days > 10 else float("nan")
        p, ci = L.block_boot_p(x, 7) if days >= 21 else (float("nan"), (float("nan"), float("nan")))
        out[name] = {"days": days, "total": float(x.sum()), "sharpe": sh, "max_dd": L.max_dd(x),
                     "cost_share": float(g["cost"].sum() / abs(g["gross"].sum())) if g["gross"].sum() else float("nan"),
                     "avg_positions": float(g["positions"].mean()), "p_mean_le_0": p, "ci_daily_mean": ci}
    return out
