"""Shared helpers for the v2 research programme (docs/edge/PROTOCOL_v2.md)."""
import csv
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REGISTRY = Path("docs/edge/registry_v2.csv")
COLS = ["run", "section", "strategy", "params", "period", "sharpe", "gross_sharpe", "breakeven_bps",
        "p_boot", "p_perm", "alpha_t", "sharpe_2x", "y2024", "y2025", "passed", "note"]
PERIODS = {"dev": ("2019-01-01", "2023-12-31"), "val": ("2024-01-01", "2025-12-31"),
           "test": ("2026-01-01", "2026-12-19")}
# Binance USD-M futures VIP0 (2026 fee page): maker 0.02%, taker 0.05%; spot 0.10%.
FEE_MAKER, FEE_TAKER, FEE_SPOT = 0.0002, 0.0005, 0.0010


def registry_append(rows):
    new = not REGISTRY.exists()
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    run = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    with REGISTRY.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            r = {k: (round(v, 4) if isinstance(v, float) and math.isfinite(v) else v) for k, v in r.items()}
            w.writerow({"run": run, **r})


def sharpe(x, ppy=365):
    x = pd.Series(x).dropna()
    sd = x.std()
    return float(x.mean() / sd * math.sqrt(ppy)) if len(x) > 10 and sd > 0 else float("nan")


def yearly_sharpe(daily):
    return {int(y): round(sharpe(g), 2) for y, g in daily.groupby(daily.index.year) if len(g) > 30}


def alpha_t(strat, bench, lags=7):
    """OLS of daily strategy returns on a benchmark with Newey-West SEs. Returns (alpha_ann, beta, t_alpha)."""
    d = pd.concat([strat, bench], axis=1).dropna()
    if len(d) < 60:
        return float("nan"), float("nan"), float("nan")
    y, x = d.iloc[:, 0].values, d.iloc[:, 1].values
    X = np.column_stack([np.ones_like(x), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    n = len(y)
    S = (X * e[:, None]).T @ (X * e[:, None]) / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        G = (X[k:] * e[k:, None]).T @ (X[:-k] * e[:-k, None]) / n
        S += w * (G + G.T)
    XtX = np.linalg.inv(X.T @ X / n)
    V = XtX @ S @ XtX / n
    return float(b[0] * 365), float(b[1]), float(b[0] / math.sqrt(V[0, 0]))


def block_boot_p(x, block=7, n=2000, seed=1):
    x = pd.Series(x).dropna().values
    if len(x) < 3 * block:
        return float("nan")
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(x) / block))
    starts = rng.integers(0, len(x) - block, size=(n, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :len(x)]
    means = x[idx].mean(axis=1) - x.mean()
    return float((means >= x.mean()).mean())


def bh(p, q=0.10):
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    out = np.zeros(len(p), bool)
    m = ok.sum()
    if not m:
        return out
    order = np.argsort(np.where(ok, p, np.inf))
    thr = q * np.arange(1, len(p) + 1) / m
    passed = np.where(np.where(ok, p, np.inf)[order] <= thr)[0]
    if len(passed):
        out[order[:passed.max() + 1]] = True
    return out & ok


# ------------------------------------------------------------------ weight-based daily engine
def backtest_weights(W, opn, slip, funding=None, fee=FEE_TAKER, cost_mult=1.0, funding_default=0.0003):
    """W: target weights decided at the close of day t (index t). Held over open(t+1)->open(t+2).
    Costs: |dw| * (fee + slip) on every change; funding: +w pays funding (per day sum); missing funding on a
    held perp position charged `funding_default` per day of |w| (conservative). Delisting: position stops
    earning when the price series ends; exit charged 2% slippage."""
    W = W.reindex_like(opn).fillna(0.0)
    pos = W.shift(1).fillna(0.0)                       # held over bar t (open t -> open t+1)
    ret = opn.shift(-1) / opn - 1
    alive = ret.notna()
    dead = pos.ne(0) & ~alive & opn.notna()
    pos = pos.where(alive, 0.0)
    gross = (pos * ret.fillna(0.0)).sum(axis=1)
    turn = (pos - pos.shift(1).fillna(0.0)).abs()
    s = slip.reindex_like(pos).fillna(0.003)
    cost = (turn * (fee + s)).sum(axis=1) + (dead * W.shift(2).abs().fillna(0) * 0.02).sum(axis=1)
    fc = pd.Series(0.0, index=pos.index)
    if funding is not None:
        f = funding.reindex_like(pos)
        fc = (pos * f.fillna(0.0)).sum(axis=1) + (pos.abs() * f.isna() * funding_default).sum(axis=1)
    # cost stress multiplies TRANSACTION costs only; funding is a measured cash flow (doubling it would also
    # double funding RECEIVED and flatter carry-like strategies) - corrected in cycle 3
    net = gross - cost * cost_mult - fc
    return {"net": net, "gross": gross, "cost": cost + fc, "fees_slip": cost, "funding": fc,
            "turnover": turn.sum(axis=1), "pos": pos, "contrib": (pos * ret.fillna(0.0)).sum()}


def buffered(target, rebal_mask, buffer=0.25):
    """Apply targets only on rebalance days, and only for coins whose weight moved by more than `buffer` x
    target (or that must be closed). Turnover reduction without look-ahead."""
    T = target.reindex(columns=target.columns).fillna(0.0).values
    R = rebal_mask.values
    out = np.zeros_like(T)
    cur = np.zeros(T.shape[1])
    for t in range(len(T)):
        if R[t]:
            tg = T[t]
            move = np.abs(tg - cur) > buffer * np.abs(tg)
            move |= (tg == 0) & (cur != 0)
            cur = np.where(move, tg, cur)
        out[t] = cur
    return pd.DataFrame(out, index=target.index, columns=target.columns)


def summarise(bt, period, bench=None):
    a, b = PERIODS[period] if isinstance(period, str) else period
    n = bt["net"].loc[a:b]
    out = {"sharpe": sharpe(n), "gross_sharpe": sharpe(bt["gross"].loc[a:b]),
           "ann_ret": float(n.mean() * 365), "ann_vol": float(n.std() * math.sqrt(365)),
           "mdd": float((n.cumsum() - n.cumsum().cummax()).min()),
           "turnover_per_day": float(bt["turnover"].loc[a:b].mean()),
           "fees_slip_ann": float(bt["fees_slip"].loc[a:b].mean() * 365),
           "funding_ann": float(bt["funding"].loc[a:b].mean() * 365),
           "by_year": yearly_sharpe(n)}
    g = bt["gross"].loc[a:b].sum()
    tv = bt["turnover"].loc[a:b].sum()
    out["breakeven_bps"] = float(1e4 * (g - bt["funding"].loc[a:b].sum()) / tv) if tv > 0 else float("nan")
    if bench is not None:
        out["alpha_ann"], out["beta"], out["alpha_t"] = alpha_t(n, bench.loc[a:b])
    return out


def deflated_sharpe(daily, sr_trials_ann, n_trials, ppy=365):
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio: probability that the true Sharpe exceeds the
    expected maximum Sharpe of n_trials unskilled strategies. sr_trials_ann: annual Sharpes of the trials
    (their variance estimates the dispersion of SR under search)."""
    from scipy.stats import norm, skew, kurtosis
    x = pd.Series(daily).dropna().values
    T = len(x)
    if T < 60 or np.std(x) == 0:
        return float("nan")
    sr = x.mean() / x.std()
    v = np.nanvar(np.asarray(sr_trials_ann, float) / math.sqrt(ppy))
    g = 0.5772156649
    sr0 = math.sqrt(max(v, 1e-12)) * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * math.e)))
    sk, ku = skew(x), kurtosis(x, fisher=False)
    den = math.sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr ** 2, 1e-12))
    return float(norm.cdf((sr - sr0) * math.sqrt(T - 1) / den))


def registry_replace(section, rows):
    """Idempotent: re-running the same deterministic experiment replaces its rows instead of duplicating them."""
    if REGISTRY.exists():
        old = list(csv.DictReader(REGISTRY.open()))
        keep = [r for r in old if r.get("section") != section]
        with REGISTRY.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(keep)
    registry_append(rows)
