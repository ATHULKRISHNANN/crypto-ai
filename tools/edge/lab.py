"""Edge research lab: portfolio backtests of the pre-registered strategy families (docs/edge/PROTOCOL.md).

Engine: decisions at bar close t -> positions held over bar t+1 (open-to-open). Costs charged on every
change of position (fee + liquidity-tiered slippage), funding by side, delisted pairs force-closed with
2% extra slippage. Everything is vectorised over a (time x symbol) panel.
"""
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

BARS_PER_YEAR = {"1d": 365, "4h": 365 * 6, "1h": 365 * 24}
FEE = 0.0005
DELIST_SLIP = 0.02


# ----------------------------------------------------------------------------------------- data
def load_panel(root, tf, symbols=None, start="2018-06-01"):
    d = Path(root) / f"spot_{tf}"
    files = sorted(d.glob("*.csv.gz"))
    if symbols is not None:
        files = [f for f in files if f.name[:-7] in symbols]
    cols = {k: {} for k in ("open", "high", "low", "close", "volume", "quote_volume")}
    for f in files:
        df = pd.read_csv(f, index_col=0, parse_dates=True)
        df = df[df.index >= start]
        if len(df) < 50:
            continue
        s = f.name[:-7]
        for k in cols:
            cols[k][s] = df[k]
    P = {k: pd.DataFrame(v).sort_index().astype("float32") for k, v in cols.items()}
    full = pd.date_range(P["close"].index.min(), P["close"].index.max(), freq={"1d": "1D", "4h": "4h", "1h": "1h"}[tf])
    return {k: v.reindex(full) for k, v in P.items()}


def load_funding(root, symbols, index):
    """Funding paid per bar by a +1 position (sum of 8h rates whose timestamp falls inside the bar)."""
    out = {}
    for s in symbols:
        p = Path(root) / "funding" / f"{s}.csv.gz"
        if not p.exists():
            continue
        f = pd.read_csv(p, index_col=0, parse_dates=True)["rate"]
        b = f.groupby(index[index.searchsorted(f.index, side="right") - 1].where(f.index >= index[0])).sum()
        out[s] = b.reindex(index).fillna(0.0)
    return pd.DataFrame(out).reindex(index)


def daily_liquidity(root, symbols):
    """Trailing 30-day median daily quote volume (known at the day's close)."""
    q = {}
    for s in symbols:
        p = Path(root) / "spot_1d" / f"{s}.csv.gz"
        if p.exists():
            q[s] = pd.read_csv(p, index_col=0, parse_dates=True)["quote_volume"]
    return pd.DataFrame(q).sort_index().rolling(30, min_periods=20).median()


def slippage_from_liq(liq):
    v = liq.values
    s = np.where(v >= 1e9, 0.0002, np.where(v >= 2e8, 0.0004, np.where(v >= 5e7, 0.0008,
                 np.where(v >= 1e7, 0.0015, 0.003))))
    s = np.where(np.isfinite(v), s, 0.003)
    return pd.DataFrame(s, index=liq.index, columns=liq.columns)


def to_bars(daily, index):
    """Daily frame -> bar frame, using the PREVIOUS day's value (known before the bar opens)."""
    d = daily.copy()
    d.index = d.index + pd.Timedelta(days=1)
    return d.reindex(index, method="ffill")


def universe(P, liq_bars, top_n, min_hist):
    ok = P["close"].notna()
    cnt = ok.cumsum()
    hist = cnt - cnt.where(~ok).ffill().fillna(0)          # consecutive bars; a gap (e.g. a relisted ticker) resets it
    rank = liq_bars.rank(axis=1, ascending=False)
    elig = (rank <= top_n) & (hist >= min_hist) & P["close"].notna()
    return elig.reindex(columns=P["close"].columns).fillna(False)


# ----------------------------------------------------------------------------------------- indicators
def sma(x, n):
    return x.rolling(n, min_periods=n).mean()


def atr(P, n=14):
    pc = P["close"].shift(1)
    tr = pd.concat([(P["high"] - P["low"]), (P["high"] - pc).abs(), (P["low"] - pc).abs()]).groupby(level=0).max()
    tr = tr.reindex(P["close"].index)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def hold_signal(entry, exit_mask=None, hold=None):
    """Turn entry pulses (+1/-1/0) into positions held until exit_mask (per direction) or `hold` bars."""
    e = entry.values
    out = np.zeros_like(e, dtype=float)
    ex_l = exit_mask[0].values if exit_mask is not None else None
    ex_s = exit_mask[1].values if exit_mask is not None else None
    T, N = e.shape
    for j in range(N):
        pos, age = 0.0, 0
        col = e[:, j]
        for t in range(T):
            if pos != 0:
                age += 1
                done = (hold is not None and age >= hold)
                if ex_l is not None:
                    done = done or (pos > 0 and ex_l[t, j]) or (pos < 0 and ex_s[t, j])
                if done:
                    pos, age = 0.0, 0
            if pos == 0 and col[t] != 0 and np.isfinite(col[t]):
                pos, age = float(col[t]), 0
            out[t, j] = pos
    return pd.DataFrame(out, index=entry.index, columns=entry.columns)


# ----------------------------------------------------------------------------------------- strategies
def signals(fam, P, prm, ctx):
    c, h, l, v = P["close"], P["high"], P["low"], P["volume"]
    z0 = c * 0.0
    if fam == "trend":
        s = np.sign(c - sma(c, prm["n"]))
        return s.clip(lower=0) if prm.get("long_only") else s
    if fam == "tsmom":
        return np.sign(c / c.shift(prm["L"]) - 1)
    if fam == "meanrev":
        m, sd = sma(c, prm["L"]), c.rolling(prm["L"]).std()
        z = (c - m) / sd
        ent = z0.mask(z < -prm["k"], 1.0).mask(z > prm["k"], -1.0)
        back = z.abs() < 0.5
        return hold_signal(ent, (back, back), hold=2 * prm["L"])
    if fam == "volbreak":
        a = atr(P).shift(1)
        ent = z0.mask(c > c.shift(1) + prm["k"] * a, 1.0).mask(c < c.shift(1) - prm["k"] * a, -1.0)
        return hold_signal(ent, None, hold=prm["H"])
    if fam == "squeeze":
        bw = (c.rolling(20).std() * 4) / sma(c, 20)
        pct = bw.rolling(120, min_periods=60).rank(pct=True)
        hi, lo = h.rolling(prm["N"]).max().shift(1), l.rolling(prm["N"]).min().shift(1)
        sq = pct.shift(1) <= prm["p"]
        ent = z0.mask(sq & (c > hi), 1.0).mask(sq & (c < lo), -1.0)
        n2 = prm["N"] // 2
        return hold_signal(ent, (c < l.rolling(n2).min().shift(1), c > h.rolling(n2).max().shift(1)))
    if fam == "srrev":
        lo, hi = l.rolling(prm["N"]).min().shift(1), h.rolling(prm["N"]).max().shift(1)
        ent = z0.mask((l < lo) & (c > lo), 1.0).mask((h > hi) & (c < hi), -1.0)
        return hold_signal(ent, None, hold=prm["H"])
    if fam == "pullback":
        s50, s200 = sma(c, 50), sma(c, 200)
        up, dn = (s50 > s200) & (c > s200), (s50 < s200) & (c < s200)
        r3 = rsi(c, 3)
        ent = z0.mask(up & (r3 < prm["r"]), 1.0).mask(dn & (r3 > 100 - prm["r"]), -1.0)
        s5 = sma(c, 5)
        return hold_signal(ent, (c > s5, c < s5), hold=10)
    if fam == "volbo":
        hi, lo = h.rolling(prm["N"]).max().shift(1), l.rolling(prm["N"]).min().shift(1)
        vr = v / sma(v, 20).shift(1)
        ent = z0.mask((c > hi) & (vr > prm["m"]), 1.0).mask((c < lo) & (vr > prm["m"]), -1.0)
        n2 = prm["N"] // 2
        return hold_signal(ent, (c < l.rolling(n2).min().shift(1), c > h.rolling(n2).max().shift(1)))
    if fam == "rsbtc":
        btc = c["BTCUSDT"]
        ratio = c.div(btc, axis=0)
        s = np.sign(ratio / sma(ratio, prm["n"]) - 1)
        s["BTCUSDT"] = 0.0
        return s
    if fam == "xsmom":
        r = c.shift(1) / c.shift(1 + prm["L"]) - 1
        r = r.where(ctx["elig"])
        rk = r.rank(axis=1, pct=True)
        s = z0.mask(rk >= 1 - prm["q"], 1.0).mask(rk <= prm["q"], -1.0)
        step = ctx["bars_per_week"]
        keep = pd.Series(np.arange(len(s)) % step == 0, index=s.index)
        return s.where(keep, np.nan).ffill().fillna(0.0)
    if fam == "funding":
        f = ctx["funding_daily"].reindex(columns=c.columns)
        if prm["kind"] == "carry":
            f7 = f.rolling(7, min_periods=5).sum().where(ctx["elig"])
            rk = f7.rank(axis=1, pct=True)
            return z0.mask(rk >= 1 - prm["q"], -1.0).mask(rk <= prm["q"], 1.0)
        f3 = f.rolling(3, min_periods=3).sum()
        hi = f3.rolling(365, min_periods=90).quantile(0.95).shift(1)
        lo = f3.rolling(365, min_periods=90).quantile(0.05).shift(1)
        return z0.mask(f3 > hi, -1.0).mask(f3 < lo, 1.0)
    if fam == "htf":
        wk = c.resample("W-SUN").last()
        if prm["kind"] == "sma10w":
            sw = np.sign(wk - wk.rolling(10).mean())
        else:
            hiw, low = wk.rolling(20).max().shift(1), wk.rolling(20).min().shift(1)
            sw = pd.DataFrame(np.nan, index=wk.index, columns=wk.columns).mask(wk > hiw, 1.0).mask(wk < low, -1.0).ffill()
        return sw.reindex(c.index, method="ffill").shift(0).fillna(0.0)   # weekly value known at Sunday close
    raise ValueError(fam)


def apply_regime(s, ctx, which):
    if which is None:
        return s
    reg = ctx["btc_regime"].reindex(s.index).ffill()
    if which == "bear_shorts":
        return s.clip(upper=0).where(reg == "bear", 0.0)
    if which == "bull_longs":
        return s.clip(lower=0).where(reg == "bull", 0.0)
    if which == "highvol":
        hv = ctx["btc_highvol"].reindex(s.index).ffill().fillna(False)
        return s.where(hv, 0.0)
    raise ValueError(which)


# ----------------------------------------------------------------------------------------- portfolio engine
def backtest(sig, P, ctx, cost_mult=1.0, max_slots=10):
    """sig: desired direction per bar (decided at close). Returns dict of bar series + trades."""
    c, o = P["close"], P["open"]
    elig = ctx["elig"]
    s = sig.reindex_like(c).fillna(0.0).where(elig, 0.0)
    vol = (np.log(c).diff().rolling(ctx["vol_win"], min_periods=ctx["vol_win"] // 2).std())
    ref = vol.median(axis=1)
    w = s.mul(1.0, axis=0).div(vol).mul(ref, axis=0)
    w = w.replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-3, 3)
    n_act = (s != 0).sum(axis=1).clip(lower=max_slots)
    w = w.div(n_act, axis=0)
    pos = w.shift(1).fillna(0.0)                                 # decided at close t -> held over bar t+1
    nxt = o.shift(-1)
    ret = (nxt / o - 1)                                          # open(t) -> open(t+1)
    alive = ret.notna()
    # forced exit when a pair stops trading (delisting / gap): no return, extra slippage on the way out
    dead = pos.ne(0) & ~alive
    pos = pos.where(alive, 0.0)
    gross = (pos * ret.fillna(0.0)).sum(axis=1)
    slip = ctx["slip"].reindex(index=pos.index, columns=pos.columns).fillna(0.003)
    turn = (pos - pos.shift(1).fillna(0.0)).abs()
    cost = (turn * (FEE + slip) * cost_mult).sum(axis=1) + (dead * pos.shift(1).abs().fillna(0) * DELIST_SLIP).sum(axis=1)
    fund = ctx["funding_bar"].reindex(index=pos.index, columns=pos.columns)
    fund_cost = (pos * fund.fillna(0.0)).sum(axis=1)
    missing = fund.isna() & pos.ne(0)
    fund_cost += (pos.abs() * missing * ctx["funding_default"]).sum(axis=1)
    net = gross - cost - fund_cost * cost_mult
    contrib = (pos * ret.fillna(0.0)).sum()
    return {"net": net, "gross": gross, "cost": cost + fund_cost * cost_mult, "pos": pos,
            "turnover": turn.sum(axis=1), "contrib": contrib}


def trades_from_pos(pos, P):
    """Per-trade net-ish return in units of 2x daily-vol at entry (an R proxy), for reporting."""
    o = P["open"]
    out = []
    sgn = np.sign(pos)
    for col in pos.columns:
        x = sgn[col].values
        if not np.any(x):
            continue
        op = o[col].values
        t, T = 0, len(x)
        while t < T:
            if x[t] == 0:
                t += 1
                continue
            d, t0 = x[t], t
            while t < T and x[t] == d:
                t += 1
            t1 = min(t, T - 1)
            if np.isfinite(op[t0]) and np.isfinite(op[t1]) and op[t0] > 0:
                out.append((col, pos.index[t0], d, d * (op[t1] / op[t0] - 1), t1 - t0))
    return pd.DataFrame(out, columns=["sym", "entry", "dir", "ret", "bars"])


# ----------------------------------------------------------------------------------------- metrics
def sharpe(x, ppy):
    x = x.dropna()
    sd = x.std()
    return float(x.mean() / sd * math.sqrt(ppy)) if sd > 0 and len(x) > 10 else float("nan")


def max_dd(x):
    eq = x.fillna(0).cumsum()
    return float((eq - eq.cummax()).min())


def block_boot_p(x, block, n=2000, rng=None):
    """One-sided p-value that the mean return <= 0, moving-block bootstrap."""
    rng = rng or np.random.default_rng(1)
    x = x.dropna().values
    if len(x) < 3 * block:
        return float("nan"), (float("nan"), float("nan"))
    nb = int(np.ceil(len(x) / block))
    starts = rng.integers(0, len(x) - block, size=(n, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :len(x)]
    means = x[idx].mean(axis=1) - x.mean()                   # centred under H0
    p = float((means >= x.mean()).mean())
    raw = x[idx].mean(axis=1)
    return p, (float(np.percentile(raw, 2.5)), float(np.percentile(raw, 97.5)))


def perm_p(sig, P, ctx, period, n=200, min_shift=30, rng=None):
    """Circular-shift test: shift each pair's signal by a random lag (keeps its autocorrelation and
    position structure, breaks its timing relative to returns). p = share of shifts as good as real."""
    rng = rng or np.random.default_rng(2)
    a, b = period
    real = sharpe(backtest(sig, P, ctx)["net"].loc[a:b], ctx["ppy"])
    vals = []
    T = len(sig)
    lo = min_shift * ctx["bars_per_day"]
    for _ in range(n):
        k = int(rng.integers(lo, T - lo))
        sh = pd.DataFrame(np.roll(sig.values, k, axis=0), index=sig.index, columns=sig.columns)
        vals.append(sharpe(backtest(sh, P, ctx)["net"].loc[a:b], ctx["ppy"]))
    vals = np.array([v for v in vals if np.isfinite(v)])
    return float((np.sum(vals >= real) + 1) / (len(vals) + 1)), float(np.mean(vals)) if len(vals) else float("nan")


def bh(pvals, q=0.10):
    p = np.asarray(pvals, dtype=float)
    ok = np.isfinite(p)
    m = ok.sum()
    out = np.zeros(len(p), dtype=bool)
    if m == 0:
        return out
    order = np.argsort(np.where(ok, p, np.inf))
    thresh = q * (np.arange(1, len(p) + 1)) / m
    passed = np.where(np.where(ok, p, np.inf)[order] <= thresh)[0]
    if len(passed):
        out[order[: passed.max() + 1]] = True
    return out & ok
