"""Offline research lab: replays the live engine over ~2 years of exported candles.

Uses the SAME detect_signals / simulate code as the scanner, with realistic fills:
signals are found on closed 1h/4h candles, then filled on 15m candles at the first open
after (bar close + latency). Latency 0 = ideal, 60 = what the scanner actually did in
Dec 2026 (hourly runs at :57).

Periods (fixed in advance, never tuned):
  warm-up   2024-11 .. 2024-12   (indicators / zones only)
  train     2025-01-01 .. 2025-12-31
  validate  2026-01-01 .. 2026-08-31
  holdout   2026-09-01 .. end     (final test - looked at ONCE, for the final candidates)
"""
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.backtest import get_profile, simulate          # noqa: E402
from engine.config import load_config                      # noqa: E402
from engine.indicators import add_indicators, btc_regime   # noqa: E402
from engine.signals import detect_signals                  # noqa: E402

TRAIN_END = pd.Timestamp("2026-01-01")
VAL_END = pd.Timestamp("2026-09-01")
TF_H = {"1h": 1, "4h": 4}


def period(t):
    if t < pd.Timestamp("2025-01-01"):
        return "warmup"
    if t < TRAIN_END:
        return "train"
    if t < VAL_END:
        return "validate"
    return "holdout"


def load(data_dir, coin, tf):
    for src in ("binance", "okx"):
        p = Path(data_dir) / f"spot_{src}_{coin}_{tf}.csv.gz"
        if p.exists():
            with gzip.open(p, "rt") as f:
                df = pd.read_csv(f, index_col=0, parse_dates=True)
            return df[["open", "high", "low", "close", "volume"]].astype(float)
    return None


def coins_in(data_dir):
    return sorted({p.name.split("_")[2] for p in Path(data_dir).glob("spot_*_1h.csv.gz")})


# ---------------------------------------------------------------- extra (research) features
def adx(df, n=14):
    h, l, c = df["high"], df["low"], df["close"]
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr_ = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pd.Series(pdm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr_
    ndi = 100 * pd.Series(ndm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr_
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), pdi, ndi


def macd_hist(c):
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    return m - m.ewm(span=9, adjust=False).mean()


def htf_trend(df_htf, index):
    """+1/-1/0 trend of a higher timeframe (EMA20 vs EMA50 and close vs EMA50), known only after the
    higher-timeframe candle CLOSED, aligned to `index` (bar open times of the lower timeframe)."""
    c = df_htf["close"]
    e20, e50 = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
    t = np.where((c > e50) & (e20 > e50), 1, np.where((c < e50) & (e20 < e50), -1, 0))
    step = df_htf.index[1] - df_htf.index[0]
    s = pd.Series(t, index=df_htf.index + step)          # value becomes known at candle close
    return s.reindex(index, method="ffill").fillna(0).astype(int)


def regime_frame(df):
    """Per-bar market regime from information up to and including that bar's close.
    trend: ADX>=25 with EMA50 slope sign; range: ADX<20; vol: ATR% percentile over 30 days."""
    a, pdi, ndi = adx(df)
    e50 = df["close"].ewm(span=50, adjust=False).mean()
    slope = e50.pct_change(10)
    atrp = (df["atr"] / df["close"])
    n = 24 * 30 if (df.index[1] - df.index[0]) == pd.Timedelta(hours=1) else 6 * 30
    vpct = atrp.rolling(n, min_periods=50).rank(pct=True)
    reg = np.where(a >= 25, np.where(slope > 0, "trend_up", "trend_down"), np.where(a < 20, "range", "transition"))
    vol = np.where(vpct >= 0.8, "high_vol", np.where(vpct <= 0.2, "low_vol", "mid_vol"))
    return pd.DataFrame({"adx": a, "pdi": pdi, "ndi": ndi, "atr_pct": atrp, "atr_pct_rank": vpct,
                         "regime": reg, "vol_regime": vol, "macd_h": macd_hist(df["close"])}, index=df.index)


def generate(data_dir, cfg, coins=None, tfs=("1h", "4h"), log=print):
    """All signals the live engine would have produced, with research features. No outcomes yet."""
    coins = coins or coins_in(data_dir)
    btc_d = load(data_dir, "BTC", "1d")
    breg = btc_regime(add_indicators(btc_d, cfg["analysis"])) if btc_d is not None else None
    btc_1h = load(data_dir, "BTC", "1h")
    btc_4h = load(data_dir, "BTC", "4h")
    rows = []
    for coin in coins:
        d1 = load(data_dir, coin, "1d")
        d4 = load(data_dir, coin, "4h")
        for tf in tfs:
            raw = load(data_dir, coin, tf)
            if raw is None or len(raw) < 400:
                continue
            df = add_indicators(raw, cfg["analysis"])
            sigs = detect_signals(df, cfg, breg, coin == "BTC")
            rf = regime_frame(df)
            step = pd.Timedelta(hours=TF_H[tf])
            close_idx = df.index + step                                  # when each bar is known
            t_d1 = htf_trend(d1, close_idx) if d1 is not None else pd.Series(0, index=close_idx)
            t_4h = htf_trend(d4, close_idx) if (d4 is not None and tf == "1h") else pd.Series(0, index=close_idx)
            b1 = htf_trend(btc_1h, close_idx) if btc_1h is not None else pd.Series(0, index=close_idx)
            b4 = htf_trend(btc_4h, close_idx) if btc_4h is not None else pd.Series(0, index=close_idx)
            # rolling 24h VWAP of typical price (causal)
            tp = (df["high"] + df["low"] + df["close"]) / 3
            w = int(24 / TF_H[tf])
            vwap = (tp * df["volume"]).rolling(w).sum() / df["volume"].rolling(w).sum()
            ret24 = df["close"].pct_change(w)
            for s in sigs:
                i = s.idx
                ds = 1 if s.direction == "long" else -1
                rows.append({
                    "coin": coin, "tf": tf, "time": s.time, "known": s.time + step, "setup": s.setup,
                    "dir": s.direction, "price": s.price, "stop": s.stop, "tp1": s.tp1, "tp2": s.tp2,
                    "atr": s.atr, "score_classic": s.score_classic, "score_live": s.score,
                    "features": ";".join(sorted(s.features)), "volr": s.volr, "trend_struct": s.trend,
                    "btc_reg_d": s.btc_regime,
                    "stop_atr": abs(s.price - s.stop) / s.atr, "stop_pct": abs(s.price - s.stop) / s.price,
                    "tp2_r": abs(s.tp2 - s.price) / abs(s.price - s.stop),
                    "adx": rf["adx"].iat[i], "di_align": ds * (rf["pdi"].iat[i] - rf["ndi"].iat[i]),
                    "atr_pct": rf["atr_pct"].iat[i], "atr_pct_rank": rf["atr_pct_rank"].iat[i],
                    "regime": rf["regime"].iat[i], "vol_regime": rf["vol_regime"].iat[i],
                    "macd_align": ds * np.sign(rf["macd_h"].iat[i]), "rsi": df["rsi"].iat[i],
                    "ema20_dist_atr": ds * (s.price - df["ema20"].iat[i]) / s.atr,
                    "ema200_side": ds * np.sign(s.price - df["ema200"].iat[i]),
                    "vwap_side": ds * np.sign(s.price - vwap.iat[i]) if np.isfinite(vwap.iat[i]) else 0,
                    "ret24_align": ds * ret24.iat[i] if np.isfinite(ret24.iat[i]) else 0,
                    "htf_d1": ds * t_d1.iat[i], "htf_4h": ds * t_4h.iat[i],
                    "btc_1h": ds * b1.iat[i], "btc_4h": ds * b4.iat[i],
                    "period": period(s.time),
                })
            log(f"[lab] {coin} {tf}: {len(sigs)} signals")
    return pd.DataFrame(rows)


def outcomes(sig_df, data_dir, cfg, latency_min=0, profile="current", mode="futures", extra=None):
    """R (net of costs, in planned-risk units) for every signal, filled on 15m candles at the first
    open at or after known + latency. Uses engine.backtest.simulate unchanged."""
    from engine.signals import Signal
    prof = get_profile(cfg, profile) if isinstance(profile, str) else profile
    out = np.full(len(sig_df), np.nan)
    mfe = np.full(len(sig_df), np.nan)
    mae = np.full(len(sig_df), np.nan)
    reason = np.empty(len(sig_df), dtype=object)
    entry_t = np.empty(len(sig_df), dtype=object)
    exit_t = np.empty(len(sig_df), dtype=object)
    cache = {}
    for k, (idx, r) in enumerate(sig_df.iterrows()):
        key = r["coin"]
        if key not in cache:
            cache[key] = load(data_dir, key, "15m")
        f = cache[key]
        if f is None:
            continue
        t_entry = r["known"] + pd.Timedelta(minutes=latency_min)
        e = f.index.searchsorted(t_entry)
        if e >= len(f):
            continue
        sig = Signal(idx=e - 1, time=r["time"], setup=r["setup"], direction=r["dir"], price=r["price"],
                     stop=r["stop"], tp1=r["tp1"], tp2=r["tp2"], tp2_note="", atr=r["atr"], score=0)
        max_hold = int(cfg["risk"]["max_hold_bars"][mode] * TF_H[r["tf"]] * 4)
        t = simulate(sig, f, cfg, mode, "15m", entry_idx=e, max_hold=max_hold, profile=prof)
        if t is None or not t.closed:
            continue
        if t.cancelled:
            reason[k] = "cancelled"
            continue
        out[k], mfe[k], mae[k], reason[k] = t.r, t.mfe_r, t.mae_r, t.exit_reason
        entry_t[k], exit_t[k] = f.index[e], f.index[min(t.exit_idx, len(f) - 1)] + pd.Timedelta(minutes=15)
    if extra is not None:
        extra["entry_time"], extra["exit_time"] = entry_t, exit_t
    return out, mfe, mae, reason


def st(r):
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n == 0:
        return {"n": 0}
    w = r > 0
    gl = -r[~w].sum()
    eq = np.cumsum(r)
    dd = float((eq - np.maximum.accumulate(np.concatenate([[0], eq]))[1:]).min())
    se = r.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return {"n": n, "win": round(float(w.mean()), 3), "avgR": round(float(r.mean()), 3),
            "se": round(float(se), 3), "t": round(float(r.mean() / se), 2) if se and se > 0 else np.nan,
            "sumR": round(float(r.sum()), 1), "pf": round(float(r[w].sum() / gl), 2) if gl > 0 else 99.0,
            "avg_win": round(float(r[w].mean()), 3) if w.any() else 0, "avg_loss": round(float(r[~w].mean()), 3) if (~w).any() else 0,
            "maxdd": round(dd, 1)}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--out", default="signals_2y.pkl")
    ap.add_argument("--coins", nargs="*")
    a = ap.parse_args()
    cfg = load_config()
    df = generate(a.data_dir, cfg, a.coins)
    df.to_pickle(a.out)
    print(len(df), "signals ->", a.out)


def portfolio(trades, start_equity=10000.0, risk_pct=0.5, max_open_risk_pct=2.0, max_positions=6,
              daily_loss_pct=2.0, loss_pause=4, pause_h=24):
    """Replays trades (rows with coin, known, entry_time, exit_time, r) through the scanner's paper
    limits: one position per coin, 0.5% risk, 2% total open risk, daily loss stop, loss-streak pause.
    Returns (taken trades with pnl, equity series)."""
    tr = trades.dropna(subset=["r"]).sort_values("known")
    eq, peak, open_, taken, streak, paused_until = start_equity, start_equity, [], [], 0, pd.Timestamp.min
    day, day_start = None, eq
    events = []
    for _, x in tr.iterrows():
        now = x["known"]
        # close positions that exited before this signal
        still = []
        for o in sorted(open_, key=lambda o: o["exit_time"]):
            if o["exit_time"] <= now:
                eq += o["pnl"]; peak = max(peak, eq)
                streak = streak + 1 if o["pnl"] < 0 else (0 if o["pnl"] > 0 else streak)
                if streak >= loss_pause:
                    paused_until, streak = o["exit_time"] + pd.Timedelta(hours=pause_h), 0
                events.append((o["exit_time"], eq))
            else:
                still.append(o)
        open_ = still
        if day != now.date():
            day, day_start = now.date(), eq
        if now < paused_until or (day_start - eq) / day_start >= daily_loss_pct / 100:
            continue
        if any(o["coin"] == x["coin"] for o in open_) or len(open_) >= max_positions:
            continue
        risk = eq * risk_pct / 100
        if (sum(o["risk"] for o in open_) + risk) / eq > max_open_risk_pct / 100 * 1.02:
            continue
        o = {"coin": x["coin"], "exit_time": x["exit_time"], "risk": risk, "pnl": x["r"] * risk}
        open_.append(o)
        taken.append({**x.to_dict(), "risk_usd": risk, "pnl": o["pnl"]})
    for o in open_:
        eq += o["pnl"]; events.append((o["exit_time"], eq))
    curve = pd.Series([e for _, e in events], index=[t for t, _ in events]).sort_index()
    return pd.DataFrame(taken), curve


def perf(taken, curve, start_equity=10000.0):
    if len(taken) == 0:
        return {"trades": 0}
    r = taken["r"].values
    daily = curve.resample("1D").last().ffill()
    daily = pd.concat([pd.Series([start_equity], index=[daily.index[0] - pd.Timedelta(days=1)]), daily])
    dr = daily.pct_change().dropna()
    dd = (daily / daily.cummax() - 1).min()
    net = daily.iloc[-1] - start_equity
    w, l = r[r > 0], r[r <= 0]
    streak_l = streak_w = mx_l = mx_w = 0
    for v in r:
        streak_l, streak_w = (streak_l + 1, 0) if v <= 0 else (0, streak_w + 1)
        mx_l, mx_w = max(mx_l, streak_l), max(mx_w, streak_w)
    ann = np.sqrt(365)
    return {"trades": len(r), "net_usd": round(net, 0), "return_pct": round(100 * net / start_equity, 1),
            "win": round(float((r > 0).mean()), 3), "pf": round(float(w.sum() / -l.sum()), 2) if l.sum() < 0 else 99,
            "avg_win_R": round(float(w.mean()), 2) if len(w) else 0, "avg_loss_R": round(float(l.mean()), 2) if len(l) else 0,
            "exp_R": round(float(r.mean()), 3), "max_dd_pct": round(100 * dd, 1),
            "sharpe": round(float(dr.mean() / dr.std() * ann), 2) if dr.std() > 0 else 0,
            "sortino": round(float(dr.mean() / dr[dr < 0].std() * ann), 2) if (dr < 0).any() else 0,
            "recovery": round(float(net / (-dd * start_equity)), 2) if dd < 0 else 99,
            "max_consec_loss": mx_l, "max_consec_win": mx_w}
