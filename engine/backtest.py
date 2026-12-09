"""Trade simulation and statistics, in R-multiples (1R = distance from entry to stop).

Rules (identical for every setup):
  * entry at the OPEN of the bar after the signal (no same-bar fills)
  * 50% off at TP1, stop moved to break-even, rest at TP2
  * if stop and target are both inside one candle, the STOP is assumed first (conservative)
  * time exit at close after max_hold bars
  * fees + slippage on both sides; futures also pay funding while holding
"""
import math
from dataclasses import dataclass

import numpy as np

from .config import TF_HOURS


@dataclass
class TradeResult:
    signal_idx: int
    entry_idx: int
    exit_idx: int
    direction: str
    setup: str
    entry: float
    exit_reason: str
    r: float               # net R after costs
    bars: int
    closed: bool
    tp1_hit: bool = False
    mfe_r: float = 0.0     # best move in favour, in R
    mae_r: float = 0.0     # worst move against, in R
    cancelled: str = ""    # non-empty = the trade never opened (reason)


def simulate(sig, df, cfg, mode: str, tf: str, entry_idx=None, max_hold=None):
    """entry_idx: bar whose OPEN is the fill. Default = the bar after the signal.
    Paper trading passes the first bar that opened after the signal was actually seen."""
    r = cfg["risk"]
    n = len(df)
    e = sig.idx + 1 if entry_idx is None else entry_idx
    if e >= n:
        return None
    o, h, l, c = df["open"].values, df["high"].values, df["low"].values, df["close"].values
    entry = o[e]
    long = sig.direction == "long"
    stop, tp1, tp2 = sig.stop, sig.tp1, sig.tp2
    risk = (entry - stop) if long else (stop - entry)
    base = dict(signal_idx=sig.idx, entry_idx=e, exit_idx=e, direction=sig.direction, setup=sig.setup,
                entry=entry, exit_reason="cancelled", r=0.0, bars=0, closed=True)
    if risk <= 0:
        return TradeResult(**base, cancelled="price already beyond the stop at entry")
    # gapped through the first target -> the setup is gone, we do not chase
    if (long and entry >= tp1) or ((not long) and entry <= tp1):
        return TradeResult(**base, cancelled="price ran past TP1 before entry")
    max_hold = max_hold or r["max_hold_bars"][mode]
    pos, realized, sl, tp1_hit = 1.0, 0.0, stop, False
    mfe = mae = 0.0
    reason, k = "time", e
    closed = False
    last = min(e + max_hold, n) - 1
    for k in range(e, last + 1):
        fav = (h[k] - entry) if long else (entry - l[k])
        adv = (entry - l[k]) if long else (h[k] - entry)
        mfe, mae = max(mfe, fav / risk), max(mae, adv / risk)
        if long:
            if l[k] <= sl:
                realized += pos * (sl - entry) / risk; pos = 0; reason = "stop" if not tp1_hit else "breakeven"; closed = True; break
            if not tp1_hit and h[k] >= tp1:
                realized += 0.5 * (tp1 - entry) / risk; pos = 0.5; tp1_hit = True; sl = entry
            if tp1_hit and h[k] >= tp2:
                realized += pos * (tp2 - entry) / risk; pos = 0; reason = "tp2"; closed = True; break
        else:
            if h[k] >= sl:
                realized += pos * (entry - sl) / risk; pos = 0; reason = "stop" if not tp1_hit else "breakeven"; closed = True; break
            if not tp1_hit and l[k] <= tp1:
                realized += 0.5 * (entry - tp1) / risk; pos = 0.5; tp1_hit = True; sl = entry
            if tp1_hit and l[k] <= tp2:
                realized += pos * (entry - tp2) / risk; pos = 0; reason = "tp2"; closed = True; break
    if pos > 0:
        realized += pos * ((c[k] - entry) if long else (entry - c[k])) / risk
        closed = (k - e + 1) >= max_hold
        reason = "time" if closed else "open"
    bars = k - e + 1
    cost = (2 * r["fee_rate"][mode] + 2 * r["slippage_pct"]) * entry / risk
    if mode == "futures":
        cost += r["funding_rate_per_8h"] * (bars * TF_HOURS.get(tf, 1) / 8) * entry / risk
    return TradeResult(sig.idx, e, k, sig.direction, sig.setup, entry, reason, realized - cost, bars, closed,
                       tp1_hit, round(mfe, 3), round(mae, 3))


def stats(results):
    res = [t for t in results if t is not None and t.closed and not t.cancelled]
    n = len(res)
    if n == 0:
        return {"n": 0}
    rs = np.array([t.r for t in res])
    wins = rs > 0
    gp, gl = rs[wins].sum(), -rs[~wins].sum()
    eq = np.cumsum(rs)
    dd = float((eq - np.maximum.accumulate(np.concatenate([[0], eq]))[1:]).min())
    streak = mx = 0
    for w in wins:
        streak = 0 if w else streak + 1
        mx = max(mx, streak)
    wr = wins.mean()
    z = 1.64   # one-sided 95% Wilson lower bound
    lb = (wr + z * z / (2 * n) - z * math.sqrt(wr * (1 - wr) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    return {
        "n": n,
        "win_rate": float(wr),
        "win_rate_lb": float(lb),
        "avg_r": float(rs.mean()),
        "total_r": float(rs.sum()),
        "profit_factor": float(gp / gl) if gl > 0 else float("inf"),
        "max_dd_r": dd,
        "max_losing_streak": int(mx),
        "avg_bars": float(np.mean([t.bars for t in res])),
        "last5": "".join("W" if x > 0 else "L" for x in rs[-5:]),
    }


def passes_gate(st, cfg):
    g = cfg["backtest_gate"]
    if st.get("n", 0) < g["min_trades"]:
        return False, "insufficient history"
    if st["profit_factor"] < g["min_profit_factor"]:
        return False, f"profit factor {st['profit_factor']:.2f} < {g['min_profit_factor']}"
    if st["avg_r"] < g["min_expectancy_r"]:
        return False, f"expectancy {st['avg_r']:+.2f}R < {g['min_expectancy_r']}R"
    if st["win_rate"] < g["min_win_rate"]:
        return False, f"win rate {st['win_rate']:.0%} < {g['min_win_rate']:.0%}"
    return True, "passed"


def backtest_setups(signals, df, cfg, mode, tf, min_score=0, exclude_from_idx=None):
    """Simulate every historical signal; returns {(setup, direction): (stats, trades)}.
    Only signals at/above min_score are counted, so the stats match what the live
    filter would actually have sent."""
    out = {}
    for s in signals:
        if mode == "swing" and s.direction != "long":
            continue
        if s.score < min_score:
            continue
        if exclude_from_idx is not None and s.idx >= exclude_from_idx:
            continue
        t = simulate(s, df, cfg, mode, tf)
        out.setdefault((s.setup, s.direction), []).append(t)
    return {k: (stats(v), [t for t in v if t is not None and not t.cancelled]) for k, v in out.items()}
