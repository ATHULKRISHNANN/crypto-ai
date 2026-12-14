"""Trade simulation and statistics, in R-multiples (1R = distance from entry to stop).

Rules (identical for every setup):
  * entry at the OPEN of the bar after the signal (no same-bar fills); skipped if that is more than
    `exits.max_chase_r` R worse than the signal price (no chasing)
  * exits follow an exit profile from config.yaml (TP1 share, break-even trigger, TP2 or trailing stop)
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


def get_profile(cfg, name=None):
    ex = cfg.get("exits", {})
    name = name or ex.get("live_profile", "current")
    prof = dict(ex.get("profiles", {}).get(name) or {"tp1_r": 1.0, "tp1_frac": 0.5, "be_after_r": 1.0, "tp2": "signal"})
    prof["name"] = name
    return prof


def targets(sig, prof):
    """TP1/TP2 prices for a signal under an exit profile (distances from the signal price)."""
    risk = abs(sig.price - sig.stop)
    d = 1 if sig.direction == "long" else -1
    tp1 = sig.price + d * prof.get("tp1_r", 1.0) * risk if prof.get("tp1_r") != "signal" else sig.tp1
    tp2 = prof.get("tp2", "signal")
    if tp2 == "signal":
        tp2 = sig.tp2
    elif tp2 is None:
        tp2 = None
    else:
        tp2 = sig.price + d * float(tp2) * risk
    return tp1, tp2


def simulate(sig, df, cfg, mode: str, tf: str, entry_idx=None, max_hold=None, profile=None):
    """Replay one trade. Results are in R of the PLANNED risk (signal price to stop): the position is
    sized when the alert goes out, so a fill nearer to / further from the stop changes the outcome
    in dollars, which is exactly what R here measures.

    entry_idx: bar whose OPEN is the fill. Default = the bar after the signal.
    profile:   exit profile dict (see config.yaml `exits`); default = the live profile.
    """
    r = cfg["risk"]
    prof = profile or get_profile(cfg)
    n = len(df)
    e = sig.idx + 1 if entry_idx is None else entry_idx
    if e >= n:
        return None
    o, h, l, c = df["open"].values, df["high"].values, df["low"].values, df["close"].values
    entry = o[e]
    long = sig.direction == "long"
    d = 1 if long else -1
    stop = sig.stop
    plan = abs(sig.price - stop)
    tp1, tp2 = targets(sig, prof)
    base = dict(signal_idx=sig.idx, entry_idx=e, exit_idx=e, direction=sig.direction, setup=sig.setup,
                entry=entry, exit_reason="cancelled", r=0.0, bars=0, closed=True)
    if plan <= 0 or d * (entry - stop) <= 0:
        return TradeResult(**base, cancelled="price already beyond the stop at entry")
    if d * (entry - tp1) >= 0:
        return TradeResult(**base, cancelled="price ran past TP1 before entry")
    chase = cfg.get("exits", {}).get("max_chase_r")
    if chase is not None and d * (entry - sig.price) > chase * plan:
        return TradeResult(**base, cancelled=f"price moved more than {chase}R away from the entry - not chasing")
    max_hold = max_hold or r["max_hold_bars"][mode]
    frac1 = float(prof.get("tp1_frac", 0.5))
    be_after = prof.get("be_after_r")
    be_level = None if be_after is None else sig.price + d * float(be_after) * plan
    trail = prof.get("trail_r")
    pos, realized, sl, tp1_hit = 1.0, 0.0, stop, False
    peak = entry                         # best price seen on previous bars (for trailing)
    mfe = mae = 0.0
    reason, k = "time", e
    closed = False
    last = min(e + max_hold, n) - 1
    for k in range(e, last + 1):
        hi, lo = h[k], l[k]
        fav_px, adv_px = (hi, lo) if long else (lo, hi)
        mfe = max(mfe, d * (fav_px - entry) / plan)
        mae = max(mae, d * (entry - adv_px) / plan)
        # 1) stop first (conservative when stop and target share a candle)
        if d * (adv_px - sl) <= 0:
            realized += pos * d * (sl - entry) / plan
            pos = 0
            if not tp1_hit and d * (sl - entry) < 0:
                reason = "stop"
            elif d * (sl - entry) > 1e-12:
                reason = "trail"            # trailing stop locked in profit
            else:
                reason = "breakeven"
            closed = True
            break
        # 2) first target
        if not tp1_hit and d * (fav_px - tp1) >= 0:
            realized += frac1 * d * (tp1 - entry) / plan
            pos = 1.0 - frac1
            tp1_hit = True
            if pos <= 1e-9:
                reason, closed = "tp1", True
                break
        # 3) break-even move once price has travelled far enough
        if be_level is not None and d * (fav_px - be_level) >= 0 and d * (sl - entry) < 0:
            sl = entry
        # 4) final target
        if tp1_hit and tp2 is not None and d * (fav_px - tp2) >= 0:
            realized += pos * d * (tp2 - entry) / plan
            pos = 0
            reason, closed = "tp2", True
            break
        # 5) trailing stop after TP1, using the best price up to and including this bar for NEXT bars
        peak = max(peak, hi) if long else min(peak, lo)
        if trail and tp1_hit:
            cand = peak - d * float(trail) * plan
            if d * (cand - sl) > 0:
                sl = cand
    if pos > 0:
        realized += pos * d * (c[k] - entry) / plan
        closed = (k - e + 1) >= max_hold
        reason = "time" if closed else "open"
    bars = k - e + 1
    cost = (2 * r["fee_rate"][mode] + 2 * r["slippage_pct"]) * entry / plan
    if mode == "futures":
        cost += r["funding_rate_per_8h"] * (bars * TF_HOURS.get(tf, 1) / 8) * entry / plan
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


def backtest_setups(signals, df, cfg, mode, tf, min_score=0, exclude_from_idx=None, profile=None):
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
        t = simulate(s, df, cfg, mode, tf, profile=profile)
        out.setdefault((s.setup, s.direction), []).append(t)
    return {k: (stats(v), [t for t in v if t is not None and not t.cancelled]) for k, v in out.items()}
