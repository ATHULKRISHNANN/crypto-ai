"""Setup detection. One causal pass over the whole history produces every signal the
engine *would* have fired; the backtest replays exactly those, and the live scanner
only looks at the ones on the last closed bar. Same code for both = honest backtest.

Setups
------
breakout / breakdown           : close through a zone with volume, still near the level (early)
breakout_retest / breakdown_retest : first pullback to the broken zone that holds
support_bounce / resistance_reject : wick rejection inside a zone
bull_sweep / bear_sweep        : stop-run below a swing low (above a swing high) that closes back inside
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .zones import Pivot, build_zones, find_pivots, structure, split_zones

SETUP_NAMES = {
    "breakout": "Breakout above resistance",
    "breakdown": "Breakdown below support",
    "breakout_retest": "Breakout retest holding",
    "breakdown_retest": "Breakdown retest rejected",
    "support_bounce": "Bounce from support zone",
    "resistance_reject": "Rejection at resistance zone",
    "bull_sweep": "Liquidity sweep of lows + reclaim",
    "bear_sweep": "Liquidity sweep of highs + rejection",
}
BASE_SCORE = {"breakout": 40, "breakdown": 40, "breakout_retest": 45, "breakdown_retest": 45,
              "support_bounce": 40, "resistance_reject": 40, "bull_sweep": 45, "bear_sweep": 45}


DEFAULT_WEIGHTS = {"trend_align": 15, "counter_trend": -10, "structure_align": 10, "vol_2x": 10, "vol_1_5x": 5,
                   "rsi_momentum": 5, "rsi_extreme": -10, "rsi_supportive": 5, "squeeze": 10, "zone_strong": 10,
                   "btc_align": 10, "btc_against": -15, "equal_levels": 10, "sweep_volume": 5,
                   "extended": 0, "big_prior_move": 0}
FEATURES = list(DEFAULT_WEIGHTS)


_LEARNED_CACHE = {}


def load_learned():
    """Learned weights from the research workflow, or None (loaded once per process)."""
    if "w" not in _LEARNED_CACHE:
        try:
            import json
            from .config import STATE_DIR
            _LEARNED_CACHE["w"] = json.loads((STATE_DIR / "research" / "score_weights.json").read_text())
        except Exception as e:
            print(f"[score] learned weights unavailable - using the classic score with the per-coin gate ON: {e}")
            _LEARNED_CACHE["w"] = None
    return _LEARNED_CACHE["w"]


def active_weights(cfg):
    """(classic weights, learned model or None)."""
    sc = cfg.get("score", {})
    w = {**DEFAULT_WEIGHTS, **(sc.get("weights") or {})}
    return w, (load_learned() if sc.get("mode") == "learned" else None)


def gate_enabled(cfg):
    """The per-coin gate may only be off while the learned score is actually in use."""
    if cfg["backtest_gate"].get("enabled", True):
        return True
    return not (cfg.get("score", {}).get("mode") == "learned" and load_learned())


def score_from(setup, f, weights, learned):
    if learned:
        pts = learned.get("intercept", 50) + learned.get("setup", {}).get(setup, 0)
        pts += sum(learned["weights"].get(k, 0) * v for k, v in f.items())
    else:
        pts = BASE_SCORE[setup] + sum(weights.get(k, 0) * v for k, v in f.items())
    return int(max(0, min(100, round(pts))))


@dataclass
class Signal:
    idx: int
    time: pd.Timestamp
    setup: str
    direction: str            # long / short
    price: float              # close of signal bar
    stop: float
    tp1: float
    tp2: float
    tp2_note: str
    atr: float
    score: int
    reasons: list = field(default_factory=list)
    zone: tuple = None        # (low, high) of the zone involved
    supports: list = field(default_factory=list)
    resistances: list = field(default_factory=list)
    trend: str = ""
    btc_regime: int = 0
    against: list = field(default_factory=list)
    level: float = None       # the key price: broken level, swept level or zone edge
    volr: float = 1.0         # signal candle volume vs 20-bar average
    features: dict = field(default_factory=dict)
    score_classic: int = 0

    @property
    def risk(self):
        return abs(self.price - self.stop)

    @property
    def name(self):
        return SETUP_NAMES[self.setup]


def _f(x):
    """Price formatter with sensible precision for any coin price."""
    if x == 0 or not np.isfinite(x):
        return str(x)
    mag = np.floor(np.log10(abs(x)))
    dec = int(max(2, 4 - mag)) if mag < 4 else 1
    return f"{x:,.{dec}f}"


def detect_signals(df: pd.DataFrame, cfg: dict, btc_reg: pd.Series = None, is_btc: bool = False):
    a, r = cfg["analysis"], cfg["risk"]
    n = len(df)
    if n < 260:
        return []
    o, h, l, c, v = (df[k].values for k in ("open", "high", "low", "close", "volume"))
    at, vs = df["atr"].values, df["vol_sma"].values
    e20, e50, e200, rs, bbp = df["ema20"].values, df["ema50"].values, df["ema200"].values, df["rsi"].values, df["bbw_pct"].values
    weights, learned = active_weights(cfg)
    times = df.index

    # BTC regime aligned to each bar (only daily closes already known)
    reg = np.zeros(n, dtype=int)
    if btc_reg is not None and not is_btc and len(btc_reg):
        known = btc_reg.copy()
        known.index = known.index + pd.Timedelta(days=1)   # a daily candle is known after it closes
        aligned = known.reindex(times, method="ffill")
        reg = aligned.fillna(0).astype(int).values

    ph, pl = find_pivots(df, a["pivot_left"], a["pivot_right"])
    R = a["pivot_right"]
    look = a["zone_lookback_bars"]
    buf = r["sl_buffer_atr"]

    pivots: list = []
    zones, sup, res = [], [], []
    last_build = -999
    breakouts = []            # (bar idx, zone, direction) for retests
    last_fire = {}
    out = []

    for i in range(210, n):
        # 1) pivots confirmed on this bar
        j = i - R
        changed = False
        if ph[j]:
            pivots.append(Pivot(j, h[j], "H")); changed = True
        if pl[j]:
            pivots.append(Pivot(j, l[j], "L")); changed = True
        if pivots and pivots[0].idx < i - look:
            pivots = [p for p in pivots if p.idx >= i - look]; changed = True
        if changed or i - last_build >= 25:
            zones = build_zones(pivots, at[i], a["zone_atr_tolerance"], a["zone_min_touches"], i)
            last_build = i

        A = at[i]
        if not np.isfinite(A) or A <= 0 or not np.isfinite(vs[i]) or vs[i] <= 0:
            continue
        rng = h[i] - l[i]
        if rng <= 0:
            continue
        body = abs(c[i] - o[i])
        volr = v[i] / vs[i]
        lower_wick = (min(o[i], c[i]) - l[i]) / rng
        upper_wick = (h[i] - max(o[i], c[i])) / rng
        pc = c[i - 1]
        trend = structure(pivots)
        cands = []   # (setup, direction, stop, zone, extra_reasons, extra_score)

        for z in zones:
            # --- early breakout / breakdown ---
            if pc <= z.high < c[i] and c[i] - z.high <= a["breakout_max_extension_atr"] * A \
                    and volr >= a["breakout_volume_mult"] and body >= 0.5 * rng and c[i] > o[i]:
                ex = [f"Closed above resistance {_f(z.low)}-{_f(z.high)} ({z.touches} touches) on {volr:.1f}x volume",
                      f"Still only {(c[i] - z.high) / A:.1f} ATR above the level - early in the move"]
                sc = 0
                if np.isfinite(bbp[i - 1]) and bbp[i - 1] <= 0.2:
                    ex.append("Broke out of a volatility squeeze (Bollinger width in bottom 20%)"); sc += 10
                cands.append(("breakout", "long", min(l[i], z.mid) - buf * A, z, ex, sc, z.high))
            if pc >= z.low > c[i] and z.low - c[i] <= a["breakout_max_extension_atr"] * A \
                    and volr >= a["breakout_volume_mult"] and body >= 0.5 * rng and c[i] < o[i]:
                ex = [f"Closed below support {_f(z.low)}-{_f(z.high)} ({z.touches} touches) on {volr:.1f}x volume",
                      f"Only {(z.low - c[i]) / A:.1f} ATR below the level - early in the move"]
                sc = 0
                if np.isfinite(bbp[i - 1]) and bbp[i - 1] <= 0.2:
                    ex.append("Broke down out of a volatility squeeze"); sc += 10
                cands.append(("breakdown", "short", max(h[i], z.mid) + buf * A, z, ex, sc, z.low))
            # --- bounce / rejection ---
            if z.low - 0.5 * A <= l[i] <= z.high and c[i] > z.high and pc >= z.mid \
                    and lower_wick >= a["rejection_wick_ratio"]:
                ex = [f"Tested support {_f(z.low)}-{_f(z.high)} ({z.touches} touches) and closed back above it",
                      f"Long lower wick ({lower_wick:.0%} of the candle) = buyers defended the zone"]
                cands.append(("support_bounce", "long", min(l[i], z.low) - buf * A, z, ex, 0, z.high))
            if z.low <= h[i] <= z.high + 0.5 * A and c[i] < z.low and pc <= z.mid \
                    and upper_wick >= a["rejection_wick_ratio"]:
                ex = [f"Tested resistance {_f(z.low)}-{_f(z.high)} ({z.touches} touches) and closed back below",
                      f"Long upper wick ({upper_wick:.0%} of the candle) = sellers defended the zone"]
                cands.append(("resistance_reject", "short", max(h[i], z.high) + buf * A, z, ex, 0, z.low))

        # --- retests of recent breakouts ---
        keep = []
        for (bi, z, d) in breakouts:
            age = i - bi
            if age > a["retest_window_bars"]:
                continue
            if d == "long":
                if c[i] < z.low:
                    continue      # failed breakout -> drop
                if age >= 2 and l[i] <= z.high + 0.2 * A and l[i] >= z.low - 0.3 * A and c[i] > z.high and c[i] > o[i]:
                    ex = [f"Retested the broken resistance {_f(z.low)}-{_f(z.high)} {age} bars after the breakout and held it as support"]
                    cands.append(("breakout_retest", "long", min(l[i], z.low) - buf * A, z, ex, 0, z.high))
                    continue
            else:
                if c[i] > z.high:
                    continue
                if age >= 2 and h[i] >= z.low - 0.2 * A and h[i] <= z.high + 0.3 * A and c[i] < z.low and c[i] < o[i]:
                    ex = [f"Retested the broken support {_f(z.low)}-{_f(z.high)} {age} bars after the breakdown and it held as resistance"]
                    cands.append(("breakdown_retest", "short", max(h[i], z.high) + buf * A, z, ex, 0, z.low))
                    continue
            keep.append((bi, z, d))
        breakouts = keep

        # --- liquidity sweeps of the most recent confirmed swing points ---
        lows = [p for p in pivots if p.kind == "L" and not p.swept][-3:]
        highs = [p for p in pivots if p.kind == "H" and not p.swept][-3:]
        taken = [p for p in lows if l[i] < p.price]
        for q in taken:
            q.swept = True        # a level can only be swept once
        for p in sorted(taken, key=lambda q: q.price)[:1]:   # the deepest level taken
            depth = p.price - l[i]
            if a["sweep_min_depth_atr"] * A <= depth <= a["sweep_max_depth_atr"] * A and c[i] > p.price \
                    and lower_wick >= 0.4:
                eq = [q for q in lows if q is not p and abs(q.price - p.price) <= 0.3 * A]
                ex = [f"Wicked {depth / A:.1f} ATR below the swing low {_f(p.price)} (stop-loss liquidity) and closed back above it"]
                sc = 0
                if eq:
                    ex.append(f"Level was an equal-lows cluster ({len(eq) + 1} lows) - a common liquidity pool"); sc += 10
                if volr >= 1.3:
                    ex.append(f"Sweep candle volume {volr:.1f}x average - stops were triggered and absorbed"); sc += 5
                cands.append(("bull_sweep", "long", l[i] - buf * A * 0.5, None, ex, sc, p.price))
        taken = [p for p in highs if h[i] > p.price]
        for q in taken:
            q.swept = True
        for p in sorted(taken, key=lambda q: -q.price)[:1]:
            depth = h[i] - p.price
            if a["sweep_min_depth_atr"] * A <= depth <= a["sweep_max_depth_atr"] * A and c[i] < p.price \
                    and upper_wick >= 0.4:
                eq = [q for q in highs if q is not p and abs(q.price - p.price) <= 0.3 * A]
                ex = [f"Wicked {depth / A:.1f} ATR above the swing high {_f(p.price)} (buy-stop liquidity) and closed back below it"]
                sc = 0
                if eq:
                    ex.append(f"Level was an equal-highs cluster ({len(eq) + 1} highs)"); sc += 10
                if volr >= 1.3:
                    ex.append(f"Sweep candle volume {volr:.1f}x average"); sc += 5
                cands.append(("bear_sweep", "short", h[i] + buf * A * 0.5, None, ex, sc, p.price))

        if not cands:
            continue

        # --- score, plan and keep the best candidate per direction ---
        sup, res = split_zones(zones, c[i], a["max_zones_each_side"])
        best = {}
        for setup, d, stop, z, ex, sc, lvl in cands:
            key = (setup, d)
            if i - last_fire.get(key, -999) < a["cooldown_bars"]:
                continue
            risk = abs(c[i] - stop)
            if risk <= 0 or risk > a["max_stop_atr"] * A or (d == "long" and stop >= c[i]) or (d == "short" and stop <= c[i]):
                continue
            risk = max(risk, 0.3 * A)
            stop = c[i] - risk if d == "long" else c[i] + risk
            reasons, against = list(ex), []
            f = {}
            up_trend = e50[i] > e200[i] and c[i] > e200[i]
            dn_trend = e50[i] < e200[i] and c[i] < e200[i]
            dsign = 1 if d == "long" else -1
            if (d == "long" and up_trend) or (d == "short" and dn_trend):
                f["trend_align"] = 1; reasons.append("Trend aligned: EMA50 " + (">" if d == "long" else "<") + " EMA200 and price on the right side of EMA200")
            elif (d == "long" and dn_trend) or (d == "short" and up_trend):
                f["counter_trend"] = 1; against.append("Counter-trend: the bigger trend (EMA50/EMA200) points the other way")
            if (d == "long" and trend == "uptrend") or (d == "short" and trend == "downtrend"):
                f["structure_align"] = 1; reasons.append(f"Market structure: {'higher highs + higher lows' if d == 'long' else 'lower highs + lower lows'}")
            if volr >= 2:
                f["vol_2x"] = 1
            elif volr >= 1.5:
                f["vol_1_5x"] = 1
            if setup in ("breakout", "breakout_retest"):
                if 55 <= rs[i] <= 75: f["rsi_momentum"] = 1; reasons.append(f"RSI {rs[i]:.0f}: strong momentum, not yet overbought")
                if rs[i] > 80: f["rsi_extreme"] = 1; against.append(f"RSI {rs[i]:.0f} is overbought - risk of chasing the move")
            if setup in ("breakdown", "breakdown_retest"):
                if 25 <= rs[i] <= 45: f["rsi_momentum"] = 1; reasons.append(f"RSI {rs[i]:.0f}: bearish momentum, not yet oversold")
                if rs[i] < 20: f["rsi_extreme"] = 1; against.append(f"RSI {rs[i]:.0f} is oversold - risk of a sharp bounce against the short")
            if setup in ("support_bounce", "bull_sweep") and rs[i] < 40:
                f["rsi_supportive"] = 1; reasons.append(f"RSI {rs[i]:.0f}: oversold area supports a bounce")
            if setup in ("resistance_reject", "bear_sweep") and rs[i] > 60:
                f["rsi_supportive"] = 1; reasons.append(f"RSI {rs[i]:.0f}: overbought area supports a rejection")
            if any("squeeze" in x for x in ex):
                f["squeeze"] = 1
            if any("equal-" in x for x in ex):
                f["equal_levels"] = 1
            if setup in ("bull_sweep", "bear_sweep") and volr >= 1.3:
                f["sweep_volume"] = 1
            if z is not None and z.touches >= 3:
                f["zone_strong"] = 1
            if reg[i] != 0 and not is_btc:
                if (d == "long" and reg[i] == 1) or (d == "short" and reg[i] == -1):
                    f["btc_align"] = 1; reasons.append("BTC market regime agrees (" + ("bullish" if reg[i] == 1 else "bearish") + ")")
                else:
                    f["btc_against"] = 1; against.append("Bitcoin's trend is against this trade (BTC is " + ("bullish" if reg[i] == 1 else "bearish") + ")")
            # late-entry markers: price already stretched in the trade direction
            if np.isfinite(e20[i]) and dsign * (c[i] - e20[i]) > 1.5 * A:
                f["extended"] = 1; against.append(f"Price is already {abs(c[i] - e20[i]) / A:.1f} ATR from its 20-EMA - the move may be stretched")
            if i >= 10 and dsign * (c[i] - c[i - 10]) > 3 * A:
                f["big_prior_move"] = 1; against.append("Large move in this direction over the last 10 candles - risk of a late entry")
            score = score_from(setup, f, weights, learned)
            # targets
            tp1 = c[i] + r["tp1_r"] * risk if d == "long" else c[i] - r["tp1_r"] * risk
            tp2 = c[i] + r["tp2_r"] * risk if d == "long" else c[i] - r["tp2_r"] * risk
            note = f"{r['tp2_r']}R"
            if r["use_zone_targets"]:
                opp = res if d == "long" else sup
                for oz in opp:
                    tgt = oz.low if d == "long" else oz.high
                    dist = (tgt - c[i]) if d == "long" else (c[i] - tgt)
                    if dist >= 1.5 * risk:
                        dist = min(dist, r["max_target_r"] * risk)
                        tp2 = c[i] + dist if d == "long" else c[i] - dist
                        note = f"{dist / risk:.1f}R at next {'resistance' if d == 'long' else 'support'} zone"
                        break
            s = Signal(idx=i, time=times[i], setup=setup, direction=d, price=c[i], stop=stop, tp1=tp1, tp2=tp2,
                       tp2_note=note, atr=A, score=int(max(0, min(100, score))), reasons=reasons,
                       zone=(z.low, z.high) if z is not None else None, supports=sup, resistances=res,
                       trend=trend, btc_regime=int(reg[i]), against=against, level=float(lvl), volr=float(volr),
                       features=f, score_classic=int(max(0, min(100, score_from(setup, f, cfg.get("score", {}).get("weights", DEFAULT_WEIGHTS), None)))))
            if d not in best or s.score > best[d].score:
                best[d] = s
        for d, s in best.items():
            last_fire[(s.setup, d)] = i
            out.append(s)
            if s.setup in ("breakout", "breakdown"):
                zz = [z for z in zones if z.low == s.zone[0] and z.high == s.zone[1]]
                if zz:
                    breakouts.append((i, zz[0], d))
    return out


def plain_story(sig):
    """One or two plain-English sentences: what happened and why it matters."""
    lv = _f(sig.level) if sig.level is not None else "the level"
    zone = f"{_f(sig.zone[0])}-{_f(sig.zone[1])}" if sig.zone else lv
    vol = f"{sig.volr:.1f}x" if sig.volr else "higher"
    t = {
        "breakout": f"Price just broke above resistance at {lv} with {vol} normal volume. It is still close to the level, so this is the start of the breakout, not a late chase.",
        "breakdown": f"Price just broke below support at {lv} with {vol} normal volume. It is still close to the level, so this is the start of the breakdown, not a late chase.",
        "breakout_retest": f"Price broke above {zone}, pulled back to test it, and the old resistance held as new support. A successful retest is a lower-risk way to join a breakout.",
        "breakdown_retest": f"Price broke below {zone}, bounced back up to test it, and the old support held as new resistance. A failed retest often leads to the next leg down.",
        "support_bounce": f"Price dropped into the support zone {zone} and buyers pushed it straight back up, leaving a long lower wick. This zone has stopped price before.",
        "resistance_reject": f"Price rose into the resistance zone {zone} and sellers pushed it straight back down, leaving a long upper wick. This zone has capped price before.",
        "bull_sweep": f"Price dipped below the swing low at {lv}, where many traders keep their stop-losses, then closed right back above it. This stop-hunt-and-reclaim pattern often comes before a move up.",
        "bear_sweep": f"Price spiked above the swing high at {lv}, where many traders keep their stop-losses, then closed right back below it. This stop-hunt-and-reject pattern often comes before a move down.",
    }
    return t[sig.setup]


def invalidation(sig):
    word = "below" if sig.direction == "long" else "above"
    return f"Trade is wrong if price trades {word} {_f(sig.stop)} (the stop)."
