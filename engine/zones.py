"""Swing points, support/resistance zones and market structure.

Everything here is causal: a swing high at bar j is only *known* at bar j + right,
so the backtest never sees a level before a trader could have drawn it.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Zone:
    low: float
    high: float
    touches: int
    last_idx: int
    from_highs: int = 0
    from_lows: int = 0
    extreme: str = ""          # "range_high" / "range_low" if it is the lookback extreme
    strength: float = 0.0

    @property
    def mid(self):
        return (self.low + self.high) / 2

    @property
    def flipped(self):
        return self.from_highs > 0 and self.from_lows > 0

    def describe(self, fmt):
        tag = []
        if self.touches > 1:
            tag.append(f"{self.touches} touches")
        if self.flipped:
            tag.append("S/R flip")
        if self.extreme:
            tag.append(self.extreme.replace("_", " "))
        return f"{fmt(self.low)}-{fmt(self.high)} ({', '.join(tag)})" if tag else f"{fmt(self.low)}-{fmt(self.high)}"


@dataclass
class Pivot:
    idx: int
    price: float
    kind: str                  # "H" or "L"
    swept: bool = field(default=False)


def find_pivots(df: pd.DataFrame, left: int, right: int):
    """Returns pivot-high and pivot-low boolean arrays (located at the pivot bar itself)."""
    w = left + right + 1
    hi = df["high"].values
    lo = df["low"].values
    rmax = pd.Series(hi).rolling(w, center=True).max().values
    rmin = pd.Series(lo).rolling(w, center=True).min().values
    ph = (hi == rmax)
    pl = (lo == rmin)
    # keep only the first of equal neighbours to avoid duplicates
    ph[1:] &= ~(ph[:-1] & (hi[1:] == hi[:-1]))
    pl[1:] &= ~(pl[:-1] & (lo[1:] == lo[:-1]))
    ph[-right:] = False
    pl[-right:] = False
    return ph, pl


def build_zones(pivots, atr_now: float, tol_mult: float, min_touches: int, ref_idx: int):
    """Cluster pivot prices into zones. Includes the lookback high/low as single-touch zones."""
    if not pivots or not np.isfinite(atr_now) or atr_now <= 0:
        return []
    tol = tol_mult * atr_now
    pts = sorted(pivots, key=lambda p: p.price)
    clusters, cur = [], [pts[0]]
    for p in pts[1:]:
        if p.price - cur[0].price <= tol:
            cur.append(p)
        else:
            clusters.append(cur)
            cur = [p]
    clusters.append(cur)

    hi_piv = max((p for p in pivots if p.kind == "H"), key=lambda p: p.price, default=None)
    lo_piv = min((p for p in pivots if p.kind == "L"), key=lambda p: p.price, default=None)

    zones = []
    min_w = 0.3 * atr_now
    for c in clusters:
        prices = [p.price for p in c]
        lo, hi = min(prices), max(prices)
        if hi - lo < min_w:
            m = (hi + lo) / 2
            lo, hi = m - min_w / 2, m + min_w / 2
        z = Zone(low=lo, high=hi, touches=len(c), last_idx=max(p.idx for p in c),
                 from_highs=sum(p.kind == "H" for p in c), from_lows=sum(p.kind == "L" for p in c))
        if hi_piv is not None and hi_piv in c:
            z.extreme = "range_high"
        if lo_piv is not None and lo_piv in c:
            z.extreme = "range_low"
        if z.touches < min_touches and not z.extreme:
            continue
        age = ref_idx - z.last_idx
        z.strength = z.touches + (1.0 if age < 100 else 0.0) + (0.5 if z.flipped else 0.0) + (0.5 if z.extreme else 0.0)
        zones.append(z)
    return zones


def structure(pivots) -> str:
    """'uptrend' (HH+HL), 'downtrend' (LH+LL) or 'range' from the last two swing highs/lows."""
    hs = [p for p in pivots if p.kind == "H"][-2:]
    ls = [p for p in pivots if p.kind == "L"][-2:]
    if len(hs) < 2 or len(ls) < 2:
        return "range"
    hh, hl = hs[1].price > hs[0].price, ls[1].price > ls[0].price
    if hh and hl:
        return "uptrend"
    if not hh and not hl:
        return "downtrend"
    return "range"


def split_zones(zones, price: float, max_each: int):
    """Support zones below price (nearest first) and resistance above (nearest first)."""
    sup = sorted([z for z in zones if z.high < price], key=lambda z: -z.high)
    res = sorted([z for z in zones if z.low > price], key=lambda z: z.low)
    return sup[:max_each], res[:max_each]


def current_zones(df: pd.DataFrame, a: dict):
    """Zones as known at the last closed bar (for display / zone alerts)."""
    ph, pl = find_pivots(df, a["pivot_left"], a["pivot_right"])
    n = len(df)
    start = max(0, n - a["zone_lookback_bars"])
    hi, lo = df["high"].values, df["low"].values
    pivots = [Pivot(j, hi[j], "H") for j in np.where(ph)[0] if j >= start] + \
             [Pivot(j, lo[j], "L") for j in np.where(pl)[0] if j >= start]
    pivots.sort(key=lambda p: p.idx)
    zones = build_zones(pivots, df["atr"].iloc[-1], a["zone_atr_tolerance"], a["zone_min_touches"], n - 1)
    sup, res = split_zones(zones, df["close"].iloc[-1], a["max_zones_each_side"])
    return sup, res, structure(pivots), zones
