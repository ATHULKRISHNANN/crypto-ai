"""PROTOCOL_v2 section A: is the 1h regime-pullback effect real, and can it be traded? (DEVELOPMENT DATA ONLY)

Questions answered:
  A1 reproduce v1 gross/net, gross Sharpe by year
  A2 holding period (SMA5 exit vs fixed 6/12/24/48 bars)
  A3 lower frequency (24-bar cooldown per coin)
  A4 liquidity (point-in-time top 5 / 10 / 30)
  A5 break-even cost per side = gross P&L / turnover
  +  microstructure check: enter one bar later (if the gross edge vanishes it was bid-ask bounce, not alpha)
Writes docs/edge/v2/pullback_dev.json and registry rows. Execution (limit vs market on 1m data) is in v2_execution.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.edge import lab as L                       # noqa: E402
from tools.edge.run import build_ctx                  # noqa: E402
from tools.edge.v2_common import registry_append, yearly_sharpe   # noqa: E402

try:
    from numba import njit
except ImportError:                                   # pure-python fallback (slow but identical)
    def njit(f=None, **k):
        return f if f else (lambda g: g)

DEV = ("2019-01-01", "2023-12-31")
OUT = Path("docs/edge/v2")


@njit(cache=True)
def _hold(entry, ex_l, ex_s, hold, cooldown, use_exit):
    T, N = entry.shape
    out = np.zeros((T, N))
    for j in range(N):
        pos, age, last = 0.0, 0, -10 ** 9
        for t in range(T):
            if pos != 0:
                age += 1
                done = age >= hold
                if use_exit:
                    done = done or (pos > 0 and ex_l[t, j]) or (pos < 0 and ex_s[t, j])
                if done:
                    pos, age = 0.0, 0
            e = entry[t, j]
            if pos == 0 and e != 0 and np.isfinite(e) and t - last >= cooldown:
                pos, age, last = e, 0, t
            out[t, j] = pos
    return out


def pullback(P, r=10, exit_sma5=True, hold=10, cooldown=0, delay=0):
    c = P["close"]
    s50, s200 = L.sma(c, 50), L.sma(c, 200)
    up, dn = (s50 > s200) & (c > s200), (s50 < s200) & (c < s200)
    r3 = L.rsi(c, 3)
    ent = (c * 0.0).mask(up & (r3 < r), 1.0).mask(dn & (r3 > 100 - r), -1.0).fillna(0.0)
    s5 = L.sma(c, 5)
    pos = _hold(ent.values.astype(np.float64), (c > s5).values, (c < s5).values, hold, cooldown, exit_sma5)
    pos = pd.DataFrame(pos, index=c.index, columns=c.columns)
    return pos.shift(delay).fillna(0.0) if delay else pos


def evaluate(name, sig, P, ctx, extra=None):
    bt = L.backtest(sig, P, ctx)
    a, b = DEV
    g, n, cst, tv = (bt[k].loc[a:b] for k in ("gross", "net", "cost", "turnover"))
    gd, nd = g.resample("1D").sum(), n.resample("1D").sum()
    turnover = float(tv.sum())
    out = {"name": name, "gross_sharpe": L.sharpe(gd, 365), "net_sharpe": L.sharpe(nd, 365),
           "gross_total": float(g.sum()), "cost_total": float(cst.sum()), "turnover_per_day": turnover / len(gd),
           # gross P&L earned per unit of one-way traded notional = the most you can pay per side and break even
           "breakeven_cost_bps_per_side": 1e4 * float(g.sum()) / turnover if turnover > 0 else float("nan"),
           "model_cost_bps_per_side": 1e4 * float(cst.sum()) / turnover if turnover > 0 else float("nan"),
           "gross_sharpe_by_year": yearly_sharpe(gd)}
    out.update(extra or {})
    print(f"{name:28s} gross {out['gross_sharpe']:+.2f} net {out['net_sharpe']:+.2f} "
          f"turn/d {out['turnover_per_day']:.2f} breakeven {out['breakeven_cost_bps_per_side']:.1f}bps "
          f"(model cost {out['model_cost_bps_per_side']:.1f}) years {out['gross_sharpe_by_year']}", flush=True)
    return out


def main(root):
    P, ctx = build_ctx(root, "1h")
    P = {k: v.loc[:DEV[1]] for k, v in P.items()}
    ctx = {k: (v.loc[:DEV[1]] if isinstance(v, (pd.DataFrame, pd.Series)) and isinstance(v.index, pd.DatetimeIndex) and k != "funding_daily" else v) for k, v in ctx.items()}
    liq_b = L.to_bars(L.daily_liquidity(root, list(P["close"].columns)), P["close"].index)
    res = []
    res.append(evaluate("A1 base (v1 r10, SMA5 exit)", pullback(P), P, ctx))
    res.append(evaluate("A1 microstructure: delay 1 bar", pullback(P, delay=1), P, ctx))
    for H in (6, 12, 24, 48):
        res.append(evaluate(f"A2 fixed hold {H}", pullback(P, exit_sma5=False, hold=H), P, ctx))
    res.append(evaluate("A3 cooldown 24", pullback(P, cooldown=24), P, ctx))
    res.append(evaluate("A3 cooldown 24 + hold 24", pullback(P, exit_sma5=False, hold=24, cooldown=24), P, ctx))
    base_elig = ctx["elig"]
    for n in (5, 10):
        ctx["elig"] = L.universe(P, liq_b, n, min_hist=200).reindex(columns=base_elig.columns).fillna(False)
        res.append(evaluate(f"A4 top {n}", pullback(P), P, ctx))
        res.append(evaluate(f"A4 top {n} hold 24 cd 24", pullback(P, exit_sma5=False, hold=24, cooldown=24), P, ctx))
    ctx["elig"] = base_elig
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pullback_dev.json").write_text(json.dumps(res, indent=1, default=float))
    registry_append([{"section": "A", "strategy": r["name"], "period": "dev", "sharpe": r["net_sharpe"],
                      "gross_sharpe": r["gross_sharpe"], "breakeven_bps": r["breakeven_cost_bps_per_side"],
                      "note": "diagnostic (dev only)"} for r in res])
    return res


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/hist")
