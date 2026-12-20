"""PROTOCOL_v2 A: single validation run (2024-01-01..2025-12-31) of the pullback variant that met the
pre-registered dev rule (A6: limit-model net > 0, fill rate >= 50%).

Decided BEFORE this run (committed with this file):
  * primary execution = MARKET (next 1-minute open +/- measured half-spread, taker 0.05% each side) - it needs no
    fill-probability assumptions; the post-only model is reported alongside.
  * daily P&L: each trade is 1/8 of capital (one slot per coin), booked on its exit day; zeros on idle days.
  * gates = the v1/v2 list: net Sharpe > 0, block-bootstrap p < 0.05, random-timing permutation p < 0.05,
    BH-FDR with all v2 validated hypotheses (v2_finalize), Sharpe > 0 at 2x costs, positive 2024 and 2025,
    no coin > 30% of profit, >= 50% of the variant grid (SMA5 exit + fixed 6/12/24/48) positive, alpha vs BTC t > 2.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.edge import v2_common as C                                  # noqa: E402
from tools.edge.v2_execution import SYMS, load_1h, load_1m, trades     # noqa: E402

VAL = ("2024-01-01", "2025-12-31")
OUT = Path("docs/edge/v2")


def run(fut_root, period=VAL, exit_sma5=True, hold=10, cost_mult=1.0, with_limit=False):
    spreads = pd.read_csv(Path(fut_root) / "spreads.csv")
    rows = []
    for s in SYMS:
        h = load_1h(fut_root, s)
        m1 = load_1m(fut_root, s)
        hs = spreads.loc[spreads.symbol == s, "median_spread"].median() / 2
        hs = float(hs) if np.isfinite(hs) else 1e-4
        a, b = pd.Timestamp(period[0]), pd.Timestamp(period[1]) + pd.Timedelta(hours=23)
        for t in trades(h.loc[:b], exit_sma5=exit_sma5, hold=hold):
            if not (a <= t["entry_bar"] <= b):
                continue
            d = t["dir"]
            e_t, x_t = t["entry_bar"] + pd.Timedelta(hours=1), t["exit_bar"] + pd.Timedelta(hours=1)
            we, wx = m1.loc[e_t:e_t + pd.Timedelta(minutes=59)], m1.loc[x_t:x_t + pd.Timedelta(minutes=59)]
            if len(we) < 30 or len(wx) < 30:
                continue
            pin, pout = we["open"].iloc[0], wx["open"].iloc[0]
            gross = d * (pout / pin - 1)
            cost = 2 * (C.FEE_TAKER + hs) * cost_mult
            r = {"symbol": s, "entry": t["entry_bar"], "exit": x_t, "dir": d, "gross": gross, "market": gross - cost,
                 "ref": d * (t["exit_ref"] / t["entry_ref"] - 1)}
            if with_limit:
                lim = t["entry_ref"]
                filled = bool((we["low"] < lim * (1 - 1e-4)).any()) if d > 0 else bool((we["high"] > lim * (1 + 1e-4)).any())
                if filled:
                    xl = t["exit_ref"]
                    xf = bool((wx["high"] > xl * (1 + 1e-4)).any()) if d > 0 else bool((wx["low"] < xl * (1 - 1e-4)).any())
                    r["limit_both"] = (d * (xl / lim - 1) - 2 * C.FEE_MAKER * cost_mult) if xf else \
                        (d * (wx["close"].iloc[-1] * (1 - d * hs) / lim - 1) - (C.FEE_MAKER + C.FEE_TAKER + hs) * cost_mult)
                else:
                    r["limit_both"] = 0.0
                r["filled"] = filled
            rows.append(r)
    return pd.DataFrame(rows)


def daily(tr, col="market", period=VAL):
    idx = pd.date_range(period[0], period[1], freq="1D")
    return (tr.assign(day=pd.to_datetime(tr["exit"]).dt.normalize()).groupby("day")[col].sum() / len(SYMS)).reindex(idx).fillna(0.0)


def perm_p(fut_root, tr, n=300, seed=4):
    """Random-timing null: each coin's trades keep direction and holding time but get a random circular time
    offset; returns priced on 1h closes with the same costs. p = share of nulls with mean >= real."""
    rng = np.random.default_rng(seed)
    spreads = pd.read_csv(Path(fut_root) / "spreads.csv")
    real_parts, null = [], np.zeros(n)
    for s in SYMS:
        c = load_1h(fut_root, s)["close"].loc[VAL[0]:VAL[1] + " 23:00"]
        x = tr[tr.symbol == s]
        if not len(x):
            continue
        hs = spreads.loc[spreads.symbol == s, "median_spread"].median() / 2
        cost = 2 * (C.FEE_TAKER + (hs if np.isfinite(hs) else 1e-4))
        pos_e = c.index.get_indexer(pd.to_datetime(x["entry"]), method="nearest")
        dur = ((pd.to_datetime(x["exit"]) - pd.to_datetime(x["entry"])) / pd.Timedelta(hours=1)).astype(int).values - 1
        dirs = x["dir"].values
        cv = c.values
        T = len(cv)
        def stat(off):
            e = (pos_e + off) % T
            xx = np.minimum(e + np.maximum(dur, 1), T - 1)
            return dirs * (cv[xx] / cv[e] - 1) - cost
        real_parts.append(stat(0))
        for k in range(n):
            null[k] += stat(int(rng.integers(48, T - 48))).sum()
    real = np.concatenate(real_parts).sum()
    return float((np.sum(null >= real) + 1) / (n + 1))


def main(fut_root):
    tr = run(fut_root, with_limit=True)
    d = daily(tr)
    btc = pd.read_csv(Path(fut_root) / "perp_1d" / "BTCUSDT.csv.gz", index_col=0, parse_dates=True)["open"]
    btc_r = (btc.shift(-1) / btc - 1).loc[VAL[0]:VAL[1]]
    a_ann, beta, a_t = C.alpha_t(d, btc_r)
    tr2 = run(fut_root, cost_mult=2.0)
    grid = {"sma5_exit": float(tr["market"].sum())}
    for H in (6, 12, 24, 48):
        g = run(fut_root, exit_sma5=False, hold=H)
        grid[f"hold_{H}"] = float(g["market"].sum())
    cc = tr.groupby("symbol")["market"].sum()
    v = {"trades": int(len(tr)), "market_mean_bps": float(tr["market"].mean() * 1e4),
         "gross_mean_bps": float(tr["gross"].mean() * 1e4), "ref_mean_bps": float(tr["ref"].mean() * 1e4),
         "limit_both_per_signal_bps": float(tr["limit_both"].mean() * 1e4), "fill_rate": float(tr["filled"].mean()),
         "sharpe": C.sharpe(d), "gross_sharpe": C.sharpe(daily(tr, "gross")), "sharpe_limit_both": C.sharpe(daily(tr, "limit_both")),
         "by_year": C.yearly_sharpe(d), "p_boot": C.block_boot_p(d), "p_perm": perm_p(fut_root, tr),
         "sharpe_2x": C.sharpe(daily(tr2)), "alpha_ann": a_ann, "beta": beta, "alpha_t": a_t,
         "grid_total_return": grid, "grid_val_positive": float(np.mean([x > 0 for x in grid.values()])),
         "per_coin_bps": {k: float(v_ * 1e4) for k, v_ in tr.groupby("symbol")["market"].mean().items()},
         "max_coin_profit_share": float(cc.max() / cc[cc > 0].sum()) if (cc > 0).any() and cc.sum() > 0 else float("nan"),
         "ann_return": float(d.mean() * 365), "mdd": float((d.cumsum() - d.cumsum().cummax()).min())}
    print(json.dumps(v, indent=1, default=float))
    rep = {"families": {"A_pullback_1h_perp8": {"selected": "r10 SMA5 exit, 8 liquid perps, market execution",
                                               "stage1_pass": True, "validation": v, "directional": True}}}
    (OUT / "pullback_validation.json").write_text(json.dumps(rep, indent=1, default=float))
    C.registry_append([{"section": "A", "strategy": "A_pullback_1h_perp8", "params": "r10,sma5,market", "period": "val",
                        "sharpe": v["sharpe"], "gross_sharpe": v["gross_sharpe"], "p_boot": v["p_boot"], "p_perm": v["p_perm"],
                        "alpha_t": v["alpha_t"], "sharpe_2x": v["sharpe_2x"], "y2024": v["by_year"].get(2024),
                        "y2025": v["by_year"].get(2025), "note": "single validation run"}])
    return v


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/futdata")
