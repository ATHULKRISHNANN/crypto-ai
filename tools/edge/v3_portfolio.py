"""Cycle 3 / section 6: portfolio-level diagnostics on DEVELOPMENT data (2019-2025).
Return streams: H3-1 selected, H3-3, H3-2 best USDT-M execution (diagnostic), v2 B1/B2/B4 selections, the four v1
daily shadow definitions (backtest only), BTC and equal-weight benchmarks. No combination is formed here:
PROTOCOL_v3 s6 allows combining only streams that passed both development and holdout."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from engine import fees as FEES                              # noqa: E402
from tools.edge import lab as L                              # noqa: E402
from tools.edge import v2_common as C                        # noqa: E402
from tools.edge import v2_lowfreq as V                       # noqa: E402
from tools.edge.run import build_ctx                         # noqa: E402
from tools.edge.v3_mnm import betas, mnm                     # noqa: E402
from tools.edge.v3_features_combo import combo_weights       # noqa: E402

OUT = Path("docs/edge/v3")
DEV = ("2019-01-01", "2025-12-31")


def pullback_daily(fut_root):
    from tools.edge import v3_pullback_exec as X
    spreads = pd.read_csv(Path(fut_root) / "spreads.csv")
    frames = []
    for s in X.SYMS:
        h = pd.read_csv(Path(fut_root) / "perp_1h" / f"{s}.csv.gz", index_col=0, parse_dates=True).loc[:X.DEV_END]
        tr = [t for t in X.trades(h, **X.EXITS["sma5"]) if t["entry_bar"] >= pd.Timestamp("2021-01-01")]
        W = X.windows(tr, X.load_m1(fut_root, "m1", s).loc[:X.DEV_END + pd.Timedelta(days=2)], h)
        hs = float(spreads.loc[spreads.symbol == s, "median_spread"].median() / 2) if (spreads.symbol == s).any() else 1e-4
        W["symbol"] = s
        frames.append(X.price(W, "postonly_both", 1, FEES.get("hyperliquid_tier0"), hs * np.ones(len(W))))
    P = pd.concat(frames)
    d = P.assign(day=pd.to_datetime(P["entry"]).dt.normalize()).groupby("day")["net"].sum() / len(X.SYMS)
    return d.reindex(pd.date_range("2021-01-01", DEV[1])).fillna(0.0)


def main(root, fut_root):
    D = V.load(root)
    D = {k: (v.loc[:DEV[1]] if isinstance(v, (pd.DataFrame, pd.Series)) else v) for k, v in D.items()}
    B = betas(D)
    streams, turnover, costs = {}, {}, {}
    def add(name, bt):
        streams[name] = bt["net"].loc[DEV[0]:DEV[1]]
        turnover[name] = float(bt["turnover"].loc[DEV[0]:DEV[1]].mean())
        costs[name] = float(bt["cost"].loc[DEV[0]:DEV[1]].mean() * 365)
    add("H3-1 mnm (selected)", V.run_bt(D, mnm(D, {"L": 14, "reb": 14, "m": 8, "hold": 0, "beta": False}, B)))
    add("H3-3 feature combo", V.run_bt(D, combo_weights(D, B)))
    add("v2 B1 tsmom L/S", V.run_bt(D, V.b1_tsmom_ls(D, {"L": 30, "reb": 7, "u": 10})))
    add("v2 B2 tsmom long", V.run_bt(D, V.b2_tsmom_long(D, {"L": 30, "reb": 7, "u": 10})))
    add("v2 B4 vol-managed EW10", V.run_bt(D, V.b4_volmanaged(D, {"win": 60})))
    P, ctx = build_ctx(root, "1d")
    from engine.portfolio_shadow import STRATS
    for name, (fam, prm, which) in STRATS.items():
        sig = L.signals(fam, P, prm, ctx)
        if which:
            sig = L.apply_regime(sig, ctx, which)
        bt = L.backtest(sig, P, ctx)
        streams[f"v1 {name}"] = bt["net"].loc[DEV[0]:DEV[1]]
        turnover[f"v1 {name}"] = float(bt["turnover"].loc[DEV[0]:DEV[1]].mean())
        costs[f"v1 {name}"] = float(bt["cost"].loc[DEV[0]:DEV[1]].mean() * 365)
    pb = pullback_daily(fut_root)
    streams["H3-2 pullback (USDT-M, Hyperliquid fees, post-only both) 2021+"] = pb
    btc = D["btc_ret"].loc[DEV[0]:DEV[1]]
    E = V.elig(D, 10)
    ew = E.astype(float).div(E.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    ewr = C.backtest_weights(ew, D["open"], D["slip"] * 0, None, fee=0)["net"].loc[DEV[0]:DEV[1]]
    S = pd.DataFrame(streams).fillna(0.0)
    out = {"streams": {}}
    for k in S:
        x = S[k].loc[S[k].ne(0).idxmax():] if S[k].ne(0).any() else S[k]
        a_b, beta_b, t_b = C.alpha_t(x, btc)
        _, beta_e, _ = C.alpha_t(x, ewr)
        cum = x.cumsum()
        out["streams"][k] = {"sharpe": C.sharpe(x), "ann_net": float(x.mean() * 365), "ann_vol": float(x.std() * np.sqrt(365)),
                             "mdd": float((cum - cum.cummax()).min()), "beta_btc": beta_b, "alpha_t_btc": t_b,
                             "beta_ew10": beta_e, "turnover_per_day": turnover.get(k), "cost_ann": costs.get(k),
                             "by_year": C.yearly_sharpe(x)}
    common = S.loc["2021-01-01":]
    out["correlation_2021_2025"] = common.corr().round(3).to_dict()
    vol = common.std()
    w = (1 / vol) / (1 / vol).sum()
    cov = common.cov()
    port_var = float(w @ cov @ w)
    mrc = (w * (cov @ w)) / port_var
    out["inverse_vol_diagnostic"] = {"weights": w.round(4).to_dict(), "marginal_risk_contribution": mrc.round(4).to_dict(),
                                     "note": "diagnostic only - most streams failed validation; no combination is proposed"}
    out["benchmarks"] = {"btc_buy_hold_sharpe": C.sharpe(btc), "ew10_sharpe": C.sharpe(ewr)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "portfolio_dev.json").write_text(json.dumps(out, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(out["streams"]).T.drop(columns="by_year").round(3).to_string())
    print(common.corr().round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/hist", sys.argv[2] if len(sys.argv) > 2 else "/home/claude/futdata")
