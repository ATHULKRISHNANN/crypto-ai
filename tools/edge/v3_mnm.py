"""Cycle 3 / H3-1: market-neutral momentum construction study (DEVELOPMENT DATA ONLY, 2019-2025).
Grid and gates: docs/edge/PROTOCOL_v3.md s3. Writes docs/edge/v3/mnm_dev.json, updates research/hypotheses/H3-1.yaml."""
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.edge import v2_common as C                     # noqa: E402
from tools.edge import v2_lowfreq as V                    # noqa: E402
from tools.edge import infra                               # noqa: E402

OUT = Path("docs/edge/v3")
DEV = ("2019-01-01", "2025-12-31")
CAP = 0.15


def betas(D, win=90):
    r = D["close"].pct_change()
    b = r["BTCUSDT"]
    cov = r.rolling(win, min_periods=60).cov(b)
    return cov.div(b.rolling(win, min_periods=60).var(), axis=0)


def mnm(D, p, B=None):
    E = V.elig(D, 20)
    mom = (D["close"] / D["close"].shift(p["L"]) - 1).where(E)
    inv = (1 / D["vol"]).replace([np.inf, -np.inf], np.nan)
    idx = D["close"].index
    reb = V.rebal_mask(idx, p["reb"]).values
    cols = list(D["close"].columns)
    W = np.zeros((len(idx), len(cols)))
    longs, shorts = {}, {}                       # coin -> entry index
    cur = np.zeros(len(cols))
    for t in range(len(idx)):
        if reb[t]:
            m = mom.iloc[t].dropna()
            if len(m) >= 12:
                top = m.rank(ascending=False)
                bot = m.rank(ascending=True)
                el = set(m.index)
                keepL = {c: e for c, e in longs.items() if c in el and (top[c] <= p["m"] or t - e < p["hold"])}
                keepS = {c: e for c, e in shorts.items() if c in el and (bot[c] <= p["m"] or t - e < p["hold"])}
                for c in top.sort_values().index:
                    if len(keepL) >= 5:
                        break
                    if c not in keepL and c not in keepS and top[c] <= 5:
                        keepL[c] = t
                for c in bot.sort_values().index:
                    if len(keepS) >= 5:
                        break
                    if c not in keepS and c not in keepL and bot[c] <= 5:
                        keepS[c] = t
                longs, shorts = keepL, keepS
            else:
                longs, shorts = {}, {}
            w = np.zeros(len(cols))
            for leg, sign in ((longs, 1), (shorts, -1)):
                if not leg:
                    continue
                iv = inv.iloc[t][list(leg)].fillna(inv.iloc[t].median())
                ww = (iv / iv.sum() * 0.5).clip(upper=CAP)
                for c, v in ww.items():
                    w[cols.index(c)] = sign * v
            if p["beta"] and B is not None and longs and shorts:
                bt = B.iloc[t]
                bl = sum(w[cols.index(c)] * bt.get(c, np.nan) for c in longs)
                bs = sum(-w[cols.index(c)] * bt.get(c, np.nan) for c in shorts)
                if np.isfinite(bl) and np.isfinite(bs) and bl > 0 and bs > 0:
                    a, b_ = 2 * bs / (bl + bs), 2 * bl / (bl + bs)
                    a, b_ = min(max(a, 0.5), 1.5), min(max(b_, 0.5), 1.5)
                    w = np.where(w > 0, w * a, w * b_)
            cur = w
        W[t] = cur
    Wd = pd.DataFrame(W, index=idx, columns=cols)
    return C.buffered(Wd, pd.Series(reb, index=idx))


def leg_funding(bt, D, a, b):
    pos = bt["pos"].loc[a:b]
    f = D["funding"].reindex_like(pos)
    fl = ((pos.clip(lower=0) * f.fillna(0)).sum(axis=1) + (pos.clip(lower=0) * f.isna() * 0.0003).sum(axis=1)).mean() * 365
    fs = ((pos.clip(upper=0) * f.fillna(0)).sum(axis=1) + (pos.clip(upper=0).abs() * f.isna() * 0.0003).sum(axis=1)).mean() * 365
    return float(fl), float(fs)


def clusters(D, W, a, b, k=4):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    r = D["close"].pct_change()
    expo = []
    for t in W.loc[a:b].index[::28]:
        w = W.loc[t]
        names = w[w != 0].index
        if len(names) < 6:
            continue
        c = r[names].loc[:t].tail(90).corr().fillna(0).values
        dist = squareform(np.clip(1 - c, 0, 2), checks=False)
        lab = fcluster(linkage(dist, "average"), k, "maxclust")
        net = pd.Series(w[names].values).groupby(lab).sum().abs()
        expo.append(net.max() / w[names].abs().sum())
    return {"mean_max_cluster_net_share": float(np.mean(expo)) if expo else float("nan"),
            "p90_max_cluster_net_share": float(np.quantile(expo, 0.9)) if expo else float("nan")}


def main(root):
    D = V.load(root)
    D = {k: (v.loc[:DEV[1]] if isinstance(v, (pd.DataFrame, pd.Series)) else v) for k, v in D.items()}
    infra.assert_dev_only(D["close"].index)
    B = betas(D)
    grid = [dict(L=L, reb=r, m=m, hold=h, beta=bt) for L, r, m, h, bt in product((14, 28), (7, 14), (5, 8), (0, 28), (False, True))]
    res, Ws = {}, {}
    rows = []
    for p in grid:
        key = json.dumps(p, sort_keys=True)
        Ws[key] = mnm(D, p, B)
        bt = V.run_bt(D, Ws[key])
        res[key] = bt
        s = C.summarise(bt, DEV, D["btc_ret"])
        rows.append({**p, "sharpe": s["sharpe"], "gross": s["gross_sharpe"], "turnover": s["turnover_per_day"],
                     "fees_slip_ann": s["fees_slip_ann"], "funding_ann": s["funding_ann"], "mkt_beta": s.get("beta"),
                     "by_year": s["by_year"]})
        print(f"{key} net {s['sharpe']:+.2f} gross {s['gross_sharpe']:+.2f} turn {s['turnover_per_day']:.3f} "
              f"beta {s.get('beta', 0):+.2f} yrs {s['by_year']}", flush=True)
    G = pd.DataFrame(rows)
    # walk-forward OOS 2021-2025
    oos = []
    picks = {}
    for y in range(2021, 2026):
        best = max(res, key=lambda k: np.nan_to_num(C.sharpe(res[k]["net"].loc["2019-01-01":f"{y-1}-12-31"]), nan=-9))
        picks[y] = best
        oos.append(res[best]["net"].loc[f"{y}-01-01":f"{y}-12-31"])
    wf = C.sharpe(pd.concat(oos))
    dev_sh = {k: C.sharpe(v["net"].loc[DEV[0]:DEV[1]]) for k, v in res.items()}
    best = max(dev_sh, key=lambda k: np.nan_to_num(dev_sh[k], nan=-9))
    sel = res[best]
    s2x = C.sharpe(V.run_bt(D, Ws[best], 2.0)["net"].loc[DEV[0]:DEV[1]])
    plateau = float(np.mean([v > 0 for v in dev_sh.values()]))
    n_trials = 332 + 95 + len(grid)
    dsr = C.deflated_sharpe(sel["net"].loc[DEV[0]:DEV[1]], list(dev_sh.values()), n_trials)
    # paired effects of turnover reduction (everything else equal)
    def paired(col, a, b):
        keys = [k for k in ("L", "reb", "m", "hold", "beta") if k != col]
        g = G.drop(columns=["by_year"]).copy()
        g["beta"] = g["beta"].astype(int)
        A = g[g[col] == (int(a) if col == "beta" else a)]
        Bq = g[g[col] == (int(b) if col == "beta" else b)]
        df = A.merge(Bq, on=keys, suffixes=("_a", "_b"))
        d_sh = df["sharpe_b"] - df["sharpe_a"]
        return {"pairs": int(len(df)), "mean_d_net_sharpe": float(d_sh.mean()),
                "mean_d_gross_sharpe": float((df["gross_b"] - df["gross_a"]).mean()),
                "mean_d_turnover": float((df["turnover_b"] - df["turnover_a"]).mean()),
                "mean_d_cost_ann": float((df["fees_slip_ann_b"] - df["fees_slip_ann_a"]).mean()),
                "share_improved": float((d_sh > 0).mean())}
    effects = {"exit_buffer_5_to_8": paired("m", 5, 8), "min_hold_0_to_28": paired("hold", 0, 28),
               "rebalance_7_to_14": paired("reb", 7, 14), "beta_neutral_off_to_on": paired("beta", False, True),
               "lookback_14_to_28": paired("L", 14, 28)}
    ss = C.summarise(sel, DEV, D["btc_ret"])
    fl, fs = leg_funding(sel, D, *DEV)
    cc = sel["pos"].loc[DEV[0]:DEV[1]]
    rv = (D["open"].shift(-1) / D["open"] - 1).loc[DEV[0]:DEV[1]]
    contrib = (cc * rv.fillna(0)).sum()
    reg = D["regime"].loc[DEV[0]:DEV[1]]
    out = {"grid": rows, "wf_oos_sharpe": wf, "wf_picks": picks, "plateau": plateau, "selected": best,
           "selected_summary": ss, "sharpe_2x": s2x, "deflated_sharpe": dsr, "n_trials_cumulative": n_trials,
           "funding_ann_long_leg": fl, "funding_ann_short_leg": fs, "turnover_effects": effects,
           "cluster_exposure": clusters(D, Ws[best], *DEV),
           "concentration": {"max_coin_profit_share": float(contrib.max() / contrib[contrib > 0].sum()) if contrib.sum() > 0 else float("nan"),
                             "top_coins": {k: float(v) for k, v in contrib.sort_values(ascending=False).head(5).items()},
                             "max_weight": float(cc.abs().max().max())},
           "by_regime": {g: C.sharpe(sel["net"].loc[DEV[0]:DEV[1]][reg == g]) for g in ("bull", "bear", "sideways")}}
    out["dev_pass"] = bool(wf > 0 and plateau >= 0.5 and s2x > 0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mnm_dev.json").write_text(json.dumps(out, indent=1, default=float))
    hf = Path("research/hypotheses/H3-1.yaml")
    h = yaml.safe_load(hf.read_text())
    h.update({"status": "holdout_candidate" if out["dev_pass"] else "dev_failed", "selected": json.loads(best),
              "dev": {"wf_oos_sharpe": round(wf, 3), "plateau": plateau, "dev_sharpe": round(ss["sharpe"], 3),
                      "sharpe_2x": round(s2x, 3), "deflated_sharpe": round(dsr, 3)}})
    hf.write_text(yaml.safe_dump(h, sort_keys=False))
    C.registry_replace("H3-1", [{"section": "H3-1", "strategy": "mnm", "params": json.dumps({k: r[k] for k in ("L", "reb", "m", "hold", "beta")}),
                        "period": "dev2019-2025", "sharpe": r["sharpe"], "gross_sharpe": r["gross"], "note": "cycle3 dev"} for r in rows])
    infra.log_experiment("H3-1 mnm dev", "PROTOCOL_v3", {"grid": len(grid)}, {"wf": wf, "plateau": plateau, "selected": best,
                         "dev_sharpe": ss["sharpe"], "sharpe_2x": s2x, "dsr": dsr}, ["spot_history"], "development")
    print(json.dumps({k: out[k] for k in ("wf_oos_sharpe", "plateau", "selected", "sharpe_2x", "deflated_sharpe", "dev_pass", "turnover_effects", "by_regime", "concentration", "cluster_exposure", "funding_ann_long_leg", "funding_ann_short_leg")}, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/hist")
