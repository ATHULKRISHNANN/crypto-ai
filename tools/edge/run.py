"""Run the pre-registered edge programme (docs/edge/PROTOCOL.md) and write the registry + results.

    python tools/edge/run.py <data-history dir> [--quick]
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import lab as L  # noqa: E402

DEV = ("2019-01-01", "2023-12-31")
VAL = ("2024-01-01", "2025-12-31")
TEST = ("2026-01-01", "2026-12-19")
WF_YEARS = (2021, 2022, 2023)
OUT = Path(__file__).resolve().parents[2] / "docs" / "edge"


def grid(fam):
    g = {
        "trend": [{"n": n, "long_only": lo} for n in (20, 50, 100, 200) for lo in (False, True)],
        "tsmom": [{"L": x} for x in (7, 14, 30, 60, 90)],
        "meanrev": [{"k": k, "L": x} for k in (1.5, 2, 2.5) for x in (10, 20)],
        "volbreak": [{"k": k, "H": h} for k in (0.5, 1, 1.5) for h in (3, 10)],
        "squeeze": [{"p": p, "N": n} for p in (0.1, 0.2) for n in (20, 40)],
        "srrev": [{"N": n, "H": h} for n in (20, 55) for h in (5, 10)],
        "pullback": [{"r": r} for r in (10, 20, 30)],
        "volbo": [{"N": n, "m": m} for n in (20, 55) for m in (1.5, 2.5)],
        "rsbtc": [{"n": n} for n in (20, 50, 100)],
        "xsmom": [{"L": x, "q": q} for x in (7, 14, 30, 60) for q in (0.1, 0.2)],
        "funding": [{"kind": "carry", "q": q} for q in (0.1, 0.2)] + [{"kind": "contrarian", "q": 0.0}],
        "htf": [{"kind": "sma10w"}, {"kind": "donchian20w"}],
    }
    return g[fam]


FAMS_BY_TF = {
    "1d": ["trend", "tsmom", "meanrev", "volbreak", "squeeze", "srrev", "pullback", "volbo", "rsbtc", "xsmom", "funding", "htf"],
    "4h": ["trend", "tsmom", "meanrev", "volbreak", "squeeze", "srrev", "pullback", "volbo", "rsbtc", "xsmom"],
    "1h": ["trend", "tsmom", "meanrev", "volbreak", "squeeze", "srrev", "pullback", "volbo", "rsbtc"],
}


def scale_params(fam, prm, tf):
    """Lookbacks in the grid are in BARS for every timeframe except cross-sectional momentum, whose L is days."""
    p = dict(prm)
    if fam == "xsmom":
        p["L"] = prm["L"] * {"1d": 1, "4h": 6, "1h": 24}[tf]
    return p


def build_ctx(root, tf):
    top_n = 30 if tf == "1h" else 50
    P = L.load_panel(root, tf)
    syms = list(P["close"].columns)
    liq = L.daily_liquidity(root, syms)
    idx = P["close"].index
    liq_b = L.to_bars(liq, idx) if tf != "1d" else liq.shift(0).reindex(idx)
    bpd = {"1d": 1, "4h": 6, "1h": 24}[tf]
    ctx = {"tf": tf, "bars_per_day": bpd, "ppy": 365, "vol_win": 30 * bpd, "bars_per_week": 7 * bpd}
    ctx["elig"] = L.universe(P, liq_b, top_n, min_hist=200)
    keep = ctx["elig"].columns[ctx["elig"].any()].tolist()      # pairs never eligible can never trade: drop them
    if "BTCUSDT" not in keep:
        keep.append("BTCUSDT")
    P = {k: v[keep] for k, v in P.items()}
    syms = keep
    ctx["elig"] = ctx["elig"][keep]
    liq_b = liq_b.reindex(columns=keep)
    ctx["slip"] = L.slippage_from_liq(liq_b)
    ctx["funding_bar"] = L.load_funding(root, syms, idx)
    ctx["funding_default"] = 0.0001 * 3 / bpd
    fd = L.load_funding(root, syms, pd.date_range(idx[0].normalize(), idx[-1], freq="1D"))
    ctx["funding_daily"] = fd
    btc = pd.read_csv(Path(root) / "spot_1d" / "BTCUSDT.csv.gz", index_col=0, parse_dates=True)["close"]
    s50, s200 = btc.rolling(50).mean(), btc.rolling(200).mean()
    reg = pd.Series(np.where((btc > s200) & (s50 > s200), "bull", np.where((btc < s200) & (s50 < s200), "bear", "sideways")), index=btc.index)
    vol = np.log(btc).diff().rolling(30).std()
    hv = vol > vol.rolling(365, min_periods=180).quantile(0.8)
    reg.index = reg.index + pd.Timedelta(days=1)            # known after the daily close
    hv.index = hv.index + pd.Timedelta(days=1)
    ctx["btc_regime"] = reg.reindex(idx, method="ffill")
    ctx["btc_highvol"] = hv.reindex(idx, method="ffill")
    ctx["btc_regime_daily"] = reg
    return P, ctx


def stats(bt, period, ctx):
    a, b = period
    net_d = bt["net"].loc[a:b].resample("1D").sum()
    gross_d = bt["gross"].loc[a:b].resample("1D").sum()
    cost = bt["cost"].loc[a:b].sum()
    g = bt["gross"].loc[a:b].sum()
    sh = L.sharpe(net_d, 365)
    vol = net_d.std() * np.sqrt(365)
    return {"sharpe": sh, "gross_sharpe": L.sharpe(gross_d, 365),
            "ann_ret_15vol": float(net_d.mean() * 365 * (0.15 / vol)) if vol > 0 else float("nan"),
            "mdd_15vol": float(L.max_dd(net_d * (0.15 / vol))) if vol > 0 else float("nan"),
            "cost_share": float(cost / abs(g)) if g != 0 else float("nan"),
            "turnover_day": float(bt["turnover"].loc[a:b].resample("1D").sum().mean()),
            "days": int(len(net_d))}


def run(root, quick=False, tfs=None):
    tfs = tfs or (["1d"] if quick else ["1d", "4h", "1h"])
    OUT.mkdir(parents=True, exist_ok=True)
    reg_rows, val_rows = [], []
    started = time.strftime("%Y-%m-%d %H:%M", time.gmtime())

    def log(tf, fam, prm, stage, period, st, extra=None):
        reg_rows.append({"run": started, "tf": tf, "family": fam, "params": json.dumps(prm, sort_keys=True),
                         "stage": stage, "period": f"{period[0]}..{period[1]}", **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()},
                         **(extra or {})})

    candidates = []
    timeframe_costs = {}
    for tf in tfs:
        t0 = time.time()
        P, ctx = build_ctx(root, tf)
        print(f"[{tf}] panel {P['close'].shape}, eligible/bar {ctx['elig'].sum(axis=1).median():.0f} ({time.time()-t0:.0f}s)", flush=True)
        for fam in FAMS_BY_TF[tf]:
            if fam == "funding" and ctx["funding_daily"].empty:
                continue
            res = {}
            for prm in grid(fam):
                p2 = scale_params(fam, prm, tf)
                sig = L.signals(fam, P, p2, ctx)
                bt = L.backtest(sig, P, ctx)
                res[json.dumps(prm, sort_keys=True)] = (prm, sig, bt)
                log(tf, fam, prm, "dev", DEV, stats(bt, DEV, ctx))
            # walk-forward inside development
            oos = []
            for Y in WF_YEARS:
                sel_end = f"{Y - 1}-12-01"                     # 30-day embargo before the out-of-sample year
                best = max(res.values(), key=lambda v: np.nan_to_num(L.sharpe(v[2]["net"].loc[DEV[0]:sel_end].resample("1D").sum(), 365), nan=-9))
                oos.append(best[2]["net"].loc[f"{Y}-01-01":f"{Y}-12-31"].resample("1D").sum())
            wf = pd.concat(oos)
            wf_sh = L.sharpe(wf, 365)
            dev_sh = {k: L.sharpe(v[2]["net"].loc[DEV[0]:DEV[1]].resample("1D").sum(), 365) for k, v in res.items()}
            plateau = float(np.mean([x > 0 for x in dev_sh.values() if np.isfinite(x)])) if dev_sh else 0.0
            best_key = max(dev_sh, key=lambda k: np.nan_to_num(dev_sh[k], nan=-9))
            prm, sig, bt = res[best_key]
            dev_st = stats(bt, DEV, ctx)
            passed1 = bool(np.isfinite(wf_sh) and wf_sh > 0 and plateau >= 0.5)
            log(tf, fam, prm, "dev_selected", DEV, dev_st, {"wf_oos_sharpe": round(wf_sh, 3) if np.isfinite(wf_sh) else None,
                                                             "dev_plateau": round(plateau, 2), "stage1_pass": passed1})
            timeframe_costs.setdefault(fam, {})[tf] = {"gross_sharpe": dev_st["gross_sharpe"], "net_sharpe": dev_st["sharpe"],
                                                       "cost_share": dev_st["cost_share"], "turnover_day": dev_st["turnover_day"]}
            print(f"  {tf} {fam:9} best {best_key} dev Sharpe {dev_st['sharpe']:+.2f} (gross {dev_st['gross_sharpe']:+.2f}) "
                  f"WF-OOS {wf_sh:+.2f} plateau {plateau:.0%} -> {'PASS' if passed1 else 'fail'}", flush=True)
            if passed1:
                candidates.append((tf, fam, prm, sig, bt, res, P, ctx, None))
            # phase-5 regime hypotheses on directional families (1d and 4h)
            if tf in ("1d", "4h") and fam in ("trend", "tsmom", "volbreak", "volbo"):
                sig_ls = L.signals(fam, P, dict(R_p2 := scale_params(fam, prm, tf), long_only=False), ctx) if fam == "trend" else sig
                for which in ("bear_shorts", "bull_longs", "highvol"):
                    s2 = L.apply_regime(sig_ls, ctx, which)      # regime filters start from the long-short signal
                    b2 = L.backtest(s2, P, ctx)
                    st2 = stats(b2, DEV, ctx)
                    log(tf, f"{fam}+{which}", prm, "dev_selected", DEV, st2)
                    print(f"     H {fam}+{which}: dev Sharpe {st2['sharpe']:+.2f}", flush=True)
                    if np.isfinite(st2["sharpe"]) and st2["sharpe"] > 0:
                        candidates.append((tf, f"{fam}+{which}", prm, s2, b2, None, P, ctx, which))
            if tf in ("1d", "4h") and fam == "volbo":
                p4 = dict(prm, m=3.5)
                s4 = L.signals("volbo", P, p4, ctx)
                b4 = L.backtest(s4, P, ctx)
                st4 = stats(b4, DEV, ctx)
                log(tf, "volbo_m3.5", p4, "dev_selected", DEV, st4)
                if np.isfinite(st4["sharpe"]) and st4["sharpe"] > 0:
                    candidates.append((tf, "volbo_m3.5", p4, s4, b4, None, P, ctx, None))
        del P

    # ------------------------------------------------------------------ validation (one look per candidate)
    rng = np.random.default_rng(11)
    for tf, fam, prm, sig, bt, res, P, ctx, which in candidates:
        vs = stats(bt, VAL, ctx)
        net_d = bt["net"].loc[VAL[0]:VAL[1]].resample("1D").sum()
        p_boot, ci = L.block_boot_p(net_d, 7, rng=rng)
        p_perm, perm_mean = L.perm_p(sig, P, ctx, VAL, n=(150 if tf == "1d" else 60), rng=rng)
        bt2 = L.backtest(sig, P, ctx, cost_mult=2.0)
        sh2 = L.sharpe(bt2["net"].loc[VAL[0]:VAL[1]].resample("1D").sum(), 365)
        y24 = bt["net"].loc["2024-01-01":"2024-12-31"].sum(); y25 = bt["net"].loc["2025-01-01":"2025-12-31"].sum()
        contrib = (bt["pos"] * (P["open"].shift(-1) / P["open"] - 1)).loc[VAL[0]:VAL[1]].sum()
        tot = contrib.sum()
        top_share = float(contrib.max() / tot) if tot > 0 else float("nan")
        val_plateau = float("nan")
        if res:
            vv = [L.sharpe(v[2]["net"].loc[VAL[0]:VAL[1]].resample("1D").sum(), 365) for v in res.values()]
            val_plateau = float(np.mean([x > 0 for x in vv if np.isfinite(x)]))
        reg = {}
        for name in ("bull", "bear", "sideways"):
            m = (ctx["btc_regime_daily"].reindex(net_d.index) == name)
            reg[name] = L.sharpe(net_d[m], 365) if m.sum() > 30 else float("nan")
        hv = ctx["btc_highvol"].resample("1D").last().reindex(net_d.index).fillna(False).astype(bool)
        reg["highvol"] = L.sharpe(net_d[hv], 365) if hv.sum() > 30 else float("nan")
        row = {"tf": tf, "family": fam, "which": which, "params": json.dumps(prm, sort_keys=True), **vs, "p_boot": p_boot, "ci_daily": ci,
               "p_perm": p_perm, "perm_mean_sharpe": perm_mean, "sharpe_2x_cost": sh2, "pnl_2024": float(y24), "pnl_2025": float(y25),
               "top_coin_share": top_share, "top_coin": str(contrib.idxmax()) if len(contrib) else "", "val_plateau": val_plateau,
               "regime_sharpe": reg}
        val_rows.append(row)
        log(tf, fam, prm, "validation", VAL, vs, {"p_boot": round(p_boot, 4), "p_perm": round(p_perm, 4), "sharpe_2x": round(sh2, 3)})
        print(f"[VAL] {tf} {fam:22} Sharpe {vs['sharpe']:+.2f} p_boot {p_boot:.3f} p_perm {p_perm:.3f} 2x {sh2:+.2f} "
              f"24/25 {y24:+.3f}/{y25:+.3f} top {top_share:.0%} plateau {val_plateau}", flush=True)
    pd.DataFrame(reg_rows).to_csv(OUT / "registry.csv", index=False, mode="a", header=not (OUT / "registry.csv").exists())
    tag = "_".join(tfs)
    (OUT / f"stage_{tag}.json").write_text(json.dumps({"run": started, "validation": val_rows,
                                                       "timeframe_costs": timeframe_costs}, indent=1, default=str))
    return val_rows, timeframe_costs


def finalize(root):
    """BH-FDR across EVERY validated hypothesis from all timeframes, the gates, then the final test once."""
    rows, tfc = [], {}
    for f in sorted(OUT.glob("stage_*.json")):
        d = json.loads(f.read_text())
        rows += d["validation"]
        for k, v in d["timeframe_costs"].items():
            tfc.setdefault(k, {}).update(v)
    pmax = [max(r["p_boot"], r["p_perm"]) if np.isfinite(r["p_boot"]) else np.nan for r in rows]
    fdr = L.bh(pmax, q=0.10)
    for r, ok in zip(rows, fdr):
        gates = {"sharpe>0": r["sharpe"] > 0, "p_boot<.05": r["p_boot"] < 0.05, "p_perm<.05": r["p_perm"] < 0.05,
                 "FDR q.10": bool(ok), "2x cost>0": r["sharpe_2x_cost"] > 0, "2024>0 & 2025>0": r["pnl_2024"] > 0 and r["pnl_2025"] > 0,
                 "top coin<30%": bool(np.isfinite(r["top_coin_share"]) and r["top_coin_share"] < 0.3),
                 "grid plateau>=50%": (r["val_plateau"] >= 0.5) if np.isfinite(r["val_plateau"]) else True}
        r["gates"], r["stage2_pass"] = gates, all(gates.values())
    finals, rng, built = [], np.random.default_rng(13), {}
    for r in rows:
        if not r["stage2_pass"]:
            continue
        tf = r["tf"]
        if tf not in built:
            built[tf] = build_ctx(root, tf)
        P, ctx = built[tf]
        base = r["family"].split("+")[0].replace("_m3.5", "")
        prm = json.loads(r["params"])
        sig = L.signals(base, P, scale_params(base, prm, tf), ctx)
        if r.get("which"):
            if base == "trend":
                sig = L.signals(base, P, dict(scale_params(base, prm, tf), long_only=False), ctx)
            sig = L.apply_regime(sig, ctx, r["which"])
        bt = L.backtest(sig, P, ctx)
        ts = stats(bt, TEST, ctx)
        p_b, ci = L.block_boot_p(bt["net"].loc[TEST[0]:TEST[1]].resample("1D").sum(), 7, rng=rng)
        finals.append({"tf": tf, "family": r["family"], "params": r["params"], **ts, "p_boot": p_b, "ci_daily": ci,
                       "pass": bool(ts["sharpe"] > 0)})
    (OUT / "results.json").write_text(json.dumps({"validation": rows, "final": finals, "timeframe_costs": tfc}, indent=1, default=str))
    return rows, finals, tfc


if __name__ == "__main__":
    if sys.argv[2:3] == ["--finalize"]:
        finalize(sys.argv[1])
    else:
        tfs = [a.split("=")[1] for a in sys.argv[2:] if a.startswith("--tf=")]
        run(sys.argv[1], quick="--quick" in sys.argv, tfs=tfs or None)
