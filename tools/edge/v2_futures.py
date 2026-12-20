"""PROTOCOL_v2 section C1-C3 on real Binance USD-M perpetual data (branch data-futures) + spot history.

C1 funding carry, delta-neutral: long spot + short perp on the top-q (of PIT top 20) by trailing 7-day funding
   (positive only). P&L = spot return - perp return + funding received; 4 legs of costs (spot 0.10% + perp 0.05%
   + slippage on each leg's change).
C2 cross-sectional basis: short the q perps with the highest 24h mean premium index, long the q lowest; perp-only.
C3 OI / price: sign(24h return) x sign(24h OI change); 24h or 72h horizon (72h = mean of the last 3 daily signals).
Same stage-1 / validation rules as v2_lowfreq. Missing data is never filled with invented values: a coin-day
without the required series simply cannot be traded.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.edge import v2_common as C                                  # noqa: E402
from tools.edge import v2_lowfreq as V                                 # noqa: E402

OUT = Path("docs/edge/v2")


def read_dir(d, col):
    out = {}
    for f in sorted(Path(d).glob("*.csv.gz")):
        df = pd.read_csv(f, index_col=0, parse_dates=True)
        if col in df.columns:
            out[f.name[:-7]] = pd.to_numeric(df[col], errors="coerce")
    return pd.DataFrame(out).sort_index()


def load(spot_root, fut_root):
    D = V.load(spot_root)
    idx = D["close"].index
    fo = read_dir(Path(fut_root) / "perp_1d", "open").reindex(idx)
    fc = read_dir(Path(fut_root) / "perp_1d", "close").reindex(idx)
    prem = read_dir(Path(fut_root) / "premium_1h", "close")
    prem_d = prem.resample("1D").mean().reindex(idx)                     # mean premium over the UTC day
    mdir = Path(fut_root) / "metrics_1h"
    oi = read_dir(mdir, "sum_open_interest_value")
    oi_d = oi.resample("1D").last().reindex(idx)                         # OI at the end of the day
    D.update({"perp_open": fo, "perp_close": fc, "premium": prem_d, "oi": oi_d})
    return D


def c1_carry(D, p):
    E = V.elig(D, 20) & D["perp_open"].notna() & D["open"].notna()
    f7 = D["funding"].rolling(7, min_periods=5).sum().where(E)
    rk = f7.rank(axis=1, ascending=False)
    pick = (rk <= p["q"]) & (f7 > 0)
    w = pick.astype(float).div(pick.sum(axis=1).clip(lower=p["q"]), axis=0)   # equal weight; cash if few qualify
    return w                                                                    # weight on EACH leg


def c2_basis(D, p):
    E = V.elig(D, 20) & D["perp_open"].notna() & D["premium"].notna()
    pr = D["premium"].where(E)
    n = pr.notna().sum(axis=1)
    rk = pr.rank(axis=1, ascending=False)
    short = rk <= p["q"]
    long_ = rk.gt(n.sub(p["q"]), axis=0) & pr.notna()
    w = long_.astype(float) * (0.5 / p["q"]) - short.astype(float) * (0.5 / p["q"])
    return w.mul((n >= 2 * p["q"] + 2).astype(float), axis=0)


def c3_oi(D, p):
    E = V.elig(D, 20) & D["perp_open"].notna() & D["oi"].notna()
    r = D["perp_close"] / D["perp_close"].shift(1) - 1
    doi = D["oi"] / D["oi"].shift(1) - 1
    sig = (np.sign(r) * np.sign(doi)).where(E)
    if p["h"] == 72:
        sig = sig.rolling(3, min_periods=1).mean().where(E)
    w = (sig / D["vol"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def run_carry(D, W, cost_mult=1.0):
    """Two legs: +W spot (spot fee), -W perp (taker fee, receives funding)."""
    spot = C.backtest_weights(W, D["open"], D["slip"], None, fee=C.FEE_SPOT, cost_mult=cost_mult)
    perp = C.backtest_weights(-W, D["perp_open"], D["slip"], D["funding"], fee=C.FEE_TAKER, cost_mult=cost_mult)
    out = {k: spot[k] + perp[k] for k in ("net", "gross", "cost", "fees_slip", "funding", "turnover")}
    out["pos"] = spot["pos"]
    out["contrib"] = spot["contrib"] + perp["contrib"]
    out["basis_pnl"] = spot["gross"] + perp["gross"]
    return out


def run_perp(D, W, cost_mult=1.0):
    return C.backtest_weights(W, D["perp_open"], D["slip"], D["funding"], fee=C.FEE_TAKER, cost_mult=cost_mult)


FAMILIES = {
    "C1_funding_carry": (c1_carry, [{"q": 3}, {"q": 5}], run_carry, "2020-01-01"),
    "C2_xs_basis": (c2_basis, [{"q": 3}, {"q": 5}], run_perp, "2020-01-01"),
    "C3_oi_price": (c3_oi, [{"h": 24}, {"h": 72}], run_perp, "2020-10-01"),
}


def wf(results, start):
    oos = []
    for y in (2021, 2022, 2023):
        best = max(results, key=lambda k: np.nan_to_num(C.sharpe(results[k]["net"].loc[start:f"{y-1}-12-31"]), nan=-9))
        oos.append(results[best]["net"].loc[f"{y}-01-01":f"{y}-12-31"])
    return C.sharpe(pd.concat(oos))


def perm_p(D, W, runner, n=200, seed=2):
    rng = np.random.default_rng(seed)
    a, b = C.PERIODS["val"]
    real = C.sharpe(runner(D, W)["net"].loc[a:b])
    vals = []
    for _ in range(n):
        k = int(rng.integers(30, len(W) - 30))
        sh = pd.DataFrame(np.roll(W.values, k, axis=0), index=W.index, columns=W.columns)
        vals.append(C.sharpe(runner(D, sh)["net"].loc[a:b]))
    vals = np.array([v for v in vals if np.isfinite(v)])
    return float((np.sum(vals >= real) + 1) / (len(vals) + 1))


def main(spot_root, fut_root):
    D = load(spot_root, fut_root)
    cov = {k: {"symbols": int(D[k].notna().any().sum()), "first": str(D[k].dropna(how="all").index.min().date())}
           for k in ("perp_open", "premium", "oi", "funding")}
    print("coverage", cov, flush=True)
    report = {"coverage": cov, "families": {}}
    reg = []
    for fam, (fn, grid, runner, start) in FAMILIES.items():
        res, Ws = {}, {}
        dev = (start, C.PERIODS["dev"][1])
        for prm in grid:
            key = json.dumps(prm, sort_keys=True)
            Ws[key] = fn(D, prm)
            res[key] = runner(D, Ws[key])
            s = C.summarise(res[key], dev, D["btc_ret"])
            extra = {}
            if "basis_pnl" in res[key]:
                a, b = dev
                extra = {"funding_received_ann": float(-res[key]["funding"].loc[a:b].mean() * 365),
                         "basis_pnl_ann": float(res[key]["basis_pnl"].loc[a:b].mean() * 365),
                         "costs_ann": float(res[key]["fees_slip"].loc[a:b].mean() * 365)}
            print(f"{fam} {key} dev net {s['sharpe']:+.2f} gross {s['gross_sharpe']:+.2f} ann {s['ann_ret']:+.3f} "
                  f"years {s['by_year']} {extra}", flush=True)
            reg.append({"section": "C", "strategy": fam, "params": key, "period": "dev", "sharpe": s["sharpe"],
                        "gross_sharpe": s["gross_sharpe"], "breakeven_bps": s["breakeven_bps"], "alpha_t": s.get("alpha_t")})
            report["families"].setdefault(fam, {"grid": {}})["grid"][key] = {**s, **extra}
        dev_sh = {k: C.sharpe(v["net"].loc[dev[0]:dev[1]]) for k, v in res.items()}
        w_oos = wf(res, start)
        plateau = float(np.mean([v > 0 for v in dev_sh.values()]))
        best = max(dev_sh, key=lambda k: np.nan_to_num(dev_sh[k], nan=-9))
        stage1 = bool(w_oos > 0 and plateau >= 0.5)
        fo = report["families"][fam]
        fo.update({"wf_oos_sharpe": w_oos, "dev_plateau": plateau, "selected": best, "stage1_pass": stage1})
        if stage1:
            bt = res[best]
            a, b = C.PERIODS["val"]
            v = C.summarise(bt, "val", D["btc_ret"])
            v["p_boot"] = C.block_boot_p(bt["net"].loc[a:b])
            v["p_perm"] = perm_p(D, Ws[best], runner)
            v["sharpe_2x"] = C.sharpe(runner(D, Ws[best], 2.0)["net"].loc[a:b])
            v["grid_val_positive"] = float(np.mean([C.sharpe(r["net"].loc[a:b]) > 0 for r in res.values()]))
            if "basis_pnl" in bt:
                v["funding_received_ann"] = float(-bt["funding"].loc[a:b].mean() * 365)
                v["basis_pnl_ann"] = float(bt["basis_pnl"].loc[a:b].mean() * 365)
            pv = bt["pos"].loc[a:b]
            src = D["open"] if runner is run_carry else D["perp_open"]
            rv = (src.shift(-1) / src - 1).loc[a:b]
            cc = (pv * rv.fillna(0)).sum() if runner is not run_carry else bt["contrib"]
            v["max_coin_profit_share"] = float(cc.max() / cc[cc > 0].sum()) if (cc > 0).any() and cc.sum() > 0 else float("nan")
            fo["validation"] = v
            reg.append({"section": "C", "strategy": fam, "params": best, "period": "val", "sharpe": v["sharpe"],
                        "gross_sharpe": v["gross_sharpe"], "breakeven_bps": v["breakeven_bps"], "p_boot": v["p_boot"],
                        "p_perm": v["p_perm"], "alpha_t": v.get("alpha_t"), "sharpe_2x": v["sharpe_2x"],
                        "y2024": v["by_year"].get(2024), "y2025": v["by_year"].get(2025), "note": "single validation run"})
            print(f"  VALIDATION {fam}: {json.dumps(v, default=float)}", flush=True)
        else:
            print(f"  {fam} fails stage 1 (wf {w_oos:+.2f}, plateau {plateau:.0%})", flush=True)
    (OUT / "futures_families.json").write_text(json.dumps(report, indent=1, default=float))
    C.registry_append(reg)
    return report


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/hist", sys.argv[2] if len(sys.argv) > 2 else "/home/claude/futdata")
