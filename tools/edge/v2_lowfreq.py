"""PROTOCOL_v2 sections B (low-frequency momentum) and C4/C5 (order-flow imbalance, pairs stat-arb).

Daily Binance spot history 2019+ incl. delisted pairs; point-in-time liquidity universes; perp-style costs
(taker 0.05% + liquidity-tiered slippage + actual funding by side). Stage 1 (dev, 2019-2023): walk-forward
(OOS 2021/2022/2023, each picking on all earlier data) net Sharpe > 0 and >= 50% of grid positive. The
config with the best full-dev Sharpe is then evaluated ONCE on validation (2024-2025) with all gates.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.edge import lab as L                                       # noqa: E402
from tools.edge import v2_common as C                                 # noqa: E402

OUT = Path("docs/edge/v2")


# ------------------------------------------------------------------ data
def load(root):
    d = Path(root) / "spot_1d"
    cols = {k: {} for k in ("open", "close", "quote_volume", "tb_quote")}
    for f in sorted(d.glob("*.csv.gz")):
        df = pd.read_csv(f, index_col=0, parse_dates=True)
        if len(df) < 60:
            continue
        for k in cols:
            cols[k][f.name[:-7]] = df[k]
    D = {k: pd.DataFrame(v).sort_index() for k, v in cols.items()}
    idx = pd.date_range("2019-01-01", D["close"].index.max(), freq="1D")
    D = {k: v.reindex(idx) for k, v in D.items()}
    liq = D["quote_volume"].rolling(30, min_periods=20).median()           # known at day close
    D["liq"] = liq
    ok = D["close"].notna()
    cnt = ok.cumsum()
    D["hist"] = cnt - cnt.where(~ok).ffill().fillna(0)
    D["slip"] = L.slippage_from_liq(liq)
    D["vol"] = np.log(D["close"]).diff().rolling(30, min_periods=20).std()
    D["funding"] = L.load_funding(root, list(D["close"].columns), idx)
    D["funding"] = D["funding"].where(D["funding"].ne(0) | D["funding"].notna())
    # a coin with no funding history that day -> NaN (engine charges the conservative default)
    fpath = Path(root) / "funding"
    have = {p.name[:-7] for p in fpath.glob("*.csv.gz")}
    first = {}
    for s in have:
        f = pd.read_csv(fpath / f"{s}.csv.gz", index_col=0, parse_dates=True)
        if len(f):
            first[s] = f.index.min().normalize()
    m = pd.DataFrame(False, index=idx, columns=D["close"].columns)
    for s, t in first.items():
        if s in m.columns:
            m.loc[t:, s] = True
    D["funding"] = D["funding"].where(m)
    btc = D["close"]["BTCUSDT"]
    D["btc_ret"] = (D["open"]["BTCUSDT"].shift(-1) / D["open"]["BTCUSDT"] - 1)
    s50, s200 = btc.rolling(50).mean(), btc.rolling(200).mean()
    D["regime"] = pd.Series(np.where((btc > s200) & (s50 > s200), "bull",
                            np.where((btc < s200) & (s50 < s200), "bear", "sideways")), index=idx)
    return D


def elig(D, n):
    rk = D["liq"].rank(axis=1, ascending=False)
    return (rk <= n) & (D["hist"] >= 200) & D["close"].notna()


def rebal_mask(index, every):
    wk = pd.Series(index.dayofweek == 6, index=index)                     # Sunday close
    if every == 14:
        wk &= pd.Series((index.isocalendar().week.values % 2) == 0, index=index)
    return wk


def ivol(D, sig, E):
    w = (sig / D["vol"]).where(E).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return w


# ------------------------------------------------------------------ strategies (target weights at day close)
def b1_tsmom_ls(D, p):
    E = elig(D, p["u"])
    sig = np.sign(D["close"] / D["close"].shift(p["L"]) - 1)
    w = ivol(D, sig, E)
    w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    return C.buffered(w, rebal_mask(D["close"].index, p["reb"]))


def b2_tsmom_long(D, p):
    E = elig(D, p["u"])
    sig = (D["close"] / D["close"].shift(p["L"]) - 1 > 0).astype(float)
    inv = (1 / D["vol"]).where(E).replace([np.inf, -np.inf], np.nan)
    w = (sig * inv).div(inv.sum(axis=1), axis=0).fillna(0.0)               # cash when few coins trend up
    return C.buffered(w, rebal_mask(D["close"].index, p["reb"]))


def b3_xsmom(D, p):
    E = elig(D, 20)
    r = (D["close"] / D["close"].shift(p["L"]) - 1).where(E)
    rk = r.rank(axis=1, ascending=False)
    n = r.notna().sum(axis=1)
    long_ = rk <= 5
    short = rk.gt(n.sub(5), axis=0) & r.notna()
    inv = (1 / D["vol"]).replace([np.inf, -np.inf], np.nan)
    wl = inv.where(long_)
    ws = inv.where(short)
    w = (wl.div(wl.sum(axis=1), axis=0).fillna(0) * 0.5 - ws.div(ws.sum(axis=1), axis=0).fillna(0) * 0.5)
    w = w.mul((n >= 12).astype(float), axis=0)
    return C.buffered(w, rebal_mask(D["close"].index, p["reb"]))


def b4_volmanaged(D, p):
    E = elig(D, 10)
    ew = E.astype(float).div(E.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    r = (D["close"] / D["close"].shift(1) - 1).fillna(0.0)
    port = (ew.shift(1) * r).sum(axis=1)
    var = port.rolling(p["win"], min_periods=p["win"] // 2).var()
    scale = (var.expanding(min_periods=180).median() / var).clip(upper=2.0).fillna(0.0)   # past data only
    return C.buffered(ew.mul(scale, axis=0), rebal_mask(D["close"].index, 7))


def c4_orderflow(D, p):
    E = elig(D, 20)
    imb = (2 * D["tb_quote"] / D["quote_volume"] - 1).where(D["quote_volume"] > 0)
    m = imb.rolling(p["win"], min_periods=p["win"]).mean().where(E)
    if p["kind"] == "xs":
        rk = m.rank(axis=1, pct=True)
        sig = (m * 0).mask(rk >= 0.8, 1.0).mask(rk <= 0.2, -1.0)
    else:
        sig = np.sign(m)
    w = ivol(D, sig, E)
    return w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def c5_pairs(D, p):
    E20 = elig(D, 20)
    syms = E20.columns[E20.any()].tolist()
    lc = np.log(D["close"][syms])
    rets = lc.diff()
    idx = lc.index
    W = pd.DataFrame(0.0, index=idx, columns=D["close"].columns)
    npairs = pd.Series(0.0, index=idx)
    contrib = []
    for a, b in combinations(syms, 2):
        both = (E20[a] & E20[b]).values
        if both.sum() < 30:
            continue
        x, y = lc[b], lc[a]
        cov = x.rolling(90, min_periods=90).cov(y)
        beta = cov / x.rolling(90, min_periods=90).var()
        spread = y - beta * x                                # uses the beta known at day t
        mu, sd = spread.rolling(90, min_periods=90).mean(), spread.rolling(90, min_periods=90).std()
        z = ((spread - mu) / sd).values
        corr = rets[a].rolling(180, min_periods=150).corr(rets[b]).values
        bv = beta.values
        pos = np.zeros(len(idx))
        cur, age, hb = 0.0, 0, 0.0
        for t in range(len(idx)):
            if cur != 0:
                age += 1
                if (not both[t]) or abs(z[t]) < 0.5 or age >= 20 or not np.isfinite(z[t]):
                    cur, age = 0.0, 0
            if cur == 0 and both[t] and np.isfinite(z[t]) and np.isfinite(corr[t]) and corr[t] > 0.8 \
                    and abs(z[t]) > p["z"] and np.isfinite(bv[t]) and 0 < bv[t] < 5:
                cur, age, hb = -np.sign(z[t]), 0, bv[t]
            pos[t] = cur
            if cur != 0:
                g = 1 + abs(hb)
                W.iat[t, W.columns.get_loc(a)] += cur / g
                W.iat[t, W.columns.get_loc(b)] -= cur * hb / g
                npairs.iat[t] += 1
    return W.div(npairs.clip(lower=10), axis=0)


FAMILIES = {
    "B1_tsmom_ls": (b1_tsmom_ls, [{"L": L_, "reb": r, "u": u} for L_ in (14, 30, 60, 90, 120) for r in (7, 14) for u in (10, 20)], True),
    "B2_tsmom_long": (b2_tsmom_long, [{"L": L_, "reb": r, "u": u} for L_ in (14, 30, 60, 90, 120) for r in (7, 14) for u in (10, 20)], True),
    "B3_xsmom_neutral": (b3_xsmom, [{"L": L_, "reb": r} for L_ in (14, 30, 60, 90) for r in (7, 14)], False),
    "B4_volmanaged_ew10": (b4_volmanaged, [{"win": w} for w in (30, 60)], True),
    "C4a_orderflow_xs": (c4_orderflow, [{"kind": "xs", "win": w} for w in (3, 7)], False),
    "C4b_orderflow_ts": (c4_orderflow, [{"kind": "ts", "win": w} for w in (3, 7)], True),
    "C5_pairs": (c5_pairs, [{"z": z} for z in (2.0, 2.5)], False),
}


def run_bt(D, W, cost_mult=1.0):
    return C.backtest_weights(W, D["open"], D["slip"], D["funding"], cost_mult=cost_mult)


def walk_forward(results):
    """results: {key: bt}. OOS year y uses the config with the best Sharpe on 2019..y-1."""
    oos = []
    for y in (2021, 2022, 2023):
        best = max(results, key=lambda k: np.nan_to_num(C.sharpe(results[k]["net"].loc["2019-01-01":f"{y-1}-12-31"]), nan=-9))
        oos.append(results[best]["net"].loc[f"{y}-01-01":f"{y}-12-31"])
    return C.sharpe(pd.concat(oos))


def perm_p(D, W, period, n=200, seed=2):
    rng = np.random.default_rng(seed)
    a, b = C.PERIODS[period]
    real = C.sharpe(run_bt(D, W)["net"].loc[a:b])
    alive = D["close"].notna()
    vals = []
    T = len(W)
    for _ in range(n):
        k = int(rng.integers(30, T - 30))
        sh = pd.DataFrame(np.roll(W.values, k, axis=0), index=W.index, columns=W.columns).where(alive, 0.0)
        vals.append(C.sharpe(run_bt(D, sh)["net"].loc[a:b]))
    vals = np.array([v for v in vals if np.isfinite(v)])
    return float((np.sum(vals >= real) + 1) / (len(vals) + 1))


def benchmarks(D):
    btc = D["btc_ret"]
    E = elig(D, 10)
    ew = E.astype(float).div(E.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    ew_bt = C.backtest_weights(C.buffered(ew, rebal_mask(D["close"].index, 7), 0.0), D["open"], D["slip"], None, fee=C.FEE_SPOT)
    out = {}
    for per in ("dev", "val"):
        a, b = C.PERIODS[per]
        out[per] = {"btc_buy_hold": {"sharpe": C.sharpe(btc.loc[a:b]), "ann_ret": float(btc.loc[a:b].mean() * 365),
                                     "mdd": float((btc.loc[a:b].cumsum() - btc.loc[a:b].cumsum().cummax()).min()),
                                     "by_year": C.yearly_sharpe(btc.loc[a:b].dropna())},
                    "ew_top10_weekly_spot": C.summarise(ew_bt, per)}
    return out, ew_bt["net"]


def main(root, only=None):
    D = load(root)
    OUT.mkdir(parents=True, exist_ok=True)
    bench, ew_net = benchmarks(D)
    print("benchmarks", json.dumps(bench, default=float)[:600], flush=True)
    report = {"benchmarks": bench, "families": {}}
    reg = []
    for fam, (fn, grid, directional) in FAMILIES.items():
        if only and fam not in only:
            continue
        res, Ws = {}, {}
        for prm in grid:
            key = json.dumps(prm, sort_keys=True)
            Ws[key] = fn(D, prm)
            res[key] = run_bt(D, Ws[key])
            s = C.summarise(res[key], "dev", D["btc_ret"])
            reg.append({"section": fam[:2], "strategy": fam, "params": key, "period": "dev", "sharpe": s["sharpe"],
                        "gross_sharpe": s["gross_sharpe"], "breakeven_bps": s["breakeven_bps"], "alpha_t": s.get("alpha_t")})
            print(f"{fam} {key} dev net {s['sharpe']:+.2f} gross {s['gross_sharpe']:+.2f} alpha_t {s.get('alpha_t', float('nan')):+.2f} years {s['by_year']}", flush=True)
        dev_sh = {k: C.sharpe(v["net"].loc[slice(*C.PERIODS['dev'])]) for k, v in res.items()}
        wf = walk_forward(res)
        plateau = float(np.mean([v > 0 for v in dev_sh.values()]))
        best = max(dev_sh, key=lambda k: np.nan_to_num(dev_sh[k], nan=-9))
        stage1 = bool(wf > 0 and plateau >= 0.5)
        fam_out = {"grid_dev_sharpe": dev_sh, "wf_oos_sharpe": wf, "dev_plateau": plateau, "selected": best,
                   "stage1_pass": stage1, "selected_dev": C.summarise(res[best], "dev", D["btc_ret"]),
                   "directional": directional}
        if stage1:
            # ONE validation evaluation of the pre-selected config; grid share positive is reported as a gate
            bt = res[best]
            v = C.summarise(bt, "val", D["btc_ret"])
            v["alpha_vs_ew10"] = C.alpha_t(bt["net"].loc[slice(*C.PERIODS['val'])], ew_net.loc[slice(*C.PERIODS['val'])])
            v["p_boot"] = C.block_boot_p(bt["net"].loc[slice(*C.PERIODS['val'])])
            v["p_perm"] = perm_p(D, Ws[best], "val")
            v["sharpe_2x"] = C.sharpe(run_bt(D, Ws[best], 2.0)["net"].loc[slice(*C.PERIODS['val'])])
            v["grid_val_positive"] = float(np.mean([C.sharpe(r["net"].loc[slice(*C.PERIODS['val'])]) > 0 for r in res.values()]))
            c = bt["contrib"]  # whole-sample; recompute for val
            pv = bt["pos"].loc[slice(*C.PERIODS['val'])]
            rv = (D["open"].shift(-1) / D["open"] - 1).loc[slice(*C.PERIODS['val'])]
            cc = (pv * rv.fillna(0)).sum()
            v["max_coin_profit_share"] = float(cc.max() / cc[cc > 0].sum()) if (cc > 0).any() and cc.sum() > 0 else float("nan")
            fam_out["validation"] = v
            reg.append({"section": fam[:2], "strategy": fam, "params": best, "period": "val", "sharpe": v["sharpe"],
                        "gross_sharpe": v["gross_sharpe"], "breakeven_bps": v["breakeven_bps"], "p_boot": v["p_boot"],
                        "p_perm": v["p_perm"], "alpha_t": v.get("alpha_t"), "sharpe_2x": v["sharpe_2x"],
                        "y2024": v["by_year"].get(2024), "y2025": v["by_year"].get(2025), "note": "single validation run"})
            print(f"  VALIDATION {fam}: {json.dumps(v, default=float)}", flush=True)
        else:
            print(f"  {fam} fails stage 1 (wf {wf:+.2f}, plateau {plateau:.0%}) -> not validated", flush=True)
        report["families"][fam] = fam_out
    name = "lowfreq.json" if not only else f"lowfreq_{'_'.join(only)}.json"
    (OUT / name).write_text(json.dumps(report, indent=1, default=float))
    C.registry_append(reg)
    return report


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--only=")]
    only = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--only=")]
    main(args[0] if args else "/home/claude/hist", only[0].split(",") if only else None)
