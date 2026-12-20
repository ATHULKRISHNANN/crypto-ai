"""Cycle 3 / H3-2: 1h pullback with realistic retail execution (DEVELOPMENT DATA ONLY: trades entered <= 2025-12-31).

Venues use their own 1-minute books for fills and prices: USDT-M venues use Binance USDT-M 1m (2021+), the
Binance USDC-M promo venue uses Binance USDC-M 1m (2024+). Signals come from USDT-M 1h (the deepest book).
Fill rule: a post-only order fills only if a later 1-minute low (buy) / high (sell) trades THROUGH the limit by
>= thr bp within 60 minutes; partial fills are unobservable, so all-or-nothing; unfilled entries are missed.
Grid, gates, selection: docs/edge/PROTOCOL_v3.md s4. Writes docs/edge/v3/pullback_exec_dev.json.
"""
import json
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from engine import fees as FEES                                    # noqa: E402
from tools.edge import v2_common as C                              # noqa: E402
from tools.edge import infra                                        # noqa: E402
from tools.edge.v2_execution import SYMS, trades                   # noqa: E402

OUT = Path("docs/edge/v3")
DEV_END = pd.Timestamp("2025-12-31 23:59")
DELAYS = (0, 1, 5, 15, 30, 60)
EXITS = {"sma5": dict(exit_sma5=True, hold=10), "hold24": dict(exit_sma5=False, hold=24)}
METHODS = ("market", "postonly_entry", "postonly_both")
THR = (1, 3)
VENUES = ("binance_usdtm_bnb", "binance_usdcm_promo", "bybit_vip0", "okx_regular", "hyperliquid_tier0")


def load_m1(root, sub, s):
    parts = [pd.read_csv(f, index_col=0, parse_dates=True) for f in sorted((Path(root) / sub / s).glob("*.csv.gz"))]
    if not parts:
        return None
    m = pd.concat(parts).sort_index()
    m = m[~m.index.duplicated()]
    return m


def windows(tr, m1, h_venue):
    """Per trade: everything needed to price every method/threshold/fee combination."""
    ts = m1.index.values
    o, hi, lo, cl = (m1[k].values.astype(float) for k in ("open", "high", "low", "close"))
    hv = h_venue["close"]
    out = []
    for t in tr:
        e_t = t["entry_bar"] + pd.Timedelta(hours=1)
        x_t = t["exit_bar"] + pd.Timedelta(hours=1)
        if x_t > DEV_END + pd.Timedelta(days=2):
            continue
        i0, i1 = np.searchsorted(ts, np.datetime64(e_t)), np.searchsorted(ts, np.datetime64(e_t + pd.Timedelta(minutes=60)))
        j0, j1 = np.searchsorted(ts, np.datetime64(x_t)), np.searchsorted(ts, np.datetime64(x_t + pd.Timedelta(minutes=60)))
        if i1 - i0 < 30 or j1 - j0 < 30 or j1 >= len(ts):
            continue
        if t["entry_bar"] not in hv.index or t["exit_bar"] not in hv.index:
            continue
        r = {"symbol": None, "entry": t["entry_bar"], "dir": t["dir"],
             "e_ref": float(hv.loc[t["entry_bar"]]), "x_ref": float(hv.loc[t["exit_bar"]]),
             "e_open": float(o[i0]), "e_low": float(lo[i0:i1].min()), "e_high": float(hi[i0:i1].max()), "e_close60": float(cl[i1 - 1]),
             "x_open": float(o[j0]), "x_low": float(lo[j0:j1].min()), "x_high": float(hi[j0:j1].max()), "x_close60": float(cl[j1 - 1])}
        for k in DELAYS:
            ik = i0 + k
            r[f"e_open_d{k}"] = float(o[ik]) if ik < len(o) else np.nan
        out.append(r)
    return pd.DataFrame(out)


def price(W, method, thr, fee, hs):
    """Returns per-trade frame with components. hs: half-spread (fraction) on market legs."""
    d = W["dir"].values
    thr = thr * 1e-4
    ref = d * (W["x_ref"] / W["e_ref"] - 1)
    if method == "market":
        filled = np.ones(len(W), bool)
        ein, xout = W["e_open"].values, W["x_open"].values
        gross = d * (xout / ein - 1)
        fee_c = 2 * fee["taker"] * np.ones(len(W))
        spread_c = 2 * hs * np.ones(len(W))
    else:
        lim = W["e_ref"].values
        filled = np.where(d > 0, W["e_low"].values < lim * (1 - thr), W["e_high"].values > lim * (1 + thr))
        if method == "postonly_entry":
            xout = W["x_open"].values
            gross = d * (xout / lim - 1)
            fee_c = fee["maker"] + fee["taker"] * np.ones(len(W))
            spread_c = hs * np.ones(len(W))
        else:
            xl = W["x_ref"].values
            xf = np.where(d > 0, W["x_high"].values > xl * (1 + thr), W["x_low"].values < xl * (1 - thr))
            xout = np.where(xf, xl, W["x_close60"].values)
            gross = d * (xout / lim - 1)
            fee_c = fee["maker"] + np.where(xf, fee["maker"], fee["taker"])
            spread_c = np.where(xf, 0.0, hs)
    net = np.where(filled, gross - fee_c - spread_c, 0.0)
    return pd.DataFrame({"entry": W["entry"].values, "symbol": W["symbol"].values, "ref": ref.values, "filled": filled,
                         "gross_exec": np.where(filled, gross, np.nan), "fee": np.where(filled, fee_c, np.nan),
                         "spread": np.where(filled, spread_c, np.nan), "net": net})


def stats(P):
    P = P.copy()
    P["year"] = pd.to_datetime(P["entry"]).dt.year
    by_year = {int(y): float(g["net"].mean() * 1e4) for y, g in P.groupby("year")}
    x = P.sort_values("entry")["net"].values
    n = len(x)
    e = x - x.mean()
    s = (e @ e) / n
    for k in range(1, 6):
        s += 2 * (1 - k / 6) * (e[k:] @ e[:-k]) / n
    t = float(x.mean() / math.sqrt(s / n)) if n > 30 and s > 0 else float("nan")
    filled = P[P["filled"]]
    return {"signals": int(n), "fill_rate": float(P["filled"].mean()), "net_bps_per_signal": float(P["net"].mean() * 1e4),
            "t_nw": t, "by_year_bps": by_year,
            "recon_bps": {"ref_gross_all": float(P["ref"].mean() * 1e4),
                          "ref_gross_filled": float(filled["ref"].mean() * 1e4) if len(filled) else float("nan"),
                          "exec_gross_filled": float(filled["gross_exec"].mean() * 1e4) if len(filled) else float("nan"),
                          "fees_filled": float(filled["fee"].mean() * 1e4) if len(filled) else float("nan"),
                          "spread_filled": float(filled["spread"].mean() * 1e4) if len(filled) else float("nan"),
                          "missed_share": float(1 - P["filled"].mean()),
                          "missed_ref_gross": float(P.loc[~P["filled"], "ref"].mean() * 1e4) if (~P["filled"]).any() else 0.0,
                          "adverse_selection": float((filled["ref"].mean() - P["ref"].mean()) * 1e4) if len(filled) else float("nan"),
                          # gross left to pay fees per fill, per side (break-even fee if both sides pay the same rate)
                          "breakeven_fee_per_side": float((filled["gross_exec"] - filled["spread"]).mean() / 2 * 1e4) if len(filled) else float("nan")}}


def daily_sharpe(P):
    s = P.assign(day=pd.to_datetime(P["entry"]).dt.normalize()).groupby("day")["net"].sum() / len(SYMS)
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="1D")).fillna(0)
    return C.sharpe(s)


def main(fut_root, usdc_root):
    spreads = pd.read_csv(Path(fut_root) / "spreads.csv")
    data = {}          # (venue_book, exit) -> windows
    for book in ("usdt", "usdc"):
        for ex_name, ex in EXITS.items():
            frames = []
            for s in SYMS:
                h_sig = pd.read_csv(Path(fut_root) / "perp_1h" / f"{s}.csv.gz", index_col=0, parse_dates=True)
                h_sig = h_sig.loc[:DEV_END]
                infra.assert_dev_only(h_sig.index)
                tr = [t for t in trades(h_sig, **ex) if t["entry_bar"] >= pd.Timestamp("2021-01-01")]
                if book == "usdt":
                    m1 = load_m1(fut_root, "m1", s)
                    hv = h_sig
                else:
                    us = s.replace("USDT", "USDC")
                    m1 = load_m1(usdc_root, "usdc_m1", us)
                    p = Path(usdc_root) / "usdc_1h" / f"{us}.csv.gz"
                    hv = pd.read_csv(p, index_col=0, parse_dates=True).loc[:DEV_END] if p.exists() else None
                if m1 is None or hv is None:
                    continue
                m1 = m1.loc[:DEV_END + pd.Timedelta(days=2)]
                W = windows(tr, m1, hv)
                if len(W):
                    W["symbol"] = s
                    frames.append(W)
            data[(book, ex_name)] = pd.concat(frames) if frames else pd.DataFrame()
            print(book, ex_name, len(data[(book, ex_name)]), "trades", flush=True)
    hs_meas = {s: float(spreads.loc[spreads.symbol == s, "median_spread"].median() / 2) for s in SYMS if (spreads.symbol == s).any()}
    results = []
    for venue, ex_name, method, thr in product(VENUES, EXITS, METHODS, THR):
        if method == "market" and thr == 3:
            continue                                  # threshold is irrelevant for market orders
        book = "usdc" if venue == "binance_usdcm_promo" else "usdt"
        W = data[(book, ex_name)]
        if not len(W):
            continue
        fee = FEES.get(venue)
        # half-spread: measured USDT-M sample; USDC-M books have no sample in the export -> 2x USDT-M, min 1bp (ASSUMPTION, flagged)
        hs = W["symbol"].map(lambda s: hs_meas.get(s, 1e-4)).values
        if book == "usdc":
            hs = np.maximum(2 * hs, 1e-4)
        P = price(W, method, thr, fee, hs)
        st = stats(P)
        P_np = price(W, method, thr, FEES.get(FEES.BEST_NON_PROMO), hs)
        st_np = stats(P_np)
        years = st["by_year_bps"]
        need = [2024, 2025]
        pos_years = sum(v > 0 for v in years.values())
        # strict PROTOCOL_v3 s4 reading: >= 4 of the 5 years 2021-2025 positive, incl. 2024 and 2025. A venue with
        # less than 5 years of its own data cannot meet it (no relaxation for short histories).
        gate = (len(years) >= 5 and all(years.get(y, -1) > 0 for y in need) and pos_years >= 4
                and st_np["net_bps_per_signal"] > 0)
        r = {"venue": venue, "exit": ex_name, "method": method, "thr_bp": thr, "book": book,
             "spread_source": "measured USDT-M bookTicker" if book == "usdt" else "ASSUMED 2x USDT-M (min 1bp): no USDC-M spread sample",
             **st, "sharpe_daily": daily_sharpe(P), "net_bps_at_best_non_promo": st_np["net_bps_per_signal"], "dev_gate": bool(gate),
             "promotional_fee": FEES.get(venue)["promotional"]}
        results.append(r)
        print(f"{venue:20s} {ex_name:6s} {method:15s} thr{thr} fill {st['fill_rate']:.2f} net {st['net_bps_per_signal']:+6.2f}bps "
              f"t {st['t_nw']:+.2f} SR {r['sharpe_daily']:+.2f} yrs {years} nonpromo {st_np['net_bps_per_signal']:+.2f} gate {gate}", flush=True)
    # signal decay with entry delay (market entry k minutes late, market exit, gross before costs)
    decay = {}
    for ex_name in EXITS:
        W = data[("usdt", ex_name)]
        d = W["dir"].values
        decay[ex_name] = {f"{k}min": float(np.nanmean(d * (W["x_open"].values / W[f"e_open_d{k}"].values - 1)) * 1e4) for k in DELAYS}
        decay[ex_name]["ref_close_to_close"] = float(np.nanmean(d * (W["x_ref"] / W["e_ref"] - 1)) * 1e4)
    R = pd.DataFrame(results)
    passing = R[R.dev_gate]
    sel = passing.sort_values("net_bps_per_signal", ascending=False).iloc[0].to_dict() if len(passing) else None
    out = {"configs": results, "decay_gross_bps": decay, "selected": sel, "dev_pass": sel is not None,
           "n_configs": len(results), "fee_schedules": {v: FEES.get(v) for v in VENUES}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pullback_exec_dev.json").write_text(json.dumps(out, indent=1, default=float))
    hf = Path("research/hypotheses/H3-2.yaml")
    h = yaml.safe_load(hf.read_text())
    h.update({"status": "holdout_candidate" if sel else "dev_failed",
              "selected": ({k: sel[k] for k in ("venue", "exit", "method", "thr_bp")} if sel else None),
              "dev": ({"net_bps": round(sel["net_bps_per_signal"], 2), "t_nw": round(sel["t_nw"], 2),
                       "fill_rate": round(sel["fill_rate"], 3), "by_year_bps": sel["by_year_bps"]} if sel else
                      {"passing_configs": 0})})
    hf.write_text(yaml.safe_dump(h, sort_keys=False))
    C.registry_replace("H3-2", [{"section": "H3-2", "strategy": f"pullback {r['venue']} {r['exit']} {r['method']}", "params": f"thr{r['thr_bp']}",
                        "period": "dev2021-2025", "sharpe": r["sharpe_daily"], "note": f"{r['net_bps_per_signal']:.2f}bps/signal gate={r['dev_gate']}"}
                       for r in results])
    infra.log_experiment("H3-2 pullback execution dev", "PROTOCOL_v3", {"configs": len(results)},
                         {"selected": out["selected"] and {k: out["selected"][k] for k in ("venue", "exit", "method", "thr_bp", "net_bps_per_signal")},
                          "decay": decay}, ["futures", "usdc"], "development")
    print("DECAY", json.dumps(decay))
    print("SELECTED", json.dumps(sel, default=float)[:1500] if sel else "none - no configuration passes the development gates")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/futdata", sys.argv[2] if len(sys.argv) > 2 else "/home/claude/usdcdata")
