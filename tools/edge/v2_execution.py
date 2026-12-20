"""PROTOCOL_v2 A6: can the 1h pullback effect be captured with real execution? (perp 1h + 1-minute data, 2021-2023 dev)

For each pullback trade on the 8 most liquid perps:
  reference : enter/exit exactly at the signal-bar closes (what the backtest assumes, unattainable)
  market    : enter/exit at the open of the next 1-minute bar +/- measured half-spread, taker 0.05% each side
  limit_in  : post-only buy (sell) at the signal close; FILLED ONLY IF a later 1-minute low (high) trades THROUGH
              the limit by >= 1bp within 60 minutes (touching is not a fill - queue position is unknown);
              maker 0.02%; exit by market. Unfilled signals are missed (their reference return is recorded).
  limit_both: same entry; exit also post-only at the exit close with the same trade-through rule, falling back
              to a market exit at minute 60 (taker + spread) if not filled.
Adverse selection = mean reference return of FILLED signals minus mean reference return of ALL signals.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.edge import v2_common as C                                  # noqa: E402
from tools.edge.v2_pullback import _hold                               # noqa: E402
from tools.edge import lab as L                                        # noqa: E402

OUT = Path("docs/edge/v2")
SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "ADAUSDT", "LINKUSDT"]
THROUGH = 1e-4


def load_1h(fut_root, s):
    df = pd.read_csv(Path(fut_root) / "perp_1h" / f"{s}.csv.gz", index_col=0, parse_dates=True)
    return df[["open", "high", "low", "close"]].astype(float)


def load_1m(fut_root, s):
    parts = [pd.read_csv(f, index_col=0, parse_dates=True) for f in sorted((Path(fut_root) / "m1" / s).glob("*.csv.gz"))]
    return pd.concat(parts).sort_index() if parts else None


def trades(h, r=10, exit_sma5=True, hold=10):
    c = h["close"]
    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
    up, dn = (s50 > s200) & (c > s200), (s50 < s200) & (c < s200)
    r3 = L.rsi(c, 3)
    ent = pd.Series(0.0, index=c.index).mask(up & (r3 < r), 1.0).mask(dn & (r3 > 100 - r), -1.0)
    s5 = c.rolling(5).mean()
    pos = _hold(ent.values[:, None].astype(np.float64), (c > s5).values[:, None], (c < s5).values[:, None], hold, 0, exit_sma5)[:, 0]
    out = []
    t = 1
    while t < len(pos):
        if pos[t] != 0 and pos[t - 1] == 0:
            d, t0 = pos[t], t
            while t < len(pos) and pos[t] == d:
                t += 1
            if t >= len(pos):
                break
            # bar index is the bar whose CLOSE made the decision; the decision is known at index+1h
            # entry decided at the close of bar t0, exit decided at the close of bar t (index = bar open time)
            out.append({"dir": d, "entry_bar": c.index[t0], "exit_bar": c.index[t],
                        "entry_ref": float(c.iloc[t0]), "exit_ref": float(c.iloc[t])})
        t += 1
    return out


def simulate(tr, m1, hs):
    """tr from trades(): entry decided at close of entry_bar (known at entry_bar+1h)."""
    res = []
    for x in tr:
        d = x["dir"]
        e_t = x["entry_bar"] + pd.Timedelta(hours=1)
        x_t = x["exit_bar"] + pd.Timedelta(hours=1)          # close time of the exit-decision bar
        ex_ref_px = x["exit_ref"]
        ref = d * (ex_ref_px / x["entry_ref"] - 1)
        win_e = m1.loc[e_t:e_t + pd.Timedelta(minutes=59)]
        win_x = m1.loc[x_t:x_t + pd.Timedelta(minutes=59)]
        if len(win_e) < 30 or len(win_x) < 30:
            continue
        m_in = win_e["open"].iloc[0] * (1 + d * hs)
        m_out = win_x["open"].iloc[0] * (1 - d * hs)
        market = d * (m_out / m_in - 1) - 2 * C.FEE_TAKER
        lim = x["entry_ref"]
        filled = bool((win_e["low"] < lim * (1 - THROUGH)).any()) if d > 0 else bool((win_e["high"] > lim * (1 + THROUGH)).any())
        limit_in = d * (m_out / lim - 1) - C.FEE_MAKER - C.FEE_TAKER if filled else np.nan
        if filled:
            xl = ex_ref_px
            xf = bool((win_x["high"] > xl * (1 + THROUGH)).any()) if d > 0 else bool((win_x["low"] < xl * (1 - THROUGH)).any())
            if xf:
                limit_both = d * (xl / lim - 1) - 2 * C.FEE_MAKER
            else:
                fb = win_x["close"].iloc[-1] * (1 - d * hs)
                limit_both = d * (fb / lim - 1) - C.FEE_MAKER - C.FEE_TAKER
        else:
            limit_both = np.nan
        res.append({"entry": str(x["entry_bar"]), "dir": d, "ref": ref, "market": market, "filled": filled,
                    "limit_in": limit_in, "limit_both": limit_both})
    return pd.DataFrame(res)


def main(fut_root):
    spreads = pd.read_csv(Path(fut_root) / "spreads.csv") if (Path(fut_root) / "spreads.csv").exists() else pd.DataFrame()
    out = {"per_symbol": {}, "assumptions": {"through_bp": 1, "limit_window_min": 60, "fees": [C.FEE_MAKER, C.FEE_TAKER]}}
    allr = []
    for s in SYMS:
        h = load_1h(fut_root, s)
        m1 = load_1m(fut_root, s)
        if m1 is None:
            out["per_symbol"][s] = "no 1-minute data"
            continue
        hs_med = float(spreads.loc[spreads.symbol == s, "median_spread"].median() / 2) if len(spreads) and (spreads.symbol == s).any() else np.nan
        hs = hs_med if np.isfinite(hs_med) else 0.0001
        tr = [t for t in trades(h.loc[:"2023-12-31"]) if t["entry_bar"] >= pd.Timestamp("2021-01-01")]
        df = simulate(tr, m1, hs)
        df["symbol"] = s
        allr.append(df)
        out["per_symbol"][s] = {"trades": int(len(df)), "half_spread_bps_used": hs * 1e4,
                                "half_spread_source": "measured bookTicker sample" if np.isfinite(hs_med) else "assumed 1bp (no sample)",
                                "ref_mean_bps": float(df["ref"].mean() * 1e4), "market_mean_bps": float(df["market"].mean() * 1e4),
                                "fill_rate": float(df["filled"].mean()), "limit_in_mean_bps": float(df["limit_in"].mean() * 1e4),
                                "limit_both_mean_bps": float(df["limit_both"].mean() * 1e4)}
        print(s, out["per_symbol"][s], flush=True)
    A = pd.concat(allr)
    filled = A[A["filled"]]
    out["all"] = {
        "trades": int(len(A)), "ref_mean_bps": float(A["ref"].mean() * 1e4),
        "market_mean_bps": float(A["market"].mean() * 1e4),
        "fill_rate": float(A["filled"].mean()),
        "limit_in_mean_bps_filled": float(filled["limit_in"].mean() * 1e4),
        "limit_both_mean_bps_filled": float(filled["limit_both"].mean() * 1e4),
        "adverse_selection_bps": float((filled["ref"].mean() - A["ref"].mean()) * 1e4),
        "missed_ref_mean_bps": float(A.loc[~A["filled"], "ref"].mean() * 1e4),
        # per-signal expectation including missed trades (missed = 0 P&L)
        "limit_in_per_signal_bps": float(A["limit_in"].fillna(0).mean() * 1e4),
        "limit_both_per_signal_bps": float(A["limit_both"].fillna(0).mean() * 1e4),
        "by_year_market_bps": {int(y): float(g["market"].mean() * 1e4) for y, g in A.groupby(pd.to_datetime(A["entry"]).dt.year)},
        "by_year_limit_both_bps": {int(y): float(g["limit_both"].fillna(0).mean() * 1e4) for y, g in A.groupby(pd.to_datetime(A["entry"]).dt.year)},
        "t_limit_both_per_signal": float(A["limit_both"].fillna(0).mean() / (A["limit_both"].fillna(0).std() / np.sqrt(len(A)))),
    }
    print("ALL", json.dumps(out["all"]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "execution_pullback.json").write_text(json.dumps(out, indent=1, default=float))
    C.registry_append([{"section": "A", "strategy": f"A6 pullback execution: {k}", "period": "dev",
                        "note": f"{v:.2f} bps/trade" if isinstance(v, float) else str(v)}
                       for k, v in out["all"].items() if k.endswith("bps") or k.endswith("per_signal_bps")])
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/futdata")
