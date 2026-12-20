"""Independent check of the other session's candidate (research/candidate branch, docs/research-2026-12.md §7):
4h breakout/breakdown + (+DI - -DI) > 15 in the trade direction, all out at 2R, no break-even.

It was developed on 2025 to Aug 2026 data. Here it is replayed on 2019-2023 (DEV) and 2024 (part of VAL),
data it has never seen, using the scanner's own detection + simulator, on the point-in-time top-50 universe.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from engine.backtest import simulate  # noqa: E402
from engine.config import load_config  # noqa: E402
from engine.scanner import analyze  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import lab as L  # noqa: E402


def dmi(df, n=14):
    up, dn = df["high"].diff(), -df["low"].diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    a = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pd.Series(pdm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    ndi = 100 * pd.Series(ndm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    return pdi, ndi


def main(hist, periods=(("2019-01-01", "2023-12-31"), ("2024-01-01", "2024-12-31"))):
    cfg = load_config()
    cfg["exits"]["max_chase_r"] = 0.3
    prof = {"tp1_r": 2.0, "tp1_frac": 1.0, "be_after_r": None, "tp2": None, "name": "fixed_2r"}
    liq = L.daily_liquidity(hist, [p.name[:-7] for p in (Path(hist) / "spot_1d").glob("*.csv.gz")])
    rank = liq.rank(axis=1, ascending=False)
    rows = []
    for f in sorted((Path(hist) / "spot_4h").glob("*.csv.gz")):
        sym = f.name[:-7]
        if sym not in rank or not (rank[sym].loc[:periods[-1][1]] <= 50).any():
            continue                                   # never in the point-in-time top 50 -> never tradable
        raw = pd.read_csv(f, index_col=0, parse_dates=True)[["open", "high", "low", "close", "volume"]].dropna()
        raw = raw.loc[: periods[-1][1]]
        if len(raw) < 600:
            continue
        df, sigs = analyze(raw, cfg)
        pdi, ndi = dmi(df)
        rk = rank[sym].reindex(df.index.normalize() - pd.Timedelta(days=1)).values if sym in rank else np.full(len(df), np.inf)
        for s in sigs:
            if s.setup not in ("breakout", "breakdown"):
                continue
            d = pdi.iloc[s.idx] - ndi.iloc[s.idx]
            if (s.direction == "long" and d <= 15) or (s.direction == "short" and -d <= 15):
                continue
            if not (np.isfinite(rk[s.idx]) and rk[s.idx] <= 50):
                continue
            t = simulate(s, df, cfg, "futures", "4h", profile=prof)
            if t is None or not t.closed or t.cancelled:
                continue
            rows.append({"sym": sym, "time": str(s.time), "dir": s.direction, "r": float(t.r)})
    tr = pd.DataFrame(rows)
    out = {}
    for a, b in periods:
        x = tr[(tr["time"] >= a) & (tr["time"] <= b + " 23:59")]
        if len(x) == 0:
            out[f"{a}..{b}"] = {"n": 0}
            continue
        wk = x.groupby(pd.to_datetime(x["time"]).dt.to_period("W"))["r"].sum()
        p, ci = L.block_boot_p(pd.Series(x["r"].values), 20)
        yr = x.groupby(x["time"].str[:4])["r"].agg(["count", "mean"]).round(3).to_dict("index")
        out[f"{a}..{b}"] = {"n": int(len(x)), "avg_r": float(x["r"].mean()), "win": float((x["r"] > 0).mean()),
                            "p_boot_mean<=0": p, "ci_avg_r": ci, "by_year": yr,
                            "longs": float(x[x["dir"] == "long"]["r"].mean()), "shorts": float(x[x["dir"] == "short"]["r"].mean()),
                            "weekly_sharpe_like": float(wk.mean() / wk.std() * np.sqrt(52)) if wk.std() > 0 else None}
    return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=1, default=str))
