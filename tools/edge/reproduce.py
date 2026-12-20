"""Independent reproduction (PROTOCOL_v3 s7). Re-implements a strategy WITHOUT the research engine's
construction / backtest code (no v2_common.backtest_weights / buffered, no v3 builders) straight from the raw
files and compares headline numbers. Tolerance: |delta Sharpe| <= 0.15 on each period.
  python tools/edge/reproduce.py H3-3"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TOL = 0.15


def raw_panel(root):
    cols = {k: {} for k in ("open", "close", "quote_volume")}
    for f in sorted((Path(root) / "spot_1d").glob("*.csv.gz")):
        df = pd.read_csv(f, index_col=0, parse_dates=True)
        if len(df) >= 60:
            for k in cols:
                cols[k][f.name[:-7]] = df[k]
    P = {k: pd.DataFrame(v).sort_index() for k, v in cols.items()}
    idx = pd.date_range("2019-01-01", "2026-12-01")   # one day past the holdout end so 11-30 can be priced
    P = {k: v.reindex(idx) for k, v in P.items()}
    fund = {}
    for f in sorted((Path(root) / "funding").glob("*.csv.gz")):
        s = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
        fund[f.name[:-7]] = s.groupby(s.index.normalize()).sum()
    F = pd.DataFrame(fund).reindex(idx).reindex(columns=P["close"].columns)
    first = pd.DataFrame(fund).apply(lambda s: s.first_valid_index())
    for c in F.columns:                                   # before a perp existed: no funding data at all
        t0 = first.get(c)
        if t0 is None or pd.isna(t0):
            F[c] = np.nan
        else:
            F.loc[F.index < t0, c] = np.nan
            F.loc[F.index >= t0, c] = F.loc[F.index >= t0, c].fillna(0.0)
    return P, F


def sharpe(x):
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(365)) if x.std() > 0 else float("nan")


def h33(root):
    P, F = raw_panel(root)
    c, o, qv = P["close"], P["open"], P["quote_volume"]
    lr = np.log(c).diff()
    vol = lr.rolling(30, min_periods=20).std()
    liq = qv.rolling(30, min_periods=20).median()
    alive = c.notna()
    run = alive.cumsum() - alive.cumsum().where(~alive).ffill().fillna(0)
    f7 = F.rolling(7, min_periods=5).sum()
    hi = c / c.rolling(365, min_periods=200).max()
    r = c.pct_change()
    beta = r.rolling(90, min_periods=60).cov(r["BTCUSDT"]).div(r["BTCUSDT"].rolling(90, min_periods=60).var(), axis=0)
    liqs = np.where(liq.values >= 1e9, 2e-4, np.where(liq.values >= 2e8, 4e-4, np.where(liq.values >= 5e7, 8e-4, np.where(liq.values >= 1e7, 15e-4, 30e-4))))
    slip = pd.DataFrame(liqs, index=c.index, columns=c.columns)
    cols = list(c.columns)
    held = pd.Series(0.0, index=cols)
    rows = []
    days = c.index
    nxt = o.shift(-1) / o - 1
    for i, t in enumerate(days[:-1]):
        # P&L of what was decided yesterday, earned over open(t)->open(t+1)
        rt = nxt.loc[t]
        live = rt.notna()
        g = float((held[live] * rt[live]).sum())
        ft = F.loc[t]
        fund_c = float((held * ft.fillna(0.0)).sum() + (held.abs() * ft.isna() * 0.0003).sum())
        dead = held.ne(0) & ~live & c.loc[t].notna()
        cost_dead = float((held[dead].abs() * 0.02).sum())
        held[dead | ~live] = 0.0
        new = held.copy()
        if t.dayofweek == 6:                              # weekly Sunday-close decision
            el = (liq.loc[t].rank(ascending=False) <= 20) & (run.loc[t] >= 200) & c.loc[t].notna() & F.loc[t].notna()
            names = el[el].index
            z = []
            for x in (-vol.loc[t, names], -f7.loc[t, names], hi.loc[t, names]):
                z.append((x - x.mean()) / x.std())
            sc = (z[0] + z[1] + z[2]) / 3
            sc = sc.dropna()
            tgt = pd.Series(0.0, index=cols)
            if len(sc) >= 12:
                L, S = sc.nlargest(5).index, sc.nsmallest(5).index
                for leg, sgn in ((L, 1), (S, -1)):
                    iv = (1 / vol.loc[t, leg]).fillna((1 / vol.loc[t]).median())
                    tgt[leg] = sgn * np.minimum(iv / iv.sum() * 0.5, 0.15)
                bl = float((tgt[L] * beta.loc[t, L]).sum())
                bs = float((-tgt[S] * beta.loc[t, S]).sum())
                if np.isfinite(bl) and np.isfinite(bs) and bl > 0 and bs > 0:
                    a = min(max(2 * bs / (bl + bs), 0.5), 1.5)
                    b = min(max(2 * bl / (bl + bs), 0.5), 1.5)
                    tgt[L] *= a
                    tgt[S] *= b
            move = ((tgt - held).abs() > 0.25 * tgt.abs()) | ((tgt == 0) & (held != 0))
            new = held.where(~move, tgt)
        # trading happens at open(t+1): charged on the next bar, i.e. booked with today's decision
        tc = float(((new - held).abs() * (0.0005 + slip.loc[t].fillna(0.003))).sum())
        rows.append((days[i + 1], g, fund_c + cost_dead, tc))
        held = new
    R = pd.DataFrame(rows, columns=["day", "gross", "fund", "tc"]).set_index("day")
    # align: P&L at index t in the engine = earned over open(t)->open(t+1) by weights decided at close t-1
    net = R["gross"] - R["fund"] - R["tc"].shift(1).fillna(0)
    net.index = net.index - pd.Timedelta(days=1)
    return net


def main(h):
    root = "/home/claude/hist"
    if h != "H3-3":
        raise SystemExit("only H3-3 has an independent implementation so far")
    net = h33(root)
    mine = {"dev_2019_2025": sharpe(net.loc["2019-01-01":"2025-12-31"]), "holdout_2026": sharpe(net.loc["2026-01-01":"2026-11-30"])}
    ref_dev = json.loads((ROOT / "docs/edge/v3/combo_dev.json").read_text())["dev"]["sharpe"]
    ref_ho = json.loads((ROOT / "docs/edge/v3/holdout.json").read_text())["H3-3"]["net_sharpe"]
    ref = {"dev_2019_2025": ref_dev, "holdout_2026": ref_ho}
    ok = {k: abs(mine[k] - ref[k]) <= TOL for k in mine}
    out = {"hypothesis": h, "independent": mine, "research_engine": ref, "tolerance": TOL, "match": ok, "reproduced": all(ok.values())}
    (ROOT / "docs/edge/v3" / f"reproduction_{h}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "H3-3")
