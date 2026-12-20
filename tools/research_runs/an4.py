import sys; sys.path.insert(0, "/home/claude/crypto-ai/tools")
import pandas as pd, numpy as np
from research_lab import st
R = pd.read_pickle("res2y.pkl"); R = R[R.period.isin(["train", "validate"])].copy()
base = (R.tf == "4h") & R.setup.isin(["breakout", "breakdown"])
col = "r_fixed2_0"
print("sensitivity: DI threshold")
for th in (0, 5, 10, 15, 20, 25):
    m = base & (R.di_align > th)
    print(th, {p: (st(R[m & (R.period == p)][col])["n"], st(R[m & (R.period == p)][col])["avgR"]) for p in ("train", "validate")})
G = R[base & (R.di_align > 15)]
print("dir"); print({(d,p): (st(g[col])["n"], st(g[col])["avgR"]) for (d,p), g in G.groupby(["dir","period"])})
print("setup"); print({(d,p): (st(g[col])["n"], st(g[col])["avgR"]) for (d,p), g in G.groupby(["setup","period"])})
print("by quarter"); G = G.assign(q=G.time.dt.to_period("Q"))
print(G.groupby("q")[col].agg(["count","mean"]).round(3).T)
print("coins positive share:", (G.groupby("coin")[col].mean() > 0).mean().round(2), "of", G.coin.nunique())
print("top coin contributions"); print(G.groupby("coin")[col].sum().sort_values().round(1).to_dict())
# bootstrap by week blocks for combined train+val
G["wk"] = G.time.dt.to_period("W")
wk = G.groupby("wk")[col].agg(["sum","count"])
rng = np.random.default_rng(0); bs = []
for _ in range(5000):
    s = wk.sample(len(wk), replace=True, random_state=rng.integers(1e9))
    bs.append(s["sum"].sum() / s["count"].sum())
print("block-bootstrap avgR 5/50/95%:", np.percentile(bs, [5, 50, 95]).round(3), "P(avg<=0)=", np.mean(np.array(bs) <= 0).round(3))
