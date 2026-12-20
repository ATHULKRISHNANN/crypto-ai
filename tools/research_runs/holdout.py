# FINAL HOLDOUT (2026-09-01 .. 2026-12-20): run once for the pre-declared candidates.
import sys; sys.path.insert(0, "/home/claude/crypto-ai/tools")
import pandas as pd, numpy as np
from research_lab import st
R = pd.read_pickle("res2y.pkl"); H = R[R.period == "holdout"]
G = (H.tf == "4h") & H.setup.isin(["breakout", "breakdown"]) & (H.di_align > 15)
for name, m, col in [("baseline all, current", H.index == H.index, "r_current_0"),
                     ("baseline classic>=55, current", H.score_classic >= 55, "r_current_0"),
                     ("baseline classic>=55, current, 60min latency", H.score_classic >= 55, "r_current_60"),
                     ("learned>=55 (live now), current", H.score_live >= 55, "r_current_0"),
                     ("candidate G, fixed2", G, "r_fixed2_0"),
                     ("candidate G, current", G, "r_current_0")]:
    print(name, st(H[m][col]))
g = H[G]
print("G holdout by dir", {d: st(x["r_fixed2_0"])["avgR"] for d, x in g.groupby("dir")}, g.groupby("dir").size().to_dict())
print("G holdout by month"); print(g.groupby(g.time.dt.to_period("M"))["r_fixed2_0"].agg(["count", "mean", "sum"]).round(3))
