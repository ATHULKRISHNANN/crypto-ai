import sys; sys.path.insert(0, "/home/claude/crypto-ai/tools")
import pandas as pd, numpy as np
from research_lab import st
R = pd.read_pickle("res2y.pkl")
R = R[R.period.isin(["train", "validate"])]           # holdout stays sealed
pd.set_option("display.width", 250)
def tab(mask, col="r_current_0", by=None):
    d = R[mask]
    if by is None:
        return pd.DataFrame({p: st(d[d.period == p][col]) for p in ("train", "validate")}).T
    rows = {}
    for k, g in d.groupby(by):
        for p in ("train", "validate"):
            rows[(k if isinstance(k, tuple) else (k,)) + (p,)] = st(g[g.period == p][col])
    return pd.DataFrame(rows).T
allm = R.index == R.index
print("ALL signals, current exits, latency 0"); print(tab(allm))
print("classic>=55"); print(tab(R.score_classic >= 55))
print("learned>=55 (live since today)"); print(tab(R.score_live >= 55))
print("classic>=55 latency 60"); print(tab(R.score_classic >= 55, "r_current_60"))
print("by dir, classic>=55"); print(tab(R.score_classic >= 55, by="dir"))
print("by setup"); print(tab(allm, by="setup")[["n","avgR","t","pf"]])
print("by tf"); print(tab(allm, by="tf")[["n","avgR","t","pf"]])
for prof in ["current","single_1_2","trail","late_be","tp2_1_5","fixed2","no_be_25"]:
    print(prof, tab(allm, f"r_{prof}_0")[["n","win","avgR","t","pf","maxdd"]].to_dict("index"))
