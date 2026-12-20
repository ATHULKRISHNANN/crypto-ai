import sys
sys.path.insert(0, "/home/claude/crypto-ai/tools"); sys.path.insert(0, "/home/claude/crypto-ai")
import pandas as pd, numpy as np
import research_lab as L
from engine.config import load_config
cfg = load_config()
R = pd.read_pickle("res2y.pkl")
G = R[(R.tf == "4h") & R.setup.isin(["breakout", "breakdown"]) & (R.di_align > 15)].copy()
B = R[R.score_classic >= 55].copy()                # what produced the Dec signals before the per-coin gate
Lr = R[R.score_live >= 55].copy()
FIX2 = {"name": "fixed2", "tp1_r": 2.0, "tp1_frac": 1.0, "be_after_r": None, "tp2": None}
out = {}
for name, d, prof in [("G_fixed2", G, FIX2), ("G_current", G, "current"), ("baseline_classic55", B, "current"), ("learned55", Lr, "current")]:
    parts = []
    for coin, g in d.groupby("coin"):
        ex = {}
        r, *_ = L.outcomes(g, "data", cfg, latency_min=0, profile=prof, extra=ex)
        parts.append(g.assign(r=r, entry_time=ex["entry_time"], exit_time=ex["exit_time"]))
    t = pd.concat(parts)
    t["entry_time"] = pd.to_datetime(t.entry_time); t["exit_time"] = pd.to_datetime(t.exit_time)
    t.to_pickle(f"trades_{name}.pkl")
    for per in ("train", "validate", "holdout"):
        taken, curve = L.portfolio(t[t.period == per])
        out[(name, per)] = L.perf(taken, curve)
        if per == "holdout": taken.to_pickle(f"taken_{name}_holdout.pkl")
print(pd.DataFrame(out).T.to_string())
