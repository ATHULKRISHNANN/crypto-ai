import sys; sys.path.insert(0, "/home/claude/crypto-ai/tools")
import pandas as pd, numpy as np
from research_lab import st
t = pd.read_pickle("trades_G_fixed2.pkl")
t["cost"] = 0.002 / t.stop_pct
for per in ("train","validate","holdout"):
    d = t[t.period==per]
    print(per, "costs x1", st(d.r)["avgR"], "| costs x2", st(d.r - d.cost)["avgR"], "| costs x1.5", st(d.r - 0.5*d.cost)["avgR"], "| median cost R", d.cost.median().round(3))
# Monte Carlo on all-signal R for G (train+validate only, i.e. pre-holdout info), ~350 portfolio trades/yr
r = t[t.period.isin(["train","validate"])].r.dropna().values
rng = np.random.default_rng(1); N=350; ret=[]; dd=[]
for _ in range(10000):
    x = rng.choice(r, N) * 0.005           # 0.5% risk per trade, fixed fractional approx
    eq = np.cumprod(1 + x)
    ret.append(eq[-1] - 1); dd.append((eq / np.maximum.accumulate(eq) - 1).min())
print("MC 1y (350 trades): return 5/50/95% =", np.percentile(ret,[5,50,95]).round(3), "P(loss)=", np.mean(np.array(ret)<0).round(2),
      "maxDD 50/95% =", np.percentile(dd,[50,5]).round(3))
b = pd.read_pickle("trades_baseline_classic55.pkl"); b["cost"]=0.002/b.stop_pct
for per in ("train","validate","holdout"):
    d=b[b.period==per]; print("baseline", per, "net", st(d.r)["avgR"], "gross", st(d.r + d.cost)["avgR"])
