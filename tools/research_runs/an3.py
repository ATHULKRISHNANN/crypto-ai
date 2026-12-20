import sys; sys.path.insert(0, "/home/claude/crypto-ai/tools")
import pandas as pd, numpy as np
from research_lab import st
R0 = pd.read_pickle("res2y.pkl")
R = R0[R0.period.isin(["train", "validate"])].copy()
cont = R.setup.isin(["breakout", "breakdown"])
mom = (R.di_align > 15)
ext = R.ema20_dist_atr > 1.5
vol2 = R.volr >= 2
wide = R.stop_atr >= 1.3
h4 = R.tf == "4h"
al = (R.htf_d1 == 1) & (R.btc_4h == 1)
rules = {
 "A all": R.index == R.index,
 "B continuation setups": cont,
 "C momentum di>15": mom,
 "D momentum + stretched": mom & ext,
 "E continuation+vol2x+di>15": cont & vol2 & mom,
 "F 4h continuation": h4 & cont,
 "G 4h continuation+momentum": h4 & cont & mom,
 "H aligned daily+BTC4h": al,
 "I continuation+aligned": cont & al,
 "J continuation+aligned+momentum": cont & al & mom,
 "K wide stop (>=1.3ATR)+continuation+momentum": wide & cont & mom,
 "L learned>=55": R.score_live >= 55,
 "M learned>=55 + momentum": (R.score_live >= 55) & mom,
}
profs = ["current", "trail", "fixed2", "no_be_25", "single_1_2"]
rows = []
for name, m in rules.items():
    for p in profs:
        for per in ("train", "validate"):
            s = st(R[m & (R.period == per)][f"r_{p}_0"])
            rows.append({"rule": name, "exit": p, "period": per, **{k: s.get(k) for k in ("n", "win", "avgR", "t", "pf")}})
T = pd.DataFrame(rows)
P = T.pivot_table(index=["rule", "exit"], columns="period", values=["n", "avgR", "t"]).round(3)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
P.columns=[f"{a}_{b}" for a,b in P.columns]; print(P[["n_train","avgR_train","t_train","n_validate","avgR_validate","t_validate"]].to_string())
