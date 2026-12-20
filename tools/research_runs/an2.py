import sys; sys.path.insert(0, "/home/claude/crypto-ai/tools")
import pandas as pd, numpy as np
from research_lab import st
R = pd.read_pickle("res2y.pkl"); R = R[R.period.isin(["train", "validate"])].copy()
R["cost"] = 0.002 / R.stop_pct          # fees+slippage in R (funding small)
R["gross"] = R.r_current_0 + R.cost
R = R[R.r_current_0.notna()]
pd.set_option("display.width", 250)
print("median cost R", R.cost.median().round(3), "by tf", R.groupby("tf").cost.median().round(3).to_dict())
for p in ("train","validate"):
    d=R[R.period==p]; print(p, "net", st(d.r_current_0)["avgR"], "gross", st(d.gross)["avgR"], "t gross", st(d.gross)["t"])
def q(col, bins):
    out={}
    for p in ("train","validate"):
        d=R[R.period==p]
        g=d.groupby(pd.cut(d[col],bins),observed=True)
        out[p]=g.apply(lambda x: pd.Series({"n":len(x),"net":x.r_current_0.mean(),"gross":x.gross.mean()}))
    return pd.concat(out,axis=1).round(3)
print("stop_pct"); print(q("stop_pct",[0,.005,.01,.015,.02,.03,.05,1]))
print("stop_atr"); print(q("stop_atr",[0,.5,.8,1,1.3,1.7,2.2,3.1]))
for col,bins in [("adx",[0,15,20,25,30,40,100]),("ema20_dist_atr",[-9,-1,-0.3,0.3,1,1.5,2.5,9]),("rsi",[0,25,35,45,55,65,75,100]),("volr",[0,.7,1,1.5,2,3,99]),("atr_pct_rank",[0,.2,.4,.6,.8,1.01]),("ret24_align",[-1,-.05,-.02,0,.02,.05,1]),("di_align",[-99,-15,-5,5,15,99])]:
    print(col); print(q(col,bins))
for col in ["htf_d1","htf_4h","btc_1h","btc_4h","btc_reg_d","macd_align","ema200_side","vwap_side","regime","vol_regime","trend_struct"]:
    out={}
    for p in ("train","validate"):
        d=R[R.period==p]; out[p]=d.groupby(col).apply(lambda x: pd.Series({"n":len(x),"net":x.r_current_0.mean(),"gross":x.gross.mean()}))
    print(col); print(pd.concat(out,axis=1).round(3))
