import sys
sys.path.insert(0, "/home/claude/crypto-ai/tools"); sys.path.insert(0, "/home/claude/crypto-ai")
from multiprocessing import Pool
import numpy as np, pandas as pd
import research_lab as L
from engine.config import load_config
S = pd.read_pickle("sig2y.pkl")
S = S[S.period != "warmup"].reset_index(drop=True)
JOBS = [("current", 0), ("current", 60), ("single_1_2", 0), ("trail", 0), ("late_be", 0), ("tp2_1_5", 0),
        ({"name": "fixed2", "tp1_r": 2.0, "tp1_frac": 1.0, "be_after_r": None, "tp2": None}, 0),
        ({"name": "no_be_25", "tp1_r": 1.0, "tp1_frac": 0.5, "be_after_r": None, "tp2": 2.5}, 0)]
def run(job):
    prof, lat = job
    cfg = load_config()
    name = prof if isinstance(prof, str) else prof["name"]
    out = {}
    for coin, g in S.groupby("coin"):
        r, mfe, mae, why = L.outcomes(g, "data", cfg, latency_min=lat, profile=prof)
        out[coin] = pd.DataFrame({"r": r, "mfe": mfe, "mae": mae, "why": why}, index=g.index)
    o = pd.concat(out.values()).sort_index()
    o.columns = [f"{c}_{name}_{lat}" for c in o.columns]
    return o
if __name__ == "__main__":
    with Pool(2) as p:
        res = p.map(run, JOBS)
    out = pd.concat([S] + res, axis=1)
    out.to_pickle("res2y.pkl"); print("done", out.shape)
