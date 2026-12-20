import sys, os
sys.path.insert(0, "/home/claude/crypto-ai/tools"); sys.path.insert(0, "/home/claude/crypto-ai")
from multiprocessing import Pool
import pandas as pd
import research_lab as L
from engine.config import load_config
D = "data"
def one(c):
    cfg = load_config()
    return L.generate(D, cfg, [c], log=lambda *a: None)
if __name__ == "__main__":
    coins = L.coins_in(D)
    with Pool(int(sys.argv[1])) as p:
        dfs = p.map(one, coins)
    df = pd.concat(dfs, ignore_index=True)
    df.to_pickle("sig2y.pkl"); print(len(df), df.groupby(["period"]).size().to_dict())
