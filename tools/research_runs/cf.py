import sys
sys.path.insert(0, "/home/claude/crypto-ai/tools"); sys.path.insert(0, "/home/claude/crypto-ai")
import numpy as np, pandas as pd
import research_lab as L
from engine.config import load_config
cfg = load_config()
s = pd.read_csv("st/signals.csv", parse_dates=["created_utc", "bar_time"])
s = s[(s.sent_to_telegram == 1) & (s["mode"] == "futures")].copy()
s["tfh"] = s.tf.map({"1h": 1, "4h": 4})
df = pd.DataFrame({"coin": s.symbol, "tf": s.tf, "time": s.bar_time, "known": s.bar_time + pd.to_timedelta(s.tfh, unit="h"),
                   "setup": s.setup, "dir": s.direction, "price": s.price, "stop": s.stop, "tp1": s.tp1, "tp2": s.tp2, "atr": 1.0})
df["delay"] = (s.created_utc - df.known).dt.total_seconds() / 60
res = {}
for lat in (0, 5):
    r, mfe, mae, why = L.outcomes(df, "data", cfg, latency_min=lat)
    df[f"r_lat{lat}"] = r; df[f"why_lat{lat}"] = why
# actual delay per row
ra = []; wa = []
for i in range(len(df)):
    r, _, _, w = L.outcomes(df.iloc[[i]], "data", cfg, latency_min=float(df.delay.iloc[i]))
    ra.append(r[0]); wa.append(w[0])
df["r_actual_delay"] = ra; df["why_actual"] = wa
pd.set_option("display.width", 250)
print(df[["coin", "tf", "setup", "time", "delay", "why_actual", "r_actual_delay", "why_lat0", "r_lat0", "why_lat5", "r_lat5"]].round(2).to_string())
for c in ("r_actual_delay", "r_lat0", "r_lat5"):
    print(c, L.st(df[c]))
df.to_pickle("cf42.pkl")
