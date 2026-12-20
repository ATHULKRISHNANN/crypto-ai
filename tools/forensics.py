"""Per-trade forensics for the Telegram signals of 10-20 Dec 2026, using exported candles.

For every sent signal: indicators at the signal bar, higher-timeframe and BTC trend, regime,
stop/target geometry, costs, detection delay, fill vs signal price, the 15m path after entry
(MFE/MAE), what happened after a stop, and the OKX funding paid/received while in the trade.
Writes forensics.csv and prints a compact table.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research_lab import adx, htf_trend, load, macd_hist  # noqa: E402
from engine.config import load_config                    # noqa: E402
from engine.indicators import add_indicators             # noqa: E402

TF_H = {"1h": 1, "4h": 4}


def funding(data_dir, coin):
    import gzip
    p = Path(data_dir) / f"funding_okx_{coin}.csv.gz"
    if not p.exists():
        return None
    with gzip.open(p, "rt") as f:
        return pd.read_csv(f, index_col=0, parse_dates=True)["realizedRate"]


def run(state_dir, data_dir):
    cfg = load_config()
    s = pd.read_csv(Path(state_dir) / "signals.csv", parse_dates=["created_utc", "bar_time"])
    t = pd.read_csv(Path(state_dir) / "trades.csv", parse_dates=["entry_time", "exit_time"])
    sent = s[s.sent_to_telegram == 1].copy()
    live = t[t["mode"].isin(["futures", "swing"])].set_index("signal_id")
    btc = {tf: load(data_dir, "BTC", tf) for tf in ("1h", "4h", "1d")}
    rows = []
    for _, x in sent.iterrows():
        coin, tf = x.symbol, x.tf
        raw = load(data_dir, coin, tf)
        if raw is None:
            rows.append({"id": x.id, "note": "no candle data"}); continue
        df = add_indicators(raw, cfg["analysis"])
        a, pdi, ndi = adx(df)
        mh = macd_hist(df["close"])
        if x.bar_time not in df.index:
            rows.append({"id": x.id, "note": "signal bar missing"}); continue
        i = df.index.get_loc(x.bar_time)
        d = 1 if x.direction == "long" else -1
        step = pd.Timedelta(hours=TF_H[tf])
        known = x.bar_time + step
        ix = pd.DatetimeIndex([known])
        h4 = htf_trend(load(data_dir, coin, "4h"), ix).iat[0] if tf == "1h" else 0
        d1 = htf_trend(load(data_dir, coin, "1d"), ix).iat[0]
        b1, b4, bd = (htf_trend(btc[k], ix).iat[0] for k in ("1h", "4h", "1d"))
        atr = df["atr"].iat[i]
        risk = abs(x.price - x.stop)
        r = {"id": x.id, "coin": coin, "tf": tf, "setup": x.setup, "dir": x.direction, "score": x.score,
             "signal_close_utc": known, "detected_utc": x.created_utc,
             "delay_min": (x.created_utc - known).total_seconds() / 60,
             "price": x.price, "stop": x.stop, "tp1": x.tp1, "tp2": x.tp2,
             "stop_atr": risk / atr, "stop_pct": 100 * risk / x.price, "tp2_r": abs(x.tp2 - x.price) / risk,
             "cost_r": (2 * 0.0005 + 2 * 0.0005) * x.price / risk,
             "rsi": df["rsi"].iat[i], "adx": a.iat[i], "di_align": d * (pdi.iat[i] - ndi.iat[i]),
             "macd_align": int(d * np.sign(mh.iat[i])),
             "ema20_dist_atr": d * (x.price - df["ema20"].iat[i]) / atr,
             "ema50_200": int(np.sign(df["ema50"].iat[i] - df["ema200"].iat[i])) * d,
             "atr_pct": 100 * atr / x.price, "volr": df["volume"].iat[i] / df["vol_sma"].iat[i],
             "move10_atr": d * (x.price - df["close"].iat[i - 10]) / atr,
             "htf_4h": int(d * h4), "htf_1d": int(d * d1), "btc_1h": int(d * b1), "btc_4h": int(d * b4),
             "btc_1d": int(d * bd)}
        # outcome as recorded
        if x.id in live.index:
            tr = live.loc[x.id]
            if isinstance(tr, pd.DataFrame):
                tr = tr.iloc[0]
            r.update(outcome=tr.exit_reason, r=tr.r, pnl=tr.pnl_usd, entry=tr.entry, entry_time=tr.entry_time,
                     exit_time=tr.exit_time, mfe_r=tr.mfe_r, mae_r=tr.mae_r)
        else:
            r.update(outcome="not traded")
        # 15m path from the fill the scanner WOULD have had (first 15m open after detection)
        f = load(data_dir, coin, "15m")
        if f is not None:
            e = f.index.searchsorted(x.created_utc)
            e0 = f.index.searchsorted(known)
            if e < len(f):
                fill = f["open"].iat[e]
                r["fill_vs_signal_r"] = d * (fill - x.price) / risk        # >0 = filled better than signal
                r["ideal_fill_vs_signal_r"] = d * (f["open"].iat[e0] - x.price) / risk if e0 < len(f) else np.nan
                horizon = int(48 * TF_H[tf] * 4)
                w = f.iloc[e:e + horizon]
                fav = (w["low"] if d < 0 else w["high"])
                adv = (w["high"] if d < 0 else w["low"])
                hit_stop = (d * (adv - x.stop) >= 0)
                hit_tp1 = (d * (fav - x.tp1) >= 0) if d > 0 else (fav <= x.tp1)
                r["first_stop"] = w.index[hit_stop.values.argmax()] if hit_stop.any() else pd.NaT
                r["first_tp1"] = w.index[hit_tp1.values.argmax()] if hit_tp1.any() else pd.NaT
                # after the stop: did price later reach TP1 / TP2 within the same horizon?
                if hit_stop.any():
                    after = f.loc[r["first_stop"]:].iloc[1:horizon]
                    fav2 = after["low"] if d < 0 else after["high"]
                    r["tp1_after_stop"] = bool((d * (fav2 - x.tp1) >= 0).any())
                    r["tp2_after_stop"] = bool((d * (fav2 - x.tp2) >= 0).any())
                    r["move_24h_after_stop_r"] = d * (after["close"].iloc[min(95, len(after) - 1)] - x.stop) / risk if len(after) else np.nan
        fr = funding(data_dir, coin)
        if fr is not None and isinstance(r.get("entry_time"), pd.Timestamp) and pd.notna(r.get("exit_time")):
            paid = fr[(fr.index > r["entry_time"]) & (fr.index <= r["exit_time"])].sum()
            # positive funding: longs pay shorts. cost to us in R:
            r["funding_cost_r"] = d * paid * x.price / risk
            r["funding_sum"] = paid
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv("forensics.csv", index=False)
    return out


if __name__ == "__main__":
    o = run(sys.argv[1], sys.argv[2])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    print(o.round(2).to_string())
