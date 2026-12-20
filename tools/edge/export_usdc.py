"""v3 data: Binance USD-M *USDC-margined* perpetuals (promotional 0% maker fee venue) - 1h and 1m klines,
plus an availability inventory. Public archive only; missing months are recorded, never filled."""
import concurrent.futures as cf
import json
from pathlib import Path

import pandas as pd

from export_futures import BASE, OUT, get, read_zip_pos, s3_list, save, dates_of

SYMS = ["BTCUSDC", "ETHUSDC", "SOLUSDC", "XRPUSDC", "DOGEUSDC", "BNBUSDC", "ADAUSDC", "LINKUSDC"]


def klines(sym, tf):
    keys = [k for k in s3_list(f"data/futures/um/monthly/klines/{sym}/{tf}/") if k.endswith(".zip")]
    frames = []
    for k in keys:
        r = get(f"{BASE}/{k}")
        if r is not None:
            frames.append(read_zip_pos(r.content).iloc[:, :11])
    if not frames:
        return None
    df = pd.concat(frames)
    df.columns = ["ts", "open", "high", "low", "close", "volume", "close_ts", "quote_volume", "trades", "tb_base", "tb_quote"]
    df = df.apply(pd.to_numeric, errors="coerce")
    df.index = pd.to_datetime(df["ts"].astype("int64"), unit="ms")
    return df.drop(columns=["ts", "close_ts"]).sort_index().loc[lambda x: ~x.index.duplicated()].astype("float32")


def one(sym):
    out = {}
    h = klines(sym, "1h")
    if h is not None:
        save(h, OUT / "usdc_1h" / f"{sym}.csv.gz")
        out["1h"] = [str(h.index.min()), str(h.index.max()), len(h), float(h["quote_volume"].median())]
    m = klines(sym, "1m")
    if m is not None:
        for y, part in m.groupby(m.index.year):
            save(part[["open", "high", "low", "close", "volume", "quote_volume"]], OUT / "usdc_m1" / sym / f"{y}.csv.gz")
        out["1m"] = [str(m.index.min()), str(m.index.max()), len(m)]
    bt = dates_of(s3_list(f"data/futures/um/daily/bookTicker/{sym}/"))
    out["bookTicker_days"] = [len(bt), bt[0] if bt else None, bt[-1] if bt else None]
    return sym, out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(4) as ex:
        res = dict(ex.map(one, SYMS))
    (OUT / "usdc_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
