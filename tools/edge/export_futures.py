"""Phase-2 data: what better data exists, and download what is usable (Binance public archive).

1. INVENTORY: for each dataset family, list which months/days exist (first/last date, file count) for a
   set of probe symbols, and write out/inventory.json - including datasets that do NOT exist.
2. EXPORT (to ./out, gzipped CSV):
   perp_1d/, perp_1h/        USD-M perpetual klines (real futures prices, incl. taker-buy volume)
   premium_1h/               premium index klines ((perp - index)/index, the basis that drives funding)
   metrics_1h/               open interest + long/short + taker buy/sell ratios (5-min files -> hourly)
   spreads.csv               best bid/ask spread statistics from sampled bookTicker days
   depth.csv                 order-book depth at +/-0.2..5% from sampled bookDepth days
   m1/                       1-minute perp klines for the execution study (most liquid pairs)
Public files only; nothing is invented - a missing file is recorded as missing.
"""
import concurrent.futures as cf
import gzip
import io
import json
import os
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "https://data.binance.vision"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
OUT = Path("out")
SES = requests.Session()
TOP = os.getenv("SYMS", "BTCUSDT ETHUSDT BNBUSDT SOLUSDT XRPUSDT DOGEUSDT ADAUSDT LINKUSDT AVAXUSDT DOTUSDT "
                       "LTCUSDT BCHUSDT TRXUSDT NEARUSDT UNIUSDT ATOMUSDT ETCUSDT FILUSDT MATICUSDT XLMUSDT "
                       "AAVEUSDT SUIUSDT APTUSDT ARBUSDT OPUSDT INJUSDT TONUSDT HBARUSDT SHIBUSDT 1000SHIBUSDT "
                       "PEPEUSDT 1000PEPEUSDT EOSUSDT XMRUSDT ICPUSDT").split()
M1_SYMS = os.getenv("M1", "BTCUSDT ETHUSDT SOLUSDT XRPUSDT DOGEUSDT BNBUSDT ADAUSDT LINKUSDT").split()
SAMPLE_SYMS = os.getenv("SAMPLE", "BTCUSDT ETHUSDT SOLUSDT XRPUSDT DOGEUSDT LINKUSDT AVAXUSDT NEARUSDT").split()


def get(url, tries=4, **kw):
    for k in range(tries):
        try:
            r = SES.get(url, timeout=120, **kw)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except Exception:
            if k == tries - 1:
                return None
            time.sleep(2 * (k + 1))


def s3_list(prefix):
    out, marker = [], ""
    while True:
        r = get(S3, params={"delimiter": "/", "prefix": prefix, "marker": marker})
        if r is None:
            break
        t = r.text
        items = re.findall(r"<Prefix>([^<]+)</Prefix>", t)[1:] + re.findall(r"<Key>([^<]+)</Key>", t)
        out += items
        if "<IsTruncated>true</IsTruncated>" not in t or not items:
            break
        marker = items[-1]
    return out


def dates_of(keys):
    ds = sorted({m.group(1) for k in keys if k.endswith(".zip") for m in [re.search(r"(\d{4}-\d{2}(?:-\d{2})?)\.zip$", k)] if m})
    return ds


def read_zip(content):
    z = zipfile.ZipFile(io.BytesIO(content))
    with z.open(z.namelist()[0]) as f:
        df = pd.read_csv(f, header=None, low_memory=False)
    if not str(df.iloc[0, 0]).replace(".", "").lstrip("-").isdigit():
        df.columns = [str(c).strip() for c in df.iloc[0]]
        df = df.iloc[1:].reset_index(drop=True)
    return df


def read_zip_pos(content):
    """Positional columns (some monthly files have a header row, older ones do not)."""
    df = read_zip(content)
    df.columns = range(df.shape[1])
    return df


def save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        df.to_csv(f)


# ------------------------------------------------------------------ 1. inventory
DATASETS = {
    "um_monthly_klines": "data/futures/um/monthly/klines/{s}/1h/",
    "um_monthly_premiumIndexKlines": "data/futures/um/monthly/premiumIndexKlines/{s}/1h/",
    "um_monthly_markPriceKlines": "data/futures/um/monthly/markPriceKlines/{s}/1h/",
    "um_monthly_indexPriceKlines": "data/futures/um/monthly/indexPriceKlines/{s}/1h/",
    "um_monthly_fundingRate": "data/futures/um/monthly/fundingRate/{s}/",
    "um_daily_metrics": "data/futures/um/daily/metrics/{s}/",
    "um_daily_bookTicker": "data/futures/um/daily/bookTicker/{s}/",
    "um_daily_bookDepth": "data/futures/um/daily/bookDepth/{s}/",
    "um_monthly_aggTrades": "data/futures/um/monthly/aggTrades/{s}/",
    "um_daily_liquidationSnapshot": "data/futures/um/daily/liquidationSnapshot/{s}/",
    "spot_daily_bookTicker": "data/spot/daily/bookTicker/{s}/",
    "spot_monthly_aggTrades": "data/spot/monthly/aggTrades/{s}/",
}


def inventory():
    inv = {}
    probes = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "LINKUSDT"]
    for name, pat in DATASETS.items():
        inv[name] = {}
        for s in probes:
            d = dates_of(s3_list(pat.format(s=s)))
            inv[name][s] = {"files": len(d), "first": d[0] if d else None, "last": d[-1] if d else None}
        print(name, inv[name]["BTCUSDT"], flush=True)
    return inv


# ------------------------------------------------------------------ 2. exports
def monthly_klines(kind, sym, tf, cols):
    keys = [k for k in s3_list(f"data/futures/um/monthly/{kind}/{sym}/{tf}/") if k.endswith(".zip")]
    frames = []
    for k in keys:
        r = get(f"{BASE}/{k}")
        if r is not None:
            frames.append(read_zip_pos(r.content).iloc[:, :len(cols)])
    if not frames:
        return None
    df = pd.concat(frames)
    df.columns = cols
    df = df.apply(pd.to_numeric, errors="coerce")
    df.index = pd.to_datetime(df["ts"].astype("int64"), unit="ms")
    return df.drop(columns=["ts"]).sort_index().loc[lambda x: ~x.index.duplicated()]


KCOLS = ["ts", "open", "high", "low", "close", "volume", "close_ts", "quote_volume", "trades", "tb_base", "tb_quote"]


def export_perp(sym):
    out = {}
    for tf in ("1d", "1h"):
        df = monthly_klines("klines", sym, tf, KCOLS)
        if df is not None:
            save(df.drop(columns=["close_ts"]), OUT / f"perp_{tf}" / f"{sym}.csv.gz")
            out[tf] = [str(df.index.min()), str(df.index.max()), len(df)]
    pm = monthly_klines("premiumIndexKlines", sym, "1h", ["ts", "open", "high", "low", "close"])
    if pm is not None:
        save(pm, OUT / "premium_1h" / f"{sym}.csv.gz")
        out["premium"] = [str(pm.index.min()), str(pm.index.max()), len(pm)]
    return sym, out


def export_metrics(sym):
    keys = [k for k in s3_list(f"data/futures/um/daily/metrics/{sym}/") if k.endswith(".zip")]
    frames = []
    for k in keys:
        r = get(f"{BASE}/{k}")
        if r is None:
            continue
        try:
            df = read_zip(r.content)
            frames.append(df)
        except Exception:
            pass
    if not frames:
        return sym, 0
    df = pd.concat(frames)
    df["create_time"] = pd.to_datetime(df["create_time"])
    df = df.set_index("create_time").sort_index()
    num = df.drop(columns=[c for c in ("symbol",) if c in df.columns]).apply(pd.to_numeric, errors="coerce")
    h = num.resample("1h").last()                               # value as of the end of each hour
    save(h, OUT / "metrics_1h" / f"{sym}.csv.gz")
    return sym, len(h)


def sample_days(kind, sym, per_year=4):
    """A fixed, non-cherry-picked sample: the 15th of Feb/May/Aug/Nov each year (or per_year spaced months)."""
    keys = [k for k in s3_list(f"data/futures/um/daily/{kind}/{sym}/") if k.endswith(".zip")]
    want = {f"-{m:02d}-15" for m in (2, 5, 8, 11)} if per_year == 4 else {"-05-15", "-11-15"}
    return [k for k in keys if any(w in k for w in want)]


def spread_stats(sym):
    rows = []
    for k in sample_days("bookTicker", sym, per_year=4):
        r = get(f"{BASE}/{k}")
        if r is None:
            continue
        try:
            z = zipfile.ZipFile(io.BytesIO(r.content))
            with z.open(z.namelist()[0]) as f:
                acc = []
                for ch in pd.read_csv(f, chunksize=2_000_000):
                    ch.columns = [c.strip() for c in ch.columns]
                    b, a = pd.to_numeric(ch["best_bid_price"]), pd.to_numeric(ch["best_ask_price"])
                    mid = (a + b) / 2
                    sp = ((a - b) / mid).replace([np.inf, -np.inf], np.nan).dropna()
                    sp = sp[(sp >= 0) & (sp < 0.05)]
                    acc.append(sp.sample(min(len(sp), 200_000), random_state=0))
                s = pd.concat(acc)
            rows.append({"symbol": sym, "date": re.search(r"(\d{4}-\d{2}-\d{2})", k).group(1), "n": int(len(s)),
                         "median_spread": float(s.median()), "mean_spread": float(s.mean()), "p90_spread": float(s.quantile(0.9))})
        except Exception as e:
            print("spread", sym, k, e, flush=True)
    return rows


def depth_stats(sym):
    rows = []
    for k in sample_days("bookDepth", sym, per_year=4):
        r = get(f"{BASE}/{k}")
        if r is None:
            continue
        try:
            df = read_zip(r.content)
            df["percentage"] = pd.to_numeric(df["percentage"])
            df["notional"] = pd.to_numeric(df["notional"])
            g = df.groupby("percentage")["notional"].median()
            row = {"symbol": sym, "date": re.search(r"(\d{4}-\d{2}-\d{2})", k).group(1)}
            row.update({f"depth_{p:+g}pct": float(v) for p, v in g.items()})
            rows.append(row)
        except Exception as e:
            print("depth", sym, k, e, flush=True)
    return rows


def export_m1(sym):
    keys = [k for k in s3_list(f"data/futures/um/monthly/klines/{sym}/1m/") if k.endswith(".zip")]
    keys = [k for k in keys if re.search(r"(\d{4})-\d{2}\.zip$", k) and int(re.search(r"(\d{4})-\d{2}\.zip$", k).group(1)) >= 2021]
    frames = []
    for k in keys:
        r = get(f"{BASE}/{k}")
        if r is not None:
            frames.append(read_zip_pos(r.content).iloc[:, :6])
    if not frames:
        return sym, 0
    df = pd.concat(frames)
    df.columns = ["ts", "open", "high", "low", "close", "volume"]
    df = df.apply(pd.to_numeric, errors="coerce")
    df.index = pd.to_datetime(df["ts"].astype("int64"), unit="ms")
    df = df.drop(columns=["ts"]).sort_index().astype("float32")
    for y, part in df.groupby(df.index.year):
        save(part, OUT / "m1" / sym / f"{y}.csv.gz")
    return sym, len(df)


def main():
    OUT.mkdir(exist_ok=True)
    inv = inventory()
    (OUT / "inventory.json").write_text(json.dumps(inv, indent=1))
    with cf.ThreadPoolExecutor(16) as ex:
        perp = dict(ex.map(export_perp, TOP))
        print("perp done", flush=True)
        met = dict(ex.map(export_metrics, TOP[:20]))
        print("metrics done", flush=True)
        dp = [r for rows in ex.map(depth_stats, SAMPLE_SYMS) for r in rows]
        pd.DataFrame(dp).to_csv(OUT / "depth.csv", index=False)
        print(f"depth {len(dp)} sample-days", flush=True)
    with cf.ThreadPoolExecutor(2) as ex:                     # bookTicker days are large: keep memory bounded
        sp = [r for rows in ex.map(spread_stats, SAMPLE_SYMS) for r in rows]
    pd.DataFrame(sp).to_csv(OUT / "spreads.csv", index=False)
    print(f"spreads {len(sp)} sample-days", flush=True)
    with cf.ThreadPoolExecutor(4) as ex:
        m1 = dict(ex.map(export_m1, M1_SYMS))
    (OUT / "export_summary.json").write_text(json.dumps({"perp": perp, "metrics_rows": met, "m1_rows": m1}, indent=1))
    print("m1 done", m1, flush=True)


if __name__ == "__main__":
    main()
