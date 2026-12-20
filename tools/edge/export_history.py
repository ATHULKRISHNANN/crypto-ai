"""Multi-year, survivorship-aware market history from Binance's public archive (data.binance.vision).

Runs in GitHub Actions (the archive is reachable there). Writes gzipped CSVs to ./out:
  spot_1d/<SYM>.csv.gz   every USDT spot pair ever listed (incl. delisted), 2019-01 onwards
  spot_4h/<SYM>.csv.gz   pairs that were ever in the monthly top-N by quote volume
  spot_1h/<SYM>.csv.gz   pairs ever in the monthly top-M
  funding/<SYM>.csv.gz   USD-M perpetual funding-rate history for the 4h set
  universe.csv           symbol, first/last date, delisted flag
No API keys; public files only.
"""
import concurrent.futures as cf
import gzip
import io
import os
import re
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

BASE = "https://data.binance.vision"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
START = pd.Timestamp(os.getenv("START", "2019-01-01"))
TOP_4H = int(os.getenv("TOP_4H", "60"))
TOP_1H = int(os.getenv("TOP_1H", "30"))
OUT = Path("out")
SESSION = requests.Session()
STABLE = {"USDC", "BUSD", "TUSD", "FDUSD", "DAI", "USDP", "PAX", "UST", "USDS", "SUSD", "EUR", "GBP", "AUD", "TRY",
          "BRL", "RUB", "UAH", "NGN", "ZAR", "BIDR", "IDRT", "BVND", "AEUR", "EURI", "USD1", "XUSD", "BFUSD", "RLUSD",
          "PAXG", "WBTC", "WBETH", "BETH", "USDE"}
LEVER = re.compile(r"(UP|DOWN|BULL|BEAR)$")


def get(url, tries=4, **kw):
    for k in range(tries):
        try:
            r = SESSION.get(url, timeout=60, **kw)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except Exception:
            if k == tries - 1:
                return None
            time.sleep(2 * (k + 1))


def s3_list(prefix):
    """All CommonPrefixes / Keys under a prefix (paged)."""
    out, marker = [], ""
    while True:
        r = get(S3, params={"delimiter": "/", "prefix": prefix, "marker": marker})
        if r is None:
            break
        txt = r.text
        items = re.findall(r"<Prefix>([^<]+)</Prefix>", txt)[1:] + re.findall(r"<Key>([^<]+)</Key>", txt)
        out += items
        if "<IsTruncated>true</IsTruncated>" not in txt or not items:
            break
        marker = items[-1]
    return out


def read_zip(content):
    z = zipfile.ZipFile(io.BytesIO(content))
    with z.open(z.namelist()[0]) as f:
        df = pd.read_csv(f, header=None)
    if not str(df.iloc[0, 0]).lstrip("-").isdigit():          # some files carry a header row
        df = df.iloc[1:]
    return df


def klines(sym, tf):
    keys = [k for k in s3_list(f"data/spot/monthly/klines/{sym}/{tf}/") if k.endswith(".zip")]
    frames = []
    for k in keys:
        m = re.search(r"(\d{4})-(\d{2})\.zip$", k)
        if not m or pd.Timestamp(f"{m.group(1)}-{m.group(2)}-01") < START.replace(day=1):
            continue
        r = get(f"{BASE}/{k}")
        if r is not None:
            frames.append(read_zip(r.content))
    if not frames:
        return None
    df = pd.concat(frames).iloc[:, :11]
    df.columns = ["ts", "open", "high", "low", "close", "volume", "close_ts", "quote_volume", "trades", "tb_base", "tb_quote"]
    ts = pd.to_numeric(df["ts"])
    ts = ts.where(ts < 1e14, ts // 1000)                     # spot files switched to microseconds in 2025
    df.index = pd.to_datetime(ts, unit="ms")
    df = df[["open", "high", "low", "close", "volume", "quote_volume", "trades", "tb_quote"]].astype(float)
    return df[~df.index.duplicated()].sort_index()


def recent(sym, tf, since):
    """Current (incomplete) month from the market-data API, if the pair is still listed."""
    rows, t = [], int(since.timestamp() * 1000)
    while True:
        r = get("https://data-api.binance.vision/api/v3/klines",
                params={"symbol": sym, "interval": tf, "startTime": t, "limit": 1000})
        if r is None:
            break
        b = r.json()
        if not b:
            break
        rows += b
        if len(b) < 1000:
            break
        t = b[-1][0] + 1
    if not rows:
        return None
    df = pd.DataFrame([x[:11] for x in rows]).astype(float)
    df.index = pd.to_datetime(df[0], unit="ms")
    df = df[[1, 2, 3, 4, 5, 7, 8, 10]]
    df.columns = ["open", "high", "low", "close", "volume", "quote_volume", "trades", "tb_quote"]
    return df


def save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        df.to_csv(f)


def fetch(sym, tf):
    df = klines(sym, tf)
    last_month = pd.Timestamp.utcnow().tz_localize(None).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if df is not None and df.index.max() >= last_month - pd.Timedelta(days=40):
        rc = recent(sym, tf, last_month)
        if rc is not None:
            df = pd.concat([df, rc])
            df = df[~df.index.duplicated(keep="last")].sort_index()
    if df is not None and len(df):
        save(df, OUT / f"spot_{tf}" / f"{sym}.csv.gz")
        return sym, df.index.min(), df.index.max(), len(df)
    return sym, None, None, 0


def funding(sym):
    keys = [k for k in s3_list(f"data/futures/um/monthly/fundingRate/{sym}/") if k.endswith(".zip")]
    frames = []
    for k in keys:
        r = get(f"{BASE}/{k}")
        if r is not None:
            frames.append(read_zip(r.content))
    if not frames:
        return sym, 0
    df = pd.concat(frames).iloc[:, :3]
    df.columns = ["ts", "interval_h", "rate"]
    df.index = pd.to_datetime(pd.to_numeric(df["ts"]), unit="ms")
    df = df[["rate"]].astype(float).sort_index()
    save(df[~df.index.duplicated()], OUT / "funding" / f"{sym}.csv.gz")
    return sym, len(df)


def main():
    OUT.mkdir(exist_ok=True)
    syms = [p.rstrip("/").split("/")[-1] for p in s3_list("data/spot/monthly/klines/")]
    syms = [s for s in syms if s.endswith("USDT") and s[:-4] not in STABLE and not LEVER.search(s[:-4])]
    print(f"{len(syms)} USDT spot symbols in the archive", flush=True)
    with cf.ThreadPoolExecutor(24) as ex:
        res = list(ex.map(lambda s: fetch(s, "1d"), syms))
    uni = pd.DataFrame(res, columns=["symbol", "first", "last", "rows"]).query("rows > 0")
    newest = uni["last"].max()
    uni["delisted"] = uni["last"] < newest - pd.Timedelta(days=10)
    uni.to_csv(OUT / "universe.csv", index=False)
    print(f"1d done: {len(uni)} symbols, {int(uni['delisted'].sum())} delisted", flush=True)

    # monthly top-N by quote volume (point in time) -> which symbols need finer timeframes
    vols = {}
    for s in uni["symbol"]:
        d = pd.read_csv(OUT / "spot_1d" / f"{s}.csv.gz", index_col=0, parse_dates=True)
        vols[s] = d["quote_volume"].resample("MS").sum()
    v = pd.DataFrame(vols).fillna(0)
    rank = v.rank(axis=1, ascending=False)
    top4 = sorted(rank.columns[(rank <= TOP_4H).any()])
    top1 = sorted(rank.columns[(rank <= TOP_1H).any()])
    print(f"4h set {len(top4)}, 1h set {len(top1)}", flush=True)
    with cf.ThreadPoolExecutor(24) as ex:
        list(ex.map(lambda s: fetch(s, "4h"), top4))
        list(ex.map(lambda s: fetch(s, "1h"), top1))
        fr = list(ex.map(funding, top4))
    print(f"funding: {sum(1 for _, n in fr if n)} symbols", flush=True)


if __name__ == "__main__":
    main()
