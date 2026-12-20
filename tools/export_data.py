"""Research data export (runs in GitHub Actions, where exchange APIs are reachable).

Downloads ~2 years of spot OHLCV (Binance market-data host, OKX fallback) for the futures
universe, plus recent OKX perpetual candles, funding-rate history and open interest, and
writes gzipped CSVs to ./out. Public endpoints only; no keys. Not used by the live scanner.
"""
import gzip
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

COINS = os.getenv("COINS", "BTC ETH BNB XRP SOL TRX HYPE ZEC DOGE LINK ADA XLM BCH LTC NEAR AVAX UNI SUI "
                           "HBAR TAO SHIB CRO QNT ENA PEPE OKB AAVE DOT ONDO SKY MORPHO ASTER PUMP").split()
START = pd.Timestamp(os.getenv("START", "2024-11-01"))
TFS = os.getenv("TFS", "15m 1h 4h 1d").split()
OUT = Path("out")
OUT.mkdir(exist_ok=True)
S = requests.Session()
S.headers["User-Agent"] = "crypto-ai-research"
TF_MS = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
OKX_BAR = {"15m": "15m", "1h": "1H", "4h": "4H", "1d": "1Dutc"}
log = []


def get(url, params, tries=5):
    for k in range(tries):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(5 * (k + 1)); continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def save(df, name):
    p = OUT / f"{name}.csv.gz"
    with gzip.open(p, "wt") as f:
        df.to_csv(f)
    log.append(f"{name}: {len(df)} rows {df.index.min()} .. {df.index.max()}")
    print(log[-1], flush=True)


def binance(sym, tf):
    url = "https://data-api.binance.vision/api/v3/klines"
    since, now, rows = int(START.timestamp() * 1000), int(time.time() * 1000), []
    while since < now:
        b = get(url, {"symbol": f"{sym}USDT", "interval": tf, "startTime": since, "limit": 1000})
        if not b:
            break
        rows += b
        nxt = b[-1][0] + TF_MS[tf]
        if nxt <= since:
            break
        since = nxt
    if not rows:
        return None
    df = pd.DataFrame([r[:6] + [r[7], r[8]] for r in rows],
                      columns=["ts", "open", "high", "low", "close", "volume", "quote_volume", "trades"])
    return df


def okx_candles(inst, tf, start):
    """OKX history-candles pages backwards with `after`."""
    url = "https://www.okx.com/api/v5/market/history-candles"
    after, rows, stop = None, [], int(start.timestamp() * 1000)
    for _ in range(3000):
        p = {"instId": inst, "bar": OKX_BAR[tf], "limit": 100}
        if after:
            p["after"] = after
        d = get(url, p).get("data", [])
        if not d:
            break
        rows += d
        after = d[-1][0]
        if int(after) <= stop:
            break
        time.sleep(0.12)
    if not rows:
        return None
    df = pd.DataFrame([[int(r[0])] + r[1:6] + [r[7]] for r in rows],
                      columns=["ts", "open", "high", "low", "close", "volume", "quote_volume"])
    return df[df.ts >= stop]


def fmt(df):
    df["ts"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms")
    df = df.set_index("ts").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.astype(float)


def main():
    for c in COINS:
        for tf in TFS:
            try:
                df = binance(c, tf)
                src = "binance"
            except Exception as e:
                df, src = None, ""
                log.append(f"{c} {tf} binance failed: {type(e).__name__} {str(e)[:100]}")
            if df is None:
                try:
                    df = okx_candles(f"{c}-USDT", tf, START)
                    src = "okx"
                except Exception as e:
                    log.append(f"{c} {tf} okx failed: {type(e).__name__} {str(e)[:100]}")
            if df is None or df.empty:
                log.append(f"{c} {tf}: NO DATA"); continue
            save(fmt(df), f"spot_{src}_{c}_{tf}")
        # perpetual: recent candles (for perp vs spot basis), funding and OI history
        inst = f"{c}-USDT-SWAP"
        try:
            df = okx_candles(inst, "1h", pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(days=120))
            if df is not None and len(df):
                save(fmt(df), f"perp_okx_{c}_1h")
        except Exception as e:
            log.append(f"{c} perp candles failed: {e}")
        try:
            rows, after = [], None
            for _ in range(60):
                p = {"instId": inst, "limit": 100}
                if after:
                    p["after"] = after
                d = get("https://www.okx.com/api/v5/public/funding-rate-history", p).get("data", [])
                if not d:
                    break
                rows += d
                after = d[-1]["fundingTime"]
                time.sleep(0.12)
            if rows:
                f = pd.DataFrame(rows)
                f["ts"] = pd.to_datetime(f["fundingTime"].astype("int64"), unit="ms")
                f = f.set_index("ts").sort_index()[["fundingRate", "realizedRate"]].astype(float)
                save(f, f"funding_okx_{c}")
        except Exception as e:
            log.append(f"{c} funding failed: {e}")
        try:
            d = get("https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume",
                    {"ccy": c, "period": "1H"}).get("data", [])
            if d:
                f = pd.DataFrame(d, columns=["ts", "oi_usd", "vol_usd"])
                f["ts"] = pd.to_datetime(f["ts"].astype("int64"), unit="ms")
                save(f.set_index("ts").sort_index().astype(float), f"oi_okx_{c}_1h")
        except Exception as e:
            log.append(f"{c} oi failed: {e}")
    (OUT / "export_log.txt").write_text("\n".join(log))
    print("\n".join(x for x in log if "fail" in x or "NO DATA" in x))


if __name__ == "__main__":
    sys.exit(main())
