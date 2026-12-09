"""Market data via ccxt, with an exchange fallback chain and an incremental on-disk cache.

GitHub-hosted runners are in the US, where some exchanges block their normal API hosts.
The engine therefore tries each exchange in config order and uses the first one that
actually returns candles. Public endpoints only - no API keys needed."""
import time
from pathlib import Path

import pandas as pd

from .config import CACHE_DIR

try:
    import ccxt
except ImportError:
    ccxt = None

BINANCE_DATA_API = "https://data-api.binance.vision/api/v3"   # Binance's market-data-only host


def _build(entry, role):
    ex = getattr(ccxt, entry["id"])({"enableRateLimit": True, "timeout": 20000})
    if entry["id"] == "binance":
        ex.options["fetchMarkets"] = {"types": ["spot"]}
        ex.options["fetchCurrencies"] = False
        if entry.get("data_api"):
            ex.urls["api"]["public"] = BINANCE_DATA_API
    return ex


class MarketData:
    def __init__(self, cfg):
        if ccxt is None:
            raise RuntimeError("pip install ccxt")
        self.history = cfg["history_bars"]
        self._markets = {}
        self.notes = []
        self.ex = {}       # source key -> (exchange, quote, id); keys: spot, spot2, spot3..., futures
        chain = cfg["exchanges"]["spot"]
        self.spot, self.spot_quote, self.spot_id = self._pick(chain, "spot")
        if self.spot:
            self.ex["spot"] = (self.spot, self.spot_quote, self.spot_id)
            # backup spot sources for coins the primary exchange does not list
            rest = chain[[e["id"] for e in chain].index(self.spot_id) + 1:]
            for k, entry in enumerate(rest[: cfg["exchanges"].get("max_backup_spot", 2)], 2):
                ex, q, ex_id = self._pick([entry], f"spot{k}")
                if ex:
                    self.ex[f"spot{k}"] = (ex, q, ex_id)
        self.fut, self.fut_quote, self.fut_id = self._pick(cfg["exchanges"].get("futures") or [], "futures")
        if self.fut:
            self.ex["futures"] = (self.fut, self.fut_quote, self.fut_id)
        if not self.ex:
            raise RuntimeError("No exchange reachable. Tried: " + "; ".join(self.notes))

    def spot_sources(self):
        """Spot source keys in priority order: primary first, then backups."""
        return sorted((k for k in self.ex if k.startswith("spot")), key=lambda k: (len(k), k))

    def ex_id(self, src):
        return self.ex[src][2] if src in self.ex else None

    def quote(self, src):
        return self.ex[src][1] if src in self.ex else None

    def _pick(self, chain, role):
        for entry in chain:
            q = entry["quote"]
            test = f"BTC/{q}" if role.startswith("spot") else f"BTC/{q}:{q}"
            try:
                ex = _build(entry, "spot" if role.startswith("spot") else role)
                mk = ex.load_markets()
                if test not in mk:
                    self.notes.append(f"{entry['id']}: no {test} market")
                    continue
                if not ex.fetch_ohlcv(test, "1h", limit=3):
                    self.notes.append(f"{entry['id']}: empty candles")
                    continue
                self._markets[role] = mk
                print(f"[data] {role}: using {entry['id']} ({q})")
                return ex, q, entry["id"]
            except Exception as e:
                msg = str(e).split("\n")[0][:160]
                self.notes.append(f"{entry['id']}: {type(e).__name__} {msg}")
                print(f"[data] {role}: {entry['id']} unavailable - {type(e).__name__} {msg}")
        return None, None, None

    def markets(self, which="spot"):
        return self._markets.get(which, {})

    @property
    def timeframe_ex(self):
        return self.spot or self.fut

    def _path(self, ex_id, symbol, tf) -> Path:
        safe = symbol.replace("/", "_").replace(":", "_")
        return CACHE_DIR / f"{ex_id}_{safe}_{tf}.csv"

    def ohlcv(self, symbol, tf, which="spot") -> pd.DataFrame:
        if which not in self.ex:
            return pd.DataFrame()
        exch, _, ex_id = self.ex[which]
        tf_ms = exch.parse_timeframe(tf) * 1000
        now = exch.milliseconds()
        path = self._path(ex_id, symbol, tf)
        df = None
        if path.exists():
            try:
                df = pd.read_csv(path, index_col=0, parse_dates=True)
                since = int(df.index[-1].timestamp() * 1000)
            except Exception:
                df = None
        if df is None or df.empty:
            df = None
            since = now - self.history.get(tf, 2000) * tf_ms
        rows = []
        for _ in range(60):                       # hard cap on pages per call
            if since >= now:
                break
            try:
                batch = exch.fetch_ohlcv(symbol, tf, since=since, limit=1000)
            except Exception as e:
                print(f"[data] {symbol} {tf}: {type(e).__name__} {str(e)[:120]}")
                time.sleep(1)
                break
            if not batch:
                break
            rows += batch
            nxt = batch[-1][0] + tf_ms
            if nxt <= since or len(batch) < 2:
                break
            since = nxt
        if rows:
            new = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
            new["ts"] = pd.to_datetime(new["ts"], unit="ms", utc=True).dt.tz_localize(None)
            new = new.set_index("ts")
            df = new if df is None else pd.concat([df, new])
            df = df[~df.index.duplicated(keep="last")].sort_index()
        if df is None or df.empty:
            return pd.DataFrame()
        # keep only CLOSED candles: a candle is closed once its start + timeframe <= now
        cutoff = pd.Timestamp(now - tf_ms, unit="ms")
        df = df[df.index <= cutoff]
        df = df[(df["high"] >= df["low"]) & (df["volume"] >= 0)]
        df = df.iloc[-self.history.get(tf, 2000):]
        df.to_csv(path)
        return df

    def funding_rate(self, symbol):
        if not self.fut:
            return None
        try:
            return self.fut.fetch_funding_rate(symbol).get("fundingRate")
        except Exception:
            return None
