import json

import ccxt
import numpy as np
import pandas as pd
import pytest

import main as M
from engine.backtest import backtest_setups
from engine.config import STATE_DIR, load_config
from engine.scanner import Scanner, analyze


@pytest.fixture(scope="module")
def cfg():
    c = load_config()
    c["news"]["enabled"] = False
    c["alerts"]["telegram"] = False
    c["alerts"]["console"] = False
    c["scan"]["chart"] = True
    return c


def _key(s):
    return (s.idx, s.setup, s.direction, round(s.stop, 8), round(s.tp1, 8), round(s.tp2, 8), s.score)


def test_no_lookahead(cfg):
    """Signals up to bar k must be identical whether or not later bars exist."""
    full = M.synthetic(11, n=1400)
    _, sigs_full = analyze(full, cfg)
    for k in (700, 950, 1200, 1399):
        _, sigs_cut = analyze(full.iloc[: k + 1], cfg)
        a = sorted(_key(s) for s in sigs_full if s.idx <= k)
        b = sorted(_key(s) for s in sigs_cut)
        assert a == b, f"repaint/look-ahead detected at bar {k}"


def test_random_walk_has_no_edge(cfg):
    """On pure noise every setup should lose roughly its trading costs."""
    allr = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        n = 1500
        ret = rng.normal(0, 0.012, n)
        close = 100 * np.exp(np.cumsum(ret))
        open_ = np.r_[100, close[:-1]]
        w = np.abs(rng.normal(0, 1, (2, n))) * 0.008 * close
        df = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + w[0],
                           "low": np.minimum(open_, close) - w[1], "close": close,
                           "volume": rng.lognormal(10, 0.4, n) * (1 + 40 * np.abs(ret))},
                          index=pd.date_range("2024-01-01", periods=n, freq="4h"))
        d, s = analyze(df, cfg)
        for _, (_, trades) in backtest_setups(s, d, cfg, "futures", "4h").items():
            allr += [t.r for t in trades if t.closed]
    assert len(allr) > 300
    assert np.mean(allr) < 0.05, f"unexpected edge on random data: {np.mean(allr):+.3f}R"


class FakeMD:
    """Stands in for the exchange layer; serves synthetic candles."""
    spot_id, fut_id, spot_quote, fut_quote, notes = "fake", "fakefut", "USDT", "USDT", []

    def __init__(self, data):
        self.data = data
        self.spot = self.timeframe_ex = ccxt.binance()
        self.fut = None

    def markets(self, which):
        if which == "spot":
            return {"BTC/USDT": {"quote": "USDT", "spot": True}, "SOL/USDT": {"quote": "USDT", "spot": True}}
        if which == "spot2":                    # backup exchange lists a coin the primary does not
            return {"HYPE/USDT": {"quote": "USDT", "spot": True}}
        return {"SOL/USDT:USDT": {"quote": "USDT", "swap": True}}

    def ohlcv(self, sym, tf, which="spot"):
        return self.data(sym, tf)

    def spot_sources(self):
        return ["spot", "spot2"]

    def ex_id(self, src):
        return {"spot": "fake", "spot2": "fake2", "futures": "fakefut"}[src]

    def quote(self, src):
        return "USDT"

    def funding_rate(self, sym):
        return 0.0001


def test_paper_trading_end_to_end(cfg, monkeypatch):
    cfg = json.loads(json.dumps(cfg))           # private copy
    cfg["scan"]["min_confluence"] = 0
    cfg["backtest_gate"]["min_trades"] = 1
    cfg["backtest_gate"]["min_profit_factor"] = 0
    cfg["backtest_gate"]["min_expectancy_r"] = -99
    cfg["backtest_gate"]["min_win_rate"] = 0
    cfg["timeframes"] = {"swing": ["4h"], "futures": ["4h"]}

    full = M.synthetic(142, n=1500)
    _, sg = analyze(full, cfg)
    target = [s for s in sg if s.direction == "long" and s.idx < 1400][-1]
    state = {"cut": target.idx + 1}

    def data(sym, tf):
        if sym.startswith("SOL"):
            return full.iloc[: state["cut"]]
        return M.synthetic(1, n=1500, freq={"4h": "4h", "1d": "1D"}[tf])

    uni = [{"id": "bitcoin", "symbol": "BTC", "name": "Bitcoin", "rank": 1},
           {"id": "solana", "symbol": "SOL", "name": "Solana", "rank": 5}]
    import engine.universe as U
    monkeypatch.setattr(U, "fetch_top", lambda c: uni)

    # run 1: signal on the last bar -> paper position opened (pending)
    sc = Scanner(cfg, FakeMD(data))
    # pretend the signal was detected just after its candle closed, not "now"
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: (full.index[state["cut"] - 1] + pd.Timedelta(hours=4, minutes=1)).tz_localize("UTC")))
    sc.scan_once()
    book = json.loads((STATE_DIR / "paper.json").read_text())
    sol = [p for p in book["positions"] if p["symbol"] == "SOL"]
    assert sol, "expected a SOL paper position"
    assert sol[0]["status"] == "pending"

    # run 2: 80 more candles -> trade fills and resolves
    state["cut"] += 80
    sc2 = Scanner(cfg, FakeMD(data))
    sc2.scan_once()
    trades = sc2.store.trades()
    assert any(t["symbol"] == "SOL" for t in trades), "SOL trade should be closed and recorded"
    t = [t for t in trades if t["symbol"] == "SOL"][0]
    assert t["exit_reason"] in {"stop", "breakeven", "tp2", "time", "cancelled"}
    assert (STATE_DIR / "signals.csv").exists()

    from engine.report import build_report
    text, _ = build_report(sc2.store, sc2.paper.book, cfg)
    assert "DAILY PAPER-TRADING REPORT" in text

    from engine.report import futures_update
    fu = futures_update(sc2.store, sc2.paper.book, cfg)
    assert "FUTURES PAPER UPDATE" in fu and "SOL" in fu
    print(fu)


def test_open_r_with_tp1_banked():
    from engine.report import _open_r
    p = {"direction": "long", "price": 100, "entry": 100, "stop": 98, "tp1": 102, "tp1_notified": True}
    assert abs(_open_r(p, 101) - (0.5 * 1 + 0.5 * 0.5)) < 1e-9
    p = {"direction": "short", "price": 100, "entry": 100, "stop": 102, "tp1": 98, "tp1_notified": False}
    assert abs(_open_r(p, 101) + 0.5) < 1e-9


def test_backup_spot_mapping():
    from engine.universe import map_markets
    md = FakeMD(lambda *a: None)
    coins = [{"symbol": "BTC"}, {"symbol": "HYPE"}, {"symbol": "NOPE"}]
    out = {c["symbol"]: c for c in map_markets(coins, md)}
    assert out["BTC"]["spot_src"] == "spot"
    assert out["HYPE"]["spot_src"] == "spot2"
    assert "NOPE" not in out
