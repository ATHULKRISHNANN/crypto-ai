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

    from engine.report import futures_update, weekly_report
    assert "WEEKLY COMPARISON" in weekly_report(sc2.store, sc2.paper.book, cfg)
    sig_rows = sc2.store.signals()
    assert all(r.get("paper_status") for r in sig_rows if r.get("score_classic")), "every new signal records its paper decision"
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


# ------------------------------------------------------------------ exit profiles & research
from engine.backtest import get_profile, simulate
from engine.signals import Signal


def _bars(path, start=100.0):
    """Build candles from a list of (high, low, close) moves; open = previous close."""
    rows, prev = [], start
    for hi, lo, cl in path:
        rows.append({"open": prev, "high": hi, "low": lo, "close": cl, "volume": 1.0})
        prev = cl
    return pd.DataFrame(rows, index=pd.date_range("2025-01-01", periods=len(rows), freq="1h"))


def _sig(stop=98.0, price=100.0):
    return Signal(idx=0, time=pd.Timestamp("2025-01-01"), setup="breakout", direction="long", price=price,
                  stop=stop, tp1=price + (price - stop), tp2=price + 2.5 * (price - stop), tp2_note="", atr=1, score=60)


def _cfg0(cfg):
    c = json.loads(json.dumps(cfg))
    c["risk"]["fee_rate"] = {"swing": 0, "futures": 0}
    c["risk"]["slippage_pct"] = 0
    c["risk"]["funding_rate_per_8h"] = 0
    return c


def test_profiles_behave_as_designed(cfg):
    c = _cfg0(cfg)
    # up to +1.4R, back to entry, then up to +3R
    df = _bars([(100, 100, 100), (101, 99.9, 100.5), (102.8, 100.2, 102.5), (102.6, 99.9, 100.2), (106.2, 100.1, 106)])
    s = _sig()
    r = {n: simulate(s, df, c, "futures", "1h", profile=get_profile(c, n)) for n in c["exits"]["profiles"]}
    assert r["current"].exit_reason == "breakeven" and abs(r["current"].r - 0.5) < 1e-9   # 50% at 1R, rest at entry
    assert r["late_be"].exit_reason == "breakeven"                                        # 1.4R >= 1.3R moved stop to entry
    assert r["tp2_1_5"].exit_reason == "breakeven"                                        # never reached 1.5R before pullback
    assert r["single_1_2"].exit_reason == "tp1" and abs(r["single_1_2"].r - 1.2) < 1e-9
    assert r["trail"].exit_reason == "trail" and r["trail"].r > 0.5                        # trail locked in > break-even


def test_no_chasing_and_planned_risk(cfg):
    c = _cfg0(cfg)
    # gap up 0.5R above the signal price -> more than max_chase_r (0.3) -> cancelled
    df = _bars([(101, 100, 101), (101.5, 101, 101.2)])          # next open = 101 = 0.5R above the signal
    t = simulate(_sig(), df, c, "futures", "1h")
    assert t.cancelled.startswith("price moved")
    # fill at 99.6 (0.2R better than the signal price); stop hit -> loss on the PLANNED 2.0 risk = -0.8R
    df = _bars([(100, 99.5, 99.6), (99.7, 97.5, 97.8)])
    t = simulate(_sig(), df, c, "futures", "1h")
    assert t.exit_reason == "stop" and abs(t.r - (-0.8)) < 1e-9


def test_research_pipeline_runs(cfg, monkeypatch):
    from engine.research import analyse, collect, recommend, telegram_report
    c = json.loads(json.dumps(cfg))
    c["research"]["swing_coins"] = 3
    c["timeframes"] = {"swing": ["4h"], "futures": ["4h"]}
    md = FakeMD(lambda sym, tf: M.synthetic({"BTC": 3, "SOL": 9, "ETH": 21}[sym.split("/")[0]], n=1800))
    uni = [{"symbol": s, "rank": i, "spot": f"{s}/USDT", "futures": f"{s}/USDT:USDT", "src": "spot"}
           for i, s in enumerate(("BTC", "ETH", "SOL"), 1)]
    rows = collect(c, md, uni, None, analyze, log=lambda *a: None)
    assert rows and {"train", "test"} <= {r["period"] for r in rows}
    res, model = analyse(rows, c)
    recs = recommend(res, c)
    txt = telegram_report(res, recs, c)
    assert "RESEARCH" in txt


def test_gate_cannot_be_off_without_learned_weights(cfg):
    import engine.signals as S
    c = json.loads(json.dumps(cfg))
    c["score"]["mode"] = "learned"
    c["backtest_gate"]["enabled"] = False
    S._LEARNED_CACHE["w"] = None
    assert S.gate_enabled(c) is True            # weights missing -> gate stays ON
    S._LEARNED_CACHE["w"] = {"intercept": 50, "setup": {}, "weights": {}}
    assert S.gate_enabled(c) is False
    S._LEARNED_CACHE.clear()


def test_validation_runs_on_synthetic(cfg):
    from engine.research import collect
    from engine import validate as VAL
    c = json.loads(json.dumps(cfg))
    c["timeframes"] = {"swing": ["4h"], "futures": ["4h"]}
    md = FakeMD(lambda sym, tf: M.synthetic({"BTC": 3, "SOL": 9, "ETH": 21}[sym.split("/")[0]], n=2200))
    uni = [{"symbol": s, "rank": i, "spot": f"{s}/USDT", "futures": f"{s}/USDT:USDT", "src": "spot"}
           for i, s in enumerate(("BTC", "ETH", "SOL"), 1)]
    rows = collect(c, md, uni, None, analyze, log=lambda *a: None)
    btc = M.synthetic(5, n=900, freq="1D")
    V = VAL.validate(rows, c, btc)
    assert "verdicts" in V and V["checks"]["walk_forward"]
    assert "VALIDATION" in VAL.report_text(V, c)
    # costs are inside R: gross = net + cost for every costed row
    r0 = next(r for r in rows if r.get("c_current") is not None)
    assert r0["c_current"] > 0


def test_safety_evaluate():
    from engine.safety import evaluate
    lim = {"window": 25, "mean_p01": -0.35, "max_dd_p99": 8.0}
    ok_run = [0.3, -1, 0.5, -1, 1.2, 0.2] * 5
    assert evaluate(ok_run, lim)[0] is False
    bad_run = [-1.0] * 20 + [0.2] * 5
    br, why = evaluate(bad_run, lim)
    assert br and ("average" in why or "drawdown" in why)
    assert evaluate([-0.4] * 22, None)[0] is True          # CI entirely below zero, even without limits


def test_research_calendar_split_has_embargo():
    from engine.research import calendar_split
    t0 = pd.Timestamp("2025-01-01")
    rows = [{"time": str(t0 + pd.Timedelta(hours=h)), "horizon_h": 48} for h in range(0, 1000, 4)]
    calendar_split(rows, 0.7)
    cut = max(pd.Timestamp(r["time"]) for r in rows if r["period"] != "test")
    tr = [r for r in rows if r["period"] == "train"]
    te = [r for r in rows if r["period"] == "test"]
    assert tr and te and any(r["period"] == "embargo" for r in rows)
    first_test = min(pd.Timestamp(r["time"]) for r in te)
    assert all(pd.Timestamp(r["time"]) + pd.Timedelta(hours=48) < first_test for r in tr)   # no train trade overlaps test


def test_unvalidated_alert_is_labelled(cfg):
    from engine.scanner import format_signal, trade_plan
    df, sigs = analyze(M.synthetic(42), cfg)
    s = sigs[-1]
    cap, det = format_signal({"symbol": "X", "rank": 1}, "4h", "futures", s, trade_plan(s, "futures", cfg), {"n": 0},
                             True, "", [], research_note="No validated edge")
    assert "RESEARCH SIGNAL" in cap and "Verified" not in cap
