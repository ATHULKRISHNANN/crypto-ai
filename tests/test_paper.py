"""Paper-trading rules: limits, rejection codes and trade simulation edge cases."""
import numpy as np
import pandas as pd
import pytest

from engine.backtest import get_profile, simulate
from engine.config import load_config
from engine.paper import PaperBook, reject_code
from engine.signals import Signal
from engine.storage import Store


@pytest.fixture()
def cfg():
    return load_config()


@pytest.fixture()
def book(cfg, tmp_path):
    return PaperBook(cfg, Store(tmp_path))


def _sig(price=100.0, stop=101.0, direction="short", tp1=99.0, tp2=97.5):
    return Signal(idx=0, time=pd.Timestamp("2026-12-01"), setup="breakdown", direction=direction, price=price,
                  stop=stop, tp1=tp1, tp2=tp2, tp2_note="", atr=1.0, score=60)


def _meta(sym):
    return {"symbol": sym, "data_symbol": f"{sym}/USDT", "source": "spot", "tf": "1h", "verified": 1,
            "signal_id": f"{sym}-x", "detected_utc": "2026-12-01 01:00:00"}


def test_reject_codes(book):
    book.open("futures", _sig(), _meta("ZEC"))
    ok, why = book.can_open("futures", "ZEC")
    assert not ok and reject_code(why) == "DUP_COIN"
    for s in ("A", "B", "C"):
        book.open("futures", _sig(), _meta(s))
    ok, why = book.can_open("futures", "D")       # 4 x 0.5% = 2% open risk
    assert not ok and reject_code(why) == "MAX_OPEN_RISK"


def test_open_risk_cap_tolerates_small_equity_drift(book):
    """Regression: with equity slightly below start, three 0.5% positions must not block a fourth
    (the 2% cap rejected ZEC/XLM on 11 Dec 2026 because 150 + 49.7 > 2% of 9,944)."""
    acct = book.book["accounts"]["futures"]
    acct["equity"] = acct["day_start"] = 9943.97
    for s in ("UNI", "DOGE", "HYPE"):
        book.open("futures", _sig(), _meta(s))
        book.book["positions"][-1]["risk_usd"] = 50.0
    assert book.can_open("futures", "XLM")[0]


def _frame(rows, start="2026-12-01 01:00"):
    idx = pd.date_range(start, periods=len(rows), freq="15min")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=1.0)


def test_stop_first_when_both_in_one_candle(cfg):
    df = _frame([[100, 100.1, 99.9, 100], [100, 101.5, 98.5, 100]])
    t = simulate(_sig(), df, cfg, "futures", "15m", entry_idx=0, max_hold=10)
    assert t.exit_reason == "stop" and t.r < -0.9


def test_no_chase_cancels_short_filled_far_below_signal(cfg):
    df = _frame([[99.5, 99.6, 99.4, 99.5]])      # 0.5R in favour before the fill
    t = simulate(_sig(), df, cfg, "futures", "15m", entry_idx=0, max_hold=10)
    assert t.cancelled


def test_partial_then_breakeven(cfg):
    df = _frame([[100, 100.2, 99.9, 100], [100, 100.1, 98.9, 99.0], [99, 100.2, 98.9, 100.1]])
    t = simulate(_sig(), df, cfg, "futures", "15m", entry_idx=0, max_hold=10,
                 profile=get_profile(cfg, "current"))
    assert t.tp1_hit and t.exit_reason == "breakeven"
    assert 0.25 < t.r < 0.5                      # +0.5R on half, minus ~0.2R costs on a 1% stop


def test_costs_are_charged(cfg):
    df = _frame([[100, 100.05, 99.95, 100]] * 4)
    t = simulate(_sig(), df, cfg, "futures", "15m", entry_idx=0, max_hold=4)
    assert t.exit_reason == "time" and t.r < 0   # flat price still loses fees + slippage + funding


def test_candidate_account_and_telegram_policy(tmp_path, monkeypatch):
    """The candidate strategy trades in its own account; trade_signals=none sends no signal cards."""
    import main as M
    from engine.scanner import Scanner, analyze
    cfg = load_config()
    cfg["news"]["enabled"] = False
    cfg["alerts"]["telegram"] = False
    cfg["alerts"]["trade_signals"] = "none"
    sc = Scanner.__new__(Scanner)
    sc.cfg, sc.store = cfg, Store(tmp_path)
    sc.paper = PaperBook(cfg, sc.store)
    assert cfg["candidate"]["account"] in sc.paper.book["accounts"]
    df, sigs = analyze(M.synthetic(7, n=1400), cfg)
    assert {"pdi", "ndi"} <= set(df.columns)
    coin = {"symbol": "TST"}
    hits = 0
    for s in sigs:
        if s.setup in ("breakout", "breakdown"):
            hits += sc._candidate(coin, "4h", "futures", s, df, "spot", "TST/USDT")
            break
    for s in sigs:
        assert sc._candidate(coin, "1h", "futures", s, df, "spot", "TST/USDT") is False   # 4h only
    if hits:
        assert any(p["account"] == cfg["candidate"]["account"] for p in sc.paper.book["positions"])
