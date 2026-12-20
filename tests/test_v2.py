"""v2 research infrastructure: lifecycle approvals, shadow portfolio v2 audit trail, no-look-ahead engines."""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _reg(tmp, status="forward_testing", verdict="failed", indep=False):
    ev = Path(tmp) / "val.json"
    ev.write_text(json.dumps({"verdict": verdict}))
    return {"strategies": [{"id": "s1", "version": 1, "status": status, "shadow": True,
                            "builder": "tests.test_v2:toy_builder", "params": {}, "forward_start": "2020-01-01",
                            "validation_evidence": str(ev), "validated_independently": indep,
                            "approval": {"approved_by": None, "approved_at": None}}]}


def toy_builder(D, p):
    """Long the coin whose last completed close is above its 5-day mean."""
    c = D["close"]
    return (c > c.rolling(5).mean()).astype(float) * 0.5


def test_alerts_off_by_default_and_no_automatic_approval(tmp_path):
    from engine import lifecycle as L
    reg = _reg(tmp_path)
    assert not L.alerts_permitted("s1", reg)
    with pytest.raises(PermissionError):
        L.set_status(reg, "s1", "approved")
    with pytest.raises(PermissionError):
        L.approve(reg, "s1", "", ledger=tmp_path / "none.csv")
    with pytest.raises(ValueError):                                     # failed validation -> cannot approve
        L.approve(reg, "s1", "Athul", ledger=tmp_path / "none.csv")
    assert not L.alerts_permitted("s1", reg)
    assert not L.alerts_permitted("does-not-exist", reg)


def test_approval_needs_validation_independence_and_forward_days(tmp_path):
    from engine import lifecycle as L
    reg = _reg(tmp_path, verdict="passed", indep=False)
    led = tmp_path / "daily.csv"
    pd.DataFrame({"date": pd.date_range("2027-01-01", periods=30).strftime("%Y-%m-%d"), "strategy_id": "s1"}).to_csv(led, index=False)
    with pytest.raises(ValueError):
        L.approve(reg, "s1", "Athul", ledger=led)                       # not independently reproduced
    reg["strategies"][0]["validated_independently"] = True
    with pytest.raises(ValueError):
        L.approve(reg, "s1", "Athul", ledger=led)                       # only 30 forward days
    rng = np.random.default_rng(0)
    pd.DataFrame({"date": pd.date_range("2027-01-01", periods=95).strftime("%Y-%m-%d"), "strategy_id": "s1",
                  "net": rng.normal(0.0, 0.01, 95)}).to_csv(led, index=False)
    with pytest.raises(ValueError):
        L.approve(reg, "s1", "Athul", ledger=led)                       # 95 days but no credible forward edge
    pd.DataFrame({"date": pd.date_range("2027-01-01", periods=95).strftime("%Y-%m-%d"), "strategy_id": "s1",
                  "net": rng.normal(0.004, 0.01, 95)}).to_csv(led, index=False)
    L.approve(reg, "s1", "Athul", ledger=led)
    assert L.alerts_permitted("s1", reg, ledger=led)
    L.suspend(reg, "s1", "test")                                        # automatic transitions only go down
    assert reg["strategies"][0]["status"] == "suspended" and not L.alerts_permitted("s1", reg)


def _daily(n=60, seed=0, syms=("AAAUSDT", "BBBUSDT")):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2027-01-01", periods=n, freq="1D")
    out = {}
    for s in syms:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, n)))
        out[s] = pd.DataFrame({"open": c, "high": c * 1.02, "low": c * 0.98, "close": c, "volume": 1e7}, index=idx)
    return out


def test_shadow_v2_records_orders_and_ignores_incomplete_candle(tmp_path, monkeypatch):
    from engine import shadow_v2 as S
    monkeypatch.setattr(S, "DIR", tmp_path)
    monkeypatch.setattr(S, "ORDERS", tmp_path / "orders.csv")
    monkeypatch.setattr(S, "DAILY", tmp_path / "daily.csv")
    monkeypatch.setattr(S, "POS", tmp_path / "positions.json")
    reg = _reg(tmp_path)
    d = _daily()
    now = d["AAAUSDT"].index[-1] + pd.Timedelta(hours=21)              # last row = today, in progress
    D1, _ = S.build_panel(d, now)
    d2 = {k: v.copy() for k, v in d.items()}
    d2["AAAUSDT"].iloc[-1, d2["AAAUSDT"].columns.get_loc("close")] *= 3   # move the in-progress candle
    D2, px2 = S.build_panel(d2, now)
    assert D1["close"].equals(D2["close"])                                # signal data unchanged
    assert px2["AAAUSDT"] == d2["AAAUSDT"]["close"].iloc[-1]             # but the available price is live
    rows = S.update(d, now_utc=now, reg=reg)
    assert len(rows) == 1 and rows[0]["strategy_id"] == "s1"
    o = pd.read_csv(tmp_path / "orders.csv")
    assert set(o.columns) >= {"signal_ts", "available_price", "order_type", "est_cost_bps", "status", "reject_reason", "version"}
    f = o[o.status == "filled"]
    assert len(f) and (f["observed_cost_bps"] > S.FEE_TAKER * 1e4).all()  # fee + spread, never free
    assert S.update(d, now_utc=now, reg=reg) == []                       # once per day


def test_post_only_needs_trade_through(tmp_path, monkeypatch):
    from engine import shadow_v2 as S
    for k, v in {"DIR": tmp_path, "ORDERS": tmp_path / "o.csv", "DAILY": tmp_path / "d.csv", "POS": tmp_path / "p.json"}.items():
        monkeypatch.setattr(S, k, v)
    reg = _reg(tmp_path)
    reg["strategies"][0]["order_type"] = "post_only"
    reg["strategies"][0]["limit_timeout_days"] = 1
    d = _daily(seed=3)
    now = d["AAAUSDT"].index[-1] + pd.Timedelta(hours=21)
    S.update(d, now_utc=now, reg=reg)
    pend = json.loads((tmp_path / "p.json").read_text())["s1"]["pending"]
    if not pend:
        pytest.skip("toy signal produced no order")
    # next day: price never trades through the limits -> unfilled after timeout
    nxt = {}
    for s, df in d.items():
        last = df["close"].iloc[-1]
        row = pd.DataFrame({"open": last, "high": last * 5, "low": last * 5, "close": last * 5, "volume": 1e7},
                           index=[df.index[-1] + pd.Timedelta(days=1)]) if any(o["side"] == "buy" for o in pend) else \
            pd.DataFrame({"open": last, "high": last * 0.2, "low": last * 0.2, "close": last * 0.2, "volume": 1e7},
                         index=[df.index[-1] + pd.Timedelta(days=1)])
        nxt[s] = pd.concat([df, row])
    S.update(nxt, now_utc=now + pd.Timedelta(days=1), reg=reg)
    o = pd.read_csv(tmp_path / "o.csv")
    buys = o[(o.side == "buy") & (o.status.isin(["filled", "unfilled"]))]
    assert len(buys) == 0 or (buys.status == "unfilled").all()           # touching/gapping away is not a fill


def test_weight_engine_no_lookahead_and_buffer():
    from tools.edge import v2_common as C
    idx = pd.date_range("2022-01-01", periods=50)
    rng = np.random.default_rng(1)
    opn = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .02, (50, 3)), axis=0)), index=idx, columns=list("abc"))
    W = pd.DataFrame(0.0, index=idx, columns=list("abc"))
    W.iloc[20:, 0] = 1.0
    bt = C.backtest_weights(W, opn, pd.DataFrame(0.0, index=idx, columns=list("abc")), fee=0.0)
    assert (bt["gross"].iloc[:21] == 0).all()                           # decided at close 20 -> earns from bar 21
    assert np.isclose(bt["gross"].iloc[21], opn["a"].iloc[22] / opn["a"].iloc[21] - 1)
    tgt = pd.DataFrame(1.0, index=idx, columns=["a"])
    tgt.iloc[3:, 0] = 1.1                                               # a 10% change is inside the 25% buffer
    reb = pd.Series(True, index=idx)
    assert (C.buffered(tgt, reb).iloc[3:, 0] == 1.0).all()


@pytest.mark.parametrize("fn", ["b1_tsmom_ls", "b2_tsmom_long", "b3_xsmom", "c4_orderflow"])
def test_lowfreq_strategies_no_lookahead(fn):
    from tools.edge import v2_lowfreq as V
    from engine.edge_testdata import synthetic_D
    D = synthetic_D()
    params = {"b1_tsmom_ls": {"L": 30, "reb": 7, "u": 10}, "b2_tsmom_long": {"L": 30, "reb": 7, "u": 10},
              "b3_xsmom": {"L": 30, "reb": 7}, "c4_orderflow": {"kind": "xs", "win": 7}}[fn]
    W1 = getattr(V, fn)(D, params)
    cut = D["close"].index[300]
    D2 = {k: (v.copy() if isinstance(v, (pd.DataFrame, pd.Series)) else v) for k, v in D.items()}
    for k in ("close", "open", "quote_volume", "tb_quote"):
        D2[k].loc[cut + pd.Timedelta(days=1):] *= 1.7                   # rewrite the future
    D2.update(V_derived(D2))
    W2 = getattr(V, fn)(D2, params)
    pd.testing.assert_frame_equal(W1.loc[:cut], W2.loc[:cut])


def V_derived(D):
    from engine.edge_testdata import derived
    return derived(D)
