"""Tests for the edge research lab (tools/edge): no look-ahead in any family, cost accounting, pipeline."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "edge"))
import lab as L  # noqa: E402
import run as R  # noqa: E402


def _write(root, tf, sym, df):
    p = Path(root) / f"spot_{tf}"
    p.mkdir(parents=True, exist_ok=True)
    with gzip.open(p / f"{sym}.csv.gz", "wt") as f:
        df.to_csv(f)


def _series(seed, idx, drift=0.0):
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, 0.03, len(idx))
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100, c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.01, len(idx))))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.01, len(idx))))
    v = rng.lognormal(10, 0.5, len(idx))
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": v, "quote_volume": v * c,
                         "trades": 1, "tb_quote": v * c / 2}, index=idx)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp("hist")
    idx = pd.date_range("2018-06-01", "2026-12-19", freq="1D")
    for i, s in enumerate(["BTCUSDT", "ETHUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"]):
        df = _series(i, idx)
        if s == "DDDUSDT":
            df = df.loc[:"2022-06-30"]            # a delisted pair
        _write(root, "1d", s, df)
    f = pd.DataFrame({"rate": 0.0001}, index=pd.date_range("2020-01-01", "2026-12-19", freq="8h"))
    (Path(root) / "funding").mkdir()
    with gzip.open(Path(root) / "funding" / "BTCUSDT.csv.gz", "wt") as fh:
        f.to_csv(fh)
    return root


def test_no_lookahead_any_family(root):
    P, ctx = R.build_ctx(root, "1d")
    cut = P["close"].index[2000]
    Pc = {k: v.loc[:cut] for k, v in P.items()}
    ctxc = dict(ctx, elig=ctx["elig"].loc[:cut])
    for fam in R.FAMS_BY_TF["1d"]:
        for prm in R.grid(fam)[:2]:
            full = L.signals(fam, P, R.scale_params(fam, prm, "1d"), ctx).loc[:cut]
            part = L.signals(fam, Pc, R.scale_params(fam, prm, "1d"), ctxc)
            a, b = full.fillna(0).values, part.reindex(full.index).fillna(0).values
            assert np.allclose(a, b), f"{fam} {prm} uses future data"


def test_costs_and_delisting(root):
    P, ctx = R.build_ctx(root, "1d")
    sig = P["close"] * 0 + 1.0                       # always long everything eligible
    bt0 = L.backtest(sig, P, ctx, cost_mult=0.0)
    bt1 = L.backtest(sig, P, ctx, cost_mult=1.0)
    bt2 = L.backtest(sig, P, ctx, cost_mult=2.0)
    c1, c2 = (bt0["net"] - bt1["net"]).sum(), (bt0["net"] - bt2["net"]).sum()
    assert c1 > 0 and c2 > c1 * 1.9
    assert (bt1["pos"]["DDDUSDT"].loc["2022-07-02":] == 0).all()      # no position after delisting


def test_pipeline_quick(root, monkeypatch, tmp_path):
    monkeypatch.setattr(R, "OUT", tmp_path)
    val, tfc = R.run(root, quick=True)
    rows, fin, _ = R.finalize(root)
    reg = pd.read_csv(tmp_path / "registry.csv")
    assert len(reg) > 40 and {"dev", "dev_selected"} <= set(reg["stage"])
    # random-walk data must not produce a validated edge
    assert not any(r.get("stage2_pass") for r in rows)


def test_portfolio_shadow_forward_only(root, tmp_path, monkeypatch):
    import engine.portfolio_shadow as PS
    monkeypatch.setattr(PS, "START", "2026-06-01")
    frames = {}
    for s in ("BTCUSDT", "ETHUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT"):
        d = pd.read_csv(Path(root) / "spot_1d" / f"{s}.csv.gz", index_col=0, parse_dates=True)
        frames[s] = d[["open", "high", "low", "close", "volume"]].loc["2025-01-01":]
    new = PS.update(frames, store_root=tmp_path)
    assert new and min(r["date"] for r in new) >= "2026-06-01"
    assert PS.update(frames, store_root=tmp_path) == []              # append-only, nothing recorded twice
    sm = PS.summary(store_root=tmp_path)
    assert set(sm) == set(PS.STRATS)
