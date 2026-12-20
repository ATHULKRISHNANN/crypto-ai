"""Smoke-test the cycle-3 live builder (H3-3 combo_live) on real exchange data, writing nothing to state.
Runs on a GitHub runner (the research workspace cannot reach exchanges)."""
import sys
import tempfile
from pathlib import Path

import os
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd                                                  # noqa: E402
from engine.config import load_config                                # noqa: E402
from engine.data import MarketData                                   # noqa: E402
from engine.shadow_v2 import build_panel                             # noqa: E402
from tools.edge.v3_live import combo_live, okx_funding_daily         # noqa: E402

COINS = "BTC ETH SOL XRP BNB DOGE ADA TRX LINK AVAX SUI TON XLM HBAR BCH LTC DOT UNI NEAR APT AAVE ETC ICP FIL ATOM ARB OP INJ".split()


def main():
    cfg = load_config()
    md = MarketData(cfg)
    src = md.spot_sources()[0]
    daily = {}
    for c in COINS:
        df = md.ohlcv(f"{c}/{md.quote(src)}", "1d", which=src)
        if df is not None and len(df) > 250:
            daily[c + "USDT"] = df[["open", "high", "low", "close", "volume"]]
    print(f"daily frames: {len(daily)} coins from {md.ex_id(src)}")
    D, px = build_panel(daily, pd.Timestamp.now("UTC"))
    F = okx_funding_daily(list(daily), D["close"].index)
    print(f"OKX funding: {int(F.notna().any().sum())} coins with data, last day {F.dropna(how='all').index.max()}")
    W = combo_live(D)
    last = W.iloc[-1]
    print("H3-3 weights at last completed day:", last[last != 0].round(3).to_dict())
    assert F.notna().any().sum() >= 12, "too few coins with funding"
    assert (last > 0).sum() >= 3 and (last < 0).sum() >= 3, "expected a long and a short leg"


if __name__ == "__main__":
    main()
