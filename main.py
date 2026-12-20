"""crypto-ai - command line.

  python main.py scan                    one pass: signals, paper trades, zones, news, listings -> Telegram
  python main.py scan --only BTC ETH     limit to some coins
  python main.py daily-report            paper-trading accuracy report -> Telegram
  python main.py research                walk-forward test of exit plans, the filter and a learned score -> Telegram
  python main.py run                     scan forever every N minutes (for a VPS/PC instead of GitHub Actions)
  python main.py zones SOL --tf 4h       buy/sell areas for a coin + chart
  python main.py backtest SOL --tf 4h --mode futures
  python main.py demo                    offline demo on synthetic data (no internet needed)
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd

from engine.backtest import backtest_setups, passes_gate
from engine.charts import plot_signal
from engine.config import DATA_DIR, load_config
from engine.signals import SETUP_NAMES, _f
from engine.zones import current_zones


def _md(cfg):
    from engine.data import MarketData
    return MarketData(cfg)


def _load(md, sym):
    def get(tf):
        for key in md.spot_sources():
            if f"{sym}/{md.quote(key)}" in md.markets(key):
                return md.ohlcv(f"{sym}/{md.quote(key)}", tf, key)
        return md.ohlcv(f"{sym}/{md.fut_quote}:{md.fut_quote}", tf, "futures")
    return get


def _btc(md):
    from engine.indicators import btc_regime
    try:
        return btc_regime(_load(md, "BTC")("1d"))
    except Exception:
        return None


def print_bt_table(bt, cfg):
    rows = []
    for (setup, d), (st, _) in sorted(bt.items(), key=lambda kv: -kv[1][0].get("total_r", -1e9)):
        if not st.get("n"):
            continue
        ok, why = passes_gate(st, cfg)
        pf = "inf" if st["profit_factor"] == float("inf") else f"{st['profit_factor']:.2f}"
        rows.append(f"{SETUP_NAMES[setup][:38]:38} {d:5} {st['n']:4} {st['win_rate']:6.0%} {pf:>6} "
                    f"{st['avg_r']:+7.2f} {st['total_r']:+8.1f} {st['max_dd_r']:7.1f}  {'PASS' if ok else 'fail: ' + why}")
    print(f"{'setup':38} {'dir':5} {'n':>4} {'win':>6} {'PF':>6} {'avgR':>7} {'totalR':>8} {'maxDD':>7}  gate")
    print("\n".join(rows) if rows else "(no closed trades)")


def cmd_scan(cfg, a):
    from engine.alerts import Alerter
    from engine.scanner import Scanner
    from engine.storage import Store
    try:
        md = _md(cfg)
    except Exception as e:
        print(f"[scan] {e}")
        st = Store()
        if st.once(f"err:nodata:{int(time.time() // 21600)}"):      # at most one alert per 6 hours
            Alerter(cfg).send(f"⚠️ crypto-ai could not reach any exchange this run.\n{e}\n"
                              "Paper trades are paused until data returns. If this keeps happening on GitHub "
                              "Actions, use a self-hosted runner (see README).")
        st.save()
        return 0
    Scanner(cfg, md).scan_once(only={x.upper() for x in a.only} if a.only else None)
    return 0


def cmd_daily(cfg, a):
    from engine.alerts import Alerter
    from engine.paper import PaperBook
    from engine.report import build_report, futures_update
    from engine.storage import Store
    st = Store()
    book = PaperBook(cfg, st).book
    alert = Alerter(cfg)
    if a.only != "futures":
        text, img = build_report(st, book, cfg)
        last = st.kv_get("last_run")
        if last:
            text += f"\nLast scan: {last['utc']} UTC · {last['coins']} coins · {last['seconds']}s"
        alert.send(text, img)
    alert.send(futures_update(st, book, cfg), html=True)
    return 0


def cmd_research(cfg, a):
    from engine.alerts import Alerter
    from engine.research import analyse, collect, recommend, save, telegram_report
    from engine.scanner import analyze
    from engine.storage import Store
    from engine.universe import load_universe
    md = _md(cfg)
    st = Store()
    uni, _ = load_universe(cfg, md, st)
    uni.sort(key=lambda c: c.get("rank") or 9999)
    for c in uni:
        c["src"] = c["spot_src"] if c["spot"] else "futures"
    if a.only:
        uni = [c for c in uni if c["symbol"] in {x.upper() for x in a.only}]
    rows = collect(cfg, md, uni, _btc(md), analyze)
    res, model = analyse(rows, cfg)
    recs = recommend(res, cfg)
    save(res, recs, model, rows)
    alert = Alerter(cfg)
    alert.send(telegram_report(res, recs, cfg), html=True)
    # independent validation of the learned score on the same historical signals
    from engine import validate as VAL
    try:
        btc_daily = _load(md, "BTC")("1d")
    except Exception:
        btc_daily = None
    V = VAL.validate(rows, cfg, btc_daily)
    VAL.save(V)
    alert.send(VAL.report_text(V, cfg), html=True)
    st.save()
    return 0


def cmd_weekly(cfg, a):
    from engine.alerts import Alerter
    from engine.paper import PaperBook
    from engine.report import weekly_report
    from engine.storage import Store
    st = Store()
    Alerter(cfg).send(weekly_report(st, PaperBook(cfg, st).book, cfg), html=True)
    return 0


def cmd_run(cfg, a):
    from engine.scanner import Scanner
    Scanner(cfg, _md(cfg)).run_forever()


def cmd_zones(cfg, a):
    from engine.scanner import analyze
    md = _md(cfg)
    df, _ = analyze(_load(md, a.symbol.upper())(a.tf), cfg, _btc(md), a.symbol.upper() == "BTC")
    sup, res, trend, _ = current_zones(df, cfg["analysis"])
    print(f"{a.symbol.upper()} {a.tf}  price {_f(df['close'].iloc[-1])}  structure: {trend}")
    print("Strong BUY areas (support):")
    for z in sup:
        print("   ", z.describe(_f))
    print("Strong SELL areas (resistance):")
    for z in res:
        print("   ", z.describe(_f))
    print("chart:", plot_signal(df, f"{a.symbol.upper()} {a.tf} - buy/sell zones", f"zones_{a.symbol.upper()}_{a.tf}", sup, res))


def cmd_backtest(cfg, a):
    from engine.scanner import analyze
    md = _md(cfg)
    df, sigs = analyze(_load(md, a.symbol.upper())(a.tf), cfg, _btc(md), a.symbol.upper() == "BTC")
    bt = backtest_setups(sigs, df, cfg, a.mode, a.tf, min_score=cfg["scan"]["min_confluence"])
    print(f"{a.symbol.upper()} {a.tf} {a.mode}: {len(df)} candles {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}")
    print_bt_table(bt, cfg)
    rows = [dict(setup=t.setup, direction=t.direction, signal_time=df.index[t.signal_idx], entry=t.entry,
                 exit_time=df.index[t.exit_idx], exit=t.exit_reason, r=round(t.r, 3), bars=t.bars)
            for _, (_, ts) in bt.items() for t in ts]
    if rows:
        out = DATA_DIR / f"backtest_{a.symbol.upper()}_{a.tf}_{a.mode}.csv"
        pd.DataFrame(rows).sort_values("signal_time").to_csv(out, index=False)
        print("trades:", out)


# ------------------------------------------------------------------ offline demo
def synthetic(seed, n=3000, start=100.0, freq="4h"):
    """Regime-switching random walk with volume spikes - only for testing the pipeline."""
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.normal(0, 0.0012, n // 150 + 1), 150)[:n]
    vol = np.repeat(rng.uniform(0.006, 0.02, n // 200 + 1), 200)[:n]
    ret = drift + vol * rng.standard_t(4, n) * 0.7
    close = start * np.exp(np.cumsum(ret))
    open_ = np.r_[start, close[:-1]]
    wick = np.abs(rng.normal(0, 1, (2, n))) * vol * close * 0.6
    high = np.maximum(open_, close) + wick[0]
    low = np.minimum(open_, close) - wick[1]
    volume = rng.lognormal(10, 0.4, n) * (1 + 40 * np.abs(ret))
    idx = pd.date_range("2024-01-01", periods=n, freq=freq)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)


def cmd_demo(cfg, a):
    from engine.alerts import Alerter, strip_html
    from engine.scanner import analyze, chart_subtitle, format_signal, trade_plan
    print("OFFLINE DEMO on synthetic prices - the numbers mean nothing, it only proves the pipeline works.\n")
    if not a.telegram:
        cfg["alerts"]["telegram"] = False
    alert = Alerter(cfg)
    for k, (sym, seed) in enumerate((("DEMOA", 1), ("DEMOB", 7), ("DEMOC", 42))):
        df, sigs = analyze(synthetic(seed), cfg)
        bt = backtest_setups(sigs, df, cfg, "futures", "4h", min_score=cfg["scan"]["min_confluence"])
        print(f"--- {sym}: {len(sigs)} raw signals over {len(df)} candles")
        print_bt_table(bt, cfg)
        cand = [s for s in sigs if s.score >= cfg["scan"]["min_confluence"]]
        if not cand:
            continue
        s = cand[-1]
        cut = df.iloc[: s.idx + 1]
        st, trades = backtest_setups([x for x in sigs if x.idx < s.idx and x.setup == s.setup], cut, cfg, "futures", "4h",
                                     min_score=cfg["scan"]["min_confluence"]).get((s.setup, s.direction), ({"n": 0}, []))
        ok, why = passes_gate(st, cfg)
        caption, details = format_signal({"symbol": sym, "rank": k + 1}, "4h", "futures", s,
                                          trade_plan(s, "futures", cfg), st, ok, why, [],
                                          paper_line="DEMO - synthetic prices, not a real signal.")
        img = plot_signal(cut, f"{sym}/USDT · 4h · FUTURES {s.direction.upper()} (DEMO DATA)", f"demo_{sym}",
                          s.supports, s.resistances, s, trades, subtitle=chart_subtitle(s, st, ok))
        alert.send(details, img, caption="🧪 <b>DEMO - synthetic data</b>\n" + caption, html=True)


def main():
    ap = argparse.ArgumentParser(description="crypto-ai")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan"); s.add_argument("--only", nargs="*")
    dr = sub.add_parser("daily-report")
    dr.add_argument("--only", choices=["futures"], default=None, help="send only the futures paper update")
    sub.add_parser("run")
    rs = sub.add_parser("research"); rs.add_argument("--only", nargs="*")
    sub.add_parser("weekly-report")
    z = sub.add_parser("zones"); z.add_argument("symbol"); z.add_argument("--tf", default="4h")
    b = sub.add_parser("backtest"); b.add_argument("symbol"); b.add_argument("--tf", default="4h")
    b.add_argument("--mode", default="futures", choices=["swing", "futures"])
    dm = sub.add_parser("demo")
    dm.add_argument("--telegram", action="store_true", help="also send the demo signals to Telegram (preview the format)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    fn = {"scan": cmd_scan, "daily-report": cmd_daily, "run": cmd_run, "zones": cmd_zones, "research": cmd_research, "weekly-report": cmd_weekly,
          "backtest": cmd_backtest, "demo": cmd_demo}[a.cmd]
    return fn(cfg, a) or 0


if __name__ == "__main__":
    sys.exit(main())
