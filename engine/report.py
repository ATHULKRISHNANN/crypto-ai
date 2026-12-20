"""Daily paper-trading accuracy report (text + equity chart) for Telegram."""
import time
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CHART_DIR


def _today(cfg):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    tz = cfg.get("alerts", {}).get("timezone", "UTC")
    return datetime.now(ZoneInfo(tz)).strftime("%d %b %Y")
from .paper import ACCOUNTS

LABEL = {"swing": "SWING (verified)", "futures": "FUTURES (verified)",
         "swing_research": "Swing research (unverified)", "futures_research": "Futures research (unverified)"}


def _stats(rs):
    rs = np.array(rs, dtype=float)
    if len(rs) == 0:
        return None
    w = rs > 0
    gl = -rs[~w].sum()
    eq = np.cumsum(rs)
    dd = float((eq - np.maximum.accumulate(np.concatenate([[0], eq]))[1:]).min())
    return {"n": len(rs), "wins": int(w.sum()), "losses": int((rs < 0).sum()), "wr": float(w.mean()),
            "avg": float(rs.mean()), "total": float(rs.sum()),
            "pf": float(rs[w].sum() / gl) if gl > 0 else float("inf"), "dd": dd}


def _fmt(s):
    if not s:
        return "no closed trades yet"
    pf = "∞" if s["pf"] == float("inf") else f"{s['pf']:.2f}"
    return (f"{s['n']} trades · {s['wins']}W/{s['losses']}L · win {s['wr']:.0%} · avg {s['avg']:+.2f}R · "
            f"total {s['total']:+.1f}R · PF {pf} · max DD {s['dd']:.1f}R")


def build_report(store, book, cfg):
    trades = [t for t in store.trades() if t["exit_reason"] != "cancelled"]
    for t in trades:
        t["r"] = float(t["r"])
    day_ago = pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timedelta(hours=24)
    lines = [f"📊 DAILY PAPER-TRADING REPORT · {_today(cfg)}", ""]
    for a in ACCOUNTS:
        acct = book["accounts"][a]
        mine = [t for t in trades if t["mode"] == a]
        recent = [t for t in mine if pd.Timestamp(t["exit_time"]) >= day_ago]
        openp = [p for p in book["positions"] if p["account"] == a]
        ret = (acct["equity"] / acct["start"] - 1) * 100
        lines += [f"■ {LABEL[a]}",
                  f"  Equity ${acct['equity']:,.2f} ({ret:+.2f}%) · open {len(openp)} · last 24h: {len(recent)} closed",
                  f"  All time: {_fmt(_stats([t['r'] for t in mine]))}"]
        if recent:
            lines.append(f"  Last 24h: {_fmt(_stats([t['r'] for t in recent]))}")
        lines.append("")
    # by setup, verified accounts only
    by = defaultdict(list)
    for t in trades:
        if t["mode"] in ("swing", "futures"):
            by[f"{t['mode']} · {t['setup']} · {t['direction']}"].append(t["r"])
    if by:
        lines.append("By setup (verified accounts):")
        for k, v in sorted(by.items(), key=lambda kv: -sum(kv[1])):
            s = _stats(v)
            lines.append(f"  {k}: {s['n']} trades, win {s['wr']:.0%}, {s['total']:+.1f}R")
        lines.append("")
    openp = book["positions"]
    if openp:
        lines.append("Open paper positions:")
        for p in openp[:20]:
            lines.append(f"  #{p['id']} {p['symbol']} {p['direction']} {p['tf']} [{p['account']}] {p['status']}")
        lines.append("")
    n_sig = len(store.signals())
    lines.append(f"Signals recorded all time: {n_sig}. Full record: state branch → trades.csv / signals.csv.")
    lines.append("Accuracy needs ~30+ closed trades per account before it means much.")
    return "\n".join(lines), equity_chart(trades, book)


def equity_chart(trades, book):
    if not trades:
        return None
    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor="#0f1115")
    ax.set_facecolor("#0f1115")
    colors = {"swing": "#26a69a", "futures": "#42a5f5", "swing_research": "#8d6e63", "futures_research": "#9e9e9e"}
    for a in ACCOUNTS:
        mine = sorted([t for t in trades if t["mode"] == a], key=lambda t: t["exit_time"])
        if not mine:
            continue
        x = [pd.Timestamp(t["exit_time"]) for t in mine]
        y = [float(t["equity_after"]) for t in mine]
        start = book["accounts"][a]["start"]
        ax.step([x[0]] + x, [start] + y, where="post", color=colors[a], lw=1.6, label=LABEL[a])
    ax.axhline(float(book["accounts"]["swing"]["start"]), color="#555", lw=0.8, ls="--")
    ax.set_title("Paper equity by account (USD)", color="white", loc="left")
    ax.tick_params(colors="#9aa0a6", labelsize=8)
    for s in ax.spines.values():
        s.set_color("#2a2e35")
    ax.grid(color="#1c2027", lw=0.6)
    ax.legend(fontsize=8, facecolor="#0f1115", labelcolor="#9aa0a6", edgecolor="#2a2e35")
    fig.tight_layout()
    path = CHART_DIR / "equity.png"
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------- futures daily update
def _live_prices(positions, store, cfg):
    """Latest price for each open position, from the exchange its signal used. Never raises."""
    out = {}
    if not positions:
        return out
    try:
        from .data import _build
    except Exception:
        return out
    ex_of = {s["id"]: s.get("exchange") for s in store.signals()}
    chain = {e["id"]: e for e in cfg["exchanges"]["spot"] + (cfg["exchanges"].get("futures") or [])}
    cache = {}
    for p in positions:
        ex_id = ex_of.get(p.get("signal_id"))
        if not ex_id or ex_id not in chain:
            continue
        try:
            if ex_id not in cache:
                cache[ex_id] = _build(chain[ex_id], "spot")
            out[p["id"]] = float(cache[ex_id].fetch_ticker(p["data_symbol"])["last"])
        except Exception as e:
            print(f"[report] price for {p['symbol']}: {type(e).__name__}")
    return out


def _open_r(p, price):
    long = p["direction"] == "long"
    entry, stop = float(p["entry"]), float(p["stop"])
    risk = abs(float(p.get("price", entry)) - stop)          # planned risk, same basis as closed trades
    if risk <= 0:
        return 0.0
    move = ((price - entry) if long else (entry - price)) / risk
    if p.get("tp1_notified"):                       # half already banked at TP1
        tp1_r = abs(float(p["tp1"]) - entry) / risk
        return 0.5 * tp1_r + 0.5 * move
    return move


def futures_update(store, book, cfg):
    """Telegram HTML message focused on the futures paper account."""
    from html import escape as e
    from .signals import _f
    focus = [x.upper() for x in cfg["universe"].get("futures_focus", [])]
    acct = book["accounts"]["futures"]
    trades = [t for t in store.trades() if t["mode"] == "futures" and t["exit_reason"] != "cancelled"]
    for t in trades:
        t["r"], t["pnl_usd"] = float(t["r"]), float(t["pnl_usd"])
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    recent = [t for t in trades if pd.Timestamp(t["exit_time"]) >= now - pd.Timedelta(hours=24)]
    openp = [p for p in book["positions"] if p["account"] == "futures"]
    prices = _live_prices([p for p in openp if p["status"] == "open"], store, cfg)

    ret = (acct["equity"] / acct["start"] - 1) * 100
    dd = (acct["peak"] - acct["equity"]) / acct["peak"] * 100
    from .scanner import validation_status
    ok_v, wf = validation_status("futures")
    vline = ("✅ Validated out-of-sample edge" if ok_v else
             f"🧪 No validated edge yet (out-of-sample {wf['avg']:+.2f}R/trade over {wf['n']} trades) - research only"
             if wf.get("n") else "🧪 Not yet validated - research only")
    L = [f"📈 <b>FUTURES PAPER UPDATE</b> · {_today(cfg)}", vline, "",
         f"💰 <b>Account</b> ${acct['equity']:,.2f} ({ret:+.2f}%) · drawdown from peak {dd:.1f}%"]
    if time.time() < acct.get("paused_until", 0):
        L.append("⏸ Paused after a losing streak - resumes within 24h")

    L += ["", f"<b>🕐 Last 24 hours</b>"]
    if recent:
        s = _stats([t["r"] for t in recent])
        L.append(f"{s['n']} closed · {s['wins']}W / {s['losses']}L · {s['total']:+.2f}R "
                 f"(${sum(t['pnl_usd'] for t in recent):+,.2f})")
        for t in sorted(recent, key=lambda t: t["exit_time"]):
            icon = "✅" if t["r"] > 0 else ("➖" if abs(t["r"]) < 0.05 else "❌")
            star = "⭐" if t["symbol"] in focus else ""
            L.append(f"{icon} {star}{e(t['symbol'])} {t['direction'].upper()} · {e(t['setup'].replace('_', ' '))} {t['tf']} · "
                     f"{t['exit_reason']} {t['r']:+.2f}R (${t['pnl_usd']:+,.2f})")
    else:
        L.append("No futures trades closed.")

    L += ["", f"<b>📂 Open positions ({len(openp)})</b>"]
    if not openp:
        L.append("None right now.")
    unreal = 0.0
    for p in openp:
        star = "⭐" if p["symbol"] in focus else ""
        head = f"{'🟢' if p['direction'] == 'long' else '🔴'} {star}{e(p['symbol'])} {p['direction'].upper()} {p['tf']}"
        if p["status"] != "open":
            L.append(f"⏳ {head} · waiting for entry fill")
            continue
        price = prices.get(p["id"])
        if price is None:
            L.append(f"{head} · entry {_f(float(p['entry']))} · live price unavailable")
            continue
        r = _open_r(p, price)
        usd = r * float(p["risk_usd"])
        unreal += usd
        L.append(f"{head} · entry {_f(float(p['entry']))} → now {_f(price)} · {r:+.2f}R (${usd:+,.2f})"
                 + (" · TP1 ✔" if p.get("tp1_notified") else "")
                 + f"\n     stop {_f(float(p['stop']))} · TP2 {_f(float(p['tp2']))}")
    if any(p["status"] == "open" for p in openp):
        L.append(f"Unrealised total: ${unreal:+,.2f}")

    L += ["", "<b>📊 All-time accuracy (verified futures)</b>"]
    s = _stats([t["r"] for t in trades])
    if s:
        pf = "∞" if s["pf"] == float("inf") else f"{s['pf']:.2f}"
        longs = [t["r"] for t in trades if t["direction"] == "long"]
        shorts = [t["r"] for t in trades if t["direction"] == "short"]
        L.append(f"{s['n']} trades · win {s['wr']:.0%} · avg {s['avg']:+.2f}R · total {s['total']:+.1f}R · PF {pf} · max DD {s['dd']:.1f}R")
        if longs:
            L.append(f"Longs: {len(longs)} · win {np.mean(np.array(longs) > 0):.0%} · {sum(longs):+.1f}R")
        if shorts:
            L.append(f"Shorts: {len(shorts)} · win {np.mean(np.array(shorts) > 0):.0%} · {sum(shorts):+.1f}R")
        if s["n"] < 30:
            L.append(f"<i>Only {s['n']} trades so far - accuracy becomes meaningful after ~30.</i>")
    else:
        L.append("No closed futures trades yet. Signals only fire on verified setups, so quiet days are normal.")

    if focus:
        L += ["", f"<b>⭐ {' · '.join(focus)}</b>"]
        for sym in focus:
            rs = [t["r"] for t in trades if t["symbol"] == sym]
            if rs:
                ss = _stats(rs)
                L.append(f"{sym}: {ss['n']} trades · win {ss['wr']:.0%} · {ss['total']:+.1f}R")
            else:
                L.append(f"{sym}: no trades yet")

    res = [float(t["r"]) for t in store.trades() if t["mode"] == "futures_research" and t["exit_reason"] != "cancelled"]
    rs_ = _stats(res)
    L += ["", "<b>🔬 Research account</b> (futures signals that failed the backtest check)",
          (f"{rs_['n']} trades · win {rs_['wr']:.0%} · {rs_['total']:+.1f}R - "
           + ("the filter is helping" if s and rs_["avg"] < s["avg"] else "compare with the verified account above"))
          if rs_ else "No closed trades yet."]
    # shadow accounts: every exit plan on the same live signals
    live = cfg.get("exits", {}).get("live_profile", "current")
    sh = []
    for name in cfg.get("exits", {}).get("profiles", {}):
        rs_sh = [float(t["r"]) for t in store.trades() if t["mode"] == f"shadow_futures_{name}" and t["exit_reason"] != "cancelled"]
        st_sh = _stats(rs_sh)
        sh.append((name, st_sh))
    if any(x[1] for x in sh):
        L += ["", "<b>🧪 Exit plans on the same live signals (shadow paper)</b>", "<pre>"
              + "\n".join([f"{'plan':<11}{'trades':>7}{'win':>6}{'avg R':>8}{'total':>8}"]
                          + [f"{n[:10]:<11}{s_['n']:>7}{s_['wr']:>6.0%}{s_['avg']:>+8.2f}{s_['total']:>+8.1f}" + (" ◀" if n == live else "")
                             for n, s_ in sorted(sh, key=lambda x: -(x[1]["avg"] if x[1] else -9)) if s_])
              + "</pre>", "<i>◀ = plan used for your alerts. Switch only when this AND the research results agree.</i>"]
    L += ["", "<i>Paper trading only - no real money. Not financial advice.</i>"]
    return "\n".join(L)


# ---------------------------------------------------------------------------- weekly comparison (item 10/12)
def weekly_report(store, book, cfg):
    """Live paper results of the last 7 days vs what validation expects, plus a review of losing trades."""
    from html import escape as e
    import json as _json
    from .config import STATE_DIR
    from .validate import boot_ci, loser_patterns
    try:
        V = _json.loads((STATE_DIR / "research" / "validation.json").read_text())
    except Exception:
        V = {}
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    wk = str(now - pd.Timedelta(days=7))
    since = cfg.get("safety", {}).get("since", "2026-12-20")
    T = [t for t in store.trades() if t["exit_reason"] != "cancelled"]
    for t in T:
        t["r"] = float(t["r"])
    L = [f"🗓 <b>WEEKLY COMPARISON</b> · {_today(cfg)}", ""]
    L += ["Research status: no strategy has passed validation (docs/edge/RESULTS.md); "
          "trade alerts stay paused until one does.", ""]
    exp = (V.get("checks", {}).get("walk_forward", {}) or {}).get("futures", {})
    if exp.get("n"):
        ci = exp.get("ci_day") or exp.get("ci")
        L.append(f"Validated expectation (futures, out-of-sample): {exp['avg']:+.3f}R/trade "
                 f"[95% CI {ci[0]:+.3f} to {ci[1]:+.3f}], win {exp['win']:.0%}")
        L.append("")

    def line(name, rows):
        rs = [t["r"] for t in rows]
        if not rs:
            return f"{name}: no closed trades"
        lo, hi = boot_ci(rs) if len(rs) >= 10 else (float("nan"), float("nan"))
        ci = f" [CI {lo:+.2f} to {hi:+.2f}]" if lo == lo else " (too few for a CI)"
        return f"{name}: {len(rs)} trades · win {np.mean(np.array(rs) > 0):.0%} · avg {np.mean(rs):+.3f}R · total {sum(rs):+.1f}R{ci}"

    L.append("<b>This week</b>")
    for acc, name in (("futures", "Futures alerts (verified)"), ("futures_research", "Futures below the score bar"),
                      ("swing", "Swing alerts"), ("swing_research", "Swing below the bar")):
        L.append(line(name, [t for t in T if t["mode"] == acc and t["exit_time"] >= wk]))
    L += ["", f"<b>Since the learned score went live ({since})</b>"]
    for acc, name in (("futures", "Futures alerts"), ("futures_research", "Below the bar")):
        L.append(line(name, [t for t in T if t["mode"] == acc and t["exit_time"] >= since]))
    sh = [(n, [t for t in T if t["mode"] == f"shadow_futures_{n}" and t["exit_time"] >= since]) for n in cfg["exits"]["profiles"]]
    if any(x[1] for x in sh):
        L += ["", "<b>Exit plans, same live signals</b>"] + [line(n, rows) for n, rows in sh if rows]
    try:
        from .portfolio_shadow import summary as pf_summary
        pf = pf_summary()
    except Exception:
        pf = {}
    if pf:
        L += ["", "<b>Edge-programme shadow portfolios (untouched forward test, daily)</b>"]
        for n, v in sorted(pf.items()):
            ci = v["ci_daily_mean"]
            cis = f" · daily-mean CI {ci[0]*100:+.2f}% to {ci[1]*100:+.2f}%" if ci and ci[0] == ci[0] else ""
            L.append(f"{e(n)}: {v['days']} days · total {v['total']*100:+.2f}% · Sharpe {v['sharpe']:+.2f} · "
                     f"max DD {v['max_dd']*100:.1f}% · avg {v['avg_positions']:.0f} positions{cis}")
        L.append("<i>None of these passed validation; they are watched, not recommended.</i>")
    try:
        from .shadow_v2 import summary as v2_summary
        v2 = v2_summary()
    except Exception:
        v2 = ""
    if v2:
        L += ["", v2]
    st = store.kv_get("suspension") or {}
    from .lifecycle import alerts_permitted
    if not alerts_permitted("live_signal_engine"):
        L += ["", "⏸ Trade alerts OFF: no strategy has passed independent validation and human approval. "
                  "Paper trading and shadow portfolios continue."]
    else:
        L += ["", "🛑 Alerts SUSPENDED since " + st.get("since", "?") + ": " + e(st.get("reason", "")) if st.get("active")
              else "🟢 Alerts active - approved strategy, live record inside the validated safety limits."]
    # losing trades this week
    sig = {s["id"]: s for s in store.signals()}
    losers = [t for t in T if t["mode"] in ("futures", "swing") and t["exit_time"] >= wk and t["r"] < -0.05]
    if losers:
        L += ["", "<b>Losing alert trades this week</b>"]
        known = {x["pattern"] for x in (V.get("checks", {}).get("loser_patterns") or [])}
        for t in sorted(losers, key=lambda t: t["r"]):
            s = sig.get(t["signal_id"], {})
            feats = set(filter(None, (s.get("features") or "").split(";")))
            flags = [p for p in known if (p.startswith("factor:") and p[7:] in feats) or p == f"setup:{t['setup']}"
                     or (p == "dir:long" and t["direction"] == "long") or p == f"tf:{t['tf']}"]
            L.append(f"❌ {e(t['symbol'])} {t['direction']} {e(t['setup'])} {t['tf']} {t['r']:+.2f}R · "
                     f"worst {float(t['mae_r'] or 0):.1f}R / best {float(t['mfe_r'] or 0):.1f}R"
                     + (f" · known weak pattern: {', '.join(flags)}" if flags else ""))
    # live loser pattern search (all non-shadow live trades with recorded factors)
    rows = []
    for t in T:
        s = sig.get(t["signal_id"])
        if not s or not s.get("features") or t["mode"].startswith("shadow_"):
            continue
        rows.append({"f": {k: 1 for k in s["features"].split(";") if k}, "setup": t["setup"], "dir": t["direction"],
                     "tf": t["tf"], "time": t["signal_bar"], "r": t["r"]})
    pats = loser_patterns(rows, "r")
    L.append("")
    if pats:
        L.append("<b>Live losing-trade patterns (statistically significant)</b>")
        L += [f"• {e(x['pattern'])}: avg {x['avg_with']:+.2f}R when present vs {x['avg_without']:+.2f}R" for x in pats[:5]]
    else:
        L.append(f"Live losing-trade patterns: none significant yet ({len(rows)} live trades with recorded factors; "
                 f"at least 100 needed).")
    L += ["", "<i>No profitability claim until the live record confirms the validated numbers.</i>"]
    return "\n".join(L)
