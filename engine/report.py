"""Daily paper-trading accuracy report (text + equity chart) for Telegram."""
import time
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CHART_DIR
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
    lines = [f"📊 DAILY PAPER-TRADING REPORT · {time.strftime('%d %b %Y', time.gmtime())}", ""]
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
