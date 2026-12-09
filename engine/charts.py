"""Signal chart built to be read at a glance on a phone:
candles, the key level that triggered the trade, nearest buy/sell zones, a TradingView-style
risk/reward box, price tags for entry/stop/targets, and earlier occurrences of the same setup."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from .config import CHART_DIR

BG, GRID, AXIS, TXT, MUTED = "#0f1115", "#1b1f26", "#2a2e35", "#e8eaed", "#9aa0a6"
UP, DOWN, AMBER, BLUE = "#26a69a", "#ef5350", "#f6c343", "#5c9dff"

LEVEL_LABEL = {
    "breakout": "Broken resistance", "breakdown": "Broken support",
    "breakout_retest": "Retested level", "breakdown_retest": "Retested level",
    "support_bounce": "Support held", "resistance_reject": "Resistance held",
    "bull_sweep": "Swept low (stop-hunt)", "bear_sweep": "Swept high (stop-hunt)",
}
SHORT_NAME = {
    "breakout": "BREAKOUT", "breakdown": "BREAKDOWN", "breakout_retest": "RETEST HOLD",
    "breakdown_retest": "RETEST REJECT", "support_bounce": "SUPPORT BOUNCE",
    "resistance_reject": "REJECTION", "bull_sweep": "LIQUIDITY SWEEP", "bear_sweep": "LIQUIDITY SWEEP",
}


def _spread(ys, gap):
    """Push price tags apart so none overlap (keeps order)."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def plot_signal(df, title, path_name, supports, resistances, sig=None, past=None, bars=110, subtitle=None):
    d = df.iloc[-bars:]
    n = len(d)
    x = np.arange(n)
    off = len(df) - n
    fig = plt.figure(figsize=(12, 7.4), facecolor=BG)
    ax = fig.add_axes([0.075, 0.27, 0.745, 0.61])
    axv = fig.add_axes([0.075, 0.115, 0.745, 0.13], sharex=ax)
    for a_ in (ax, axv):
        a_.set_facecolor(BG)
        a_.tick_params(colors=MUTED, labelsize=9)
        for s in a_.spines.values():
            s.set_color(AXIS)
        a_.grid(color=GRID, lw=0.7)
        a_.yaxis.tick_left()
    plt.setp(ax.get_xticklabels(), visible=False)

    # y range first, so everything else can be placed against it
    lo, hi = d["low"].min(), d["high"].max()
    if sig is not None:
        lo, hi = min(lo, sig.stop, sig.tp2), max(hi, sig.stop, sig.tp2)
    pad = (hi - lo) * 0.06
    lo, hi = lo - pad, hi + pad
    yr = hi - lo

    # zones: nearest two of each side, labelled inside the chart
    for zs, col, word in ((supports[:2], UP, "SUPPORT / BUY ZONE"), (resistances[:2], DOWN, "RESISTANCE / SELL ZONE")):
        for z in zs:
            if z.high < lo or z.low > hi:
                continue
            ax.axhspan(z.low, z.high, color=col, alpha=min(0.10 + 0.04 * z.touches, 0.32), lw=0)
            ax.text(1, z.mid, f" {word} · {z.touches}x tested ", color=col, fontsize=8.5, va="center",
                    fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec=col, lw=0.8, alpha=0.9))

    # candles
    upc = d["close"].values >= d["open"].values
    for xi, (o, h, l, c), u in zip(x, d[["open", "high", "low", "close"]].values, upc):
        col = UP if u else DOWN
        ax.plot([xi, xi], [l, h], color=col, lw=1)
        ax.add_patch(Rectangle((xi - 0.32, min(o, c)), 0.64, max(abs(c - o), yr * 0.0008), color=col, lw=0))
    axv.bar(x, d["volume"], color=np.where(upc, UP + "66", DOWN + "66"), width=0.75)
    axv.set_yticks([])
    axv.text(0.005, 0.85, "volume", transform=axv.transAxes, color=MUTED, fontsize=8)
    for col, name, clr in (("ema50", "EMA 50", AMBER), ("ema200", "EMA 200", "#b388ff")):
        if col in d:
            ax.plot(x, d[col], color=clr, lw=1.1, alpha=0.8, label=name)

    # earlier occurrences of the same setup on this coin
    if past:
        for p in past:
            px = p.signal_idx - off
            if 0 <= px < n - 1:
                y = d["low"].iloc[px] - yr * 0.02 if p.direction == "long" else d["high"].iloc[px] + yr * 0.02
                ax.scatter(px, y, marker="^" if p.direction == "long" else "v", s=55, zorder=5,
                           color=UP if p.r > 0 else DOWN, edgecolor="white", linewidth=0.4)

    right = n + 7
    if sig is not None:
        sx = sig.idx - off
        long = sig.direction == "long"
        # key level that triggered the trade
        if sig.level is not None:
            ax.plot([max(0, sx - 45), sx + 2], [sig.level, sig.level], color=AMBER, lw=1.4, ls=(0, (5, 3)))
            ax.text(max(0, sx - 45), sig.level, f" {LEVEL_LABEL.get(sig.setup, 'Key level')} {sig.level:.6g} ",
                    color=BG, fontsize=8.5, fontweight="bold", va="bottom" if long else "top",
                    bbox=dict(boxstyle="round,pad=0.25", fc=AMBER, ec="none"))
        # risk / reward box (TradingView-style)
        ax.add_patch(Rectangle((sx + 0.5, min(sig.price, sig.tp2)), right - sx - 0.5, abs(sig.tp2 - sig.price),
                               color=UP, alpha=0.16, lw=0))
        ax.add_patch(Rectangle((sx + 0.5, min(sig.price, sig.stop)), right - sx - 0.5, abs(sig.stop - sig.price),
                               color=DOWN, alpha=0.18, lw=0))
        for lvl, clr, ls in ((sig.price, TXT, "-"), (sig.stop, DOWN, "-"), (sig.tp1, UP, ":"), (sig.tp2, UP, "-")):
            ax.plot([sx + 0.5, right], [lvl, lvl], color=clr, lw=1.2, ls=ls)
        # signal candle callout
        cy = d["low"].iloc[sx] if long else d["high"].iloc[sx]
        ty = cy - yr * 0.14 if long else cy + yr * 0.14
        ty = min(max(ty, lo + yr * 0.04), hi - yr * 0.04)
        ax.annotate(SHORT_NAME.get(sig.setup, "SIGNAL"), xy=(sx, cy), xytext=(sx - 12, ty), color=TXT, fontsize=10,
                    fontweight="bold", ha="center",
                    bbox=dict(boxstyle="round,pad=0.35", fc=UP if long else DOWN, ec="none"),
                    arrowprops=dict(arrowstyle="-|>", color=TXT, lw=1.3))
        # price tags on the right edge, pushed apart so they never overlap
        def pct(v):
            return (v / sig.price - 1) * 100
        risk = abs(sig.price - sig.stop)
        tags = [(sig.tp2, f"TP2  {sig.tp2:.6g}  {pct(sig.tp2):+.1f}%  ({abs(sig.tp2 - sig.price) / risk:.1f}R)", UP),
                (sig.tp1, f"TP1  {sig.tp1:.6g}  {pct(sig.tp1):+.1f}%", UP),
                (sig.price, f"ENTRY  {sig.price:.6g}", "#455a64"),
                (sig.stop, f"STOP  {sig.stop:.6g}  {pct(sig.stop):+.1f}%", DOWN)]
        ys = _spread([t[0] for t in tags], yr * 0.055)
        for (lvl, label, clr), y in zip(tags, ys):
            ax.annotate(label, xy=(right, lvl), xytext=(right + 1.2, y), color="white", fontsize=9, fontweight="bold",
                        va="center", annotation_clip=False,
                        bbox=dict(boxstyle="round,pad=0.3", fc=clr, ec="none"),
                        arrowprops=dict(arrowstyle="-", color=clr, lw=0.8))

    ax.set_ylim(lo, hi)
    ax.set_xlim(-1, right + 0.5)
    step = max(1, n // 7)
    axv.set_xticks(x[::step])
    axv.set_xticklabels([t.strftime("%d %b\n%H:%M") for t in d.index[::step]], color=MUTED, fontsize=8)
    fig.text(0.82, 0.915, "━ EMA 200", color="#b388ff", fontsize=9.5, ha="right", va="center")
    fig.text(0.745, 0.915, "━ EMA 50", color=AMBER, fontsize=9.5, ha="right", va="center")
    fig.text(0.04, 0.955, title, color=TXT, fontsize=15, fontweight="bold", va="center")
    if subtitle:
        fig.text(0.04, 0.915, subtitle, color=MUTED, fontsize=10.5, va="center")
    legend_bits = "▲▼ earlier signals of this setup: green = win, red = loss" if past else ""
    fig.text(0.075, 0.015, legend_bits, color=MUTED, fontsize=8.5)
    fig.text(0.82, 0.015, "crypto-ai · paper-traded · not financial advice", color=MUTED, fontsize=8, ha="right")
    path = CHART_DIR / f"{path_name}.png"
    fig.savefig(path, dpi=130, facecolor=BG)
    plt.close(fig)
    return path
