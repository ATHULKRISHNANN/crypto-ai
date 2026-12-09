"""Signal chart: candles, buy/sell zones, EMAs, entry/stop/targets, and past occurrences of the same setup."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from .config import CHART_DIR


def plot_signal(df, title, path_name, supports, resistances, sig=None, past=None, bars=160):
    d = df.iloc[-bars:]
    x = np.arange(len(d))
    off = len(df) - len(d)
    fig, (ax, axv) = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True,
                                  gridspec_kw={"height_ratios": [4, 1]}, facecolor="#0f1115")
    for a_ in (ax, axv):
        a_.set_facecolor("#0f1115")
        a_.tick_params(colors="#9aa0a6", labelsize=8)
        for s in a_.spines.values():
            s.set_color("#2a2e35")
        a_.grid(color="#1c2027", lw=0.6)

    up = d["close"] >= d["open"]
    w = 0.6
    for xi, (o, h, l, c), u in zip(x, d[["open", "high", "low", "close"]].values, up):
        col = "#26a69a" if u else "#ef5350"
        ax.plot([xi, xi], [l, h], color=col, lw=0.8)
        ax.add_patch(Rectangle((xi - w / 2, min(o, c)), w, max(abs(c - o), 1e-12), color=col))
    axv.bar(x, d["volume"], color=np.where(up, "#26a69a55", "#ef535055"), width=0.8)
    for col, name, clr in (("ema50", "EMA50", "#f6c343"), ("ema200", "EMA200", "#7e57c2")):
        if col in d:
            ax.plot(x, d[col], color=clr, lw=1, label=name)

    lo = min(d["low"].min(), sig.stop if sig else np.inf)
    hi = max(d["high"].max(), max(sig.tp2, sig.stop) if sig else -np.inf)
    pad = (hi - lo) * 0.05
    lo, hi = lo - pad, hi + pad
    for z in supports:
        if z.high < lo or z.low > hi:
            continue
        ax.axhspan(z.low, z.high, color="#26a69a", alpha=min(0.12 + 0.05 * z.touches, 0.4))
        ax.text(len(d) * 0.35, z.mid, f"BUY zone ({z.touches}x)", color="#26a69a", fontsize=7, va="center", alpha=0.9)
    for z in resistances:
        if z.high < lo or z.low > hi:
            continue
        ax.axhspan(z.low, z.high, color="#ef5350", alpha=min(0.12 + 0.05 * z.touches, 0.4))
        ax.text(len(d) * 0.35, z.mid, f"SELL zone ({z.touches}x)", color="#ef5350", fontsize=7, va="center", alpha=0.9)

    if past:
        for p in past:
            px = p.signal_idx - off
            if 0 <= px < len(d):
                ax.scatter(px, d["low"].iloc[px] if p.direction == "long" else d["high"].iloc[px],
                           marker="^" if p.direction == "long" else "v",
                           color="#26a69a" if p.r > 0 else "#ef5350", s=40, alpha=0.7, zorder=5)

    if sig is not None:
        sx = sig.idx - off
        clr = "#26a69a" if sig.direction == "long" else "#ef5350"
        ax.scatter(sx, sig.price, marker="*", s=260, color="white", edgecolor=clr, zorder=6)
        for lvl, lab, lc in ((sig.price, "Entry", "#ffffff"), (sig.stop, "Stop", "#ef5350"),
                             (sig.tp1, "TP1", "#26a69a"), (sig.tp2, "TP2", "#26a69a")):
            ax.axhline(lvl, color=lc, lw=0.9, ls="--", alpha=0.8)
            ax.text(len(d) + 0.5, lvl, f" {lab} {lvl:.6g}", color=lc, fontsize=8, va="center")

    ax.set_ylim(lo, hi)
    ax.set_xlim(-1, len(d) + 8)
    step = max(1, len(d) // 8)
    axv.set_xticks(x[::step])
    axv.set_xticklabels([t.strftime("%d %b %H:%M") for t in d.index[::step]], rotation=0)
    ax.set_title(title, color="white", fontsize=11, loc="left")
    ax.legend(loc="upper left", fontsize=7, facecolor="#0f1115", labelcolor="#9aa0a6", edgecolor="#2a2e35")
    if past:
        ax.text(0.99, 0.02, "▲▼ = earlier signals of this setup (green win / red loss)", transform=ax.transAxes,
                ha="right", color="#9aa0a6", fontsize=7)
    fig.tight_layout()
    path = CHART_DIR / f"{path_name}.png"
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path
