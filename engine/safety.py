"""Live deterioration detection. Alerts are suspended automatically (paper trading continues) when
the live verified futures record breaks limits that the validation derived from out-of-sample
trades - i.e. results so bad they would happen by chance less than 1% of the time if the strategy
still performed as validated - or when the live 95% interval for expectancy is entirely below zero."""
import json
import time

import numpy as np
import pandas as pd

from .config import STATE_DIR


def live_trades(store, since):
    tt = [t for t in store.trades() if t["mode"] == "futures" and t["exit_reason"] != "cancelled"
          and t["exit_time"] >= since]
    tt.sort(key=lambda t: t["exit_time"])
    return [float(t["r"]) for t in tt]


def evaluate(r, limits, min_ci_trades=20):
    """Returns (breached, reason)."""
    if limits and len(r) >= limits["window"]:
        w = np.array(r[-limits["window"]:])
        eq = np.cumsum(w)
        dd = float((np.maximum.accumulate(np.concatenate([[0], eq]))[1:] - eq).max())
        if w.mean() < limits["mean_p01"]:
            return True, (f"last {limits['window']} trades average {w.mean():+.2f}R, below the validated "
                          f"1%-chance floor of {limits['mean_p01']:+.2f}R")
        if dd > limits["max_dd_p99"]:
            return True, (f"drawdown {dd:.1f}R over the last {limits['window']} trades exceeds the validated "
                          f"1%-chance limit of {limits['max_dd_p99']:.1f}R")
    if len(r) >= min_ci_trades:
        a = np.asarray(r)
        hi = a.mean() + 1.96 * a.std(ddof=1) / np.sqrt(len(a))
        if hi < 0:
            return True, f"95% confidence interval for live expectancy is entirely below zero ({len(a)} trades, upper bound {hi:+.2f}R)"
    return False, ""


def check_safety(cfg, store):
    """Returns (paused, reason, telegram_message_or_None)."""
    sc = cfg.get("safety", {})
    if not sc.get("enabled", True):
        return False, "", None
    try:
        limits = json.loads((STATE_DIR / "research" / "safety.json").read_text())
    except Exception:
        limits = None
    r = live_trades(store, sc.get("since", "2026-12-20"))
    breached, why = evaluate(r, limits)
    state = store.kv_get("suspension") or {}
    if breached and not state.get("active"):
        store.kv_set("suspension", {"active": True, "since": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "reason": why})
        return True, why, ("🛑 TRADE ALERTS SUSPENDED\n" + why + "\nPaper trading continues so recovery can be measured. "
                           "Alerts resume only after a new weekly research run re-validates the score AND the live record "
                           "is back inside the limits.")
    if state.get("active"):
        promoted_after = False
        try:
            rows = (STATE_DIR / "research" / "history.csv").read_text().strip().splitlines()[1:]
            promoted_after = any(l.split(",")[0] > state["since"] and l.strip().endswith("True") for l in rows)
        except Exception:
            pass
        if not breached and promoted_after:
            store.kv_set("suspension", {"active": False, "resumed": time.strftime("%Y-%m-%d %H:%M", time.gmtime())})
            return False, "", "✅ Trade alerts resumed: the score was re-validated and the live record is back inside the limits."
        return True, state.get("reason", "suspended"), None
    return False, "", None
