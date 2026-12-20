"""Paper trading: every signal becomes a virtual trade so real accuracy can be measured.

Honesty rules
  * the fill is the OPEN of the first candle that started AFTER the signal was detected
    (a late run cannot back-date its entry)
  * same exit rules and costs as the backtest (50% at TP1 + break-even, stop first if both
    are touched in one candle, time exit, fees, slippage, funding)
  * closed trades are appended to state/trades.csv and never edited or deleted
  * four separate accounts: swing / futures (backtest-verified signals) and
    swing_research / futures_research (signals without enough history) - never mixed
"""
import time

import pandas as pd

from .backtest import get_profile, simulate
from .config import TF_HOURS
from .signals import Signal, _f

ACCOUNTS = ("swing", "futures", "swing_research", "futures_research")


def shadow_account(mode, profile):
    return f"shadow_{mode}_{profile}"


def mode_of(account):
    if account.startswith("shadow_"):
        return account.split("_")[1]
    if account.startswith("candidate_"):
        return account.split("_", 1)[1]
    return account.replace("_research", "")


def fill_timeframe(tf):
    return "1h" if TF_HOURS.get(tf, 4) >= 12 else "15m"


def account_for(mode, verified):
    return mode if verified else f"{mode}_research"


# Standard rejection codes, recorded with every signal in signals.csv (paper_status column) so each
# signal can be traced from detection to its final outcome.
REJECT_CODES = {
    "already holding this coin": "DUP_COIN",
    "paused after": "LOSS_STREAK_PAUSE",
    "max open positions": "MAX_POSITIONS",
    "daily loss limit": "DAILY_LOSS_LIMIT",
    "max drawdown": "MAX_DRAWDOWN",
    "max total open risk": "MAX_OPEN_RISK",
}


def reject_code(reason):
    for k, v in REJECT_CODES.items():
        if reason.startswith(k):
            return v
    return "OTHER" if reason else ""


class PaperBook:
    def __init__(self, cfg, store):
        self.cfg = cfg
        self.p = cfg["paper"]
        self.store = store
        shadows = [shadow_account(m, pr) for m in ("swing", "futures") for pr in cfg.get("exits", {}).get("profiles", {})]
        extra = [cfg["candidate"]["account"]] if cfg.get("candidate", {}).get("enabled") else []
        self.book = store.load_paper({a: float(self.p["start_equity"]) for a in list(ACCOUNTS) + shadows + extra})

    # ------------------------------------------------------------------ limits
    def _roll_day(self, acct):
        today = time.strftime("%Y-%m-%d", time.gmtime())
        if acct["day"] != today:
            acct["day"], acct["day_start"] = today, acct["equity"]

    def can_open(self, account, symbol):
        acct = self.book["accounts"][account]
        self._roll_day(acct)
        pos = [p for p in self.book["positions"] if p["account"] == account]
        if any(p["symbol"] == symbol for p in pos):
            return False, "already holding this coin in this account"
        if account.startswith("shadow_"):
            return True, ""            # shadow accounts measure every signal; only one position per coin
        if time.time() < acct.get("paused_until", 0):
            return False, f"paused after {self.p['consecutive_loss_pause']} losses in a row"
        if len(pos) >= self.p["max_open_positions"]:
            return False, "max open positions reached"
        eq = acct["equity"]
        if (acct["day_start"] - eq) / acct["day_start"] >= self.p["max_daily_loss_pct"] / 100:
            return False, "daily loss limit reached"
        if (acct["peak"] - eq) / acct["peak"] >= self.p["max_drawdown_pct"] / 100:
            return False, "max drawdown reached - account frozen for review"
        open_risk = sum(p["risk_usd"] for p in pos)
        if (open_risk + eq * self.p["risk_per_trade_pct"] / 100) / eq > self.p["max_open_risk_pct"] / 100 * 1.02:
            return False, "max total open risk reached"
        return True, ""

    # ------------------------------------------------------------------ open
    def open(self, account, sig, meta, profile=None):
        acct = self.book["accounts"][account]
        pid = self.book["next_id"]
        self.book["next_id"] += 1
        pos = {
            "id": pid, "account": account, "status": "pending", "tp1_notified": False,
            "risk_usd": round(acct["equity"] * self.p["risk_per_trade_pct"] / 100, 2),
            "signal_bar": str(sig.time), "detected_utc": meta["detected_utc"],
            "setup": sig.setup, "direction": sig.direction, "price": sig.price,
            "stop": sig.stop, "tp1": sig.tp1, "tp2": sig.tp2, "score": sig.score,
            "profile": profile or get_profile(self.cfg)["name"], **meta,
        }
        self.book["positions"].append(pos)
        return pos

    # ------------------------------------------------------------------ update
    def update(self, get_df):
        """Advance every position with the latest closed candles. Returns event messages."""
        events, keep = [], []
        for p in self.book["positions"]:
            # fills and exits are tracked on a FINER timeframe than the signal, so the entry is the
            # first 15m (or 1h) open after detection - minutes, not hours, after the signal
            ftf = fill_timeframe(p["tf"])
            try:
                df = get_df(p["data_symbol"], ftf, p["source"])
            except Exception as e:
                print(f"[paper] {p['symbol']}: {e}")
                df = None
            if df is None or df.empty:
                keep.append(p)
                continue
            after = df.index[df.index >= pd.Timestamp(p["detected_utc"])]
            if len(after) == 0:
                keep.append(p)          # next candle has not closed yet
                continue
            eidx = df.index.get_loc(after[0])
            sig = Signal(idx=eidx - 1, time=pd.Timestamp(p["signal_bar"]), setup=p["setup"], direction=p["direction"],
                         price=p["price"], stop=p["stop"], tp1=p["tp1"], tp2=p["tp2"], tp2_note="", atr=0, score=p["score"])
            mode = mode_of(p["account"])
            max_hold = int(self.cfg["risk"]["max_hold_bars"][mode] * TF_HOURS[p["tf"]] / TF_HOURS[ftf])
            t = simulate(sig, df, self.cfg, mode, ftf, entry_idx=eidx, max_hold=max_hold,
                         profile=get_profile(self.cfg, p.get("profile", "current")))
            if t is None:
                keep.append(p)
                continue
            if t.cancelled:
                self._close(p, t, df, cancelled=True)
                events.append(self._msg(p, f"⚪ Paper #{p['id']} CANCELLED {p['symbol']} {p['direction']} - {t.cancelled}"))
                continue
            if p["status"] == "pending":
                p["status"], p["entry"], p["entry_time"] = "open", float(t.entry), str(df.index[t.entry_idx])
                events.append(self._msg(p, f"▶️ Paper #{p['id']} FILLED {p['symbol']} {p['direction'].upper()} "
                                           f"at {_f(t.entry)} ({p['tf']} {mode})"))
            if t.tp1_hit and not p["tp1_notified"]:
                p["tp1_notified"] = True
                events.append(self._msg(p, f"🎯 Paper #{p['id']} {p['symbol']} hit TP1 {_f(p['tp1'])} - half closed, stop moved to entry"))
            if t.closed:
                pnl, eq = self._close(p, t, df)
                rr = pnl / p["risk_usd"] if p["risk_usd"] else 0.0
                icon = "✅" if rr > 0.05 else ("➖" if abs(rr) <= 0.05 else "❌")
                events.append(self._msg(p, f"{icon} Paper #{p['id']} CLOSED {p['symbol']} {p['direction'].upper()} "
                                           f"[{p['setup']} · {p['tf']} · {p['account']}] - {t.exit_reason.upper()} "
                                           f"{rr:+.2f}R (${pnl:+,.2f}) · equity ${eq:,.2f}"))
            else:
                keep.append(p)
        self.book["positions"] = keep
        return events

    def _msg(self, p, text):
        return (p["account"], text)

    def account_stats(self, prefix):
        return {a: v for a, v in self.book["accounts"].items() if a.startswith(prefix)}

    def _close(self, p, t, df, cancelled=False):
        acct = self.book["accounts"][p["account"]]
        # simulate() already measures R against the PLANNED risk (size fixed when the alert went out)
        k = 1.0
        r_plan = 0.0 if cancelled else t.r
        pnl = r_plan * p["risk_usd"]
        if not cancelled:
            acct["equity"] = round(acct["equity"] + pnl, 2)
            acct["peak"] = max(acct["peak"], acct["equity"])
            if r_plan < 0:
                acct["consec_losses"] = acct.get("consec_losses", 0) + 1
                if acct["consec_losses"] >= self.p["consecutive_loss_pause"]:
                    acct["paused_until"] = time.time() + self.p["pause_hours"] * 3600
                    acct["consec_losses"] = 0
            elif r_plan > 0:
                acct["consec_losses"] = 0
        self.store.add_trade({
            "id": p["id"], "signal_id": p.get("signal_id", ""), "symbol": p["symbol"], "tf": p["tf"],
            "mode": p["account"], "setup": p["setup"], "direction": p["direction"], "verified": p.get("verified", 0),
            "signal_bar": p["signal_bar"], "entry_time": "" if cancelled else str(df.index[t.entry_idx]),
            "entry": "" if cancelled else round(float(t.entry), 10), "stop": p["stop"], "tp1": p["tp1"], "tp2": p["tp2"],
            "exit_time": str(df.index[min(t.exit_idx, len(df) - 1)]),
            "exit_reason": "cancelled" if cancelled else t.exit_reason,
            "r": round(r_plan, 4), "pnl_usd": round(pnl, 2), "risk_usd": p["risk_usd"],
            "equity_after": acct["equity"], "bars": t.bars, "mfe_r": round(t.mfe_r * k, 3), "mae_r": round(t.mae_r * k, 3),
            "profile": p.get("profile", ""),
        })
        return pnl, acct["equity"]

    def save(self):
        self.store.save_paper(self.book)
