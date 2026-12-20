"""Shadow portfolios v2: one independent paper portfolio per experimental strategy, with an order-level audit trail.

Completely separate from engine/portfolio_shadow.py (the four v1 daily shadows stay untouched).
Strategies come from strategies/registry.yaml (status forward_testing / validation_failed with shadow: true).
Per run (once a day, from the scan's 1d candles):
  1. signal from COMPLETED daily candles only (signal_ts = last completed close)
  2. available price = the latest traded price when the system acts (in-progress candle close) + its timestamp
  3. orders for every weight change: market -> filled at available price +/- estimated half-spread, taker fee;
     post_only -> pending at the decision price, filled on a later run only if price TRADED THROUGH it by >= 1bp
     before `limit_timeout_days`, else `unfilled` (the missed move is recorded as the counterfactual)
  4. rejections recorded with a reason (no price, not in live data, below min notional)
  5. daily mark-to-market: gross, fees+spread, funding estimate, net, equity, drawdown, strategy version
Nothing here can send a trade alert; alerts need engine.lifecycle.alerts_permitted().
"""
import importlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import STATE_DIR
from . import lifecycle

DIR = Path(STATE_DIR) / "shadow_v2"
ORDERS = DIR / "orders.csv"
DAILY = DIR / "daily.csv"
POS = DIR / "positions.json"
ORDER_COLS = ["strategy_id", "version", "order_id", "signal_ts", "decided_at", "symbol", "side", "order_type",
              "target_weight", "prev_weight", "available_price", "limit_price", "est_cost_bps", "status",
              "fill_price", "fill_ts", "filled_frac", "observed_cost_bps", "reject_reason", "counterfactual_ret"]
DAILY_COLS = ["date", "strategy_id", "version", "gross", "fees_spread", "funding", "net", "equity", "drawdown",
              "n_positions", "gross_exposure", "orders", "filled", "unfilled", "rejected", "data_note"]
FEE_TAKER, FEE_MAKER = 0.0005, 0.0002
FUNDING_EST = 0.0003          # per day per unit |w|: live funding history is not fetched, so this is an ESTIMATE
MIN_WEIGHT = 0.002            # below this a weight change is not worth an order (recorded as rejected)


def half_spread(symbol, liq):
    """Measured half-spread (docs/edge/v2/spreads.csv, sampled Binance bookTicker) if available, else tiers."""
    p = Path(__file__).resolve().parents[1] / "docs" / "edge" / "v2" / "spread_table.json"
    if p.exists():
        try:
            t = json.loads(p.read_text())
            if symbol in t:
                return float(t[symbol])
        except Exception:
            pass
    if not np.isfinite(liq):
        return 0.003
    return 0.0002 if liq >= 1e9 else 0.0004 if liq >= 2e8 else 0.0008 if liq >= 5e7 else 0.0015 if liq >= 1e7 else 0.003


def build_panel(daily, now_utc=None):
    """daily: {SYMBOLUSDT: df[open,high,low,close,volume]} from the scan (last row may be in progress)."""
    now_utc = pd.Timestamp(now_utc or pd.Timestamp.now("UTC")).tz_localize(None) if (now_utc is None or pd.Timestamp(now_utc).tzinfo) else pd.Timestamp(now_utc)
    today = now_utc.normalize()
    cols = {k: {} for k in ("open", "high", "low", "close", "volume")}
    last_px = {}
    for s, df in daily.items():
        df = df.copy()
        df.index = pd.to_datetime(df.index).tz_localize(None) if getattr(df.index, "tz", None) else pd.to_datetime(df.index)
        if len(df) and df.index[-1] >= today:
            last_px[s] = float(df["close"].iloc[-1])                       # latest trade, in-progress candle
        done = df[df.index < today]
        if len(done) < 30:
            continue
        last_px.setdefault(s, float(done["close"].iloc[-1]))
        for k in cols:
            cols[k][s] = done[k]
    if not cols["close"]:
        return None, {}
    P = {k: pd.DataFrame(v).sort_index() for k, v in cols.items()}
    idx = pd.date_range(P["close"].index.min(), today - pd.Timedelta(days=1), freq="1D")
    P = {k: v.reindex(idx) for k, v in P.items()}
    qv = P["close"] * P["volume"]                                              # quote-volume proxy
    D = {"open": P["open"], "close": P["close"], "quote_volume": qv}
    D["liq"] = qv.rolling(30, min_periods=20).median()
    ok = D["close"].notna()
    cnt = ok.cumsum()
    D["hist"] = cnt - cnt.where(~ok).ffill().fillna(0)
    D["vol"] = np.log(D["close"]).diff().rolling(30, min_periods=20).std()
    return D, last_px


def _load_pos():
    if POS.exists():
        try:
            return json.loads(POS.read_text())
        except Exception:
            pass
    return {}


def _append(path, cols, rows):
    if not rows:
        return
    DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).reindex(columns=cols)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def _strategy_fn(spec):
    mod, fn = spec["builder"].split(":")
    return getattr(importlib.import_module(mod), fn)


def active_strategies(reg=None):
    reg = reg or lifecycle.load()
    return [s for s in reg.get("strategies", [])
            if s.get("shadow") and s.get("status") in ("forward_testing", "validation_failed", "dev_passed", "approved")]


def update(daily, now_utc=None, reg=None):
    """Run once per UTC day. Returns the daily rows written."""
    now = pd.Timestamp(now_utc) if now_utc is not None else pd.Timestamp.now("UTC")
    now = now.tz_localize(None) if now.tzinfo else now
    D, last_px = build_panel(daily, now)
    if D is None:
        return []
    signal_day = D["close"].index[-1]
    book = _load_pos()
    orders_out, daily_out = [], []
    for spec in active_strategies(reg):
        sid, ver = spec["id"], spec.get("version", 1)
        start = pd.Timestamp(spec.get("forward_start", "2026-12-21"))
        st = book.setdefault(sid, {"version": ver, "weights": {}, "prices": {}, "equity": 0.0, "peak": 0.0,
                                   "last_date": None, "pending": []})
        day = now.strftime("%Y-%m-%d")
        if st.get("last_date") == day or now.normalize() < start:
            continue
        if st.get("version") != ver:                       # a new version starts a fresh, separate record
            st.update({"version": ver, "weights": {}, "prices": {}, "equity": 0.0, "peak": 0.0, "pending": []})
        note = []
        # ---- mark to market existing positions (price at last run -> price now)
        gross = fund = 0.0
        for s, w in st["weights"].items():
            p0, p1 = st["prices"].get(s), last_px.get(s)
            if p0 and p1:
                gross += w * (p1 / p0 - 1)
                st["prices"][s] = p1
            else:
                note.append(f"no price {s}")
            fund += abs(w) * FUNDING_EST * (1 if w > 0 else 0.5)        # shorts usually receive; estimate
        # ---- resolve pending post-only orders: filled only on trade-through by >= 1bp
        fees = 0.0
        filled = unfilled = rejected = 0
        still = []
        for o in st.get("pending", []):
            df = daily.get(o["symbol"])
            hit = False
            if df is not None and len(df):
                d2 = df[pd.to_datetime(df.index).tz_localize(None) > pd.Timestamp(o["decided_at"]).normalize()] if getattr(df.index, "tz", None) else df[pd.to_datetime(df.index) > pd.Timestamp(o["decided_at"]).normalize()]
                lim = o["limit_price"]
                if o["side"] == "buy":
                    hit = bool(len(d2) and d2["low"].min() < lim * (1 - 1e-4))
                else:
                    hit = bool(len(d2) and d2["high"].max() > lim * (1 + 1e-4))
            age = (now - pd.Timestamp(o["decided_at"])).days
            if hit:
                w_new, w_old = o["target_weight"], st["weights"].get(o["symbol"], 0.0)
                dw = abs(w_new - w_old)
                fees += dw * FEE_MAKER
                st["weights"][o["symbol"]] = w_new
                st["prices"][o["symbol"]] = o["limit_price"]
                # mark from the limit price to now
                p1 = last_px.get(o["symbol"])
                if p1:
                    gross += (w_new - w_old) * (p1 / o["limit_price"] - 1)
                    st["prices"][o["symbol"]] = p1
                orders_out.append({**o, "status": "filled", "fill_price": o["limit_price"], "fill_ts": str(now),
                                   "filled_frac": 1.0, "observed_cost_bps": FEE_MAKER * 1e4})
                filled += 1
            elif age >= spec.get("limit_timeout_days", 2):
                p1 = last_px.get(o["symbol"])
                cf = (p1 / o["limit_price"] - 1) * (1 if o["side"] == "buy" else -1) if p1 else None
                orders_out.append({**o, "status": "unfilled", "filled_frac": 0.0, "counterfactual_ret": cf})
                unfilled += 1
            else:
                still.append(o)
        st["pending"] = still
        # ---- new targets from completed candles
        try:
            W = _strategy_fn(spec)(D, spec.get("params", {}))
            target = W.loc[signal_day].fillna(0.0)
            target = target[target.abs() > 0].to_dict()
        except Exception as e:
            target, note = dict(st["weights"]), note + [f"signal error {type(e).__name__}: {e}"]
        for s in sorted(set(target) | set(st["weights"])):
            w_new, w_old = float(target.get(s, 0.0)), float(st["weights"].get(s, 0.0))
            if abs(w_new - w_old) < 1e-9:
                continue
            side = "buy" if w_new > w_old else "sell"
            oid = f"{sid}-{day}-{s}"
            px = last_px.get(s)
            liq = float(D["liq"][s].iloc[-1]) if s in D["liq"] else float("nan")
            hs = half_spread(s, liq)
            base = {"strategy_id": sid, "version": ver, "order_id": oid, "signal_ts": str(signal_day + pd.Timedelta(days=1)),
                    "decided_at": str(now), "symbol": s, "side": side, "order_type": spec.get("order_type", "market"),
                    "target_weight": round(w_new, 6), "prev_weight": round(w_old, 6), "available_price": px}
            if px is None:
                orders_out.append({**base, "status": "rejected", "reject_reason": "no live price"})
                rejected += 1
                continue
            if abs(w_new - w_old) < MIN_WEIGHT and w_new != 0:
                orders_out.append({**base, "status": "rejected", "reject_reason": "change below minimum size"})
                rejected += 1
                continue
            if spec.get("order_type", "market") == "post_only":
                lim = px * (1 - hs) if side == "buy" else px * (1 + hs)   # rest at our side of the spread
                o = {**base, "limit_price": lim, "est_cost_bps": FEE_MAKER * 1e4, "status": "pending"}
                st["pending"].append(o)
                orders_out.append(o)
                continue
            cost = abs(w_new - w_old) * (FEE_TAKER + hs)
            fees += cost
            fill = px * (1 + hs) if side == "buy" else px * (1 - hs)
            orders_out.append({**base, "est_cost_bps": (FEE_TAKER + hs) * 1e4, "status": "filled", "fill_price": fill,
                               "fill_ts": str(now), "filled_frac": 1.0, "observed_cost_bps": (FEE_TAKER + hs) * 1e4})
            filled += 1
            if w_new == 0:
                st["weights"].pop(s, None)
                st["prices"].pop(s, None)
            else:
                st["weights"][s] = w_new
                st["prices"][s] = px
        net = gross - fees - fund
        st["equity"] = st.get("equity", 0.0) + net
        st["peak"] = max(st.get("peak", 0.0), st["equity"])
        st["last_date"] = day
        daily_out.append({"date": day, "strategy_id": sid, "version": ver, "gross": gross, "fees_spread": fees,
                          "funding": fund, "net": net, "equity": st["equity"], "drawdown": st["equity"] - st["peak"],
                          "n_positions": len(st["weights"]), "gross_exposure": sum(abs(v) for v in st["weights"].values()),
                          "orders": filled + unfilled + rejected + sum(1 for o in st["pending"] if o["decided_at"] == str(now)),
                          "filled": filled, "unfilled": unfilled, "rejected": rejected,
                          "data_note": "; ".join(note)[:300] + ("; funding=estimate" if fund else "")})
    _append(ORDERS, ORDER_COLS, orders_out)
    _append(DAILY, DAILY_COLS, daily_out)
    DIR.mkdir(parents=True, exist_ok=True)
    POS.write_text(json.dumps(book, indent=1, default=str))
    return daily_out


def monitor(reg=None, max_dd_mult=2.0):
    """Suspend (never promote) a strategy whose forward drawdown exceeds max_dd_mult x its validation drawdown."""
    reg = reg or lifecycle.load()
    if not DAILY.exists():
        return []
    d = pd.read_csv(DAILY)
    out = []
    for s in reg.get("strategies", []):
        if s.get("status") not in ("forward_testing", "approved"):
            continue
        x = d[d["strategy_id"] == s["id"]]
        lim = s.get("expected", {}).get("val_mdd")
        if len(x) and lim and x["drawdown"].min() < max_dd_mult * float(lim):
            lifecycle.suspend(reg, s["id"], f"forward drawdown {x['drawdown'].min():.3f} beyond {max_dd_mult}x validation ({lim})")
            out.append(s["id"])
    if out:
        lifecycle.save(reg)
    return out


def summary():
    if not DAILY.exists():
        return ""
    d = pd.read_csv(DAILY)
    if not len(d):
        return ""
    lines = ["<b>Experimental shadow portfolios (paper only, alerts off)</b>"]
    for sid, x in d.groupby("strategy_id"):
        sh = x["net"].mean() / x["net"].std() * math.sqrt(365) if len(x) > 10 and x["net"].std() > 0 else float("nan")
        lines.append(f"{sid}: {len(x)}d, net {x['net'].sum():+.2%}, max DD {x['drawdown'].min():.2%}"
                     + (f", Sharpe {sh:+.2f}" if np.isfinite(sh) else ""))
    return "\n".join(lines)
