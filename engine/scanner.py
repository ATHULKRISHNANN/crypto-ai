"""Orchestration: scan the universe, gate every live signal on its own backtest, add news
context, paper-trade it, alert verified signals to Telegram, and keep the permanent record."""
import copy
import html
import math
import time

import pandas as pd

from .alerts import Alerter
import json

from .backtest import backtest_setups, get_profile, passes_gate, targets
from .charts import plot_signal
from .indicators import add_indicators, btc_regime
from .news import fetch_news, news_adjust, news_for
from .paper import PaperBook, account_for, reject_code, shadow_account
from .signals import _f, detect_signals, gate_enabled, invalidation, plain_story, score_from
from .config import STATE_DIR
from .storage import Store
from .zones import current_zones


def analyze(df_raw, cfg, btc_reg=None, is_btc=False):
    df = add_indicators(df_raw, cfg["analysis"])
    sigs = detect_signals(df, cfg, btc_reg, is_btc)
    return df, sigs


def trade_plan(sig, mode, cfg, mult=1, equity=None):
    r, p = cfg["risk"], cfg.get("paper", {})
    acct = equity or r["account_size"]
    riskpct = (p.get("risk_per_trade_pct") or r["risk_per_trade_pct"]) / 100
    entry, stop = sig.price * mult, sig.stop * mult
    risk = abs(entry - stop)
    stop_pct = risk / entry
    qty = acct * riskpct / risk
    notional = qty * entry
    plan = {"entry": entry, "stop": stop, "tp1": sig.tp1 * mult, "tp2": sig.tp2 * mult,
            "stop_pct": stop_pct, "qty": qty, "notional": notional, "risk_usd": acct * riskpct}
    if mode == "futures":
        mmr = r["maintenance_margin"]
        lev = max(1, min(r["max_leverage"], math.floor(1 / (2 * stop_pct + mmr))))
        liq = entry * (1 - 1 / lev + mmr) if sig.direction == "long" else entry * (1 + 1 / lev - mmr)
        plan.update(leverage=lev, liq=liq, margin=notional / lev)
    else:
        plan["capped"] = notional > acct
    return plan


def tp1_r(sig):
    return round(abs(sig.tp1 - sig.price) / sig.risk, 2) if sig.risk else "?"


def _e(x):
    return html.escape(str(x), quote=False)


def validation_status(mode):
    """From the latest independent validation: is there a positive out-of-sample edge for this mode?"""
    try:
        V = json.loads((STATE_DIR / "research" / "validation.json").read_text())
        w = V["checks"]["walk_forward"][mode]
        lo = (w.get("ci_day") or w.get("ci") or [None])[0]
        return (lo is not None and lo > 0), w
    except Exception:
        return False, {}


def format_signal(coin, tf, mode, sig, plan, st, verified, gate_msg, news_notes, funding=None,
                  fut_symbol=None, mult=1, paper_line=None, source=None, research_note=None):
    """Returns (caption, details): a short card for the chart photo + the full reasoning (Telegram HTML)."""
    long = sig.direction == "long"
    head = "🟢 <b>LONG</b>" if long else "🔴 <b>SHORT</b>"
    kind = "SWING · spot" if mode == "swing" else "FUTURES · perp"
    pair = f"{coin['symbol']}/{coin.get('quote', 'USDT')}"
    risk = abs(sig.price - sig.stop)

    def row(name, v, show_r=False):
        pct = (v / sig.price - 1) * 100
        rr = f"  {abs(v - sig.price) / risk:.1f}R" if show_r and risk else ""
        return f"{name:<6}{_f(v * mult):>12}  {pct:+5.1f}%{rr}"

    if research_note:
        verdict = "🧪 <b>RESEARCH SIGNAL - not a trade recommendation</b>\n" + _e(research_note)
    elif verified and gate_msg == "learned":
        verdict = "✅ <b>High-quality setup</b> - passes the score tested on held-out history"
    else:
        verdict = "✅ <b>Verified</b> by this coin's backtest" if verified else f"⚠️ <b>Unverified</b> - {_e(gate_msg)}"
    rr2 = abs(sig.tp2 - sig.price) / risk if risk else 0
    lines = [
        f"{head} · <b>{_e(pair)}</b> · {kind} {tf}" + ("  ⭐ preferred" if coin.get("focus") and mode == "futures" else ""),
        f"<b>{_e(sig.name)}</b>",
        f"{verdict}",
        f"Score {sig.score}/100 · Reward:risk 1:{rr2:.1f}",
        "",
        "<pre>" + "\n".join([f"{'Entry':<6}{_f(sig.price * mult):>12}", row("Stop", sig.stop),
                              row("TP1", sig.tp1, True), row("TP2", sig.tp2, True)]) + "</pre>",
    ]
    if mode == "futures":
        lines.append(f"⚖️ Leverage ≤{plan['leverage']}x · risk ${plan['risk_usd']:,.0f}")
    else:
        lines.append(f"⚖️ Spot buy · risk ${plan['risk_usd']:,.0f}")
    lines += ["", f"💡 <i>{_e(plain_story(sig))}</i>"]
    if st.get("n"):
        boxes = "".join("🟩" if c == "W" else "🟥" for c in st["last5"])
        lines += ["", f"📊 Past {_e(coin['symbol'])} {tf} trades of this setup: <b>{st['n']}</b> · "
                      f"win <b>{st['win_rate']:.0%}</b> · avg <b>{st['avg_r']:+.2f}R</b>", f"Last 5: {boxes}"]
    caption = "\n".join(lines)

    pf = "∞" if st.get("profit_factor") == float("inf") else f"{st.get('profit_factor', 0):.2f}"
    d = [f"<b>🧠 Why take this trade</b>"]
    d += [f"✔️ {_e(x)}" for x in sig.reasons]
    against = list(sig.against)
    if not any(x.startswith("Market structure") for x in sig.reasons):
        if (long and sig.trend == "downtrend") or (not long and sig.trend == "uptrend"):
            against.append(f"Recent swings are in a {sig.trend} - this trade goes against them")
    against += [n for n in news_notes if "CONFLICTS" in n or "crowded" in n or "volatility" in n.lower()]
    support_news = [n for n in news_notes if n not in against]
    d += ["", "<b>⚠️ What could go wrong</b>"]
    d += [f"• {_e(x)}" for x in against] or ["• Nothing major flagged - but any setup can fail."]
    d += ["", f"<b>⛔ Invalidation</b>", _e(invalidation(sig)),
          f"Cancelled automatically if price reaches TP1 before the entry fills."]
    d += ["", "<b>📐 Position</b>"]
    if mode == "futures":
        if mult != 1:
            d.append(f"Contract {_e(fut_symbol)} - prices shown x{mult}")
        d.append(f"Size {plan['qty']:.6g} units · notional ${plan['notional']:,.0f} · margin ${plan['margin']:,.0f}")
        d.append(f"Leverage up to {plan['leverage']}x · est. liquidation {_f(plan['liq'])} (well beyond the stop)")
        if funding is not None:
            d.append(f"Funding now {funding:+.4%} per 8h")
    else:
        d.append(f"Buy {plan['qty']:.6g} units (${plan['notional']:,.0f})"
                 + (" - capped by account size" if plan.get("capped") else ""))
    d.append("Plan: take 50% at TP1 and move the stop to entry; rest at TP2.")
    if st.get("n"):
        d += ["", "<b>📊 Backtest detail</b> (fees included)",
              f"Profit factor {pf} · worst-case win rate {st['win_rate_lb']:.0%} · total {st['total_r']:+.1f}R",
              f"Max drawdown {st['max_dd_r']:.1f}R · longest losing run {st['max_losing_streak']} · "
              f"avg hold {st['avg_bars']:.0f} candles"]
    d += ["", "<b>🗺 Zones</b>",
          "Buy areas: " + (_e("; ".join(z.describe(_f) for z in sig.supports[:3])) or "none nearby"),
          "Sell areas: " + (_e("; ".join(z.describe(_f) for z in sig.resistances[:3])) or "none nearby")]
    if support_news:
        d += ["", "<b>📰 News</b>"] + [f"• {_e(n)}" for n in support_news]
    if paper_line:
        d += ["", _e(paper_line)]
    d += ["", f"<i>Candle {sig.time:%d %b %H:%M} UTC" + (f" · data {_e(source)}" if source else "")
          + " · not financial advice</i>"]
    return caption, "\n".join(d)


def chart_subtitle(sig, st, verified):
    bt = (f"Backtest: {st['n']} trades, {st['win_rate']:.0%} win, {st['avg_r']:+.2f}R avg"
          if st.get("n") else "No earlier occurrences")
    return f"{sig.name} · score {sig.score}/100 · {'verified' if verified else 'UNVERIFIED'} · {bt}"


class Scanner:
    def __init__(self, cfg, md=None):
        self.cfg = cfg
        self.md = md
        self.store = Store()
        self.alert = Alerter(cfg)
        self.paper = PaperBook(cfg, self.store)
        self.frames = {}
        self.live_prof = get_profile(cfg)
        try:
            self.learned = json.loads((STATE_DIR / "research" / "score_weights.json").read_text())
        except Exception:
            self.learned = None

    # ------------------------------------------------------------------ helpers
    def _btc_regime(self):
        try:
            sym = f"BTC/{self.md.spot_quote}" if self.md.spot else f"BTC/{self.md.fut_quote}:{self.md.fut_quote}"
            d = self.md.ohlcv(sym, "1d", "spot" if self.md.spot else "futures")
            return btc_regime(d) if len(d) > 200 else None
        except Exception as e:
            print(f"[scan] BTC regime unavailable: {e}")
            return None

    def _get_df(self, dsym, tf, src):
        key = (dsym, tf)
        if key not in self.frames:
            self.frames[key] = self.md.ohlcv(dsym, tf, src)
        return self.frames[key]

    def _alert_news(self, news):
        for n in news:
            if n.impact >= self.cfg["news"]["min_alert_impact"] and self.store.once("news:" + n.key):
                who = ", ".join(n.coins) if n.coins else "whole market"
                self.alert.send(
                    f"📰 NEWS [{n.direction.upper()} · impact {n.impact}/5 · {n.event}]\n{n.title}\n"
                    f"Affects: {who}\nLikely effect: {n.explanation}\n"
                    f"Source: {n.source} · {time.strftime('%d %b %H:%M UTC', time.gmtime(n.published))}\n{n.url}")

    # ------------------------------------------------------------------ main pass
    def scan_once(self, only=None):
        from .universe import load_universe, new_listings
        cfg, st = self.cfg, self.store
        t0 = time.time()
        budget = cfg["scan"].get("max_runtime_min", 40) * 60
        first_run = not st.kv_get("initialized")

        uni, new_top = load_universe(cfg, self.md, st)
        if only:
            uni = [c for c in uni if c["symbol"] in only]
        uni.sort(key=lambda c: c.get("rank") or 9999)
        u = cfg["universe"]
        focus = {x.upper() for x in u.get("futures_focus", [])}
        for pos, c in enumerate(uni, 1):
            c["src"] = c["spot_src"] if c["spot"] else "futures"
            c["quote"] = self.md.quote(c["src"])
            c["focus"] = c["symbol"] in focus
            in_top = pos <= u.get("futures_top_n", 30)
            if u.get("futures_focus_only"):
                in_top = c["focus"]
            c["futures_ok"] = bool(c["futures"]) and in_top
        by_src = {}
        for c in uni:
            by_src[self.md.ex_id(c["src"])] = by_src.get(self.md.ex_id(c["src"]), 0) + 1
        src_text = ", ".join(f"{k} {v}" for k, v in sorted(by_src.items(), key=lambda kv: -kv[1]))
        print(f"[scan] {len(uni)} coins · price data from: {src_text} · futures={self.md.fut_id}")

        sources = "/".join(self.md.ex_id(k) for k in self.md.spot_sources()) + f"/{self.md.fut_id}"
        if first_run or st.kv_get("sources") != sources:
            self.alert.send(f"✅ crypto-ai scanner {'online' if first_run else 'switched data source'}\n"
                            f"Price data: {src_text} coins · Futures data: {self.md.fut_id or 'none'}\n"
                            f"Swing / long-term: {len(uni)} of the top {u['top_n']} coins\n"
                            f"Futures: {sum(c['futures_ok'] for c in uni)} coins "
                            f"({'focus only: ' if u.get('futures_focus_only') else 'top ' + str(u.get('futures_top_n', 30)) + ', preferred: '}"
                            f"{', '.join(sorted(focus))})\n"
                            f"Paper accounts start at ${cfg['paper']['start_equity']:,.0f} each, "
                            f"{cfg['paper']['risk_per_trade_pct']}% risk per trade.\n"
                            + ("Skipped exchanges: " + "; ".join(self.md.notes) if self.md.notes else ""))
            st.kv_set("sources", sources)

        if not first_run:
            for c in new_top:
                if st.once(f"newtop:{c['symbol']}"):
                    self.alert.send(f"🆕 NEW IN TOP {cfg['universe']['top_n']}: {c['name']} ({c['symbol']}) - rank #{c['rank']}.\n"
                                    "New entrants are momentum-driven and volatile; with little history their "
                                    "signals stay UNVERIFIED (paper-tested in the research account only).")
        for which, ex_id, m in new_listings(self.md, st):
            if not first_run and st.once(f"listing:{ex_id}:{m}"):
                self.alert.send(f"🆕 NEW {which.upper()} MARKET on {ex_id}: {m}\n"
                                "Fresh listings are usually very volatile at first (a pump then a retrace is common). "
                                "No backtest is possible yet - treat any trade as speculative.")

        news = fetch_news(cfg, uni)
        if not first_run:
            self._alert_news(news)
        breg = self._btc_regime()

        # update open paper positions FIRST, so a trade that already closed can't block a new signal
        events = self.paper.update(self._get_df)
        self.alerts_paused, pause_reason = self._alert_gate()
        tfs = sorted(set(cfg["timeframes"]["swing"]) | set(cfg["timeframes"]["futures"]),
                     key=lambda t: self.md.timeframe_ex.parse_timeframe(t))
        sent = traded = scanned = 0
        watch = []
        for coin in uni:
            if time.time() - t0 > budget:
                print(f"[scan] time budget reached after {scanned} coins")
                break
            src = coin["src"]
            dsym = coin["spot"] or coin["futures"]
            ex_id = self.md.ex_id(src)
            coin_tfs = [t for t in tfs if t in cfg["timeframes"]["swing"]
                        or (coin["futures_ok"] and t in cfg["timeframes"]["futures"])]
            for tf in coin_tfs:
                try:
                    raw = self._get_df(dsym, tf, src)
                    if len(raw) < 300:
                        continue
                    df, sigs = analyze(raw, cfg, breg, coin["symbol"] == "BTC")
                    self.frames[(dsym, tf)] = df
                except Exception as e:
                    print(f"[scan] {dsym} {tf}: {type(e).__name__} {e}")
                    continue
                last = len(df) - 1
                lb_key = f"{ex_id}|{dsym}|{tf}"
                prev = st.kv["last_bar"].get(lb_key)
                if prev is None:
                    new_idx = {last}
                else:
                    newer = [i for i in range(max(0, last - 2), last + 1) if df.index[i] > pd.Timestamp(prev)]
                    new_idx = set(newer)
                st.kv["last_bar"][lb_key] = str(df.index[last])
                for mode in ("swing", "futures"):
                    if tf not in cfg["timeframes"][mode] or (mode == "futures" and not coin["futures_ok"]):
                        continue
                    for s in (x for x in sigs if x.idx in new_idx):
                        if mode == "swing" and s.direction != "long":
                            continue
                        try:
                            a, b = self._handle_signal(coin, tf, mode, s, df, sigs, news, src, dsym, ex_id)
                            sent += a; traded += b
                        except Exception as e:
                            print(f"[scan] signal {coin['symbol']} {tf}: {type(e).__name__} {e}")
                if tf in cfg["timeframes"]["swing"] and cfg["scan"]["zone_alerts"]:
                    watch += self._zone_watch(coin, tf, df)
            scanned += 1

        events += self.paper.update(self._get_df)      # fills for anything opened this run whose candle already closed
        for account, text in events:
            print("[paper]", text)
            if account in ("swing", "futures") or (account.endswith("_research") and cfg["paper"].get("notify_research")):
                self.alert.send(text)
        if watch and not first_run:
            self.alert.send("👀 WATCHLIST - price entered a strong zone (not an entry; wait for a confirmed signal)\n"
                            + "\n".join(watch[:cfg["scan"].get("max_watch_lines", 20)]))
        st.kv_set("initialized", True)
        st.kv_set("last_run", {"utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "coins": scanned,
                               "sent": sent, "paper_opened": traded, "seconds": round(time.time() - t0)})
        st.save()
        self.paper.save()
        print(f"[scan] done in {time.time() - t0:.0f}s - {scanned} coins, {sent} signals sent, "
              f"{traded} paper trades opened, {len(self.paper.book['positions'])} open")

    def _handle_signal(self, coin, tf, mode, s, df, sigs, news, src, dsym, ex_id):
        cfg, st = self.cfg, self.store
        # backtest uses ONLY history before this signal
        prior = [x for x in sigs if x.setup == s.setup and x.direction == s.direction and x.idx < s.idx]
        bt = backtest_setups(prior, df, cfg, mode, tf, min_score=cfg["scan"]["min_confluence"])
        stt, trades = bt.get((s.setup, s.direction), ({"n": 0}, []))
        if gate_enabled(cfg):
            ok, why = passes_gate(stt, cfg)
        else:
            ok, why = True, "learned"          # quality comes from the held-out-tested learned score
        rel = news_for(coin["symbol"], news)
        adj, notes = news_adjust(s.direction, rel)
        funding = None
        if mode == "futures" and coin["futures"]:
            funding = self.md.funding_rate(coin["futures"])
            if funding is not None:
                if s.direction == "long" and funding > 0.0005:
                    adj -= 5; notes.append(f"Funding {funding:+.4%}: longs are crowded - squeeze risk")
                if s.direction == "short" and funding < -0.0005:
                    adj -= 5; notes.append(f"Funding {funding:+.4%}: shorts are crowded - squeeze risk")
        s.score = int(max(0, min(100, s.score + adj)))
        cand = self._candidate(coin, tf, mode, s, df, src, dsym)
        below = s.score < cfg["scan"]["min_confluence"]
        if below and gate_enabled(cfg):
            return 0, 0
        if below:
            ok, why = False, f"score {s.score} below {cfg['scan']['min_confluence']}"
        tp1, tp2 = targets(s, self.live_prof)
        s.tp1, s.tp2 = tp1, (tp2 if tp2 is not None else tp1)
        if self.live_prof.get("tp2", "signal") != "signal":
            s.tp2_note = "single target" if tp2 is None else f"{self.live_prof['tp2']}R ({self.live_prof['name']} exit plan)"
        sid = f"{coin['symbol']}-{tf}-{mode}-{s.setup}-{s.direction}-{s.time:%Y%m%d%H%M}"
        if not st.once("sig:" + sid):
            return 0, 0
        account = account_for(mode, ok)
        can, reason = self.paper.can_open(account, coin["symbol"])
        pos = None
        if can:
            pos = self.paper.open(account, s, {
                "symbol": coin["symbol"], "data_symbol": dsym, "source": src, "tf": tf, "verified": int(ok),
                "signal_id": sid, "detected_utc": str(pd.Timestamp.now(tz="UTC").tz_localize(None).floor("s"))})
        # shadow accounts: the same signal under every exit profile, to compare them on live data
        for prof_name in ([] if below else cfg.get("exits", {}).get("profiles", {})):
            acc = shadow_account(mode, prof_name)
            if self.paper.can_open(acc, coin["symbol"])[0]:
                self.paper.open(acc, s, {"symbol": coin["symbol"], "data_symbol": dsym, "source": src, "tf": tf,
                                         "verified": int(ok), "signal_id": sid,
                                         "detected_utc": str(pd.Timestamp.now(tz="UTC").tz_localize(None).floor("s"))},
                                profile=prof_name)
        to_tg = (ok or cfg["backtest_gate"]["show_unverified"]) and not self.alerts_paused
        policy = cfg["alerts"].get("trade_signals", "all")
        if policy == "none":
            to_tg = False
        elif policy == "candidate":
            to_tg = cand and not self.alerts_paused
        validated, wf = validation_status(mode)
        research_note = None
        if not validated:
            if cfg["alerts"].get("when_unvalidated", "label") == "pause":
                to_tg = False
            elif wf.get("n"):
                research_note = (f"Out-of-sample test of this strategy: {wf['avg']:+.2f}R per trade over {wf['n']} trades "
                                 f"(after costs). No validated edge - paper-trade only, do not risk money.")
            else:
                research_note = "Not yet validated out-of-sample. Paper-trade only, do not risk money."
        st.add_signal({"id": sid, "created_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                       "bar_time": str(s.time), "symbol": coin["symbol"], "data_symbol": dsym, "exchange": ex_id,
                       "tf": tf, "mode": mode, "setup": s.setup, "direction": s.direction, "price": s.price,
                       "stop": s.stop, "tp1": s.tp1, "tp2": s.tp2, "score": s.score, "verified": int(ok),
                       "bt_n": stt.get("n", 0), "bt_win_rate": round(stt.get("win_rate", 0), 3),
                       "bt_pf": round(min(stt.get("profit_factor", 0), 99), 2), "bt_avg_r": round(stt.get("avg_r", 0), 3),
                       "sent_to_telegram": int(bool(to_tg)), "score_classic": s.score_classic,
                       "score_learned": score_from(s.setup, s.features, {}, self.learned) if self.learned else "",
                       "features": ";".join(sorted(s.features)),
                       "paper_status": f"opened #{pos['id']} in {account}" if pos
                       else f"{reject_code(reason)} ({account}): {reason}",
                       "detect_delay_min": round((pd.Timestamp.now(tz="UTC").tz_localize(None) - s.time
                                                  - (df.index[-1] - df.index[-2])).total_seconds() / 60, 1)})
        if not to_tg:
            return 0, int(pos is not None)
        mult = coin.get("fut_mult", 1) if (mode == "futures" and src != "futures") else 1
        eq = self.paper.book["accounts"][account]["equity"]
        plan = trade_plan(s, mode, cfg, mult, eq)
        paper_line = (f"📝 Paper trade #{pos['id']} opened in the '{account}' account (fills at the next candle open)."
                      if pos else f"📝 Not paper-traded: {reason}.")
        caption, details = format_signal(coin, tf, mode, s, plan, stt, ok, why, notes, funding, coin.get("futures"),
                                         mult, paper_line, ex_id, research_note=research_note)
        img = None
        if cfg["scan"]["chart"]:
            try:
                arrow = "LONG" if s.direction == "long" else "SHORT"
                img = plot_signal(df, f"{coin['symbol']}/{coin.get('quote', 'USDT')} · {tf} · {mode.upper()} {arrow}",
                                  f"{coin['symbol']}_{tf}_{mode}_{s.setup}", s.supports, s.resistances, s, trades,
                                  subtitle=chart_subtitle(s, stt, ok))
            except Exception as e:
                print(f"[chart] {type(e).__name__} {e}")
        if img:
            self.alert.send(details, img, caption=caption, html=True)
        else:
            self.alert.send(caption + "\n\n" + details, html=True)
        return 1, int(pos is not None)

    def _candidate(self, coin, tf, mode, s, df, src, dsym):
        """Candidate strategy (config `candidate`): 4h breakout/breakdown with directional momentum,
        paper-traded in its own account with its own exit plan, independent of score and gate."""
        c = self.cfg.get("candidate", {})
        if not c.get("enabled") or mode != "futures" or tf not in c.get("timeframes", []) \
                or s.setup not in c.get("setups", []) or "pdi" not in df:
            return False
        d = 1 if s.direction == "long" else -1
        di = d * (df["pdi"].iat[s.idx] - df["ndi"].iat[s.idx])
        if not (di > c.get("min_di_align", 15)):
            return False
        sid = f"{coin['symbol']}-{tf}-{mode}-{s.setup}-{s.direction}-{s.time:%Y%m%d%H%M}"
        if not self.store.once("cand:" + sid):
            return False
        acc = c["account"]
        ok, why = self.paper.can_open(acc, coin["symbol"])
        prof = get_profile(self.cfg, c.get("exit_profile", "fixed_2r"))
        tp1, tp2 = targets(s, prof)
        sig = copy.copy(s)
        sig.tp1, sig.tp2 = tp1, (tp2 if tp2 is not None else tp1)
        pid = ""
        if ok:
            pid = self.paper.open(acc, sig, {"symbol": coin["symbol"], "data_symbol": dsym, "source": src, "tf": tf,
                                             "verified": 1, "signal_id": "cand:" + sid,
                                             "detected_utc": str(pd.Timestamp.now(tz="UTC").tz_localize(None).floor("s"))},
                                  profile=prof["name"])["id"]
        print(f"[candidate] {coin['symbol']} {tf} {s.setup} {s.direction} DI {di:+.1f} -> "
              + (f"paper #{pid}" if ok else f"not opened ({reject_code(why)})"))
        return True

    def _alert_gate(self):
        """Returns (paused, reason). Paper trading always continues; only Telegram trade alerts pause."""
        from .safety import check_safety
        cfg, st = self.cfg, self.store
        sc = cfg.get("score", {})
        if sc.get("mode") == "learned" and not self.learned and sc.get("fallback", "pause") == "pause":
            if st.once(f"warn:noweights:{time.strftime('%Y-%m-%d')}"):
                self.alert.send("⏸ Trade alerts paused: the learned score weights are missing. The old score lost money in "
                                "validation, so no alerts are sent until the weekly research restores the weights. "
                                "Paper trading continues.")
            return True, "learned weights missing"
        paused, reason, msg = check_safety(cfg, st)
        if msg:
            self.alert.send(msg)
        return paused, reason

    def _zone_watch(self, coin, tf, df):
        _, _, trend, zones = current_zones(df, self.cfg["analysis"])
        c, pc = df["close"].iloc[-1], df["close"].iloc[-2]
        day = df.index[-1].strftime("%Y-%m-%d")
        out = []
        for z in zones:
            if z.touches < self.cfg["scan"]["zone_alert_min_touches"] or not (z.low <= c <= z.high):
                continue
            side = "BUY" if pc > z.mid else "SELL"
            if self.store.once(f"zone:{coin['symbol']}:{tf}:{round(z.mid, 8)}:{day}"):
                out.append(f"• {coin['symbol']} {tf}: {side} zone {z.describe(_f)} · price {_f(c)} · {trend}")
        return out

    def run_forever(self):
        iv = self.cfg["scan"]["interval_minutes"] * 60
        while True:
            t0 = time.time()
            try:
                self.scan_once()
            except Exception as e:
                print(f"[run] scan failed: {e}")
            time.sleep(max(30, iv - (time.time() - t0)))
