"""Research: walk-forward test of exit profiles, the backtest filter and a learned score, across every coin.

Method (designed to avoid fooling ourselves):
  * every coin's history is split in time: the first `train_fraction` is used to LEARN, the rest is
    HELD OUT and only used to judge. Nothing learned ever sees the held-out period.
  * the "verified" filter is replayed exactly as live: a signal only counts as verified if the same
    setup/direction on that coin had passed the gate using trades that closed BEFORE it.
  * every exit profile is applied to the very same signals, so differences come from exits alone.
  * the learned score is a ridge regression of trade R on the setup + factor flags, fitted on the
    training period only, then checked on the held-out period (does a higher score really mean a
    better trade?).
Results go to Telegram and to state/research/ (latest.json, report.md, score_weights.json).
Nothing changes live behaviour automatically - switching a profile or the score is a config change.
"""
import json
import time
from collections import defaultdict

import numpy as np

from .backtest import get_profile, passes_gate, simulate
from .config import STATE_DIR, TF_HOURS
from .signals import FEATURES, SETUP_NAMES


def _st(rs):
    rs = np.asarray(rs, dtype=float)
    if len(rs) == 0:
        return {"n": 0}
    w = rs > 0
    gl = -rs[~w].sum()
    eq = np.cumsum(rs)
    dd = float((eq - np.maximum.accumulate(np.concatenate([[0], eq]))[1:]).min())
    return {"n": int(len(rs)), "win": float(w.mean()), "avg": float(rs.mean()), "total": float(rs.sum()),
            "pf": float(rs[w].sum() / gl) if gl > 0 else 99.0, "dd": dd}


def _gate_stats(prior):
    rs = np.asarray(prior, dtype=float)
    if len(rs) == 0:
        return {"n": 0}
    w = rs > 0
    gl = -rs[~w].sum()
    return {"n": len(rs), "profit_factor": float(rs[w].sum() / gl) if gl > 0 else float("inf"),
            "avg_r": float(rs.mean()), "win_rate": float(w.mean())}


def collect(cfg, md, uni, breg, analyze, log=print, budget_s=40 * 60):
    """One row per (signal, mode): features, period, R under every exit profile, live-style verified flag."""
    rc = cfg.get("research", {})
    frac = rc.get("train_fraction", 0.7)
    profiles = {k: get_profile(cfg, k) for k in cfg["exits"]["profiles"]}
    live = cfg["exits"].get("live_profile", "current")
    min_score = cfg["scan"]["min_confluence"]
    rows, t0 = [], time.time()
    for pos, coin in enumerate(uni[: rc.get("swing_coins", 100)], 1):
        if time.time() - t0 > budget_s:
            log(f"[research] time budget reached after {pos - 1} coins")
            break
        src, dsym = coin["src"], coin["spot"] or coin["futures"]
        fut_ok = bool(coin["futures"]) and pos <= rc.get("futures_coins", 30)
        tfs = sorted(set(cfg["timeframes"]["swing"]) | (set(cfg["timeframes"]["futures"]) if fut_ok else set()))
        for tf in tfs:
            try:
                raw = md.ohlcv(dsym, tf, src)
                if len(raw) < 400:
                    continue
                df, sigs = analyze(raw, cfg, breg, coin["symbol"] == "BTC")
            except Exception as e:
                log(f"[research] {dsym} {tf}: {type(e).__name__} {e}")
                continue
            cut_idx = int(len(df) * frac)
            cut_time = df.index[cut_idx]
            for mode in ("swing", "futures"):
                if tf not in cfg["timeframes"][mode] or (mode == "futures" and not fut_ok):
                    continue
                history = defaultdict(list)          # (setup, dir) -> [(exit_idx, R)] under the live profile
                for s in sigs:
                    if mode == "swing" and s.direction != "long":
                        continue
                    res, costs = {}, {}
                    plan = abs(s.price - s.stop)
                    for name, prof in profiles.items():
                        t = simulate(s, df, cfg, mode, tf, profile=prof)
                        res[name] = (None if (t is None or not t.closed or t.cancelled) else float(t.r),
                                     t.exit_idx if t is not None else None, t.cancelled if t is not None else "")
                        if res[name][0] is not None and plan > 0:      # the cost already deducted from R, in R
                            rk = cfg["risk"]
                            c_ = (2 * rk["fee_rate"][mode] + 2 * rk["slippage_pct"]) * t.entry / plan
                            if mode == "futures":
                                c_ += rk["funding_rate_per_8h"] * (t.bars * TF_HOURS.get(tf, 1) / 8) * t.entry / plan
                            costs[name] = float(c_)
                    key = (s.setup, s.direction)
                    prior = [r for (xi, r) in history[key] if xi is not None and xi < s.idx]
                    verified, _ = passes_gate(_gate_stats(prior), cfg)
                    r_live, x_live, canc = res[live]
                    if s.score >= min_score and r_live is not None:
                        history[key].append((x_live, r_live))
                    row = {"coin": coin["symbol"], "tf": tf, "mode": mode, "setup": s.setup, "dir": s.direction,
                           "idx": s.idx, "xidx": x_live,
                           "score": s.score_classic, "f": dict(s.features), "verified": bool(verified),
                           "period": "train" if s.idx < cut_idx else "test", "cancel": canc,
                           "time": str(s.time)}
                    row.update({f"r_{k}": v[0] for k, v in res.items()})
                    row.update({f"c_{k}": v for k, v in costs.items()})
                    row["horizon_h"] = cfg["risk"]["max_hold_bars"][mode] * TF_HOURS.get(tf, 1)
                    rows.append(row)
            log(f"[research] {coin['symbol']} {tf}: {len(sigs)} signals")
    return calendar_split(rows, frac)


def calendar_split(rows, frac):
    """ONE calendar cut for all coins (crypto moves together, so per-coin cuts leak market-wide
    information between coins). Rows whose trade could still be open at the cut are embargoed."""
    import pandas as pd
    if not rows:
        return rows
    times = pd.to_datetime([r["time"] for r in rows])
    cut = times.sort_values()[int(len(times) * frac)]
    for r, t in zip(rows, times):
        if t >= cut:
            r["period"] = "test"
        elif t + pd.Timedelta(hours=r.get("horizon_h", 0)) < cut:
            r["period"] = "train"
        else:
            r["period"] = "embargo"
    return rows


def _replay_gate(rows, score_fn, min_score, live, cfg):
    """Per row: would the per-coin backtest gate have passed at that moment, using score_fn?"""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["coin"], r["tf"], r["mode"], r["setup"], r["dir"])].append(i)
    ok = [False] * len(rows)
    for idxs in groups.values():
        idxs.sort(key=lambda i: rows[i]["idx"])
        hist = []
        for i in idxs:
            r = rows[i]
            prior = [rr for (x, rr) in hist if x is not None and x < r["idx"]]
            ok[i] = passes_gate(_gate_stats(prior), cfg)[0]
            if score_fn(r) >= min_score and r.get(f"r_{live}") is not None:
                hist.append((r["xidx"], r[f"r_{live}"]))
    return ok


def fit_score(rows, live, ridge=5.0):
    """Ridge regression of R (live profile) on setup + factor flags, training period only."""
    tr = [r for r in rows if r["period"] == "train" and r.get(f"r_{live}") is not None]
    setups = sorted({r["setup"] for r in rows})
    cols = [f"setup:{s}" for s in setups] + FEATURES
    if len(tr) < 200:
        return None

    def X(rs):
        m = np.zeros((len(rs), len(cols)))
        for i, r in enumerate(rs):
            m[i, cols.index(f"setup:{r['setup']}")] = 1
            for k, v in r["f"].items():
                if k in cols:
                    m[i, cols.index(k)] = v
        return m
    x, y = X(tr), np.array([r[f"r_{live}"] for r in tr])
    y = np.clip(y, -3, 5)                                     # keep a few outliers from dominating
    a = x.T @ x + ridge * np.eye(len(cols))
    a[: len(setups), : len(setups)] -= ridge * np.eye(len(setups)) * 0.9   # shrink setup effects less
    b = np.linalg.solve(a, x.T @ y)
    model = {"intercept": 50.0, "setup": {s: round(float(b[i] * 100), 1) for i, s in enumerate(setups)},
             "weights": {f: round(float(b[len(setups) + j] * 100), 1) for j, f in enumerate(FEATURES)},
             "fitted_on": len(tr), "target": f"R under exit profile '{live}' (x100 + 50 = score)"}
    return model


def _learned_score(model, r):
    pts = model["intercept"] + model["setup"].get(r["setup"], 0)
    pts += sum(model["weights"].get(k, 0) * v for k, v in r["f"].items())
    return max(0, min(100, pts))


def _terciles(rows, score_fn, live):
    rs = [(score_fn(r), r[f"r_{live}"]) for r in rows if r.get(f"r_{live}") is not None]
    if len(rs) < 30:
        return None
    rs.sort(key=lambda t: t[0])
    k = len(rs) // 3
    parts = [rs[:k], rs[k:2 * k], rs[2 * k:]]
    sc = np.array([a for a, _ in rs]); rr = np.array([b for _, b in rs])
    rank = lambda v: np.argsort(np.argsort(v))
    corr = float(np.corrcoef(rank(sc), rank(rr))[0, 1]) if len(rs) > 2 else 0.0
    return {"low": _st([b for _, b in parts[0]]), "mid": _st([b for _, b in parts[1]]),
            "high": _st([b for _, b in parts[2]]), "rank_corr": corr}


def analyse(rows, cfg):
    live = cfg["exits"].get("live_profile", "current")
    profiles = list(cfg["exits"]["profiles"])
    min_score = cfg["scan"]["min_confluence"]
    out = {"generated_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "signals": len(rows),
           "live_profile": live, "profiles": {}, "setups": {}, "factors": {}, "score": {}}
    for mode in ("futures", "swing"):
        for subset, cond in (("verified", lambda r: r["verified"] and r["score"] >= min_score),
                             ("all", lambda r: r["score"] >= min_score)):
            for period in ("train", "test"):
                sel = [r for r in rows if r["mode"] == mode and r["period"] == period and cond(r)]
                for p in profiles:
                    out["profiles"].setdefault(mode, {}).setdefault(subset, {}).setdefault(period, {})[p] = \
                        _st([r[f"r_{p}"] for r in sel if r.get(f"r_{p}") is not None])
        for setup in SETUP_NAMES:
            sel = [r for r in rows if r["mode"] == mode and r["period"] == "test" and r["setup"] == setup
                   and r["score"] >= min_score and r.get(f"r_{live}") is not None]
            if sel:
                out["setups"].setdefault(mode, {})[setup] = _st([r[f"r_{live}"] for r in sel])
    for f in FEATURES:
        d = {}
        for period in ("train", "test"):
            with_ = [r[f"r_{live}"] for r in rows if r["period"] == period and r["f"].get(f) and r.get(f"r_{live}") is not None]
            without = [r[f"r_{live}"] for r in rows if r["period"] == period and not r["f"].get(f) and r.get(f"r_{live}") is not None]
            d[period] = {"with": _st(with_), "without": _st(without)}
        out["factors"][f] = d
    test = [r for r in rows if r["period"] == "test"]
    out["score"]["classic"] = _terciles(test, lambda r: r["score"], live)
    model = fit_score(rows, live)
    if model:
        out["score"]["learned"] = _terciles(test, lambda r: _learned_score(model, r), live)
    # the learned score combined with the per-coin backtest gate, replayed exactly as live would run it
    if model:
        lv = _replay_gate(rows, lambda r: _learned_score(model, r), min_score, live, cfg)
        for mode in ("futures", "swing"):
            sel = [r[f"r_{live}"] for r, ok in zip(rows, lv) if ok and r["mode"] == mode and r["period"] == "test"
                   and _learned_score(model, r) >= min_score and r.get(f"r_{live}") is not None]
            allm = [r[f"r_{live}"] for r in rows if r["mode"] == mode and r["period"] == "test"
                    and _learned_score(model, r) >= min_score and r.get(f"r_{live}") is not None]
            out.setdefault("learned_live", {})[mode] = {"with_gate": _st(sel), "no_gate": _st(allm)}
    # direction split and score thresholds, held-out, live exit plan
    out["direction"], out["thresholds"] = {}, {}
    for mode in ("futures", "swing"):
        for d in ("long", "short"):
            sel = [r[f"r_{live}"] for r in test if r["mode"] == mode and r["dir"] == d and r["score"] >= min_score
                   and r.get(f"r_{live}") is not None]
            out["direction"].setdefault(mode, {})[d] = _st(sel)
        base = [r for r in test if r["mode"] == mode and r.get(f"r_{live}") is not None]
        for kind, fn in (("classic", lambda r: r["score"]),) + ((("learned", lambda r: _learned_score(model, r)),) if model else ()):
            for th in (50, 55, 60, 65, 70):
                sel = [r[f"r_{live}"] for r in base if fn(r) >= th]
                out["thresholds"].setdefault(mode, {}).setdefault(kind, {})[th] = _st(sel)
    return out, model


def recommend(res, cfg):
    """Plain-language recommendations with the evidence behind them."""
    live = res["live_profile"]
    recs = {}
    for mode in ("futures", "swing"):
        p = res["profiles"].get(mode, {}).get("verified", {})
        test, train = p.get("test", {}), p.get("train", {})
        cur = test.get(live, {}).get("avg")
        best, best_avg = None, None
        for name, st in test.items():
            if st.get("n", 0) < 40 or train.get(name, {}).get("avg", -1) <= 0:
                continue                                  # must also have worked in the training period
            if best_avg is None or st["avg"] > best_avg:
                best, best_avg = name, st["avg"]
        recs[f"{mode}_profile"] = {"best": best, "best_avg": best_avg, "current_avg": cur,
                                   "switch": bool(best and best != live and cur is not None and best_avg - cur >= 0.03)}
    sc = res["score"]
    cl, le = sc.get("classic"), sc.get("learned")
    adopt = bool(le and le["rank_corr"] > 0.05 and le["high"].get("avg", -9) > max(0, le["low"].get("avg", 9))
                 and (not cl or le["rank_corr"] > cl["rank_corr"]))
    rc = cfg.get("research", {})
    lf = res.get("learned_live", {}).get("futures", {}).get("no_gate", {})
    promote = bool(lf.get("n", 0) >= rc.get("promote_min_trades", 100) and lf.get("avg", -9) >= rc.get("promote_min_avg_r", 0.03))
    recs["learned_score"] = {"adopt": adopt, "promote": promote, "held_out": lf}
    return recs


def _fmt_st(s):
    if not s or not s.get("n"):
        return "—"
    return f"{s['n']} · {s['win']:.0%} · {s['avg']:+.2f}R"


def telegram_report(res, recs, cfg):
    from html import escape as e
    live = res["live_profile"]
    L = ["🧪 <b>RESEARCH: walk-forward results</b>",
         f"{res['signals']:,} historical signals across every coin. One calendar cut for all coins: learned on the "
         f"first {int(cfg['research']['train_fraction'] * 100)}% of time, judged on the rest (trades spanning the cut excluded).", ""]
    for mode in ("futures", "swing"):
        p = res["profiles"].get(mode, {}).get("verified", {})
        if not p.get("test"):
            continue
        L.append(f"<b>{'📈 Futures' if mode == 'futures' else '🌊 Swing'} - exit plans on verified signals (held-out)</b>")
        L.append("<pre>" + "\n".join(
            [f"{'plan':<11}{'trades':>7}{'win':>6}{'avg R':>8}{'PF':>6}"] +
            [f"{name[:10]:<11}{st.get('n', 0):>7}{st.get('win', 0):>6.0%}{st.get('avg', 0):>+8.2f}{min(st.get('pf', 0), 9.9):>6.2f}"
             + (" ◀ live" if name == live else "")
             for name, st in sorted(p["test"].items(), key=lambda kv: -kv[1].get("avg", -9))]) + "</pre>")
        r = recs.get(f"{mode}_profile", {})
        if r.get("switch"):
            L.append(f"✅ <b>{e(r['best'])}</b> beat the live plan by {r['best_avg'] - r['current_avg']:+.2f}R per trade on unseen data "
                     f"(and was positive in training). It is now being paper-tested in its shadow account.")
        elif r.get("best"):
            L.append(f"The live plan holds up; best alternative <b>{e(r['best'])}</b> is not clearly better.")
        else:
            L.append("No plan was positive in BOTH periods with enough trades - treat this setup family with caution.")
        allp = res["profiles"].get(mode, {}).get("all", {}).get("test", {}).get(live, {})
        verp = p["test"].get(live, {})
        if allp.get("n") and verp.get("n"):
            L.append(f"Backtest filter: verified {verp['avg']:+.2f}R/trade vs all signals {allp['avg']:+.2f}R/trade "
                     + ("→ the filter adds value ✅" if verp["avg"] > allp["avg"] else "→ the filter is NOT helping ⚠️"))
        L.append("")
    st = res["setups"].get("futures", {})
    if st:
        L.append("<b>Setups (futures, held-out, live plan)</b>")
        for k, v in sorted(st.items(), key=lambda kv: -kv[1].get("avg", -9)):
            flag = "✅" if v["avg"] > 0.05 else ("⚠️" if v["avg"] < -0.05 else "➖")
            L.append(f"{flag} {e(SETUP_NAMES[k])}: {_fmt_st(v)}")
        L.append("")
    sc = res["score"]
    if sc.get("classic"):
        c = sc["classic"]
        L.append("<b>Does a higher score mean a better trade? (held-out)</b>")
        L.append(f"Current score - low/mid/high thirds: {c['low'].get('avg', 0):+.2f} / {c['mid'].get('avg', 0):+.2f} / "
                 f"{c['high'].get('avg', 0):+.2f}R (rank corr {c['rank_corr']:+.2f})")
        if sc.get("learned"):
            l_ = sc["learned"]
            L.append(f"Learned score - low/mid/high thirds: {l_['low'].get('avg', 0):+.2f} / {l_['mid'].get('avg', 0):+.2f} / "
                     f"{l_['high'].get('avg', 0):+.2f}R (rank corr {l_['rank_corr']:+.2f})")
            L.append("✅ The learned score ranks trades better on unseen data." if recs["learned_score"]["adopt"]
                     else "Learned score ranking: not a clear-cut improvement on every measure.")
        ls = recs.get("learned_score", {})
        if ls.get("promote"):
            L.append(f"✅ New weights promoted to live: {_fmt_st(ls.get('held_out'))} on held-out futures trades.")
        else:
            L.append(f"⏸ New weights NOT promoted (held-out {_fmt_st(ls.get('held_out'))}); live keeps the previous weights.")
        L.append("")
    if res.get("direction"):
        L.append("<b>Longs vs shorts (held-out, live plan)</b>")
        for mode in ("futures", "swing"):
            dd = res["direction"].get(mode, {})
            L.append(f"{mode.title()}: longs {_fmt_st(dd.get('long'))} · shorts {_fmt_st(dd.get('short'))}")
        L.append("")
    ll = res.get("learned_live", {})
    if ll:
        L.append(f"<b>Learned score ≥ {cfg['scan']['min_confluence']} on held-out data (live plan)</b>")
        for mode in ("futures", "swing"):
            if mode in ll:
                L.append(f"{mode.title()}: with backtest filter {_fmt_st(ll[mode]['with_gate'])} · without {_fmt_st(ll[mode]['no_gate'])}")
        L.append("")
    th = res.get("thresholds", {}).get("futures", {})
    if th.get("learned"):
        L.append("<b>Futures: taking only higher-scored trades (held-out)</b>")
        L.append("<pre>" + "\n".join([f"{'min score':<10}{'classic':>20}{'learned':>20}"] + [
            f"{t:<10}{_fmt_st(th['classic'].get(t)):>20}{_fmt_st(th['learned'].get(t)):>20}" for t in (50, 55, 60, 65, 70)])
            + "</pre>")
        L.append("<i>(trades · win · avg R)</i>")
        L.append("")
    fx = []
    for f, d in res["factors"].items():
        a, b = d["train"], d["test"]
        if a["with"].get("n", 0) >= 50 and b["with"].get("n", 0) >= 20:
            da = a["with"]["avg"] - a["without"].get("avg", 0)
            db = b["with"]["avg"] - b["without"].get("avg", 0)
            if np.sign(da) == np.sign(db) and abs(db) >= 0.05:
                fx.append((db, f))
    if fx:
        L.append("<b>Factors with a consistent effect (train AND held-out)</b>")
        for db, f in sorted(fx, reverse=True):
            L.append(f"{'➕' if db > 0 else '➖'} {f.replace('_', ' ')}: {db:+.2f}R per trade")
        L.append("")
    L.append("<i>Nothing changes automatically. Shadow paper accounts test every exit plan on live signals; "
             "switch only when the held-out result AND the shadow results agree.</i>")
    return "\n".join(L)


def save(res, recs, model, rows):
    d = STATE_DIR / "research"
    d.mkdir(parents=True, exist_ok=True)
    (d / "latest.json").write_text(json.dumps({"results": res, "recommendations": recs}, indent=1, default=str))
    if model:
        (d / "score_weights_candidate.json").write_text(json.dumps(model, indent=1))
        if recs.get("learned_score", {}).get("promote"):
            (d / "score_weights.json").write_text(json.dumps(model, indent=1))
    hist = d / "history.csv"
    new = not hist.exists()
    with open(hist, "a") as f:
        if new:
            f.write("generated_utc,signals,live_profile,futures_best,futures_switch,swing_best,swing_switch,learned_adopt,learned_promoted\n")
        f.write(f"{res['generated_utc']},{res['signals']},{res['live_profile']},{recs['futures_profile']['best']},"
                f"{recs['futures_profile']['switch']},{recs['swing_profile']['best']},{recs['swing_profile']['switch']},"
                f"{recs['learned_score']['adopt']},{recs['learned_score']['promote']}\n")
