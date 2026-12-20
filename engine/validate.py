"""Independent validation of the learned score (and everything around it).

Runs on the rows collected by research.collect (every historical signal, every exit plan, costs).
Each check is reported with its verdict - PASS, FAIL or INCONCLUSIVE - and the numbers behind it.

  1  costs      fees + slippage (spread proxy) + funding are inside every R; stress at 2x and 3x
  2  leakage    calendar walk-forward with an embargo; permutation test (does the pipeline find an
                "edge" in shuffled outcomes?); train-vs-test gap; weight stability across folds
  3  CIs        95% confidence intervals - per trade AND clustered by calendar day (trades on the
                same day move together, so the per-trade interval is too narrow)
  4  regimes    BTC bull / bear / sideways, and high volatility, known at the time of each signal
  5  OOS        expanding walk-forward (refit each fold) + untouched forward test of the FROZEN live
                weights on signals after they were fitted
  6  exits      every exit plan on identical signals, paired differences vs the live plan
  8  threshold  sweep 40-70: is 55 on a plateau or a spike?
  9  fallback   classic score + per-coin gate on the same out-of-sample periods
 12  losers     what distinguishes losing trades from winners (only differences whose CI excludes 0)
 11  safety     data-derived limits for live deterioration (used by the scanner to suspend alerts)
"""
import json
import subprocess
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from .config import STATE_DIR
from .research import _learned_score, fit_score
from .signals import FEATURES, SETUP_NAMES

RNG = np.random.default_rng(7)


# ------------------------------------------------------------------ statistics helpers
def boot_ci(r, n_boot=2000):
    r = np.asarray(r, dtype=float)
    if len(r) < 10:
        return (np.nan, np.nan)
    m = RNG.choice(r, size=(n_boot, len(r)), replace=True).mean(axis=1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def cluster_ci(r, days, n_boot=2000):
    """Bootstrap over calendar days: resample whole days of trades (handles same-day correlation)."""
    r, days = np.asarray(r, dtype=float), np.asarray(days)
    if len(r) < 10:
        return (np.nan, np.nan)
    uniq = np.unique(days)
    groups = [r[days == d] for d in uniq]
    sums = np.array([g.sum() for g in groups]); cnts = np.array([len(g) for g in groups])
    idx = RNG.integers(0, len(uniq), size=(n_boot, len(uniq)))
    m = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def summary(rows, key, with_ci=True):
    sel = [r for r in rows if r.get(key) is not None]
    rs = np.array([r[key] for r in sel], dtype=float)
    if len(rs) == 0:
        return {"n": 0}
    out = {"n": int(len(rs)), "win": float((rs > 0).mean()), "avg": float(rs.mean()), "total": float(rs.sum())}
    if with_ci:
        out["ci"] = boot_ci(rs)
        out["ci_day"] = cluster_ci(rs, [r["time"][:10] for r in sel])
    return out


def fmt(s, ci="ci_day"):
    if not s or not s.get("n"):
        return "no trades"
    c = s.get(ci) or s.get("ci")
    cis = f" [95% CI {c[0]:+.2f} to {c[1]:+.2f}]" if c and np.isfinite(c[0]) else ""
    return f"{s['n']} trades, win {s['win']:.0%}, avg {s['avg']:+.3f}R{cis}"


# ------------------------------------------------------------------ regime tags (known at signal time)
def regime_tags(rows, btc_daily):
    if btc_daily is None or len(btc_daily) < 400:
        for r in rows:
            r["regime"], r["highvol"] = "unknown", False
        return
    c = btc_daily["close"]
    e50, e200 = c.ewm(span=50, adjust=False).mean(), c.ewm(span=200, adjust=False).mean()
    reg = np.where((c > e200) & (e50 > e200), "bull", np.where((c < e200) & (e50 < e200), "bear", "sideways"))
    vol = np.log(c).diff().rolling(30).std() * np.sqrt(365)
    pct = vol.rolling(365, min_periods=120).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
    tag = pd.DataFrame({"reg": reg, "pct": pct}, index=btc_daily.index)
    tag.index = tag.index + pd.Timedelta(days=1)          # a daily candle is known only after it closes
    idx = tag.index.values
    regs, pcts = tag["reg"].values, tag["pct"].values
    for r in rows:
        k = idx.searchsorted(np.datetime64(pd.Timestamp(r["time"])), side="right") - 1
        r["regime"] = str(regs[k]) if k >= 0 else "unknown"
        r["highvol"] = bool(k >= 0 and np.isfinite(pcts[k]) and pcts[k] >= 0.8)


# ------------------------------------------------------------------ walk-forward with embargo
def walk_forward(rows, cfg, live, folds=5, start_q=0.5):
    """Expanding-window walk-forward by CALENDAR time. Each fold refits the score on rows whose
    trades had certainly finished (signal time + max hold) before the fold starts."""
    times = pd.to_datetime([r["time"] for r in rows])
    order = np.argsort(times.values)
    t_sorted = times.values[order]
    t0 = pd.Timestamp(t_sorted[int(len(t_sorted) * start_q)])
    t_end = pd.Timestamp(t_sorted[-1]) + pd.Timedelta(seconds=1)
    edges = pd.date_range(t0, t_end, periods=folds + 1)
    oos, models = [], []
    for k in range(folds):
        a, b = edges[k], edges[k + 1]
        train = [dict(r, period="train") for r, t in zip(rows, times)
                 if t + pd.Timedelta(hours=r["horizon_h"]) < a]
        test = [r for r, t in zip(rows, times) if a <= t < b]
        model = fit_score(train, live)
        if not model:
            continue
        models.append(model)
        for r in test:
            rr = dict(r)
            rr["lscore"] = _learned_score(model, r)
            rr["fold"] = k
            oos.append(rr)
    return oos, models, edges


def permutation_test(rows, cfg, live, th, n_perm=30):
    """Shuffle outcomes inside the training set, refit, score the real test set: how often does
    pure noise produce an out-of-sample result as good as the real one?"""
    times = pd.to_datetime([r["time"] for r in rows])
    cut = times.sort_values()[int(len(times) * 0.7)]
    train = [dict(r, period="train") for r, t in zip(rows, times) if t + pd.Timedelta(hours=r["horizon_h"]) < cut]
    test = [r for r, t in zip(rows, times) if t >= cut and r.get(f"r_{live}") is not None]
    real_model = fit_score(train, live)
    if not real_model or not test:
        return None

    def oos_avg(model):
        # top 10% of held-out signals by this model's score (a fixed threshold means nothing for a
        # model fitted to shuffled outcomes, whose scores cluster around 50)
        sc = np.array([_learned_score(model, r) for r in test])
        cutv = np.percentile(sc, 90)
        sel = [r[f"r_{live}"] for r, v in zip(test, sc) if v >= cutv]
        return (float(np.mean(sel)) if len(sel) >= 20 else np.nan), len(sel)
    real, n_real = oos_avg(real_model)
    ys = [r.get(f"r_{live}") for r in train]
    perms = []
    for _ in range(n_perm):
        sh = list(ys)
        RNG.shuffle(sh)
        tr2 = [dict(r, **{f"r_{live}": y}) for r, y in zip(train, sh)]
        m = fit_score(tr2, live)
        if m:
            v, _n = oos_avg(m)
            perms.append(v)
    perms = np.array([p for p in perms if np.isfinite(p)])
    p = float((np.sum(perms >= real) + 1) / (len(perms) + 1)) if len(perms) and np.isfinite(real) else np.nan
    return {"real": real, "n_real": n_real, "perm_mean": float(perms.mean()) if len(perms) else np.nan,
            "perm_p95": float(np.percentile(perms, 95)) if len(perms) else np.nan, "p_value": p, "n_perm": int(len(perms))}


def frozen_forward(rows, live):
    """Score signals AFTER the live weights were fitted, with the live weights unchanged."""
    path = STATE_DIR / "research" / "score_weights.json"
    if not path.exists():
        return None
    try:
        out = subprocess.run(["git", "-C", str(STATE_DIR), "log", "-1", "--format=%cI", "--", "research/score_weights.json"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        frozen = pd.Timestamp(out).tz_convert(None) if out else pd.Timestamp(path.stat().st_mtime, unit="s")
    except Exception:
        frozen = pd.Timestamp(path.stat().st_mtime, unit="s")
    model = json.loads(path.read_text())
    fwd = [dict(r, lscore=_learned_score(model, r)) for r in rows if pd.Timestamp(r["time"]) > frozen]
    return {"frozen_at": str(frozen), "rows": fwd}


def safety_limits(r, window=25, n_sim=5000):
    """From out-of-sample trade outcomes: how bad can a run of `window` trades get by chance?"""
    r = np.asarray(r, dtype=float)
    if len(r) < 50:
        return None
    sims = RNG.choice(r, size=(n_sim, window), replace=True)
    means = sims.mean(axis=1)
    eq = np.cumsum(sims, axis=1)
    dd = (np.maximum.accumulate(np.concatenate([np.zeros((n_sim, 1)), eq], axis=1), axis=1)[:, 1:] - eq).max(axis=1)
    return {"window": window, "mean_p01": float(np.percentile(means, 1)), "max_dd_p99": float(np.percentile(dd, 99)),
            "expected_avg": float(r.mean()), "based_on_trades": int(len(r))}


# ------------------------------------------------------------------ losing-trade analysis
def loser_patterns(rows, key, min_n=30):
    sel = [r for r in rows if r.get(key) is not None]
    if len(sel) < 100:
        return []
    los = [r for r in sel if r[key] < -0.05]
    win = [r for r in sel if r[key] > 0.05]
    found = []

    def diff_prop(a, b):
        pa, pb = np.mean(a), np.mean(b)
        se = np.sqrt(pa * (1 - pa) / len(a) + pb * (1 - pb) / len(b))
        return pa, pb, pa - pb, se

    cands = {f"factor:{f}": (lambda r, f=f: bool(r["f"].get(f))) for f in FEATURES}
    cands.update({f"setup:{s}": (lambda r, s=s: r["setup"] == s) for s in SETUP_NAMES})
    cands.update({"dir:long": lambda r: r["dir"] == "long", "tf:4h": lambda r: r["tf"] == "4h", "tf:1d": lambda r: r["tf"] == "1d",
                  "regime:bull": lambda r: r.get("regime") == "bull", "regime:bear": lambda r: r.get("regime") == "bear",
                  "regime:sideways": lambda r: r.get("regime") == "sideways", "highvol": lambda r: r.get("highvol"),
                  "hour:00-08UTC": lambda r: int(r["time"][11:13]) < 8})
    for name, fn in cands.items():
        a = [fn(r) for r in los]; b = [fn(r) for r in win]
        if sum(a) + sum(b) < min_n:
            continue
        pa, pb, d, se = diff_prop(a, b)
        if se > 0 and abs(d) > 1.96 * se and abs(d) >= 0.03:
            # effect on expectancy, for context
            w = [r[key] for r in sel if fn(r)]; wo = [r[key] for r in sel if not fn(r)]
            found.append({"pattern": name, "in_losers": pa, "in_winners": pb, "diff": d,
                          "avg_with": float(np.mean(w)), "avg_without": float(np.mean(wo)), "n_with": len(w)})
    return sorted(found, key=lambda x: x["avg_with"] - x["avg_without"])


# ------------------------------------------------------------------ main entry
def validate(rows, cfg, btc_daily):
    live = cfg["exits"].get("live_profile", "current")
    th = cfg["scan"]["min_confluence"]
    key = f"r_{live}"
    profiles = list(cfg["exits"]["profiles"])
    regime_tags(rows, btc_daily)
    V = {"generated_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "checks": {}}

    oos, models, edges = walk_forward(rows, cfg, live)
    V["wf_edges"] = [str(e)[:10] for e in edges]
    oos_q = [r for r in oos if r["lscore"] >= th]

    # 1 costs ------------------------------------------------------------
    c = {}
    for mode in ("futures", "swing"):
        sel = [r for r in oos_q if r["mode"] == mode and r.get(key) is not None and r.get(f"c_{live}") is not None]
        if not sel:
            continue
        cost = np.array([r[f"c_{live}"] for r in sel]); rr = np.array([r[key] for r in sel])
        c[mode] = {"n": len(sel), "avg_cost_r": float(cost.mean()), "net_avg": float(rr.mean()),
                   "gross_avg": float((rr + cost).mean()), "net_2x": float((rr - cost).mean()), "net_3x": float((rr - 2 * cost).mean()),
                   "ci_2x": cluster_ci(rr - cost, [r["time"][:10] for r in sel])}
    V["checks"]["costs"] = c

    # 2 leakage / overfitting ---------------------------------------------
    perm = permutation_test(rows, cfg, live, th)
    tr_perf = []
    for m in models[-1:]:
        tr = [r for r in rows if _learned_score(m, r) >= th and r.get(key) is not None]
        tr_perf = summary(tr, key, with_ci=False)
    signs = defaultdict(list)
    for m in models:
        for f, w in m["weights"].items():
            signs[f].append(np.sign(w))
    stable = {f: float(np.mean(np.array(v) == np.sign(np.mean(v)))) for f, v in signs.items() if v}
    V["checks"]["leakage"] = {"permutation": perm, "in_sample_latest_model": tr_perf,
                              "weight_sign_stability": stable,
                              "embargo": "train rows end at signal time + max hold before each fold"}

    # 3 + 5 walk-forward OOS with CIs --------------------------------------
    V["checks"]["walk_forward"] = {m: summary([r for r in oos_q if r["mode"] == m], key) for m in ("futures", "swing")}
    V["checks"]["walk_forward_by_fold"] = {
        str(k): summary([r for r in oos_q if r["fold"] == k and r["mode"] == "futures"], key, with_ci=False)
        for k in sorted({r["fold"] for r in oos_q})}
    ff = frozen_forward(rows, live)
    if ff:
        fq = [r for r in ff["rows"] if r["lscore"] >= th]
        V["checks"]["untouched_forward"] = {"frozen_at": ff["frozen_at"],
                                            "futures": summary([r for r in fq if r["mode"] == "futures"], key),
                                            "swing": summary([r for r in fq if r["mode"] == "swing"], key),
                                            "all_signals_futures": summary([r for r in ff["rows"] if r["mode"] == "futures"], key)}

    # 4 regimes ---------------------------------------------------------------
    rg = {}
    for mode in ("futures", "swing"):
        for name, fn in (("bull", lambda r: r["regime"] == "bull"), ("bear", lambda r: r["regime"] == "bear"),
                         ("sideways", lambda r: r["regime"] == "sideways"), ("high volatility", lambda r: r["highvol"])):
            rg.setdefault(mode, {})[name] = summary([r for r in oos_q if r["mode"] == mode and fn(r)], key)
    V["checks"]["regimes"] = rg

    # 6 exit plans on identical signals (paired) ------------------------------------------
    ex = {}
    for mode in ("futures", "swing"):
        base = [r for r in oos_q if r["mode"] == mode and all(r.get(f"r_{p}") is not None for p in profiles)]
        if len(base) < 20:
            continue
        for p in profiles:
            d = np.array([r[f"r_{p}"] - r[key] for r in base])
            ex.setdefault(mode, {})[p] = {**summary(base, f"r_{p}"), "diff_vs_live": float(d.mean()),
                                          "diff_ci": cluster_ci(d, [r["time"][:10] for r in base])}
    V["checks"]["exits"] = ex

    # 8 threshold robustness -----------------------------------------------------------------
    sweep = {}
    for t in range(40, 71, 5):
        sweep[t] = summary([r for r in oos if r["mode"] == "futures" and r["lscore"] >= t], key)
    V["checks"]["threshold"] = sweep

    # 9 fallback: classic score + per-coin gate, same OOS periods ------------------------------
    fb = [r for r in oos if r["verified"] and r["score"] >= th]
    V["checks"]["fallback"] = {m: summary([r for r in fb if r["mode"] == m], key) for m in ("futures", "swing")}
    V["checks"]["no_filter"] = {m: summary([r for r in oos if r["mode"] == m], key) for m in ("futures", "swing")}

    # 12 losing trades ---------------------------------------------------------------------------
    V["checks"]["loser_patterns"] = loser_patterns(oos_q, key)

    # 11 safety limits for live deterioration -------------------------------------------------------
    live_set = oos_q if cfg.get("score", {}).get("mode") == "learned" else fb      # limits from the strategy that is LIVE
    fut = [r[key] for r in live_set if r["mode"] == "futures" and r.get(key) is not None]
    V["safety"] = safety_limits(fut)
    if V["safety"]:
        V["safety"]["strategy"] = "learned score" if live_set is oos_q else "classic score + per-coin gate"
    V["verdicts"] = verdicts(V, th)
    return V


def verdicts(V, th):
    c = V["checks"]
    out = {}
    co = c.get("costs", {}).get("futures")
    out["1 costs included & stress"] = ("PASS" if co and co["net_2x"] > 0 else "FAIL") if co else "INCONCLUSIVE"
    p = c["leakage"].get("permutation")
    out["2 no leakage / overfit (permutation)"] = ("INCONCLUSIVE" if not p or not np.isfinite(p.get("p_value", np.nan))
                                                  else "PASS (score ranks better than noise)" if p["p_value"] <= 0.05 else "FAIL (no better than noise)")
    wf = c["walk_forward"].get("futures", {})
    lo = (wf.get("ci_day") or (np.nan,))[0]
    out["3/5 walk-forward expectancy > 0 (95% CI)"] = ("PASS" if np.isfinite(lo) and lo > 0 else
                                                     "INCONCLUSIVE" if wf.get("avg", -1) > 0 else "FAIL")
    folds = c.get("walk_forward_by_fold", {})
    pos = sum(1 for v in folds.values() if v.get("n", 0) and v["avg"] > 0)
    out["5 positive in most walk-forward folds"] = f"{pos}/{len(folds)} folds positive" + (" - PASS" if folds and pos / len(folds) >= 0.6 else " - FAIL")
    uf = c.get("untouched_forward", {}).get("futures", {})
    out["5 untouched forward test"] = ("INCONCLUSIVE (too few trades)" if uf.get("n", 0) < 30 else
                                      "PASS" if uf["avg"] > 0 else "FAIL")
    rg = c["regimes"].get("futures", {})
    bad = [k for k, v in rg.items() if v.get("n", 0) >= 30 and v["avg"] < 0]
    out["4 regimes"] = "FAIL in: " + ", ".join(bad) if bad else "PASS (no regime with >=30 trades is negative)"
    sw = c["threshold"]
    near = [sw.get(t, {}).get("avg", -9) for t in (50, 55, 60) if sw.get(t, {}).get("n", 0) >= 30]
    out["8 threshold 55 robust (50/55/60 all > 0)"] = "PASS" if near and min(near) > 0 else "FAIL"
    fb = c["fallback"].get("futures", {})
    out["9 fallback profitable"] = ("PASS" if fb.get("n", 0) >= 30 and (fb.get("ci_day") or (np.nan,))[0] > 0 else
                                   "FAIL - fallback must pause alerts, not trade" if fb.get("n") else "INCONCLUSIVE")
    return out


def report_text(V, cfg):
    """Telegram (HTML) summary."""
    from html import escape as e
    c = V["checks"]
    L = ["🔍 <b>VALIDATION: learned score</b>", f"Walk-forward folds from {V['wf_edges'][0]} to {V['wf_edges'][-1]}", ""]
    L.append("<b>Verdicts</b>")
    for k, v in V["verdicts"].items():
        icon = "✅" if "PASS" in v and "FAIL" not in v else ("❌" if "FAIL" in v else "⚪")
        L.append(f"{icon} {e(k)}: {e(v)}")
    L += ["", "<b>Walk-forward out-of-sample (score ≥ {0})</b>".format(cfg["scan"]["min_confluence"])]
    for m in ("futures", "swing"):
        L.append(f"{m.title()}: {fmt(c['walk_forward'].get(m))}")
    uf = c.get("untouched_forward")
    if uf:
        L.append(f"Untouched forward (after {uf['frozen_at'][:16]}): futures {fmt(uf['futures'])}")
    co = c["costs"].get("futures")
    if co:
        L += ["", f"<b>Costs</b> (futures): avg {co['avg_cost_r']:.3f}R per trade. Net {co['net_avg']:+.3f}R · at 2x costs "
                  f"{co['net_2x']:+.3f}R · at 3x {co['net_3x']:+.3f}R"]
    p = c["leakage"].get("permutation")
    if p:
        L.append(f"<b>Permutation test</b> (top 10% by score): real {p['real']:+.3f}R vs shuffled-outcome models avg {p['perm_mean']:+.3f}R "
                 f"(95th pct {p['perm_p95']:+.3f}), p = {p['p_value']:.2f}")
    L += ["", "<b>Regimes (futures)</b>"]
    for k, v in c["regimes"].get("futures", {}).items():
        L.append(f"{k}: {fmt(v)}")
    if c["exits"].get("futures"):
        L += ["", "<b>Exit plans, identical signals (futures) - difference vs live</b>"]
        for k, v in sorted(c["exits"]["futures"].items(), key=lambda kv: -kv[1]["diff_vs_live"]):
            ci = v["diff_ci"]
            L.append(f"{k}: avg {v['avg']:+.3f}R, diff {v['diff_vs_live']:+.3f}R [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    L += ["", "<b>Threshold sweep (futures, OOS)</b>"]
    for t, v in c["threshold"].items():
        L.append(f"≥{t}: {fmt(v)}")
    L += ["", f"<b>Fallback</b> (classic + gate): futures {fmt(c['fallback'].get('futures'))}",
          f"No filter at all: futures {fmt(c['no_filter'].get('futures'))}"]
    lp = c.get("loser_patterns") or []
    if lp:
        L += ["", "<b>Recurring weaknesses in losing trades</b> (statistically significant)"]
        for x in lp[:6]:
            L.append(f"• {e(x['pattern'])}: in {x['in_losers']:.0%} of losers vs {x['in_winners']:.0%} of winners; "
                     f"avg {x['avg_with']:+.2f}R when present vs {x['avg_without']:+.2f}R")
    s = V.get("safety")
    if s:
        L += ["", f"<b>Safety limits</b> (live auto-suspend): over the last {s['window']} trades, avg below {s['mean_p01']:+.2f}R "
                  f"or drawdown above {s['max_dd_p99']:.1f}R (each would happen by chance &lt;1% of the time)"]
    L += ["", "<i>Profitability is not claimed until live paper trading confirms these numbers.</i>"]
    return "\n".join(L)


def report_markdown(V):
    lines = [f"# Validation report - {V['generated_utc']} UTC", "", "## Verdicts", ""]
    lines += [f"- **{k}**: {v}" for k, v in V["verdicts"].items()]
    lines += ["", "## Full results (JSON)", "", "```json", json.dumps(V, indent=1, default=str)[:60000], "```"]
    return "\n".join(lines)


def save(V):
    d = STATE_DIR / "research"
    d.mkdir(parents=True, exist_ok=True)
    (d / "validation.json").write_text(json.dumps(V, indent=1, default=str))
    (d / "validation.md").write_text(report_markdown(V))
    if V.get("safety"):
        (d / "safety.json").write_text(json.dumps(V["safety"], indent=1))
