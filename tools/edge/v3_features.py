"""Cycle 3 / section F: does each feature predict future returns on its own? (PROTOCOL_v3 s5)
Daily cross-sectional Spearman IC in the point-in-time top 20 (perp available), horizons 1/7/28 days,
Newey-West t (lags = horizon). Discovery 2019-2023 with BH q=0.05 over 33 tests; independent check 2024-2025.
Holdout data is never loaded (series cut at 2025-12-31)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.edge import v2_common as C                      # noqa: E402
from tools.edge import v2_futures as FU                    # noqa: E402
from tools.edge import infra                                # noqa: E402
from tools.edge.v3_mnm import betas                         # noqa: E402

OUT = Path("docs/edge/v3")
DISC = ("2019-01-01", "2023-12-31")
CHECK = ("2024-01-01", "2025-12-31")
H = (1, 7, 28)


def features(D):
    c, qv = D["close"], D["quote_volume"]
    B = betas(D)
    r28 = c / c.shift(28) - 1
    F = {
        "mom7": c / c.shift(7) - 1, "mom28": r28, "mom90": c / c.shift(90) - 1,
        "volume_change": qv.rolling(7).mean() / qv.rolling(90, min_periods=60).mean(),
        "volatility30": D["vol"],
        "funding7": D["funding"].rolling(7, min_periods=5).sum(),
        "oi_change7": D["oi"] / D["oi"].shift(7) - 1,
        "orderflow7": (2 * D["tb_quote"] / qv - 1).where(qv > 0).rolling(7).mean(),
        "premium7": D["premium"].rolling(7, min_periods=5).mean(),
        "rel_strength28": r28.sub(B.mul(r28["BTCUSDT"], axis=0)),
        "structure365": c / c.rolling(365, min_periods=200).max(),
    }
    corr = c.pct_change().rolling(90, min_periods=60).corr(c["BTCUSDT"].pct_change())
    return F, {"corr_btc90": corr}


def nw_t(x, lags):
    x = pd.Series(x).dropna().values
    n = len(x)
    if n < 50:
        return float("nan"), n
    e = x - x.mean()
    s = (e @ e) / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(s / n)), n


def ic_series(f, fwd, E):
    a = f.where(E).rank(axis=1)
    b = fwd.where(E & f.notna()).rank(axis=1)
    a = a.where(b.notna())
    n = a.notna().sum(axis=1)
    am, bm = a.sub(a.mean(axis=1), axis=0), b.sub(b.mean(axis=1), axis=0)
    ic = (am * bm).sum(axis=1) / np.sqrt((am ** 2).sum(axis=1) * (bm ** 2).sum(axis=1))
    return ic.where(n >= 8)


def main(spot_root, fut_root):
    from scipy.stats import norm
    D = FU.load(spot_root, fut_root)
    D = {k: (v.loc[:CHECK[1]] if isinstance(v, (pd.DataFrame, pd.Series)) and isinstance(v.index, pd.DatetimeIndex) else v) for k, v in D.items()}
    infra.assert_dev_only(D["close"].index)
    from tools.edge import v2_lowfreq as V
    E = V.elig(D, 20) & D["perp_open"].notna()
    po = D["perp_open"]
    F, diag = features(D)
    rows = []
    ics = {}
    for name, f in {**F, **diag}.items():
        for h in H:
            fwd = po.shift(-(1 + h)) / po.shift(-1) - 1
            ic = ic_series(f, fwd, E)
            ics[(name, h)] = ic
            r = {"feature": name, "horizon": h, "diagnostic": name in diag}
            for per, (a, b) in (("disc", DISC), ("check", CHECK)):
                x = ic.loc[a:b]
                t, n = nw_t(x, h)
                r.update({f"{per}_ic": float(x.mean()), f"{per}_t": t, f"{per}_n": n,
                          f"{per}_p": float(2 * (1 - norm.cdf(abs(t)))) if np.isfinite(t) else float("nan"),
                          f"{per}_ic_by_year": {int(y): round(float(g.mean()), 4) for y, g in x.groupby(x.index.year) if g.notna().sum() > 30}})
            rows.append(r)
    R = pd.DataFrame(rows)
    main_ = R[~R.diagnostic].copy()
    main_["bh_disc"] = C.bh(main_["disc_p"].values, 0.05)
    main_["credible"] = main_["bh_disc"] & (np.sign(main_["disc_ic"]) == np.sign(main_["check_ic"])) & (main_["check_p"] < 0.05)
    R = R.merge(main_[["feature", "horizon", "bh_disc", "credible"]], on=["feature", "horizon"], how="left")
    cred = main_[main_.credible]
    cred_feats = sorted(set(cred.feature))
    # pairwise correlation of credible features (pooled cross-sectional ranks, discovery period)
    corr = {}
    if len(cred_feats) > 1:
        ranks = {k: F[k].where(E).rank(axis=1, pct=True).loc[DISC[0]:DISC[1]].stack() for k in cred_feats}
        corr = pd.DataFrame(ranks).corr().round(3).to_dict()
    distinct = cred_feats
    if corr:
        cm = pd.DataFrame(corr)
        distinct = []
        for f_ in cred_feats:
            if all(abs(cm.loc[f_, g]) < 0.7 for g in distinct):
                distinct.append(f_)
    qualifies = len(distinct) >= 3
    out = {"tests": R.to_dict("records"), "credible": cred[["feature", "horizon", "disc_ic", "disc_t", "check_ic", "check_t"]].to_dict("records"),
           "credible_features": cred_feats, "distinct_credible_features": distinct, "credible_feature_corr": corr,
           "H3_3_qualifies": bool(qualifies), "ml_considered": bool(qualifies)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "features.json").write_text(json.dumps(out, indent=1, default=float))
    hf = Path("research/hypotheses/H3-3.yaml")
    h = yaml.safe_load(hf.read_text())
    h.update({"status": "registered_pending_build" if qualifies else "not_built",
              "feature_study": {"credible": cred_feats, "distinct": distinct}})
    hf.write_text(yaml.safe_dump(h, sort_keys=False))
    infra.log_experiment("F feature IC study", "PROTOCOL_v3", {"features": 11, "horizons": list(H)},
                         {"credible": cred_feats, "distinct": distinct, "qualifies": qualifies}, ["spot_history", "futures"], "development")
    pd.set_option("display.width", 220)
    print(R[["feature", "horizon", "disc_ic", "disc_t", "check_ic", "check_t", "bh_disc", "credible"]].round(4).to_string())
    print("credible:", cred_feats, "distinct:", distinct, "H3-3 qualifies:", qualifies)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/hist", sys.argv[2] if len(sys.argv) > 2 else "/home/claude/futdata")
