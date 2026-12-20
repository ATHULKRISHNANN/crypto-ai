"""Cycle 3 / H3-3: market-neutral combination of the credible features. Construction fixed in
research/hypotheses/H3-3.yaml BEFORE this file was run. DEVELOPMENT DATA ONLY (2019-2025) unless called
through holdout() in v3_holdout.py."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.edge import v2_common as C                     # noqa: E402
from tools.edge import v2_lowfreq as V                    # noqa: E402
from tools.edge import infra                               # noqa: E402
from tools.edge.v3_mnm import betas, CAP                   # noqa: E402

OUT = Path("docs/edge/v3")
DEV = ("2019-01-01", "2025-12-31")


def zs(x):
    return x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1).replace(0, np.nan), axis=0)


def combo_weights(D, B=None):
    B = betas(D) if B is None else B
    E = V.elig(D, 20) & D["funding"].notna()
    f7 = D["funding"].rolling(7, min_periods=5).sum()
    struct = D["close"] / D["close"].rolling(365, min_periods=200).max()
    parts = [zs((-D["vol"]).where(E)), zs((-f7).where(E)), zs(struct.where(E))]
    score = sum(parts) / 3
    score = score.where(sum(p.notna().astype(int) for p in parts) == 3)
    inv = (1 / D["vol"]).replace([np.inf, -np.inf], np.nan)
    idx, cols = D["close"].index, list(D["close"].columns)
    reb = V.rebal_mask(idx, 7)
    W = pd.DataFrame(0.0, index=idx, columns=cols)
    cur = pd.Series(0.0, index=cols)
    for t in idx:
        if reb.loc[t]:
            s = score.loc[t].dropna()
            w = pd.Series(0.0, index=cols)
            if len(s) >= 12:
                L, S = s.nlargest(5).index, s.nsmallest(5).index
                for leg, sign in ((L, 1), (S, -1)):
                    iv = inv.loc[t, leg].fillna(inv.loc[t].median())
                    w[leg] = sign * (iv / iv.sum() * 0.5).clip(upper=CAP)
                bt = B.loc[t]
                bl, bs = float((w[L] * bt[L]).sum()), float((-w[S] * bt[S]).sum())
                if np.isfinite(bl) and np.isfinite(bs) and bl > 0 and bs > 0:
                    a, b_ = 2 * bs / (bl + bs), 2 * bl / (bl + bs)
                    a, b_ = min(max(a, 0.5), 1.5), min(max(b_, 0.5), 1.5)
                    w = w.where(w <= 0, w * a).where(w >= 0, w * b_)
            cur = w
        W.loc[t] = cur
    return C.buffered(W, reb)


def main(root):
    D = V.load(root)
    D = {k: (v.loc[:DEV[1]] if isinstance(v, (pd.DataFrame, pd.Series)) else v) for k, v in D.items()}
    infra.assert_dev_only(D["close"].index)
    W = combo_weights(D)
    bt = V.run_bt(D, W)
    s = C.summarise(bt, DEV, D["btc_ret"])
    wf = C.sharpe(bt["net"].loc["2021-01-01":DEV[1]])
    s2x = C.sharpe(V.run_bt(D, W, 2.0)["net"].loc[DEV[0]:DEV[1]])
    trials = [r["sharpe"] for r in json.loads(Path("docs/edge/v3/mnm_dev.json").read_text())["grid"]]  # dispersion proxy
    dsr = C.deflated_sharpe(bt["net"].loc[DEV[0]:DEV[1]], trials, 332 + 95 + 32 + 60 + 33 + 1)
    passed = bool(s["sharpe"] > 0 and wf > 0 and s2x > 0)
    out = {"dev": s, "wf_2021_2025_sharpe": wf, "sharpe_2x": s2x, "deflated_sharpe_note": "single config; DSR uses cumulative trials and the H3-1 grid Sharpe dispersion", "dsr": dsr, "dev_pass": passed}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "combo_dev.json").write_text(json.dumps(out, indent=1, default=float))
    hf = Path("research/hypotheses/H3-3.yaml")
    h = yaml.safe_load(hf.read_text())
    h.update({"status": "holdout_candidate" if passed else "dev_failed",
              "dev": {"sharpe": round(s["sharpe"], 3), "wf_2021_2025": round(wf, 3), "sharpe_2x": round(s2x, 3),
                      "beta": round(s.get("beta", float("nan")), 3), "by_year": s["by_year"]}})
    hf.write_text(yaml.safe_dump(h, sort_keys=False))
    C.registry_replace("H3-3", [{"section": "H3-3", "strategy": "feature combo", "params": "fixed", "period": "dev2019-2025",
                        "sharpe": s["sharpe"], "gross_sharpe": s["gross_sharpe"], "sharpe_2x": s2x, "alpha_t": s.get("alpha_t"), "note": "cycle3 dev"}])
    infra.log_experiment("H3-3 feature combo dev", "PROTOCOL_v3", {"fixed": True}, {"sharpe": s["sharpe"], "wf": wf, "s2x": s2x}, ["spot_history"], "development")
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/hist")
