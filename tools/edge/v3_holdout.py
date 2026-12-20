"""Cycle 3 holdout: ONE evaluation per candidate on 2026-01-01..2026-11-30 (never touched by v1/v2/v3 searches).
K = number of candidates evaluated this cycle; Bonferroni alpha = 0.05 / K. Gates: PROTOCOL_v3 s7."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.edge import infra                                  # noqa: E402
from tools.edge import v2_common as C                         # noqa: E402
from tools.edge import v2_lowfreq as V                        # noqa: E402
from tools.edge.v3_mnm import betas, mnm                      # noqa: E402
from tools.edge.v3_features_combo import combo_weights        # noqa: E402

HO = infra.HOLDOUT
CORRECTION = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--correction=")), None)
OUT = Path("docs/edge/v3")


def evaluate(D, W, name):
    a, b = HO
    bt = V.run_bt(D, W)
    n = bt["net"].loc[a:b]
    s = C.summarise(bt, HO, D["btc_ret"])
    p = C.block_boot_p(n)
    s2 = C.sharpe(V.run_bt(D, W, 2.0)["net"].loc[a:b])
    pos = bt["pos"].loc[a:b]
    rv = (D["open"].shift(-1) / D["open"] - 1).loc[a:b]
    cc = (pos * rv.fillna(0)).sum()
    share = float(cc.max() / cc[cc > 0].sum()) if (cc > 0).any() and cc.sum() > 0 else float("nan")
    cum = n.cumsum()
    monthly = n.resample("ME").sum()
    return {"name": name, "days": int(n.notna().sum()), "net_sharpe": s["sharpe"], "gross_sharpe": s["gross_sharpe"],
            "net_return": float(n.sum()), "ann_vol": s["ann_vol"], "mdd": float((cum - cum.cummax()).min()),
            "p_boot_one_sided": p, "sharpe_2x": s2, "beta_btc": s.get("beta"), "alpha_t": s.get("alpha_t"),
            "max_coin_profit_share": share, "turnover_per_day": s["turnover_per_day"],
            "fees_slip_ann": s["fees_slip_ann"], "funding_ann": s["funding_ann"],
            "monthly_net": {str(k.date()): round(float(v), 4) for k, v in monthly.items()}}


def main(root):
    ok = ("holdout_candidate",) if not CORRECTION else ("rejected_holdout", "holdout_passed_pending_reproduction")
    cands = [h for h in ("H3-1", "H3-2", "H3-3")
             if yaml.safe_load(Path(f"research/hypotheses/{h}.yaml").read_text()).get("status") in ok]
    K = len(cands)
    alpha = 0.05 / K
    D = V.load(root)                                              # full history: lookbacks need 2025 data
    # keep prices through the next open after the holdout end: cutting at HO[1] made the engine treat every
    # position as delisted on the last day (2% slippage on the whole book). Metrics still stop at HO[1].
    end = pd.Timestamp(HO[1]) + pd.Timedelta(days=1)
    D = {k: (v.loc[:end] if isinstance(v, (pd.DataFrame, pd.Series)) else v) for k, v in D.items()}
    B = betas(D)
    results = {}
    for h in cands:
        if CORRECTION:
            entry = infra.holdout_correction(h, CORRECTION)       # same strategy, same gates, evaluator bug fixed
        else:
            entry = infra.holdout_guard(h)                        # refuses re-tests / unregistered / over budget
        spec = yaml.safe_load(Path(f"research/hypotheses/{h}.yaml").read_text())
        W = mnm(D, spec["selected"], B) if h == "H3-1" else combo_weights(D, B)
        r = evaluate(D, W, h)
        gates = {"net_sharpe>0": r["net_sharpe"] > 0,
                 f"p_one_sided<{alpha:.4f}": r["p_boot_one_sided"] < alpha,
                 "sharpe_2x>0": r["sharpe_2x"] > 0,
                 "coin_share<=30%": not np.isfinite(r["max_coin_profit_share"]) or r["max_coin_profit_share"] <= 0.30,
                 "|beta|<0.3": abs(r["beta_btc"]) < 0.3}
        r.update({"K": K, "alpha": alpha, "gates": gates, "verdict": "passed" if all(gates.values()) else "failed",
                  "guard": entry})
        results[h] = r
        hf = Path(f"research/hypotheses/{h}.yaml")
        spec["status"] = "holdout_passed_pending_reproduction" if r["verdict"] == "passed" else "rejected_holdout"
        if CORRECTION and "holdout" in spec:
            spec["holdout_before_correction"] = spec["holdout"]
        spec["holdout"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("monthly_net", "guard", "gates")}
        spec["holdout"]["gates"] = gates
        hf.write_text(yaml.safe_dump(spec, sort_keys=False))
        C.registry_replace(f"{h}-holdout", [{"section": f"{h}-holdout", "strategy": h, "period": "holdout2026",
                                             "sharpe": r["net_sharpe"], "gross_sharpe": r["gross_sharpe"], "p_boot": r["p_boot_one_sided"],
                                             "sharpe_2x": r["sharpe_2x"], "passed": r["verdict"], "note": f"K={K} alpha={alpha:.4f}"}])
        infra.log_experiment(f"{h} holdout", "PROTOCOL_v3", spec.get("selected", "fixed"), r, ["spot_history"], "holdout")
        print(json.dumps(r, indent=1, default=float))
    if CORRECTION:
        (OUT / "holdout_uncorrected.json").write_text((OUT / "holdout.json").read_text())
    (OUT / "holdout.json").write_text(json.dumps(results, indent=1, default=float))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "/home/claude/hist")
