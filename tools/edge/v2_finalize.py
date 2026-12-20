"""PROTOCOL_v2 finalisation: Benjamini-Hochberg across EVERY v2 hypothesis evaluated on validation, then the
full gate list. Writes docs/edge/v2/verdicts.json and one evidence file per strategy
(docs/edge/v2/evidence/<id>.json, verdict passed|failed). The final 2026 test is run only for survivors."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.edge import v2_common as C                                  # noqa: E402

V2 = Path("docs/edge/v2")
DIRECTIONAL = {"A_pullback_1h_perp8", "B1_tsmom_ls", "B2_tsmom_long", "B4_volmanaged_ew10", "C4b_orderflow_ts", "C3_oi_price"}


def collect():
    fams = {}
    for f in sorted(V2.glob("lowfreq*.json")) + [V2 / "futures_families.json", V2 / "pullback_validation.json"]:
        if f.exists():
            for k, v in json.loads(f.read_text())["families"].items():
                fams[k] = v
    return fams


def gates(name, v, bh_ok):
    g = {
        "net_sharpe>0": v["sharpe"] > 0,
        "p_boot<0.05": v["p_boot"] < 0.05,
        "p_perm<0.05": v["p_perm"] < 0.05,
        "BH_FDR_q0.10": bool(bh_ok),
        "sharpe_2x_costs>0": v["sharpe_2x"] > 0,
        "positive_2024": (v["by_year"].get("2024", v["by_year"].get(2024, -1)) or -1) > 0,
        "positive_2025": (v["by_year"].get("2025", v["by_year"].get(2025, -1)) or -1) > 0,
        "coin_share<=30%": not (v.get("max_coin_profit_share") == v.get("max_coin_profit_share")) or v["max_coin_profit_share"] <= 0.30,
        "grid_val_positive>=50%": v["grid_val_positive"] >= 0.5,
    }
    if name in DIRECTIONAL:
        g["alpha_t_vs_BTC>2"] = (v.get("alpha_t") or 0) > 2
    return g


def main():
    fams = collect()
    tested = {k: v for k, v in fams.items() if v.get("validation")}
    names = list(tested)
    p = [max(tested[k]["validation"]["p_boot"], tested[k]["validation"]["p_perm"]) for k in names]
    ok = C.bh(p, 0.10)
    out = {"n_validated_hypotheses": len(names), "families": {}}
    (V2 / "evidence").mkdir(parents=True, exist_ok=True)
    for k, v in fams.items():
        if k in tested:
            g = gates(k, tested[k]["validation"], ok[names.index(k)])
            verdict = "passed" if all(g.values()) else "failed"
            failed = [x for x, y in g.items() if not y]
        else:
            g, verdict, failed = {}, "failed", ["stage 1 (development walk-forward / plateau)"]
        out["families"][k] = {"selected": v.get("selected"), "verdict": verdict, "failed_gates": failed, "gates": g}
        (V2 / "evidence" / f"{k}.json").write_text(json.dumps({"strategy": k, "verdict": verdict, "failed_gates": failed,
                                                               "selected": v.get("selected"), "validation": v.get("validation")},
                                                              indent=1, default=float))
    out["survivors"] = [k for k, v in out["families"].items() if v["verdict"] == "passed"]
    (V2 / "verdicts.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out["families"].items():
        print(f"{k:22s} {v['verdict']:7s} failed: {', '.join(v['failed_gates']) or '-'}")
    print("survivors:", out["survivors"] or "none")
    return out


if __name__ == "__main__":
    main()
