"""Strategy lifecycle: discover -> develop -> validate -> forward-test -> (human) approve -> monitor -> retire.

The registry (strategies/registry.yaml) is the single source of truth. Rules enforced in code:
  * Automated code may only move a strategy DOWN (to `suspended` / `retired`) - never up to `approved`.
  * `approved` needs: status `forward_testing`, a validation evidence file whose verdict is `passed`, at least
    `min_forward_days` of shadow history, and a named human (`--approved-by`). Only the CLI does this.
  * Trade alerts for a strategy are allowed only if alerts_permitted() is True, which re-checks all of it.
CLI:  python -m engine.lifecycle status
      python -m engine.lifecycle set <id> <status> --evidence <path> [--note ...]
      python -m engine.lifecycle approve <id> --approved-by "<your name>"      (human only)
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "strategies" / "registry.yaml"
STATUSES = ["discovered", "dev_passed", "dev_failed", "validated", "validation_failed", "forward_testing",
            "approved", "suspended", "retired"]
UP_ALLOWED = {                      # manual/research transitions (never to approved except via approve())
    "discovered": {"dev_passed", "dev_failed", "retired"},
    "dev_passed": {"validated", "validation_failed", "forward_testing", "retired"},
    "dev_failed": {"retired"},
    "validated": {"forward_testing", "retired"},
    "validation_failed": {"forward_testing", "retired"},    # paper-only tracking of a failed idea is allowed
    "forward_testing": {"suspended", "retired"},
    "approved": {"suspended", "retired"},
    "suspended": {"forward_testing", "retired"},
    "retired": set(),
}
MIN_FORWARD_DAYS = 90


def load(path=REGISTRY):
    if not Path(path).exists():
        return {"strategies": []}
    return yaml.safe_load(Path(path).read_text()) or {"strategies": []}


def save(reg, path=REGISTRY):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(reg, sort_keys=False, allow_unicode=True))


def get(reg, sid):
    for s in reg["strategies"]:
        if s["id"] == sid:
            return s
    raise KeyError(sid)


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def set_status(reg, sid, status, evidence=None, note=None):
    s = get(reg, sid)
    if status == "approved":
        raise PermissionError("use approve() - approval needs a named human and full evidence")
    if status not in UP_ALLOWED.get(s["status"], set()):
        raise ValueError(f"{sid}: {s['status']} -> {status} is not an allowed transition")
    if status == "validated":
        v = _validation(evidence)
        if v.get("verdict") != "passed":
            raise ValueError(f"{sid}: evidence {evidence} does not show a passed validation")
    s.setdefault("history", []).append({"at": _now(), "from": s["status"], "to": status,
                                        "evidence": evidence, "note": note})
    s["status"] = status
    if status in ("suspended", "retired"):
        s["approval"] = {"approved_by": None, "approved_at": None}
    return s


def suspend(reg, sid, reason):
    """The only automatic transition: downwards. Used by monitoring when live behaviour breaks expectations."""
    s = get(reg, sid)
    if s["status"] in ("forward_testing", "approved"):
        set_status(reg, sid, "suspended", note=f"auto: {reason}")
    return s


def _validation(evidence):
    if not evidence or not Path(evidence).exists():
        return {}
    try:
        return json.loads(Path(evidence).read_text())
    except Exception:
        return {}


def forward_days(sid, ledger):
    import pandas as pd
    if not Path(ledger).exists():
        return 0
    d = pd.read_csv(ledger)
    return int(d.loc[d["strategy_id"] == sid, "date"].nunique()) if len(d) else 0


def forward_evidence(sid, ledger, block=7, n=2000, seed=11):
    """Forward (shadow) record: days, net Sharpe and one-sided block-bootstrap p that mean daily net > 0."""
    import numpy as np
    import pandas as pd
    if not Path(ledger).exists():
        return {"days": 0, "sharpe": float("nan"), "p": 1.0}
    d = pd.read_csv(ledger)
    if "net" not in d.columns:
        return {"days": 0, "sharpe": float("nan"), "p": 1.0}
    x = d.loc[d["strategy_id"] == sid].groupby("date")["net"].sum().astype(float).values
    if len(x) < 3 * block or x.std() == 0:
        return {"days": int(len(x)), "sharpe": float("nan"), "p": 1.0}
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(x) / block))
    idx = (rng.integers(0, len(x) - block, size=(n, nb))[:, :, None] + np.arange(block)).reshape(n, -1)[:, :len(x)]
    p = float(((x[idx].mean(axis=1) - x.mean()) >= x.mean()).mean())
    return {"days": int(len(x)), "sharpe": float(x.mean() / x.std() * np.sqrt(365)), "p": p}


FORWARD_P = 0.05


def approve(reg, sid, approved_by, ledger, evidence=None):
    s = get(reg, sid)
    if not approved_by or not str(approved_by).strip():
        raise PermissionError("approval needs a named human (--approved-by)")
    if s["status"] != "forward_testing":
        raise ValueError(f"{sid}: only a forward-testing strategy can be approved (is {s['status']})")
    ev = evidence or s.get("validation_evidence")
    if _validation(ev).get("verdict") != "passed":
        raise ValueError(f"{sid}: no passed independent validation on file ({ev})")
    if not s.get("validated_independently"):
        raise ValueError(f"{sid}: validation has not been independently reproduced")
    days = forward_days(sid, ledger)
    if days < MIN_FORWARD_DAYS:
        raise ValueError(f"{sid}: only {days} forward-test days (< {MIN_FORWARD_DAYS})")
    fe = forward_evidence(sid, ledger)
    if not (fe["sharpe"] > 0 and fe["p"] < FORWARD_P):
        raise ValueError(f"{sid}: forward record not statistically credible (Sharpe {fe['sharpe']:.2f}, p {fe['p']:.3f})")
    s.setdefault("history", []).append({"at": _now(), "from": s["status"], "to": "approved",
                                        "evidence": ev, "note": f"approved by {approved_by}"})
    s["status"] = "approved"
    s["approval"] = {"approved_by": str(approved_by).strip(), "approved_at": _now()}
    return s


def alerts_permitted(sid, reg=None, ledger=None):
    """True only for a human-approved strategy that still meets every condition. Default: False."""
    try:
        reg = reg or load()
        s = get(reg, sid)
    except Exception:
        return False
    a = s.get("approval") or {}
    if s.get("status") != "approved" or not a.get("approved_by") or not a.get("approved_at"):
        return False
    if _validation(s.get("validation_evidence")).get("verdict") != "passed" or not s.get("validated_independently"):
        return False
    if ledger is not None:
        fe = forward_evidence(sid, ledger)
        if fe["days"] < MIN_FORWARD_DAYS or not (fe["sharpe"] > 0 and fe["p"] < FORWARD_P):
            return False
    return True


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("set")
    p.add_argument("id")
    p.add_argument("status", choices=[s for s in STATUSES if s != "approved"])
    p.add_argument("--evidence")
    p.add_argument("--note")
    p = sub.add_parser("approve")
    p.add_argument("id")
    p.add_argument("--approved-by", required=True)
    p.add_argument("--ledger", default="state/shadow_v2/daily.csv")
    a = ap.parse_args(argv)
    reg = load()
    if a.cmd == "status":
        for s in reg["strategies"]:
            print(f"{s['id']:28s} v{s.get('version', 1)}  {s['status']:18s} alerts={'ON' if alerts_permitted(s['id'], reg) else 'off'}  {s.get('summary', '')}")
        return
    if a.cmd == "set":
        set_status(reg, a.id, a.status, a.evidence, a.note)
    else:
        approve(reg, a.id, a.approved_by, a.ledger)
    save(reg)
    print(f"{a.id}: now {get(reg, a.id)['status']}")


if __name__ == "__main__":
    sys.exit(main())
