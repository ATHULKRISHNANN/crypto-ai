"""Bounded research pipeline: hypothesis -> pre-registration -> development -> one-shot holdout -> reject or
isolated forward test -> report.  State lives in research/hypotheses/*.yaml, research/holdout_log.jsonl,
experiments/ledger.jsonl and strategies/registry.yaml.

  python tools/edge/pipeline.py status              cycle summary (budget used, every hypothesis, holdout log)
  python tools/edge/pipeline.py plan --sharpe 1.0   when enough NEW data exists for a powered holdout
  python tools/edge/pipeline.py new-cycle cycle4 --holdout-start YYYY-MM-DD --max-holdout 3
        refuses a holdout window that overlaps any data already used by an earlier search
"""
import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
HYP = ROOT / "research" / "hypotheses"
LOG = ROOT / "research" / "holdout_log.jsonl"
USED_THROUGH = "2026-11-30"          # every historical bar up to here has been used by v1-v3 searches/holdouts
FORWARD_START = "2026-12-21"


def status():
    budgets = sorted(HYP.glob("*_budget.yaml"))
    log = [json.loads(l) for l in LOG.read_text().splitlines()] if LOG.exists() else []
    for b in budgets:
        B = yaml.safe_load(b.read_text())
        used = [e for e in log if e["cycle"] == B["cycle"] and e.get("type", "evaluation") == "evaluation"]
        print(f"== {B['cycle']}  protocol {B['protocol']}  holdout {B['holdout']}  evaluations {len(used)}/{B['max_holdout_evaluations']}")
    for f in sorted(HYP.glob("H*.yaml")):
        h = yaml.safe_load(f.read_text())
        ho = h.get("holdout", {})
        extra = f"  holdout Sharpe {ho.get('net_sharpe')} p {ho.get('p_boot_one_sided')}" if ho else ""
        print(f"{h['id']:6s} {h['status']:38s} {h.get('title', '')[:60]}{extra}")
    for e in log:
        print("  log:", e.get("type", "evaluation"), e["hypothesis"], e["at"], e.get("reason", ""))


def plan(sharpe, alpha=0.05 / 3, power=0.8):
    from scipy.stats import norm
    years = ((norm.ppf(1 - alpha) + norm.ppf(power)) / sharpe) ** 2
    ready = pd.Timestamp(FORWARD_START) + pd.Timedelta(days=round(years * 365))
    print(f"For true net Sharpe {sharpe}: {years:.1f} years of NEW data for {power:.0%} power at alpha {alpha:.4f} "
          f"-> earliest powered holdout end {ready.date()} (forward data starts {FORWARD_START})")
    return ready


def new_cycle(name, holdout_start, max_holdout):
    if pd.Timestamp(holdout_start) <= pd.Timestamp(USED_THROUGH):
        raise SystemExit(f"refused: holdout must start after {USED_THROUGH} - earlier data was already searched")
    f = HYP / f"{name}_budget.yaml"
    if f.exists():
        raise SystemExit(f"{f} exists")
    f.write_text(yaml.safe_dump({"cycle": name, "protocol": f"docs/edge/PROTOCOL_{name}.md (write and commit first)",
                                 "max_holdout_evaluations": max_holdout, "holdout": [holdout_start, None],
                                 "development_end": USED_THROUGH}, sort_keys=False))
    print(f"created {f}; write the protocol and hypotheses, commit them, then develop")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("plan"); p.add_argument("--sharpe", type=float, default=1.0)
    p = sub.add_parser("new-cycle"); p.add_argument("name"); p.add_argument("--holdout-start", required=True); p.add_argument("--max-holdout", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "status":
        status()
    elif a.cmd == "plan":
        plan(a.sharpe)
    else:
        new_cycle(a.name, a.holdout_start, a.max_holdout)
