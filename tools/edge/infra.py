"""Research infrastructure: dataset versioning, data-quality checks, experiment tracking, holdout guard.

  python tools/edge/infra.py manifest <name> <dir>     -> docs/edge/datasets/<name>.json (sha256 per file + version id)
  python tools/edge/infra.py dq <name> <dir> <freq>    -> docs/edge/datasets/<name>_dq.json
Experiment tracking: log_experiment(...) appends to experiments/ledger.jsonl with git commit, dataset versions,
environment and protocol id. The holdout guard refuses to release holdout data unless the hypothesis is
pre-registered in a committed file, the cycle budget is not exhausted and it was never evaluated before.
"""
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "docs" / "edge" / "datasets"
LEDGER = ROOT / "experiments" / "ledger.jsonl"
HYP = ROOT / "research" / "hypotheses"
HOLDOUT_LOG = ROOT / "research" / "holdout_log.jsonl"
HOLDOUT = ("2026-01-01", "2026-11-30")
DEV_END = "2025-12-31"


# ------------------------------------------------------------------ dataset versioning
def sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def manifest(name, d):
    d = Path(d)
    files = sorted(p for p in d.rglob("*") if p.is_file() and ".git" not in p.parts)
    entries = {str(p.relative_to(d)): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in files}
    version = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()[:16]
    commit = _git(["rev-parse", "HEAD"], cwd=d)
    m = {"dataset": name, "version": version, "source_commit": commit, "files": len(entries),
         "bytes": sum(e["bytes"] for e in entries.values()), "created": _now(), "entries": entries}
    DS.mkdir(parents=True, exist_ok=True)
    (DS / f"{name}.json").write_text(json.dumps(m, indent=0))
    return m


def dataset_version(name):
    p = DS / f"{name}.json"
    return json.loads(p.read_text())["version"] if p.exists() else None


# ------------------------------------------------------------------ data quality
def dq_frame(df, freq):
    out = {"rows": int(len(df))}
    if not len(df):
        return out
    idx = df.index
    out["first"], out["last"] = str(idx.min()), str(idx.max())
    out["duplicates"] = int(idx.duplicated().sum())
    out["non_monotonic"] = int((np.diff(idx.values.astype("int64")) <= 0).sum())
    full = pd.date_range(idx.min(), idx.max(), freq=freq)
    missing = full.difference(idx)
    out["missing_bars"] = int(len(missing))
    out["missing_pct"] = float(len(missing) / max(len(full), 1))
    if len(missing):
        s = pd.Series(1, index=missing)
        gaps = (s.index.to_series().diff() != pd.Timedelta(freq)).cumsum()
        g = s.groupby(gaps.values).apply(lambda x: (x.index.min(), len(x)))
        longest = max(g, key=lambda t: t[1])
        out["longest_gap"] = {"start": str(longest[0]), "bars": int(longest[1])}
    cols = {c for c in ("open", "high", "low", "close") if c in df.columns}
    if cols == {"open", "high", "low", "close"}:
        o, h, l, c = (df[k] for k in ("open", "high", "low", "close"))
        out["ohlc_violations"] = int(((l > np.minimum(o, c) * (1 + 1e-9)) | (h < np.maximum(o, c) * (1 - 1e-9)) | (l > h)).sum())
        out["non_positive_price"] = int(((df[list(cols)] <= 0).any(axis=1)).sum())
        r = np.log(c).diff().abs()
        lim = 0.5 if freq in ("1h", "1min", "1T") else 0.8
        out["extreme_returns"] = int((r > lim).sum())
        out["stale_runs_24"] = int((c.diff().eq(0).astype(int).groupby(c.diff().ne(0).cumsum()).cumsum() >= 24).sum())
    if "volume" in df.columns:
        out["negative_volume"] = int((df["volume"] < 0).sum())
        out["zero_volume_bars"] = int((df["volume"] == 0).sum())
    return out


def dq(name, d, freq, pattern="*.csv.gz"):
    rep = {"dataset": name, "freq": freq, "created": _now(), "symbols": {}}
    for f in sorted(Path(d).glob(pattern)):
        try:
            df = pd.read_csv(f, index_col=0, parse_dates=True)
            rep["symbols"][f.name.split(".")[0]] = dq_frame(df, freq)
        except Exception as e:
            rep["symbols"][f.name] = {"error": f"{type(e).__name__}: {e}"}
    S = rep["symbols"].values()
    rep["summary"] = {
        "symbols": len(rep["symbols"]),
        "with_duplicates": sum(1 for s in S if s.get("duplicates")),
        "with_ohlc_violations": sum(1 for s in S if s.get("ohlc_violations")),
        "with_non_positive": sum(1 for s in S if s.get("non_positive_price")),
        "with_missing_gt_1pct": sum(1 for s in S if s.get("missing_pct", 0) > 0.01),
        "extreme_return_bars": sum(s.get("extreme_returns", 0) for s in S),
        "errors": sum(1 for s in S if "error" in s),
    }
    DS.mkdir(parents=True, exist_ok=True)
    (DS / f"{name}_dq.json").write_text(json.dumps(rep, indent=0, default=str))
    return rep


# ------------------------------------------------------------------ experiment tracking
def _git(args, cwd=ROOT):
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def environment():
    import importlib
    pk = {}
    for m in ("numpy", "pandas", "scipy", "numba", "yaml"):
        try:
            pk[m] = importlib.import_module(m).__version__
        except Exception:
            pk[m] = None
    return {"python": platform.python_version(), "packages": pk}


def log_experiment(name, protocol, params, metrics, datasets, stage, note=""):
    rec = {"at": _now(), "experiment": name, "protocol": protocol, "stage": stage, "params": params,
           "metrics": metrics, "datasets": {d: dataset_version(d) for d in datasets},
           "git_commit": _git(["rev-parse", "HEAD"]), "dirty": bool(_git(["status", "--porcelain"])),
           "env": environment(), "note": note}
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(rec, default=float) + "\n")
    return rec


# ------------------------------------------------------------------ holdout guard / budget
def holdout_guard(hyp_id, cycle="cycle3"):
    """Raise unless hyp_id may touch the holdout now. Records the evaluation (one shot)."""
    import yaml
    hf = HYP / f"{hyp_id}.yaml"
    if not hf.exists():
        raise PermissionError(f"{hyp_id}: not pre-registered ({hf})")
    committed = _git(["log", "--format=%H %cI", "--", str(hf.relative_to(ROOT))])
    if not committed:
        raise PermissionError(f"{hyp_id}: registration file is not committed")
    if _git(["status", "--porcelain", "--", str(hf.relative_to(ROOT))]):
        raise PermissionError(f"{hyp_id}: registration changed since commit - re-register in a new cycle")
    budget = yaml.safe_load((HYP / f"{cycle}_budget.yaml").read_text())
    log = [json.loads(l) for l in HOLDOUT_LOG.read_text().splitlines()] if HOLDOUT_LOG.exists() else []
    if any(e["hypothesis"] == hyp_id for e in log):  # evaluations and corrections both block a fresh test
        raise PermissionError(f"{hyp_id}: holdout already evaluated - no re-tests")
    used = sum(1 for e in log if e["cycle"] == cycle and e.get("type", "evaluation") == "evaluation")
    if used >= budget["max_holdout_evaluations"]:
        raise PermissionError(f"{cycle}: holdout budget exhausted ({used})")
    spec = yaml.safe_load(hf.read_text())
    if spec.get("status") != "holdout_candidate":
        raise PermissionError(f"{hyp_id}: did not pass the development stage")
    entry = {"at": _now(), "cycle": cycle, "hypothesis": hyp_id, "registration_commit": committed.split()[0],
             "evaluation_index": used + 1, "max": budget["max_holdout_evaluations"]}
    HOLDOUT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with HOLDOUT_LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def holdout_correction(hyp_id, reason, cycle="cycle3"):
    """Re-evaluate an ALREADY evaluated hypothesis only to fix an evaluator bug (strategy and gates unchanged).
    Logged as a correction, never counted as a new evaluation; the earlier result is kept alongside."""
    log = [json.loads(l) for l in HOLDOUT_LOG.read_text().splitlines()] if HOLDOUT_LOG.exists() else []
    if not any(e["hypothesis"] == hyp_id and e.get("type", "evaluation") == "evaluation" for e in log):
        raise PermissionError(f"{hyp_id}: nothing to correct - never evaluated")
    entry = {"at": _now(), "cycle": cycle, "hypothesis": hyp_id, "type": "correction", "reason": reason,
             "git_commit": _git(["rev-parse", "HEAD"])}
    with HOLDOUT_LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def assert_dev_only(index):
    """Called by development code: fail loudly if any holdout/forward timestamp leaks into a decision."""
    mx = pd.Timestamp(pd.Index(index).max())
    if mx > pd.Timestamp(DEV_END) + pd.Timedelta(hours=23, minutes=59):
        raise AssertionError(f"development data reaches {mx} (> {DEV_END})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "manifest":
        m = manifest(sys.argv[2], sys.argv[3])
        print(m["dataset"], m["version"], m["files"], m["bytes"])
    elif cmd == "dq":
        print(json.dumps(dq(sys.argv[2], sys.argv[3], sys.argv[4])["summary"]))
