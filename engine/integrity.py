"""Forward-test integrity.
1. Ledger hash chain: every shadow ledger must be append-only. On each run we verify that the first n lines
   recorded last time still hash to the stored value, then record the new length/hash (state/integrity.json).
   A violation is recorded (never silently repaired) and reported.
2. Frozen definitions: the code defining existing forward portfolios is pinned by hash in tests/test_integrity.py.
"""
import hashlib
import inspect
import json
from pathlib import Path

from .config import STATE_DIR

LEDGERS = ["portfolio_shadow.csv", "shadow_v2/daily.csv", "shadow_v2/orders.csv"]


def _prefix_hash(path, n):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            h.update(line)
    return h.hexdigest()


def check_and_update(state_dir=None):
    d = Path(state_dir or STATE_DIR)
    store = d / "integrity.json"
    rec = json.loads(store.read_text()) if store.exists() else {"ledgers": {}, "violations": []}
    out = []
    for name in LEDGERS:
        p = d / name
        if not p.exists():
            continue
        n_now = sum(1 for _ in open(p, "rb"))
        old = rec["ledgers"].get(name)
        if old:
            if n_now < old["lines"] or _prefix_hash(p, old["lines"]) != old["sha"]:
                v = {"ledger": name, "expected_lines": old["lines"], "now_lines": n_now, "detected": __import__("datetime").datetime.utcnow().isoformat()}
                rec["violations"].append(v)
                out.append(v)
        rec["ledgers"][name] = {"lines": n_now, "sha": _prefix_hash(p, n_now)}
    store.write_text(json.dumps(rec, indent=1))
    return out


def source_hash(obj):
    src = inspect.getsource(obj)
    return hashlib.sha256(src.encode()).hexdigest()[:16]
