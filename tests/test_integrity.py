"""Forward-test integrity: the definitions of the running forward portfolios are frozen. If one of these tests
fails, a change touched code that the live forward tests depend on. Do NOT update the pinned hash to make it
pass: create a new strategy version (new id/version, new forward_start) and leave the old one running."""
import hashlib
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]


def fh(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()[:16]


def test_v1_daily_shadows_frozen():
    from engine import portfolio_shadow as PS
    assert hashlib.sha256(repr((PS.START, PS.STRATS)).encode()).hexdigest()[:16] == "5dc79b347e3a45da"
    assert fh("tools/edge/lab.py") == "f708b13982278359"
    assert fh("engine/portfolio_shadow.py") == "163e9cd1fbfe4314"


def test_b3_forward_shadow_frozen():
    from engine.integrity import source_hash
    from tools.edge import v2_common as C, v2_lowfreq as V
    assert source_hash(V.b3_xsmom) == "9c8b39ca2ce15552"
    assert source_hash(V.elig) == "ea1cdd15ad7993d4"
    assert source_hash(V.rebal_mask) == "9b62054c13c387ca"
    assert source_hash(V.ivol) == "dd9916f924093807"
    assert source_hash(C.buffered) == "50f9e0f66abbe1d4"
    assert fh("engine/shadow_v2.py") == "e0407af1c59c5ca0"
    reg = yaml.safe_load((ROOT / "strategies/registry.yaml").read_text())
    b3 = [s for s in reg["strategies"] if s["id"] == "B3_xsmom_neutral"][0]
    spec = {k: b3[k] for k in ("builder", "params", "order_type", "forward_start", "version")}
    assert hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16] == "00566fbee34ab54a"


def test_no_strategy_approved_and_no_real_money_code():
    from engine import lifecycle
    reg = lifecycle.load()
    assert not any(lifecycle.alerts_permitted(s["id"], reg) for s in reg["strategies"])
    for p in list((ROOT / "engine").glob("*.py")) + [ROOT / "main.py"]:
        src = p.read_text()
        for bad in ("create_order(", "create_market_order", "create_limit_order", "apiKey", "secret="):
            assert bad not in src, f"{p.name} contains {bad}: real-money trading must stay disabled"


def test_ledger_hash_chain_detects_rewrites(tmp_path):
    from engine.integrity import check_and_update
    (tmp_path / "shadow_v2").mkdir()
    led = tmp_path / "portfolio_shadow.csv"
    led.write_text("date,net\n2027-01-01,0.01\n")
    assert check_and_update(tmp_path) == []
    led.write_text("date,net\n2027-01-01,0.01\n2027-01-02,0.02\n")       # append: fine
    assert check_and_update(tmp_path) == []
    led.write_text("date,net\n2027-01-01,0.05\n2027-01-02,0.02\n")       # history rewritten
    v = check_and_update(tmp_path)
    assert v and v[0]["ledger"] == "portfolio_shadow.csv"


def test_holdout_guard_refuses_unregistered_and_repeat(tmp_path, monkeypatch):
    import pytest
    from tools.edge import infra
    monkeypatch.setattr(infra, "HOLDOUT_LOG", tmp_path / "log.jsonl")
    with pytest.raises(PermissionError):
        infra.holdout_guard("H-does-not-exist")
    (tmp_path / "log.jsonl").write_text(json.dumps({"cycle": "cycle3", "hypothesis": "H3-1"}) + "\n")
    with pytest.raises(PermissionError):
        infra.holdout_guard("H3-1")                                      # already evaluated -> no re-test


def test_fee_model_rejects_privileged_tiers():
    import pytest
    from engine import fees
    with pytest.raises(KeyError):
        fees.get("binance_vip9")
    assert all(s["taker"] >= 0.0004 for s in fees.SCHEDULES.values())     # retail taker tiers only
