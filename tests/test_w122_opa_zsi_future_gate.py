"""Deterministic tests for declarative OPA Rego v1 ZSI future-prevention gate (W122)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_FILE = REPO_ROOT / "policy" / "zero_self_invention_future_gate.rego"
POLICY_TEST_FILE = REPO_ROOT / "policy" / "zero_self_invention_future_gate_test.rego"
RULE_FILE = REPO_ROOT / ".agents" / "rules" / "zero-self-invention-lanes.md"
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_w122_policy_and_lane_rule_invariants() -> None:
    _require(POLICY_FILE.is_file() and not POLICY_FILE.is_symlink(), "missing ZSI Rego policy")
    _require(POLICY_TEST_FILE.is_file() and not POLICY_TEST_FILE.is_symlink(), "missing Rego test")
    _require(RULE_FILE.is_file() and not RULE_FILE.is_symlink(), "missing ZSI lane rule")

    rule_bytes = RULE_FILE.read_bytes()
    _require(len(rule_bytes) <= 24_000, f"lane rule exceeds 24KB: {len(rule_bytes)}")
    rule_text = rule_bytes.decode("utf-8")
    _require("trigger: model_decision" in rule_text, "lane rule missing trigger frontmatter")
    _require("<!--" not in rule_text, "lane rule must not contain HTML comments")

    policy_text = POLICY_FILE.read_text(encoding="utf-8")
    _require(
        "package tier0.zero_self_invention" in policy_text,
        "policy must stay isolated from package live_surface",
    )

    risk_sha = hashlib.sha256((REPO_ROOT / "src/tier0_sota/risk.py").read_bytes()).hexdigest()
    _require(risk_sha == EXPECTED_RISK_SHA256, f"risk.py SHA-256 drifted: {risk_sha}")


def test_w122_live_upstream_map_passes_zsi_opa_gate() -> None:
    umap = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    reg = umap["self_invention_debt_register"]
    _require(reg["ratchet_cap"] <= 6, f"ratchet_cap exceeded 6: {reg['ratchet_cap']}")
    _require(
        len(reg["runners"]) <= reg["ratchet_cap"],
        f"active runners {len(reg['runners'])} > ratchet_cap {reg['ratchet_cap']}",
    )
    for retired in reg["retired_runners"]:
        _require(
            not (REPO_ROOT / retired["path"]).exists(),
            f"retired runner resurrected: {retired['path']}",
        )

    opa_bin = shutil.which("opa")
    if opa_bin is None:
        return

    payload = {
        "tracked_runtime_py": [p for p in umap["files"] if p.endswith(".py")],
        "upstream_map": umap,
        "risk_profile": {
            "max_stop_loss_pct": 0.0200,
            "unprotected_shares_count": 0,
            "live_execution_enabled": False,
            "flatten_first_auto_reverse": True,
            "require_per_symbol_evidence": True,
            "high_liquidity_gate_enabled": True,
            "live_to_sim_paper_compounding": True,
            "symbols": [{"symbol": "NVDA", "stage": "PAPER"}],
        },
        "endpoints": [],
        "bound_ports": [],
        "dependencies": ["nautilus_trader", "alpaca-py", "skfolio", "mapie", "z3-solver"],
    }
    proc = subprocess.run(
        [
            opa_bin,
            "eval",
            "--format",
            "json",
            "-d",
            str(POLICY_FILE),
            "-I",
            "data.tier0.zero_self_invention",
        ],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=False,
    )
    _require(proc.returncode == 0, f"OPA evaluation failed (rc={proc.returncode}): {proc.stderr}")
    out = json.loads(proc.stdout)
    val = out["result"][0]["expressions"][0]["value"]
    _require(val.get("deny") == [], f"OPA denied live upstream-map.toml: {val.get('deny')}")
    _require(val.get("allow") is True, f"OPA allow != True: {val}")
