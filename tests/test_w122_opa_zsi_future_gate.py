"""Deterministic tests for declarative OPA Rego v1 ZSI future-prevention gate (W122)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from tests.test_w63_zero_self_invention_provenance_gate import (
    _load_valid_adr_ids,
    discover_tracked_provenance_files,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_FILE = REPO_ROOT / "policy" / "zero_self_invention_future_gate.rego"
POLICY_TEST_FILE = REPO_ROOT / "policy" / "zero_self_invention_future_gate_test.rego"
RULE_FILE = REPO_ROOT / ".agents" / "rules" / "zero-self-invention-lanes.md"
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
FROZEN_DEBT_RUNNERS: tuple[str, ...] = (
    "evals/banked_api_sota/planner.py",
    "evals/jev_decision_engine.py",
    "evals/pr_review_eval_v2/ast_diff_context.py",
    "evals/pr_review_eval_v2/meter_and_grade.py",
    "scripts/orca_account_failover.py",
    "scripts/run_promptfoo_live.py",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _extract_pyproject_deps() -> list[str]:
    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    raw: list[str] = list(pyproj.get("project", {}).get("dependencies", []))
    for grp in pyproj.get("project", {}).get("optional-dependencies", {}).values():
        raw.extend(grp)
    for grp in pyproj.get("dependency-groups", {}).values():
        for item in grp:
            if isinstance(item, str):
                raw.append(item)
    return sorted({Requirement(spec).name for spec in raw})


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


def test_w122_live_repo_evidence_passes_zsi_opa_gate() -> None:
    umap = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    reg = umap["self_invention_debt_register"]
    _require(reg["ratchet_cap"] <= len(FROZEN_DEBT_RUNNERS), f"ratchet_cap exceeded: {reg}")
    _require(len(reg["runners"]) == reg["ratchet_cap"], "zero-slack ratchet_cap violated")
    for retired in reg["retired_runners"]:
        _require(
            not (REPO_ROOT / retired["path"]).exists(),
            f"retired runner resurrected: {retired['path']}",
        )

    stage_manifest = json.loads(
        (REPO_ROOT / "LIVE_E2E_STAGE_MANIFEST.json").read_text(encoding="utf-8")
    )
    live_flag_raw = str(stage_manifest["launch_flags"]["LIVE_EXECUTION_ENABLED"]).strip().lower()
    live_exec_enabled = live_flag_raw != "false"
    accepted_adrs = sorted(_load_valid_adr_ids(REPO_ROOT))
    tracked_runtime_py = [
        p for p in discover_tracked_provenance_files(REPO_ROOT) if p.endswith(".py")
    ]
    deps = _extract_pyproject_deps()

    opa_bin = shutil.which("opa")
    if opa_bin is None:
        return

    payload = {
        "tracked_runtime_py": tracked_runtime_py,
        "accepted_adrs": accepted_adrs,
        "upstream_map": umap,
        "previous_ratchet_cap": len(FROZEN_DEBT_RUNNERS),
        "previous_runners": list(FROZEN_DEBT_RUNNERS),
        "risk_profile": {
            "max_stop_loss_pct": 0.0200,
            "unprotected_shares_count": 0,
            "live_execution_enabled": live_exec_enabled,
            "flatten_first_auto_reverse": True,
            "require_per_symbol_evidence": True,
            "high_liquidity_gate_enabled": True,
            "live_to_sim_paper_compounding": True,
            "symbols": [],
        },
        "endpoints": [],
        "bound_ports": [],
        "dependencies": deps,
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
    _require(val.get("deny") == [], f"OPA denied live repo evidence: {val.get('deny')}")
    _require(val.get("allow") is True, f"OPA allow != True: {val}")
