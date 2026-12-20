"""Offline unit and negative-control tests for Wave 27 lane-upstream SOTA wiring."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from evals.lane_upstream_wiring.verify_lane_wiring import (
    CONTRACT_SCHEMA,
    IMMUTABLE_RISK_RELPATH,
    IMMUTABLE_RISK_SHA256,
    ContractValidationError,
    load_contract,
    main,
    resolve_lanes_for_files,
    scan_value_for_prohibited_patterns,
    validate_contract_dict,
    verify_contract_parity,
)
from jsonschema import Draft202012Validator, FormatChecker

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_contract_schema_and_full_repo_parity() -> None:
    """Contract validates against live lockfiles, manifests, layers, and risk.py SHA-256."""
    raw, lanes = load_contract()
    assert raw["schema"] == CONTRACT_SCHEMA
    assert set(lanes) == {
        "harness_agentic_loop",
        "eval_and_durable_agent",
        "trading_execution_and_risk",
        "trading_research_backtest_falsification",
        "tradingview_and_cockpit",
        "cross_repo_org_governance",
    }

    parity = verify_contract_parity(
        contract_raw=raw,
        repo_root=REPO_ROOT,
        now_utc=datetime(2026, 12, 16, 5, 0, tzinfo=UTC),
        strict_cooldowns=True,
    )
    assert parity["ok"] is True
    assert parity["lanes_count"] == 6
    assert parity["checked_upstreams"] >= 60
    assert parity["checked_files"] >= 300
    assert parity["risk_kernel_sha256"] == IMMUTABLE_RISK_SHA256
    assert set(parity["active_layers_covered"]) == {f"L{i}" for i in range(11)}
    assert parity["ready_for_promotion"] == []

    actual_risk_sha = hashlib.sha256((REPO_ROOT / IMMUTABLE_RISK_RELPATH).read_bytes()).hexdigest()
    assert actual_risk_sha == IMMUTABLE_RISK_SHA256


def test_structured_cooldown_holds_and_org_seal_rules(tmp_path: Path) -> None:
    """Structured cooldown holds evaluate accurately against injectable UTC clocks."""
    raw, lanes = load_contract()
    rules = raw["global_clean_merge_gate_rules"]
    assert rules["opposite_family_adversarial_review_required"] is True
    assert rules["max_p0_findings"] == 0
    assert rules["max_p1_findings"] == 0
    assert rules["forbid_admin_bypass"] is True
    assert rules["forbid_no_verify"] is True
    assert rules["require_squash_delete_branch"] is True
    assert rules["dot_github_org_seal_lock"]["org_repo"] == "native-agent-stack/.github"
    assert rules["dot_github_org_seal_lock"]["status"] == "retired_legacy_org_pending_archive"
    assert rules["dot_github_org_seal_lock"]["write_locked"] is True
    assert rules["dot_github_org_seal_lock"]["seal_reference"] == "msg_b5659d23366f"
    assert "native-agent-stack/.github" in rules["dot_github_org_seal_lock"]["policy"]
    assert "dot_github_head_sha" not in raw["baseline_refs"]
    active_sovereign_repos = {"noesis", "mac_sota_ecosystem", "agy_sota_convergence"}
    for lane_id, lane in lanes.items():
        assert "dot_github" not in lane.cross_repo_alignments, lane_id
        assert set(lane.cross_repo_alignments) <= active_sovereign_repos, lane_id

    # Negative controls: retired dot_github must stay write-locked and absent from active lanes.
    reintroduced_dot_github: dict[str, Any] = copy.deepcopy(raw)
    reintroduced_dot_github["lanes"]["cross_repo_org_governance"]["cross_repo_alignments"][
        "dot_github"
    ] = ["ECOSYSTEM_ORG_MANIFEST.json"]
    with pytest.raises(ContractValidationError, match="not an active sovereign repo"):
        validate_contract_dict(reintroduced_dot_github)

    unretired_lock: dict[str, Any] = copy.deepcopy(raw)
    unretired_lock["global_clean_merge_gate_rules"]["dot_github_org_seal_lock"]["status"] = "active"
    with pytest.raises(ContractValidationError, match="dot_github_org_seal_lock.status"):
        validate_contract_dict(unretired_lock)

    malformed_lock_status: dict[str, Any] = copy.deepcopy(raw)
    malformed_lock_status["global_clean_merge_gate_rules"]["dot_github_org_seal_lock"][
        "status"
    ] = {}
    with pytest.raises(ContractValidationError, match="dot_github_org_seal_lock.status"):
        validate_contract_dict(malformed_lock_status)

    retired_upstream_url: dict[str, Any] = copy.deepcopy(raw)
    retired_upstream_url["lanes"]["cross_repo_org_governance"]["upstream_repos"][0][
        "upstream_repo_url"
    ] = "https://github.com/native-agent-stack/.github"
    with pytest.raises(ContractValidationError, match="must not reference retired"):
        validate_contract_dict(retired_upstream_url)

    retired_upstream_wf: dict[str, Any] = copy.deepcopy(raw)
    retired_upstream_wf["lanes"]["cross_repo_org_governance"]["upstream_repos"][0][
        "native_workflow"
    ] = "uses: native-agent-stack/.github/.github/workflows/reusable-sota-gate.yml@868a03f"
    with pytest.raises(ContractValidationError, match="must not reference retired"):
        validate_contract_dict(retired_upstream_wf)

    unlocked_dot_github: dict[str, Any] = copy.deepcopy(raw)
    unlocked_dot_github["global_clean_merge_gate_rules"]["dot_github_org_seal_lock"][
        "write_locked"
    ] = False
    with pytest.raises(ContractValidationError, match="write_locked must be true"):
        validate_contract_dict(unlocked_dot_github)

    assert "weekly_cap_model" not in rules["targeted_selective_claude"]
    assert "fable" not in json.dumps(rules).lower()

    eval_repos = {u.name: u for u in lanes["eval_and_durable_agent"].upstream_repos}
    assert eval_repos["inspect-ai"].pinned_version == "0.3.297"
    assert eval_repos["inspect-ai"].cooldown_hold is None
    assert eval_repos["mlflow"].pinned_version == "3.18.1"
    assert eval_repos["mlflow"].cooldown_hold is None
    assert main(["--check", "--now", "2026-12-17T15:30:00Z", "--strict-cooldowns"]) == 0

    # Exercise injectable-clock cooldown_hold evaluation on a synthetic deepcopy fixture.
    synthetic: dict[str, Any] = copy.deepcopy(raw)
    for repo in synthetic["lanes"]["eval_and_durable_agent"]["upstream_repos"]:
        if repo["name"] == "inspect-ai":
            repo["cooldown_hold"] = {
                "target_version": "0.3.298",
                "clears_at_utc": "2026-12-23T15:46:00Z",
                "advisory": "synthetic-inspect-ai-cooldown-check",
                "restriction": "Hold until 7-day release cooldown clears.",
            }
        elif repo["name"] == "mlflow":
            repo["cooldown_hold"] = {
                "target_version": "3.18.2",
                "clears_at_utc": "2026-12-24T07:11:00Z",
                "advisory": "synthetic-mlflow-cooldown-check",
                "restriction": "Hold until 7-day release cooldown clears.",
            }

    # At 2026-12-23T20:00Z, inspect-ai 0.3.298 has cleared while mlflow 3.18.2 remains in cooldown.
    midday = verify_contract_parity(
        contract_raw=synthetic,
        repo_root=REPO_ROOT,
        now_utc=datetime(2026, 12, 23, 20, 0, tzinfo=UTC),
        strict_cooldowns=False,
    )
    holds_by_pkg = {item["package"]: item["status"] for item in midday["cooldown_holds"]}
    assert holds_by_pkg == {"inspect-ai": "ready_for_promotion", "mlflow": "active_hold"}
    assert len(midday["ready_for_promotion"]) == 1

    with pytest.raises(ContractValidationError, match="pending promotion PR"):
        verify_contract_parity(
            contract_raw=synthetic,
            repo_root=REPO_ROOT,
            now_utc=datetime(2026, 12, 23, 20, 0, tzinfo=UTC),
            strict_cooldowns=True,
        )

    synthetic_path = tmp_path / "synthetic_contract.json"
    synthetic_path.write_text(json.dumps(synthetic, indent=2), encoding="utf-8")
    assert (
        main(
            [
                "--contract",
                str(synthetic_path),
                "--check",
                "--now",
                "2026-12-24T12:00:00Z",
                "--strict-cooldowns",
            ]
        )
        == 1
    )


def test_resolve_lanes_for_files_and_cross_lane_workload_firewall() -> None:
    """PR changed-file resolution maps surfaces and suppresses workloads on mixed trading PRs."""
    eval_only = resolve_lanes_for_files(
        ["evals/edgar_catalyst_workflow.py", "evals/banked_api_pool_ledger.py"]
    )
    assert eval_only.matched_lanes == ("eval_and_durable_agent",)
    assert "edgar_catalyst" in eval_only.allowed_banked_api_pool_workloads
    assert "promptfoo_regression" in eval_only.allowed_banked_api_pool_workloads

    # Mixing any trading or cockpit file with eval files must revoke banked-API LLM workloads.
    mixed = resolve_lanes_for_files(
        [
            ".claude/settings.json",
            "scripts/sync_manifest.py",
            "evals/edgar_catalyst_workflow.py",
            "src/tier0_sota/engine.py",
            "src/tier0_sota/live/execution.py",
            "src/tier0_sota/research.py",
            "src/tier0_sota/discovery.py",
            "src/tier0_sota/tv/bridge.py",
            "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine",
            "src/tier0_sota/openbb_backend/main.py",
            ".github/workflows/ci.yml",
            "tests/test_wave27_lane_upstream_wiring.py",
        ]
    )
    assert mixed.clean_merge_eligible is True
    assert mixed.risk_kernel_touched is False
    assert mixed.unmapped_files == ()
    assert mixed.allowed_banked_api_pool_workloads == ()
    assert mixed.file_to_lanes[".claude/settings.json"] == ["harness_agentic_loop"]
    assert mixed.file_to_lanes["src/tier0_sota/engine.py"] == ["trading_execution_and_risk"]
    assert mixed.file_to_lanes["src/tier0_sota/research.py"] == [
        "trading_research_backtest_falsification"
    ]
    assert mixed.file_to_lanes["src/tier0_sota/tv/bridge.py"] == ["tradingview_and_cockpit"]
    assert mixed.file_to_lanes["pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine"] == [
        "tradingview_and_cockpit"
    ]
    assert mixed.file_to_lanes[".github/workflows/ci.yml"] == ["cross_repo_org_governance"]


def test_trading_and_cockpit_lanes_forbid_banked_llm_workloads() -> None:
    """Trading and TradingView/cockpit lanes authorize zero LLM workloads; mutation fails."""
    raw, _ = load_contract()
    trading_res = resolve_lanes_for_files(
        ["src/tier0_sota/engine.py", "src/tier0_sota/tv/bridge.py"]
    )
    assert trading_res.allowed_banked_api_pool_workloads == ()

    mutated: dict[str, Any] = copy.deepcopy(raw)
    mutated["lanes"]["trading_execution_and_risk"]["allowed_banked_api_pool_workloads"] = [
        "sec_catalyst"
    ]
    with pytest.raises(ContractValidationError, match="must not authorize banked-API LLM"):
        validate_contract_dict(mutated)


@pytest.mark.parametrize(
    "legacy_model",
    [
        "gemini-2.5-pro",
        "gemini-2.0-flash",
        "gemini-1.5-pro",
        "gemini-3-pro",
        "gpt-6.2",
        "gpt-4o",
        "gpt4o",
        "gpt-5.4",
        "claude-4-sonnet",
        "anthropic.claude-3-5-sonnet",
        "us.anthropic.claude-opus-4-1",
        "o3-mini",
        "o3",
        "o1",
    ],
)
def test_negative_control_rejects_legacy_models_values_and_keys(
    legacy_model: str, tmp_path: Path
) -> None:
    """Legacy and provider-qualified models fail in contract, keys, and CLI payload checks."""
    raw, _ = load_contract()
    mutated: dict[str, Any] = copy.deepcopy(raw)
    mutated["lanes"]["harness_agentic_loop"]["upstream_repos"][0]["native_workflow"] = (
        f"model={legacy_model}"
    )
    with pytest.raises(ContractValidationError, match="legacy_model"):
        validate_contract_dict(mutated)

    # Mapping keys must also be scanned and --check-payload must not skip 'prohibited_patterns'.
    assert scan_value_for_prohibited_patterns(
        {legacy_model: True}, prohibited=raw["prohibited_patterns"]
    )
    nested_bypass = tmp_path / "payload_bypass.json"
    nested_bypass.write_text(
        json.dumps({"prohibited_patterns": {"model": legacy_model}}), encoding="utf-8"
    )
    assert main(["--check-payload", str(nested_bypass)]) == 1


@pytest.mark.parametrize(
    "banned_token",
    [
        "OMC",
        "omc",
        "OMX",
        "omx",
        "OMO",
        "omo",
        "oh-my-claudecode",
        "OpenClaw",
        "BMAD-METHOD",
        "yfinance",
        "backtrader",
        "mlfinlab",
        "ta-lib",
        "wandb",
        "bandit",
        "mkdocs",
    ],
)
def test_negative_control_rejects_banned_wrappers_and_excluded_pkgs(banned_token: str) -> None:
    """Case-insensitive banned wrapper tokens & excluded packages fail without false positives."""
    raw, _ = load_contract()
    prohibited = raw["prohibited_patterns"]

    assert (
        scan_value_for_prohibited_patterns(
            {"file": "evals/live_promotion.qnt", "note": "autonomous momentum dashboard"},
            prohibited=prohibited,
        )
        == []
    )

    mutated: dict[str, Any] = copy.deepcopy(raw)
    mutated["lanes"]["harness_agentic_loop"]["upstream_repos"][0]["native_workflow"] = (
        f"uses {banned_token} plugin"
    )
    with pytest.raises(ContractValidationError, match="prohibited patterns"):
        validate_contract_dict(mutated)

    # Lowercase wrapper file paths (e.g. .omc/hook.py) and banned package shims must fail.
    if banned_token in {"omc", "omx", "omo"}:
        with pytest.raises(ContractValidationError, match="banned_wrapper"):
            resolve_lanes_for_files([f".{banned_token}/hook.py"])

    # Shadow module path + PEP 503 separators + attribute invocation must all be caught.
    with pytest.raises(ContractValidationError, match="banned_package"):
        resolve_lanes_for_files(["src/tier0_sota/tv/yfinance.py"])
    assert scan_value_for_prohibited_patterns({"pkg": "zipline_reloaded"}, prohibited=prohibited)
    assert scan_value_for_prohibited_patterns(
        {"code": "yfinance.download('NVDA')"}, prohibited=prohibited
    )
    assert scan_value_for_prohibited_patterns({"code": "ta_lib.RSI"}, prohibited=prohibited)
    # Normal config path containing 'pre-commit' prefix inside hyphenated filename stays valid.
    assert resolve_lanes_for_files([".pre-commit-config.yaml"]).clean_merge_eligible is True


@pytest.mark.parametrize("bad_version", ["", "latest", "main", "HEAD", ">1", ">=1.0.0", "v5", "*"])
def test_negative_control_rejects_unpinned_upstream_versions(bad_version: str) -> None:
    """Non-semver / unpinned version strings fail positive pin regex validation."""
    raw, _ = load_contract()
    mutated: dict[str, Any] = copy.deepcopy(raw)
    mutated["lanes"]["eval_and_durable_agent"]["upstream_repos"][0]["pinned_version"] = bad_version
    with pytest.raises(ContractValidationError):
        validate_contract_dict(mutated)


@pytest.mark.parametrize("bad_url", ["", "http://github.com/stanfordnlp/dspy", "not-a-url"])
def test_negative_control_rejects_missing_or_insecure_upstream_url(bad_url: str) -> None:
    """Missing or non-HTTPS upstream repository URLs fail schema validation."""
    raw, _ = load_contract()
    mutated: dict[str, Any] = copy.deepcopy(raw)
    mutated["lanes"]["eval_and_durable_agent"]["upstream_repos"][0]["upstream_repo_url"] = bad_url
    with pytest.raises(ContractValidationError):
        validate_contract_dict(mutated)


def test_negative_control_rejects_floor_neutering_and_schema_hardening_bypasses(
    tmp_path: Path,
) -> None:
    """Neutering floors, passing False for 0 ints, layer drift, or duplicate keys fail closed."""
    raw, _ = load_contract()

    # Empty prohibited_patterns list or neutered/invalid legacy_model_regexes is rejected.
    no_wrappers = copy.deepcopy(raw)
    no_wrappers["prohibited_patterns"]["banned_wrapper_tokens"] = []
    with pytest.raises(ContractValidationError):
        validate_contract_dict(no_wrappers)

    no_legacy_rxs = copy.deepcopy(raw)
    no_legacy_rxs["prohibited_patterns"]["legacy_model_regexes"] = []
    with pytest.raises(ContractValidationError, match="mandatory legacy model regexes"):
        validate_contract_dict(no_legacy_rxs)

    bad_legacy_rx = copy.deepcopy(raw)
    bad_legacy_rx["prohibited_patterns"]["legacy_model_regexes"].append("[unclosed")
    with pytest.raises(ContractValidationError, match="invalid legacy_model_regexes"):
        validate_contract_dict(bad_legacy_rx)

    # Confirm regex guards catch retired families without false-flagging frontier models.
    for retired in ("gpt-6.2-astra", "claude-sonnet-4-6", "claude-haiku-4-5", "gemini-2.5-flash"):
        assert scan_value_for_prohibited_patterns(
            {"model": retired}, prohibited=raw["prohibited_patterns"]
        )
    for frontier in ("gpt-6.3-astra", "claude-opus-5-5", "gemini-4-neon", "gemini-embedding-2"):
        assert (
            scan_value_for_prohibited_patterns(
                {"model": frontier}, prohibited=raw["prohibited_patterns"]
            )
            == []
        )

    mapped_new = resolve_lanes_for_files(
        [
            "evals/REVIEW.md",
            "evals/jev_decision_engine.py",
            "evals/pr_review_eval_v2/meter_and_grade.py",
            "scripts/sota_upstream_convergence_gate.py",
        ]
    )
    assert mapped_new.clean_merge_eligible is True
    assert mapped_new.unmapped_files == ()
    assert mapped_new.file_to_lanes["evals/REVIEW.md"] == ["eval_and_durable_agent"]
    assert mapped_new.file_to_lanes["evals/jev_decision_engine.py"] == ["eval_and_durable_agent"]
    assert mapped_new.file_to_lanes["evals/pr_review_eval_v2/meter_and_grade.py"] == [
        "eval_and_durable_agent"
    ]
    assert mapped_new.file_to_lanes["scripts/sota_upstream_convergence_gate.py"] == [
        "harness_agentic_loop"
    ]
    # Verified deletion of retired runner preserves owning-lane review coverage,
    # whereas a resurrected file on disk stays unmapped and fails closed.
    retired_paths = [
        "evals/banked_api_failover.py",
        "evals/sota_frameworks_power_router.py",
        "evals/tiers_review_policy.py",
    ]
    deleted = resolve_lanes_for_files(retired_paths)
    for path in retired_paths:
        assert deleted.file_to_lanes[path] == ["eval_and_durable_agent"]
    assert deleted.unmapped_critical_files == ()
    assert deleted.clean_merge_eligible is True

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        fake_root = Path(td)
        (fake_root / "upstream-map.toml").write_text(
            (Path(__file__).resolve().parents[1] / "upstream-map.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        for path in retired_paths:
            resurrected = fake_root / path
            resurrected.parent.mkdir(parents=True, exist_ok=True)
            resurrected.write_text("# resurrected monolith\n", encoding="utf-8")
            mapped = resolve_lanes_for_files([path], repo_root=fake_root)
            assert mapped.unmapped_critical_files == (path,)
            assert mapped.clean_merge_eligible is False

    # Omitting critical prefixes like scripts/ is rejected.
    no_scripts = copy.deepcopy(raw)
    no_scripts["critical_path_prefixes"] = ["src/tier0_sota/", "evals/"]
    with pytest.raises(ContractValidationError, match="critical_path_prefixes"):
        validate_contract_dict(no_scripts)

    # Python bool False == 0 bypass for max_p0_findings is rejected.
    bool_p0 = copy.deepcopy(raw)
    bool_p0["global_clean_merge_gate_rules"]["max_p0_findings"] = False
    with pytest.raises(ContractValidationError, match="exact integer 0"):
        validate_contract_dict(bool_p0)

    # Claiming an upstream layer without matching repos fails.
    empty_layer = copy.deepcopy(raw)
    empty_layer["lanes"]["tradingview_and_cockpit"]["upstream_map_layers"] = ["L3", "L10"]
    with pytest.raises(ContractValidationError, match="0 upstream_repos entries"):
        validate_contract_dict(empty_layer)

    # Legacy free-text cooldown_note is rejected.
    prose_hold = copy.deepcopy(raw)
    prose_hold["lanes"]["eval_and_durable_agent"]["upstream_repos"][0]["cooldown_note"] = "held"
    with pytest.raises(ContractValidationError, match="structured cooldown_hold"):
        validate_contract_dict(prose_hold)

    # Parity source must reject legacy 'upstream_map_layer' and verify version pins strictly.
    bad_parity = copy.deepcopy(raw)
    bad_parity["lanes"]["harness_agentic_loop"]["upstream_repos"][1]["parity_source"] = (
        "upstream_map_layer"
    )
    with pytest.raises(ContractValidationError, match="parity_source"):
        validate_contract_dict(bad_parity)

    wrong_ver = copy.deepcopy(raw)
    for repo in wrong_ver["lanes"]["harness_agentic_loop"]["upstream_repos"]:
        if repo["name"] == "codebase-memory-mcp":
            repo["pinned_version"] = "9.9.9"
    with pytest.raises(ContractValidationError, match="ARCHITECTURE_LAYER_MANIFEST"):
        verify_contract_parity(contract_raw=wrong_ver, repo_root=REPO_ROOT)

    # Trailing slash on file path is refused fail-closed, including risk.py/.
    assert main(["--files", "src/tier0_sota/risk.py/"]) == 1

    # .github/ non-workflow critical path unmapped check (e.g. missing .github/**).
    assert ".github/" in raw["critical_path_prefixes"]

    # Duplicate keys in JSON contract/payload fail closed.
    dup_json = tmp_path / "dup.json"
    dup_json.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    assert main(["--check-payload", str(dup_json)]) == 1


@pytest.mark.parametrize(
    "unmapped_path",
    [
        "src/tier0_sota/rogue_unmapped_trading_module.py",
        "evals/rogue_eval.py",
        "scripts/order_router.py",
        "ops/systemd/rogue.service",
        "ops/rogue_daemon.service",
    ],
)
def test_negative_control_rejects_unmapped_critical_paths(unmapped_path: str) -> None:
    """Unmapped critical paths across src/, evals/, scripts/, and ops/ exit non-zero."""
    res = resolve_lanes_for_files([unmapped_path])
    assert res.unmapped_critical_files == (unmapped_path,)
    assert res.clean_merge_eligible is False
    assert main(["--files", unmapped_path]) == 2


def test_negative_control_rejects_dropped_engine_glob() -> None:
    """Dropping a tracked module from contract path_globs fails full parity verification."""
    raw, _ = load_contract()
    mutated: dict[str, Any] = copy.deepcopy(raw)
    mutated["lanes"]["trading_execution_and_risk"]["path_globs"] = [
        g
        for g in mutated["lanes"]["trading_execution_and_risk"]["path_globs"]
        if g != "src/tier0_sota/engine.py"
    ]
    with pytest.raises(ContractValidationError, match="unmapped critical/upstream-map files"):
        verify_contract_parity(contract_raw=mutated, repo_root=REPO_ROOT)


@pytest.mark.parametrize(
    "risk_variant",
    [
        "src/tier0_sota/risk.py",
        "src/./tier0_sota/risk.py",
        "src//tier0_sota/risk.py",
        "SRC/tier0_sota/risk.py",
        r"src\tier0_sota\risk.py",
    ],
)
def test_negative_control_rejects_risk_py_touch_variants(risk_variant: str) -> None:
    """Non-canonical or case variants targeting risk.py are unconditionally refused."""
    touch_res = resolve_lanes_for_files([risk_variant])
    assert touch_res.risk_kernel_touched is True
    assert touch_res.clean_merge_eligible is False
    assert main(["--files", risk_variant]) == 2


def test_negative_control_rejects_risk_py_mutation(tmp_path: Path) -> None:
    """Altering expected risk SHA-256 or mutating risk.py on disk fails parity checks."""
    raw, _ = load_contract()
    mutated_contract: dict[str, Any] = copy.deepcopy(raw)
    mutated_contract["immutable_risk_kernel"]["sha256"] = "0" * 64
    with pytest.raises(ContractValidationError, match="immutable_risk_kernel.sha256"):
        validate_contract_dict(mutated_contract)

    fake_repo = tmp_path / "repo"
    (fake_repo / "src" / "tier0_sota").mkdir(parents=True)
    (fake_repo / IMMUTABLE_RISK_RELPATH).write_text("# mutated risk kernel\n", encoding="utf-8")
    for rel in (
        "uv.lock",
        "pyproject.toml",
        "mise.lock",
        "ops/openbb-odp/uv.lock",
        ".github/workflows/t4-promptfoo.yml",
        "LLM_HARNESS_MANIFEST.json",
        "upstream-map.toml",
        "SOTA_STARRED_AND_BEYOND_MANIFEST.json",
        "src/tier0_sota/terminal/manifest.py",
        "docs/ARCHITECTURE_LAYER_MANIFEST.md",
    ):
        dest = fake_repo / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((REPO_ROOT / rel).read_bytes())

    with pytest.raises(ContractValidationError, match="SHA-256 mismatch"):
        verify_contract_parity(contract_raw=raw, repo_root=fake_repo)


def test_cli_module_execution_produces_clean_deterministic_json() -> None:
    """Subprocess module invocation exits 0 with zero warnings and valid JSON output."""
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-m",
            "evals.lane_upstream_wiring.verify_lane_wiring",
            "--check",
            "--now",
            "2026-12-16T05:00:00Z",
            "--strict-cooldowns",
            "--files",
            "src/tier0_sota/tv/bridge.py",
            "evals/edgar_catalyst_workflow.py",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"
    assert proc.stderr == ""
    payload = json.loads(proc.stdout)
    assert payload["parity_check"]["ok"] is True
    assert payload["lane_resolution"]["clean_merge_eligible"] is True
    # Mixing cockpit + eval revokes banked-API LLM workloads fail-closed.
    assert payload["lane_resolution"]["allowed_banked_api_pool_workloads"] == []
    assert payload["lane_resolution"]["matched_lanes"] == [
        "eval_and_durable_agent",
        "tradingview_and_cockpit",
    ]


_REQUIRED_LANE_NAMES = (
    "harness_agentic_loop",
    "eval_and_durable_agent",
    "trading_execution_and_risk",
    "trading_research_backtest_falsification",
    "tradingview_and_cockpit",
    "cross_repo_org_governance",
)


def _lane_upstream_contract_schema() -> dict[str, Any]:
    """Strict Draft 2020-12 schema for evals/lane_upstream_wiring/lane_upstream_contract.json."""
    lane_schema: dict[str, Any] = {
        "type": "object",
        "required": [
            "title",
            "kind",
            "upstream_map_layers",
            "path_globs",
            "upstream_repos",
            "clean_merge_gate_rules",
        ],
        "properties": {
            "title": {"type": "string", "minLength": 1},
            "kind": {
                "type": "string",
                "enum": ["harness", "eval", "trading", "cockpit", "governance"],
            },
            "upstream_map_layers": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string", "pattern": r"^L(?:[0-9]|10)$"},
                "uniqueItems": True,
            },
            "path_globs": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string", "minLength": 1},
            },
            "upstream_repos": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": [
                        "name",
                        "pinned_version",
                        "upstream_repo_url",
                        "upstream_map_layer",
                        "parity_source",
                    ],
                    "properties": {
                        "name": {"type": "string", "minLength": 1},
                        "pinned_version": {"type": "string", "minLength": 1},
                        "upstream_repo_url": {
                            "type": "string",
                            "pattern": r"^https://\S+$",
                            "format": "uri",
                        },
                        "upstream_map_layer": {"type": "string", "pattern": r"^L(?:[0-9]|10)$"},
                        "parity_source": {"type": "string", "minLength": 1},
                    },
                },
            },
            "clean_merge_gate_rules": {
                "type": "object",
                "required": [
                    "require_opposite_family_review",
                    "max_p0_findings",
                    "max_p1_findings",
                    "forbid_admin_bypass",
                    "forbid_no_verify",
                ],
                "properties": {
                    "require_opposite_family_review": {"const": True},
                    "max_p0_findings": {"const": 0},
                    "max_p1_findings": {"const": 0},
                    "forbid_admin_bypass": {"const": True},
                    "forbid_no_verify": {"const": True},
                },
            },
            "cross_repo_alignments": {
                "type": "object",
                "minProperties": 1,
                "additionalProperties": False,
                "properties": {
                    "noesis": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string", "minLength": 1},
                    },
                    "mac_sota_ecosystem": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string", "minLength": 1},
                    },
                    "agy_sota_convergence": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string", "minLength": 1},
                    },
                },
            },
        },
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "schema",
            "spec_version",
            "baseline_refs",
            "immutable_risk_kernel",
            "global_clean_merge_gate_rules",
            "prohibited_patterns",
            "parity_sources",
            "critical_path_prefixes",
            "lanes",
        ],
        "properties": {
            "schema": {"const": CONTRACT_SCHEMA},
            "spec_version": {"type": "string", "minLength": 1},
            "baseline_refs": {"type": "object", "minProperties": 1},
            "immutable_risk_kernel": {
                "type": "object",
                "required": ["path", "sha256"],
                "properties": {
                    "path": {"const": IMMUTABLE_RISK_RELPATH},
                    "sha256": {"const": IMMUTABLE_RISK_SHA256},
                },
            },
            "global_clean_merge_gate_rules": {
                "type": "object",
                "required": [
                    "max_p0_findings",
                    "max_p1_findings",
                    "forbid_admin_bypass",
                    "forbid_no_verify",
                    "require_squash_delete_branch",
                    "dot_github_org_seal_lock",
                ],
                "properties": {
                    "max_p0_findings": {"const": 0},
                    "max_p1_findings": {"const": 0},
                    "forbid_admin_bypass": {"const": True},
                    "forbid_no_verify": {"const": True},
                    "require_squash_delete_branch": {"const": True},
                    "dot_github_org_seal_lock": {
                        "type": "object",
                        "required": ["org_repo", "status", "write_locked", "policy"],
                        "properties": {
                            "org_repo": {"const": "native-agent-stack/.github"},
                            "status": {
                                "type": "string",
                                "enum": ["retired_legacy_org_pending_archive", "archived"],
                            },
                            "write_locked": {"const": True},
                            "policy": {"type": "string", "minLength": 1},
                        },
                    },
                },
            },
            "prohibited_patterns": {"type": "object", "minProperties": 1},
            "parity_sources": {"type": "object", "minProperties": 1},
            "critical_path_prefixes": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string", "minLength": 1},
            },
            "lanes": {
                "type": "object",
                "additionalProperties": False,
                "required": list(_REQUIRED_LANE_NAMES),
                "properties": {name: lane_schema for name in _REQUIRED_LANE_NAMES},
            },
        },
    }


def _mutate_bad_risk_sha(doc: dict[str, Any]) -> None:
    doc["immutable_risk_kernel"]["sha256"] = "not-a-sha256"


def _mutate_nonzero_p0_cap(doc: dict[str, Any]) -> None:
    doc["global_clean_merge_gate_rules"]["max_p0_findings"] = 1


def _mutate_allow_admin_bypass(doc: dict[str, Any]) -> None:
    doc["global_clean_merge_gate_rules"]["forbid_admin_bypass"] = False


def _mutate_missing_trading_lane(doc: dict[str, Any]) -> None:
    del doc["lanes"]["trading_execution_and_risk"]


def _mutate_non_https_upstream_url(doc: dict[str, Any]) -> None:
    doc["lanes"]["eval_and_durable_agent"]["upstream_repos"][0]["upstream_repo_url"] = (
        "http://github.com/stanfordnlp/dspy"
    )


def test_lane_upstream_contract_passes_draft_2020_12_jsonschema() -> None:
    """Live lane_upstream_contract.json validates under strict Draft 2020-12 JSON Schema."""
    schema = _lane_upstream_contract_schema()
    Draft202012Validator.check_schema(schema)
    doc = json.loads(
        (REPO_ROOT / "evals" / "lane_upstream_wiring" / "lane_upstream_contract.json").read_text(
            encoding="utf-8"
        )
    )
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(doc)
    total_repos = sum(len(doc["lanes"][name]["upstream_repos"]) for name in _REQUIRED_LANE_NAMES)
    assert total_repos >= 65
    bad_dot_github = copy.deepcopy(doc)
    bad_dot_github["lanes"]["harness_agentic_loop"]["cross_repo_alignments"]["dot_github"] = [
        "ECOSYSTEM_ORG_MANIFEST.json"
    ]
    with pytest.raises(jsonschema.ValidationError):
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(bad_dot_github)


@pytest.mark.parametrize(
    "mutator",
    [
        _mutate_bad_risk_sha,
        _mutate_nonzero_p0_cap,
        _mutate_allow_admin_bypass,
        _mutate_missing_trading_lane,
        _mutate_non_https_upstream_url,
    ],
    ids=[
        "bad_risk_sha",
        "nonzero_p0_cap",
        "allow_admin_bypass",
        "missing_trading_lane",
        "non_https_upstream_url",
    ],
)
def test_lane_upstream_contract_jsonschema_rejects_governance_drift(mutator: Any) -> None:
    """Draft 2020-12 schema fails closed on governance, lane, risk-SHA, and URL drift."""
    schema = _lane_upstream_contract_schema()
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    doc = json.loads(
        (REPO_ROOT / "evals" / "lane_upstream_wiring" / "lane_upstream_contract.json").read_text(
            encoding="utf-8"
        )
    )
    mutator(doc)
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(doc)
    if mutator is _mutate_bad_risk_sha:
        zero_sha_doc = json.loads(
            (
                REPO_ROOT / "evals" / "lane_upstream_wiring" / "lane_upstream_contract.json"
            ).read_text(encoding="utf-8")
        )
        zero_sha_doc["immutable_risk_kernel"]["sha256"] = "0" * 64
        with pytest.raises(jsonschema.ValidationError):
            validator.validate(zero_sha_doc)
