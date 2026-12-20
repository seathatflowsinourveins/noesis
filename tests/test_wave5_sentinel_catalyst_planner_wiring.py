"""Regression tests for Wave 5 Sentinel PR B (P1 #14-#19 + P2 #1-#3).

Verifies:
- P1 #14: Banked-API planner enforces PoolLedger daily cap (`TIER0_POOL_DAILY_CAP_USD`)
  in both `admit_workload` and `build_utilization_plan(require_ledger=True)`.
- P1 #15: `catalyst_research` blocks `OMNIROUTE_USE_OAUTH=true`,
  `OMNIROUTE_EMERGENCY_FALLBACK=true`, missing API key, and `"omniroute"` placeholder
  across ALL transports (including default `direct`) before any reachability probe.
- P1 #16: Lane-wiring contract pins canonical lane `kind` per lane ID in both
  `validate_contract_dict` and `resolve_lanes_for_files`.
- P1 #17: Lane-wiring contract enforces minimum 65 upstream entries and mandatory core
  packages (including `inspect-ai`).
- P1 #18: Promptfoo workflow YAML verification and `terminal/manifest.py` AST verification
  reject commented-out pins and unpinned digests.
- P1 #19: Zero `banned_legacy_model_ids` findings in `sota_upstream_convergence_gate.py`
  while preserving full legacy-model blocking in `lane_upstream_contract.json`.
- P2 #1: `extract_ast_diff_context` propagates parent-class snippet truncation to
  `result.truncated` and prunes omitted methods from `included_methods`.
- P2 #2: `run_parallel_pytest_item1220.sh` reports `renice_applied=False` and warns on
  stderr when `renice` fails or is absent.
- P2 #3: `evals/edgar_catalyst_workflow.py` and `evals/dspy_self_reflect.py` expose
  working fail-closed CLI entrypoints matching `workloads.json` command templates.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import stat
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import evals.banked_api_sota.planner as planner
import pytest
from evals.banked_api_pool_ledger import POOL_DAILY_CAP_ENV, PoolLedger
from evals.decimal_meter import DailyBudgetExceededError
from evals.lane_upstream_wiring.verify_lane_wiring import (
    ContractValidationError,
    _verify_promptfoo_workflow_yaml,
    _verify_terminal_manifest_ast_pin,
    load_contract,
    resolve_lanes_for_files,
    scan_value_for_prohibited_patterns,
    validate_contract_dict,
)
from evals.pr_review_eval_v2.ast_diff_context import extract_ast_diff_context

from tier0_sota.catalyst_research import (
    OMNIROUTE_EMERGENCY_FALLBACK_ENV,
    OmniRouteDirectPolicyError,
    _resolve_catalyst_transport_mode,
    _resolve_legacy_omniroute_api_key,
    run_catalyst_dspy_reflection,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _open_pool_env(
    tmp_path: Path,
    *,
    label: str = "WSL-G01",
    extra: dict[str, str] | None = None,
) -> tuple[dict[str, str], datetime]:
    clock = datetime(2026, 12, 16, 8, 0, tzinfo=UTC)
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "TIER0_DATA_ROOT": str(tmp_path / "data-root"),
        "TIER0_BANKED_API_POOL_LABEL": label,
        "TIER0_BANKED_API_POOL_MONTHLY_CAP_USD": "200.00",
        "TIER0_BANKED_API_POOL_METERED_BALANCE_USD": "193.36",
        "TIER0_BANKED_API_POOL_METERED_BALANCE_AS_OF_UTC": clock.isoformat().replace("+00:00", "Z"),
        "LIVE_EXECUTION_ENABLED": "false",
    }
    if extra:
        env.update(extra)
    ledger = PoolLedger.from_env(env=env, monthly_cap_usd=Decimal("200.00"))
    ledger.open(
        month_to_date_spend_usd=Decimal("5.00"),
        reason="wave5 sentinel test opening",
        now=clock,
    )
    return env, clock


# --- P1 #14: Banked-API planner PoolLedger daily cap -------------------------------------------


def test_p1_14_planner_enforces_pool_ledger_daily_cap_env(tmp_path: Path) -> None:
    """`TIER0_POOL_DAILY_CAP_USD=0.001` blocks admission & ledger-backed plans fail-closed."""
    env, clock = _open_pool_env(tmp_path, label="WSL-G01", extra={POOL_DAILY_CAP_ENV: "0.001"})
    catalog = planner.load_workload_catalog()
    workload = next(
        w for w in catalog.workloads if w.workload_id == "w27-promptfoo-trading-regression-google"
    )

    with pytest.raises(DailyBudgetExceededError):
        planner.admit_workload(
            workload,
            daily_budget_usd=Decimal("20.00"),
            env=env,
            now=clock,
        )

    with pytest.raises(DailyBudgetExceededError):
        planner.build_utilization_plan(
            workload_ids=(workload.workload_id,),
            daily_budget_usd=Decimal("20.00"),
            env=env,
            now=clock,
            require_ledger=True,
        )

    # Raising TIER0_POOL_DAILY_CAP_USD to $5.00 admits cleanly and records effective cap $5.00.
    env_ok = {**env, POOL_DAILY_CAP_ENV: "5.00"}
    decision = planner.admit_workload(
        workload,
        daily_budget_usd=Decimal("20.00"),
        env=env_ok,
        now=clock,
    )
    assert decision.admitted is True
    assert decision.daily_budget_cap_usd == Decimal("5.00")

    ledger = PoolLedger.from_env(env=env_ok)
    ledger.adjust(amount_usd=Decimal("5"), reason="manual spend", now=clock)
    ledger.adjust(amount_usd=Decimal("-5"), reason="credit", now=clock)
    with pytest.raises(DailyBudgetExceededError):
        planner.admit_workload(workload, daily_budget_usd=Decimal("20"), env=env_ok, now=clock)
    with pytest.raises(DailyBudgetExceededError):
        planner.build_utilization_plan(
            workload_ids=(workload.workload_id,),
            daily_budget_usd=Decimal("20"),
            env=env_ok,
            now=clock,
            require_ledger=True,
        )


# --- P1 #15: Catalyst OAuth / fallback / placeholder-key guard across all transports -----------


def test_p1_15_catalyst_blocks_oauth_and_fallback_on_default_direct_transport() -> None:
    """OAuth and emergency-fallback flags fail closed even on default `direct` transport."""
    with pytest.raises(OmniRouteDirectPolicyError, match="OAuth"):
        _resolve_catalyst_transport_mode(
            env={"OMNIROUTE_USE_OAUTH": "true"},
        )

    with pytest.raises(OmniRouteDirectPolicyError, match="OAuth"):
        _resolve_catalyst_transport_mode(
            env={"TIER0_OMNIROUTE_USE_OAUTH": "1"},
        )

    with pytest.raises(OmniRouteDirectPolicyError, match=OMNIROUTE_EMERGENCY_FALLBACK_ENV):
        _resolve_catalyst_transport_mode(
            env={OMNIROUTE_EMERGENCY_FALLBACK_ENV: "true"},
        )

    with pytest.raises(OmniRouteDirectPolicyError, match=OMNIROUTE_EMERGENCY_FALLBACK_ENV):
        run_catalyst_dspy_reflection(
            "earnings guidance catalyst",
            offline=True,
            env={OMNIROUTE_EMERGENCY_FALLBACK_ENV: "true"},
        )


def test_p1_15_catalyst_rejects_missing_or_placeholder_key_before_reachability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`offline=False` refuses missing key or `'omniroute'` placeholder before probing socket."""
    with pytest.raises(OmniRouteDirectPolicyError, match="placeholder"):
        _resolve_legacy_omniroute_api_key(api_key="omniroute", env={})

    with pytest.raises(OmniRouteDirectPolicyError, match="required"):
        _resolve_legacy_omniroute_api_key(api_key=None, env={})

    probe_called = False

    def _forbid_probe(*_args: Any, **_kwargs: Any) -> bool:
        nonlocal probe_called
        probe_called = True
        return False

    import evals.catalyst_research_eval as cat_eval

    monkeypatch.setattr(cat_eval, "endpoint_reachable", _forbid_probe)

    with pytest.raises(OmniRouteDirectPolicyError, match="required"):
        run_catalyst_dspy_reflection(
            "earnings guidance catalyst",
            offline=False,
            api_key=None,
            env={},
        )
    assert probe_called is False


# --- P1 #16 & #17: Lane kind pinning, >=65 upstreams floor, mandatory core packages ------------


def test_p1_16_reclassifying_cockpit_or_trading_lane_kind_fails_closed() -> None:
    """Mutating trading/cockpit lane `kind` to `harness`/`eval` fails validation & resolution."""
    raw, _ = load_contract()

    mutated_cockpit: dict[str, Any] = copy.deepcopy(raw)
    mutated_cockpit["lanes"]["tradingview_and_cockpit"]["kind"] = "harness"
    with pytest.raises(ContractValidationError, match="must be pinned to 'cockpit'"):
        validate_contract_dict(mutated_cockpit)
    with pytest.raises(ContractValidationError, match="must be pinned to 'cockpit'"):
        resolve_lanes_for_files(["src/tier0_sota/tv/bridge.py"], contract_raw=mutated_cockpit)

    mutated_trading: dict[str, Any] = copy.deepcopy(raw)
    mutated_trading["lanes"]["trading_execution_and_risk"]["kind"] = "eval"
    with pytest.raises(ContractValidationError, match="must be pinned to 'trading'"):
        validate_contract_dict(mutated_trading)


def test_p1_17_dropping_inspect_ai_or_below_65_upstreams_fails_closed() -> None:
    """Dropping `inspect-ai` or reducing total upstream entries below 65 fails validation."""
    raw, _ = load_contract()

    dropped_inspect: dict[str, Any] = copy.deepcopy(raw)
    eval_repos = dropped_inspect["lanes"]["eval_and_durable_agent"]["upstream_repos"]
    dropped_inspect["lanes"]["eval_and_durable_agent"]["upstream_repos"] = [
        r for r in eval_repos if r["package"] != "inspect-ai"
    ]
    with pytest.raises(ContractValidationError, match=">= 65|inspect-ai"):
        validate_contract_dict(dropped_inspect)

    # Even if total count stays >= 65 by duplicating another entry, missing inspect-ai still fails.
    swapped: dict[str, Any] = copy.deepcopy(dropped_inspect)
    swapped["lanes"]["eval_and_durable_agent"]["upstream_repos"].append(
        copy.deepcopy(swapped["lanes"]["eval_and_durable_agent"]["upstream_repos"][0])
    )
    with pytest.raises(ContractValidationError, match="inspect-ai"):
        validate_contract_dict(swapped)


# --- P1 #18: YAML & AST parity checks reject commented-out pins -------------------------------


def test_p1_18_promptfoo_yaml_check_rejects_commented_pins() -> None:
    """Commented-out image digest or CLI version check in t4-promptfoo.yml fails closed."""
    real_wf = (REPO_ROOT / ".github/workflows/t4-promptfoo.yml").read_text(encoding="utf-8")
    assert (
        _verify_promptfoo_workflow_yaml(real_wf, package="promptfoo", pinned_version="0.127.0")
        is True
    )

    commented_image = real_wf.replace(
        "PROMPTFOO_IMAGE: ghcr.io/",
        "# PROMPTFOO_IMAGE: ghcr.io/",
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            commented_image, package="promptfoo", pinned_version="0.127.0"
        )
        is False
    )

    commented_cli = real_wf.replace(
        'test "$(promptfoo --version)" = "0.127.0"',
        '# test "$(promptfoo --version)" = "0.127.0"',
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            commented_cli, package="promptfoo", pinned_version="0.127.0"
        )
        is False
    )

    unpinned_tag = real_wf.replace(
        "ghcr.io/promptfoo/promptfoo@sha256:814334a8184f5b8513660c0aa0f297484d73fe118a86e9d59bfe353cedab7018",
        "ghcr.io/promptfoo/promptfoo:latest",
    )
    assert (
        _verify_promptfoo_workflow_yaml(unpinned_tag, package="promptfoo", pinned_version="0.127.0")
        is False
    )


def test_p1_18_terminal_manifest_ast_check_rejects_commented_pin() -> None:
    """Commented-out `lightweight-charts` pin in `terminal/manifest.py` fails AST verification."""
    real_src = (REPO_ROOT / "src/tier0_sota/terminal/manifest.py").read_text(encoding="utf-8")
    assert (
        _verify_terminal_manifest_ast_pin(
            real_src, package="lightweight-charts", pinned_version="5.3.0"
        )
        is True
    )

    commented_src = real_src.replace(
        '"lightweight-charts": {"version": "5.3.0", "license": "Apache-2.0"},',
        '# "lightweight-charts": {"version": "5.3.0", "license": "Apache-2.0"},',
    )
    assert (
        _verify_terminal_manifest_ast_pin(
            commented_src, package="lightweight-charts", pinned_version="5.3.0"
        )
        is False
    )


# --- P1 #19: Zero convergence-gate banned_legacy_model_ids findings ---------------------------


def test_p1_19_convergence_gate_zero_banned_legacy_findings_and_still_blocks_legacy() -> None:
    """Convergence gate reports 0 `banned_legacy_model_ids` while contract still blocks them."""
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/sota_upstream_convergence_gate.py"),
            "--report-only",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["p0_findings"] == 0
    assert report["checks"]["banned_legacy_model_ids"]["finding_count"] == 0

    raw, _ = load_contract()
    for banned_id in (
        "gemini-3-pro",
        "gpt-5-mini",
        "claude-4-sonnet",
        "opus-4-6",
        "sonnet-4-5",
        "haiku-4-5",
    ):
        assert scan_value_for_prohibited_patterns(
            {"model": banned_id}, prohibited=raw["prohibited_patterns"]
        )


# --- P2 #1: AST diff context parent truncation accounting -------------------------------------


def test_p2_1_ast_diff_context_marks_truncated_and_prunes_omitted_methods() -> None:
    """Truncated parent class snippet sets `truncated=True` and prunes omitted methods."""
    big_body = "\n".join(f"        x_{i} = {i} * 123456789" for i in range(40))
    src = (
        "class Parent:\n"
        "    def alpha(self):\n"
        f"{big_body}\n"
        "        return 1\n"
        "    def beta(self):\n"
        f"{big_body}\n"
        "        return 2\n"
        "\n"
        "class Child(Parent):\n"
        "    def alpha(self):\n"
        "        return self.beta()\n"
    )
    diff = (
        "--- a/pkg/mod.py\n"
        "+++ b/pkg/mod.py\n"
        "@@ -86,2 +86,2 @@\n"
        " class Child(Parent):\n"
        "-    def alpha(self):\n"
        "+    def alpha(self):\n"
        "         return self.beta()\n"
    )
    res = extract_ast_diff_context(
        diff,
        file_sources={"pkg/mod.py": src},
        max_snippet_chars=200,
        max_chars=10_000,
    )
    assert res.truncated is True
    assert len(res.parent_classes) == 1
    parent = res.parent_classes[0]
    assert "beta" not in parent.included_methods
    for method_name in parent.included_methods:
        assert f"def {method_name}(" in parent.rendered_code


# --- P2 #2: Parallel pytest wrapper renice honesty --------------------------------------------


def test_p2_2_parallel_pytest_wrapper_reports_honest_renice_failure(tmp_path: Path) -> None:
    """When `renice` fails, wrapper sets `renice_applied=False` and emits stderr warning."""
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_renice = fake_bin / "renice"
    fake_renice.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    fake_renice.chmod(stat.S_IRWXU)

    clean_tmp = tmp_path / "tmp"
    clean_tmp.mkdir(mode=0o700)
    env = {
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TMPDIR": str(clean_tmp),
    }
    proc = subprocess.run(
        [
            shutil.which("bash") or "/bin/bash",
            str(REPO_ROOT / "scripts/run_parallel_pytest_item1220.sh"),
            "--dry-run",
            "tests/test_wave5_sentinel_catalyst_planner_wiring.py",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["mode"] == "parallel"
    assert plan["renice_applied"] is False
    assert "WARN: renice" in proc.stderr


# --- P2 #3: EDGAR & DSPy CLI entrypoints match workloads.json ---------------------------------


@pytest.mark.parametrize(
    ("script_rel", "extra_args"),
    [
        ("evals/edgar_catalyst_workflow.py", ["--help"]),
        (
            "evals/edgar_catalyst_workflow.py",
            ["--model", "gemini-4-neon", "--daily-budget-usd", "20.00"],
        ),
        ("evals/dspy_self_reflect.py", ["--help"]),
        (
            "evals/dspy_self_reflect.py",
            ["--provider", "google", "--model", "gemini-4-hydrogen", "--daily-budget-usd", "20.00"],
        ),
        (
            "evals/dspy_self_reflect.py",
            [
                "--provider",
                "anthropic",
                "--model",
                "claude-sonnet-5-5",
                "--daily-budget-usd",
                "20.00",
            ],
        ),
    ],
)
def test_p2_3_edgar_and_dspy_cli_entrypoints_match_workloads_json(
    script_rel: str, extra_args: list[str]
) -> None:
    """Both CLI scripts support `--help` and exact `workloads.json` command flags offline."""
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / script_rel), *extra_args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    if "--help" not in extra_args:
        payload = json.loads(proc.stdout)
        assert payload["ok"] is True
        assert payload["advisory_only"] is True
        assert payload["order_eligible"] is False
        assert payload["live_execution_enabled"] is False


def test_p2_3_edgar_and_dspy_cli_reject_invalid_budget_or_model() -> None:
    """Both CLI entrypoints fail closed on non-positive budget or unapproved model."""
    bad_edgar = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "evals/edgar_catalyst_workflow.py"),
            "--model",
            "gemini-4-neon",
            "--daily-budget-usd",
            "0",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_edgar.returncode != 0

    bad_dspy = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "evals/dspy_self_reflect.py"),
            "--provider",
            "google",
            "--model",
            "unknown-unapproved-model",
            "--daily-budget-usd",
            "20.00",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_dspy.returncode != 0
