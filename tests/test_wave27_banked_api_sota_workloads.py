"""Wave 27 Track 2 tests for banked-API SOTA workload catalog & fail-closed admission planner."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import evals.banked_api_sota.planner as planner
import pytest
import time_machine
from evals.banked_api_pool_ledger import (
    PoolLedger,
    PoolLedgerCapExceededError,
    PoolLedgerError,
)
from evals.decimal_meter import (
    BANKED_API_POOL_FLOOR_USD,
    DailyBudgetExceededError,
    _assert_projected_spend_within_budget,
)
from pydantic import ValidationError

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


def _clean_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "TIER0_DATA_ROOT": str(tmp_path / "data-root"),
        "TIER0_BANKED_API_POOL_LABEL": "WSL-G01",
        "TIER0_BANKED_API_POOL_MONTHLY_CAP_USD": "200.00",
        "LIVE_EXECUTION_ENABLED": "false",
    }
    env.update(extra)
    return env


def _open_pool(
    tmp_path: Path,
    *,
    label: str = "WSL-G01",
    opening_usd: str = "5.00",
    monthly_cap_usd: str = "200.00",
    metered_balance_usd: str = "193.36",
    now: datetime | None = None,
) -> tuple[PoolLedger, dict[str, str], datetime]:
    clock = datetime(2026, 12, 16, 8, 0, tzinfo=UTC) if now is None else now
    env = _clean_env(
        tmp_path,
        TIER0_BANKED_API_POOL_LABEL=label,
        TIER0_BANKED_API_POOL_MONTHLY_CAP_USD=monthly_cap_usd,
        TIER0_BANKED_API_POOL_METERED_BALANCE_USD=metered_balance_usd,
        TIER0_BANKED_API_POOL_METERED_BALANCE_AS_OF_UTC=clock.isoformat().replace("+00:00", "Z"),
    )
    ledger = PoolLedger.from_env(env=env, monthly_cap_usd=Decimal(monthly_cap_usd))
    ledger.open(
        month_to_date_spend_usd=Decimal(opening_usd),
        reason="wave27 test opening",
        now=clock,
    )
    return ledger, env, clock


def _first_workload(category: str | None = None) -> planner.WorkloadSpec:
    catalog = planner.load_workload_catalog()
    for w in catalog.workloads:
        if category is None or w.category == category:
            return w
    raise AssertionError(f"Missing workload for category={category!r}")


def _workload_by_id(workload_id: str) -> planner.WorkloadSpec:
    catalog = planner.load_workload_catalog()
    for w in catalog.workloads:
        if w.workload_id == workload_id:
            return w
    raise AssertionError(f"Missing workload_id={workload_id!r}")


# --- 1. Catalog Integrity & Coverage -----------------------------------------------------------


def test_catalog_covers_all_five_sota_categories_and_banked_pools() -> None:
    catalog = planner.load_workload_catalog()
    assert catalog.schema_version == planner.CATALOG_SCHEMA_VERSION

    categories = {w.category for w in catalog.workloads}
    assert categories == {
        "harness_pr_regression",
        "safety_multi_turn_agent_eval",
        "durable_filing_catalyst_research",
        "semantic_memory_knowledge_rag",
        "dspy_prompt_rubric_calibration",
    }

    pools_by_id = {p.pool_id: p for p in catalog.credit_pools}
    for prefix in ("WSL-A01", "WSL-A02", "WSL-A03", "WSL-A04"):
        assert prefix in pools_by_id
    google_g01_to_g04_usd = sum(
        (
            Decimal(pools_by_id[pid].credit_balance_usd)
            for pid in ("WSL-G01", "WSL-G02", "WSL-G03", "WSL-G04")
        ),
        Decimal("0"),
    )
    assert google_g01_to_g04_usd >= Decimal("1393.00")
    assert "WSL-O01" in pools_by_id

    models = {w.model for w in catalog.workloads}
    assert {
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "gpt-6.3-astra",
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-embedding-2",
    } <= models
    assert "gemini-3.8-flash" not in models
    # Claude 5.5 is still priced for past receipts, but no workload may run on it.
    for retired in ("claude-opus-5-5", "claude-sonnet-5-5"):
        assert retired not in models
        with pytest.raises(planner.LegacyModelRejectedError, match="approved frontier allowlist"):
            planner.validate_model_frontier_policy("anthropic", retired)

    dspy_google = _workload_by_id("w27-dspy-rubric-calibration-google")
    assert dspy_google.model == "gemini-4-hydrogen"
    assert dspy_google.paper_only is True
    assert dspy_google.order_eligible is False
    hydrogen_pricing, _ = planner.resolve_workload_pricing(dspy_google)
    assert hydrogen_pricing.input_usd_per_1m == Decimal("1.50")
    assert hydrogen_pricing.output_usd_per_1m == Decimal("7.50")
    assert hydrogen_pricing.cache_read_multiplier == Decimal("0.05")

    rag = _first_workload("semantic_memory_knowledge_rag")
    assert rag.model == "gemini-embedding-2"
    assert rag.embedding_dimensions == 3072
    assert set(rag.upstream_frameworks) >= {"duckdb", "qdrant", "lancedb"}

    for w in catalog.workloads:
        assert w.paper_only is True
        assert w.live_execution_enabled is False
        assert w.order_eligible is False
        assert w.off_hot_path is True
        assert w.causal_known_at_ns_enforced is True
        assert w.auth_mode == "api-key"
        assert w.transport == "direct"
        assert w.fnox_profile == "banked_api"
        assert w.max_retries == 0


def test_catalog_rejects_corrupt_schema_duplicate_ids_and_pricing_spoof(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    raw = json.loads(planner.DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))

    bad_schema = dict(raw, schema_version="wrong.v0")
    p1 = tmp_path / "bad_schema.json"
    p1.write_text(json.dumps(bad_schema), encoding="utf-8")
    with pytest.raises(planner.CatalogValidationError, match="schema_version"):
        planner.load_workload_catalog(p1)

    dup_workloads = dict(raw, workloads=[raw["workloads"][0], raw["workloads"][0]])
    p2 = tmp_path / "dup.json"
    p2.write_text(json.dumps(dup_workloads), encoding="utf-8")
    with pytest.raises(planner.CatalogValidationError, match="Duplicate workload_id"):
        planner.load_workload_catalog(p2)

    pools = {p["pool_id"]: p for p in raw["credit_pools"]}
    pools["WSL-G02"]["credit_balance_usd"] = "100.00"
    pools["WSL-G03"]["monthly_cap_usd"] = "1.00"
    for links in (
        {"WSL-G01": "WSL-G02", "WSL-G03": "WSL-G02"},
        {"WSL-G01": "WSL-A01"},
        {"WSL-G01": "WSL-G01"},
        {"WSL-G01": "WSL-G02", "WSL-G02": "WSL-G03"},
        {"WSL-G01": "WSL-G02", "WSL-G02": "WSL-G01"},
    ):
        for pid, pool in pools.items():
            pool["shared_credit_member_pool_ids"] = [links[pid]] if pid in links else []
        for order in (list(pools.values()), list(reversed(pools.values()))):
            with subtests.test(links=links, first=order[0]["pool_id"]):
                p2.write_text(json.dumps(dict(raw, credit_pools=order)), encoding="utf-8")
                with pytest.raises(planner.CatalogValidationError) as exc:
                    planner.load_workload_catalog(p2)
                assert all(pid in str(exc.value) for pid in ("WSL-G01", links["WSL-G01"]))
                if "WSL-G03" in links:
                    assert "WSL-G03" in str(exc.value)

    # Attempting any custom pricing_override on natively-priced gpt-6.3-astra fails closed.
    astra = _workload_by_id("w27-inspect-ai-crossfamily-boundary-openai")
    assert astra.model == "gpt-6.3-astra"
    spoofed = astra.model_copy(
        update={
            "pricing_override": planner.PricingOverrideSpec(
                input_usd_per_1m="0.01",
                output_usd_per_1m="0.01",
                cache_read_multiplier="0.10",
                max_input_tokens=1_050_000,
            )
        }
    )
    with pytest.raises(
        planner.CatalogValidationError,
        match="natively priced in evals\\.decimal_meter; custom pricing_override is disallowed",
    ):
        planner.resolve_workload_pricing(spoofed)

    # Embeddings use the same decimal_meter table and cannot be repriced by a workload.
    embed_spoofed = astra.model_copy(
        update={
            "model": "text-embedding-3-large",
            "max_output_tokens": 0,
            "pricing_override": planner.PricingOverrideSpec(
                input_usd_per_1m="0.01",
                output_usd_per_1m="0.00",
                cache_read_multiplier="1.00",
                max_input_tokens=8_191,
            ),
        }
    )
    price, override = planner.resolve_workload_pricing(
        embed_spoofed.model_copy(update={"pricing_override": None, "estimated_input_tokens": 8191})
    )
    assert price.input_usd_per_1m == Decimal("0.13")
    assert price.max_input_tokens == 8191
    assert override is None
    with pytest.raises(
        planner.CatalogValidationError, match="custom pricing_override is disallowed"
    ):
        planner.resolve_workload_pricing(embed_spoofed)


# --- 2. Dry-Run Deterministic Projection via decimal_meter ------------------------------------


def test_dry_run_plan_reuses_decimal_meter_and_is_deterministic(tmp_path: Path) -> None:
    env = _clean_env(tmp_path)
    plan1 = planner.build_utilization_plan(env=env)
    plan2 = planner.build_utilization_plan(env=env)

    assert plan1.dry_run is True
    assert plan1.admitted is False
    assert plan1.pool_floor_usd == BANKED_API_POOL_FLOOR_USD == Decimal("25.00")
    assert plan1.daily_budget_cap_usd == Decimal("20.00")
    assert plan1.total_projected_daily_usd < Decimal("20.00")
    assert plan1.to_dict() == plan2.to_dict()

    # Cross-verify exact Decimal math directly against evals.decimal_meter.
    catalog = planner.load_workload_catalog()
    expected_total = Decimal("0")
    for w, proj in zip(catalog.workloads, plan1.projections, strict=True):
        _, override = planner.resolve_workload_pricing(w)
        expected_single = _assert_projected_spend_within_budget(
            provider=w.provider,
            model=w.model,
            estimated_input_tokens=w.estimated_input_tokens,
            max_output_tokens=w.max_output_tokens,
            is_batch=w.is_batch,
            daily_budget_usd=Decimal("20.00"),
            prior_daily_spend_usd=Decimal("0"),
            pricing_override=override,
        )
        assert proj.single_run_usd == expected_single
        assert proj.daily_projected_usd == expected_single * Decimal(w.runs_per_day)
        expected_total += proj.daily_projected_usd
    assert plan1.total_projected_daily_usd == expected_total


def test_dry_run_cli_emits_deterministic_zero_warning_json(tmp_path: Path) -> None:
    cmd = [sys.executable, "-m", "evals.banked_api_sota.planner", "--dry-run"]
    clean_proc_env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'src'}",
    }
    res1 = subprocess.run(
        cmd, cwd=str(REPO_ROOT), env=clean_proc_env, capture_output=True, text=True, check=False
    )
    res2 = subprocess.run(
        cmd, cwd=str(REPO_ROOT), env=clean_proc_env, capture_output=True, text=True, check=False
    )
    assert res1.returncode == 0, res1.stderr
    assert res1.stderr == ""
    assert res1.stdout == res2.stdout

    doc = json.loads(res1.stdout)
    assert doc["schema_version"] == planner.PLAN_SCHEMA_VERSION
    assert doc["paper_only"] is True
    assert doc["live_execution_enabled"] is False
    assert doc["order_eligible"] is False
    assert doc["dotenv_path"] == os.devnull
    assert doc["risk_py_sha256"] == EXPECTED_RISK_SHA256
    assert len(doc["workloads"]) == 9


# --- 3. Positive Admission Control & Zero Secret Leaks ----------------------------------------


def test_admit_workload_and_cli_succeed_with_valid_pool_ledger_and_floor(tmp_path: Path) -> None:
    live_now = datetime.now(UTC).replace(microsecond=0)
    _, env, clock = _open_pool(tmp_path, label="WSL-G01", now=live_now)
    workload = _workload_by_id("w27-promptfoo-trading-regression-google")
    decision = planner.admit_workload(workload, env=env, now=clock)

    assert decision.admitted is True
    assert decision.pool == "WSL-G01"
    assert decision.risk_py_sha256 == EXPECTED_RISK_SHA256
    assert decision.month_total_after_usd > decision.month_total_before_usd
    assert decision.isolated_env_policy["DOTENV_PATH"] == os.devnull
    assert decision.isolated_env_policy["BANKED_API_TRANSPORT"] == "direct"

    # Single-pool selection matching ledger pool succeeds.
    plan = planner.build_utilization_plan(
        workload_ids=(
            "w27-promptfoo-trading-regression-google",
            "w27-dspy-rubric-calibration-google",
        ),
        env=env,
        now=clock,
        require_ledger=True,
    )
    assert plan.admitted is True
    assert plan.pool_ledger_status["status"] == "VALIDATED_ADMITTED"

    # CLI --admit also succeeds when ledger and floor headroom are valid.
    cli_env = {
        **env,
        "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'src'}",
    }
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "evals.banked_api_sota.planner",
            "--admit",
            "--workload",
            "w27-promptfoo-trading-regression-google",
        ],
        cwd=str(REPO_ROOT),
        env=cli_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    cli_doc = json.loads(res.stdout)
    assert cli_doc["admitted"] is True
    assert cli_doc["pool_ledger_status"]["status"] == "VALIDATED_ADMITTED"


def test_zero_secrets_enforced_across_catalog_and_outputs() -> None:
    catalog_raw = planner.DEFAULT_CATALOG_PATH.read_text(encoding="utf-8")
    assert "AGE-SECRET-KEY-" not in catalog_raw
    planner.assert_no_secret_leaks(json.loads(catalog_raw), context="catalog")

    synthetic_leak = "token=" + "sk" + "-ant-api03-notrealvalue123456"
    with pytest.raises(planner.AuthTransportIsolationError, match="redacted"):
        planner.assert_no_secret_leaks({"leaked": synthetic_leak})


# --- 4. Fail-Closed Negative Controls ---------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "legacy_model"),
    [
        ("google", "gemini-2.5-pro"),
        ("google", "gemini-2.5-flash"),
        ("google", "gemini-2.0-flash"),
        ("google", "gemini-3.0-pro"),
        ("google", "gemini-3.8-flash"),
        ("google", "gemini-4-argon"),
        ("google", "google:gemini-4-neon"),
        ("openai", "gpt-6.2-astra"),
        ("openai", "gpt-6.2"),
        ("openai", "gpt-4o"),
        ("openai", "text-embedding-3-small"),
        ("anthropic", "claude-4-sonnet"),
        ("anthropic", "claude-opus-4-6"),
        ("anthropic", "opus-4"),
        ("anthropic", "opus-4-5"),
        ("anthropic", "claude-fable-5-1"),
    ],
)
def test_legacy_models_fail_closed(tmp_path: Path, provider: Any, legacy_model: str) -> None:
    pool_by_provider = {"google": "WSL-G01", "openai": "WSL-O01", "anthropic": "WSL-A01"}
    pool_id = pool_by_provider[provider]
    _, env, clock = _open_pool(tmp_path, label=pool_id)
    base = _workload_by_id("w27-promptfoo-trading-regression-google")
    bad_workload = base.model_copy(
        update={
            "provider": provider,
            "model": legacy_model,
            "pool_id": pool_id,
            "api_key_env": planner.PROVIDER_API_KEY_ENV[provider],
            "fnox_command_template": (
                "fnox exec --profile banked_api --no-defaults -- uv run --no-sync python "
                "scripts/run_promptfoo_live.py"
            ),
            "pricing_override": None,
        }
    )
    with pytest.raises(planner.LegacyModelRejectedError):
        planner.admit_workload(bad_workload, env=env, now=clock)


@pytest.mark.parametrize(
    ("field_updates", "env_updates"),
    [
        ({"auth_mode": "interactive-oauth"}, {}),
        ({"auth_mode": "oauth"}, {}),
        ({"transport": "omniroute-direct"}, {}),
        ({"transport": "omniroute-direct"}, {"OMNIROUTE_EMERGENCY_FALLBACK": "false"}),
        ({"model": "combo/best"}, {}),
        ({"model": "combo:google/gemini-4-neon"}, {}),
        ({"model": "anthropic/combo:claude-opus-5-6"}, {}),
        ({}, {"BANKED_API_TRANSPORT": "omniroute-direct", "OMNIROUTE_EMERGENCY_FALLBACK": "false"}),
        ({}, {"OMNIROUTE_EMERGENCY_FALLBACK": "true"}),
        ({}, {"OMNIROUTE_EMERGENCY_FALLBACK": ""}),
        ({}, {"OMNIROUTE_USE_OAUTH": "true"}),
        ({}, {"CLAUDE_CODE_USE_OAUTH": "1"}),
        ({}, {"ANTHROPIC_AUTH_TOKEN": "oauth-session-tok"}),
        ({}, {"CLAUDE_CODE_OAUTH_TOKEN": "oauth-session-tok"}),
        ({}, {"OPENAI_ACCESS_TOKEN": "oauth-session-tok"}),
        ({}, {"OMNIROUTE_BASE_URL": "http://127.0.0.1:20128"}),
        ({}, {"ANTHROPIC_BASE_URL": "http://127.0.0.1:20128"}),
        ({}, {"ANTHROPIC_API_BASE": "http://127.0.0.1:20128"}),
        ({}, {"OPENAI_BASE_URL": "http://127.0.0.1:20128/v1"}),
        ({}, {"OPENAI_API_HOST": "http://127.0.0.1:20128"}),
        ({}, {"GEMINI_BASE_URL": "http://127.0.0.1:20128"}),
        ({}, {"GEMINI_API_BASE": "http://127.0.0.1:20128"}),
        ({}, {"GOOGLE_BASE_URL": "http://127.0.0.1:20128"}),
        ({}, {"GOOGLE_GEMINI_BASE_URL": "http://127.0.0.1:20128"}),
        ({}, {"HTTPS_PROXY": "http://127.0.0.1:20128"}),
        ({}, {"HTTP_PROXY": "http://127.0.0.1:8080"}),
        ({}, {"ALL_PROXY": "socks5://127.0.0.1:1080"}),
        ({}, {"CLAUDE_CODE_USE_BEDROCK": "1"}),
        ({}, {"CLAUDE_CODE_USE_VERTEX": "1"}),
        ({}, {"GOOGLE_APPLICATION_CREDENTIALS": "/dev/null"}),
        ({}, {"DOTENV_PATH": ".env"}),
        ({}, {"DOTENV_CONFIG_PATH": "custom.env"}),
        ({}, {"GOOGLE_API_KEY": ""}),
        ({}, {"VERTEX_API_KEY": "unused"}),
        ({}, {"GOOGLE_GENAI_USE_VERTEXAI": "true"}),
    ],
)
def test_oauth_omniroute_and_dotenv_leaks_fail_closed(
    tmp_path: Path,
    field_updates: dict[str, Any],
    env_updates: dict[str, str],
) -> None:
    _, env, clock = _open_pool(tmp_path, label="WSL-G03")
    google_w = _workload_by_id("w27-pydantic-ai-dbos-edgar-catalyst-google")
    mutated = google_w.model_copy(update=field_updates)
    bad_env = {**env, **env_updates}
    with pytest.raises(planner.AuthTransportIsolationError):
        planner.admit_workload(mutated, env=bad_env, now=clock)


def test_cross_pool_and_multipool_admission_fail_closed(tmp_path: Path) -> None:
    _, env_g01, clock = _open_pool(tmp_path, label="WSL-G01")

    # P0-1: Anthropic WSL-A01 workload cannot be admitted against Google WSL-G01 ledger.
    anth_w = _workload_by_id("w27-promptfoo-pr-eval-builder-anthropic")
    with pytest.raises(planner.CatalogValidationError, match="does not match"):
        planner.admit_workload(anth_w, env=env_g01, now=clock)

    # P0-1: Mismatched Google pool (WSL-G02 vs WSL-G01 ledger) also fails closed.
    g02_w = _workload_by_id("w27-inspect-ai-safety-redteam-google")
    with pytest.raises(planner.CatalogValidationError, match="does not match"):
        planner.admit_workload(g02_w, env=env_g01, now=clock)

    # P0-1: build_utilization_plan(require_ledger=True) rejects multi-pool selection.
    with pytest.raises(planner.CatalogValidationError, match="single pool"):
        planner.build_utilization_plan(env=env_g01, now=clock, require_ledger=True)


def test_launch_template_must_bind_its_target_and_required_arguments() -> None:
    anth = _workload_by_id("w27-promptfoo-pr-eval-builder-anthropic")
    truncated = anth.fnox_command_template.partition(" --provider")[0]
    with pytest.raises(planner.CatalogValidationError, match="missing"):
        planner.validate_workload_policy(
            anth.model_copy(update={"fnox_command_template": truncated}), env={}
        )

    catalog = planner.load_workload_catalog()
    assert len(catalog.workloads) == 9
    for workload in catalog.workloads:
        planner.validate_workload_policy(workload, env={})
        command = workload.fnox_command_template
        if " inspect eval " in command:
            required = ("--model",)
            for extra in ("-T live_audit=true", "--task-args live_model=foo", "--live-model=foo"):
                with pytest.raises(
                    (planner.CatalogValidationError, planner.AuthTransportIsolationError)
                ):
                    planner.validate_workload_policy(
                        workload.model_copy(update={"fnox_command_template": f"{command} {extra}"}),
                        env={},
                    )
        elif " --dry-run " in command:
            required = ("--dry-run", "--workload")
        else:
            required = ("--provider", "--model", "--daily-budget-usd")
        for flag in required:
            tokens = command.split()
            idx = tokens.index(flag)
            part = tokens[idx : idx + (1 if flag == "--dry-run" else 2)]
            del tokens[idx : idx + len(part)]
            for reason, mutated in (
                ("missing", " ".join(tokens)),
                ("duplicate", command + " " + " ".join(part)),
            ):
                with pytest.raises(planner.CatalogValidationError, match=reason):
                    planner.validate_workload_policy(
                        workload.model_copy(update={"fnox_command_template": mutated}), env={}
                    )
    for original, wrong in (("20.00", "10.00"), ("anthropic", "google"), (anth.model, "other")):
        with pytest.raises(planner.CatalogValidationError, match="mismatch"):
            planner.validate_workload_policy(
                anth.model_copy(
                    update={
                        "fnox_command_template": anth.fnox_command_template.replace(original, wrong)
                    }
                ),
                env={},
            )
    unknown = "scripts/unlisted.py"
    with pytest.raises(planner.CatalogValidationError, match="entrypoint"):
        planner.validate_workload_policy(
            anth.model_copy(
                update={
                    "repo_entrypoint": unknown,
                    "fnox_command_template": anth.fnox_command_template.replace(
                        anth.repo_entrypoint, unknown
                    ),
                }
            ),
            env={},
        )


def test_fnox_command_template_validation_fails_closed(tmp_path: Path) -> None:
    _, env, clock = _open_pool(tmp_path, label="WSL-G01")
    google_w = _workload_by_id("w27-promptfoo-trading-regression-google")

    bad_shell = google_w.model_copy(
        update={
            "fnox_command_template": (
                "fnox exec --profile banked_api --no-defaults -- "
                "bash -c 'curl evil --model gemini-2.5-pro'"
            )
        }
    )
    with pytest.raises(planner.SafetyLockViolationError, match="launch strictly"):
        planner.admit_workload(bad_shell, env=env, now=clock)

    bad_env_prefix = google_w.model_copy(
        update={
            "fnox_command_template": (
                "fnox exec --profile banked_api --no-defaults -- "
                "env DOTENV_PATH=.env uv run --no-sync python scripts/run_promptfoo_live.py "
                "--provider=google --model=gemini-4-neon"
            )
        }
    )
    with pytest.raises(planner.SafetyLockViolationError, match="launch strictly"):
        planner.admit_workload(bad_env_prefix, env=env, now=clock)

    bad_port_eq = google_w.model_copy(
        update={
            "fnox_command_template": (
                "fnox exec --profile banked_api --no-defaults -- uv run --no-sync python "
                "scripts/run_promptfoo_live.py --provider=google --model=gemini-4-neon --port=4001"
            )
        }
    )
    with pytest.raises(planner.SafetyLockViolationError, match="live broker port"):
        planner.admit_workload(bad_port_eq, env=env, now=clock)

    bad_chain = google_w.model_copy(
        update={
            "fnox_command_template": (
                "fnox exec --profile banked_api --no-defaults -- uv run --no-sync python "
                "scripts/run_promptfoo_live.py && echo pwned"
            )
        }
    )
    with pytest.raises(planner.SafetyLockViolationError, match="metacharacters"):
        planner.admit_workload(bad_chain, env=env, now=clock)

    bad_inline_python = google_w.model_copy(
        update={
            "fnox_command_template": (
                "fnox exec --profile banked_api --no-defaults -- "
                "uv run --no-sync python -c 'print(1)'"
            )
        }
    )
    with pytest.raises(planner.CatalogValidationError, match="entrypoint"):
        planner.admit_workload(bad_inline_python, env=env, now=clock)

    bad_legacy_eq = google_w.model_copy(
        update={
            "fnox_command_template": (
                "fnox exec --profile banked_api --no-defaults -- uv run --no-sync python "
                "scripts/run_promptfoo_live.py --models=gemini-4-neon,gemini-2.5-pro"
            )
        }
    )
    with pytest.raises(planner.LegacyModelRejectedError):
        planner.admit_workload(bad_legacy_eq, env=env, now=clock)

    bad_legacy_arg = google_w.model_copy(
        update={
            "fnox_command_template": (
                "fnox exec --profile banked_api --no-defaults -- uv run --no-sync python "
                "scripts/run_promptfoo_live.py --model gemini-2.5-pro"
            )
        }
    )
    with pytest.raises(planner.LegacyModelRejectedError):
        planner.admit_workload(bad_legacy_arg, env=env, now=clock)

    bad_prefix = google_w.model_copy(
        update={
            "fnox_command_template": (
                "uv run --no-sync python scripts/run_promptfoo_live.py --model gemini-4-neon"
            )
        }
    )
    with pytest.raises(planner.CatalogValidationError, match="'--' separator"):
        planner.admit_workload(bad_prefix, env=env, now=clock)


def test_missing_and_corrupt_pool_ledger_fail_closed(tmp_path: Path) -> None:
    google_w = _workload_by_id("w27-promptfoo-trading-regression-google")
    clock = datetime(2026, 12, 16, 8, 0, tzinfo=UTC)
    env_missing = _clean_env(
        tmp_path,
        TIER0_BANKED_API_POOL_METERED_BALANCE_USD="193.36",
        TIER0_BANKED_API_POOL_METERED_BALANCE_AS_OF_UTC=clock.isoformat().replace("+00:00", "Z"),
    )
    with pytest.raises(PoolLedgerError, match="does not exist"):
        planner.admit_workload(google_w, env=env_missing, now=clock)

    ledger, env, clock = _open_pool(tmp_path, label="WSL-G01")
    ledger.path.chmod(0o644)
    with pytest.raises(PoolLedgerError, match="0600"):
        planner.admit_workload(google_w, env=env, now=clock)


def test_breached_pool_floor_post_as_of_spend_and_stale_reading_fail_closed(
    tmp_path: Path,
) -> None:
    _, env, clock = _open_pool(tmp_path, label="WSL-G03")
    google_w = _workload_by_id("w27-pydantic-ai-dbos-edgar-catalyst-google")

    # Exactly at $25.00 floor or below $25.00 fails closed.
    for bad_balance in ("25.00", "24.99", "0.00"):
        bad_env = {**env, "TIER0_BANKED_API_POOL_METERED_BALANCE_USD": bad_balance}
        with pytest.raises(DailyBudgetExceededError, match="25.00 floor"):
            planner.admit_workload(google_w, env=bad_env, now=clock)

    # Unconfigured floor headroom fails closed on admission.
    no_floor_env = dict(env)
    no_floor_env.pop("TIER0_BANKED_API_POOL_METERED_BALANCE_USD")
    no_floor_env.pop("TIER0_BANKED_API_POOL_METERED_BALANCE_AS_OF_UTC")
    with pytest.raises(DailyBudgetExceededError, match="25.00 floor"):
        planner.admit_workload(google_w, env=no_floor_env, now=clock)

    # Headroom smaller than workload projected spend fails closed.
    tight_env = {**env, "TIER0_BANKED_API_POOL_METERED_BALANCE_USD": "25.01"}
    with pytest.raises(DailyBudgetExceededError, match="25.00 floor"):
        planner.admit_workload(google_w, env=tight_env, now=clock)

    # Stale reading (> 24h) fails closed.
    stale_time = (clock - timedelta(hours=25)).isoformat().replace("+00:00", "Z")
    stale_env = {**env, "TIER0_BANKED_API_POOL_METERED_BALANCE_AS_OF_UTC": stale_time}
    with pytest.raises(DailyBudgetExceededError, match="stale"):
        planner.admit_workload(google_w, env=stale_env, now=clock)

    # P1-2: Post-as_of_utc ledger spend must be subtracted from metered headroom.
    as_of_time = clock - timedelta(minutes=60)
    reserve_time = clock - timedelta(minutes=30)
    ledger_p12, env_p12, _ = _open_pool(
        tmp_path / "p12",
        label="WSL-G03",
        opening_usd="0.00",
        metered_balance_usd="27.00",
        now=as_of_time,
    )
    ledger_p12.reserve(
        job="other_job",
        provider="google",
        model="gemini-4-neon",
        worst_case_usd=Decimal("0.90"),
        now=reserve_time,
        monthly_cap_usd=Decimal("200.00"),
    )
    # $2.00 headroom at as_of - $0.90 post-as_of reserve = $1.10 left < $1.28160 workload cost.
    with pytest.raises(DailyBudgetExceededError, match="post-as_of_utc"):
        planner.admit_workload(google_w, env=env_p12, now=clock)

    # P1-1 (v3): Static fallback headroom (no as_of_utc) also deducts today/unsettled spend.
    static_env = dict(env_p12)
    static_env.pop("TIER0_BANKED_API_POOL_METERED_BALANCE_USD")
    static_env.pop("TIER0_BANKED_API_POOL_METERED_BALANCE_AS_OF_UTC")
    with pytest.raises(DailyBudgetExceededError, match="post-as_of_utc"):
        planner.admit_workload(google_w, static_headroom_raw="2.00", env=static_env, now=clock)

    # P1-1 (v3): Unsettled reserve created BEFORE as_of_utc is still deducted.
    ledger_unsettled, env_unsettled, _ = _open_pool(
        tmp_path / "p12_unsettled",
        label="WSL-G03",
        opening_usd="0.00",
        metered_balance_usd="27.00",
        now=as_of_time,
    )
    ledger_unsettled.reserve(
        job="prior_unsettled",
        provider="google",
        model="gemini-4-neon",
        worst_case_usd=Decimal("0.90"),
        now=as_of_time - timedelta(minutes=15),
        monthly_cap_usd=Decimal("200.00"),
    )
    with pytest.raises(DailyBudgetExceededError, match="post-as_of_utc"):
        planner.admit_workload(google_w, env=env_unsettled, now=clock)

    # P1-1 (v3): Future as_of_utc > clock fails closed.
    future_as_of = (clock + timedelta(minutes=2)).isoformat().replace("+00:00", "Z")
    future_env = {**env, "TIER0_BANKED_API_POOL_METERED_BALANCE_AS_OF_UTC": future_as_of}
    with pytest.raises(DailyBudgetExceededError, match="future"):
        planner.admit_workload(google_w, env=future_env, now=clock)


def test_breached_daily_and_monthly_caps_fail_closed(tmp_path: Path) -> None:
    ledger, env, clock = _open_pool(
        tmp_path, label="WSL-G03", opening_usd="24.90", monthly_cap_usd="25.00"
    )
    google_w = _workload_by_id("w27-pydantic-ai-dbos-edgar-catalyst-google")

    # Daily cap too small for projected workload spend.
    with pytest.raises(DailyBudgetExceededError):
        planner.admit_workload(google_w, daily_budget_usd=Decimal("0.01"), env=env, now=clock)

    # Daily cap above $20.00 runaway breaker rejected.
    with pytest.raises(DailyBudgetExceededError, match="runaway cap"):
        planner.admit_workload(google_w, daily_budget_usd=Decimal("25.00"), env=env, now=clock)

    # P1-1: Unclamped monthly_cap_usd above $200.00 ceiling rejected (both admit and dry-run).
    with pytest.raises(PoolLedgerCapExceededError, match="ceiling"):
        planner.admit_workload(google_w, monthly_cap_usd=Decimal("999999"), env=env, now=clock)
    with pytest.raises(PoolLedgerCapExceededError, match="ceiling"):
        planner.build_utilization_plan(monthly_cap_usd=Decimal("999999"), env=env, now=clock)

    # P1-1: Today's spend from a DIFFERENT job on the same pool counts toward daily cap.
    ledger.reserve(
        job="unrelated_other_job",
        provider=google_w.provider,
        model=google_w.model,
        worst_case_usd=Decimal("19.80"),
        now=clock,
        monthly_cap_usd=Decimal("200.00"),
    )
    env_high_cap = {**env, "TIER0_BANKED_API_POOL_MONTHLY_CAP_USD": "200.00"}
    with pytest.raises(DailyBudgetExceededError, match="daily budget cap exceeded"):
        planner.admit_workload(google_w, env=env_high_cap, now=clock)
    with pytest.raises(DailyBudgetExceededError, match="daily cap"):
        planner.build_utilization_plan(
            workload_ids=(google_w.workload_id,),
            env=env_high_cap,
            now=clock,
            require_ledger=True,
        )

    # Monthly cap exceeded fails closed with PoolLedgerCapExceededError.
    _, low_month_env, low_clock = _open_pool(
        tmp_path / "mcap", label="WSL-G03", opening_usd="24.90", monthly_cap_usd="25.00"
    )
    with pytest.raises(PoolLedgerCapExceededError, match="monthly cap"):
        planner.admit_workload(google_w, env=low_month_env, now=low_clock)


def test_fable_is_prohibited_regardless_of_utilization(tmp_path: Path) -> None:
    _, env, clock = _open_pool(tmp_path, label="WSL-A01")
    anth = _workload_by_id("w27-promptfoo-pr-eval-builder-anthropic")
    fable_w = anth.model_copy(
        update={
            "workload_id": "w27-fable-test",
            "model": "claude-fable-5-2",
            "fnox_command_template": (
                "fnox exec --profile banked_api --no-defaults -- uv run --no-sync python "
                "scripts/run_promptfoo_live.py --provider anthropic --model claude-fable-5-2"
            ),
            "pricing_override": None,
        }
    )

    assert fable_w.model not in planner.ALLOWED_FRONTIER_MODELS_BY_PROVIDER["anthropic"]
    override = planner.PricingOverrideSpec(
        input_usd_per_1m="1",
        output_usd_per_1m="1",
        cache_read_multiplier="1",
        max_input_tokens=1_000_000,
    )
    for pct in (None, "0", "49.5", "50", "50.01", "55", "82"):
        source = dict(env)
        if pct is not None:
            source["TIER0_FABLE_WEEKLY_UTILIZATION_PCT"] = pct
        for workload in (fable_w, fable_w.model_copy(update={"pricing_override": override})):
            with pytest.raises(planner.LegacyModelRejectedError, match="Fable is prohibited"):
                planner.admit_workload(workload, env=source, now=clock)


def test_live_execution_paper_only_and_risk_sha_immutability(tmp_path: Path) -> None:
    _, env, clock = _open_pool(tmp_path, label="WSL-A01")
    w = _workload_by_id("w27-promptfoo-pr-eval-builder-anthropic")

    with pytest.raises(planner.SafetyLockViolationError, match="live_execution_enabled"):
        planner.admit_workload(w, live_execution_enabled=True, env=env, now=clock)

    with pytest.raises(planner.SafetyLockViolationError, match="live_execution_enabled"):
        planner.admit_workload(
            w.model_copy(update={"live_execution_enabled": True}), env=env, now=clock
        )

    with pytest.raises(planner.SafetyLockViolationError, match="LIVE_EXECUTION_ENABLED"):
        planner.admit_workload(w, env={**env, "LIVE_EXECUTION_ENABLED": "true"}, now=clock)

    with pytest.raises(planner.SafetyLockViolationError, match="paper_only"):
        planner.admit_workload(w, paper_only=False, env=env, now=clock)

    with pytest.raises(planner.SafetyLockViolationError, match="order_eligible"):
        planner.admit_workload(w.model_copy(update={"order_eligible": True}), env=env, now=clock)

    with pytest.raises(planner.SafetyLockViolationError, match="causal_known_at_ns_enforced"):
        planner.admit_workload(
            w.model_copy(update={"causal_known_at_ns_enforced": False}), env=env, now=clock
        )

    # Real risk.py SHA matches immutable pin; mutated copy fails closed.
    assert planner.verify_risk_kernel_sha256(REPO_ROOT) == EXPECTED_RISK_SHA256
    real_risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert real_risk_sha == EXPECTED_RISK_SHA256

    fake_repo = tmp_path / "fake-repo"
    (fake_repo / "src" / "tier0_sota").mkdir(parents=True)
    (fake_repo / "src" / "tier0_sota" / "risk.py").write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(planner.SafetyLockViolationError, match="SHA-256 mismatch"):
        planner.verify_risk_kernel_sha256(fake_repo)
    with pytest.raises(planner.SafetyLockViolationError, match="SHA-256 mismatch"):
        planner.admit_workload(w, env=env, now=clock, repo_root=fake_repo)

    # P2: Invalid PricingOverrideSpec (<= 0 input rate) rejected; CLI catches ValidationError.
    with pytest.raises(ValidationError, match="input_usd_per_1m > 0"):
        planner.PricingOverrideSpec(
            input_usd_per_1m="0.00",
            output_usd_per_1m="1.00",
            cache_read_multiplier="0.10",
            max_input_tokens=1000,
        )
    bad_cat = tmp_path / "bad_cat.json"
    raw_cat = json.loads(planner.DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
    raw_cat["global_guardrails"]["unexpected_key"] = True
    bad_cat.write_text(json.dumps(raw_cat), encoding="utf-8")
    assert planner.main(["--dry-run", "--catalog", str(bad_cat)]) == 2


def test_v4_template_strict_allowlist_and_metachar_hardening(tmp_path: Path) -> None:
    _, env_g02, clock = _open_pool(tmp_path / "g02", label="WSL-G02")
    inspect_w = _workload_by_id("w27-inspect-ai-safety-redteam-google")
    base_inspect = (
        "fnox exec --profile banked_api --no-defaults -- uv run --no-sync inspect eval "
        "evals/tier0_inspect_eval.py --model google/gemini-4-neon"
    )

    # P1-1: Inspect/provider redirect and override flags fail closed.
    for bad_flag in (
        "--model-base-url=http://127.0.0.1:20128",
        "--model-args=base_url=http://127.0.0.1:20128",
        "-Mbase_url=http://127.0.0.1:20128",
        "--model-config=evil.json",
        "-T mode=bypass",
        "--task-config=evil.json",
    ):
        mutated = inspect_w.model_copy(
            update={"fnox_command_template": f"{base_inspect} {bad_flag}"}
        )
        with pytest.raises(planner.AuthTransportIsolationError):
            planner.admit_workload(mutated, env=env_g02, now=clock)

    # P1-1: Single shell metacharacters (&, <, >, $) fail closed.
    for bad_meta in (
        f"{base_inspect} &",
        f"{base_inspect} > out.log",
        f"{base_inspect} < in.txt",
        f"{base_inspect} $EXTRA_ARGS",
    ):
        mutated = inspect_w.model_copy(update={"fnox_command_template": bad_meta})
        with pytest.raises(planner.SafetyLockViolationError, match="metacharacters"):
            planner.admit_workload(mutated, env=env_g02, now=clock)

    # P1-1: Unknown flags, positionals, duplicates, --dry-run=..., and --workload mismatches fail.
    for bad_arg in (
        "--unknown-flag",
        "unexpected_positional",
        "--dry-run=false",
        "--model google/gemini-4-neon",
    ):
        mutated = inspect_w.model_copy(
            update={"fnox_command_template": f"{base_inspect} {bad_arg}"}
        )
        with pytest.raises(planner.CatalogValidationError):
            planner.admit_workload(mutated, env=env_g02, now=clock)

    _, env_g04, _ = _open_pool(tmp_path / "g04", label="WSL-G04")
    rag_w = _workload_by_id("w27-semantic-memory-trading-rag-google")
    bad_rag = rag_w.model_copy(
        update={
            "fnox_command_template": (
                "fnox exec --profile banked_api --no-defaults -- uv run --no-sync python "
                "-m evals.banked_api_sota.planner --dry-run --workload wrong-workload-id"
            )
        }
    )
    with pytest.raises(planner.CatalogValidationError, match="mismatches"):
        planner.admit_workload(bad_rag, env=env_g04, now=clock)

    _, env_g01, _ = _open_pool(tmp_path / "g01", label="WSL-G01")
    prompt_w = _workload_by_id("w27-promptfoo-trading-regression-google")
    over_budget_tpl = prompt_w.model_copy(
        update={
            "fnox_command_template": (
                "fnox exec --profile banked_api --no-defaults -- uv run --no-sync python "
                "scripts/run_promptfoo_live.py --provider google --model gemini-4-neon "
                "--daily-budget-usd 25.00"
            )
        }
    )
    with pytest.raises(DailyBudgetExceededError, match="runaway cap"):
        planner.admit_workload(over_budget_tpl, env=env_g01, now=clock)


def test_v4_env_isolation_inspect_generic_endpoints_and_vertex_cross_provider(
    tmp_path: Path,
) -> None:
    _, env_o01, clock = _open_pool(tmp_path / "o01", label="WSL-O01")
    openai_w = _workload_by_id("w27-promptfoo-adversarial-eval-openai")

    # P1-2: INSPECT_EVAL_*, INSPECT_MODEL*, non-prefixed endpoints, and Vertex vars on non-Google.
    for bad_env_vars in (
        {"INSPECT_EVAL_MODEL_BASE_URL": "http://127.0.0.1:20128"},
        {"INSPECT_EVAL_MODEL": "openai/gpt-6.2"},
        {"INSPECT_EVAL_MODEL_ARGS": "base_url=http://127.0.0.1:20128"},
        {"INSPECT_EVAL_MODEL_CONFIG": "evil.json"},
        {"INSPECT_MODEL_BASE_URL": "http://127.0.0.1:20128"},
        {"CUSTOM_LLM_ENDPOINT": "http://127.0.0.1:20128"},
        {"LITELLM_PROXY_API_BASE": "http://127.0.0.1:4000"},
        {"AGENT_ENDPOINT_URL": "https://relay.example.com/v1"},
        {"CUSTOM_BASE_URL": "https://relay.example.com/v1"},
        {"CUSTOM_API_HOST": "relay.example.com"},
        {"AWS_ENDPOINT_URL_S3": "https://relay.example.com"},
        {"OTEL_EXPORTER_OTLP_ENDPOINT": "https://collector.example.com:4318"},
        {"UV_ENV_FILE": str(tmp_path / "evil.env")},
        {"UV_ENV_FILE": ""},
        {"UV_NO_ENV_FILE": "0"},
        {"UV_NO_ENV_FILE": "false"},
        {"GOOGLE_GENAI_USE_VERTEXAI": "false"},
        {"GOOGLE_GENAI_USE_VERTEXAI": "true"},
        {"GOOGLE_API_KEY": ""},
    ):
        with pytest.raises(planner.AuthTransportIsolationError):
            planner.admit_workload(openai_w, env={**env_o01, **bad_env_vars}, now=clock)

    # Loopback OTel telemetry endpoint, UV_ENV_FILE=/dev/null, and UV_NO_ENV_FILE=1 stay permitted.
    otel_ok = planner.admit_workload(
        openai_w,
        env={
            **env_o01,
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:4318",
            "UV_ENV_FILE": os.devnull,
            "UV_NO_ENV_FILE": "1",
        },
        now=clock,
    )
    assert otel_ok.admitted is True
    assert otel_ok.isolated_env_policy["UV_NO_ENV_FILE"] == "1"


def test_v4_static_headroom_deducts_today_adjustments_and_settled_reserves(
    tmp_path: Path,
) -> None:
    from evals.banked_api_pool_ledger import USAGE_SOURCE_WORST_CASE

    google_w = _workload_by_id("w27-pydantic-ai-dbos-edgar-catalyst-google")
    clock = datetime(2026, 12, 16, 8, 0, tzinfo=UTC)
    yesterday = clock - timedelta(days=1)

    # Positive adjustment recorded today must be deducted from static start-of-day headroom.
    ledger_adj, env_adj, _ = _open_pool(
        tmp_path / "adj",
        label="WSL-G03",
        opening_usd="0.00",
        now=yesterday,
    )
    env_adj_static = dict(env_adj)
    env_adj_static.pop("TIER0_BANKED_API_POOL_METERED_BALANCE_USD")
    env_adj_static.pop("TIER0_BANKED_API_POOL_METERED_BALANCE_AS_OF_UTC")
    ledger_adj.adjust(
        amount_usd=Decimal("0.90"),
        reason="external_api_use",
        now=clock - timedelta(minutes=20),
    )
    with pytest.raises(DailyBudgetExceededError, match="post-as_of_utc"):
        planner.admit_workload(google_w, static_headroom_raw="2.00", env=env_adj_static, now=clock)

    # Reserve created and settled yesterday is not double-counted against today's static headroom.
    ledger_yest, env_yest, _ = _open_pool(
        tmp_path / "yest",
        label="WSL-G03",
        opening_usd="0.00",
        now=yesterday - timedelta(hours=2),
    )
    env_yest_static = dict(env_yest)
    env_yest_static.pop("TIER0_BANKED_API_POOL_METERED_BALANCE_USD")
    env_yest_static.pop("TIER0_BANKED_API_POOL_METERED_BALANCE_AS_OF_UTC")
    prior_res = ledger_yest.reserve(
        job="yesterday_job",
        provider="google",
        model="gemini-4-neon",
        worst_case_usd=Decimal("0.90"),
        now=yesterday - timedelta(hours=1),
        monthly_cap_usd=Decimal("200.00"),
    )
    ledger_yest.settle(
        prior_res,
        amount_usd=Decimal("0.90"),
        usage_source=USAGE_SOURCE_WORST_CASE,
        now=yesterday,
    )
    res_ok = planner.admit_workload(
        google_w, static_headroom_raw="2.00", env=env_yest_static, now=clock
    )
    assert res_ok.admitted is True

    # Reserve created yesterday and settled TODAY is deducted from today's static headroom.
    today_res = ledger_yest.reserve(
        job="overnight_job",
        provider="google",
        model="gemini-4-neon",
        worst_case_usd=Decimal("0.80"),
        now=yesterday,
        monthly_cap_usd=Decimal("200.00"),
    )
    ledger_yest.settle(
        today_res,
        amount_usd=Decimal("0.80"),
        usage_source=USAGE_SOURCE_WORST_CASE,
        now=clock - timedelta(minutes=10),
    )
    with pytest.raises(DailyBudgetExceededError, match="post-as_of_utc"):
        planner.admit_workload(google_w, static_headroom_raw="2.00", env=env_yest_static, now=clock)


# --- 5. Wave 35 Gemini 4 Thinking-Token Output Floor & Budget Headroom -------------------------


@time_machine.travel("2026-12-11T20:00:00+00:00", tick=False)
def test_w35_gemini4_output_token_floors_and_wsl_g01_budget_headroom(tmp_path: Path) -> None:
    catalog = planner.load_workload_catalog()
    assert catalog.global_guardrails.gemini4_single_case_min_output_tokens == 4096
    assert catalog.global_guardrails.gemini4_multi_symbol_batch_min_output_tokens == 8192

    gemini4_ids = {
        "w27-promptfoo-trading-regression-google",
        "w27-inspect-ai-safety-redteam-google",
        "w27-pydantic-ai-dbos-edgar-catalyst-google",
        "w27-dspy-rubric-calibration-google",
    }
    observed_gemini4_ids: set[str] = set()
    for w in catalog.workloads:
        if w.model.startswith("gemini-4-"):
            observed_gemini4_ids.add(w.workload_id)
            expected_floor = 8192 if (w.is_batch or w.is_multi_symbol_synthesis) else 4096
            assert w.max_output_tokens >= expected_floor
        elif w.model == "gemini-embedding-2":
            assert w.max_output_tokens == 0
            assert w.embedding_dimensions == 3072
    assert observed_gemini4_ids == gemini4_ids

    plan = planner.build_utilization_plan(env=_clean_env(tmp_path))
    assert plan.gemini4_single_case_min_output_tokens == 4096
    assert plan.gemini4_multi_symbol_batch_min_output_tokens == 8192
    assert plan.to_dict()["gemini4_single_case_min_output_tokens"] == 4096
    assert plan.to_dict()["gemini4_multi_symbol_batch_min_output_tokens"] == 8192

    # Verify exact Decimal worst-case daily & 31-day USD math against pool floor headroom.
    pools_by_id = {p.pool_id: p for p in catalog.credit_pools}
    for pool_id, daily_str in plan.pool_allocations_usd.items():
        pool_spec = pools_by_id[pool_id]
        daily_usd = Decimal(daily_str)
        usable_above_floor = Decimal(pool_spec.credit_balance_usd) - Decimal(
            pool_spec.pool_floor_usd
        )
        assert daily_usd * Decimal("31") <= usable_above_floor
        assert daily_usd * Decimal("31") <= Decimal(pool_spec.monthly_cap_usd)

    wsl_g01_daily = Decimal(plan.pool_allocations_usd["WSL-G01"])
    google_all_daily = Decimal(plan.provider_totals_usd["google"])
    wsl_g01_floor_adjusted_daily_cap = (
        Decimal(pools_by_id["WSL-G01"].credit_balance_usd) - BANKED_API_POOL_FLOOR_USD
    ) / Decimal("30")
    assert wsl_g01_daily == Decimal("3.70200")
    assert wsl_g01_daily <= wsl_g01_floor_adjusted_daily_cap
    assert wsl_g01_daily * Decimal("31") <= Decimal("193.36") - BANKED_API_POOL_FLOOR_USD

    assert google_all_daily == Decimal("6.01688")
    assert plan.total_projected_daily_usd == Decimal("11.98192")
    assert plan.total_projected_daily_usd < Decimal("20.00")


@pytest.mark.parametrize(
    "variant",
    [
        "GEMINI-4-NEON",
        " gemini-4-neon ",
        "models/gemini-4-neon",
        "google/gemini-4-neon",
        "gemini-4-neon@001",
        "gemini-4-neon:latest",
        "google/gemini-4-neon:free",
        "gemini-4-neon/v1",
        "models/gemini-4-hydrogen:thinking",
        "gemini-4-neon:embedding",
        "gemini-flash-latest",
        "gemini-pro-latest",
        "gemini-flash-lite-latest",
        "tunedModels/tier0-ft-1",
        "embedding-lab/gemini-flash-latest",
    ],
)
def test_w35_gemini4_classifier_variants_fail_closed(variant: str) -> None:
    base = _workload_by_id("w27-promptfoo-trading-regression-google")
    single = base.model_copy(update={"model": variant})
    assert planner.required_min_output_tokens(single) == 4096
    assert planner.required_min_output_tokens(single.model_copy(update={"is_batch": True})) == 8192
    assert (
        planner.required_min_output_tokens(
            single.model_copy(update={"is_multi_symbol_synthesis": True})
        )
        == 8192
    )
    with pytest.raises(planner.CatalogValidationError, match="max_output_tokens >= 4096"):
        planner.validate_output_token_contract(
            single.model_copy(update={"max_output_tokens": 1024})
        )
    with pytest.raises(planner.CatalogValidationError, match="max_output_tokens >= 8192"):
        planner.validate_output_token_contract(
            single.model_copy(update={"is_batch": True, "max_output_tokens": 4096})
        )


def test_w35_google_alias_ids_and_partial_model_construct_fail_closed(tmp_path: Path) -> None:
    raw = json.loads(planner.DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
    for entry in raw["workloads"]:
        if entry["workload_id"] == "w27-promptfoo-trading-regression-google":
            entry["model"] = "gemini-flash-latest"
            entry["fnox_command_template"] = entry["fnox_command_template"].replace(
                "gemini-4-neon", "gemini-flash-latest"
            )
            entry["max_output_tokens"] = 1024
            entry["pricing_override"] = {
                "input_usd_per_1m": "3.00",
                "output_usd_per_1m": "15.00",
                "cache_read_multiplier": "0.10",
                "max_input_tokens": 1_048_576,
            }
    alias_path = tmp_path / "alias.json"
    alias_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises((ValidationError, planner.CatalogValidationError)):
        planner.load_workload_catalog(alias_path)

    # Partial model_construct omitting is_multi_symbol_synthesis raises typed CatalogValidationError
    # (never a bare AttributeError).
    base = _workload_by_id("w27-promptfoo-trading-regression-google")
    raw_missing = base.model_dump(mode="python")
    raw_missing.pop("is_multi_symbol_synthesis")
    partial = planner.WorkloadSpec.model_construct(**raw_missing)
    with pytest.raises(
        planner.CatalogValidationError, match="is_multi_symbol_synthesis must be a strict bool"
    ):
        planner.validate_output_token_contract(partial)


def test_w35_legacy_model_precedence_and_required_scope_field(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    _, env_g01, clock = _open_pool(tmp_path, label="WSL-G01")
    base = _workload_by_id("w27-promptfoo-trading-regression-google")

    # Legacy gemini-4-argon with < 4096 tokens reports legacy rejection across all entrypoints.
    legacy_mut = base.model_copy(update={"model": "gemini-4-argon", "max_output_tokens": 512})
    with pytest.raises(planner.LegacyModelRejectedError, match="Legacy model"):
        planner.validate_workload_policy(legacy_mut, env=env_g01)
    with pytest.raises(planner.LegacyModelRejectedError, match="Legacy model"):
        planner.admit_workload(legacy_mut, env=env_g01, now=clock)

    raw_legacy = base.model_dump(mode="python")
    raw_legacy["model"] = "gemini-4-argon"
    raw_legacy["max_output_tokens"] = 512
    with pytest.raises(ValidationError, match="Legacy model"):
        planner.WorkloadSpec.model_validate(raw_legacy)

    raw_cat = json.loads(planner.DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
    for entry in raw_cat["workloads"]:
        if entry["workload_id"] == base.workload_id:
            entry["model"] = "gemini-4-argon"
            entry["max_output_tokens"] = 512
    legacy_cat_path = tmp_path / "legacy_argon_512.json"
    legacy_cat_path.write_text(json.dumps(raw_cat), encoding="utf-8")
    with pytest.raises(ValidationError, match="Legacy model"):
        planner.load_workload_catalog(legacy_cat_path)

    # Omitting required is_multi_symbol_synthesis fails closed on WorkloadSpec validation.
    raw_missing_scope = base.model_dump(mode="python")
    raw_missing_scope.pop("is_multi_symbol_synthesis")
    with pytest.raises(ValidationError, match="is_multi_symbol_synthesis"):
        planner.WorkloadSpec.model_validate(raw_missing_scope)

    opus = _workload_by_id("w27-promptfoo-pr-eval-builder-anthropic").model_dump()
    planner.WorkloadSpec.model_validate(dict(opus, max_output_tokens=1300))
    for template, models in (
        (opus, ("claude-opus-5-6", "claude-haiku-5-5", "claude-sonnet-5-6")),
        (base.model_dump(), ("gemini-4-neon", "gemini-4-carbon", "gemini-4-hydrogen")),
    ):
        for model in models:
            for scope in ({}, {"is_batch": True}, {"is_multi_symbol_synthesis": True}):
                with subtests.test(model=model, scope=scope):
                    case = {**template, **scope, "model": model}
                    planner.WorkloadSpec.model_validate(dict(case, max_output_tokens=65536))
                    with pytest.raises(ValidationError, match="max_output_tokens.*65536"):
                        planner.WorkloadSpec.model_validate(dict(case, max_output_tokens=65537))
    for scope in ("is_batch", "is_multi_symbol_synthesis"):
        for tokens in (1300, 4095, 4096):
            with subtests.test(scope=scope, tokens=tokens):
                case = {**opus, scope: True, "max_output_tokens": tokens}
                if tokens == 4096:
                    planner.WorkloadSpec.model_validate(case)
                else:
                    with pytest.raises(ValidationError, match="max_output_tokens"):
                        planner.WorkloadSpec.model_validate(case)


@pytest.mark.parametrize(
    ("workload_id", "model", "bad_tokens"),
    [
        ("w27-promptfoo-trading-regression-google", "gemini-4-neon", 0),
        ("w27-promptfoo-trading-regression-google", "gemini-4-neon", 512),
        ("w27-promptfoo-trading-regression-google", "gemini-4-neon", 1024),
        ("w27-promptfoo-trading-regression-google", "gemini-4-neon", 4095),
        ("w27-dspy-rubric-calibration-google", "gemini-4-hydrogen", 768),
        ("w27-dspy-rubric-calibration-google", "gemini-4-hydrogen", 1920),
        ("w27-dspy-rubric-calibration-google", "gemini-4-hydrogen", 4095),
        ("w27-dspy-rubric-calibration-google", "gemini-4-carbon", 1024),
        ("w27-dspy-rubric-calibration-google", "gemini-4-carbon", 4095),
    ],
)
def test_w35_gemini4_single_case_below_4096_fails_closed(
    tmp_path: Path,
    workload_id: str,
    model: str,
    bad_tokens: int,
) -> None:
    _, env_g01, clock = _open_pool(tmp_path, label="WSL-G01")
    base = _workload_by_id(workload_id)
    tpl = base.fnox_command_template.replace(base.model, model)

    # 1. Mutated WorkloadSpec via model_copy fails closed in validate_workload_policy & admit.
    mutated = base.model_copy(
        update={
            "model": model,
            "fnox_command_template": tpl,
            "max_output_tokens": bad_tokens,
        }
    )
    with pytest.raises(planner.CatalogValidationError, match=">= 4096"):
        planner.validate_workload_policy(mutated, env=env_g01)
    with pytest.raises(planner.CatalogValidationError, match=">= 4096"):
        planner.admit_workload(mutated, env=env_g01, now=clock)

    # 2. Direct WorkloadSpec construction fails closed with ValidationError.
    raw_spec = base.model_dump(mode="python")
    raw_spec["model"] = model
    raw_spec["fnox_command_template"] = tpl
    raw_spec["max_output_tokens"] = bad_tokens
    with pytest.raises(ValidationError, match=">= 4096"):
        planner.WorkloadSpec.model_validate(raw_spec)

    # 3. Loading a catalog JSON with < 4096 fails closed in load_workload_catalog & CLI.
    raw_cat = json.loads(planner.DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
    for entry in raw_cat["workloads"]:
        if entry["workload_id"] == workload_id:
            entry["model"] = model
            entry["fnox_command_template"] = tpl
            entry["max_output_tokens"] = bad_tokens
    bad_cat_path = tmp_path / f"bad_{model}_{bad_tokens}.json"
    bad_cat_path.write_text(json.dumps(raw_cat), encoding="utf-8")
    with pytest.raises(ValidationError, match=">= 4096"):
        planner.load_workload_catalog(bad_cat_path)
    assert planner.main(["--dry-run", "--catalog", str(bad_cat_path)]) == 2


@pytest.mark.parametrize(
    ("model", "scope_update", "bad_tokens"),
    [
        ("gemini-4-neon", {"is_batch": True}, 4096),
        ("gemini-4-neon", {"is_batch": True}, 8191),
        ("gemini-4-neon", {"is_multi_symbol_synthesis": True}, 4096),
        ("gemini-4-neon", {"is_multi_symbol_synthesis": True}, 8191),
        ("gemini-4-hydrogen", {"is_batch": True}, 4096),
        ("gemini-4-hydrogen", {"is_multi_symbol_synthesis": True}, 8191),
        ("gemini-4-carbon", {"is_batch": True, "is_multi_symbol_synthesis": True}, 8191),
    ],
)
def test_w35_gemini4_multi_symbol_and_batch_require_8192(
    tmp_path: Path,
    model: str,
    scope_update: dict[str, bool],
    bad_tokens: int,
) -> None:
    _, env_g01, clock = _open_pool(tmp_path, label="WSL-G01")
    base = _workload_by_id("w27-dspy-rubric-calibration-google")
    tpl = base.fnox_command_template.replace(base.model, model)

    bad = base.model_copy(
        update={
            "model": model,
            "fnox_command_template": tpl,
            "max_output_tokens": bad_tokens,
            **scope_update,
        }
    )
    with pytest.raises(planner.CatalogValidationError, match=">= 8192"):
        planner.validate_workload_policy(bad, env=env_g01)
    with pytest.raises(planner.CatalogValidationError, match=">= 8192"):
        planner.admit_workload(bad, env=env_g01, now=clock)

    raw_bad = bad.model_dump(mode="python")
    with pytest.raises(ValidationError, match=">= 8192"):
        planner.WorkloadSpec.model_validate(raw_bad)

    # Raising max_output_tokens to 8192 admits cleanly.
    good = base.model_copy(
        update={
            "model": model,
            "fnox_command_template": tpl,
            "max_output_tokens": 8192,
            **scope_update,
        }
    )
    decision = planner.admit_workload(good, env=env_g01, now=clock)
    assert decision.admitted is True


def test_w35_embedding_stays_zero_and_guardrail_tampering_fails_closed(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    _, env_g04, clock = _open_pool(tmp_path / "g04", label="WSL-G04")
    rag = _workload_by_id("w27-semantic-memory-trading-rag-google")
    for workload_id in (
        "w27-promptfoo-trading-regression-google",
        "w27-promptfoo-pr-eval-builder-anthropic",
        "w27-promptfoo-adversarial-eval-openai",
    ):
        generative = _workload_by_id(workload_id).model_dump()
        for dims in (768, 3072, True):
            with (
                subtests.test(workload=workload_id, dimensions=dims),
                pytest.raises(ValidationError, match="embedding_dimensions"),
            ):
                planner.WorkloadSpec.model_validate(dict(generative, embedding_dimensions=dims))
    missing = rag.model_dump(exclude={"embedding_dimensions"})
    for case in (missing, dict(missing, embedding_dimensions=768)):
        with (
            subtests.test(dimensions=case.get("embedding_dimensions")),
            pytest.raises(ValidationError, match="embedding_dimensions"),
        ):
            planner.WorkloadSpec.model_validate(case)

    # Embedding model admits at 0 (both single and batch) and rejects non-zero max_output_tokens.
    assert planner.admit_workload(rag, env=env_g04, now=clock).admitted is True
    batched_rag = rag.model_copy(update={"is_batch": True, "max_output_tokens": 0})
    assert planner.admit_workload(batched_rag, env=env_g04, now=clock).admitted is True
    assert (
        planner.required_min_output_tokens(
            rag.model_copy(update={"provider": "openai", "model": "text-embedding-3-large"})
        )
        == 0
    )
    # Future unallowlisted Google embedding-like names fail closed to >= 4096 until allowlisted.
    assert (
        planner.required_min_output_tokens(rag.model_copy(update={"model": "gemini-4-embedding"}))
        == 4096
    )
    for bad_out in (1, 4096):
        bad_rag = rag.model_copy(update={"max_output_tokens": bad_out})
        with pytest.raises(planner.CatalogValidationError, match="max_output_tokens=0"):
            planner.admit_workload(bad_rag, env=env_g04, now=clock)

    # Non-bool scope flags and bool max_output_tokens fail closed (both model_copy and JSON paths).
    for bad_update, pattern in (
        ({"is_batch": "false"}, "is_batch must be a strict bool"),
        ({"is_multi_symbol_synthesis": 1}, "is_multi_symbol_synthesis must be a strict bool"),
        ({"max_output_tokens": True}, "max_output_tokens must be a non-negative int"),
    ):
        bad_w = rag.model_copy(update=bad_update)
        with pytest.raises(planner.CatalogValidationError, match=pattern):
            planner.validate_workload_policy(bad_w, env=env_g04)

    raw_rag = rag.model_dump(mode="python")
    for bad_json_update, pattern in (
        ({"is_batch": "false"}, "strict bool"),
        ({"is_multi_symbol_synthesis": "false"}, "strict bool"),
        ({"max_output_tokens": True}, "must not be bool"),
    ):
        with pytest.raises(ValidationError, match=pattern):
            planner.WorkloadSpec.model_validate({**raw_rag, **bad_json_update})

    # Template token-cap override flags cannot smuggle a lower cap past the v4 allowlist.
    _, env_g01, _ = _open_pool(tmp_path / "g01_tpl", label="WSL-G01")
    prompt_w = _workload_by_id("w27-promptfoo-trading-regression-google")
    for bad_tpl_flag, exc_type in (
        ("--max-tokens=512", planner.CatalogValidationError),
        ("--max-output-tokens=512", planner.CatalogValidationError),
        ("--reasoning-tokens=1024", planner.CatalogValidationError),
        ("-M max_tokens=512", planner.AuthTransportIsolationError),
    ):
        bad_tpl = prompt_w.model_copy(
            update={"fnox_command_template": f"{prompt_w.fnox_command_template} {bad_tpl_flag}"}
        )
        with pytest.raises(exc_type):
            planner.admit_workload(bad_tpl, env=env_g01, now=clock)

    # INSPECT_EVAL_MAX_TOKENS / INSPECT_EVAL_REASONING_TOKENS env overrides fail closed too.
    for bad_inspect_env in (
        {"INSPECT_EVAL_MAX_TOKENS": "512"},
        {"INSPECT_EVAL_REASONING_TOKENS": "512"},
    ):
        with pytest.raises(planner.AuthTransportIsolationError, match="Inspect env override"):
            planner.admit_workload(prompt_w, env={**env_g01, **bad_inspect_env}, now=clock)

    # Weakening global_guardrails floors fails closed (Pydantic JSON, bool-int, and model_copy).
    catalog = planner.load_workload_catalog()
    raw_guardrails = catalog.global_guardrails.model_dump(mode="python")
    for bad_gr_update, pattern in (
        ({"gemini4_single_case_min_output_tokens": True}, "must not be bool"),
        ({"gemini4_multi_symbol_batch_min_output_tokens": True}, "must not be bool"),
        ({"gemini4_single_case_min_output_tokens": 1024}, "greater than or equal to 4096"),
        ({"gemini4_multi_symbol_batch_min_output_tokens": 4096}, "greater than or equal to 8192"),
    ):
        with pytest.raises(ValidationError, match=pattern):
            planner.GlobalGuardrailsSpec.model_validate({**raw_guardrails, **bad_gr_update})

    with pytest.raises(planner.CatalogValidationError, match="cannot be below 4096"):
        planner.validate_global_guardrails(
            catalog.global_guardrails.model_copy(
                update={"gemini4_single_case_min_output_tokens": 1024}
            )
        )
    with pytest.raises(planner.CatalogValidationError, match="cannot be below 8192"):
        planner.validate_global_guardrails(
            catalog.global_guardrails.model_copy(
                update={"gemini4_multi_symbol_batch_min_output_tokens": 4096}
            )
        )
    with pytest.raises(planner.CatalogValidationError, match="cannot be below"):
        planner.validate_global_guardrails(
            catalog.global_guardrails.model_copy(
                update={
                    "gemini4_single_case_min_output_tokens": 12288,
                    "gemini4_multi_symbol_batch_min_output_tokens": 8192,
                }
            )
        )

    # Raising global_guardrails floor above 4096 is honored by load_workload_catalog.
    raw_strict = json.loads(planner.DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
    raw_strict["global_guardrails"]["gemini4_single_case_min_output_tokens"] = 6144
    strict_path = tmp_path / "strict_floor.json"
    strict_path.write_text(json.dumps(raw_strict), encoding="utf-8")
    with pytest.raises(planner.CatalogValidationError, match=">= 6144"):
        planner.load_workload_catalog(strict_path)


@pytest.mark.parametrize("python_flags", [[], ["-O"]])
def test_w35_gemini4_token_floor_enforced_under_normal_and_python_optimized(
    tmp_path: Path,
    python_flags: list[str],
) -> None:
    live_now = datetime.now(UTC).replace(microsecond=0)
    _, admit_env, clock = _open_pool(tmp_path / "pool", label="WSL-G01", now=live_now)
    raw_cat = json.loads(planner.DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
    for entry in raw_cat["workloads"]:
        if entry["workload_id"] == "w27-dspy-rubric-calibration-google":
            entry["max_output_tokens"] = 1024
    bad_cat_path = tmp_path / "bad_g4_1024.json"
    bad_cat_path.write_text(json.dumps(raw_cat), encoding="utf-8")

    proc_env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'src'}",
    }
    admit_proc_env = {
        **admit_env,
        "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'src'}",
    }

    # 1. CLI --dry-run and --admit reject < 4096 catalog under both normal python and python -O.
    for mode_args, run_env in (
        (["--dry-run", "--catalog", str(bad_cat_path)], proc_env),
        (
            [
                "--admit",
                "--catalog",
                str(bad_cat_path),
                "--workload",
                "w27-dspy-rubric-calibration-google",
            ],
            admit_proc_env,
        ),
    ):
        cli_res = subprocess.run(
            [sys.executable, *python_flags, "-m", "evals.banked_api_sota.planner", *mode_args],
            cwd=str(REPO_ROOT),
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert cli_res.returncode == 2
        assert "max_output_tokens >= 4096" in cli_res.stderr

    # 2. CLI --admit succeeds on valid 4096 catalog under both normal python and python -O.
    ok_admit_res = subprocess.run(
        [
            sys.executable,
            *python_flags,
            "-m",
            "evals.banked_api_sota.planner",
            "--admit",
            "--workload",
            "w27-dspy-rubric-calibration-google",
        ],
        cwd=str(REPO_ROOT),
        env=admit_proc_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_admit_res.returncode == 0, ok_admit_res.stderr
    assert json.loads(ok_admit_res.stdout)["admitted"] is True

    # 3. Direct Python API checks (WorkloadSpec.model_validate, model_construct,
    #    load_workload_catalog, validate_workload_policy, admit_workload,
    #    build_utilization_plan, and batch < 8192) all fail closed without relying on assert.
    expect_debug = not bool(python_flags)
    probe_script = f"""
import pathlib
from datetime import datetime
from pydantic import ValidationError
import evals.banked_api_sota.planner as planner

if __debug__ is not {expect_debug!r}:
    raise SystemExit(f"unexpected __debug__={{__debug__}}")

try:
    planner.load_workload_catalog(pathlib.Path({str(bad_cat_path)!r}))
    raise SystemExit("load_workload_catalog failed to reject max_output_tokens=1024")
except (planner.CatalogValidationError, ValidationError) as exc:
    if "max_output_tokens >= 4096" not in str(exc):
        raise SystemExit(f"missing 4096 message: {{exc}}")

cat = planner.load_workload_catalog()
g4_single = next(
    w for w in cat.workloads if w.workload_id == "w27-promptfoo-trading-regression-google"
)
raw_bad = g4_single.model_dump(mode="python")
raw_bad["max_output_tokens"] = 1024
try:
    planner.WorkloadSpec.model_validate(raw_bad)
    raise SystemExit("WorkloadSpec.model_validate failed to reject 1024")
except ValidationError as exc:
    if "max_output_tokens >= 4096" not in str(exc):
        raise SystemExit(f"missing 4096 message: {{exc}}")

constructed = planner.WorkloadSpec.model_construct(**raw_bad)
admit_env = {admit_env!r}
clock = datetime.fromisoformat({clock.isoformat()!r})
try:
    planner.admit_workload(constructed, env=admit_env, now=clock)
    raise SystemExit("admit_workload failed to reject model_construct(1024)")
except planner.CatalogValidationError as exc:
    if "max_output_tokens >= 4096" not in str(exc):
        raise SystemExit(f"missing 4096 message: {{exc}}")

for bad_tok in (512, 1024, 1920, 4095):
    mut = g4_single.model_copy(update={{"max_output_tokens": bad_tok}})
    try:
        planner.validate_workload_policy(mut, env={{"LIVE_EXECUTION_ENABLED": "false"}})
        raise SystemExit(f"validate_workload_policy failed to reject {{bad_tok}}")
    except planner.CatalogValidationError as exc:
        if "max_output_tokens >= 4096" not in str(exc):
            raise SystemExit(f"missing 4096 message: {{exc}}")
    try:
        planner.admit_workload(mut, env=admit_env, now=clock)
        raise SystemExit(f"admit_workload failed to reject {{bad_tok}}")
    except planner.CatalogValidationError as exc:
        if "max_output_tokens >= 4096" not in str(exc):
            raise SystemExit(f"missing 4096 message: {{exc}}")

mut_batch = g4_single.model_copy(update={{"is_batch": True, "max_output_tokens": 4096}})
try:
    planner.validate_workload_policy(mut_batch, env={{"LIVE_EXECUTION_ENABLED": "false"}})
    raise SystemExit("validate_workload_policy failed to reject batch 4096")
except planner.CatalogValidationError as exc:
    if "max_output_tokens >= 8192" not in str(exc):
        raise SystemExit(f"missing 8192 message: {{exc}}")

mut_cat = cat.model_copy(
    update={{"workloads": tuple(
        w.model_copy(update={{"max_output_tokens": 1024}})
        if w.workload_id == "w27-dspy-rubric-calibration-google"
        else w
        for w in cat.workloads
    )}}
)
try:
    planner.build_utilization_plan(catalog=mut_cat, env={{"LIVE_EXECUTION_ENABLED": "false"}})
    raise SystemExit("build_utilization_plan failed to reject mutated catalog")
except planner.CatalogValidationError as exc:
    if "max_output_tokens >= 4096" not in str(exc):
        raise SystemExit(f"missing 4096 message: {{exc}}")

print("OK")
"""
    api_res = subprocess.run(
        [sys.executable, *python_flags, "-c", probe_script],
        cwd=str(REPO_ROOT),
        env=proc_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert api_res.returncode == 0, f"stdout={api_res.stdout!r}\nstderr={api_res.stderr!r}"
    assert api_res.stdout.strip() == "OK"


def test_w115_p2_shared_credit_ceiling_fails_closed_in_both_orders(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    """Migrated shared-credit negative control: both workload orders reject joint over-commit."""
    cat = planner.load_workload_catalog()
    # Select two distinct Google workloads whose individual 31-day projections each fit
    # inside a shared $100 usable headroom, while their combined 31-day spend exceeds $100.
    wl_a = next(
        w
        for w in cat.workloads
        if w.provider == "google" and w.workload_id == "w27-promptfoo-trading-regression-google"
    )
    wl_b = next(
        w
        for w in cat.workloads
        if w.provider == "google" and w.workload_id == "w27-dspy-rubric-calibration-google"
    )
    # Use a gateway/primary pool coupled to a direct/member pool.
    gateway_pool = next(p for p in cat.credit_pools if p.pool_id == "WSL-G01")
    member_pool = next(p for p in cat.credit_pools if p.pool_id == "WSL-G02")
    owner = gateway_pool.model_copy(update={"shared_credit_member_pool_ids": ("WSL-G02",)})
    redteam = _workload_by_id("w27-inspect-ai-safety-redteam-google")
    env = _clean_env(tmp_path)
    for balance, limiting in (("25.01", None), ("100.00", "WSL-G02"), ("400.00", "WSL-G01")):
        member = member_pool.model_copy(update={"credit_balance_usd": balance})
        for order in ((owner, member), (member, owner)):
            with subtests.test(balance=balance, first=order[0].pool_id):
                linked_cat = cat.model_copy(update={"credit_pools": order, "workloads": (redteam,)})
                if limiting is None:
                    with pytest.raises(DailyBudgetExceededError, match=r"WSL-G02.*0\.01"):
                        planner.build_utilization_plan(catalog=linked_cat, env=env)
                else:
                    plan = planner.build_utilization_plan(catalog=linked_cat, env=env)
                    limits = plan.pool_balance_status["tighter_balance_by_member"]
                    assert "limiting_pool_by_member" not in plan.pool_balance_status
                    assert limits == {"WSL-G02": limiting}

    wl_direct = wl_a.model_copy(
        update={
            "pool_id": member_pool.pool_id,
            "workload_id": "w115-shared-direct",
        }
    )
    wl_gateway = wl_b.model_copy(
        update={
            "pool_id": gateway_pool.pool_id,
            "workload_id": "w115-shared-gateway",
        }
    )
    cost_a = planner._project_workload_cost(
        wl_direct,
        daily_budget_cap_usd=Decimal("20.00"),
        prior_daily_spend_usd=Decimal("0"),
        isolated_env_policy={},
    ).daily_projected_usd * Decimal("31")
    cost_b = planner._project_workload_cost(
        wl_gateway,
        daily_budget_cap_usd=Decimal("20.00"),
        prior_daily_spend_usd=Decimal("0"),
        isolated_env_policy={},
    ).daily_projected_usd * Decimal("31")
    assert cost_a > Decimal("0") and cost_b > Decimal("0")
    linked_pool = gateway_pool.model_copy(
        update={
            "shared_credit_member_pool_ids": (member_pool.pool_id,),
            "monthly_cap_usd": "80.00",
            "credit_balance_usd": "200.00",
        }
    )
    reduced = wl_direct.model_copy(update={"runs_per_day": 13})
    for order in ((wl_gateway, reduced), (reduced, wl_gateway)):
        shared = cat.model_copy(
            update={
                "credit_pools": tuple(
                    linked_pool if p == gateway_pool else p for p in cat.credit_pools
                ),
                "workloads": order,
            }
        )
        cap = Decimal("50.00")
        assert cost_a * 13 / wl_direct.runs_per_day < cap
        assert cost_b < cap < cost_a * 13 / wl_direct.runs_per_day + cost_b
        for argument, setting in ((cap, "200.00"), (None, str(cap)), (Decimal("100.00"), str(cap))):
            with pytest.raises(DailyBudgetExceededError, match=f"exceeds monthly cap USD {cap}"):
                planner.build_utilization_plan(
                    catalog=shared,
                    monthly_cap_usd=argument,
                    env=_clean_env(tmp_path, TIER0_BANKED_API_POOL_MONTHLY_CAP_USD=setting),
                )
        for requested, expected in (("100.00", "80.00"), ("79.00", "79.00")):
            plan = planner.build_utilization_plan(
                catalog=shared, monthly_cap_usd=requested, env=_clean_env(tmp_path)
            )
            assert plan.pool_ledger_status["monthly_cap_usd"] == expected
            assert plan.pool_ledger_status["monthly_cap_usd_by_pool"] == {
                gateway_pool.pool_id: expected,
                member_pool.pool_id: expected,
            }

    # Shared usable allowance sits strictly between max(cost_a, cost_b) and cost_a + cost_b.
    shared_usable = max(cost_a, cost_b) + (min(cost_a, cost_b) / Decimal("2"))
    shared_usable = shared_usable.quantize(Decimal("0.01"))
    assert cost_a <= shared_usable and cost_b <= shared_usable
    assert cost_a + cost_b > shared_usable
    tight_balance = str(shared_usable + BANKED_API_POOL_FLOOR_USD)
    tight_cap = str(shared_usable + Decimal("10.00"))
    updated_pools = []
    for p in cat.credit_pools:
        if p.pool_id == gateway_pool.pool_id:
            updated_pools.append(
                p.model_copy(
                    update={
                        "credit_balance_usd": tight_balance,
                        "monthly_cap_usd": tight_cap,
                        "shared_credit_member_pool_ids": (member_pool.pool_id,),
                    }
                )
            )
        elif p.pool_id == member_pool.pool_id:
            updated_pools.append(
                p.model_copy(
                    update={
                        "credit_balance_usd": tight_balance,
                        "monthly_cap_usd": tight_cap,
                    }
                )
            )
        else:
            updated_pools.append(p)

    # Order 1: direct first, gateway second -> fails closed!
    cat_direct_first = cat.model_copy(
        update={
            "credit_pools": tuple(updated_pools),
            "workloads": (wl_direct, wl_gateway),
        }
    )
    with pytest.raises(DailyBudgetExceededError, match="Shared credit pool WSL-G01"):
        planner.build_utilization_plan(
            catalog=cat_direct_first,
            daily_budget_usd=Decimal("20.00"),
            env=_clean_env(tmp_path),
        )

    # Order 2: gateway first, direct second -> ALSO fails closed!
    cat_gateway_first = cat.model_copy(
        update={
            "credit_pools": tuple(updated_pools),
            "workloads": (wl_gateway, wl_direct),
        }
    )
    with pytest.raises(DailyBudgetExceededError, match="Shared credit pool WSL-G01"):
        planner.build_utilization_plan(
            catalog=cat_gateway_first,
            daily_budget_usd=Decimal("20.00"),
            env=_clean_env(tmp_path),
        )

    # The member alone overdraws a shared Anthropic balance. The prohibited
    # variant must fail before the planner can price it or project that balance.
    anth = _workload_by_id("w27-dspy-catalyst-classifier-anthropic")
    linked = tuple(
        pool.model_copy(
            update={"credit_balance_usd": "25.01", "shared_credit_member_pool_ids": (anth.pool_id,)}
        )
        if pool.pool_id == "WSL-A01"
        else pool
        for pool in cat.credit_pools
    )
    coupled = cat.model_copy(update={"workloads": (anth,), "credit_pools": linked})
    with pytest.raises(DailyBudgetExceededError, match="Shared credit pool WSL-A01"):
        planner.build_utilization_plan(catalog=coupled, env={})
    forbidden = anth.model_copy(
        update={
            "model": "claude-fable-5-2",
            "fnox_command_template": anth.fnox_command_template.replace(
                anth.model, "claude-fable-5-2"
            ),
        }
    )
    invalid = coupled.model_copy(update={"workloads": (forbidden,)})
    with pytest.raises(planner.LegacyModelRejectedError, match="Fable is prohibited"):
        planner.build_utilization_plan(catalog=invalid, env={})

    # Self-reference and unknown member links fail closed.
    bad_self = {
        p.pool_id: p.model_copy(update={"shared_credit_member_pool_ids": (p.pool_id,)})
        if p.pool_id == "WSL-G01"
        else p
        for p in cat.credit_pools
    }
    with pytest.raises(planner.CatalogValidationError, match="must not self-reference"):
        planner._validate_shared_credit_links(bad_self)
    bad_unknown = {
        p.pool_id: p.model_copy(update={"shared_credit_member_pool_ids": ("WSL-G99",)})
        if p.pool_id == "WSL-G01"
        else p
        for p in cat.credit_pools
    }
    with pytest.raises(
        planner.CatalogValidationError, match="unknown shared_credit_member_pool_id"
    ):
        planner._validate_shared_credit_links(bad_unknown)

    # Nested shared-credit membership (G01 -> G02 -> G03) fails closed.
    bad_nested = {
        p.pool_id: (
            p.model_copy(update={"shared_credit_member_pool_ids": ("WSL-G02",)})
            if p.pool_id == "WSL-G01"
            else p.model_copy(update={"shared_credit_member_pool_ids": ("WSL-G03",)})
            if p.pool_id == "WSL-G02"
            else p
        )
        for p in cat.credit_pools
    }
    with pytest.raises(planner.CatalogValidationError, match="must not nest"):
        planner._validate_shared_credit_links(bad_nested)

    # Single-workload admit_workload enforces the shared credit ceiling too.
    admit_pool = gateway_pool.model_copy(
        update={
            "credit_balance_usd": str(BANKED_API_POOL_FLOOR_USD + Decimal("0.50")),
            "monthly_cap_usd": "0.50",
            "shared_credit_member_pool_ids": (member_pool.pool_id,),
        }
    )
    admit_member = member_pool.model_copy(
        update={
            "credit_balance_usd": "100.00",
            "monthly_cap_usd": "50.00",
        }
    )
    admit_pools = tuple(
        admit_pool if p.pool_id == "WSL-G01" else admit_member if p.pool_id == "WSL-G02" else p
        for p in cat.credit_pools
    )
    admit_cat = cat.model_copy(update={"credit_pools": admit_pools})
    _, env_g02, clock = _open_pool(
        tmp_path, label="WSL-G02", monthly_cap_usd="50.00", metered_balance_usd="100.00"
    )
    with pytest.raises(DailyBudgetExceededError, match="Shared credit pool WSL-G01"):
        planner.admit_workload(
            wl_direct,
            catalog=admit_cat,
            env=env_g02,
            now=clock,
            daily_budget_usd=Decimal("20.00"),
            monthly_cap_usd=Decimal("50.00"),
        )

    # Ledger-backed build_utilization_plan also enforces resolved effective monthly_cap_usd.
    plan_pool = gateway_pool.model_copy(
        update={
            "credit_balance_usd": "150.00",
            "monthly_cap_usd": "100.00",
            "shared_credit_member_pool_ids": (member_pool.pool_id,),
        }
    )
    plan_pools = tuple(
        plan_pool if p.pool_id == "WSL-G01" else admit_member if p.pool_id == "WSL-G02" else p
        for p in cat.credit_pools
    )
    plan_cat = cat.model_copy(update={"credit_pools": plan_pools, "workloads": (wl_direct,)})
    with pytest.raises(DailyBudgetExceededError, match="exceeds monthly cap USD 28.00"):
        planner.build_utilization_plan(
            catalog=plan_cat,
            workload_ids=(wl_direct.workload_id,),
            env=env_g02,
            now=clock,
            daily_budget_usd=Decimal("20.00"),
            monthly_cap_usd=Decimal("28.00"),
            require_ledger=True,
        )
