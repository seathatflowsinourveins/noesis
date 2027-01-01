"""Wave 24 funding, scheduled filing identity and point-in-time retrieval contracts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import evals.decimal_meter as dm
import evals.edgar_catalyst_workflow as wf
import pytest
from evals.banked_api_pool_ledger import PoolLedger, PoolLedgerCapExceededError, PoolLedgerError
from evals.genai_meter_receipt import build_genai_meter_observation, build_genai_meter_receipt
from evals.prompt_cache_bank import SecFilingDigest
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from scripts.run_promptfoo_live import (
    emit_promptfoo_telemetry,
    parse_promptfoo_output,
    run_promptfoo_suite,
)

from tier0_sota.catalyst_research import recall_catalyst_memory_docs, run_catalyst_dspy_reflection
from tier0_sota.live.genai_model_labels import (
    CANONICAL_GENAI_MODELS_BY_PROVIDER,
    validate_genai_low_cardinality_model,
)
from tier0_sota.live.performance import (
    _validate_genai_base_attributes,
    validate_genai_meter_receipt,
)

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
NOW = datetime(2026, 12, 15, 23, 59, tzinfo=UTC)


@pytest.mark.parametrize(
    ("provider", "model", "input_rate", "output_rate", "cached_rate"),
    [
        ("openai", "gpt-6.3-astra", "8", "40", "0.40"),
        ("google", "gemini-4-carbon", "4", "20", "0.20"),
        ("google", "gemini-4-hydrogen", "1.50", "7.50", "0.075"),
        ("anthropic", "claude-opus-5-5", "4", "20", "0.20"),
        ("anthropic", "claude-sonnet-5-5", "2", "10", "0.10"),
        ("google", "gemini-embedding-2", "0.20", "0", None),
    ],
)
def test_frontier_text_rates_and_admission(
    provider: dm.GenAiProvider,
    model: str,
    input_rate: str,
    output_rate: str,
    cached_rate: str | None,
) -> None:
    price = dm.resolve_model_pricing(provider, f"{provider}/{model}", total_input_tokens=1000)
    assert price.input_usd_per_1m == Decimal(input_rate)
    assert price.output_usd_per_1m == Decimal(output_rate)
    if cached_rate is not None:
        assert price.input_usd_per_1m * price.cache_read_multiplier == Decimal(cached_rate)
    assert dm.canonicalize_genai_model_label(
        model, provider=provider, allow_other_fallback=False
    ) == (model, model)
    # Keep Claude 5.6 assertions inside existing node_ids to avoid Mode B .test_durations churn.
    if model in ("claude-opus-5-5", "claude-sonnet-5-5"):
        model_56 = model.replace("-5-5", "-5-6")
        batch_cache_read = "0.10" if model_56 == "claude-opus-5-6" else "0.05"
        price_56 = dm.resolve_model_pricing(
            provider, f"{provider}/{model_56}", total_input_tokens=1000
        )
        assert price_56.input_usd_per_1m == Decimal(input_rate)
        assert price_56.output_usd_per_1m == Decimal(output_rate)
        assert price_56.max_input_tokens == 1_000_000
        assert price_56.cache_read_multiplier == Decimal("0.05")
        assert cached_rate is not None
        assert price_56.input_usd_per_1m * price_56.cache_read_multiplier == Decimal(cached_rate)
        assert price_56.batch_cache_read_usd_per_1m == Decimal(batch_cache_read)
        assert dm.canonicalize_genai_model_label(
            model_56, provider=provider, allow_other_fallback=False
        ) == (model_56, model_56)
        assert validate_genai_low_cardinality_model(model_56, provider=provider) == model_56
        assert {model, model_56} <= CANONICAL_GENAI_MODELS_BY_PROVIDER["anthropic"]


@pytest.mark.parametrize("provider", ["openai", "anthropic", "google"])
def test_unknown_model_cannot_spend(provider: dm.GenAiProvider) -> None:
    for name in ("claude-fable-5-2", "anthropic/claude-fable-5-2-xhigh"):
        with pytest.raises(ValueError):
            dm.resolve_model_pricing(provider, name)
        with pytest.raises(ValueError):
            dm.resolve_model_pricing(
                provider,
                name,
                pricing_override=dm.resolve_model_pricing("google", "gemini-4-carbon"),
            )
        with pytest.raises(PermissionError):
            dm.resolve_banked_api_transport(model=name, env={})
        with pytest.raises(ValueError, match="Fable is prohibited"):
            dm.compute_prompt_cache_telemetry(
                None, provider=provider, model=name, allow_unpriced=True
            )

    with pytest.raises(ValueError, match="Unknown model pricing"):
        dm._assert_projected_spend_within_budget(
            provider=provider,
            model="future-unpriced",
            estimated_input_tokens=100,
            max_output_tokens=20,
            daily_budget_usd=Decimal("1"),
            is_batch=False,
        )


def test_pinned_pricing_cannot_be_overridden() -> None:
    zero = dm.ModelPricing(Decimal("0"), Decimal("0"), Decimal("0"))
    model = "google/gemini-4-carbon"
    with pytest.raises(ValueError, match="pinned"):
        dm.resolve_model_pricing("google", model, pricing_override=zero)
    with pytest.raises(ValueError, match="pinned"):
        dm.compute_prompt_cache_telemetry(
            None, provider="google", model=model, pricing_override=zero, allow_unpriced=True
        )
    with pytest.raises(ValueError, match="pinned"):
        dm._assert_projected_spend_within_budget(
            provider="google",
            model=model,
            pricing_override=zero,
            estimated_input_tokens=1,
            max_output_tokens=1,
            is_batch=False,
            daily_budget_usd=Decimal(1),
        )
    assert dm.resolve_model_pricing("google", "future-unpriced", pricing_override=zero) == zero


def test_projected_spend_rejects_invalid_token_counts() -> None:
    counts: dict[str, Any] = dict(
        estimated_input_tokens=1,
        max_output_tokens=1,
        estimated_cache_write_1h_tokens=0,
        estimated_cache_write_5m_tokens=0,
    )
    for field in counts:
        for invalid in (-1, True, False):
            values = counts.copy()
            values[field] = invalid
            with pytest.raises(ValueError, match=field):
                dm._assert_projected_spend_within_budget(
                    provider="anthropic",
                    model="claude-opus-5-5",
                    is_batch=False,
                    daily_budget_usd=Decimal(1),
                    **values,
                )


@pytest.mark.parametrize(
    ("provider", "model", "rate", "limit"),
    [
        ("google", "gemini-embedding-2", "0.20", 8192),
        ("openai", "text-embedding-3-large", "0.13", 8191),
    ],
)
def test_embedding_spend_and_input_limit(
    provider: dm.GenAiProvider, model: str, rate: str, limit: int
) -> None:
    def project(tokens: int, max_output_tokens: int = 0, **writes: Any) -> Decimal:
        return dm._assert_projected_spend_within_budget(
            provider=provider,
            model=model,
            estimated_input_tokens=tokens,
            max_output_tokens=max_output_tokens,
            is_batch=False,
            daily_budget_usd=Decimal(1),
            **writes,
        )

    assert project(limit) == Decimal(rate) * limit / 1_000_000
    with pytest.raises(ValueError, match="max_input_tokens"):
        project(limit + 1)
    if provider == "google":
        for field in (
            "max_output_tokens",
            "estimated_cache_write_1h_tokens",
            "estimated_cache_write_5m_tokens",
        ):
            with pytest.raises(ValueError, match="only text input"):
                project(1, **{field: 1})


def test_astra_long_context_and_write_costs() -> None:
    from tier0_sota.catalyst_research import (
        OmniRouteDirectPolicyError,
        resolve_omniroute_direct_config,
    )

    with pytest.raises(OmniRouteDirectPolicyError, match="budget"):
        resolve_omniroute_direct_config(
            model="openai/gpt-6.3-astra",
            estimated_input_tokens=300000,
            daily_budget_usd=Decimal("3"),
            env={
                "OMNIROUTE_API_KEY": "synthetic-example-only",
                "OMNIROUTE_EMERGENCY_FALLBACK": "false",
                "TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD": "10",
            },
        )

    model = "gpt-6.3-astra"
    price = dm.resolve_model_pricing("openai", model, total_input_tokens=272_001)
    assert (price.input_usd_per_1m, price.output_usd_per_1m) == (16, 60)
    with pytest.raises(ValueError, match="max_input_tokens"):
        dm.resolve_model_pricing("openai", model, total_input_tokens=922_001)
    usage = {
        "input_tokens": 1000,
        "output_tokens": 100,
        "input_tokens_details": {
            "cached_tokens": 100,
            "cache_write_tokens": 500,
            "cache_write_tokens_details": {"ttl_30m_tokens": 300, "ttl_12h_tokens": 200},
        },
    }
    measured = dm.compute_prompt_cache_telemetry(
        usage, provider="openai", model=model, cache_ttl="in_memory"
    )
    # 400 regular, 100 cached, 300 short writes, 200 long writes and 100 output.
    assert measured.estimated_total_cost_usd == Decimal("0.01424")
    assert measured.uncached_input_tokens == 400
    assert measured.cache_creation_input_tokens == 500
    with pytest.raises(ValueError, match="cache_write_tokens"):
        dm.compute_prompt_cache_telemetry(
            {**usage, "input_tokens": 599}, provider="openai", model=model, cache_ttl="in_memory"
        )


def test_astra_unsplit_sdk_writes_are_reserved_and_metered_conservatively() -> None:
    model = "gpt-6.3-astra"
    usage = wf.extract_usage_for_decimal_meter(
        SimpleNamespace(input_tokens=1000, output_tokens=100, cache_write_tokens=1000),
        provider="openai",
        model=model,
    )
    measured = dm.compute_prompt_cache_telemetry(
        usage, provider="openai", model=model, cache_ttl="in_memory"
    )
    assert measured.estimated_total_cost_usd == Decimal("0.024")
    with pytest.raises(dm.DailyBudgetExceededError):
        dm._assert_projected_spend_within_budget(
            provider="openai",
            model=model,
            estimated_input_tokens=1000,
            max_output_tokens=100,
            daily_budget_usd=Decimal("0.02399"),
            is_batch=False,
        )


@pytest.mark.parametrize(("batch", "cost"), [(False, "0.024"), (True, "0.012")])
def test_astra_missing_writes_are_bounded_without_inventing_usage(batch: bool, cost: str) -> None:
    model = "gpt-6.3-astra"
    for usage in (
        {"input_tokens": 1000, "output_tokens": 100},
        {
            "prompt_tokens": 1000,
            "completion_tokens": 100,
            "prompt_tokens_details": {"cache_write_tokens": None},
        },
        wf.extract_usage_for_decimal_meter(
            SimpleNamespace(input_tokens=1000, output_tokens=100), provider="openai", model=model
        ),
        # RunUsage defaults missing provider writes to zero.
        wf.extract_usage_for_decimal_meter(
            SimpleNamespace(input_tokens=1000, output_tokens=100, cache_write_tokens=0),
            provider="openai",
            model=model,
        ),
    ):
        measured = dm.compute_prompt_cache_telemetry(
            usage, provider="openai", model=model, cache_ttl="in_memory", is_batch=batch
        )
        assert measured.estimated_total_cost_usd == Decimal(cost)
        assert measured.cache_creation_input_tokens is None
        assert measured.uncached_input_tokens is None
    assert dm._assert_projected_spend_within_budget(
        provider="openai",
        model=model,
        estimated_input_tokens=1000,
        max_output_tokens=100,
        daily_budget_usd=Decimal(cost),
        is_batch=batch,
    ) == Decimal(cost)


@pytest.mark.parametrize(("writes", "cost"), [(0, "0.00562"), (900, "0.01102")])
def test_astra_batch_writes_discounted_once_with_separate_cached_rate(
    writes: int, cost: str
) -> None:
    usage = {
        "input_tokens": 1000,
        "output_tokens": 100,
        "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": writes},
    }
    measured = dm.compute_prompt_cache_telemetry(
        usage, provider="openai", model="gpt-6.3-astra", cache_ttl="in_memory", is_batch=True
    )
    assert measured.estimated_total_cost_usd == Decimal(cost)


def test_promptfoo_astra_writes_remain_in_billed_input() -> None:
    usage = {
        "prompt": 1000,
        "completion": 100,
        "completionDetails": {"cacheCreationInputTokens": 1000},
    }
    row = {"success": True, "response": {"tokenUsage": usage}}
    result = parse_promptfoo_output(
        {"results": {"results": [row]}},
        provider="openai",
        model="gpt-6.3-astra",
        daily_budget_usd=Decimal("1"),
    )
    assert Decimal(result["telemetry"]["estimated_total_cost_usd"]) == Decimal("0.024")
    assert result["telemetry"]["cache_creation_input_tokens"] == 1000


@pytest.mark.parametrize(
    ("model", "cost"), [("gemini-4-carbon", "0.006"), ("gemini-4-hydrogen", "0.00225")]
)
def test_bounded_google_generation(model: str, cost: str) -> None:
    assert dm.project_google_worst_case_usd(
        model=model, input_bound_bytes=1000, max_output_tokens=100, as_of=NOW
    ) == Decimal(cost)
    with pytest.raises(ValueError, match="output limit"):
        dm.resolve_google_output_bound_tokens(model, 65_537)


@pytest.mark.parametrize("model", ["gemini-4-carbon", "gemini-4-hydrogen"])
def test_google_unified_context_reserves_space_for_output(model: str) -> None:
    assert (
        dm.project_google_worst_case_usd(
            model=model, input_bound_bytes=1_048_476, max_output_tokens=100
        )
        > 0
    )
    with pytest.raises(ValueError, match="context"):
        dm.project_google_worst_case_usd(
            model=model, input_bound_bytes=1_048_477, max_output_tokens=100
        )


@pytest.mark.parametrize("candidate", ["gemini-embedding-2", " GOOGLE/GEMINI-EMBEDDING-2 "])
def test_generation_resolvers_refuse_embedding_model(
    candidate: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tier0_sota.definitions import _resolve_off_hot_path_model

    monkeypatch.setenv(wf.EDGAR_CATALYST_MODEL_ENV, candidate)
    for explicit in ("", candidate):
        with pytest.raises(ValueError, match="embedding"):
            wf.resolve_edgar_catalyst_model(explicit)
        with pytest.raises(ValueError, match="embedding"):
            _resolve_off_hot_path_model(
                explicit=explicit, env_var=wf.EDGAR_CATALYST_MODEL_ENV, provider="google"
            )


def test_embedding_is_input_only_and_cannot_be_admitted_to_generation() -> None:
    model = "gemini-embedding-2"
    measured = dm.compute_prompt_cache_telemetry(
        {"input_tokens": 1000}, provider="google", model=model, cache_ttl="implicit"
    )
    assert measured.estimated_total_cost_usd == Decimal("0.0002")
    with pytest.raises(ValueError):
        dm.project_google_worst_case_usd(model=model, input_bound_bytes=100, max_output_tokens=1)
    with pytest.raises(ValueError):
        dm.compute_prompt_cache_telemetry(
            {"input_tokens": 100, "output_tokens": 1},
            provider="google",
            model=model,
            cache_ttl="implicit",
        )


def test_pool_daily_breaker_counts_open_and_settled_calls_across_jobs(tmp_path: Path) -> None:
    ledger = PoolLedger.from_env(
        env={
            "TIER0_DATA_ROOT": str(tmp_path),
            "TIER0_BANKED_API_POOL_LABEL": "WSL-G01",
            "TIER0_BANKED_API_POOL_MONTHLY_CAP_USD": "200",
        }
    )
    ledger.open(month_to_date_spend_usd=Decimal("70"), reason="earlier days", now=NOW)

    def reserve(job: str, cost: str, now: datetime = NOW) -> Any:
        return ledger.reserve(
            job=job,
            provider="google",
            model="gemini-4-carbon",
            worst_case_usd=Decimal(cost),
            now=now,
            job_daily_budget_usd=Decimal("20"),
        )

    first = reserve("edgar", "15")
    original = ledger.path.read_bytes()
    with pytest.raises(PoolLedgerCapExceededError, match="daily cap"):
        reserve("promptfoo", "6")
    assert ledger.path.read_bytes() == original
    ledger.settle(first, amount_usd=Decimal("14"), usage_source="provider_usage", now=NOW)
    reserve("promptfoo", "6")
    with pytest.raises(PoolLedgerCapExceededError, match="daily cap"):
        reserve("third", "0.000001")
    reserve("promptfoo", "20", NOW + timedelta(minutes=1))


def test_daily_cap_is_bounded_by_monthly_cap_including_overrides(tmp_path: Path) -> None:
    ledger = PoolLedger.from_env(
        env={
            "TIER0_DATA_ROOT": str(tmp_path),
            "TIER0_BANKED_API_POOL_LABEL": "WSL-G01",
            "TIER0_BANKED_API_POOL_MONTHLY_CAP_USD": "5",
            "TIER0_BANKED_API_POOL_DAILY_CAP_USD": "25",
        }
    )
    ledger.open(month_to_date_spend_usd=Decimal("0"), reason="test", now=NOW)
    assert ledger.pool_daily_cap_usd == Decimal("5")
    assert ledger.summarize(now=NOW)["pool_daily_cap_usd"] == "5"
    assert ledger.summarize(now=NOW, monthly_cap_usd=Decimal("3"))["pool_daily_cap_usd"] == "3"
    with pytest.raises(PoolLedgerCapExceededError, match="daily cap"):
        ledger.check_daily_cap({}, Decimal("5.01"), pool_daily_cap_usd=Decimal("10"))


def test_custom_pool_cap_and_invalid_values(funded_google_pool: Any) -> None:
    pool = funded_google_pool

    def reserve(cap: Decimal) -> None:
        pool.ledger.reserve(
            job="another",
            provider="google",
            model="gemini-4-hydrogen",
            now=pool.now,
            worst_case_usd=Decimal("1.01"),
            pool_daily_cap_usd=cap,
        )

    for cap in (Decimal("NaN"), Decimal("0"), Decimal("-1"), Decimal("Infinity")):
        with pytest.raises(PoolLedgerError):
            reserve(cap)
    with pytest.raises(PoolLedgerCapExceededError, match="daily cap"):
        reserve(Decimal("1"))
    assert pool.kinds() == ["opening"]


def test_edgar_daily_limit_and_promptfoo_http_guard_prevent_dispatch(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = funded_google_pool
    monkeypatch.setenv("TIER0_BANKED_API_POOL_DAILY_CAP_USD", "1")
    pool.ledger.reserve(
        job="other",
        provider="google",
        model="gemini-4-neon",
        now=pool.now,
        worst_case_usd=Decimal("1"),
    )
    config = wf.WorkflowRunConfig(
        provider="google",
        model="gemini-4-carbon",
        daily_budget_usd=Decimal("20"),
    )
    digest = SecFilingDigest("acc-001", "AMD", "8-K", "2026-09-24", "Results")
    with pytest.raises(dm.DailyBudgetExceededError, match="daily cap") as edgar:
        wf.run_edgar_catalyst_workflow(digest, config, clock=lambda: pool.now)
    assert isinstance(edgar.value, PoolLedgerCapExceededError)
    with pytest.raises(PermissionError, match="GOOGLE_HTTP_STATUS_UNAVAILABLE"):
        run_promptfoo_suite(
            daily_budget_usd=Decimal("20"),
            offline=False,
            provider="google",
            model="gemini-3.5-flash-lite",
            config_path=fake_promptfoo.config_path,
            output_json_path=tmp_path / "out.json",
            promptfoo_bin=str(fake_promptfoo.bin_path),
            clock=lambda: pool.now,
        )
    assert fake_promptfoo.invocations() == []
    assert pool.kinds() == ["opening", "reserve"]


def test_filing_identity_survives_model_rotation_and_legacy_run_suffix(tmp_path: Path) -> None:
    digest = SecFilingDigest("acc-001", "AMD", "8-K", "2026-09-24", "Results")
    key = wf.compute_filing_idempotency_digest(digest, provider="google", model="gemini-4-neon")
    legacy = replace(digest, filing_id="acc-001-run-a12345678900")
    assert (
        wf.compute_filing_idempotency_digest(legacy, provider="google", model="gemini-4-carbon")
        == key
    )
    assert (
        wf.compute_filing_idempotency_digest(
            replace(digest, filing_id="acc-002"), provider="google", model="gemini-4-neon"
        )
        != key
    )
    register = wf.IdempotencyRegister(tmp_path / "idempotency_register.sqlite")
    assert register.reserve("b" * 64, {"filing_id": legacy.filing_id})
    config = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("1"),
        provider="google",
        model="gemini-4-neon",
        max_output_tokens=5120,
        state_dir=tmp_path,
    )
    assert register.reserve(wf._legacy_invocation_digest(digest, config), {})
    assert register.find_legacy(digest, config) is None
    # The stable key still protects an active submission.
    assert register.reserve(key, {"filing_id": digest.filing_id, "run_id": "active"})
    with pytest.raises(RuntimeError, match="reservation already active"):
        wf.run_edgar_catalyst_workflow(digest, config)


def test_legacy_scan_skips_malformed_ids_and_reuses_completed_brief(tmp_path: Path) -> None:
    digest = SecFilingDigest("acc-001", "AMD", "8-K", "2026-09-24", "Results")
    config = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("1"),
        provider="google",
        model="gemini-4-neon",
        max_output_tokens=5120,
        state_dir=tmp_path,
    )
    register = wf.IdempotencyRegister(tmp_path / "idempotency_register.sqlite")
    legacy_filing_id = "acc-001-run-a12345678900"
    legacy_key = wf._legacy_invocation_digest(replace(digest, filing_id=legacy_filing_id), config)
    receipt = {
        "schema_version": "tier0.edgar-catalyst-workflow.v1",
        "status": "OK",
        "deduplicated": False,
        "idempotency_digest_sha256": legacy_key,
        "brief": {
            "cik": "0000002488",
            "accession": legacy_filing_id,
            "filed_at_utc": "2026-09-24T14:00:00+00:00",
            "dilution_risk_pct": "0",
            "going_concern": False,
            "triage_verdict": "CLEAR_PASS",
            "advisory": {
                "advisory_only": True,
                "action": "none",
                "size_multiplier": "1",
                "order_eligible": False,
                "alert_eligible": False,
                "broker_eligible": False,
                "live_risk_mutation_allowed": False,
                "l8_integration_enabled": False,
            },
            "rationale": "Clean pre-wall 8-K with no dilution.",
            "allow_postwall_live": False,
        },
        "advisory_only": True,
        "order_eligible": False,
        "run_id": "original-001",
        "request_count": 1,
        "pool_ledger": {"settled_usd": "0.1"},
        "telemetry": {"estimated_total_cost_usd": "0.1"},
    }
    assert register.reserve(legacy_key, {})
    register.mark_completed(legacy_key, receipt)
    for i, old_id in enumerate((None, "  ", 123, "-run-123456789abc")):
        assert register.reserve(str(i), {})
        register.mark_completed(str(i), {"status": "OK", "filing_id": old_id, "brief": None})
    replay = wf.run_edgar_catalyst_workflow(digest, config)
    assert replay["original_receipt"] == receipt
    assert replay["filing_id"] == "acc-001-run-a12345678900"
    assert replay["idempotency_digest_sha256"] == legacy_key
    assert replay["deduplicated"] is True and replay["dedup_cost_usd"] == "0"
    assert "telemetry" not in replay


def test_workflow_rejects_non_digest_before_state_creation(tmp_path: Path) -> None:
    config = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("1"),
        provider="google",
        model="gemini-4-neon",
        max_output_tokens=5120,
        state_dir=tmp_path,
    )
    invalid: Any = SimpleNamespace(filing_id="acc-001")
    with pytest.raises(TypeError, match="SecFilingDigest"):
        wf.run_edgar_catalyst_workflow(invalid, config)
    assert not list(tmp_path.iterdir())


def test_legacy_meter_failed_rows_replay_offline_without_new_reservation_or_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    exact_digest = SecFilingDigest("acc-mf-exact", "NVDA", "8-K", "2026-09-24", "Exact v1 row")
    suffix_digest = SecFilingDigest("acc-mf-suffix", "AMD", "8-K", "2026-09-24", "Suffixed v1 row")
    fresh_digest = SecFilingDigest("acc-mf-fresh", "META", "8-K", "2026-09-24", "Fresh filing")
    config = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("1"),
        provider="google",
        model="gemini-4-neon",
        max_output_tokens=5120,
        state_dir=tmp_path,
    )
    register = wf.IdempotencyRegister(tmp_path / "idempotency_register.sqlite")

    exact_key = wf._legacy_invocation_digest(exact_digest, config)
    exact_receipt = {
        "schema_version": "tier0.edgar-catalyst-receipt.v1",
        "status": "METER_FAILED",
        "filing_id": exact_digest.filing_id,
        "advisory_only": True,
        "order_eligible": False,
        "stop_flags": ["METER_PUBLISH_FAILED"],
        "telemetry": {"estimated_total_cost_usd": "0.002"},
    }
    assert register.reserve(exact_key, {"filing_id": exact_digest.filing_id})
    register.mark_completed(exact_key, exact_receipt)

    suffix_key = "c" * 64
    suffix_receipt = {
        "schema_version": "tier0.edgar-catalyst-receipt.v1",
        "status": "METER_FAILED",
        "filing_id": f"{suffix_digest.filing_id}-run-deadbeef1234",
        "advisory_only": True,
        "order_eligible": False,
        "stop_flags": ["METER_PUBLISH_FAILED"],
        "telemetry": {"estimated_total_cost_usd": "0.003"},
    }
    assert register.reserve(suffix_key, {"filing_id": suffix_receipt["filing_id"]})
    register.mark_completed(suffix_key, suffix_receipt)

    reserve_calls: list[str] = []
    orig_reserve = wf.IdempotencyRegister.reserve

    def guarded_reserve(
        self: wf.IdempotencyRegister, digest_sha256: str, *args: Any, **kwargs: Any
    ) -> bool:
        reserve_calls.append(digest_sha256)
        return orig_reserve(self, digest_sha256, *args, **kwargs)

    monkeypatch.setattr(wf.IdempotencyRegister, "reserve", guarded_reserve)

    for target, expected in ((exact_digest, exact_receipt), (suffix_digest, suffix_receipt)):
        replay = wf.run_edgar_catalyst_workflow(target, config, use_dbos=False)
        assert replay["deduplicated"] is True
        assert replay["status"] == "METER_FAILED"
        assert replay["request_count"] == 0
        assert replay["dedup_cost_usd"] == "0"
        assert replay["original_receipt"] == expected
        assert "telemetry" not in replay and "pool_ledger" not in replay

    # Zero new reservations or DB rows for either legacy METER_FAILED replay.
    assert reserve_calls == []
    with sqlite3.connect(tmp_path / "idempotency_register.sqlite") as conn:
        assert conn.execute("SELECT COUNT(*) FROM edgar_catalyst_idempotency").fetchone()[0] == 2

    # Fresh filing control does NOT match legacy rows and proceeds cleanly past lookup.
    assert register.find_legacy(fresh_digest, config) is None


def test_edgar_timer_two_run_ids_reuses_real_sqlite_register_offline(
    funded_google_pool: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tests.test_item827_google_meter_and_jobs import (
        _EDGAR_SERVICE,
        _job_env,
        _unit,
        _unit_inline_python,
    )

    _job_env(monkeypatch)
    pool = funded_google_pool
    now_wall = datetime.now(UTC)
    orig_run = wf.run_edgar_catalyst_workflow
    first_call_state: dict[str, Any] = {}

    def offline_timer_run(
        digest: SecFilingDigest, config: wf.WorkflowRunConfig, *, use_dbos: bool = True
    ) -> dict[str, Any]:
        assert use_dbos is True
        state_dir = pool.data_root / "edgar_timer_state"
        cfg = replace(config, state_dir=state_dir, emit_live_telemetry=False)
        if not first_call_state:
            state_dir.mkdir(parents=True, exist_ok=True)
            preflight = wf._preflight_validate(digest, cfg)
            idem = str(preflight["idempotency_digest_sha256"])
            reg = wf.IdempotencyRegister(state_dir / "idempotency_register.sqlite")
            first_receipt = {
                "schema_version": "tier0.edgar-catalyst-receipt.v1",
                "status": "OK",
                "deduplicated": False,
                "run_id": cfg.run_id,
                "filing_id": digest.filing_id,
                "idempotency_digest_sha256": idem,
                "dbos_workflow_id": idem,
                "advisory_only": True,
                "order_eligible": False,
                "brief": {
                    "cik": "0001045810",
                    "accession": digest.filing_id,
                    "filed_at_utc": "2026-09-24T14:00:00+00:00",
                    "dilution_risk_pct": "0",
                    "going_concern": False,
                    "triage_verdict": "CLEAR_PASS",
                    "advisory": {
                        "advisory_only": True,
                        "action": "none",
                        "size_multiplier": "1",
                        "order_eligible": False,
                        "alert_eligible": False,
                        "broker_eligible": False,
                        "live_risk_mutation_allowed": False,
                        "l8_integration_enabled": False,
                    },
                    "rationale": "Clean pre-wall 8-K with zero dilution.",
                    "allow_postwall_live": False,
                },
                "request_count": 1,
                "telemetry": {"estimated_total_cost_usd": "0.000645"},
                "pool_ledger": {"settled_usd": "0.000645"},
            }
            assert reg.reserve(
                idem, {"filing_id": digest.filing_id, "run_id": cfg.run_id}, now=now_wall
            )
            reg.mark_completed(idem, first_receipt, now=now_wall)
            first_call_state["receipt"] = first_receipt
            return first_receipt
        # Second timer invocation runs the REAL run_edgar_catalyst_workflow dedup path offline!
        return orig_run(digest, cfg, use_dbos=False, clock=lambda: now_wall)

    monkeypatch.setattr(wf, "run_edgar_catalyst_workflow", offline_timer_run)
    code = compile(_unit_inline_python(_unit(_EDGAR_SERVICE)), _EDGAR_SERVICE, "exec")
    path = pool.data_root / "manifests" / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    capsys.readouterr()
    exec(code, {})  # noqa: S102
    first_stdout = json.loads(capsys.readouterr().out)
    assert first_stdout["status"] == "OK" and first_stdout["deduplicated"] is False
    first = json.loads(path.read_text())["workflow_receipt"]
    assert first["status"] == "OK" and first["deduplicated"] is False
    ledger_bytes = pool.ledger.path.read_bytes()
    exec(code, {})  # noqa: S102
    replay_stdout = json.loads(capsys.readouterr().out)
    replay_raw = path.read_text()
    replay = json.loads(replay_raw)
    assert replay_stdout["status"] == "REUSED" and replay_stdout["deduplicated"] is True
    assert replay_stdout["request_count"] == 0 and replay_stdout["dedup_cost_usd"] == "0"
    assert replay["status"] == "REUSED" and replay["deduplicated"] is True
    assert replay["request_count"] == 0 and replay["dedup_cost_usd"] == "0"
    assert replay["run_id"] != first["run_id"] == replay["original_run_id"]
    assert replay["filing_id"] == first["filing_id"]
    assert replay["original_receipt_id"] == first["idempotency_digest_sha256"]
    assert replay["original_status"] == "OK"
    assert replay["original_updated_at_utc"] == now_wall.isoformat().replace("+00:00", "Z")
    assert "telemetry" not in replay and "pool_ledger" not in replay
    assert "settled_usd" not in replay_raw
    assert pool.ledger.path.read_bytes() == ledger_bytes


@pytest.mark.parametrize(
    ("provider", "model", "ttl", "otel_provider"),
    [
        ("google", "gemini-4-carbon", "implicit", "gcp.gemini"),
        ("google", "gemini-4-hydrogen", "implicit", "gcp.gemini"),
        ("google", "gemini-embedding-2", "implicit", "gcp.gemini"),
        ("openai", "gpt-6.3-astra", "in_memory", "openai"),
    ],
)
def test_meter_receipt_round_trip_preserves_provider_and_model(
    provider: dm.GenAiProvider, model: str, ttl: Any, otel_provider: str
) -> None:
    embedding = model == "gemini-embedding-2"
    usage: dict[str, Any] = {"input_tokens": 100, "output_tokens": 0 if embedding else 25}
    if provider == "openai":
        usage["input_tokens_details"] = {"cached_tokens": 10, "cache_write_tokens": 20}
    telemetry = dm.compute_prompt_cache_telemetry(
        usage, provider=provider, model=model, cache_ttl=ttl
    )
    obs = build_genai_meter_observation(
        telemetry,
        workload="sec_catalyst",
        observation_id="call-1",
        observed_at_utc=NOW,
        operation_name="embeddings" if embedding else "chat",
    )
    assert dm.resolve_otel_genai_provider_name(provider) == otel_provider
    assert obs["provider"] == obs["token_telemetry"]["provider"] == provider
    receipt = build_genai_meter_receipt([obs], source_generated_at_utc=NOW, published_at_utc=NOW)
    validated = validate_genai_meter_receipt(json.loads(json.dumps(receipt)), now_utc=NOW)
    assert validated["status"] == "valid", validated["reason"]
    ((attrs, record),) = validated["observations"]
    assert record == obs
    assert attrs == _validate_genai_base_attributes(obs) == obs["attributes"]
    assert attrs["gen_ai.provider.name"] == attrs["gen_ai.system"] == otel_provider
    assert attrs["gen_ai.request.model"] == model
    wrong = "anthropic" if provider != "anthropic" else "gcp.gemini"
    for key in ("gen_ai.provider.name", "gen_ai.system"):
        with pytest.raises(ValueError, match="provider mismatch"):
            _validate_genai_base_attributes({**obs, "attributes": {**attrs, key: wrong}})


def test_receipt_and_promptfoo_emit_both_provider_attributes() -> None:
    telemetry = dm.compute_prompt_cache_telemetry(
        {"input_tokens": 100, "output_tokens": 25}, provider="anthropic", model="claude-opus-5-5"
    )
    obs = build_genai_meter_observation(
        telemetry, workload="sec_catalyst", observation_id="one", observed_at_utc=NOW
    )
    attrs = obs["attributes"]
    assert attrs["gen_ai.provider.name"] == attrs["gen_ai.system"] == "anthropic"
    assert _validate_genai_base_attributes(obs)["gen_ai.provider.name"] == "anthropic"
    with pytest.raises(ValueError, match="provider mismatch"):
        _validate_genai_base_attributes({**obs, "attributes": {**attrs, "gen_ai.system": "openai"}})

    exporter = InMemorySpanExporter()
    reader = InMemoryMetricReader()
    emit_promptfoo_telemetry(
        {"passed_cases": 1, "failed_cases": 0, "telemetry": telemetry.to_dict()},
        span_exporter=exporter,
        metric_reader=reader,
    )
    (span,) = exporter.get_finished_spans()
    data = reader.get_metrics_data()
    assert data is not None
    points = [
        dict(point.attributes or {})
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        for point in metric.data.data_points
    ]
    assert len(points) == 3
    for labels in [dict(span.attributes or {}), *points]:
        assert labels["gen_ai.provider.name"] == labels["gen_ai.system"] == "anthropic"


def test_reflection_uses_one_frontier_default_and_preserves_overrides() -> None:
    from tier0_sota import catalyst_research as research

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(research, "resolve_ecosystem_peers", lambda **kw: [])
        result = research.CatalystResearchOperator(
            repo_root=Path.cwd()
        ).synthesize_catalyst_research(
            query="ABC synthetic",
            events=[],
            as_of_ns=1777636800000000000,
            offline=True,
            store={},
            env={},
        )
        assert not result.models_used and result.confidence is None

    from tier0_sota.catalyst_research import OmniRouteDirectPolicyError

    result = run_catalyst_dspy_reflection("filing")
    assert result["models_requested"] == ("openai/gpt-6.3-astra",)
    frontier_override = ("gemini/gemini-4-neon", "anthropic/claude-opus-5-6")
    over = run_catalyst_dspy_reflection("filing", models=frontier_override)
    assert over["models_requested"] == frontier_override
    assert over["max_tokens"] == 5120
    assert over["thinking_budget"] == 3072
    carbon = run_catalyst_dspy_reflection("filing", model="gemini/gemini-4-carbon")
    assert carbon["models_requested"] == ("gemini/gemini-4-carbon",)
    assert carbon["max_tokens"] == 8192
    with pytest.raises(OmniRouteDirectPolicyError):
        run_catalyst_dspy_reflection("filing", models=("openai/auto/best-reasoning", "other/model"))
    with pytest.raises(OmniRouteDirectPolicyError):
        run_catalyst_dspy_reflection("filing", model="custom")


def test_causal_recall_filters_before_top_k_and_rechecks_xerj_hits() -> None:
    store: dict[str, dict[str, Any]] = {
        str(i): {"title": "earnings report", "known_at_ns": ts}
        for i, ts in enumerate([None, True, False, "1", 1.5, 0, -1, 101, {}, []])
    }
    store["missing"] = {"title": "earnings report"}
    valid = {"title": "earnings", "known_at_ns": 100}
    store["valid"] = valid
    query = "earnings report"
    assert recall_catalyst_memory_docs(query=query, store=store, limit=1, as_of_ns=100) == [valid]
    with pytest.raises(ValueError):
        recall_catalyst_memory_docs(query=query, store=store, limit=25)
    with pytest.raises(ValueError):
        recall_catalyst_memory_docs(
            query=query,
            offline=False,
            http_transport=lambda *a, **kw: pytest.fail("unbounded recall"),
        )

    def search(method: str, url: str, payload: Any, timeout: float) -> tuple[int, Any]:
        assert method == "POST" and url.endswith("/_search")
        clause = payload["query"]["bool"]
        assert clause["filter"] == [{"range": {"known_at_ns": {"gt": 0, "lte": 100}}}]
        assert clause["must"][0]["multi_match"]["query"] == query
        return 200, {"hits": {"hits": [{"_source": doc, "_score": 1} for doc in store.values()]}}

    assert recall_catalyst_memory_docs(
        query=query, offline=False, http_transport=search, as_of_ns=100, limit=1
    ) == [{**valid, "_score": 1}]

    start = int(datetime(2026, 10, 2, tzinfo=UTC).timestamp()) * 10**9
    end = int(datetime(2026, 10, 16, 4, tzinfo=UTC).timestamp()) * 10**9
    stamps = [start - 1, start, end - 1, end, end + 1]
    docs = {str(ns): {"title": query, "known_at_ns": ns} for ns in stamps}
    clauses = []

    def postwall(method: str, url: str, payload: Any, timeout: float) -> tuple[int, Any]:
        clauses.append(payload["query"]["bool"])
        return 200, {"hits": {"hits": [{"_source": doc} for doc in docs.values()]}}

    for offline in (False, True):
        found = recall_catalyst_memory_docs(
            query=query,
            offline=offline,
            store=docs,
            http_transport=postwall,
            as_of_ns=end,
            prewall_enforced=False,
        )
        assert [doc["known_at_ns"] for doc in found] == [start - 1, end]
    assert clauses[0]["must_not"] == [{"range": {"known_at_ns": {"gte": start, "lt": end}}}]


def test_risk_is_unchanged() -> None:
    path = Path(__file__).resolve().parents[1] / "src/tier0_sota/risk.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
    )
