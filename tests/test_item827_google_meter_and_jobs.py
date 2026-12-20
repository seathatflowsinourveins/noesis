"""Item 827: Google prices and bounds, the EDGAR gate, the Dagster ops and the unit files.

Nothing here needs `pydantic_ai` or `google.genai`, so nothing here may skip: every refusal in
this file fires before either SDK would be imported. The tests that drive the SDK over a mock
transport are in `tests/test_item827_edgar_google_sdk.py`.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import evals.decimal_meter as dm
import evals.edgar_catalyst_workflow as wf
import pytest
import scripts.run_promptfoo_live as pf
from evals.banked_api_pool_ledger import PoolLedgerCapExceededError, PoolLedgerError
from evals.prompt_cache_bank import SecFilingDigest
from tests.item827_support import (
    POOL_FIXTURE_FORBIDDEN_ENV,
    POOL_FIXTURE_GEMINI_KEY,
    install_fake_promptfoo,
)

import tier0_sota.definitions as defs

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

REPO_ROOT = Path(__file__).resolve().parents[1]
SYSTEMD_DIR = REPO_ROOT / "docker" / "systemd"
MODEL = "gemini-3.5-flash-lite"
MILLION = Decimal(1_000_000)


def _digest(suffix: str = "001") -> SecFilingDigest:
    return SecFilingDigest(
        filing_id=f"acc-20260924-{suffix}",
        ticker="NVDA",
        form_type="8-K",
        filing_date="2026-09-24",
        excerpt_text=(
            "Pre-wall FIT reference 8-K filed 2026-09-24 reporting quarterly operational "
            "results with no equity dilution, no ATM shelf expansion, and no going-concern "
            "notice."
        ),
        company_name="NVIDIA Corp",
        cik="0001045810",
        items=("Item 2.02",),
    )


def _google_config(tmp_path: Path, **overrides: Any) -> wf.WorkflowRunConfig:
    kwargs: dict[str, Any] = {
        "daily_budget_usd": Decimal("0.50"),
        "provider": "google",
        "model": MODEL,
        "state_dir": tmp_path / "edgar-state",
        "mlflow_tracking_uri": "http://127.0.0.1:9",
    }
    kwargs.update(overrides)
    return wf.WorkflowRunConfig(**kwargs)


def _refuse_any_model_build(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fail the test if a refusal test gets as far as building a provider client."""
    built: list[str] = []

    def _never(*_args: Any, **_kwargs: Any) -> Any:
        built.append("built")
        raise AssertionError("a provider client was built after a refusal should have fired")

    monkeypatch.setattr(wf, "_build_live_google_model", _never)
    return built


def _assert_edgar_refused_with_nothing_spent(pool: Any, tmp_path: Path, built: list[str]) -> None:
    assert built == []
    assert pool.kinds() == ["opening"]
    register = tmp_path / "edgar-state" / "idempotency_register.sqlite"
    if register.exists():
        idem = wf.compute_filing_idempotency_digest(_digest(), provider="google", model=MODEL)
        # Nothing is left reserved, so the same filing can run once the refusal is cleared.
        assert wf.IdempotencyRegister(register).get(idem) is None


# --- Prices --------------------------------------------------------------------------------


def test_google_price_row_is_the_documented_standard_tier() -> None:
    pricing = dm.resolve_model_pricing("google", MODEL, total_input_tokens=1000)
    assert pricing.input_usd_per_1m == Decimal("0.30")
    assert pricing.output_usd_per_1m == Decimal("2.50")
    # 0.03 per million cached tokens is a tenth of the input price.
    assert pricing.input_usd_per_1m * pricing.cache_read_multiplier == Decimal("0.030")
    assert pricing.max_input_tokens == 1_048_576
    assert set(dm.DEFAULT_GOOGLE_PRICING_BY_MODEL) == {
        MODEL,
        "gemini-3.8-flash",
        "gemini-4-neon",
        "gemini-4-carbon",
        "gemini-4-hydrogen",
        "gemini-embedding-2",
    }


def test_google_price_row_carries_its_source_and_date() -> None:
    source = Path(dm.__file__).read_text(encoding="utf-8")
    row_at = source.index("_GOOGLE_FLASH_LITE_35 = ModelPricing(")
    comment = source[source.rindex("\n\n", 0, row_at) : row_at]
    assert "https://aistudio.google.com/docs/pricing" in comment
    assert "2026-12-11" in comment
    assert "0.30" in comment and "2.50" in comment and "0.03" in comment


@pytest.mark.parametrize("model", ["gemini-9.9-unknown", "gemini-3.5-flash", "claude-opus-5-5", ""])
def test_an_unpriced_google_model_raises_before_any_call(model: str) -> None:
    with pytest.raises(ValueError):
        dm.resolve_model_pricing("google", model, total_input_tokens=1000)
    with pytest.raises(ValueError):
        dm.project_google_worst_case_usd(model=model, input_bound_bytes=1000, max_output_tokens=64)


def test_edgar_refuses_an_unpriced_model_before_any_call(
    funded_google_pool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _refuse_any_model_build(monkeypatch)
    with pytest.raises(ValueError):
        wf.run_edgar_catalyst_workflow(
            _digest(), _google_config(tmp_path, model="gemini-9.9-unknown"), use_dbos=False
        )
    assert built == []
    assert funded_google_pool.kinds() == ["opening"]


def test_worst_case_projection_prices_every_byte_as_an_uncached_token() -> None:
    projected = dm.project_google_worst_case_usd(
        model=MODEL, input_bound_bytes=3975, max_output_tokens=1024
    )
    assert (
        projected == (Decimal(3975) * Decimal("0.30") + Decimal(1024) * Decimal("2.50")) / MILLION
    )
    # Fixed arithmetic example. The scheduled reference digest has its own byte bound.
    assert projected == Decimal("0.0037525")
    assert projected < Decimal("0.50")
    for bad_bytes in (0, -1):
        with pytest.raises(ValueError):
            dm.project_google_worst_case_usd(
                model=MODEL, input_bound_bytes=bad_bytes, max_output_tokens=64
            )


def test_worst_case_input_bound_counts_utf8_bytes_of_the_whole_request() -> None:
    system = "Sÿstem prompt with a non-ASCII letter"
    user = "Excerpt: 5 € raised — no dilution 📈"
    bound = wf.compute_google_request_bound_bytes(system_prompt=system, user_prompt=user)
    schema_json = json.dumps(wf.CatalystTriageBrief.model_json_schema())
    # Never smaller than the UTF-8 bytes of the three texts, however they are escaped.
    assert bound >= len(system.encode()) + len(user.encode()) + len(schema_json.encode())
    assert bound == (
        len(json.dumps(system))
        + len(json.dumps(schema_json))
        + len(json.dumps(user))
        + wf.GOOGLE_REQUEST_ENVELOPE_BYTES
    )
    longer = wf.compute_google_request_bound_bytes(system_prompt=system, user_prompt=user + "x")
    assert longer == bound + 1


# --- Output cap and thinking bound ---------------------------------------------------------------


def test_a_missing_output_cap_is_refused() -> None:
    with pytest.raises(ValueError, match="explicit output cap"):
        dm.resolve_google_output_bound_tokens(MODEL, None)
    with pytest.raises(ValueError, match="explicit output cap"):
        dm.project_google_worst_case_usd(
            model=MODEL, input_bound_bytes=1000, max_output_tokens=None
        )
    for bad in (0, -5, True):
        with pytest.raises(ValueError):
            dm.resolve_google_output_bound_tokens(MODEL, bad)


def test_edgar_refuses_a_missing_output_cap(
    funded_google_pool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _refuse_any_model_build(monkeypatch)
    config = _google_config(tmp_path, max_output_tokens=None)
    with pytest.raises(ValueError, match="explicit output cap"):
        wf.run_edgar_catalyst_workflow(_digest(), config, use_dbos=False)
    _assert_edgar_refused_with_nothing_spent(funded_google_pool, tmp_path, built)


def test_unbounded_thinking_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model whose output cap does not bound its thinking tokens has no worst case."""
    assert dm.resolve_google_output_bound_tokens(MODEL, 1024) == 1024
    unbounded = {
        MODEL: dm.GoogleOutputBound(
            lowest_thinking_level="MINIMAL",
            output_cap_bounds_thinking=False,
            max_output_tokens_limit=65_536,
        )
    }
    monkeypatch.setattr(dm, "DEFAULT_GOOGLE_OUTPUT_BOUND_BY_MODEL", unbounded)
    with pytest.raises(ValueError, match="cannot be bounded"):
        dm.resolve_google_output_bound_tokens(MODEL, 1024)
    with pytest.raises(ValueError, match="cannot be bounded"):
        dm.project_google_worst_case_usd(
            model=MODEL, input_bound_bytes=1000, max_output_tokens=1024
        )
    # A model with no recorded bound at all is refused the same way.
    monkeypatch.setattr(dm, "DEFAULT_GOOGLE_OUTPUT_BOUND_BY_MODEL", {})
    with pytest.raises(ValueError, match="cannot be bounded"):
        dm.resolve_google_output_bound_tokens(MODEL, 1024)
    with pytest.raises(ValueError, match="No thinking level"):
        dm.resolve_google_lowest_thinking_level(MODEL)


def test_edgar_refuses_unbounded_thinking(
    funded_google_pool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _refuse_any_model_build(monkeypatch)
    monkeypatch.setattr(dm, "DEFAULT_GOOGLE_OUTPUT_BOUND_BY_MODEL", {})
    with pytest.raises(ValueError, match="cannot be bounded"):
        wf.run_edgar_catalyst_workflow(_digest(), _google_config(tmp_path), use_dbos=False)
    _assert_edgar_refused_with_nothing_spent(funded_google_pool, tmp_path, built)


def test_an_output_cap_above_the_model_limit_is_refused() -> None:
    assert dm.resolve_google_output_bound_tokens(MODEL, 65_536) == 65_536
    with pytest.raises(ValueError, match="above the output limit"):
        dm.resolve_google_output_bound_tokens(MODEL, 65_537)


def test_edgar_model_settings_pin_one_attempt_the_cap_and_the_lowest_thinking_level(
    tmp_path: Path,
) -> None:
    settings = wf.build_submit_model_settings(_google_config(tmp_path, max_output_tokens=777))
    assert dict(settings) == {
        "max_tokens": 777,
        "max_retries": 0,
        "google_thinking_config": {"thinking_level": "MINIMAL", "include_thoughts": False},
    }
    assert dm.resolve_google_lowest_thinking_level(MODEL) == "MINIMAL"


# --- Usage: thinking is output, and unknown is never zero ---------------------------------------


def test_thinking_tokens_are_billed_as_output_in_the_meter() -> None:
    """`output_tokens` already holds the thinking tokens; all of it is priced as output."""
    usage = {
        "input_tokens": 1500,
        "output_tokens": 70,
        "input_tokens_details": {"cached_tokens": 1100},
    }
    telemetry = dm.compute_prompt_cache_telemetry(
        usage, provider="google", model=MODEL, is_batch=False, cache_ttl="implicit"
    )
    assert telemetry.usage_measured is True
    expected = (
        Decimal(400) * Decimal("0.30")
        + Decimal(1100) * Decimal("0.03")
        + Decimal(70) * Decimal("2.50")
    ) / MILLION
    assert telemetry.estimated_total_cost_usd == expected == Decimal("0.000328")


def test_pydantic_ai_google_usage_is_not_double_counted() -> None:
    """Pydantic AI reports thinking inside `output_tokens` and cached inside `input_tokens`."""
    usage = SimpleNamespace(
        input_tokens=900,
        output_tokens=150,
        cache_read_tokens=200,
        cache_write_tokens=0,
        unmeasured_requests=0,
        details={"thoughts_tokens": 30},
    )
    assert wf.extract_usage_for_decimal_meter(usage, provider="google") == {
        "input_tokens": 900,
        "output_tokens": 150,
        "input_tokens_details": {"cached_tokens": 200},
    }


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {},
        {"input_tokens": 0, "output_tokens": 0},
        {"input_tokens": 1500, "output_tokens": 0},
        {"input_tokens": 0, "output_tokens": 70},
        {"input_tokens": 1500},
        {"output_tokens": 70},
    ],
)
def test_unknown_google_usage_is_unmeasured_never_zero_cost(usage: Any) -> None:
    telemetry = dm.compute_prompt_cache_telemetry(
        usage, provider="google", model=MODEL, is_batch=False, cache_ttl="implicit"
    )
    assert telemetry.usage_measured is False
    assert telemetry.estimated_total_cost_usd is None


@pytest.mark.parametrize(
    "fields",
    [
        {"input_tokens": 0, "output_tokens": 0},
        {"input_tokens": 900, "output_tokens": 0},
        {"input_tokens": 0, "output_tokens": 150},
        {"input_tokens": 900, "output_tokens": 150, "unmeasured_requests": 1},
        {"input_tokens": 900, "output_tokens": 150, "cache_read_tokens": 901},
        {"input_tokens": None, "output_tokens": 150},
    ],
)
def test_pydantic_ai_google_usage_that_cannot_be_trusted_is_unknown(fields: dict[str, Any]) -> None:
    base = {"cache_read_tokens": 0, "cache_write_tokens": 0, "unmeasured_requests": 0}
    usage = SimpleNamespace(**{**base, **fields})
    assert wf.extract_usage_for_decimal_meter(usage, provider="google") is None
    assert wf.extract_usage_for_decimal_meter(None, provider="google") is None


def test_google_cache_mode_is_implicit_only() -> None:
    usage = {"input_tokens": 10, "output_tokens": 10}
    for ttl in ("5m", "1h", "24h"):
        with pytest.raises(ValueError, match="Google cache_ttl"):
            dm.compute_prompt_cache_telemetry(
                usage,
                provider="google",
                model=MODEL,
                is_batch=False,
                cache_ttl=ttl,
            )
    with pytest.raises(ValueError, match="cached_tokens"):
        dm.compute_prompt_cache_telemetry(
            {**usage, "input_tokens_details": {"cached_tokens": 11}},
            provider="google",
            model=MODEL,
            is_batch=False,
            cache_ttl="implicit",
        )


def _fake_result(
    *,
    served: str | None = MODEL,
    tier: str | None = "standard",
    requests: int = 1,
    input_tokens: int = 900,
    output_tokens: int = 150,
) -> Any:
    details: dict[str, Any] = {"finish_reason": "STOP"}
    if tier is not None:
        details["service_tier"] = tier
    return SimpleNamespace(
        response=SimpleNamespace(model_name=served, provider_details=details),
        usage=SimpleNamespace(
            requests=requests,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=0,
            cache_write_tokens=0,
            unmeasured_requests=0,
            details={"thoughts_tokens": 30},
        ),
    )


def _assess(result: Any, tmp_path: Path, *, sent: int = 1) -> tuple[Any, ...]:
    guard = wf.SingleRequestGuard(
        max_request_bytes=10_000, sent=sent, raw_model_version=result.response.model_name
    )
    return wf._assess_google_response(
        result, config=_google_config(tmp_path), guard=guard, reserved_usd=Decimal("0.0037525")
    )


def test_a_clean_google_response_settles_at_what_the_provider_reported(tmp_path: Path) -> None:
    amount, source, flags, usage, facts, _telemetry = _assess(_fake_result(), tmp_path)
    assert amount == (Decimal(900) * Decimal("0.30") + Decimal(150) * Decimal("2.50")) / MILLION
    assert source == "provider_usage"
    assert flags == []
    assert usage == {
        "input_tokens": 900,
        "output_tokens": 150,
        "input_tokens_details": {"cached_tokens": 0},
    }
    assert facts["usage_known"] is True
    assert facts["thinking_tokens"] == 30
    # A response that reports no service tier at all is not flagged.
    assert _assess(_fake_result(tier=None), tmp_path)[2] == []


@pytest.mark.parametrize(
    ("result_kwargs", "sent", "flag"),
    [
        ({"served": "gemini-3.8-flash"}, 1, "served_model_mismatch"),
        ({"served": "gemini-3.5-flash-lite-preview"}, 1, "served_model_mismatch"),
        ({"served": None}, 1, "served_model_mismatch"),
        ({"tier": "priority"}, 1, "service_tier_not_standard"),
        ({"tier": "flex"}, 1, "service_tier_not_standard"),
        ({"tier": "unspecified"}, 1, "service_tier_not_standard"),
        ({"requests": 2}, 1, "request_count_not_one"),
        ({}, 2, "request_count_not_one"),
        ({}, 0, "request_count_not_one"),
    ],
)
def test_a_flagged_google_response_settles_at_the_worst_case(
    tmp_path: Path, result_kwargs: dict[str, Any], sent: int, flag: str
) -> None:
    amount, source, flags, _usage, _facts, _telemetry = _assess(
        _fake_result(**result_kwargs), tmp_path, sent=sent
    )
    assert flags == [flag]
    assert source == "reserved_worst_case"
    assert amount == Decimal("0.0037525")


@pytest.mark.parametrize("tokens", [{"input_tokens": 0}, {"output_tokens": 0}])
def test_unknown_usage_of_a_google_response_settles_at_the_worst_case(
    tmp_path: Path, tokens: dict[str, Any]
) -> None:
    amount, source, flags, usage, facts, _telemetry = _assess(_fake_result(**tokens), tmp_path)
    assert (amount, source) == (Decimal("0.0037525"), "reserved_worst_case")
    # Unknown usage is recorded; unlike a flag, it does not by itself stop the job.
    assert flags == []
    assert usage is None
    assert facts["usage_known"] is False


# --- 402 and 429 are told apart by the HTTP status code -----------------------------------------


class _HttpError(Exception):
    def __init__(self, status_code: Any, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def test_stop_reason_branches_on_the_http_status_code_never_the_status_string() -> None:
    # Google gives both the same status string, so only the code can tell them apart.
    exhausted = '{"error": {"status": "RESOURCE_EXHAUSTED"}}'
    assert wf.classify_paid_call_failure(_HttpError(402, exhausted)) == (
        "http_402_payment_required",
        402,
    )
    assert wf.classify_paid_call_failure(_HttpError(429, exhausted)) == (
        "http_429_quota_or_rate_limit",
        429,
    )
    # A message that names the other status does not move the label.
    assert wf.classify_paid_call_failure(_HttpError(429, "HTTP 402 Payment Required"))[0] == (
        "http_429_quota_or_rate_limit"
    )
    assert wf.classify_paid_call_failure(_HttpError(503, exhausted)) == ("http_503", 503)
    assert wf.classify_paid_call_failure(_HttpError("429", exhausted)) == (
        "call_failed__HttpError",
        None,
    )
    assert wf.classify_paid_call_failure(_HttpError(True, exhausted))[1] is None
    assert wf.classify_paid_call_failure(TimeoutError("slow")) == ("call_failed_TimeoutError", None)


def test_single_request_guard_sends_one_request_no_larger_than_its_reserve() -> None:
    async def scenario() -> None:
        guard = wf.SingleRequestGuard(max_request_bytes=100)
        with pytest.raises(wf.PaidRequestLimitError, match="above the 100 bytes") as oversize:
            await guard(SimpleNamespace(content=b"x" * 101))
        assert wf.classify_paid_call_failure(oversize.value) == ("request_above_priced_bound", None)
        assert guard.sent == 0
        await guard(SimpleNamespace(content=b"x" * 100))
        assert guard.sent == 1
        with pytest.raises(wf.PaidRequestLimitError, match="second provider request") as second:
            await guard(SimpleNamespace(content=b"x"))
        assert wf.classify_paid_call_failure(second.value) == ("second_request_refused", None)
        assert guard.sent == 1

    asyncio.run(scenario())


# --- Which key is billed ------------------------------------------------------------------------


@pytest.mark.parametrize("name", POOL_FIXTURE_FORBIDDEN_ENV)
@pytest.mark.parametrize("value", ["another-key", ""])
def test_key_resolver_refuses_each_forbidden_variable(name: str, value: str) -> None:
    env = {"GEMINI_API_KEY": "the-pool-key", name: value}
    with pytest.raises(PermissionError, match=name) as raised:
        dm.resolve_google_api_key(env=env)
    assert "another-key" not in str(raised.value)
    assert "the-pool-key" not in str(raised.value)
    # An explicit key does not get past a forbidden variable either.
    with pytest.raises(PermissionError, match=name):
        dm.resolve_google_api_key(explicit_key="explicit", env=env)


def test_key_resolver_returns_the_gemini_key_and_refuses_when_it_is_missing() -> None:
    assert dm.resolve_google_api_key(env={"GEMINI_API_KEY": " the-pool-key "}) == "the-pool-key"
    assert dm.resolve_google_api_key(explicit_key="explicit", env={}) == "explicit"
    assert dm.GOOGLE_API_KEY_ENV == "GEMINI_API_KEY"
    assert set(dm.FORBIDDEN_GOOGLE_KEY_ENV_VARS) == set(POOL_FIXTURE_FORBIDDEN_ENV)
    for env in ({}, {"GEMINI_API_KEY": ""}, {"GEMINI_API_KEY": "  "}):
        with pytest.raises(PermissionError, match="GEMINI_API_KEY"):
            dm.resolve_google_api_key(env=env)


@pytest.mark.parametrize("name", POOL_FIXTURE_FORBIDDEN_ENV)
def test_edgar_refuses_each_forbidden_key_variable(
    funded_google_pool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    built = _refuse_any_model_build(monkeypatch)
    monkeypatch.setenv(name, "another-key")
    with pytest.raises(PermissionError, match=name) as raised:
        wf.run_edgar_catalyst_workflow(_digest(), _google_config(tmp_path), use_dbos=False)
    assert "another-key" not in str(raised.value)
    assert POOL_FIXTURE_GEMINI_KEY not in str(raised.value)
    _assert_edgar_refused_with_nothing_spent(funded_google_pool, tmp_path, built)


def test_edgar_refuses_without_the_gemini_key(
    funded_google_pool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _refuse_any_model_build(monkeypatch)
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(PermissionError, match="GEMINI_API_KEY"):
        wf.run_edgar_catalyst_workflow(_digest(), _google_config(tmp_path), use_dbos=False)
    _assert_edgar_refused_with_nothing_spent(funded_google_pool, tmp_path, built)


# --- The EDGAR ledger gate -----------------------------------------------------------------------


def test_edgar_gate_passes_on_the_fixture_and_takes_the_day_total_from_the_ledger(
    funded_google_pool: Any, tmp_path: Path
) -> None:
    """The fixture state passes the gate, so each refusal below is its own."""
    pool = funded_google_pool
    config = _google_config(tmp_path)
    preflight = wf._preflight_validate(_digest(), config)
    worst = Decimal(preflight["projected_worst_case_usd"])
    assert worst == dm.project_google_worst_case_usd(
        model=MODEL,
        input_bound_bytes=preflight["google_request_bound_bytes"],
        max_output_tokens=1024,
    )
    assert preflight["google_output_bound_tokens"] == 1024
    pool.ledger.reserve(
        job=wf.POOL_LEDGER_JOB,
        provider="google",
        model=MODEL,
        worst_case_usd=Decimal("0.10"),
        now=pool.now,
    )
    gated = wf._funded_run_gate(config, preflight, api_key=None, now=pool.now)
    # Today's spend is read from the ledger, where an unsettled reserve counts in full.
    assert gated.prior_daily_spend_usd == Decimal("0.10")
    assert preflight["pool_ledger_preflight"] == {
        "pool": pool.label,
        "ledger_file": pool.ledger.path.name,
        "monthly_cap_usd": "25.00",
        "month_total_usd": "4.94",
        "job_day_total_usd": "0.10",
        "projected_worst_case_usd": str(worst),
        "utilization_pct": "19.76",
        "soft_alert_threshold_usd": "20.00",
        "soft_alert_triggered": False,
    }
    # The gate only reads. The filing reservation takes the budget before dispatch.
    assert pool.kinds() == ["opening", "reserve"]


def test_edgar_makes_no_call_when_the_monthly_cap_is_reached(
    funded_google_pool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = funded_google_pool
    built = _refuse_any_model_build(monkeypatch)
    config = _google_config(tmp_path)
    worst = Decimal(wf._preflight_validate(_digest(), config)["projected_worst_case_usd"])
    target = Decimal("25.00") - worst + Decimal("0.0000001")
    pool.ledger.adjust(amount_usd=target - Decimal("4.84"), reason="test: near cap", now=pool.now)
    before = pool.ledger.path.read_bytes()
    with pytest.raises(PoolLedgerCapExceededError, match="would pass the monthly cap"):
        wf.run_edgar_catalyst_workflow(_digest(), config, use_dbos=False, clock=lambda: pool.now)
    assert built == []
    assert pool.ledger.path.read_bytes() == before


def test_edgar_gate_allows_a_run_that_lands_exactly_on_the_cap(
    funded_google_pool: Any, tmp_path: Path
) -> None:
    pool = funded_google_pool
    config = _google_config(tmp_path)
    preflight = wf._preflight_validate(_digest(), config)
    worst = Decimal(preflight["projected_worst_case_usd"])
    pool.ledger.adjust(
        amount_usd=Decimal("25.00") - worst - Decimal("4.84"), reason="test: at cap", now=pool.now
    )
    wf._funded_run_gate(config, preflight, api_key=None, now=pool.now)


def test_edgar_refuses_when_todays_ledger_spend_leaves_no_room_in_the_daily_budget(
    funded_google_pool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = funded_google_pool
    built = _refuse_any_model_build(monkeypatch)
    config = _google_config(tmp_path)
    worst = Decimal(wf._preflight_validate(_digest(), config)["projected_worst_case_usd"])
    pool.ledger.reserve(
        job=wf.POOL_LEDGER_JOB,
        provider="google",
        model=MODEL,
        worst_case_usd=Decimal("0.50") - worst + Decimal("0.0000001"),
        now=pool.now,
    )
    before = pool.ledger.path.read_bytes()
    with pytest.raises(dm.DailyBudgetExceededError):
        wf.run_edgar_catalyst_workflow(_digest(), config, use_dbos=False, clock=lambda: pool.now)
    assert built == []
    assert pool.ledger.path.read_bytes() == before
    # Yesterday's spend of this job, and today's of the other job, do not count against it.
    tomorrow = pool.now + timedelta(days=1)
    preflight = wf._preflight_validate(_digest(), config)
    gated = wf._funded_run_gate(config, preflight, api_key=None, now=tomorrow)
    assert gated.prior_daily_spend_usd == Decimal("0")


@pytest.mark.parametrize("breakage", ["missing", "mode", "label", "truncated", "second_ledger"])
def test_edgar_refuses_a_ledger_it_cannot_vouch_for(
    funded_google_pool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, breakage: str
) -> None:
    pool = funded_google_pool
    built = _refuse_any_model_build(monkeypatch)
    if breakage == "missing":
        pool.ledger.path.unlink()
    elif breakage == "mode":
        pool.ledger.path.chmod(0o644)
    elif breakage == "label":
        monkeypatch.delenv("TIER0_BANKED_API_POOL_LABEL")
    elif breakage == "truncated":
        pool.ledger.path.write_bytes(pool.ledger.path.read_bytes()[:-1])
    else:
        twin = pool.ledger.path.with_name("banked_api_pool_ledger.TEST-G02.jsonl")
        twin.write_bytes(pool.ledger.path.read_bytes())
        twin.chmod(0o600)
    with pytest.raises(PoolLedgerError):
        wf.run_edgar_catalyst_workflow(_digest(), _google_config(tmp_path), use_dbos=False)
    assert built == []


@pytest.mark.parametrize(
    ("provider", "model", "key_env"),
    [
        ("anthropic", "claude-opus-5-5", "ANTHROPIC_API_KEY"),
        ("openai", "gpt-5.5", "OPENAI_API_KEY"),
    ],
)
def test_edgar_refuses_an_unconfigured_pool_for_the_other_providers(
    funded_google_pool: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model: str,
    key_env: str,
) -> None:
    """A funded Anthropic or OpenAI run with no pool headroom configured is refused."""
    built = _refuse_any_model_build(monkeypatch)
    monkeypatch.setenv(key_env, "test-banked-key-not-real")
    # The tokenizer of the other providers' projection fetches its vocabulary when it is not
    # cached. The count is not what is tested here, and this file reaches no network.
    monkeypatch.setattr(wf, "count_tokens_o200k", lambda _text: 64)
    config = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("5.00"),
        provider=provider,  # ty: ignore[invalid-argument-type]
        model=model,
        state_dir=tmp_path / "edgar-state",
        mlflow_tracking_uri="http://127.0.0.1:9",
    )
    with pytest.raises(PermissionError, match="Google credits"):
        wf.run_edgar_catalyst_workflow(_digest(), config, use_dbos=False)
    assert built == []
    from dataclasses import replace

    funded = replace(config, pool_remaining_above_floor_usd=Decimal("10.00"))
    preflight = wf._preflight_validate(_digest(), funded)
    with pytest.raises(PermissionError, match="Google credits"):
        wf._funded_run_gate(funded, preflight, api_key=None, now=funded_google_pool.now)
    # The Google ledger is not consulted for the other providers.
    assert "pool_ledger_preflight" not in preflight
    assert funded_google_pool.kinds() == ["opening"]


# --- Labels and telemetry names ------------------------------------------------------------------


def test_google_label_canonicaliser_accepts_only_ids_with_a_price_row() -> None:
    assert dm.canonicalize_genai_model_label(MODEL, provider="google") == (MODEL, MODEL)
    assert dm.canonicalize_genai_model_label(f"  {MODEL.upper()} ", provider="google") == (
        MODEL,
        MODEL,
    )
    assert dm.validate_genai_low_cardinality_model(MODEL, provider="google") == MODEL
    for frontier in ("gemini-4-neon", "gemini-3.8-flash"):
        assert dm.canonicalize_genai_model_label(frontier, provider="google") == (
            frontier,
            frontier,
        )
    for unknown in (
        "gemini-9.9-unknown",
        "gemini-3.5-flash-lite-preview-12",
        "other",
        "claude-opus-5-5",
    ):
        with pytest.raises(ValueError, match="no Google price row"):
            dm.canonicalize_genai_model_label(unknown, provider="google")
        # There is no `other` bucket for Google, whatever the caller asks for.
        with pytest.raises(ValueError):
            dm.canonicalize_genai_model_label(unknown, provider="google", allow_other_fallback=True)
    for bad in ("", "has space", "x" * 80, "sk-ant-abcdef", "AIzaSyExampleExampleExample"):
        with pytest.raises(ValueError):
            dm.canonicalize_genai_model_label(bad, provider="google")
    with pytest.raises(ValueError):
        dm.canonicalize_genai_model_label(None, provider="google")  # ty: ignore[invalid-argument-type]


def test_otel_provider_name_for_google_comes_from_the_semantic_conventions() -> None:
    from opentelemetry.semconv._incubating.attributes import gen_ai_attributes

    assert dm.resolve_otel_genai_provider_name("google") == "gcp.gemini"
    values = getattr(gen_ai_attributes, "GenAiProviderNameValues")  # noqa: B009
    assert dm.resolve_otel_genai_provider_name("google") == values.GCP_GEMINI.value
    assert dm.resolve_otel_genai_provider_name("anthropic") == "anthropic"
    assert dm.resolve_otel_genai_provider_name("openai") == "openai"


# --- The Dagster ops: the second layer -----------------------------------------------------------


def _write_test_filing(root: Path) -> None:
    from dataclasses import asdict

    path = root / "manifests" / "edgar_catalyst_input_digest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(_digest("scheduled-ref-001"))))


def _job_env(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_test_filing(Path(os.environ["TIER0_DATA_ROOT"]))
    monkeypatch.setenv("TIER0_EDGAR_CATALYST_DAILY_BUDGET_USD", "0.50")
    monkeypatch.setenv("TIER0_PROMPTFOO_DAILY_BUDGET_USD", "2.50")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)


def test_both_schedule_configs_default_to_google_and_schedules_stay_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dagster import DefaultScheduleStatus

    monkeypatch.delenv("TIER0_EDGAR_CATALYST_MODEL", raising=False)
    monkeypatch.delenv("TIER0_PROMPTFOO_MODEL", raising=False)
    for config_cls, env_var in (
        (defs.EdgarCatalystScheduleConfig, "TIER0_EDGAR_CATALYST_MODEL"),
        (defs.PromptfooRegressionScheduleConfig, "TIER0_PROMPTFOO_MODEL"),
    ):
        config = config_cls()
        assert config.provider == "google"
        assert config.model == ""
        assert (
            defs._resolve_off_hot_path_model(
                explicit=config.model, env_var=env_var, provider=config.provider
            )
            == "gemini-4-hydrogen"
        )
        monkeypatch.setenv(env_var, "gemini-4-neon")
        assert (
            defs._resolve_off_hot_path_model(
                explicit=config.model, env_var=env_var, provider=config.provider
            )
            == "gemini-4-neon"
        )
        monkeypatch.delenv(env_var, raising=False)
    for schedule in (
        defs.weekday_pydantic_dbos_edgar_catalyst_schedule,
        defs.weekday_promptfoo_regression_schedule,
    ):
        assert schedule.default_status == DefaultScheduleStatus.STOPPED
    assert "0.127.0" in (defs.promptfoo_regression_job.description or "")
    assert "0.126.0" not in (defs.promptfoo_regression_job.description or "")


def test_op_guard_names_google_and_refuses_an_unknown_provider(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    budget, headroom = defs._assert_off_hot_path_banked_api_guards(
        provider="google", budget_raw="0.50", budget_env_var="TIER0_EDGAR_CATALYST_DAILY_BUDGET_USD"
    )
    # The floor variables are not required for Google.
    assert (budget, headroom) == (Decimal("0.50"), None)
    with pytest.raises(ValueError, match="Unknown banked-API provider 'mistral'"):
        defs._assert_off_hot_path_banked_api_guards(
            provider="mistral",  # ty: ignore[invalid-argument-type]
            budget_raw="0.50",
            budget_env_var="TIER0_EDGAR_CATALYST_DAILY_BUDGET_USD",
        )
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(PermissionError, match="GEMINI_API_KEY"):
        defs._assert_off_hot_path_banked_api_guards(
            provider="google",
            budget_raw="0.50",
            budget_env_var="TIER0_EDGAR_CATALYST_DAILY_BUDGET_USD",
        )


@pytest.mark.parametrize("name", POOL_FIXTURE_FORBIDDEN_ENV)
def test_op_guard_refuses_each_forbidden_key_variable(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv(name, "another-key")
    with pytest.raises(PermissionError, match=name):
        defs._assert_off_hot_path_banked_api_guards(
            provider="google",
            budget_raw="0.50",
            budget_env_var="TIER0_EDGAR_CATALYST_DAILY_BUDGET_USD",
        )


def test_op_ledger_check_reports_the_month_total_and_refuses_without_a_ledger(
    funded_google_pool: Any,
) -> None:
    pool = funded_google_pool
    seen = defs._assert_off_hot_path_pool_ledger()
    assert seen["pool"] == pool.label
    assert seen["ledger_file"] == pool.ledger.path.name
    assert seen["monthly_cap_usd"] == "25.00"
    assert Decimal(seen["month_total_usd"]) in (Decimal("4.84"), Decimal("0"))
    pool.ledger.path.unlink()
    with pytest.raises(PoolLedgerError, match="does not exist"):
        defs._assert_off_hot_path_pool_ledger()


def test_both_jobs_refuse_in_the_op_when_the_ledger_is_missing(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The op is the second layer: it refuses before the workflow or the runner is entered."""
    _job_env(monkeypatch)
    entered: list[str] = []
    monkeypatch.setattr(
        wf, "run_edgar_catalyst_workflow", lambda *_a, **_k: entered.append("edgar")
    )
    monkeypatch.setattr(pf, "run_promptfoo_suite", lambda **_k: entered.append("promptfoo"))
    funded_google_pool.ledger.path.unlink()
    with pytest.raises(PoolLedgerError, match="does not exist"):
        defs.pydantic_dbos_edgar_catalyst_job.execute_in_process()
    with pytest.raises(PoolLedgerError, match="does not exist"):
        defs.promptfoo_regression_job.execute_in_process()
    assert entered == []


@pytest.mark.parametrize("name", POOL_FIXTURE_FORBIDDEN_ENV)
def test_both_jobs_refuse_each_forbidden_key_variable(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    _job_env(monkeypatch)
    entered: list[str] = []
    monkeypatch.setattr(
        wf, "run_edgar_catalyst_workflow", lambda *_a, **_k: entered.append("edgar")
    )
    monkeypatch.setattr(pf, "run_promptfoo_suite", lambda **_k: entered.append("promptfoo"))
    monkeypatch.setenv(name, "another-key")
    with pytest.raises(PermissionError, match=name):
        defs.pydantic_dbos_edgar_catalyst_job.execute_in_process()
    with pytest.raises(PermissionError, match=name):
        defs.promptfoo_regression_job.execute_in_process()
    assert entered == []
    assert funded_google_pool.kinds() == ["opening"]


def test_edgar_job_runs_google_by_default_and_records_the_ledger_it_started_from(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = funded_google_pool
    _job_env(monkeypatch)
    captured: dict[str, Any] = {}

    def fake_workflow(digest: Any, config: Any, *, use_dbos: bool = True) -> dict[str, Any]:
        captured.update(config=config, use_dbos=use_dbos)
        # The real preflight and gate, so the op's config is one the workflow accepts.
        preflight = wf._preflight_validate(digest, config)
        assert Decimal(preflight["projected_worst_case_usd"]) == Decimal("0.0136665")
        wf._funded_run_gate(config, preflight, api_key=None, now=pool.now)
        return {
            "schema_version": "tier0.edgar-catalyst-workflow.v2",
            "status": "OK",
            "deduplicated": False,
            "filing_id": digest.filing_id,
            "run_id": config.run_id,
            "idempotency_digest_sha256": preflight["idempotency_digest_sha256"],
            "dbos_workflow_id": preflight["idempotency_digest_sha256"],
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
            "stop_flags": [],
        }

    monkeypatch.setattr(wf, "run_edgar_catalyst_workflow", fake_workflow)
    assert defs.pydantic_dbos_edgar_catalyst_job.execute_in_process().success is True
    config = captured["config"]
    assert (config.provider, config.model) == ("google", "gemini-4-hydrogen")
    assert config.daily_budget_usd == Decimal("0.50")
    assert config.pool_remaining_above_floor_usd is None
    assert config.max_output_tokens == 1024
    assert captured["use_dbos"] is True
    receipt = json.loads(
        (
            pool.data_root / "manifests" / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
        ).read_text()
    )
    assert receipt["pool_ledger_at_start"]["pool"] == pool.label
    assert receipt["pool_ledger_at_start"]["monthly_cap_usd"] == "25.00"
    assert POOL_FIXTURE_GEMINI_KEY not in json.dumps(receipt)


def test_edgar_schedule_marks_reuse_without_republishing_a_charge(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _job_env(monkeypatch)
    old = {
        "schema_version": "tier0.edgar-catalyst-workflow.v2",
        "status": "OK",
        "deduplicated": True,
        "advisory_only": True,
        "order_eligible": False,
        "filing_id": "acc-20260924-scheduled-ref-001",
        "idempotency_digest_sha256": "a" * 64,
        "original_updated_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "brief": {
            "cik": "0001045810",
            "accession": "acc-20260924-scheduled-ref-001",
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
            "rationale": "Clean pre-wall 8-K with zero equity dilution.",
            "allow_postwall_live": False,
        },
        "pool_ledger": {"settled_usd": "0.000645"},
        "provider_response_id": "prior",
    }
    old.update(
        idempotency_digest_sha256=wf.compute_v2_filing_idempotency_digest(old["filing_id"]),
        original_run_id="original",
        request_count=0,
        dedup_cost_usd="0",
    )
    old["original_receipt"] = dict(
        old,
        run_id="original",
        deduplicated=False,
        request_count=1,
        telemetry={"estimated_total_cost_usd": "0.000645"},
    )
    monkeypatch.setattr(
        wf,
        "run_edgar_catalyst_workflow",
        lambda digest, config, **kw: dict(old, run_id=config.run_id),
    )
    assert defs.pydantic_dbos_edgar_catalyst_job.execute_in_process().success
    path = (
        funded_google_pool.data_root
        / "manifests"
        / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    )
    receipt = json.loads(path.read_text())
    assert receipt["status"] == "REUSED" and receipt["request_count"] == 0
    assert receipt["original_receipt_id"] == old["idempotency_digest_sha256"]
    assert "prior" not in path.read_text() and "settled_usd" not in path.read_text()
    assert funded_google_pool.kinds() == ["opening"]


def test_edgar_job_fails_when_the_workflow_reports_a_stopped_call(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _job_env(monkeypatch)
    monkeypatch.setattr(
        wf,
        "run_edgar_catalyst_workflow",
        lambda *_a, **_k: {
            "status": "STOPPED_SERVED_MODEL_MISMATCH",
            "advisory_only": True,
            "order_eligible": False,
        },
    )
    with pytest.raises(RuntimeError, match="STOPPED_SERVED_MODEL_MISMATCH"):
        defs.pydantic_dbos_edgar_catalyst_job.execute_in_process()


def test_google_promptfoo_refuses_before_probe_key_reserve_or_eval(
    funded_google_pool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = install_fake_promptfoo(tmp_path, config_path=pf.DEFAULT_LIVE_CONFIG)
    monkeypatch.delenv("GEMINI_API_KEY")
    kwargs: dict[str, Any] = dict(
        daily_budget_usd=Decimal("2.50"),
        offline=False,
        provider="google",
        model="gemini-4-hydrogen",
        promptfoo_bin=str(fake.bin_path),
    )
    assert pf.run_promptfoo_suite(**kwargs, dry_run=True)["status"] == "DRY_RUN_OK"
    with pytest.raises(PermissionError, match="GOOGLE_HTTP_STATUS_UNAVAILABLE"):
        pf.run_promptfoo_suite(**kwargs)
    assert fake.invocations() == []
    assert funded_google_pool.kinds() == ["opening"]


def test_promptfoo_job_runs_the_tracked_google_suite_through_the_ledger(
    funded_google_pool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Dagster job with nothing stubbed but the binary and the telemetry sink."""
    pool = funded_google_pool
    _job_env(monkeypatch)
    fake = install_fake_promptfoo(tmp_path, config_path=pf.DEFAULT_LIVE_CONFIG)
    monkeypatch.setattr(pf, "_require_google_http_status", lambda: None)
    monkeypatch.setenv("PATH", f"{fake.bin_path.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(
        pf, "emit_promptfoo_telemetry", lambda *_a, **_k: {"otel_flush_ok": True, "stubbed": True}
    )
    result = defs.promptfoo_regression_job.execute_in_process()
    assert result.success is True
    assert fake.evaluated_ranges() == [f"{i}:{i + 1}" for i in range(40)]
    assert pool.kinds() == ["opening", *["reserve", "settle"] * 40]
    receipt = json.loads(
        (pool.data_root / "manifests" / "weekday_promptfoo_regression_receipt.json").read_text()
    )
    assert receipt["status"] == "OK"
    assert receipt["pool_ledger_at_start"]["pool"] == pool.label
    suite = receipt["suite_result"]
    assert suite["provider_id"] == "google:gemini-4-hydrogen"
    assert Decimal(suite["pool_ledger"]["reserved_usd"]) == Decimal("1.9637265")
    assert suite["genai_meter_receipt"]["written"] is True
    meter = pool.data_root / "manifests" / suite["genai_meter_receipt"]["filename"]
    assert len(json.loads(meter.read_text())["observations"]) == 40
    journal = defs.summarize_promptfoo_regression_for_journal(receipt)
    assert journal["stop"] is None
    assert journal["pool_ledger"]["pool"] == pool.label
    assert (journal["passed_cases"], journal["total_cases"]) == (40, 40)
    assert POOL_FIXTURE_GEMINI_KEY not in json.dumps(receipt)


def test_promptfoo_job_fails_and_keeps_its_receipt_when_the_suite_stops_on_a_429(
    funded_google_pool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = funded_google_pool
    _job_env(monkeypatch)
    fake = install_fake_promptfoo(tmp_path, config_path=pf.DEFAULT_LIVE_CONFIG)
    fake.behave(2, mode="http_429")
    monkeypatch.setattr(pf, "_require_google_http_status", lambda: None)
    monkeypatch.setenv("PATH", f"{fake.bin_path.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(pf, "emit_promptfoo_telemetry", lambda *_a, **_k: {"stubbed": True})
    with pytest.raises(RuntimeError, match="STOPPED_PROVIDER_HTTP_429"):
        defs.promptfoo_regression_job.execute_in_process()
    assert fake.evaluated_ranges() == ["0:1", "1:2", "2:3"]
    receipt = json.loads(
        (pool.data_root / "manifests" / "weekday_promptfoo_regression_receipt.json").read_text()
    )
    journal = defs.summarize_promptfoo_regression_for_journal(receipt)
    assert journal["status"] == "STOPPED_PROVIDER_HTTP_429"
    assert journal["stop"]["case_index"] == 2
    assert pool.ledger.read().unsettled_reserves() == ()


def test_promptfoo_job_still_refuses_an_unconfigured_pool_for_anthropic(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _job_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-banked-key-not-real")
    run_config = {
        "ops": {
            "promptfoo_regression_op": {
                "config": {"provider": "anthropic", "model": "claude-opus-5-5"}
            }
        }
    }
    with pytest.raises(dm.DailyBudgetExceededError, match="no banked-API pool headroom"):
        defs.promptfoo_regression_job.execute_in_process(run_config=run_config)


# --- The unit files -------------------------------------------------------------------------------

_EDGAR_SERVICE = "tier0-sota-pydantic-dbos-edgar.service"
_EDGAR_TIMER = "tier0-sota-pydantic-dbos-edgar.timer"
_PROMPTFOO_SERVICE = "tier0-sota-promptfoo-regression.service"
_PROMPTFOO_TIMER = "tier0-sota-promptfoo-regression.timer"
_UNITS = (_EDGAR_SERVICE, _EDGAR_TIMER, _PROMPTFOO_SERVICE, _PROMPTFOO_TIMER)


def _unit(name: str) -> str:
    return (SYSTEMD_DIR / name).read_text(encoding="utf-8")


def _unit_inline_python(unit_text: str) -> str:
    (exec_line,) = [ln for ln in unit_text.splitlines() if ln.startswith("ExecStart=")]
    match = re.fullmatch(r'ExecStart=(?P<argv>.+?) -c "(?P<code>[^"]+)"', exec_line)
    assert match is not None, exec_line
    return match.group("code")


@pytest.mark.parametrize("name", [_EDGAR_SERVICE, _PROMPTFOO_SERVICE])
def test_services_have_no_restart_policy(name: str) -> None:
    """A stopped paid run must not be started again by systemd."""
    text = _unit(name)
    assert "Restart=" not in text
    assert "RestartSec" not in text
    assert "Type=oneshot" in text.splitlines()


@pytest.mark.parametrize("name", [_EDGAR_TIMER, _PROMPTFOO_TIMER])
def test_timers_do_not_catch_up_on_a_missed_run(name: str) -> None:
    lines = _unit(name).splitlines()
    assert "Persistent=false" in lines
    assert not [line for line in lines if line.startswith("Persistent=") and "false" not in line]
    assert not [line for line in lines if line.startswith(("OnBootSec", "OnStartupSec"))]


def test_edgar_timer_runs_before_the_promptfoo_timer_on_weekdays() -> None:
    assert "OnCalendar=Mon..Fri *-*-* 17:15:00 America/New_York" in _unit(_EDGAR_TIMER)
    assert f"Unit={_EDGAR_SERVICE}" in _unit(_EDGAR_TIMER)
    assert "OnCalendar=Mon..Fri *-*-* 17:30:00 America/New_York" in _unit(_PROMPTFOO_TIMER)
    assert f"Unit={_PROMPTFOO_SERVICE}" in _unit(_PROMPTFOO_TIMER)


def test_promptfoo_start_timeout_covers_forty_cases_at_the_case_timeout() -> None:
    (line,) = [
        ln for ln in _unit(_PROMPTFOO_SERVICE).splitlines() if ln.startswith("TimeoutStartSec=")
    ]
    timeout = int(line.split("=", 1)[1])
    suite = pf.load_paid_google_suite(pf.DEFAULT_LIVE_CONFIG, model=pf.DEFAULT_GOOGLE_MODEL_ID)
    worst_run = len(suite.cases) * pf.DEFAULT_CASE_TIMEOUT_SECONDS
    assert worst_run == 4800
    # The version probe and a margin for start-up and the receipt on top of the cases.
    assert timeout >= worst_run + pf.PROMPTFOO_VERSION_PROBE_TIMEOUT_SECONDS + 300
    (edgar_line,) = [
        ln for ln in _unit(_EDGAR_SERVICE).splitlines() if ln.startswith("TimeoutStartSec=")
    ]
    assert (
        int(edgar_line.split("=", 1)[1])
        >= 3 * wf.WorkflowRunConfig(daily_budget_usd=None).timeout_seconds
    )


@pytest.mark.parametrize(
    ("name", "budget_line", "model_line"),
    [
        (
            _EDGAR_SERVICE,
            "Environment=TIER0_EDGAR_CATALYST_DAILY_BUDGET_USD=20.00",
            "Environment=TIER0_EDGAR_CATALYST_MODEL=gemini-4-neon",
        ),
        (
            _PROMPTFOO_SERVICE,
            "Environment=TIER0_PROMPTFOO_DAILY_BUDGET_USD=20.00",
            "Environment=TIER0_PROMPTFOO_MODEL=gemini-4-neon",
        ),
    ],
)
def test_services_carry_the_budget_the_pool_label_and_the_hardening(
    name: str, budget_line: str, model_line: str
) -> None:
    text = _unit(name)
    lines = text.splitlines()
    for line in (
        budget_line,
        model_line,
        "Environment=TIER0_BANKED_API_POOL_LABEL=WSL-G01",
        "Environment=TIER0_BANKED_API_POOL_MONTHLY_CAP_USD=200.00",
        "Environment=BANKED_API_TRANSPORT=direct",
        "Environment=LIVE_EXECUTION_ENABLED=false",
        "Environment=TIER0_DATA_ROOT=%h/sota-data",
        "Environment=MLFLOW_TRACKING_URI=http://127.0.0.1:15000",
        "Environment=OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318",
        "Nice=19",
        "WorkingDirectory=%h/noesis",
    ):
        assert line in lines, line
    # Only the banked_api profile reaches the process, and the broker key pair is removed.
    (exec_line,) = [ln for ln in lines if ln.startswith("ExecStart=")]
    assert exec_line.startswith(
        "ExecStart=/usr/bin/env fnox exec -P banked_api --no-defaults -- "
        "/usr/bin/env -u APCA_API_KEY_ID -u APCA_API_SECRET_KEY "
        "%h/noesis/.venv/bin/python -B -c "
    )
    assert exec_line.count("fnox exec") == 1
    # No static pool headroom is pinned: for Google the ledger is the pool guard.
    assert not re.search(
        r"^Environment=TIER0_BANKED_API_POOL_(REMAINING|METERED)", text, re.MULTILINE
    )
    # No key, no key-selecting variable and no API host override is set by the unit itself.
    assert not re.search(
        r"^Environment=(GEMINI|GOOGLE|PALM|VERTEX|ANTHROPIC|OPENAI)_", text, re.MULTILINE
    )
    assert "refuses to run without" in text
    assert "The cap bounds only this job and the" in text


@pytest.mark.parametrize("name", _UNITS)
def test_units_hold_no_host_identity(name: str) -> None:
    raw = (SYSTEMD_DIR / name).read_bytes()
    text = raw.decode("utf-8")
    assert b"\r\n" not in raw
    # User-scope templates: the home directory is %h, never a literal account path.
    assert b"/home/" not in raw
    assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}", text), "email address"
    for forbidden in ("EDGAR_IDENTITY", "SEC_EDGAR", "User-Agent", "AIza", "sk-ant-", "sk-proj-"):
        assert forbidden not in text, forbidden
    assert "LIVE_EXECUTION_ENABLED=true" not in text
    assert "tier0-live-supervisor" not in text


def test_units_verify_with_systemd_analyze() -> None:
    systemd_analyze = shutil.which("systemd-analyze")
    if os.name == "nt" or systemd_analyze is None:
        return
    verified = subprocess.run(  # noqa: S603
        [systemd_analyze, "verify", "--man=no", *[str(SYSTEMD_DIR / name) for name in _UNITS]],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verified.returncode == 0, verified.stdout + verified.stderr


def test_edgar_unit_inline_code_runs_the_google_workflow_behind_both_gates(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run the unit's own inline code, with only the workflow call itself replaced."""
    pool = funded_google_pool
    _job_env(monkeypatch)
    code = _unit_inline_python(_unit(_EDGAR_SERVICE))
    # systemd expands % and $ inside ExecStart, so the inline code must use neither.
    assert "%" not in code and "$" not in code
    assert "_assert_off_hot_path_pool_ledger()" in code
    assert "provider='google'" in code and "_resolve_off_hot_path_model" in code
    captured: list[tuple[Any, Any, bool]] = []

    orig_updated_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")

    original: dict[str, Any] = {}

    def fake_workflow(digest: Any, config: Any, *, use_dbos: bool = True) -> dict[str, Any]:
        captured.append((digest, config, use_dbos))
        if len(captured) == 2:
            return {
                **original,
                "deduplicated": True,
                "run_id": config.run_id,
                "original_receipt": original,
                "original_updated_at_utc": orig_updated_at,
                "original_run_id": captured[0][1].run_id,
                "request_count": 0,
                "dedup_cost_usd": "0",
            }
        # The real preflight and gate: the unit's digest and config are ones they accept.
        preflight = wf._preflight_validate(digest, config)
        wf._funded_run_gate(config, preflight, api_key=None, now=pool.now)
        original.update(
            {
                "schema_version": "tier0.edgar-catalyst-workflow.v2",
                "status": "OK",
                "deduplicated": False,
                "filing_id": digest.filing_id,
                "run_id": config.run_id,
                "idempotency_digest_sha256": preflight["idempotency_digest_sha256"],
                "dbos_workflow_id": preflight["idempotency_digest_sha256"],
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
                "stop_flags": [],
                "pool_ledger": {"settled_usd": "0.000645"},
                "observability": {},
                "request_count": 1,
                "telemetry": {"estimated_total_cost_usd": "0.000645"},
            }
        )
        return original

    monkeypatch.setattr(wf, "run_edgar_catalyst_workflow", fake_workflow)
    capsys.readouterr()
    exec(compile(code, _EDGAR_SERVICE, "exec"), {})  # noqa: S102
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "OK" and printed["deduplicated"] is False
    assert printed["pool_ledger"] == {"settled_usd": "0.000645"}
    digest, config, use_dbos = captured[0]
    assert use_dbos is True
    assert (config.provider, config.model) == ("google", "gemini-4-hydrogen")
    assert config.daily_budget_usd == Decimal("0.50")
    assert config.max_output_tokens == 5120
    assert config.thinking_budget == 3072
    assert config.allow_postwall_live is False
    # A schedule invocation has its own id. DBOS sees the original accession on every run.
    assert (
        digest.filing_id == defs._load_prewall_edgar_digest(pool.data_root / "manifests").filing_id
    )
    exec(compile(code, _EDGAR_SERVICE, "exec"), {})  # noqa: S102
    reused_stdout = json.loads(capsys.readouterr().out)
    assert reused_stdout["status"] == "REUSED" and reused_stdout["deduplicated"] is True
    assert reused_stdout["request_count"] == 0 and reused_stdout["dedup_cost_usd"] == "0"
    assert reused_stdout["original_receipt_id"] == original["idempotency_digest_sha256"]
    assert reused_stdout["original_updated_at_utc"] == orig_updated_at
    assert captured[1][0].filing_id == digest.filing_id
    assert config.run_id and captured[1][1].run_id != config.run_id
    receipt_text = (
        pool.data_root / "manifests" / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    ).read_text()
    receipt = json.loads(receipt_text)
    assert receipt["status"] == "REUSED" and receipt["deduplicated"] is True
    assert receipt["pool_ledger_at_start"]["pool"] == pool.label
    assert receipt["run_id"] == captured[1][1].run_id
    assert receipt["original_run_id"] == config.run_id
    assert receipt["filing_id"] == digest.filing_id
    assert receipt["original_receipt_id"] == original["idempotency_digest_sha256"]
    assert receipt["original_updated_at_utc"] == orig_updated_at
    assert receipt["request_count"] == 0
    assert receipt["dedup_cost_usd"] == "0"
    assert "settled_usd" not in receipt_text


def test_edgar_unit_inline_code_exits_non_zero_on_a_stopped_or_invalid_run(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _job_env(monkeypatch)
    code = compile(_unit_inline_python(_unit(_EDGAR_SERVICE)), _EDGAR_SERVICE, "exec")
    ok = {"status": "OK", "deduplicated": False, "advisory_only": True, "order_eligible": False}
    for broken in (
        {**ok, "status": "STOPPED_SERVICE_TIER_NOT_STANDARD"},
        {**ok, "status": "TELEMETRY_FAILED"},
        {**ok, "deduplicated": True, "status": "METER_FAILED"},
        {**ok, "deduplicated": None},
        {**ok, "deduplicated": 1},
        {**ok, "order_eligible": True},
    ):
        monkeypatch.setattr(wf, "run_edgar_catalyst_workflow", lambda *_a, _r=broken, **_k: _r)
        with pytest.raises(SystemExit):
            exec(code, {})  # noqa: S102
    receipt = (
        funded_google_pool.data_root
        / "manifests"
        / ("weekday_pydantic_dbos_edgar_catalyst_receipt.json")
    )
    assert not receipt.exists()

    def stopped(*_a: Any, **_k: Any) -> Any:
        raise wf.PaidCallStoppedError("stopped", stop_reason="http_429", http_status=429)

    monkeypatch.setattr(wf, "run_edgar_catalyst_workflow", stopped)
    with pytest.raises(wf.PaidCallStoppedError):
        exec(code, {})  # noqa: S102


def test_edgar_unit_inline_code_refuses_without_a_ledger(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _job_env(monkeypatch)
    entered: list[str] = []
    monkeypatch.setattr(wf, "run_edgar_catalyst_workflow", lambda *_a, **_k: entered.append("x"))
    funded_google_pool.ledger.path.unlink()
    with pytest.raises(PoolLedgerError, match="does not exist"):
        exec(  # noqa: S102
            compile(_unit_inline_python(_unit(_EDGAR_SERVICE)), _EDGAR_SERVICE, "exec"), {}
        )
    assert entered == []


def test_now_is_injectable_for_the_dagster_ledger_check() -> None:
    """The op's own check reads the wall clock; the gates that reserve take an injected one."""
    import inspect

    assert "clock" in inspect.signature(wf.run_edgar_catalyst_workflow).parameters
    assert "clock" in inspect.signature(pf.run_promptfoo_suite).parameters
    assert datetime.now(UTC).tzinfo is UTC


# --- Wave 10: Frontier Gemini models ($200/mo pools), $20/day breaker, transport guards ----------


def test_frontier_google_models_pricing_thinking_bounds_and_metering(tmp_path: Path) -> None:
    neon = dm.resolve_model_pricing("google", "gemini-4-neon", total_input_tokens=1000)
    assert neon.input_usd_per_1m == Decimal("3.00")
    assert neon.output_usd_per_1m == Decimal("15.00")
    assert neon.cache_read_multiplier == Decimal("0.05")
    assert neon.input_usd_per_1m * neon.cache_read_multiplier == Decimal("0.1500")
    assert neon.batch_discount_multiplier == Decimal("0.50")
    assert neon.batch_cache_read_usd_per_1m == Decimal("0.075")
    assert neon.max_input_tokens == 1_048_576
    assert dm.resolve_google_lowest_thinking_level("gemini-4-neon") == "LOW"
    assert dm.resolve_google_output_bound_tokens("gemini-4-neon", 65_536) == 65_536
    with pytest.raises(ValueError, match="above the output limit"):
        dm.resolve_google_output_bound_tokens("gemini-4-neon", 65_537)

    flash38 = dm.resolve_model_pricing("google", "gemini-3.8-flash", total_input_tokens=1000)
    assert flash38.input_usd_per_1m == Decimal("1.50")
    assert flash38.output_usd_per_1m == Decimal("7.50")
    assert flash38.cache_read_multiplier == Decimal("0.10")
    assert flash38.input_usd_per_1m * flash38.cache_read_multiplier == Decimal("0.1500")
    assert flash38.batch_discount_multiplier == Decimal("0.50")
    assert flash38.batch_cache_read_usd_per_1m == Decimal("0.075")
    assert flash38.max_input_tokens == 1_048_576
    assert dm.resolve_google_lowest_thinking_level("gemini-3.8-flash") == "LOW"
    assert dm.resolve_google_output_bound_tokens("gemini-3.8-flash", 65_536) == 65_536

    usage = {
        "input_tokens": 2000,
        "output_tokens": 500,
        "input_tokens_details": {"cached_tokens": 1000},
    }
    pre_cutoff = datetime(2026, 12, 15, 0, 0, tzinfo=UTC)
    neon_tel = dm.compute_prompt_cache_telemetry(
        usage,
        provider="google",
        model="gemini-4-neon",
        is_batch=False,
        cache_ttl="implicit",
        as_of=pre_cutoff,
    )
    assert (
        neon_tel.estimated_total_cost_usd
        == (
            Decimal(1000) * Decimal("3.00")
            + Decimal(1000) * Decimal("0.15")
            + Decimal(500) * Decimal("15.00")
        )
        / MILLION
    )
    neon_batch = dm.compute_prompt_cache_telemetry(
        usage,
        provider="google",
        model="gemini-4-neon",
        is_batch=True,
        cache_ttl="implicit",
        as_of=pre_cutoff,
    )
    assert (
        neon_batch.estimated_total_cost_usd
        == (
            Decimal(1000) * Decimal("1.50")
            + Decimal(1000) * Decimal("0.075")
            + Decimal(500) * Decimal("7.50")
        )
        / MILLION
    )

    flash38_tel = dm.compute_prompt_cache_telemetry(
        usage, provider="google", model="gemini-3.8-flash", is_batch=False, cache_ttl="implicit"
    )
    assert (
        flash38_tel.estimated_total_cost_usd
        == (
            Decimal(1000) * Decimal("1.50")
            + Decimal(1000) * Decimal("0.15")
            + Decimal(500) * Decimal("7.50")
        )
        / MILLION
    )

    for frontier_model in ("gemini-4-neon", "gemini-3.8-flash"):
        if frontier_model == "gemini-4-neon":
            settings = wf.build_submit_model_settings(
                _google_config(
                    tmp_path,
                    model=frontier_model,
                    max_output_tokens=5120,
                    thinking_budget=3072,
                )
            )
            assert settings["google_thinking_config"] == {
                "thinking_budget": 3072,
                "include_thoughts": False,
            }
        else:
            settings = wf.build_submit_model_settings(
                _google_config(tmp_path, model=frontier_model, max_output_tokens=1024)
            )
            assert settings["google_thinking_config"] == {
                "thinking_level": "LOW",
                "include_thoughts": False,
            }


def test_edgar_unit_and_gate_honor_frontier_200_pool_and_env_model(
    funded_google_pool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = funded_google_pool
    monkeypatch.setenv("TIER0_EDGAR_CATALYST_MODEL", "gemini-4-neon")
    monkeypatch.setenv("TIER0_EDGAR_CATALYST_DAILY_BUDGET_USD", "20.00")
    monkeypatch.setenv("TIER0_BANKED_API_POOL_MONTHLY_CAP_USD", "200.00")
    monkeypatch.setenv("BANKED_API_TRANSPORT", "direct")

    # Bring month spend above 80% ($160.00) on a $200.00 pool: non-blocking soft alert fires!
    pool.ledger.adjust(amount_usd=Decimal("160.16"), reason="test: 82.5% util", now=pool.now)
    seen = defs._assert_off_hot_path_pool_ledger()
    assert seen["monthly_cap_usd"] == "200.00"
    assert seen["soft_alert_threshold_usd"] == "160.00"
    assert seen["soft_alert_triggered"] is True

    config = _google_config(
        tmp_path,
        model="gemini-4-neon",
        daily_budget_usd=Decimal("20.00"),
        max_output_tokens=5120,
        thinking_budget=3072,
    )
    preflight = wf._preflight_validate(_digest(), config)
    wf._funded_run_gate(config, preflight, api_key=None, now=pool.now)
    assert preflight["pool_ledger_preflight"]["monthly_cap_usd"] == "200.00"
    assert preflight["pool_ledger_preflight"]["soft_alert_triggered"] is True

    # Pushing past $200.00 refuses cleanly with the resolved $200.00 cap.
    worst = Decimal(preflight["projected_worst_case_usd"])
    pool.ledger.adjust(
        amount_usd=Decimal("200.00") - Decimal("165.00") - worst + Decimal("0.01"),
        reason="test: past 200 cap",
        now=pool.now,
    )
    with pytest.raises(PoolLedgerCapExceededError, match="monthly cap of USD 200.00"):
        wf._funded_run_gate(config, preflight, api_key=None, now=pool.now)


def test_banked_api_transport_fail_closed_guards(
    funded_google_pool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BANKED_API_TRANSPORT", raising=False)
    monkeypatch.delenv("OMNIROUTE_EMERGENCY_FALLBACK", raising=False)
    monkeypatch.delenv("OMNIROUTE_BASE_URL", raising=False)

    direct = dm.resolve_banked_api_transport(model="gemini-4-neon")
    assert direct.mode == "direct" and direct.base_url is None

    # Valid loopback omniroute-direct with OMNIROUTE_EMERGENCY_FALLBACK=false.
    omni = dm.resolve_banked_api_transport(
        model="gemini-4-neon",
        env={
            "BANKED_API_TRANSPORT": "omniroute-direct",
            "OMNIROUTE_EMERGENCY_FALLBACK": "false",
        },
    )
    assert omni.mode == "omniroute-direct"
    assert omni.base_url == "http://127.0.0.1:20128"
    assert omni.emergency_fallback_disabled is True
    assert omni.api_key_only is True
    assert omni.combo_routing_permitted is False
    assert omni.interactive_oauth_admitted is False

    # Missing or non-false OMNIROUTE_EMERGENCY_FALLBACK fails closed.
    for bad_fallback in (None, "", "true", "1", "yes"):
        env = {"BANKED_API_TRANSPORT": "omniroute-direct"}
        if bad_fallback is not None:
            env["OMNIROUTE_EMERGENCY_FALLBACK"] = bad_fallback
        with pytest.raises(PermissionError, match="OMNIROUTE_EMERGENCY_FALLBACK=false"):
            dm.resolve_banked_api_transport(model="gemini-4-neon", env=env)

    # Non-loopback host or live broker port fails closed.
    for bad_host_url in (
        "http://0.0.0.0:20128",
        "http://localhost:20128",
        "http://example.com:20128",
        "http://192.168.1.50:20128",
    ):
        with pytest.raises(PermissionError, match="127.0.0.1"):
            dm.resolve_banked_api_transport(
                model="gemini-4-neon",
                env={
                    "BANKED_API_TRANSPORT": "omniroute-direct",
                    "OMNIROUTE_EMERGENCY_FALLBACK": "false",
                    "OMNIROUTE_BASE_URL": bad_host_url,
                },
            )
    for live_port in (4001, 7496, 8796, 8798):
        with pytest.raises(PermissionError, match="forbidden live broker port"):
            dm.resolve_banked_api_transport(
                model="gemini-4-neon",
                env={
                    "BANKED_API_TRANSPORT": "omniroute-direct",
                    "OMNIROUTE_EMERGENCY_FALLBACK": "false",
                    "OMNIROUTE_BASE_URL": f"http://127.0.0.1:{live_port}",
                },
            )

    # combo/* model or path routing is strictly forbidden.
    for combo_model in ("combo/best", "omniroute/combo/auto", "google:combo/x", "combo"):
        with pytest.raises(PermissionError, match="Combo routing"):
            dm.resolve_banked_api_transport(
                model=combo_model,
                env={
                    "BANKED_API_TRANSPORT": "omniroute-direct",
                    "OMNIROUTE_EMERGENCY_FALLBACK": "false",
                },
            )
    with pytest.raises(PermissionError, match="Combo routing path"):
        dm.resolve_banked_api_transport(
            model="gemini-4-neon",
            env={
                "BANKED_API_TRANSPORT": "omniroute-direct",
                "OMNIROUTE_EMERGENCY_FALLBACK": "false",
                "OMNIROUTE_BASE_URL": "http://127.0.0.1:20128/combo/v1",
            },
        )

    # Consumer OAuth overrides are strictly forbidden on omniroute-direct.
    with pytest.raises(PermissionError, match="consumer OAuth"):
        dm.resolve_banked_api_transport(
            model="gemini-4-neon",
            env={
                "BANKED_API_TRANSPORT": "omniroute-direct",
                "OMNIROUTE_EMERGENCY_FALLBACK": "false",
                "OMNIROUTE_USE_OAUTH": "true",
            },
        )

    # Unknown transport mode fails closed.
    with pytest.raises(ValueError, match="Unsupported BANKED_API_TRANSPORT"):
        dm.resolve_banked_api_transport(env={"BANKED_API_TRANSPORT": "proxy"})

    # Workflow preflight and Dagster op guards both enforce transport fail-closed.
    monkeypatch.setenv("BANKED_API_TRANSPORT", "omniroute-direct")
    with pytest.raises(PermissionError, match="OMNIROUTE_EMERGENCY_FALLBACK=false"):
        wf._preflight_validate(_digest(), _google_config(tmp_path, model="gemini-4-neon"))
    with pytest.raises(PermissionError, match="OMNIROUTE_EMERGENCY_FALLBACK=false"):
        defs._assert_off_hot_path_banked_api_guards(
            provider="google",
            budget_raw="20.00",
            budget_env_var="TIER0_EDGAR_CATALYST_DAILY_BUDGET_USD",
            model="gemini-4-neon",
        )


def test_promptfoo_frontier_configs_pass_paid_contract_and_auto_select() -> None:
    neon_suite = pf.load_paid_google_suite(pf.FRONTIER_NEON_LIVE_CONFIG, model="gemini-4-neon")
    assert len(neon_suite.cases) == 40
    assert neon_suite.provider_id == "google:gemini-4-neon"
    assert neon_suite.max_output_tokens == 5120
    assert neon_suite.suite_worst_case_usd == Decimal("3.927453")
    assert neon_suite.suite_worst_case_usd < Decimal("20.00")

    hydrogen_suite = pf.load_paid_google_suite(pf.DEFAULT_LIVE_CONFIG, model="gemini-4-hydrogen")
    assert len(hydrogen_suite.cases) == 40
    assert hydrogen_suite.provider_id == "google:gemini-4-hydrogen"
    assert hydrogen_suite.max_output_tokens == 5120
    assert hydrogen_suite.suite_worst_case_usd == Decimal("1.9637265")

    dry = pf.run_promptfoo_suite(
        daily_budget_usd=Decimal("20.00"),
        offline=False,
        dry_run=True,
        provider="google",
        model="gemini-4-neon",
    )
    assert dry["status"] == "DRY_RUN_OK"
    assert dry["provider_id"] == "google:gemini-4-neon"
    assert Path(dry["config_path"]) == pf.FRONTIER_NEON_LIVE_CONFIG
