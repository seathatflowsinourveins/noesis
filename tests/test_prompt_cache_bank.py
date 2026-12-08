"""Focused Wave 13 tests for prompt_cache_bank, pit_seal, decimal_meter & advisory_contract."""

from __future__ import annotations

import ast
import subprocess
import sys
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from evals.advisory_contract import (
    ABSTAIN_CHOICE,
    AdvisoryDirective,
    CatalystTriageBrief,
    DecisionCard,
    canonical_sha256,
    compute_salted_commitment,
    verify_salted_commitment,
)
from evals.decimal_meter import (
    DailyBudgetExceededError,
    _assert_projected_spend_within_budget,
    _validate_required_daily_budget_usd,
    canonicalize_genai_model_label,
    compute_prompt_cache_telemetry,
    validate_genai_low_cardinality_model,
)
from evals.dspy_self_reflect import (
    DEFAULT_DIRECT_API_BASE,
    DEFAULT_DIRECT_MODEL,
    build_direct_dspy_lm,
    configure_safe_dspy_cache,
    run_live_dspy_reflection,
    verify_dspy_reflection_module,
)
from evals.pit_seal import (
    FIT_END_DATE,
    PreWallViolationError,
    SealedHoldoutViolationError,
    anonymize_pit_text,
    assert_pit_holdout_seal,
)
from evals.prompt_cache_bank import (
    DEFAULT_ANTHROPIC_API_BASE,
    DEFAULT_OPENAI_API_BASE,
    OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
    OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
    EndpointAllowlistError,
    PrefixStabilityError,
    SecFilingDigest,
    build_sec_dilution_catalyst_workload,
    validate_provider_endpoint_url,
    verify_immutable_response_format,
)
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pit_holdout_seal_admits_fit_and_rejects_oct2_15_and_postwall() -> None:
    assert assert_pit_holdout_seal(date(2026, 10, 1)) == FIT_END_DATE
    assert assert_pit_holdout_seal("2026-09-30T19:59:59Z") == date(2026, 9, 30)

    for bad in ("2026-10-02", "2026-10-08T14:00:00Z", "2026-10-15"):
        with pytest.raises(SealedHoldoutViolationError):
            assert_pit_holdout_seal(bad, allow_postwall_live=False)
        with pytest.raises(PreWallViolationError):
            assert_pit_holdout_seal(bad, allow_postwall_live=True)

    with pytest.raises(SealedHoldoutViolationError):
        assert_pit_holdout_seal("2026-10-20", allow_postwall_live=False)
    assert assert_pit_holdout_seal("2026-10-20", allow_postwall_live=True) == date(2026, 10, 20)


def test_anonymize_pit_text_redacts_ticker_and_dates() -> None:
    out, alias = anonymize_pit_text(
        "NVDA filed an 8-K on 2026-09-24 noting strong data-center demand.",
        ticker="NVDA",
        filing_date=date(2026, 9, 24),
    )
    assert alias.startswith("ISSUER_")
    assert "NVDA" not in out
    assert "2026-09-24" not in out
    assert alias in out


def test_daily_budget_fail_closed_and_exact_decimal_5cat_meter() -> None:
    with pytest.raises(DailyBudgetExceededError):
        _validate_required_daily_budget_usd(None)
    with pytest.raises(DailyBudgetExceededError):
        _validate_required_daily_budget_usd(Decimal("0"))
    assert _validate_required_daily_budget_usd(Decimal("2.50")) == Decimal("2.50")

    tel = compute_prompt_cache_telemetry(
        {
            "input_tokens": 1000,
            "output_tokens": 500,
            "cache_read_input_tokens": 9000,
            "cache_creation_input_tokens": 2000,
            "cache_creation": {
                "ephemeral_1h_input_tokens": 2000,
                "ephemeral_5m_input_tokens": 0,
            },
        },
        provider="anthropic",
        model="claude-opus-5-5",
        is_batch=False,
        cache_ttl="1h",
        daily_budget_usd=Decimal("1.00"),
    )
    assert tel.usage_measured is True
    assert tel.total_input_tokens == 12000
    assert tel.estimated_total_cost_usd is not None
    assert tel.estimated_total_cost_usd > Decimal("0")

    with pytest.raises(DailyBudgetExceededError):
        _assert_projected_spend_within_budget(
            provider="anthropic",
            model="claude-opus-5-5",
            estimated_input_tokens=100_000,
            max_output_tokens=10_000,
            is_batch=False,
            daily_budget_usd=Decimal("0.01"),
        )


def test_endpoint_allowlist_direct_https_only_rejects_omniroute_and_live_ports() -> None:
    anth = validate_provider_endpoint_url(DEFAULT_ANTHROPIC_API_BASE, provider="anthropic")
    assert anth.hostname == "api.anthropic.com"
    oai = validate_provider_endpoint_url(DEFAULT_OPENAI_API_BASE, provider="openai")
    assert oai.hostname == "api.openai.com"

    for bad_url in (
        "http://127.0.0.1:20128/v1",
        "http://127.0.0.1:4001",
        "https://evil.example.com/v1",
        "http://api.anthropic.com",
    ):
        with pytest.raises(EndpointAllowlistError):
            validate_provider_endpoint_url(bad_url, provider="anthropic")


def test_advisory_contract_decision_card_and_salted_commitment() -> None:
    veto = AdvisoryDirective(action="veto", size_multiplier=Decimal("0"))
    assert veto.advisory_only is True
    assert veto.order_eligible is False

    with pytest.raises(ValidationError):
        AdvisoryDirective.model_validate(
            {"action": "none", "size_multiplier": Decimal("1"), "order_eligible": True}
        )
    with pytest.raises(ValidationError, match="veto advisory action requires size_multiplier == 0"):
        AdvisoryDirective(action="veto", size_multiplier=Decimal("0.5"))

    state = {"rsi": 42, "dilution_pct": "25.0"}
    card = DecisionCard(
        case_id="case-1",
        source_identity="sec-8k",
        source_version="v1",
        observation_cutoff_utc=datetime(2026, 9, 20, 14, 0, tzinfo=UTC),
        question="Veto on dilution?",
        choices=("veto", "admit", ABSTAIN_CHOICE),
        feature_state=state,
        feature_state_hash=canonical_sha256(state),
        advisory=veto,
    )
    commit = compute_salted_commitment(card, salt="tier0-secret-salt-01", salt_id="s1")
    assert verify_salted_commitment(card, commit, salt="tier0-secret-salt-01") is True
    assert verify_salted_commitment(card, commit, salt="wrong-secret-salt-99") is False

    with pytest.raises(ValidationError, match="choices must include 'cannot_tell'"):
        DecisionCard(
            case_id="case-2",
            source_identity="sec-8k",
            source_version="v1",
            observation_cutoff_utc=datetime(2026, 9, 20, 14, 0, tzinfo=UTC),
            question="Missing abstain",
            choices=("veto", "admit"),
            feature_state=state,
            feature_state_hash=canonical_sha256(state),
            advisory=veto,
        )

    brief = CatalystTriageBrief(
        cik="0001045810",
        accession="0001045810-26-000100",
        filed_at_utc=datetime(2026, 9, 24, 14, 0, tzinfo=UTC),
        dilution_risk_pct=Decimal("30"),
        going_concern=False,
        triage_verdict="DILUTION_VETO",
        advisory=veto,
        rationale="Severe 424B5 offering dilution.",
    )
    assert brief.advisory.order_eligible is False


def test_sec_workload_schema_and_genai_model_label_ssot() -> None:
    assert (
        verify_immutable_response_format(
            OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
            OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        )
        == OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256
    )
    with pytest.raises(PrefixStabilityError):
        verify_immutable_response_format(
            {"drifted": True}, OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256
        )

    workload = build_sec_dilution_catalyst_workload(
        [
            SecFilingDigest(
                filing_id="f-1",
                ticker="NVDA",
                form_type="8-K",
                filing_date="2026-09-20",
                excerpt_text="NVDA reported strong revenue on 2026-09-20.",
            )
        ]
    )
    assert len(workload["records"]) == 1
    assert "NVDA" not in workload["records"][0]["excerpt_text"]

    family, canonical = canonicalize_genai_model_label("claude-opus-5-5", provider="anthropic")
    assert family and canonical
    assert validate_genai_low_cardinality_model("claude-opus-5-5", provider="anthropic")


def test_dspy_direct_cleanup_no_omniroute_and_pit_guard() -> None:
    assert DEFAULT_DIRECT_API_BASE == "https://api.anthropic.com"
    assert "claude" in DEFAULT_DIRECT_MODEL
    assert configure_safe_dspy_cache() == {"enable_disk_cache": False, "enable_memory_cache": True}
    lm = build_direct_dspy_lm()
    assert lm.model == DEFAULT_DIRECT_MODEL
    with pytest.raises(EndpointAllowlistError):
        build_direct_dspy_lm(api_base="http://127.0.0.1:20128/v1")
    with pytest.raises(SealedHoldoutViolationError):
        run_live_dspy_reflection({"bad_date": "2026-10-08T14:00:00Z"}, offline=True)
    status = verify_dspy_reflection_module()
    assert status["ok"] is True


def test_cold_import_and_ast_isolation_zero_trading_imports() -> None:
    for rel in (
        "evals/prompt_cache_bank.py",
        "evals/pit_seal.py",
        "evals/decimal_meter.py",
        "evals/advisory_contract.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(
                        ("tier0_sota", "nautilus_trader", "alpaca", "ib_insync")
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(
                    ("tier0_sota", "nautilus_trader", "alpaca", "ib_insync")
                )

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import evals.prompt_cache_bank; "
            "assert 'tier0_sota' not in sys.modules; assert 'nautilus_trader' not in sys.modules",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
