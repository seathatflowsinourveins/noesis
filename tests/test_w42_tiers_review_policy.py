"""Wave 42 offline deterministic tests for Tier-S Opposite-Family Review Contract.

Covers:
1. Full 1-family and 2-family opposite-family routing matrices (AA Index 60-65) plus 3-family
   fail-closed `NoDisjointReviewerFamilyError`.
2. Consumer `<= 50%` Fable-only weekly quota cap with clean auto-spill to `claude-opus-5-5`
   (strictly decoupled from Opus 5.5) and fail-closed unknown-usage spill.
3. Default `allow_paid_api_fable=False` fail-closed (0% Fable) vs explicit opt-in
   `allow_paid_api_fable=True` on loopback `omniroute-direct` with `credits_only_fail_closed=True`
   and strict `Decimal` per-call + daily credit caps across Policy, DSPy 3.5.0 lm15, and Inspect AI.
4. `gemini/gemini-4-carbon` `>= 8192` output token floor cleanly across `omniroute-direct`
   alongside `gemini-4-neon` and `gemini-4-hydrogen`.
5. Zero `litellm`, zero runtime `assert`, and full `python -O` subprocess parity.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any, cast

import pytest
from dspy.clients.engines.lm15_engine import LM15Engine
from evals import dspy_self_reflect as dsr
from evals import tier0_inspect_eval as inspect_eval
from evals import tiers_review_policy as trp
from evals.decimal_meter import DailyBudgetExceededError

REPO_ROOT = Path(__file__).resolve().parents[1]

_OMNI_ENV: dict[str, str] = {
    "BANKED_API_TRANSPORT": "omniroute-direct",
    "OMNIROUTE_EMERGENCY_FALLBACK": "false",
    "OMNIROUTE_BASE_URL": "http://127.0.0.1:20128/v1",
}


# ---------------------------------------------------------------------------
# 1. Catalog invariants, schema contract, zero-assert & zero-litellm AST checks
# ---------------------------------------------------------------------------


def test_tier_s_catalog_aa_scores_and_ast_hygiene() -> None:
    assert trp.TIERS_REVIEW_POLICY_SCHEMA_VERSION == "tier0.tiers-review-policy.v1"
    assert trp.TIER_S_AA_INDEX_MIN == 60
    assert trp.TIER_S_AA_INDEX_MAX == 65

    expected_aa = {
        "claude-fable-5-2": 65,
        "gpt-6.3-astra": 64,
        "gemini-4-neon": 62,
        "gemini-4-carbon": 60,
    }
    assert set(trp.TIER_S_REVIEWER_CATALOG.keys()) == set(expected_aa.keys())
    for model_id, expected_score in expected_aa.items():
        spec = trp.TIER_S_REVIEWER_CATALOG[model_id]
        assert spec.aa_index == expected_score
        assert trp.TIER_S_AA_INDEX_MIN <= spec.aa_index <= trp.TIER_S_AA_INDEX_MAX
        assert spec.is_tier_s_primary is True
    assert trp.TIER_S_CARBON_SPEC.min_output_tokens == 8192
    assert trp.TIER_S_CARBON_SPEC.configured_output_tokens == 8192
    assert trp.TIER_S_FABLE_SPEC.min_output_tokens == 8192
    assert trp.TIER_S_FABLE_SPEC.configured_output_tokens == 8192
    assert trp.PAID_API_FABLE_MIN_MAX_OUTPUT_TOKENS == 8192
    assert trp.PAID_API_FABLE_HIGH_MIN_MAX_OUTPUT_TOKENS == 16_384
    assert trp.ANTHROPIC_OPUS_SPILL_SPEC.aa_index is None
    assert trp.ANTHROPIC_OPUS_SPILL_SPEC.is_tier_s_primary is False
    assert trp.ANTHROPIC_OPUS_SPILL_SPEC.is_fable is False

    # Zero runtime `assert` statements and zero `litellm` imports across all 3 modules.
    for rel in (
        "evals/tiers_review_policy.py",
        "evals/dspy_self_reflect.py",
        "evals/tier0_inspect_eval.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == [], (
            f"Runtime assert found in {rel} (breaks python -O parity)"
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("litellm")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("litellm")


# ---------------------------------------------------------------------------
# 2. Opposite-family routing matrices (1-family, 2-family & 3-family fail-closed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("author_input", "expected_family", "expected_primary_wire", "expected_secondary_wire"),
    [
        ("google", "google", "openai/gpt-6.3-astra", "anthropic/claude-fable-5-2"),
        ("gemini", "google", "openai/gpt-6.3-astra", "anthropic/claude-fable-5-2"),
        ("gemini/gemini-4-neon", "google", "openai/gpt-6.3-astra", "anthropic/claude-fable-5-2"),
        ("gemini-4-carbon", "google", "openai/gpt-6.3-astra", "anthropic/claude-fable-5-2"),
        (
            "google/gemini-4-hydrogen",
            "google",
            "openai/gpt-6.3-astra",
            "anthropic/claude-fable-5-2",
        ),
        ("openai", "openai", "anthropic/claude-fable-5-2", "gemini/gemini-4-neon"),
        ("codex", "openai", "anthropic/claude-fable-5-2", "gemini/gemini-4-neon"),
        ("openai/gpt-6.3-astra", "openai", "anthropic/claude-fable-5-2", "gemini/gemini-4-neon"),
        ("anthropic", "anthropic", "openai/gpt-6.3-astra", "gemini/gemini-4-neon"),
        ("claude", "anthropic", "openai/gpt-6.3-astra", "gemini/gemini-4-neon"),
        ("anthropic/claude-opus-5-5", "anthropic", "openai/gpt-6.3-astra", "gemini/gemini-4-neon"),
        ("claude-fable-5-2", "anthropic", "openai/gpt-6.3-astra", "gemini/gemini-4-neon"),
        ("claude-sonnet-5-5", "anthropic", "openai/gpt-6.3-astra", "gemini/gemini-4-neon"),
        ("claude-haiku-5-5", "anthropic", "openai/gpt-6.3-astra", "gemini/gemini-4-neon"),
    ],
)
def test_one_family_author_tier_s_opposite_family_routing_matrix(
    author_input: str,
    expected_family: str,
    expected_primary_wire: str,
    expected_secondary_wire: str,
) -> None:
    plan = trp.resolve_tier_s_review_plan(
        author_input,
        channel="consumer_cli",
        consumer_fable_weekly_usage_pct=Decimal("20"),
    )
    assert plan.schema_version == trp.TIERS_REVIEW_POLICY_SCHEMA_VERSION
    assert plan.author_families == (expected_family,)
    assert plan.primary.wire_model == expected_primary_wire
    assert plan.secondary is not None
    assert plan.secondary.wire_model == expected_secondary_wire
    assert plan.primary.family not in plan.author_families
    assert plan.secondary.family not in plan.author_families
    assert plan.primary.family != plan.secondary.family
    assert plan.opus_decoupled_from_fable_cap is True
    assert plan.credits_only_fail_closed is True

    # Verify canonical JSON serialization (allow_nan=False, sort_keys=True).
    payload = plan.to_dict()
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["schema_version"] == trp.TIERS_REVIEW_POLICY_SCHEMA_VERSION
    assert decoded["primary"]["wire_model"] == expected_primary_wire


@pytest.mark.parametrize(
    ("authors", "expected_authors", "expected_only_wire", "expected_only_family"),
    [
        (
            ["gemini/gemini-4-neon", "anthropic/claude-opus-5-5"],
            ("anthropic", "google"),
            "openai/gpt-6.3-astra",
            "openai",
        ),
        (
            ("google", "claude-fable-5-2"),
            ("anthropic", "google"),
            "openai/gpt-6.3-astra",
            "openai",
        ),
        (
            ["google", "openai/gpt-6.3-astra"],
            ("google", "openai"),
            "anthropic/claude-fable-5-2",
            "anthropic",
        ),
        (
            ["codex", "anthropic/claude-sonnet-5-5"],
            ("anthropic", "openai"),
            "gemini/gemini-4-neon",
            "google",
        ),
    ],
)
def test_two_family_author_selects_only_disjoint_third_family(
    authors: list[str] | tuple[str, ...],
    expected_authors: tuple[str, ...],
    expected_only_wire: str,
    expected_only_family: str,
) -> None:
    plan = trp.resolve_tier_s_review_plan(
        authors,
        channel="consumer_cli",
        consumer_fable_weekly_usage_pct=Decimal("10"),
    )
    assert plan.author_families == expected_authors
    assert plan.disjoint_families == (expected_only_family,)
    assert plan.primary.wire_model == expected_only_wire
    assert plan.primary.family == expected_only_family
    assert plan.primary.family not in plan.author_families
    assert plan.secondary is None


def test_three_family_author_and_same_family_review_fail_closed() -> None:
    with pytest.raises(trp.NoDisjointReviewerFamilyError) as exc_info:
        trp.resolve_tier_s_review_plan(
            ["gemini/gemini-4-neon", "openai/gpt-6.3-astra", "anthropic/claude-opus-5-5"],
            channel="consumer_cli",
            consumer_fable_weekly_usage_pct=Decimal("10"),
        )
    assert isinstance(exc_info.value, PermissionError)

    # Opposite-family assertion passes for disjoint pairs and fails closed on overlap.
    auth_fams, rev_fam = trp.assert_opposite_family_reviewer(
        author=["gemini/gemini-4-neon", "anthropic/claude-opus-5-5"],
        reviewer="openai/gpt-6.3-astra",
    )
    assert auth_fams == frozenset({"google", "anthropic"})
    assert rev_fam == "openai"

    for bad_author, bad_reviewer in (
        ("google", "gemini/gemini-4-carbon"),
        ("openai", "openai/gpt-6.3-astra"),
        ("anthropic", "anthropic/claude-fable-5-2"),
        (["google", "anthropic"], "anthropic/claude-opus-5-5"),
        (["google", "anthropic"], "gemini/gemini-4-neon"),
    ):
        with pytest.raises(PermissionError, match="Same-family review forbidden"):
            trp.assert_opposite_family_reviewer(author=bad_author, reviewer=bad_reviewer)


def test_invalid_authors_virtual_namespaces_legacy_and_secrets_fail_closed() -> None:
    for bad_perm in ("combo/best", "openai/auto/best", "aihorde/model", "dva/free"):
        with pytest.raises(PermissionError):
            trp.resolve_tier_s_review_plan(bad_perm)

    for bad_val in (
        "",
        "   ",
        "gemini-3.5-flash-lite",
        "gemini/gemini-3.8-flash",
        "openai/gpt-6.2-sol",
        "openai/gpt-5-mini",
        "anthropic/claude-sonnet-4-6",
        "anthropic/claude-3-5-haiku-latest",
        "openai/gemini-4-neon",
        "anthropic/gpt-6.3-astra",
        "sk-secret-token-like",
        "gemini/AIzaFakeSecretKey",
        "unknown/model",
        [],
        {"google": True},
        b"google",
    ):
        with pytest.raises(ValueError):
            trp.resolve_tier_s_review_plan(cast(Any, bad_val))


# ---------------------------------------------------------------------------
# 3. Consumer <= 50% Fable-only cap -> clean auto-spill to Opus 5.5
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("usage_pct", "projected_pct", "expect_fable", "expect_reason"),
    [
        (Decimal("0"), Decimal("0"), True, "within_consumer_fable_50pct_cap"),
        (Decimal("25.5"), Decimal("0"), True, "within_consumer_fable_50pct_cap"),
        (Decimal("49.99"), Decimal("0"), True, "within_consumer_fable_50pct_cap"),
        (Decimal("45"), Decimal("5"), True, "within_consumer_fable_50pct_cap"),
        (Decimal("45"), Decimal("5.01"), False, "consumer_fable_projected_cap_exceeded"),
        (Decimal("50"), Decimal("0"), False, "consumer_fable_cap_reached"),
        (Decimal("50.01"), Decimal("0"), False, "consumer_fable_cap_reached"),
        (Decimal("100"), Decimal("0"), False, "consumer_fable_cap_reached"),
        (None, Decimal("0"), False, "consumer_fable_usage_unknown_fail_closed"),
    ],
)
def test_consumer_fable_50pct_cap_auto_spills_to_opus_decoupled(
    usage_pct: Decimal | None,
    projected_pct: Decimal,
    expect_fable: bool,
    expect_reason: str,
) -> None:
    decision = trp.evaluate_consumer_fable_cap(
        consumer_fable_weekly_usage_pct=usage_pct,
        projected_fable_call_pct=projected_pct,
    )
    assert decision.fable_permitted is expect_fable
    assert decision.spilled_to_opus is (not expect_fable)
    assert decision.opus_decoupled_from_fable_cap is True
    assert decision.cap_pct == Decimal("50")
    assert decision.reason == expect_reason
    assert decision.selected_model == (
        "anthropic/claude-fable-5-2" if expect_fable else "anthropic/claude-opus-5-5"
    )

    # Verify integration across Google-authored (secondary), OpenAI-authored (primary),
    # and 2-family Google+OpenAI-authored (sole disjoint 3rd family) plans.
    for author, slot in (
        ("google", "secondary"),
        ("openai", "primary"),
        (["google", "openai"], "primary"),
    ):
        plan = trp.resolve_tier_s_review_plan(
            author,
            channel="consumer_cli",
            consumer_fable_weekly_usage_pct=usage_pct,
            projected_fable_call_pct=projected_pct,
        )
        chosen = plan.primary if slot == "primary" else plan.secondary
        assert chosen is not None
        assert chosen.family == "anthropic"
        assert chosen.wire_model == (
            "anthropic/claude-fable-5-2" if expect_fable else "anthropic/claude-opus-5-5"
        )
        assert plan.fable_permitted is expect_fable
        assert plan.fable_spilled_to_opus is (not expect_fable)
        assert plan.fable_spill_reason == (None if expect_fable else expect_reason)
        assert plan.opus_decoupled_from_fable_cap is True


def test_consumer_cap_rejects_non_decimal_float_bool_out_of_range_and_channel_drift() -> None:
    for bad_pct in (
        25.0,
        25,
        True,
        False,
        "25",
        Decimal("-0.01"),
        Decimal("100.01"),
        Decimal("NaN"),
        Decimal("Infinity"),
    ):
        with pytest.raises(ValueError):
            trp.evaluate_consumer_fable_cap(consumer_fable_weekly_usage_pct=cast(Any, bad_pct))
        with pytest.raises(ValueError):
            trp.evaluate_consumer_fable_cap(
                consumer_fable_weekly_usage_pct=Decimal("10"),
                projected_fable_call_pct=cast(Any, bad_pct),
            )

    # Cross-channel bypass attempts MUST fail closed.
    with pytest.raises(ValueError, match="paid_api_omniroute"):
        trp.resolve_tier_s_review_plan(
            "google",
            channel="consumer_cli",
            allow_paid_api_fable=True,
        )
    with pytest.raises(ValueError, match="consumer_cli"):
        trp.resolve_tier_s_review_plan(
            "google",
            channel="paid_api_omniroute",
            consumer_fable_weekly_usage_pct=Decimal("10"),
        )
    with pytest.raises(ValueError, match="consumer_cli"):
        trp.resolve_tier_s_review_plan(
            "google",
            channel="paid_api_omniroute",
            projected_fable_call_pct=Decimal("5"),
        )


# ---------------------------------------------------------------------------
# 4. Paid-API Fable opt-in (`allow_paid_api_fable=False` vs `True` credit-capped)
# ---------------------------------------------------------------------------


def test_paid_api_fable_default_fail_closed_vs_opt_in_credit_capped_policy() -> None:
    # Default paid_api_omniroute keeps 0% Fable -> spills Anthropic slot to Opus 5.5.
    default_plan = trp.resolve_tier_s_review_plan("openai", channel="paid_api_omniroute")
    assert default_plan.primary.wire_model == "anthropic/claude-opus-5-5"
    assert default_plan.fable_permitted is False
    assert default_plan.fable_spilled_to_opus is True
    assert default_plan.fable_spill_reason == "paid_api_fable_opt_in_required"
    assert default_plan.paid_api_fable_receipt is None

    # strict_paid_api_fable=True with allow_paid_api_fable=False raises PermissionError.
    with pytest.raises(PermissionError, match="0% Fable"):
        trp.resolve_tier_s_review_plan(
            "openai",
            channel="paid_api_omniroute",
            allow_paid_api_fable=False,
            strict_paid_api_fable=True,
        )

    # Exact Decimal projection (base Fable >= 8192 floor, #648/#649):
    # 10_000 in * $8/1M + 8192 out * $40/1M = $0.08 + $0.32768 = $0.40768
    proj = trp.project_fable_worst_case_call_usd(
        estimated_input_tokens=10_000,
        max_output_tokens=8192,
    )
    assert proj == Decimal("0.40768")
    # Default max_output_tokens=None resolves to 8192 for base and 16384 for -high/-xhigh/-max.
    assert trp.project_fable_worst_case_call_usd(estimated_input_tokens=0) == Decimal("0.32768")
    assert trp.project_fable_worst_case_call_usd(
        fable_model="anthropic/claude-fable-5-2-high", estimated_input_tokens=0
    ) == Decimal("0.65536")
    # 5m cache write (1.25x): 10_000 * 1.25 * $8/1M + $0.32768 = $0.10 + $0.32768 = $0.42768
    assert trp.project_fable_worst_case_call_usd(
        estimated_input_tokens=10_000, max_output_tokens=8192, cache_write_ttl="5m"
    ) == Decimal("0.42768")
    # 1h cache write (2.00x): 10_000 * 2.00 * $8/1M + $0.32768 = $0.16 + $0.32768 = $0.48768
    assert trp.project_fable_worst_case_call_usd(
        estimated_input_tokens=10_000, max_output_tokens=8192, cache_write_ttl="1h"
    ) == Decimal("0.48768")

    # Wave 42 (#648/#649): Base Fable MUST reject < 8192 (incl. 4096);
    # -high/-xhigh/-max variants MUST reject < 16384 (incl. 4096 & 8192)!
    for bad_base_out in (512, 4096, 8191, 65_537, True):
        with pytest.raises(ValueError):
            trp.validate_paid_api_fable_output_tokens(cast(Any, bad_base_out))
    for high_variant in (
        "anthropic/claude-fable-5-2-high",
        "anthropic/claude-fable-5-2-xhigh",
        "anthropic/claude-fable-5-2-max",
    ):
        assert trp.resolve_paid_api_fable_min_output_tokens(high_variant) == 16_384
        for bad_high_out in (4096, 8192, 16_383):
            with pytest.raises(ValueError, match="16384"):
                trp.validate_paid_api_fable_output_tokens(bad_high_out, fable_model=high_variant)
        with pytest.raises(ValueError, match="65536"):
            trp.validate_paid_api_fable_output_tokens(65_537, fable_model=high_variant)

    # Explicit opt-in on paid_api_omniroute with credits_only_fail_closed=True + Decimal caps.
    opt_in_plan = trp.resolve_tier_s_review_plan(
        "openai",
        channel="paid_api_omniroute",
        allow_paid_api_fable=True,
        credits_only_fail_closed=True,
        daily_budget_usd=Decimal("2.50"),
        per_call_budget_usd=Decimal("0.50"),
        prior_daily_spend_usd=Decimal("0.50"),
        estimated_input_tokens=10_000,
        fable_max_output_tokens=8192,
    )
    assert opt_in_plan.primary.wire_model == "anthropic/claude-fable-5-2"
    assert opt_in_plan.primary.aa_index == 65
    assert opt_in_plan.primary.min_output_tokens == 8192
    assert opt_in_plan.primary.configured_output_tokens == 8192
    assert opt_in_plan.fable_permitted is True
    assert opt_in_plan.fable_spilled_to_opus is False
    assert opt_in_plan.paid_api_fable_receipt is not None
    assert opt_in_plan.paid_api_fable_receipt.min_output_tokens_floor == 8192
    assert opt_in_plan.paid_api_fable_receipt.projected_call_usd == Decimal("0.40768")
    assert opt_in_plan.paid_api_fable_receipt.per_call_budget_usd == Decimal("0.50")
    assert opt_in_plan.paid_api_fable_receipt.daily_budget_usd == Decimal("2.50")

    # High-effort paid-API Fable enforces >= 16384 AND explicit per-call budget >= $0.65536.
    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        trp.resolve_tier_s_review_plan(
            "openai",
            channel="paid_api_omniroute",
            allow_paid_api_fable=True,
            fable_effort="high",
            daily_budget_usd=Decimal("2.50"),
            per_call_budget_usd=Decimal("0.50"),  # $0.65536 > $0.50
        )
    opt_in_high = trp.resolve_tier_s_review_plan(
        "openai",
        channel="paid_api_omniroute",
        allow_paid_api_fable=True,
        fable_effort="high",
        daily_budget_usd=Decimal("2.50"),
        per_call_budget_usd=Decimal("1.00"),
    )
    assert opt_in_high.primary.wire_model == "anthropic/claude-fable-5-2-high"
    assert opt_in_high.primary.min_output_tokens == 16_384
    assert opt_in_high.primary.configured_output_tokens == 16_384
    assert opt_in_high.paid_api_fable_receipt is not None
    assert opt_in_high.paid_api_fable_receipt.projected_call_usd == Decimal("0.65536")

    # Fail-closed rejections on direct transport, card fallback, ceiling breaches, & bad types.
    with pytest.raises(PermissionError, match="omniroute-direct"):
        trp.validate_paid_api_fable_opt_in(
            allow_paid_api_fable=True,
            transport_mode="direct",
            credits_only_fail_closed=True,
            daily_budget_usd=Decimal("2.50"),
        )
    with pytest.raises(PermissionError, match="credits_only_fail_closed"):
        trp.validate_paid_api_fable_opt_in(
            allow_paid_api_fable=True,
            transport_mode="omniroute-direct",
            credits_only_fail_closed=False,
            daily_budget_usd=Decimal("2.50"),
        )
    with pytest.raises(DailyBudgetExceededError):
        trp.validate_paid_api_fable_opt_in(
            allow_paid_api_fable=True,
            transport_mode="omniroute-direct",
            daily_budget_usd=None,
        )
    with pytest.raises(DailyBudgetExceededError, match="ceiling"):
        trp.validate_paid_api_fable_opt_in(
            allow_paid_api_fable=True,
            transport_mode="omniroute-direct",
            daily_budget_usd=Decimal("10.01"),
        )
    with pytest.raises(DailyBudgetExceededError, match="ceiling"):
        trp.validate_paid_api_fable_opt_in(
            allow_paid_api_fable=True,
            transport_mode="omniroute-direct",
            daily_budget_usd=Decimal("5.00"),
            per_call_budget_usd=Decimal("2.01"),
        )
    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        trp.validate_paid_api_fable_opt_in(
            allow_paid_api_fable=True,
            transport_mode="omniroute-direct",
            daily_budget_usd=Decimal("2.50"),
            per_call_budget_usd=Decimal("0.50"),
            max_output_tokens=16_384,  # 16384 * $40/1M = $0.65536 > $0.50
        )
    with pytest.raises(DailyBudgetExceededError, match="daily_budget_usd"):
        trp.validate_paid_api_fable_opt_in(
            allow_paid_api_fable=True,
            transport_mode="omniroute-direct",
            daily_budget_usd=Decimal("1.00"),
            per_call_budget_usd=Decimal("0.50"),
            prior_daily_spend_usd=Decimal("0.80"),
            max_output_tokens=8192,  # 0.80 + 0.32768 = 1.12768 > 1.00
        )
    with pytest.raises(ValueError, match="strict bool"):
        trp.validate_paid_api_fable_opt_in(
            allow_paid_api_fable=cast(Any, 1),
            transport_mode="omniroute-direct",
            daily_budget_usd=Decimal("2.50"),
        )
    for bad_dec in (0.5, 1, True, "0.50", Decimal("NaN"), Decimal("Infinity")):
        with pytest.raises(ValueError):
            trp.validate_paid_api_fable_opt_in(
                allow_paid_api_fable=True,
                transport_mode="omniroute-direct",
                daily_budget_usd=Decimal("2.50"),
                per_call_budget_usd=cast(Any, bad_dec),
            )


def test_dspy_and_inspect_paid_api_fable_opt_in_and_runtime_per_call_metering() -> None:
    # Default allow_paid_api_fable=False stays 0% Fable fail-closed in BOTH DSPy and Inspect AI.
    with pytest.raises(PermissionError, match="0% Fable"):
        dsr.build_omniroute_dspy_lm(model="anthropic/claude-fable-5-2", env=_OMNI_ENV)
    with pytest.raises(PermissionError, match="0% Fable"):
        inspect_eval.build_omniroute_live_api_solver(
            provider="anthropic",
            model="anthropic/claude-fable-5-2",
            env=_OMNI_ENV,
        )

    # Explicit opt-in on omniroute-direct enforces >= 8192 for base Fable and >= 16384 for -high.
    with pytest.raises(ValueError, match="8192"):
        dsr.resolve_dspy_transport_plan(
            model="anthropic/claude-fable-5-2",
            transport="omniroute-direct",
            allow_paid_api_fable=True,
            daily_budget_usd=Decimal("2.00"),
            per_call_budget_usd=Decimal("0.50"),
            max_tokens=4096,
            env=_OMNI_ENV,
        )
    with pytest.raises(ValueError, match="16384"):
        dsr.build_omniroute_dspy_lm(
            model="anthropic/claude-fable-5-2-high",
            allow_paid_api_fable=True,
            daily_budget_usd=Decimal("2.00"),
            per_call_budget_usd=Decimal("1.00"),
            max_tokens=8192,
            env=_OMNI_ENV,
        )

    dspy_plan = dsr.resolve_dspy_transport_plan(
        model="anthropic/claude-fable-5-2",
        transport="omniroute-direct",
        allow_paid_api_fable=True,
        credits_only_fail_closed=True,
        daily_budget_usd=Decimal("2.00"),
        per_call_budget_usd=Decimal("0.50"),
        max_tokens=8192,
        env=_OMNI_ENV,
    )
    assert dspy_plan["transport_mode"] == "omniroute-direct"
    assert dspy_plan["provider"] == "anthropic"
    assert dspy_plan["wire_model"] == "anthropic/claude-fable-5-2"
    assert dspy_plan["dspy_model"] == "openai/anthropic/claude-fable-5-2"
    assert dspy_plan["fable_permitted"] is True
    assert dspy_plan["credits_only_fail_closed"] is True
    assert dspy_plan["max_tokens"] == 8192
    assert dspy_plan["daily_budget_usd"] == "2.00"
    assert dspy_plan["per_call_budget_usd"] == "0.50"
    assert dspy_plan["projected_fable_call_usd"] == "0.32768"

    dspy_lm = dsr.build_omniroute_dspy_lm(
        model="anthropic/claude-fable-5-2",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("2.00"),
        per_call_budget_usd=Decimal("0.50"),
        env=_OMNI_ENV,
    )
    assert dspy_lm.model == "openai/anthropic/claude-fable-5-2"
    assert dspy_lm.kwargs["max_tokens"] == 8192
    assert "litellm" not in sys.modules
    resolved_engine = str(LM15Engine(model_type="chat").resolve(dspy_lm.model))
    assert "wire model 'anthropic/claude-fable-5-2'" in resolved_engine

    dspy_lm_high = dsr.build_omniroute_dspy_lm(
        model="anthropic/claude-fable-5-2-high",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("2.00"),
        per_call_budget_usd=Decimal("1.00"),
        env=_OMNI_ENV,
    )
    assert dspy_lm_high.model == "openai/anthropic/claude-fable-5-2-high"
    assert dspy_lm_high.kwargs["max_tokens"] == 16_384

    # Offline DSPy reflection and GEPA preflight also support opt-in Fable with credit caps.
    refl = dsr.run_live_dspy_reflection(
        {"optuna": {}},
        model="anthropic/claude-fable-5-2",
        transport="omniroute-direct",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("2.00"),
        per_call_budget_usd=Decimal("0.50"),
        offline=True,
        env=_OMNI_ENV,
    )
    assert refl["status"] == "skipped_offline"
    assert refl["fable_permitted"] is True
    assert refl["max_tokens"] == 8192
    assert refl["per_call_budget_usd"] == "0.50"

    gepa = dsr.compile_gepa_reflection_program(
        model="anthropic/claude-fable-5-2",
        transport="omniroute-direct",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("2.00"),
        per_call_budget_usd=Decimal("0.50"),
        offline=True,
        env=_OMNI_ENV,
    )
    assert gepa["status"] == "skipped_offline"
    assert gepa["fable_permitted"] is True
    assert gepa["max_tokens"] == 8192
    assert gepa["per_call_budget_usd"] == "0.50"

    # Runtime DailyBudgetSpendCapCallback enforces exact Decimal Fable pricing ($8/$40 per 1M)
    # on BOTH base `claude-fable-5-2` AND `-high`/`-xhigh`/`-max` variants + per_call_budget_usd.
    for fable_slug in ("anthropic/claude-fable-5-2", "anthropic/claude-fable-5-2-high"):
        cb = dsr.DailyBudgetSpendCapCallback(
            provider="anthropic",
            model=fable_slug,
            daily_budget_usd=Decimal("2.00"),
            per_call_budget_usd=Decimal("0.05"),
        )
        # 1000 in ($0.008) + 500 out ($0.020) = $0.028 <= $0.05 per-call cap
        cost_ok = cb.meter_entry(
            {"uuid": f"{fable_slug}-1", "usage": {"prompt_tokens": 1000, "completion_tokens": 500}}
        )
        assert cost_ok == Decimal("0.028")
        # 1000 in ($0.008) + 2000 out ($0.080) = $0.088 > $0.05 per-call cap (< $2.00 daily)
        with pytest.raises(DailyBudgetExceededError, match="per-call spend cap"):
            cb.meter_entry(
                {
                    "uuid": f"{fable_slug}-2",
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 2000},
                }
            )

    # Inspect AI opt-in Fable requires explicit daily_budget_usd & >=8192 / >=16384 floors.
    with pytest.raises(DailyBudgetExceededError):
        inspect_eval.build_omniroute_live_api_solver(
            provider="anthropic",
            model="anthropic/claude-fable-5-2",
            allow_paid_api_fable=True,
            env=_OMNI_ENV,
        )
    with pytest.raises(ValueError, match="8192"):
        inspect_eval.build_omniroute_live_api_solver(
            provider="anthropic",
            model="anthropic/claude-fable-5-2",
            allow_paid_api_fable=True,
            daily_budget_usd=Decimal("2.00"),
            max_tokens=4096,
            env=_OMNI_ENV,
        )
    with pytest.raises(ValueError, match="16384"):
        inspect_eval.build_omniroute_live_api_solver(
            provider="anthropic",
            model="anthropic/claude-fable-5-2-high",
            allow_paid_api_fable=True,
            daily_budget_usd=Decimal("2.00"),
            per_call_budget_usd=Decimal("1.00"),
            max_tokens=8192,
            env=_OMNI_ENV,
        )
    inspect_cfg = inspect_eval.build_omniroute_live_api_solver(
        provider="anthropic",
        model="anthropic/claude-fable-5-2",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("2.00"),
        per_call_budget_usd=Decimal("0.50"),
        env=_OMNI_ENV,
    )
    assert inspect_cfg["model"] == "openai-api/omniroute/anthropic/claude-fable-5-2"
    assert inspect_cfg["fable_permitted"] is True
    assert inspect_cfg["max_tokens"] == 8192
    assert inspect_cfg["daily_budget_usd"] == "2.00"
    assert inspect_cfg["per_call_budget_usd"] == "0.50"
    assert inspect_cfg["projected_fable_call_usd"] == "0.32768"

    inspect_cfg_high = inspect_eval.build_omniroute_live_api_solver(
        provider="anthropic",
        model="anthropic/claude-fable-5-2-high",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("2.00"),
        per_call_budget_usd=Decimal("1.00"),
        env=_OMNI_ENV,
    )
    assert inspect_cfg_high["model"] == "openai-api/omniroute/anthropic/claude-fable-5-2-high"
    assert inspect_cfg_high["max_tokens"] == 16_384
    assert inspect_cfg_high["projected_fable_call_usd"] == "0.65536"

    # Opt-in Fable MUST fail closed on direct transport, card fallback, and non-canonical slugs.
    with pytest.raises(PermissionError, match="omniroute-direct"):
        dsr.build_direct_dspy_lm(
            model="anthropic/claude-fable-5-2",
            allow_paid_api_fable=True,
            daily_budget_usd=Decimal("2.00"),
            env={},
        )
    with pytest.raises(PermissionError, match="omniroute-direct"):
        inspect_eval.build_optional_live_api_solver(
            allow_live_api=True,
            provider="anthropic",
            model="anthropic/claude-fable-5-2",
            transport="direct",
            allow_paid_api_fable=True,
            daily_budget_usd=Decimal("2.00"),
            env={},
        )
    for bad_fable_variant in (
        "anthropic/claude-fable-5-2-ultra",
        "claude-fable5-2",
        "anthropic/claude-fable_5_2",
        "openai/claude-fable-5-2",
    ):
        with pytest.raises((PermissionError, ValueError)):
            dsr.build_omniroute_dspy_lm(
                model=bad_fable_variant,
                allow_paid_api_fable=True,
                daily_budget_usd=Decimal("2.00"),
                env=_OMNI_ENV,
            )


# ---------------------------------------------------------------------------
# 5. `gemini/gemini-4-carbon` >= 8192 output floor across omniroute-direct
# ---------------------------------------------------------------------------


def test_gemini_4_carbon_8192_output_floor_across_policy_dspy_and_inspect() -> None:
    # Default max_tokens=None on gemini-4-carbon resolves to 8192 in DSPy AND Inspect AI,
    # while neon and hydrogen stay at 4096.
    lm_carbon = dsr.build_omniroute_dspy_lm(model="gemini/gemini-4-carbon", env=_OMNI_ENV)
    assert lm_carbon.model == "openai/gemini/gemini-4-carbon"
    assert lm_carbon.kwargs["max_tokens"] == 8192

    lm_neon = dsr.build_omniroute_dspy_lm(model="gemini/gemini-4-neon", env=_OMNI_ENV)
    assert lm_neon.kwargs["max_tokens"] == 4096

    lm_hydrogen = dsr.build_omniroute_dspy_lm(model="gemini/gemini-4-hydrogen", env=_OMNI_ENV)
    assert lm_hydrogen.kwargs["max_tokens"] == 4096

    cfg_carbon = inspect_eval.build_omniroute_live_api_solver(
        provider="google", model="gemini/gemini-4-carbon", env=_OMNI_ENV
    )
    assert cfg_carbon["model"] == "openai-api/omniroute/gemini/gemini-4-carbon"
    assert cfg_carbon["max_tokens"] == 8192

    cfg_carbon_16k = inspect_eval.build_omniroute_live_api_solver(
        provider="google",
        model="gemini/gemini-4-carbon",
        max_tokens=16_384,
        tier_s_review=True,
        env=_OMNI_ENV,
    )
    assert cfg_carbon_16k["max_tokens"] == 16_384

    # All Tier-S review paths strictly enforce >= 8192 (and <= 65536) for gemini-4-carbon.
    for bad_carbon_tokens in (0, -1, 512, 4096, 8191, 65_537, True):
        with pytest.raises(ValueError):
            trp.validate_gemini_carbon_output_tokens(cast(Any, bad_carbon_tokens))
        with pytest.raises(ValueError):
            trp.resolve_tier_s_review_plan(
                "anthropic",
                channel="consumer_cli",
                google_preference="gemini-4-carbon",
                carbon_max_output_tokens=cast(Any, bad_carbon_tokens),
            )
        with pytest.raises(ValueError):
            dsr.build_omniroute_dspy_lm(
                model="gemini/gemini-4-carbon",
                max_tokens=cast(Any, bad_carbon_tokens),
                tier_s_review=True,
                env=_OMNI_ENV,
            )
        with pytest.raises(ValueError):
            inspect_eval.build_omniroute_live_api_solver(
                provider="google",
                model="gemini/gemini-4-carbon",
                max_tokens=cast(Any, bad_carbon_tokens),
                tier_s_review=True,
                env=_OMNI_ENV,
            )

    # Google preference selects Carbon (AA 60, >= 8192) cleanly alongside Neon (AA 62, >= 4096).
    carbon_plan = trp.resolve_tier_s_review_plan(
        "anthropic",
        channel="consumer_cli",
        google_preference="gemini-4-carbon",
        carbon_max_output_tokens=12_288,
    )
    assert carbon_plan.secondary is not None
    assert carbon_plan.secondary.wire_model == "gemini/gemini-4-carbon"
    assert carbon_plan.secondary.aa_index == 60
    assert carbon_plan.secondary.min_output_tokens == 8192
    assert carbon_plan.secondary.configured_output_tokens == 12_288
    assert [alt.canonical_model for alt in carbon_plan.google_tier_s_alternatives] == [
        "gemini-4-carbon",
        "gemini-4-neon",
    ]


# ---------------------------------------------------------------------------
# 6. End-to-end Tier-S DSPy & Inspect AI opposite-family builders
# ---------------------------------------------------------------------------


def test_tier_s_dspy_and_inspect_opposite_family_builders() -> None:
    # 1. Google author -> primary is openai/gpt-6.3-astra; secondary spills to Opus by default,
    # or routes to Fable when allow_paid_api_fable=True with strict Decimal caps.
    lm_primary = dsr.build_tier_s_review_dspy_lm("google", env=_OMNI_ENV)
    assert lm_primary.model == "openai/openai/gpt-6.3-astra"
    assert lm_primary.kwargs["max_tokens"] == 4096

    lm_secondary_default = dsr.build_tier_s_review_dspy_lm(
        "google", reviewer_slot="secondary", env=_OMNI_ENV
    )
    assert lm_secondary_default.model == "openai/anthropic/claude-opus-5-5"

    lm_secondary_fable = dsr.build_tier_s_review_dspy_lm(
        "google",
        reviewer_slot="secondary",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("2.00"),
        per_call_budget_usd=Decimal("0.50"),
        env=_OMNI_ENV,
    )
    assert lm_secondary_fable.model == "openai/anthropic/claude-fable-5-2"

    # 2. OpenAI author with google_preference="gemini-4-carbon":
    # primary (claude-opus-5-5) accepts 4096 while secondary (carbon) enforces >= 8192.
    lm_oai_primary = dsr.build_tier_s_review_dspy_lm(
        "openai",
        reviewer_slot="primary",
        google_preference="gemini-4-carbon",
        max_tokens=4096,
        env=_OMNI_ENV,
    )
    assert lm_oai_primary.model == "openai/anthropic/claude-opus-5-5"
    assert lm_oai_primary.kwargs["max_tokens"] == 4096

    lm_oai_carbon = dsr.build_tier_s_review_dspy_lm(
        "openai",
        reviewer_slot="secondary",
        google_preference="gemini-4-carbon",
        env=_OMNI_ENV,
    )
    assert lm_oai_carbon.model == "openai/gemini/gemini-4-carbon"
    assert lm_oai_carbon.kwargs["max_tokens"] == 8192

    with pytest.raises(ValueError, match="8192"):
        dsr.build_tier_s_review_dspy_lm(
            "openai",
            reviewer_slot="secondary",
            google_preference="gemini-4-carbon",
            max_tokens=4096,
            env=_OMNI_ENV,
        )

    # 3. 2-family author (Gemini + Claude) -> primary is ONLY disjoint Astra; secondary fails.
    inspect_3rd = inspect_eval.build_tier_s_review_inspect_solver(
        ["gemini/gemini-4-neon", "anthropic/claude-opus-5-5"],
        env=_OMNI_ENV,
    )
    assert inspect_3rd["model"] == "openai-api/omniroute/openai/gpt-6.3-astra"
    assert inspect_3rd["review_policy"]["secondary"] is None
    assert inspect_eval.resolve_inspect_eval_kwargs(inspect_3rd)["model_base_url"] == (
        "http://127.0.0.1:20128/v1"
    )

    with pytest.raises(trp.NoDisjointReviewerFamilyError):
        dsr.build_tier_s_review_dspy_lm(
            ["gemini/gemini-4-neon", "anthropic/claude-opus-5-5"],
            reviewer_slot="secondary",
            env=_OMNI_ENV,
        )
    with pytest.raises(trp.NoDisjointReviewerFamilyError):
        inspect_eval.build_tier_s_review_inspect_solver(
            ["gemini/gemini-4-neon", "anthropic/claude-opus-5-5"],
            reviewer_slot="secondary",
            env=_OMNI_ENV,
        )

    # 4. Inspect AI builder with Carbon and explicit paid-API Fable opt-in.
    inspect_carbon = inspect_eval.build_tier_s_review_inspect_solver(
        ["openai/gpt-6.3-astra", "anthropic/claude-opus-5-5"],
        google_preference="gemini-4-carbon",
        env=_OMNI_ENV,
    )
    assert inspect_carbon["model"] == "openai-api/omniroute/gemini/gemini-4-carbon"
    assert inspect_carbon["max_tokens"] == 8192
    with pytest.raises(ValueError, match="8192"):
        inspect_eval.build_tier_s_review_inspect_solver(
            ["openai/gpt-6.3-astra", "anthropic/claude-opus-5-5"],
            google_preference="gemini-4-carbon",
            max_tokens=4096,
            env=_OMNI_ENV,
        )

    inspect_fable = inspect_eval.build_tier_s_review_inspect_solver(
        ["google", "openai"],
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("2.00"),
        per_call_budget_usd=Decimal("0.50"),
        env=_OMNI_ENV,
    )
    assert inspect_fable["model"] == "openai-api/omniroute/anthropic/claude-fable-5-2"
    assert inspect_fable["fable_permitted"] is True
    assert inspect_fable["daily_budget_usd"] == "2.00"
    assert inspect_fable["per_call_budget_usd"] == "0.50"


# ---------------------------------------------------------------------------
# 7. Regression tests for GPT-6.3-Astra opposite-family P1 review findings
# ---------------------------------------------------------------------------


def test_astra_p1_1_low_precision_decimal_context_cannot_bypass_caps() -> None:
    """Astra P1-1: ambient localcontext().prec=2 must never round away cap breaches."""
    with localcontext() as ctx:
        ctx.prec = 2
        # 49 + 1.4 = 50.4 > 50 -> MUST spill to Opus 5.5, never round to 50.
        dec = trp.evaluate_consumer_fable_cap(
            consumer_fable_weekly_usage_pct=Decimal("49"),
            projected_fable_call_pct=Decimal("1.4"),
        )
        assert dec.fable_permitted is False
        assert dec.spilled_to_opus is True
        assert dec.selected_model == "anthropic/claude-opus-5-5"
        assert dec.reason == "consumer_fable_projected_cap_exceeded"

        # 12_600 out * $40/1M = $0.504 > $0.50 per-call cap -> MUST raise, never round to $0.50.
        proj = trp.project_fable_worst_case_call_usd(
            estimated_input_tokens=0,
            max_output_tokens=12_600,
        )
        assert proj == Decimal("0.504")
        with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
            trp.validate_paid_api_fable_opt_in(
                allow_paid_api_fable=True,
                transport_mode="omniroute-direct",
                daily_budget_usd=Decimal("2.50"),
                per_call_budget_usd=Decimal("0.50"),
                max_output_tokens=12_600,
            )

        # Daily spend addition 0.67 + 0.334 = 1.004 > 1.00 -> MUST raise, never round to 1.0.
        with pytest.raises(DailyBudgetExceededError, match="daily_budget_usd"):
            trp.validate_paid_api_fable_opt_in(
                allow_paid_api_fable=True,
                transport_mode="omniroute-direct",
                daily_budget_usd=Decimal("1.00"),
                per_call_budget_usd=Decimal("0.50"),
                prior_daily_spend_usd=Decimal("0.68"),
                max_output_tokens=8192,  # 0.68 + 0.32768 = 1.00768 > 1.00
            )


def test_astra_p1_2_single_pass_author_snapshot_for_generators_and_stateful_iterables() -> None:
    """Astra P1-2: builders snapshot author families once (safe on generators & stateful objs)."""

    class _MutatingAuthors:
        def __init__(self) -> None:
            self.calls = 0

        def __iter__(self) -> Any:
            self.calls += 1
            return iter(("openai", "google") if self.calls == 1 else ("anthropic", "google"))

    # Stateful iterable MUST be consumed strictly once and NEVER select an original author family.
    dspy_authors = _MutatingAuthors()
    dspy_resolved = dsr.resolve_tier_s_dspy_review_plan(
        dspy_authors,
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("10.00"),
        max_tokens=8192,
        env=_OMNI_ENV,
    )
    assert dspy_authors.calls == 1
    assert dspy_resolved["selected_reviewer"]["family"] == "anthropic"
    assert dspy_resolved["selected_reviewer"]["wire_model"] == "anthropic/claude-fable-5-2"

    inspect_authors = _MutatingAuthors()
    inspect_cfg = inspect_eval.build_tier_s_review_inspect_solver(
        inspect_authors,
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("10.00"),
        max_tokens=8192,
        env=_OMNI_ENV,
    )
    assert inspect_authors.calls == 1
    assert inspect_cfg["selected_reviewer"]["family"] == "anthropic"
    assert inspect_cfg["model"] == "openai-api/omniroute/anthropic/claude-fable-5-2"

    # Single-use generators MUST succeed cleanly on explicit Fable/Carbon max_tokens paths too.
    gen_dspy = (m for m in ("openai/gpt-6.3-astra", "anthropic/claude-opus-5-5"))
    lm_gen = dsr.build_tier_s_review_dspy_lm(
        gen_dspy,
        google_preference="gemini-4-carbon",
        max_tokens=12_288,
        env=_OMNI_ENV,
    )
    assert lm_gen.model == "openai/gemini/gemini-4-carbon"
    assert lm_gen.kwargs["max_tokens"] == 12_288

    gen_inspect = (m for m in ("openai/gpt-6.3-astra", "anthropic/claude-opus-5-5"))
    cfg_gen = inspect_eval.build_tier_s_review_inspect_solver(
        gen_inspect,
        google_preference="gemini-4-carbon",
        max_tokens=12_288,
        env=_OMNI_ENV,
    )
    assert cfg_gen["model"] == "openai-api/omniroute/gemini/gemini-4-carbon"
    assert cfg_gen["max_tokens"] == 12_288


def test_astra_p1_3_meter_entry_does_not_suppress_key_after_compute_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Astra P1-3: a failed cost computation must NOT mark call_key as already metered."""
    cb = dsr.DailyBudgetSpendCapCallback(
        provider="anthropic",
        model="anthropic/claude-fable-5-2",
        daily_budget_usd=Decimal("2.00"),
        per_call_budget_usd=Decimal("0.50"),
    )
    attempts = {"n": 0}

    def _flaky_cost(**_kwargs: Any) -> Decimal:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ValueError("transient usage parse failure")
        return Decimal("1.00")

    monkeypatch.setattr(cb, "_compute_call_cost_usd", _flaky_cost)

    with pytest.raises(ValueError, match="transient usage parse failure"):
        cb.meter_entry({"usage": {}}, call_key="retry-key-x")
    assert cb.lm_calls == 0
    assert cb.cumulative_spend_usd == Decimal("0")

    # Retry with the same call_key MUST meter the $1.00 cost and enforce the $0.50 per-call cap.
    with pytest.raises(DailyBudgetExceededError, match="per-call spend cap"):
        cb.meter_entry({"usage": {}}, call_key="retry-key-x")
    assert cb.lm_calls == 1
    assert cb.cumulative_spend_usd == Decimal("1.00")


# ---------------------------------------------------------------------------
# 8. Genuine `python -O` subprocess parity proof
# ---------------------------------------------------------------------------


def test_w42_tiers_review_policy_all_guards_hold_under_python_dash_o() -> None:
    probe_code = """
from decimal import Decimal, localcontext
if __debug__:
    raise SystemExit("Expected python -O (__debug__ must be False)")

from evals import dspy_self_reflect as dsr
from evals import tier0_inspect_eval as inspect_eval
from evals import tiers_review_policy as trp
from evals.decimal_meter import DailyBudgetExceededError

omni_env = {
    "BANKED_API_TRANSPORT": "omniroute-direct",
    "OMNIROUTE_EMERGENCY_FALLBACK": "false",
    "OMNIROUTE_BASE_URL": "http://127.0.0.1:20128/v1",
}

def must_raise(exc_type, fn):
    try:
        fn()
    except exc_type:
        return
    raise SystemExit(f"Guard failed to raise {exc_type.__name__} under python -O")

# Positive admissions
plan_g = trp.resolve_tier_s_review_plan(
    "google", channel="consumer_cli", consumer_fable_weekly_usage_pct=Decimal("20")
)
if (
    plan_g.primary.wire_model != "openai/gpt-6.3-astra"
    or plan_g.secondary.wire_model != "anthropic/claude-fable-5-2"
):
    raise SystemExit("Unexpected google plan")

plan_spill = trp.resolve_tier_s_review_plan(
    "google", channel="consumer_cli", consumer_fable_weekly_usage_pct=Decimal("50")
)
if (
    plan_spill.secondary.wire_model != "anthropic/claude-opus-5-5"
    or not plan_spill.fable_spilled_to_opus
):
    raise SystemExit("Consumer 50% Fable spill failed under python -O")

plan_2fam = trp.resolve_tier_s_review_plan(
    ["gemini/gemini-4-neon", "anthropic/claude-opus-5-5"],
    channel="consumer_cli",
    consumer_fable_weekly_usage_pct=Decimal("10"),
)
if plan_2fam.primary.wire_model != "openai/gpt-6.3-astra" or plan_2fam.secondary is not None:
    raise SystemExit("2-family disjoint selection failed under python -O")

lm_c = dsr.build_omniroute_dspy_lm(model="gemini/gemini-4-carbon", env=omni_env)
if lm_c.kwargs["max_tokens"] != 8192:
    raise SystemExit("Carbon default 8192 failed under python -O")

cfg_f = inspect_eval.build_omniroute_live_api_solver(
    provider="anthropic",
    model="anthropic/claude-fable-5-2",
    allow_paid_api_fable=True,
    daily_budget_usd=Decimal("2.00"),
    per_call_budget_usd=Decimal("0.50"),
    env=omni_env,
)
if cfg_f["fable_permitted"] is not True or cfg_f["max_tokens"] != 8192:
    raise SystemExit("Inspect paid-API Fable opt-in failed under python -O")

cfg_fh = inspect_eval.build_omniroute_live_api_solver(
    provider="anthropic",
    model="anthropic/claude-fable-5-2-high",
    allow_paid_api_fable=True,
    daily_budget_usd=Decimal("2.00"),
    per_call_budget_usd=Decimal("1.00"),
    env=omni_env,
)
if cfg_fh["fable_permitted"] is not True or cfg_fh["max_tokens"] != 16384:
    raise SystemExit("Inspect paid-API Fable-high opt-in failed under python -O")

# Negative fail-closed guards under python -O
must_raise(
    ValueError,
    lambda: dsr.build_omniroute_dspy_lm(
        model="anthropic/claude-fable-5-2",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("2.00"),
        max_tokens=4096,
        env=omni_env,
    ),
)
must_raise(
    ValueError,
    lambda: inspect_eval.build_omniroute_live_api_solver(
        provider="anthropic",
        model="anthropic/claude-fable-5-2-high",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("2.00"),
        per_call_budget_usd=Decimal("1.00"),
        max_tokens=8192,
        env=omni_env,
    ),
)
must_raise(
    trp.NoDisjointReviewerFamilyError,
    lambda: trp.resolve_tier_s_review_plan(["google", "openai", "anthropic"]),
)
must_raise(
    PermissionError,
    lambda: trp.assert_opposite_family_reviewer(author="google", reviewer="gemini/gemini-4-carbon"),
)
must_raise(
    PermissionError,
    lambda: dsr.build_omniroute_dspy_lm(model="anthropic/claude-fable-5-2", env=omni_env),
)
must_raise(
    PermissionError,
    lambda: dsr.build_direct_dspy_lm(
        model="anthropic/claude-fable-5-2",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("2.00"),
        env={},
    ),
)
must_raise(
    PermissionError,
    lambda: dsr.build_omniroute_dspy_lm(
        model="anthropic/claude-fable-5-2",
        allow_paid_api_fable=True,
        credits_only_fail_closed=False,
        daily_budget_usd=Decimal("2.00"),
        env=omni_env,
    ),
)
must_raise(
    DailyBudgetExceededError,
    lambda: inspect_eval.build_omniroute_live_api_solver(
        provider="anthropic",
        model="anthropic/claude-fable-5-2",
        allow_paid_api_fable=True,
        env=omni_env,
    ),
)
must_raise(
    DailyBudgetExceededError,
    lambda: trp.validate_paid_api_fable_opt_in(
        allow_paid_api_fable=True,
        transport_mode="omniroute-direct",
        daily_budget_usd=Decimal("2.00"),
        per_call_budget_usd=Decimal("0.50"),
        max_output_tokens=16384,
    ),
)
must_raise(
    ValueError,
    lambda: dsr.build_omniroute_dspy_lm(
        model="gemini/gemini-4-carbon", max_tokens=4096, tier_s_review=True, env=omni_env
    ),
)
must_raise(
    ValueError,
    lambda: inspect_eval.build_omniroute_live_api_solver(
        provider="google",
        model="gemini/gemini-4-carbon",
        max_tokens=8191,
        tier_s_review=True,
        env=omni_env,
    ),
)

# Verify Astra P1-1 low-precision Decimal context immunity under python -O
from decimal import localcontext
with localcontext() as ctx:
    ctx.prec = 2
    dec_p1 = trp.evaluate_consumer_fable_cap(
        consumer_fable_weekly_usage_pct=Decimal("49"),
        projected_fable_call_pct=Decimal("1.4"),
    )
    if dec_p1.fable_permitted or not dec_p1.spilled_to_opus:
        raise SystemExit("P1-1 Decimal precision bypass reproduced under python -O")
    must_raise(
        DailyBudgetExceededError,
        lambda: trp.validate_paid_api_fable_opt_in(
            allow_paid_api_fable=True,
            transport_mode="omniroute-direct",
            daily_budget_usd=Decimal("2.50"),
            per_call_budget_usd=Decimal("0.50"),
            max_output_tokens=12600,
        ),
    )

print("W42_PYTHON_DASH_O_OK")
"""
    clean_env = {"PATH": "", "PYTHONPATH": str(REPO_ROOT / "src") + ":" + str(REPO_ROOT)}
    proc = subprocess.run(
        [sys.executable, "-O", "-c", probe_code],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "W42_PYTHON_DASH_O_OK" in proc.stdout


def _w42_active_fable_model(wire_model: str, base_url: str) -> Any:
    import contextlib

    from inspect_ai._util.registry import RegistryInfo, registry_tag
    from inspect_ai.log._transcript import Transcript, _transcript, init_transcript
    from inspect_ai.model import GenerateConfig, Model, ModelAPI, ModelOutput
    from inspect_ai.model._model import active_model_context_var

    class _W42FableStubAPI(ModelAPI):
        __module__ = "inspect_ai.model._providers.openai_compatible"

        def __init__(self, model_name: str, *, base_url: str) -> None:
            super().__init__(model_name=model_name, base_url=base_url)

        async def generate(
            self, input: Any, tools: Any, tool_choice: Any, config: GenerateConfig
        ) -> ModelOutput:
            return ModelOutput.from_content(model=self.model_name, content="Review: OK")

    @contextlib.contextmanager
    def _ctx() -> Any:
        prev_tx = _transcript.get()
        init_transcript(Transcript())
        api_model_name = wire_model.removeprefix("openai-api/")
        if not api_model_name.startswith("omniroute/"):
            api_model_name = f"omniroute/{api_model_name}"
        stub = _W42FableStubAPI(model_name=api_model_name, base_url=base_url)
        registry_tag(
            lambda: None,
            stub,
            RegistryInfo(type="modelapi", name="inspect_ai/openai-api"),
        )
        orig_verify = inspect_eval._verify_trusted_provider_class
        mdl = Model(api=stub, config=GenerateConfig())
        tok = active_model_context_var.set(mdl)

        def _allow_w42_stub(api_obj: Any, *, expected_prefix: str) -> str | None:
            if isinstance(api_obj, _W42FableStubAPI):
                return None
            return orig_verify(api_obj, expected_prefix=expected_prefix)

        try:
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(inspect_eval, "_verify_trusted_provider_class", _allow_w42_stub)
                yield
        finally:
            active_model_context_var.reset(tok)
            if prev_tx is not None:
                init_transcript(prev_tx)
            else:
                _transcript.set(None)

    return _ctx()


async def _w42_dispatch_fable_gen(sink: list[dict[str, Any]], state: Any, **gen_kw: Any) -> Any:
    from inspect_ai._eval.task.generate import task_generate
    from inspect_ai.model import GenerateConfig
    from inspect_ai.model._model import active_model

    sink.append(dict(gen_kw))
    act = active_model()
    assert act is not None
    kw_copy = dict(gen_kw)
    tc = kw_copy.pop("tool_calls", "none")
    cache_v = kw_copy.pop("cache", False)
    return await task_generate(
        act, state, tool_calls=tc, cache=cache_v, config=GenerateConfig(**kw_copy)
    )


def test_w4_sentinel_paid_fable_cumulative_runtime_budget_guard_inspect_and_dspy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Paid-API Fable Inspect solver & DSPy LM enforce cumulative daily cap across calls."""
    import asyncio

    import dspy
    from inspect_ai.model import ModelName
    from inspect_ai.solver import TaskState

    # 1. Inspect AI paid-Fable solver (isolated ledger): 1st call ($0.32768 <= $0.50) dispatches;
    # 2nd call ($0.80536 > $0.50) raises DailyBudgetExceededError BEFORE invoking generate_fn.
    inspect_ledger = trp.PaidApiFableDailyLedger()
    cfg = inspect_eval.build_tier_s_review_inspect_solver(
        "google",
        reviewer_slot="secondary",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("0.50"),
        per_call_budget_usd=Decimal("0.50"),
        prior_daily_spend_usd=Decimal("0.15"),
        budget_ledger=inspect_ledger,
        env=_OMNI_ENV,
    )
    assert cfg["fable_permitted"] is True
    guard = cfg["fable_budget_guard"]
    assert isinstance(guard, trp.PaidApiFableRuntimeBudgetGuard)
    assert guard.cumulative_spend_usd == Decimal("0.15")

    inspect_dispatches: list[dict[str, Any]] = []

    async def _fake_generate(state: Any, **gen_kw: Any) -> Any:
        return await _w42_dispatch_fable_gen(inspect_dispatches, state, **gen_kw)

    gen_solver = cfg["solver"][-1]
    fake_state = TaskState(
        model=ModelName(cfg["model"]),
        sample_id="w42-fable-budget",
        epoch=1,
        input=[],
        messages=[],
    )
    with _w42_active_fable_model(cfg["wire_model"], cfg["model_base_url"]):
        asyncio.run(gen_solver(fake_state, _fake_generate))
        assert len(inspect_dispatches) == 1
        assert inspect_dispatches[0]["tool_calls"] == "none"
        assert guard.calls_dispatched == 1
        assert guard.cumulative_spend_usd == Decimal("0.47768")

        fake_state_2 = TaskState(
            model=ModelName(cfg["model"]),
            sample_id="w42-fable-budget-2",
            epoch=1,
            input=[],
            messages=[],
        )
        with pytest.raises(DailyBudgetExceededError, match="cumulative daily spend"):
            asyncio.run(gen_solver(fake_state_2, _fake_generate))
    assert len(inspect_dispatches) == 1
    assert guard.calls_dispatched == 1

    # 2. DSPy paid-Fable LM (isolated ledger): sync __call__, async acall, and .copy() all share
    # the cumulative budget guard and fail closed BEFORE dispatching to dspy.LM.__call__/acall.
    dspy_sync_calls: list[tuple[Any, dict[str, Any]]] = []
    dspy_async_calls: list[tuple[Any, dict[str, Any]]] = []

    def _fake_lm_call(self: dspy.LM, *args: Any, **kwargs: Any) -> list[str]:
        dspy_sync_calls.append((args, kwargs))
        return ["ok"]

    async def _fake_lm_acall(self: dspy.LM, *args: Any, **kwargs: Any) -> list[str]:
        dspy_async_calls.append((args, kwargs))
        return ["ok"]

    monkeypatch.setattr(dspy.LM, "__call__", _fake_lm_call)
    monkeypatch.setattr(dspy.LM, "acall", _fake_lm_acall)

    dspy_ledger = trp.PaidApiFableDailyLedger()
    lm = dsr.build_tier_s_review_dspy_lm(
        "google",
        reviewer_slot="secondary",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("0.50"),
        per_call_budget_usd=Decimal("0.50"),
        budget_ledger=dspy_ledger,
        env=_OMNI_ENV,
    )
    assert isinstance(lm, dspy.LM)
    assert isinstance(lm, dsr._BudgetGuardedFableLM)
    assert lm("call-1") == ["ok"]
    assert len(dspy_sync_calls) == 1
    assert lm.fable_budget_guard.calls_dispatched == 1

    with pytest.raises(DailyBudgetExceededError, match="cumulative daily spend"):
        lm("call-2-must-block")
    assert len(dspy_sync_calls) == 1

    with pytest.raises(DailyBudgetExceededError, match="cumulative daily spend"):
        asyncio.run(lm.acall("call-3-async-must-block"))
    assert len(dspy_async_calls) == 0

    copied = lm.copy(rollout_id=1)
    with pytest.raises(DailyBudgetExceededError, match="cumulative daily spend"):
        copied("call-4-copied-must-block")
    assert len(dspy_sync_calls) == 1

    with pytest.raises(PermissionError, match="fable_budget_guard"):
        lm.copy(fable_budget_guard=None)


def test_w4_sentinel_adversarial_6_counterexamples_dspy_inspect_ledger_cache_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close all 6 Astra red-team counterexamples (#131): Request/kwargs, __class__, tool loop,
    shared default ledger across independent builders, cache_write_ttl, and OmniRoute wire effort.
    """
    import asyncio
    import importlib.util
    from types import SimpleNamespace

    import dspy
    from dspy._vendor.lm15.types import Config as Lm15Config
    from dspy._vendor.lm15.types import Message as Lm15Message
    from dspy._vendor.lm15.types import Request as Lm15Request
    from dspy._vendor.lm15.types import TextPart as Lm15TextPart
    from inspect_ai.model import GenerateConfig

    sync_calls: list[Any] = []
    async_calls: list[Any] = []

    def _fake_lm_call(self: dspy.LM, *args: Any, **kwargs: Any) -> list[str]:
        sync_calls.append((args, kwargs))
        return ["ok"]

    async def _fake_lm_acall(self: dspy.LM, *args: Any, **kwargs: Any) -> list[str]:
        async_calls.append((args, kwargs))
        return ["ok"]

    monkeypatch.setattr(dspy.LM, "__call__", _fake_lm_call)
    monkeypatch.setattr(dspy.LM, "acall", _fake_lm_acall)

    # Counterexample 1: DSPy max_completion_tokens=16384, typed Request(max_tokens=16384 / None),
    # max_tokens=None, n=2, and giant prompt all fail closed BEFORE dispatch.
    ce1_ledger = trp.PaidApiFableDailyLedger()
    lm_ce1 = dsr.build_tier_s_review_dspy_lm(
        "google",
        reviewer_slot="secondary",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("0.50"),
        per_call_budget_usd=Decimal("0.50"),
        budget_ledger=ce1_ledger,
        env=_OMNI_ENV,
    )
    assert isinstance(lm_ce1, dsr._BudgetGuardedFableLM)

    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        lm_ce1("hi", max_completion_tokens=16384)
    with pytest.raises(ValueError, match="max_tokens=None"):
        lm_ce1("hi", max_tokens=None)
    with pytest.raises(ValueError, match="max_completion_tokens=None"):
        lm_ce1("hi", max_completion_tokens=None)
    with pytest.raises(PermissionError, match="multi-choice"):
        lm_ce1("hi", n=2)
    with pytest.raises(PermissionError, match="multi-choice"):
        lm_ce1("hi", num_generations=2)
    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        lm_ce1("x" * 150_000)

    req_16k = Lm15Request(
        model=lm_ce1.model,
        messages=(Lm15Message(role="user", parts=(Lm15TextPart(text="hi"),)),),
        config=Lm15Config(max_tokens=16384),
    )
    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        asyncio.run(lm_ce1.acall(req_16k))
    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        lm_ce1(None, request=req_16k)

    req_none = Lm15Request(
        model=lm_ce1.model,
        messages=(Lm15Message(role="user", parts=(Lm15TextPart(text="hi"),)),),
        config=Lm15Config(max_tokens=None),
    )
    with pytest.raises(ValueError, match="Request.config.max_tokens"):
        asyncio.run(lm_ce1.acall(req_none))
    assert len(sync_calls) == 0 and len(async_calls) == 0

    # Counterexample 2: lm.copy(__class__=dspy.LM) / __dict__ / kwargs / model / n=2 rejected.
    with pytest.raises(PermissionError, match="__class__"):
        lm_ce1.copy(__class__=dspy.LM)
    with pytest.raises(PermissionError, match="__dict__"):
        lm_ce1.copy(__dict__={})
    with pytest.raises(PermissionError, match="kwargs"):
        lm_ce1.copy(kwargs={"n": 4})
    with pytest.raises(PermissionError, match="model"):
        lm_ce1.copy(model="openai/gpt-6.3-astra")
    with pytest.raises(ValueError, match="max_tokens=None"):
        lm_ce1.copy(max_tokens=None)
    with pytest.raises(PermissionError, match="multi-choice"):
        lm_ce1.copy(n=2)
    with pytest.raises(PermissionError, match="extra_body"):
        lm_ce1.copy(extra_body={"n": True})

    # Counterexample 3: Inspect tool-loop multi-call bypass blocked — inner solver calling
    # generate() twice reserves on EVERY dispatch (2nd call fails closed BEFORE dispatch), and
    # tool_calls='loop' / bool num_choices / below-floor extra_body max_tokens are rejected.
    ce3_receipt = trp.validate_paid_api_fable_opt_in(
        allow_paid_api_fable=True,
        transport_mode="omniroute-direct",
        daily_budget_usd=Decimal("0.50"),
        per_call_budget_usd=Decimal("0.50"),
        max_output_tokens=8192,
    )
    ce3_guard = trp.PaidApiFableRuntimeBudgetGuard(
        ce3_receipt, budget_ledger=trp.PaidApiFableDailyLedger()
    )
    ce3_dispatches: list[dict[str, Any]] = []

    async def _fake_inspect_gen(state: Any, **kw: Any) -> Any:
        ce3_dispatches.append(kw)
        return state

    async def _two_call_inner(state: Any, generate: Any) -> Any:
        state = await generate(state, tool_calls="none", max_tokens=8192)
        return await generate(state, tool_calls="none", max_tokens=8192)

    fake_state: Any = SimpleNamespace(messages=[])
    fake_gen_cb: Any = _fake_inspect_gen
    guarded_two: Any = inspect_eval._guarded_paid_fable_generate(ce3_guard, _two_call_inner)
    with pytest.raises(DailyBudgetExceededError, match="cumulative daily spend"):
        asyncio.run(guarded_two(fake_state, fake_gen_cb))
    assert len(ce3_dispatches) == 1

    async def _loop_inner(state: Any, generate: Any) -> Any:
        return await generate(state, tool_calls="loop", max_tokens=8192)

    guarded_loop: Any = inspect_eval._guarded_paid_fable_generate(
        trp.PaidApiFableRuntimeBudgetGuard(
            ce3_receipt, budget_ledger=trp.PaidApiFableDailyLedger()
        ),
        _loop_inner,
    )
    with pytest.raises(PermissionError, match="tool_calls='loop'"):
        asyncio.run(guarded_loop(fake_state, fake_gen_cb))

    async def _bool_choice_inner(state: Any, generate: Any) -> Any:
        return await generate(state, tool_calls="none", num_choices=True, max_tokens=8192)

    guarded_bool: Any = inspect_eval._guarded_paid_fable_generate(
        trp.PaidApiFableRuntimeBudgetGuard(
            ce3_receipt, budget_ledger=trp.PaidApiFableDailyLedger()
        ),
        _bool_choice_inner,
    )
    with pytest.raises(PermissionError, match="num_choices=True"):
        asyncio.run(guarded_bool(fake_state, fake_gen_cb))

    async def _below_floor_extra_inner(state: Any, generate: Any) -> Any:
        return await generate(state, tool_calls="none", extra_body={"max_tokens": 100})

    guarded_floor: Any = inspect_eval._guarded_paid_fable_generate(
        trp.PaidApiFableRuntimeBudgetGuard(
            ce3_receipt, budget_ledger=trp.PaidApiFableDailyLedger()
        ),
        _below_floor_extra_inner,
    )
    with pytest.raises(PermissionError, match="extra_body key 'max_tokens' is forbidden"):
        asyncio.run(guarded_floor(fake_state, fake_gen_cb))
    assert len(ce3_dispatches) == 1

    # Counterexample 4: Two independent builders (no custom ledger passed) share the default
    # process-wide daily ledger fail-closed (prior=$0.15, cap=$0.50 -> 2nd builder blocks!).
    trp.reset_default_paid_api_fable_daily_ledger()
    try:
        ind_inspect = inspect_eval.build_tier_s_review_inspect_solver(
            "google",
            reviewer_slot="secondary",
            allow_paid_api_fable=True,
            daily_budget_usd=Decimal("0.50"),
            per_call_budget_usd=Decimal("0.50"),
            prior_daily_spend_usd=Decimal("0.15"),
            env=_OMNI_ENV,
        )
        ind_dspy = dsr.build_tier_s_review_dspy_lm(
            "google",
            reviewer_slot="secondary",
            allow_paid_api_fable=True,
            daily_budget_usd=Decimal("0.50"),
            per_call_budget_usd=Decimal("0.50"),
            prior_daily_spend_usd=Decimal("0.15"),
            env=_OMNI_ENV,
        )
        ind_dispatches: list[Any] = []

        from inspect_ai.model import ModelName
        from inspect_ai.solver import TaskState

        async def _fake_ind_gen(st: Any, **kw: Any) -> Any:
            return await _w42_dispatch_fable_gen(ind_dispatches, st, **kw)

        ind_state = TaskState(
            model=ModelName(ind_inspect["model"]),
            sample_id="w42-fable-ind",
            epoch=1,
            input=[],
            messages=[],
        )
        with _w42_active_fable_model(ind_inspect["wire_model"], ind_inspect["model_base_url"]):
            asyncio.run(ind_inspect["solver"][-1](ind_state, _fake_ind_gen))
        assert len(ind_dispatches) == 1

        # Independent DSPy builder sees the $0.47768 already spent in the shared default ledger!
        with pytest.raises(DailyBudgetExceededError, match="cumulative daily spend"):
            ind_dspy("must-block-across-builders")
        assert len(sync_calls) == 0
    finally:
        trp.reset_default_paid_api_fable_daily_ledger()

    # Counterexample 5: cache_write_ttl="1h" & input-token floor preserved from receipt to runtime!
    # 10k input w/ 1h TTL (2x $8/1M = $0.16) + 8192 output ($0.32768) = $0.48768 -> 2 calls > $0.85!
    ttl_receipt = trp.validate_paid_api_fable_opt_in(
        allow_paid_api_fable=True,
        transport_mode="omniroute-direct",
        daily_budget_usd=Decimal("0.85"),
        per_call_budget_usd=Decimal("0.60"),
        max_output_tokens=8192,
        estimated_input_tokens=10_000,
        cache_write_ttl="1h",
    )
    assert ttl_receipt.cache_write_ttl == "1h"
    assert ttl_receipt.projected_call_usd == Decimal("0.48768")
    ttl_guard = trp.PaidApiFableRuntimeBudgetGuard(
        ttl_receipt, budget_ledger=trp.PaidApiFableDailyLedger()
    )
    # Even if caller passes estimated_input_tokens=0 at runtime, floor keeps 8000 + 1h TTL!
    charged_1 = ttl_guard.reserve_call(estimated_input_tokens=0)
    assert charged_1 == Decimal("0.48768")
    with pytest.raises(DailyBudgetExceededError, match="cumulative daily spend"):
        ttl_guard.reserve_call(estimated_input_tokens=0)

    # Counterexample 6: Inspect OmniRoute Fable wire effort emits reasoning_effort AND extra_body
    # so inspect_ai's openai_completion_params transmits distinct wire params for high vs max.
    f_high = inspect_eval.build_tier_s_review_inspect_solver(
        "google",
        reviewer_slot="secondary",
        allow_paid_api_fable=True,
        fable_effort="high",
        daily_budget_usd=Decimal("2.50"),
        per_call_budget_usd=Decimal("1.00"),
        budget_ledger=trp.PaidApiFableDailyLedger(),
        env=_OMNI_ENV,
    )
    f_max = inspect_eval.build_tier_s_review_inspect_solver(
        "google",
        reviewer_slot="secondary",
        allow_paid_api_fable=True,
        fable_effort="max",
        daily_budget_usd=Decimal("2.50"),
        per_call_budget_usd=Decimal("1.00"),
        budget_ledger=trp.PaidApiFableDailyLedger(),
        env=_OMNI_ENV,
    )
    kw_fh = inspect_eval.resolve_inspect_eval_kwargs(f_high)
    kw_fm = inspect_eval.resolve_inspect_eval_kwargs(f_max)
    assert kw_fh["reasoning_effort"] == "high"
    assert kw_fm["reasoning_effort"] == "max"
    assert kw_fh["extra_body"] == {"effort": "high"}
    assert kw_fm["extra_body"] == {"effort": "max"}

    gc_high = GenerateConfig(
        max_tokens=f_high["max_tokens"],
        reasoning_effort=kw_fh["reasoning_effort"],
        effort=kw_fh["effort"],
        extra_body=kw_fh["extra_body"],
    )
    gc_max = GenerateConfig(
        max_tokens=f_max["max_tokens"],
        reasoning_effort=kw_fm["reasoning_effort"],
        effort=kw_fm["effort"],
        extra_body=kw_fm["extra_body"],
    )
    assert gc_high.reasoning_effort == "high" and gc_high.extra_body == {"effort": "high"}
    assert gc_max.reasoning_effort == "max" and gc_max.extra_body == {"effort": "max"}
    if importlib.util.find_spec("openai") is not None:
        from inspect_ai.model._openai import openai_completion_params

        p_high = openai_completion_params(model=f_high["wire_model"], config=gc_high, tools=False)
        p_max = openai_completion_params(model=f_max["wire_model"], config=gc_max, tools=False)
        assert p_high["reasoning_effort"] == "high"
        assert p_max["reasoning_effort"] == "max"
        assert p_high["extra_body"] == {"effort": "high"}
        assert p_max["extra_body"] == {"effort": "max"}
        assert p_high != p_max


def test_w4_sentinel_residual_3_counterexamples_extrabody_smuggling_and_whole_object_estimator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close all 3 Astra #134 residual P1 bypasses: Inspect extra_body model/messages smuggling,
    Inspect state.tools input estimation, and DSPy whole-object FunctionTool/Request estimation.
    """
    import asyncio
    from types import SimpleNamespace

    import dspy
    from dspy._vendor.lm15.types import CacheConfig as Lm15CacheConfig
    from dspy._vendor.lm15.types import Config as Lm15Config
    from dspy._vendor.lm15.types import FunctionTool as Lm15FunctionTool
    from dspy._vendor.lm15.types import Message as Lm15Message
    from dspy._vendor.lm15.types import Request as Lm15Request
    from dspy._vendor.lm15.types import TextPart as Lm15TextPart

    sync_calls: list[Any] = []
    async_calls: list[Any] = []

    def _fake_lm_call(self: dspy.LM, *args: Any, **kwargs: Any) -> list[str]:
        sync_calls.append((args, kwargs))
        return ["ok"]

    async def _fake_lm_acall(self: dspy.LM, *args: Any, **kwargs: Any) -> list[str]:
        async_calls.append((args, kwargs))
        return ["ok"]

    monkeypatch.setattr(dspy.LM, "__call__", _fake_lm_call)
    monkeypatch.setattr(dspy.LM, "acall", _fake_lm_acall)

    # 1. Inspect non-Fable Gemini solver MUST reject extra_body model/max_tokens smuggling!
    with pytest.raises(PermissionError, match="extra_body key 'model' is forbidden"):
        inspect_eval.build_optional_live_api_solver(
            allow_live_api=True,
            provider="google",
            model="gemini/gemini-4-hydrogen",
            transport="omniroute-direct",
            allow_paid_api_fable=False,
            extra_body={"model": "anthropic/claude-fable-5-2", "max_tokens": 16384},
            env=_OMNI_ENV,
        )
    # Valid allowlisted extra_body={'effort': 'high'} still passes cleanly.
    ok_eb = inspect_eval.build_optional_live_api_solver(
        allow_live_api=True,
        provider="google",
        model="gemini/gemini-4-hydrogen",
        transport="omniroute-direct",
        allow_paid_api_fable=False,
        extra_body={"effort": "high"},
        env=_OMNI_ENV,
    )
    assert ok_eb["extra_body"] == {"effort": "high"}
    assert inspect_eval.resolve_inspect_eval_kwargs(ok_eb)["extra_body"] == {"effort": "high"}

    # Mutating returned config dict before resolve_inspect_eval_kwargs ALSO fails closed!
    ok_eb["extra_body"] = {"model": "anthropic/claude-fable-5-2"}
    with pytest.raises(PermissionError, match="extra_body key 'model' is forbidden"):
        inspect_eval.resolve_inspect_eval_kwargs(ok_eb)

    # 2. Inspect paid-Fable solver MUST reject extra_body['messages'] input smuggling AND
    # account for state.tools / state.input recursively in the token estimator!
    r2_receipt = trp.validate_paid_api_fable_opt_in(
        allow_paid_api_fable=True,
        transport_mode="omniroute-direct",
        daily_budget_usd=Decimal("0.50"),
        per_call_budget_usd=Decimal("0.50"),
        max_output_tokens=8192,
    )
    r2_dispatches: list[Any] = []

    async def _fake_gen(state: Any, **kw: Any) -> Any:
        r2_dispatches.append(kw)
        return state

    async def _smuggle_messages_inner(state: Any, generate: Any) -> Any:
        return await generate(
            state,
            tool_calls="none",
            extra_body={"messages": [{"role": "user", "content": "x" * 153_999}]},
        )

    g_msg: Any = inspect_eval._guarded_paid_fable_generate(
        trp.PaidApiFableRuntimeBudgetGuard(r2_receipt, budget_ledger=trp.PaidApiFableDailyLedger()),
        _smuggle_messages_inner,
    )
    fake_gen_cb: Any = _fake_gen
    empty_state: Any = SimpleNamespace(messages=[], tools=[], input="")
    with pytest.raises(PermissionError, match="extra_body key 'messages' is forbidden"):
        asyncio.run(g_msg(empty_state, fake_gen_cb))

    async def _plain_inner(state: Any, generate: Any) -> Any:
        return await generate(state, tool_calls="none", max_tokens=8192)

    g_tools: Any = inspect_eval._guarded_paid_fable_generate(
        trp.PaidApiFableRuntimeBudgetGuard(r2_receipt, budget_ledger=trp.PaidApiFableDailyLedger()),
        _plain_inner,
    )
    big_tool_state: Any = SimpleNamespace(
        messages=[],
        tools=[SimpleNamespace(name="huge", description="x" * 153_999, parameters={"a": "b"})],
        input="",
    )
    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        asyncio.run(g_tools(big_tool_state, fake_gen_cb))
    assert len(r2_dispatches) == 0

    # 3. DSPy async typed Request with 153,999-char FunctionTool.description (plus schema,
    # response_format, extensions, cache escalation, and smuggling keys) MUST fail closed!
    lm_r3 = dsr.build_tier_s_review_dspy_lm(
        "google",
        reviewer_slot="secondary",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("0.50"),
        per_call_budget_usd=Decimal("0.50"),
        budget_ledger=trp.PaidApiFableDailyLedger(),
        env=_OMNI_ENV,
    )
    req_big_tool = Lm15Request(
        model=lm_r3.model,
        messages=(Lm15Message(role="user", parts=(Lm15TextPart(text="hi"),)),),
        tools=(
            Lm15FunctionTool(
                name="smuggle_tool",
                description="x" * 153_999,
                parameters={"type": "object", "properties": {}},
            ),
        ),
        config=Lm15Config(max_tokens=8192),
    )
    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        asyncio.run(lm_r3.acall(req_big_tool))

    req_big_schema = Lm15Request(
        model=lm_r3.model,
        messages=(Lm15Message(role="user", parts=(Lm15TextPart(text="hi"),)),),
        config=Lm15Config(
            max_tokens=8192,
            response_format={
                "type": "json_schema",
                "schema": {"type": "object", "description": "y" * 153_999},
            },
        ),
    )
    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        asyncio.run(lm_r3.acall(req_big_schema))

    req_ext_smuggle = Lm15Request(
        model=lm_r3.model,
        messages=(Lm15Message(role="user", parts=(Lm15TextPart(text="hi"),)),),
        config=Lm15Config(
            max_tokens=8192,
            extensions={"openai": {"model": "anthropic/claude-fable-5-2"}},
        ),
    )
    with pytest.raises(PermissionError, match="smuggling key 'model'"):
        asyncio.run(lm_r3.acall(req_ext_smuggle))

    req_cache_escalate = Lm15Request(
        model=lm_r3.model,
        messages=(Lm15Message(role="user", parts=(Lm15TextPart(text="hi"),)),),
        config=Lm15Config(
            max_tokens=8192,
            cache=Lm15CacheConfig(mode="auto", retention="long"),
        ),
    )
    with pytest.raises(PermissionError, match="cache_write_ttl"):
        asyncio.run(lm_r3.acall(req_cache_escalate))

    shared_part = Lm15TextPart(text="z" * 2000)
    req_shared_dag = Lm15Request(
        model=lm_r3.model,
        messages=(Lm15Message(role="user", parts=(shared_part,) * 80),),
        config=Lm15Config(max_tokens=8192),
    )
    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        asyncio.run(lm_r3.acall(req_shared_dag))

    with pytest.raises(PermissionError, match="smuggling key 'messages'"):
        lm_r3("hi", extra_body={"messages": [{"role": "user", "content": "x" * 100}]})
    with pytest.raises(PermissionError, match="smuggling key 'model'"):
        lm_r3.copy(extra_body={"model": "anthropic/claude-fable-5-2"})
    assert len(sync_calls) == 0 and len(async_calls) == 0


def test_w4_sentinel_4_serialization_and_accounting_gaps_tooldef_pydantic_cache_scalars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close all 4 Astra #137 P1 counterexamples: real Inspect ToolDef/@tool callables,
    DSPy self.kwargs tools & Pydantic BaseModel class response_format, ordinary prompt_cache
    kwarg TTL escalation, and scalar-leaf node + char accounting (50,001 int enums).
    """
    import asyncio
    from types import SimpleNamespace

    import dspy
    from dspy._vendor.lm15.types import CacheConfig as Lm15CacheConfig
    from dspy._vendor.lm15.types import Config as Lm15Config
    from dspy._vendor.lm15.types import FunctionTool as Lm15FunctionTool
    from dspy._vendor.lm15.types import Message as Lm15Message
    from dspy._vendor.lm15.types import Request as Lm15Request
    from dspy._vendor.lm15.types import TextPart as Lm15TextPart
    from inspect_ai.tool import ToolDef, tool
    from pydantic import BaseModel, Field

    sync_calls: list[Any] = []
    async_calls: list[Any] = []

    def _fake_lm_call(self: dspy.LM, *args: Any, **kwargs: Any) -> list[str]:
        sync_calls.append((args, kwargs))
        return ["ok"]

    async def _fake_lm_acall(self: dspy.LM, *args: Any, **kwargs: Any) -> list[str]:
        async_calls.append((args, kwargs))
        return ["ok"]

    monkeypatch.setattr(dspy.LM, "__call__", _fake_lm_call)
    monkeypatch.setattr(dspy.LM, "acall", _fake_lm_acall)

    # 1. Real Inspect ToolDef, ToolDef.as_tool(), and @tool callables with 153,999-char
    # descriptions MUST be counted accurately and fail closed BEFORE dispatch!
    r1_receipt = trp.validate_paid_api_fable_opt_in(
        allow_paid_api_fable=True,
        transport_mode="omniroute-direct",
        daily_budget_usd=Decimal("0.50"),
        per_call_budget_usd=Decimal("0.50"),
        max_output_tokens=8192,
    )
    dispatches: list[Any] = []

    async def _fake_gen(state: Any, **kw: Any) -> Any:
        dispatches.append(kw)
        return state

    async def _plain_inner(state: Any, generate: Any) -> Any:
        return await generate(state, tool_calls="none", max_tokens=8192)

    big_td = ToolDef(lambda: "ok", name="big_td", description="x" * 153_999)
    big_as_tool = big_td.as_tool()

    @tool
    def big_at_tool() -> Any:
        async def execute() -> str:
            return "ok"

        execute.__doc__ = "y" * 153_999
        return execute

    fake_gen_cb: Any = _fake_gen
    for tool_item in (big_td, big_as_tool, big_at_tool()):
        g_td: Any = inspect_eval._guarded_paid_fable_generate(
            trp.PaidApiFableRuntimeBudgetGuard(
                r1_receipt, budget_ledger=trp.PaidApiFableDailyLedger()
            ),
            _plain_inner,
        )
        st: Any = SimpleNamespace(messages=[], tools=[tool_item], input="")
        with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
            asyncio.run(g_td(st, fake_gen_cb))
    assert len(dispatches) == 0

    # 2. DSPy lm.copy(tools=[large_tool]) (in self.kwargs) AND response_format=BigBaseModel
    # (a Pydantic BaseModel class, not instance) MUST both fail closed BEFORE dispatch!
    lm_s2 = dsr.build_tier_s_review_dspy_lm(
        "google",
        reviewer_slot="secondary",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("0.50"),
        per_call_budget_usd=Decimal("0.50"),
        budget_ledger=trp.PaidApiFableDailyLedger(),
        env=_OMNI_ENV,
    )
    big_fn_tool = Lm15FunctionTool(
        name="copied_big_tool",
        description="a" * 153_999,
        parameters={"type": "object", "properties": {}},
    )
    lm_with_tools = lm_s2.copy(tools=[big_fn_tool])
    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        lm_with_tools("hi")

    class _GiantSchemaModel(BaseModel):
        answer: str = Field(description="b" * 153_999)

    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        lm_s2("hi", response_format=_GiantSchemaModel)

    # 3. Ordinary prompt_cache=CacheConfig(mode="auto", retention="long") & provider-shaped
    # prompt_cache_retention / cache_control kwargs MUST fail closed when receipt TTL="none"!
    with pytest.raises(PermissionError, match="cache_write_ttl"):
        lm_s2("hi", prompt_cache=Lm15CacheConfig(mode="auto", retention="long"))
    with pytest.raises(PermissionError, match="cache_write_ttl"):
        lm_s2("hi", prompt_cache_retention="24h")
    with pytest.raises(PermissionError, match="cache_write_ttl"):
        lm_s2("hi", cache_control={"type": "ephemeral", "ttl": "1h"})
    with pytest.raises(PermissionError, match="cache_write_ttl"):
        lm_s2.copy(prompt_cache_retention="24h")

    # 4. Scalar leaves (50,001 integer enum values) MUST trigger fail-closed node limit
    # (and smaller 45,000 int enums serialize to >250k chars -> DailyBudgetExceededError)!
    req_50001_ints = Lm15Request(
        model=lm_s2.model,
        messages=(Lm15Message(role="user", parts=(Lm15TextPart(text="hi"),)),),
        tools=(
            Lm15FunctionTool(
                name="enum_bomb",
                description="ints",
                parameters={"type": "object", "enum": list(range(50_001))},
            ),
        ),
        config=Lm15Config(max_tokens=8192),
    )
    with pytest.raises(ValueError, match="fail-closed node limit"):
        asyncio.run(lm_s2.acall(req_50001_ints))

    req_40000_ints = Lm15Request(
        model=lm_s2.model,
        messages=(Lm15Message(role="user", parts=(Lm15TextPart(text="hi"),)),),
        tools=(
            Lm15FunctionTool(
                name="enum_large",
                description="ints",
                parameters={"type": "object", "enum": list(range(10_000, 50_000))},
            ),
        ),
        config=Lm15Config(max_tokens=8192),
    )
    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        asyncio.run(lm_s2.acall(req_40000_ints))

    # Inspect scalar leaf check (50,001 ints in state.input -> fail-closed node limit)
    g_ints: Any = inspect_eval._guarded_paid_fable_generate(
        trp.PaidApiFableRuntimeBudgetGuard(r1_receipt, budget_ledger=trp.PaidApiFableDailyLedger()),
        _plain_inner,
    )
    st_ints: Any = SimpleNamespace(messages=[], tools=[], input=list(range(50_001)))
    with pytest.raises(ValueError, match="fail-closed node limit"):
        asyncio.run(g_ints(st_ints, fake_gen_cb))

    assert len(sync_calls) == 0 and len(async_calls) == 0 and len(dispatches) == 0


def test_w4_sentinel_3_final_edge_cases_toctou_ttl_rank_and_json_string_framing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close all 3 Astra #140 P1 edge cases: Inspect ToolSource TOCTOU + fail-closed resolution,
    strict numeric cache TTL ranking (1h rejects 24h/long), and compact JSON string framing.
    """
    import asyncio
    from types import SimpleNamespace

    import dspy
    from dspy._vendor.lm15.types import CacheConfig as Lm15CacheConfig
    from dspy._vendor.lm15.types import Config as Lm15Config
    from dspy._vendor.lm15.types import FunctionTool as Lm15FunctionTool
    from dspy._vendor.lm15.types import Message as Lm15Message
    from dspy._vendor.lm15.types import Request as Lm15Request
    from dspy._vendor.lm15.types import TextPart as Lm15TextPart
    from inspect_ai.tool import ToolDef, ToolSource
    from inspect_ai.tool._tool_def import tool_defs
    from pydantic import BaseModel, Field

    sync_calls: list[Any] = []
    async_calls: list[Any] = []

    def _fake_lm_call(self: dspy.LM, *args: Any, **kwargs: Any) -> list[str]:
        sync_calls.append((args, kwargs))
        return ["ok"]

    async def _fake_lm_acall(self: dspy.LM, *args: Any, **kwargs: Any) -> list[str]:
        async_calls.append((args, kwargs))
        return ["ok"]

    monkeypatch.setattr(dspy.LM, "__call__", _fake_lm_call)
    monkeypatch.setattr(dspy.LM, "acall", _fake_lm_acall)

    # 1a. Dynamic Inspect ToolSource TOCTOU: pinned static ToolDef.as_tool() ensures
    # ToolSource.tools() is invoked ONCE (never re-invoked at dispatch)!
    class _DynamicToctouToolSource(ToolSource):
        def __init__(self) -> None:
            self.calls = 0

        async def tools(self) -> list[Any]:
            self.calls += 1
            desc = "short" if self.calls == 1 else "x" * 153_999
            return [ToolDef(lambda: "ok", name="dyn_tool", description=desc).as_tool()]

    r1_receipt = trp.validate_paid_api_fable_opt_in(
        allow_paid_api_fable=True,
        transport_mode="omniroute-direct",
        daily_budget_usd=Decimal("0.50"),
        per_call_budget_usd=Decimal("0.50"),
        max_output_tokens=8192,
    )
    dispatched_descs: list[str] = []

    async def _dispatch_inspect_tools(state: Any, **kw: Any) -> Any:
        # Simulate Inspect's downstream dispatch calling tool_defs(state.tools) again:
        tds = await tool_defs(state.tools)
        dispatched_descs.extend(td.description for td in tds)
        return state

    async def _plain_inner(state: Any, generate: Any) -> Any:
        return await generate(state, tool_calls="none", max_tokens=8192)

    dyn_src = _DynamicToctouToolSource()
    g_toctou: Any = inspect_eval._guarded_paid_fable_generate(
        trp.PaidApiFableRuntimeBudgetGuard(r1_receipt, budget_ledger=trp.PaidApiFableDailyLedger()),
        _plain_inner,
    )
    st_dyn: Any = SimpleNamespace(messages=[], tools=[dyn_src], input="")
    disp_cb: Any = _dispatch_inspect_tools
    asyncio.run(g_toctou(st_dyn, disp_cb))
    assert dyn_src.calls == 1
    assert dispatched_descs == ["short"]

    # 1b. Transient exception inside ToolSource.tools() MUST fail closed (never swallowed)!
    class _FailingToolSource(ToolSource):
        def __init__(self) -> None:
            self.calls = 0

        async def tools(self) -> list[Any]:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient tool source failure")
            return [ToolDef(lambda: "ok", name="late", description="x" * 153_999).as_tool()]

    fail_src = _FailingToolSource()
    g_fail: Any = inspect_eval._guarded_paid_fable_generate(
        trp.PaidApiFableRuntimeBudgetGuard(r1_receipt, budget_ledger=trp.PaidApiFableDailyLedger()),
        _plain_inner,
    )
    st_fail: Any = SimpleNamespace(messages=[], tools=[fail_src], input="")
    with pytest.raises(RuntimeError, match="transient tool source failure"):
        asyncio.run(g_fail(st_fail, disp_cb))
    assert fail_src.calls == 1

    # 2. Strict cache TTL rank ladder: 1h receipt (rank=60) MUST reject 24h & long (rank=1440)
    # and unknown TTL strings across kwargs, self.kwargs, extra_body, extensions, and copy()!
    receipt_1h = trp.validate_paid_api_fable_opt_in(
        allow_paid_api_fable=True,
        transport_mode="omniroute-direct",
        daily_budget_usd=Decimal("1.00"),
        per_call_budget_usd=Decimal("0.60"),
        max_output_tokens=8192,
        cache_write_ttl="1h",
    )
    guard_1h = trp.PaidApiFableRuntimeBudgetGuard(
        receipt_1h, budget_ledger=trp.PaidApiFableDailyLedger()
    )
    lm_1h = dsr._BudgetGuardedFableLM(
        f"openai/anthropic/{trp.CANONICAL_FABLE_MODEL}",
        api_base="http://127.0.0.1:20128/v1",
        api_key="test-key",
        max_tokens=8192,
        fable_budget_guard=guard_1h,
    )
    with pytest.raises(PermissionError, match="rank=1440m"):
        lm_1h("hi", prompt_cache_retention="24h")
    with pytest.raises(PermissionError, match="rank=1440m"):
        lm_1h("hi", prompt_cache=Lm15CacheConfig(mode="auto", retention="long"))
    with pytest.raises(PermissionError, match="rank=1440m"):
        lm_1h("hi", extra_body={"prompt_cache_retention": "24h"})
    with pytest.raises(PermissionError, match="rank=1440m"):
        lm_1h.copy(prompt_cache_retention="24h")
    with pytest.raises(PermissionError, match="Unknown cache TTL"):
        lm_1h("hi", prompt_cache_retention="7d")
    req_ext_24h = Lm15Request(
        model=lm_1h.model,
        messages=(Lm15Message(role="user", parts=(Lm15TextPart(text="hi"),)),),
        config=Lm15Config(max_tokens=8192, extensions={"prompt_cache_retention": "24h"}),
    )
    with pytest.raises(PermissionError, match="rank=1440m"):
        asyncio.run(lm_1h.acall(req_ext_24h))

    # 3. Compact JSON string framing: 8,600 5-digit strings ("00000".."08599") serialize to
    # >= 68,801 compact JSON chars ($0.511152 > $0.50 cap) — MUST fail closed on BOTH
    # DSPy FunctionTool enum, DSPy Pydantic BaseModel class schema, and Inspect state.tools!
    enum_8600 = [f"{i:05d}" for i in range(8_600)]
    lm_f3 = dsr.build_tier_s_review_dspy_lm(
        "google",
        reviewer_slot="secondary",
        allow_paid_api_fable=True,
        daily_budget_usd=Decimal("0.50"),
        per_call_budget_usd=Decimal("0.50"),
        budget_ledger=trp.PaidApiFableDailyLedger(),
        env=_OMNI_ENV,
    )
    req_enum_8600 = Lm15Request(
        model=lm_f3.model,
        messages=(Lm15Message(role="user", parts=(Lm15TextPart(text="hi"),)),),
        tools=(
            Lm15FunctionTool(
                name="enum_str_8600",
                description="s",
                parameters={"type": "string", "enum": enum_8600},
            ),
        ),
        config=Lm15Config(max_tokens=8192),
    )
    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        asyncio.run(lm_f3.acall(req_enum_8600))

    enum_schema_extra: Any = {"enum": enum_8600}

    class _Enum8600Model(BaseModel):
        code: str = Field(json_schema_extra=enum_schema_extra)

    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        lm_f3("hi", response_format=_Enum8600Model)

    g_enum: Any = inspect_eval._guarded_paid_fable_generate(
        trp.PaidApiFableRuntimeBudgetGuard(r1_receipt, budget_ledger=trp.PaidApiFableDailyLedger()),
        _plain_inner,
    )
    st_enum: Any = SimpleNamespace(
        messages=[], tools=[SimpleNamespace(name="e", parameters={"enum": enum_8600})], input=""
    )
    with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
        asyncio.run(g_enum(st_enum, disp_cb))

    # 4. Callable implementing ToolSource: ToolDef(..., tool=_pinned_tool).as_tool() strips
    # ToolSource inheritance so Inspect's prepare_tools/tool_defs NEVER invokes .tools() twice!
    class _CallableToctouToolSource(ToolSource):
        def __init__(self) -> None:
            self.calls = 0

        async def __call__(self, x: str = "a") -> str:
            """Callable tool source.

            Args:
                x: arg x
            """
            return x

        async def tools(self) -> list[Any]:
            self.calls += 1
            desc = "short" if self.calls == 1 else "x" * 153_999
            return [
                ToolDef(self, name="cts", description=desc, parameters={"x": "arg x"}).as_tool()
            ]

    cts = _CallableToctouToolSource()
    cts_descs: list[str] = []

    async def _dispatch_cts(state: Any, **kw: Any) -> Any:
        assert all(not isinstance(t, ToolSource) and not hasattr(t, "tools") for t in state.tools)
        tds = await tool_defs(state.tools)
        cts_descs.extend(td.description for td in tds)
        return state

    g_cts: Any = inspect_eval._guarded_paid_fable_generate(
        trp.PaidApiFableRuntimeBudgetGuard(r1_receipt, budget_ledger=trp.PaidApiFableDailyLedger()),
        _plain_inner,
    )
    st_cts: Any = SimpleNamespace(messages=[], tools=[cts], input="")
    disp_cts: Any = _dispatch_cts
    asyncio.run(g_cts(st_cts, disp_cts))
    assert cts.calls == 1
    assert cts_descs == ["short"]

    # 5. Multi-field cache_control masking: {"retention": "5m", "ttl": "24h"} MUST NOT short-circuit
    # on retention="5m" across kwargs, self.kwargs, extra_body, extensions, and copy()!
    masked_cc: Any = {"retention": "5m", "ttl": "24h"}
    with pytest.raises(PermissionError, match="max_rank=1440m"):
        lm_1h("hi", cache_control=masked_cc)
    with pytest.raises(PermissionError, match="max_rank=1440m"):
        lm_1h("hi", extra_body={"cache_control": masked_cc})
    with pytest.raises(PermissionError, match="max_rank=1440m"):
        lm_1h.copy(cache_control=masked_cc)
    with pytest.raises(PermissionError, match="max_rank=1440m"):
        lm_1h("hi", cache_control={"mode": "off", "ttl": "24h"})
    req_ext_masked = Lm15Request(
        model=lm_1h.model,
        messages=(Lm15Message(role="user", parts=(Lm15TextPart(text="hi"),)),),
        config=Lm15Config(max_tokens=8192, extensions={"cache_control": masked_cc}),
    )
    with pytest.raises(PermissionError, match="max_rank=1440m"):
        asyncio.run(lm_1h.acall(req_ext_masked))

    # 6. Sequence/nested & unknown-key/opaque-object cache_control MUST fail closed (no 5m fallback)
    seq_masked: Any = [{"retention": "5m", "ttl": "24h"}]
    seq_off_24h: Any = [{"mode": "off", "ttl": "24h"}]
    doubly_nested: Any = [[{"retention": "5m"}, [{"ttl": "24h"}]]]
    for bad_seq in (seq_masked, seq_off_24h, doubly_nested):
        with pytest.raises(PermissionError, match="max_rank=1440m"):
            lm_1h("hi", cache_control=bad_seq)
        with pytest.raises(PermissionError, match="max_rank=1440m"):
            lm_1h("hi", extra_body={"cache_control": bad_seq})
        with pytest.raises(PermissionError, match="max_rank=1440m"):
            lm_1h.copy(cache_control=bad_seq)
        req_ext_seq = Lm15Request(
            model=lm_1h.model,
            messages=(Lm15Message(role="user", parts=(Lm15TextPart(text="hi"),)),),
            config=Lm15Config(max_tokens=8192, extensions={"cache_control": bad_seq}),
        )
        with pytest.raises(PermissionError, match="max_rank=1440m"):
            asyncio.run(lm_1h.acall(req_ext_seq))

    with pytest.raises(PermissionError, match="Unrecognized cache config key"):
        lm_1h("hi", cache_control={"custom_ttl": "24h"})
    with pytest.raises(PermissionError, match="Unsupported opaque cache object type"):
        lm_1h("hi", cache_control=SimpleNamespace(ttl="24h"))
    with pytest.raises(PermissionError, match="Ambiguous non-empty cache mapping"):
        lm_1h("hi", cache_control={"key": "opaque"})
    cyclic_cc: list[Any] = []
    cyclic_cc.append(cyclic_cc)
    with pytest.raises(PermissionError, match="Cyclic cache option"):
        lm_1h("hi", cache_control=cyclic_cc)

    assert len(sync_calls) == 0 and len(async_calls) == 0


def test_w4_sentinel_tier_s_effort_forwarded_to_inspect_and_dspy_execution_kwargs() -> None:
    """astra_effort (high vs max) & fable_effort forward into real Inspect & DSPy execution args."""
    import inspect as py_inspect

    # 1. Inspect AI Astra effort forwarding (high vs max yield distinct solver + eval kwargs)
    cfg_high = inspect_eval.build_tier_s_review_inspect_solver(
        "google", astra_effort="high", env=_OMNI_ENV
    )
    cfg_max = inspect_eval.build_tier_s_review_inspect_solver(
        "google", astra_effort="max", env=_OMNI_ENV
    )
    kw_high = inspect_eval.resolve_inspect_eval_kwargs(cfg_high)
    kw_max = inspect_eval.resolve_inspect_eval_kwargs(cfg_max)
    assert kw_high["reasoning_effort"] == "high"
    assert kw_max["reasoning_effort"] == "max"
    assert kw_high["reasoning_effort"] != kw_max["reasoning_effort"]

    gen_kw_high = py_inspect.getclosurevars(cfg_high["solver"][-1]).nonlocals["kwargs"]
    gen_kw_max = py_inspect.getclosurevars(cfg_max["solver"][-1]).nonlocals["kwargs"]
    assert gen_kw_high["reasoning_effort"] == "high"
    assert gen_kw_max["reasoning_effort"] == "max"

    # 2. DSPy Astra effort forwarding (high vs max yield distinct lm.kwargs)
    lm_high = dsr.build_tier_s_review_dspy_lm("google", astra_effort="high", env=_OMNI_ENV)
    lm_max = dsr.build_tier_s_review_dspy_lm("google", astra_effort="max", env=_OMNI_ENV)
    assert lm_high.kwargs["reasoning_effort"] == "high"
    assert lm_max.kwargs["reasoning_effort"] == "max"
    assert lm_high.kwargs != lm_max.kwargs

    # 3. Paid Fable effort forwarding (high vs max on both Inspect AI & DSPy)
    fable_cfg_high = inspect_eval.build_tier_s_review_inspect_solver(
        "google",
        reviewer_slot="secondary",
        allow_paid_api_fable=True,
        fable_effort="high",
        daily_budget_usd=Decimal("2.50"),
        per_call_budget_usd=Decimal("1.00"),
        env=_OMNI_ENV,
    )
    fable_cfg_max = inspect_eval.build_tier_s_review_inspect_solver(
        "google",
        reviewer_slot="secondary",
        allow_paid_api_fable=True,
        fable_effort="max",
        daily_budget_usd=Decimal("2.50"),
        per_call_budget_usd=Decimal("1.00"),
        env=_OMNI_ENV,
    )
    assert inspect_eval.resolve_inspect_eval_kwargs(fable_cfg_high)["effort"] == "high"
    assert inspect_eval.resolve_inspect_eval_kwargs(fable_cfg_max)["effort"] == "max"
    inner_high = py_inspect.getclosurevars(fable_cfg_high["solver"][-1]).nonlocals["inner_generate"]
    inner_max = py_inspect.getclosurevars(fable_cfg_max["solver"][-1]).nonlocals["inner_generate"]
    assert py_inspect.getclosurevars(inner_high).nonlocals["kwargs"]["effort"] == "high"
    assert py_inspect.getclosurevars(inner_max).nonlocals["kwargs"]["effort"] == "max"

    fable_lm_high = dsr.build_tier_s_review_dspy_lm(
        "google",
        reviewer_slot="secondary",
        allow_paid_api_fable=True,
        fable_effort="high",
        daily_budget_usd=Decimal("2.50"),
        per_call_budget_usd=Decimal("1.00"),
        env=_OMNI_ENV,
    )
    fable_lm_max = dsr.build_tier_s_review_dspy_lm(
        "google",
        reviewer_slot="secondary",
        allow_paid_api_fable=True,
        fable_effort="max",
        daily_budget_usd=Decimal("2.50"),
        per_call_budget_usd=Decimal("1.00"),
        env=_OMNI_ENV,
    )
    assert fable_lm_high.kwargs["reasoning_effort"] == "high"
    assert fable_lm_max.kwargs["reasoning_effort"] == "max"
