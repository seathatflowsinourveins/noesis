"""Offline review policy tests."""

from __future__ import annotations

import ast
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from evals import dspy_self_reflect as dsr
from evals import tiers_review_policy as trp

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


def _allowed_wire(previous: str) -> str:
    """Every former Fable assignment must now select Opus, even below the usage ceiling."""
    return "anthropic/claude-opus-5-5" if previous == "anthropic/claude-fable-5-2" else previous


@pytest.mark.parametrize(
    ("author_input", "expected_family", "prior_primary_wire", "prior_secondary_wire"),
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
    prior_primary_wire: str,
    prior_secondary_wire: str,
) -> None:
    plan = trp.resolve_tier_s_review_plan(
        author_input,
        channel="consumer_cli",
        consumer_fable_weekly_usage_pct=Decimal("20"),
    )
    assert plan.schema_version == trp.TIERS_REVIEW_POLICY_SCHEMA_VERSION
    assert plan.author_families == (expected_family,)
    assert plan.primary.wire_model == _allowed_wire(prior_primary_wire)
    assert plan.secondary is not None
    assert plan.secondary.wire_model == _allowed_wire(prior_secondary_wire)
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
    assert decoded["primary"]["wire_model"] == _allowed_wire(prior_primary_wire)


@pytest.mark.parametrize(
    ("authors", "expected_authors", "prior_only_wire", "expected_only_family"),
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
    prior_only_wire: str,
    expected_only_family: str,
) -> None:
    plan = trp.resolve_tier_s_review_plan(
        authors,
        channel="consumer_cli",
        consumer_fable_weekly_usage_pct=Decimal("10"),
    )
    assert plan.author_families == expected_authors
    assert plan.disjoint_families == (expected_only_family,)
    assert plan.primary.wire_model == _allowed_wire(prior_only_wire)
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
def test_paid_api_fable_default_fail_closed_vs_opt_in_credit_capped_policy() -> None:
    assert "review-fable" not in (Path(__file__).resolve().parents[1] / "justfile").read_text()
    with pytest.raises(PermissionError, match="Fable"):
        trp.assert_opposite_family_reviewer(author="openai", reviewer="anthropic/claude-fable-5-2")
    for channel in ("consumer_cli", "paid_api_omniroute"):
        with pytest.raises(PermissionError):
            trp.resolve_tier_s_review_plan(
                "openai",
                channel=cast(Any, channel),
                allow_paid_api_fable=True,
            )
        plan = trp.resolve_tier_s_review_plan("openai", channel=cast(Any, channel))
        assert plan.primary.wire_model == "anthropic/claude-opus-5-5"
        assert not plan.fable_permitted
    for bad in (True, 4096, 8191, 65537):
        with pytest.raises(ValueError):
            trp.validate_gemini_carbon_output_tokens(bad)
    assert trp.validate_gemini_carbon_output_tokens(None) == 8192

    assert not hasattr(dsr, "build_tier_s_review_dspy_lm")
    assert not hasattr(dsr, "_BudgetGuardedFableLM")
    with pytest.raises(PermissionError):
        dsr.resolve_dspy_transport_plan(
            transport="omniroute-direct", model="anthropic/claude-fable-5-2", env=_OMNI_ENV
        )
    with pytest.raises(PermissionError):
        dsr.resolve_dspy_transport_plan(
            model="anthropic/claude-fable-5-2", daily_budget_usd=Decimal("2.00"), env={}
        )
    with pytest.raises(PermissionError):
        dsr.resolve_dspy_transport_plan(
            transport="omniroute-direct",
            model="anthropic/claude-fable-5-2",
            credits_only_fail_closed=False,
            daily_budget_usd=Decimal("2.00"),
            env=_OMNI_ENV,
        )
    for suffix in ("", "-high", "-xhigh", "-max"):
        with pytest.raises(PermissionError):
            dsr.run_live_dspy_reflection(
                {}, model="claude-fable-5-2" + suffix, offline=True, env=_OMNI_ENV
            )
        model = "anthropic/claude-fable-5-2" + suffix
        with pytest.raises(PermissionError):
            dsr.resolve_dspy_transport_plan(model=model, env=_OMNI_ENV)
        with pytest.raises(PermissionError):
            dsr.run_live_dspy_reflection({}, model=model, offline=True, env=_OMNI_ENV)
    for bad_fable_variant in (
        "anthropic/claude-fable-5-2-ultra",
        "claude-fable5-2",
        "anthropic/claude-fable_5_2",
        "openai/claude-fable-5-2",
    ):
        with pytest.raises((PermissionError, ValueError)):
            dsr.resolve_dspy_transport_plan(
                transport="omniroute-direct",
                model=bad_fable_variant,
                daily_budget_usd=Decimal("2.00"),
                env=_OMNI_ENV,
            )


def test_dspy_review_limits_and_effort() -> None:
    lm_carbon = dsr.resolve_dspy_transport_plan(
        transport="omniroute-direct", model="gemini/gemini-4-carbon", env=_OMNI_ENV
    )
    assert lm_carbon["dspy_model"] == "openai/gemini/gemini-4-carbon"
    assert lm_carbon["max_tokens"] == 8192

    lm_neon = dsr.resolve_dspy_transport_plan(
        transport="omniroute-direct", model="gemini/gemini-4-neon", env=_OMNI_ENV
    )
    assert lm_neon["max_tokens"] == 4096

    lm_hydrogen = dsr.resolve_dspy_transport_plan(
        transport="omniroute-direct", model="gemini/gemini-4-hydrogen", env=_OMNI_ENV
    )
    assert lm_hydrogen["max_tokens"] == 4096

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
            dsr.resolve_dspy_transport_plan(
                transport="omniroute-direct",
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

    for effort in ("high", "max"):
        plan = dsr.resolve_dspy_transport_plan(
            model="openai/gpt-6.3-astra",
            transport="omniroute-direct",
            reasoning_effort=effort,
            env=_OMNI_ENV,
        )
        assert plan["reasoning_effort"] == effort


def test_dspy_cache_ttl_rejects_opaque_nested_and_cyclic_settings() -> None:
    for bad_cache in (
        {"ttl": "7d"},
        {"custom_ttl": "24h"},
        SimpleNamespace(ttl="24h"),
        {"key": "opaque"},
    ):
        with pytest.raises(PermissionError):
            dsr._assert_dspy_cache_ttl_allowed(bad_cache, receipt_ttl="1h", context="offline")
    for control in (
        {"retention": "5m", "ttl": "24h"},
        [{"mode": "off", "ttl": "24h"}],
        [[{"retention": "5m"}, [{"ttl": "24h"}]]],
    ):
        with pytest.raises(PermissionError, match="max_rank=1440m"):
            dsr._assert_dspy_cache_ttl_allowed(control, receipt_ttl="1h", context="offline")
    cyclic: list[Any] = []
    cyclic.append(cyclic)
    with pytest.raises(PermissionError, match="Cyclic"):
        dsr._assert_dspy_cache_ttl_allowed(cyclic, receipt_ttl="1h", context="offline")
