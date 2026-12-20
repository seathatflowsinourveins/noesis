"""Offline token-floor, Fable-ban, DSPy review-limit, and AST hygiene tests."""

from __future__ import annotations

import ast
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from evals import decimal_meter as dm
from evals import dspy_self_reflect as dsr

REPO_ROOT = Path(__file__).resolve().parents[1]

_OMNI_ENV: dict[str, str] = {
    "BANKED_API_TRANSPORT": "omniroute-direct",
    "OMNIROUTE_EMERGENCY_FALLBACK": "false",
    "OMNIROUTE_BASE_URL": "http://127.0.0.1:20128/v1",
}


def test_retained_decimal_meter_token_guards_and_ast_hygiene() -> None:
    assert not (REPO_ROOT / "evals" / "tiers_review_policy.py").exists()

    assert dm.CANONICAL_ASTRA_MODEL == "gpt-6.3-astra"
    assert dm.CANONICAL_CARBON_MODEL == "gemini-4-carbon"
    assert dm.GEMINI4_MIN_MAX_OUTPUT_TOKENS == 4096
    assert dm.GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS == 8192
    assert dm.GEMINI4_MAX_OUTPUT_TOKENS_LIMIT == 65_536
    assert dm.OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS == 4096
    assert dm.OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT == 65_536
    assert dsr.GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS == 8192

    assert dm.validate_strict_bool(True, name="flag") is True
    assert dm.validate_strict_bool(False, name="flag") is False
    for bad_bool in (0, 1, "true", "false", None, [], {}):
        with pytest.raises(ValueError, match="strict bool"):
            dm.validate_strict_bool(bad_bool, name="flag")

    assert dm.validate_gemini_carbon_output_tokens(None) == 8192
    assert dm.validate_gemini_carbon_output_tokens(None, enforce_8192_floor=False) == 8192
    assert dm.validate_gemini_carbon_output_tokens(8192) == 8192
    assert dm.validate_gemini_carbon_output_tokens(65_536) == 65_536
    assert dm.validate_gemini_carbon_output_tokens(4096, enforce_8192_floor=False) == 4096
    with pytest.raises(ValueError, match=">= 4096"):
        dm.validate_gemini_carbon_output_tokens(4095, enforce_8192_floor=False)
    for bad_floor_flag in (0, 1, "true", None):
        with pytest.raises(ValueError, match="strict bool"):
            dm.validate_gemini_carbon_output_tokens(
                8192, enforce_8192_floor=cast(Any, bad_floor_flag)
            )

    # Zero runtime `assert` statements and zero `litellm` imports across all 3 modules.
    for rel in (
        "evals/decimal_meter.py",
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


def test_paid_api_fable_default_fail_closed_vs_opt_in_credit_capped_policy() -> None:
    assert "review-fable" not in (Path(__file__).resolve().parents[1] / "justfile").read_text()
    for bad in (True, 4096, 8191, 65537):
        with pytest.raises(ValueError):
            dm.validate_gemini_carbon_output_tokens(bad)
    assert dm.validate_gemini_carbon_output_tokens(None) == 8192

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
            dm.validate_gemini_carbon_output_tokens(cast(Any, bad_carbon_tokens))
        with pytest.raises(ValueError):
            dsr.resolve_dspy_transport_plan(
                transport="omniroute-direct",
                model="gemini/gemini-4-carbon",
                max_tokens=cast(Any, bad_carbon_tokens),
                tier_s_review=True,
                env=_OMNI_ENV,
            )

    # Strict bool enforcement on tier_s_review and Astra Tier-S token bounds [4096, 65536].
    with pytest.raises(ValueError, match="strict bool"):
        dsr.resolve_dspy_transport_plan(
            transport="omniroute-direct",
            model="openai/gpt-6.3-astra",
            tier_s_review=cast(Any, 1),
            env=_OMNI_ENV,
        )
    for bad_astra_tokens in (0, 4095, 65_537, True):
        with pytest.raises(ValueError):
            dsr.resolve_dspy_transport_plan(
                transport="omniroute-direct",
                model="openai/gpt-6.3-astra",
                max_tokens=cast(Any, bad_astra_tokens),
                tier_s_review=True,
                env=_OMNI_ENV,
            )
    astra_plan = dsr.resolve_dspy_transport_plan(
        transport="omniroute-direct",
        model="openai/gpt-6.3-astra",
        tier_s_review=True,
        env=_OMNI_ENV,
    )
    assert astra_plan["max_tokens"] == 4096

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
