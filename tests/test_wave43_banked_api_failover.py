"""Wave 43F unit & adversarial contract tests for `evals/banked_api_failover.py`.

Strictly offline (zero network calls, $0.00 live spend, zero real credentials), deterministic,
and safe under both normal `pytest` and `python -O -m pytest`.
"""

from __future__ import annotations

import ast
import hashlib
import pathlib
from decimal import Decimal
from typing import cast

import pytest
from evals.banked_api_failover import (
    DEFAULT_NEON_MAX_OUTPUT_TOKENS,
    DEFAULT_NEON_THINKING_BUDGET,
    AllCandidatesExhaustedError,
    FailoverCandidate,
    FailoverPolicyError,
    FailoverTier,
    ProviderCallFailure,
    ProviderCallResult,
    build_default_3tier_chain,
    execute_with_3tier_failover,
    redact_sensitive_text,
    resolve_available_direct_keys,
    validate_candidate_policy,
)
from evals.pr_review_eval_v2.meter_and_grade import WorstCaseDecimalBudgetGuard

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

# Synthetic low-entropy fixtures matching scrubber syntax (zero real credentials).
_SYNTH_ANTHROPIC_TOKEN = "".join(("sk", "-", "ant", "-", "0" * 16))
_SYNTH_GOOGLE_TOKEN = "".join(("AI", "za", "0" * 24))
_SYNTH_GOOGLE_AQ_TOKEN = "".join(("AQ", ".", "0" * 24))
_SYNTH_EMAIL = "".join(("redteam-operator", "@", "example.invalid"))

_SAFE_ENV: dict[str, str] = {
    "OMNIROUTE_EMERGENCY_FALLBACK": "false",
    "GEMINI_API_KEY": "dummy",
    "GEMINI_API_KEY_2": "dummy",
    "ANTHROPIC_API_KEY": "dummy",
    "OPENAI_API_KEY": "dummy",
}


def test_zero_asserts_in_failover_module_and_risk_sha_immutable() -> None:
    module_path = REPO_ROOT / "evals" / "banked_api_failover.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    if asserts:
        raise AssertionError(f"evals/banked_api_failover.py must have 0 asserts: {asserts}")
    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    if risk_sha != EXPECTED_RISK_SHA256:
        raise AssertionError(f"risk.py SHA mismatch: {risk_sha}")


def test_3tier_429_529_402_failover_releases_reservations_with_zero_overshoot() -> None:
    """Prove Tier 1 (stale/exhausted) -> Tier 2 (429/529) -> Tier 3 (402 -> key_2 200) cascade."""
    tier1_seats = (
        FailoverCandidate(
            tier=FailoverTier.TIER1_SUBSCRIPTION_SEAT,
            provider="anthropic",
            model_id="claude-fable-5-2",
            pool_id="SEAT-CLAUDE-acct0001",
            account_id="acct0001",
            seat_status="healthy",
            weekly_pct=Decimal("78.0"),
            fable_weekly_pct=Decimal("100.0"),  # Blocked by <= 50% Fable cap!
            effort_or_thinking="adaptive",
            max_output_tokens=4096,
        ),
        FailoverCandidate(
            tier=FailoverTier.TIER1_SUBSCRIPTION_SEAT,
            provider="openai",
            model_id="openai/gpt-6.3-astra",
            pool_id="SEAT-CODEX-acct0002",
            account_id="acct0002",
            seat_status="healthy",
            weekly_pct=Decimal("100.0"),  # Exhausted subscription seat!
            effort_or_thinking="high",
            max_output_tokens=4096,
        ),
    )
    chain = build_default_3tier_chain(tier1_seats=tier1_seats, env=_SAFE_ENV)
    # Tight cap ($0.20) would FAIL if prior failed attempts leaked reservations!
    guard = WorstCaseDecimalBudgetGuard(Decimal("0.20000000"))
    dispatched: list[str] = []

    def fake_invoker(cand: FailoverCandidate) -> ProviderCallResult:
        dispatched.append(f"{cand.tier.value}:{cand.pool_id}:{cand.model_id}")
        if cand.pool_id == "OMNI-OPENAI-6X":
            raise ProviderCallFailure(
                f"HTTP 429 rate limit with leaked header x-api-key={_SYNTH_ANTHROPIC_TOKEN}",
                http_status=429,
                unbilled=True,
            )
        if cand.pool_id == "OMNI-GEMINI-5X":
            raise ProviderCallFailure("HTTP 503 upstream busy", http_status=503, unbilled=True)
        if cand.pool_id == "OMNI-ANTHROPIC-2X":
            raise ProviderCallFailure("HTTP 529 overloaded", http_status=529, unbilled=True)
        if cand.pool_id == "WSL-G01":
            raise ProviderCallFailure(
                f"HTTP 402 credit exhausted for {_SYNTH_EMAIL} key={_SYNTH_GOOGLE_TOKEN}",
                http_status=402,
                unbilled=True,
            )
        if cand.pool_id == "WSL-G02":
            return ProviderCallResult(
                output_text='{"verdict":"FIND_BUG"}',
                prompt_tokens=2629,
                billed_output_tokens=2697,
                cached_tokens=0,
                finish_reason="STOP",
                model_returned="gemini-4-neon",
            )
        raise AssertionError(f"Unexpected candidate dispatched: {cand}")

    receipt = execute_with_3tier_failover(
        chain,
        budget_guard=guard,
        estimated_input_tokens=2500,
        invoker=fake_invoker,
        env=_SAFE_ENV,
    )

    assert receipt.succeeded is True
    assert receipt.selected_candidate is not None
    assert receipt.selected_candidate.pool_id == "WSL-G02"
    assert receipt.selected_candidate.api_key_env == "GEMINI_API_KEY_2"
    assert receipt.selected_candidate.thinking_budget == DEFAULT_NEON_THINKING_BUDGET
    assert receipt.selected_candidate.max_output_tokens == DEFAULT_NEON_MAX_OUTPUT_TOKENS
    assert receipt.overshoot_usd == Decimal("0.00000000")
    assert guard.active_reserved_usd == Decimal("0.00000000")
    # Exact W42C Neon case-03 cost: (2629*3 + 2697*15)/1e6 = $0.04834200
    assert receipt.total_spent_list_usd == Decimal("0.04834200")
    assert receipt.budget_available_usd == Decimal("0.15165800")

    outcomes = [a.outcome for a in receipt.attempts]
    assert outcomes == [
        "skipped_fable_cap",
        "skipped_seat_unavailable",
        "failed_failover_released",
        "failed_failover_released",
        "failed_failover_released",
        "failed_failover_released",
        "succeeded",
    ]
    # Verify zero secret/email leakage anywhere in attempt reasons or labels.
    serialized = " ".join(f"{a.credential_label} {a.reason}" for a in receipt.attempts)
    for forbidden in (
        _SYNTH_ANTHROPIC_TOKEN,
        _SYNTH_GOOGLE_TOKEN,
        _SYNTH_EMAIL,
    ):
        assert forbidden not in serialized


def test_decoupled_fable50_blocks_fable_above_50_but_allows_opus55_and_fable_below_50() -> None:
    """Opus 5.5 must succeed independently even when Fable weekly quota is 100%."""
    guard = WorstCaseDecimalBudgetGuard(Decimal("0.10"))

    # Case A: Fable at 100% skipped, Opus 5.5 on same healthy seat (weekly 78%) succeeds!
    cands = (
        FailoverCandidate(
            tier=FailoverTier.TIER1_SUBSCRIPTION_SEAT,
            provider="anthropic",
            model_id="claude-fable-5-2",
            pool_id="SEAT-CLAUDE-acct0001",
            account_id="acct0001",
            seat_status="healthy",
            weekly_pct=Decimal("78.0"),
            fable_weekly_pct=Decimal("100.0"),
            effort_or_thinking="adaptive",
            max_output_tokens=4096,
        ),
        FailoverCandidate(
            tier=FailoverTier.TIER1_SUBSCRIPTION_SEAT,
            provider="anthropic",
            model_id="anthropic/claude-opus-5-5",
            pool_id="SEAT-CLAUDE-acct0001",
            account_id="acct0001",
            seat_status="healthy",
            weekly_pct=Decimal("78.0"),
            fable_weekly_pct=Decimal("100.0"),
            effort_or_thinking="adaptive",
            max_output_tokens=4096,
        ),
    )
    receipt = execute_with_3tier_failover(
        cands,
        budget_guard=guard,
        estimated_input_tokens=1000,
        invoker=lambda c: ProviderCallResult(
            output_text="ok-opus", prompt_tokens=1000, billed_output_tokens=300
        ),
        env=_SAFE_ENV,
    )
    assert receipt.succeeded is True
    assert receipt.selected_candidate is not None
    assert receipt.selected_candidate.model_id == "anthropic/claude-opus-5-5"
    assert receipt.attempts[0].outcome == "skipped_fable_cap"
    assert receipt.total_spent_list_usd == Decimal("0.00000000")

    # Case B: Fable at 49.9% on healthy interactive Tier 1 seat is explicitly allowed.
    healthy_fable = (
        FailoverCandidate(
            tier=FailoverTier.TIER1_SUBSCRIPTION_SEAT,
            provider="anthropic",
            model_id="claude-fable-5-2",
            pool_id="SEAT-CLAUDE-acct0003",
            account_id="acct0003",
            seat_status="healthy",
            weekly_pct=Decimal("40.0"),
            fable_weekly_pct=Decimal("49.9"),
            effort_or_thinking="adaptive",
            max_output_tokens=4096,
        ),
    )
    fable_receipt = execute_with_3tier_failover(
        healthy_fable,
        budget_guard=guard,
        estimated_input_tokens=1000,
        invoker=lambda c: ProviderCallResult(
            output_text="ok-fable", prompt_tokens=1000, billed_output_tokens=300
        ),
        env=_SAFE_ENV,
    )
    assert fable_receipt.succeeded is True
    assert fable_receipt.attempts[0].outcome == "succeeded"

    # Case C: Fable at 50.0% exact ceiling is blocked fail-closed (never crosses 50%).
    at_ceiling = (
        FailoverCandidate(
            tier=FailoverTier.TIER1_SUBSCRIPTION_SEAT,
            provider="anthropic",
            model_id="claude-fable-5-2",
            pool_id="SEAT-CLAUDE-acct0003",
            account_id="acct0003",
            seat_status="healthy",
            weekly_pct=Decimal("40.0"),
            fable_weekly_pct=Decimal("50.0"),
            effort_or_thinking="adaptive",
            max_output_tokens=4096,
        ),
    )
    with pytest.raises(AllCandidatesExhaustedError) as exc_info:
        execute_with_3tier_failover(
            at_ceiling,
            budget_guard=guard,
            estimated_input_tokens=1000,
            invoker=lambda c: ProviderCallResult(
                output_text="should-not-run", prompt_tokens=100, billed_output_tokens=100
            ),
            env=_SAFE_ENV,
        )
    assert exc_info.value.receipt.attempts[0].outcome == "skipped_fable_cap"


@pytest.mark.parametrize(
    "bad_model",
    [
        "combo/sota-workhorse-auto",
        "sota-workhorse-auto",
        "sota-fast-eval-auto",
        "sota-adversary-cross-family",
        "auto/best-reasoning",
        "auto",
        "dva/claude-opus-5-high",
        "gemini/gemini-3.8-flash",
        "openai/gpt-6.2-astra",
        "openai/gpt-5.1",
        "anthropic/claude-3-7-sonnet",
        "anthropic/claude-4-opus",
        "anthropic/claude-fable-5-2",
    ],
)
def test_hard_blocks_combo_auto_legacy_and_banked_fable(bad_model: str) -> None:
    cand = FailoverCandidate(
        tier=FailoverTier.TIER2_OMNIROUTE_DIRECT,
        provider="anthropic"
        if "claude" in bad_model
        else ("google" if "gemini" in bad_model else "openai"),
        model_id=bad_model,
        pool_id="OMNI-TEST",
        effort_or_thinking="high",
        max_output_tokens=4096,
    )
    with pytest.raises(FailoverPolicyError):
        validate_candidate_policy(cand, env=_SAFE_ENV)


def test_hard_blocks_unguarded_neon_headroom_and_omniroute_policy_breaches() -> None:
    # 1. Neon thinking_budget=3072 inside max_output_tokens=4096 -> headroom 1024 < 2048 -> REJECT
    tight_neon = FailoverCandidate(
        tier=FailoverTier.TIER3_DIRECT_SDK,
        provider="google",
        model_id="gemini-4-neon",
        pool_id="WSL-G01",
        effort_or_thinking="medium",
        max_output_tokens=4096,
        thinking_budget=3072,
        api_key_env="GEMINI_API_KEY",
    )
    with pytest.raises(FailoverPolicyError, match="2048"):
        validate_candidate_policy(tight_neon, env=_SAFE_ENV)

    # 2. Neon thinking_budget=3072 inside max_output_tokens=5120 -> headroom 2048 -> ALLOW
    valid_neon = FailoverCandidate(
        tier=FailoverTier.TIER3_DIRECT_SDK,
        provider="google",
        model_id="gemini-4-neon",
        pool_id="WSL-G01",
        effort_or_thinking="medium",
        max_output_tokens=5120,
        thinking_budget=3072,
        api_key_env="GEMINI_API_KEY",
    )
    assert validate_candidate_policy(valid_neon, env=_SAFE_ENV) == "gemini-4-neon"

    # 3. OmniRoute with OMNIROUTE_EMERGENCY_FALLBACK unset or true -> REJECT
    omni_cand = FailoverCandidate(
        tier=FailoverTier.TIER2_OMNIROUTE_DIRECT,
        provider="openai",
        model_id="openai/gpt-6.3-astra",
        pool_id="OMNI-OPENAI-6X",
        effort_or_thinking="high",
        max_output_tokens=4096,
    )
    with pytest.raises(FailoverPolicyError, match="OMNIROUTE_EMERGENCY_FALLBACK"):
        validate_candidate_policy(omni_cand, env={})
    with pytest.raises(FailoverPolicyError, match="OMNIROUTE_EMERGENCY_FALLBACK"):
        validate_candidate_policy(omni_cand, env={"OMNIROUTE_EMERGENCY_FALLBACK": "true"})

    # 4. Non-loopback OmniRoute host -> REJECT
    remote_omni = FailoverCandidate(
        tier=FailoverTier.TIER2_OMNIROUTE_DIRECT,
        provider="openai",
        model_id="openai/gpt-6.3-astra",
        pool_id="OMNI-OPENAI-6X",
        effort_or_thinking="high",
        max_output_tokens=4096,
        base_url="http://192.168.1.50:20128",
    )
    with pytest.raises(FailoverPolicyError, match="127.0.0.1"):
        validate_candidate_policy(remote_omni, env=_SAFE_ENV)

    # 5. Standing excluded accounts ('system' default + env/file/arg prefixes) -> REJECT
    from evals.banked_api_failover import (
        BANKED_API_EXCLUDE_PREFIXES_ENV,
        EXCLUDE_PREFIXES_ENV,
        MASTER_EXCLUDED_ACCOUNT_IDS,
    )

    assert set(MASTER_EXCLUDED_ACCOUNT_IDS) == {"system"}
    ext_env = {
        **_SAFE_ENV,
        EXCLUDE_PREFIXES_ENV: "excl-demo-1111,excl-demo-2222",
        BANKED_API_EXCLUDE_PREFIXES_ENV: "excl-demo-3333 excl-demo-4444",
    }
    for bad_acct in (
        "system",
        "claude-system-default",
        "excl-demo-1111",
        "excl-demo-2222",
        "excl-demo-3333",
        "excl-demo-4444",
    ):
        excluded_seat = FailoverCandidate(
            tier=FailoverTier.TIER1_SUBSCRIPTION_SEAT,
            provider="anthropic",
            model_id="anthropic/claude-opus-5-5",
            pool_id="SEAT-EXCLUDED",
            account_id=bad_acct,
            effort_or_thinking="adaptive",
            max_output_tokens=4096,
        )
        with pytest.raises(FailoverPolicyError, match="MASTER standing exclusions"):
            validate_candidate_policy(excluded_seat, env=ext_env)

    # Explicit exclude_prefixes & fail-closed email rejection
    explicit_seat = FailoverCandidate(
        tier=FailoverTier.TIER1_SUBSCRIPTION_SEAT,
        provider="anthropic",
        model_id="anthropic/claude-opus-5-5",
        pool_id="SEAT-EXCLUDED",
        account_id="excl-cli-9999-abcd",
        effort_or_thinking="adaptive",
        max_output_tokens=4096,
    )
    with pytest.raises(FailoverPolicyError, match="MASTER standing exclusions"):
        validate_candidate_policy(explicit_seat, env=_SAFE_ENV, exclude_prefixes=("excl-cli-9999",))
    with pytest.raises(FailoverPolicyError, match="no emails or whitespace"):
        validate_candidate_policy(
            explicit_seat,
            env={**_SAFE_ENV, EXCLUDE_PREFIXES_ENV: "owner@example.invalid"},
        )

    # Local exclude_file support (comments/commas/newlines + fail-closed missing file)
    from evals.banked_api_failover import load_exclude_prefixes_file

    with pytest.raises(FailoverPolicyError, match="Unable to read exclude_file"):
        load_exclude_prefixes_file("/nonexistent/w15/standing-exclusions.txt")


def test_ambiguous_billed_timeout_settles_worst_case_and_prevents_budget_overshoot() -> None:
    """When failure is unbilled=False (ambiguous timeout), worst-case settles so overshoot == 0."""
    # Worst-case for 2000*1.5=3000 in + 4096 out on Astra = (3000*5 + 4096*30)/1e6 = $0.13788000
    # Worst-case for Neon 5120 = (3000*3 + 5120*15)/1e6 = $0.08580000
    # Cap $0.15 allows Astra OR Neon, NOT both after worst-case settle -> Neon skipped_budget!
    guard = WorstCaseDecimalBudgetGuard(Decimal("0.15000000"))
    cands = (
        FailoverCandidate(
            tier=FailoverTier.TIER2_OMNIROUTE_DIRECT,
            provider="openai",
            model_id="openai/gpt-6.3-astra",
            pool_id="OMNI-OPENAI-6X",
            effort_or_thinking="high",
            max_output_tokens=4096,
        ),
        FailoverCandidate(
            tier=FailoverTier.TIER3_DIRECT_SDK,
            provider="google",
            model_id="gemini-4-neon",
            pool_id="WSL-G01",
            effort_or_thinking="medium",
            max_output_tokens=5120,
            thinking_budget=3072,
            api_key_env="GEMINI_API_KEY",
        ),
    )

    def timeout_invoker(cand: FailoverCandidate) -> ProviderCallResult:
        raise ProviderCallFailure("503 ambiguous timeout", http_status=503, unbilled=False)

    with pytest.raises(AllCandidatesExhaustedError) as exc_info:
        execute_with_3tier_failover(
            cands,
            budget_guard=guard,
            estimated_input_tokens=2000,
            invoker=timeout_invoker,
            env=_SAFE_ENV,
        )

    rec = exc_info.value.receipt
    assert rec.overshoot_usd == Decimal("0.00000000")
    assert rec.total_spent_list_usd <= rec.budget_cap_usd
    assert rec.attempts[0].outcome == "failed_failover_settled_worst_case"
    assert rec.attempts[1].outcome == "skipped_budget"
    assert guard.active_reserved_usd == Decimal("0.00000000")


def test_direct_key_resolution_names_only_and_secret_scrubber() -> None:
    keys = resolve_available_direct_keys(
        "google",
        env={
            "GEMINI_API_KEY": _SYNTH_GOOGLE_TOKEN,
            "GEMINI_API_KEY_3": _SYNTH_GOOGLE_AQ_TOKEN,
            "GEMINI_API_KEY_2": "   ",
        },
    )
    assert keys == ("GEMINI_API_KEY", "GEMINI_API_KEY_3")

    scrubbed = redact_sensitive_text(
        f"Bearer {_SYNTH_ANTHROPIC_TOKEN} {_SYNTH_GOOGLE_TOKEN} "
        f"{_SYNTH_GOOGLE_AQ_TOKEN} {_SYNTH_EMAIL}"
    )
    for token in (
        _SYNTH_ANTHROPIC_TOKEN,
        _SYNTH_GOOGLE_TOKEN,
        _SYNTH_GOOGLE_AQ_TOKEN,
        _SYNTH_EMAIL,
    ):
        assert token not in scrubbed


def test_redacts_query_key_auth_header_and_custom_configured_env_secrets() -> None:
    """R1 P0 regression: scrub ?key=, Authorization headers, and unprefixed env secrets."""
    query_val = "".join(("custom", "_", "query", "_", "0" * 10))
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-4-neon:generateContent?key={query_val}&alt=json"
    )
    scrubbed_url = redact_sensitive_text(url)
    assert query_val not in scrubbed_url
    assert "?key=[REDACTED_QUERY_KEY]&alt=json" in scrubbed_url

    auth_val = "".join(("custom", "_", "auth", "_", "0" * 10))
    scrubbed_auth = redact_sensitive_text(f"Authorization: Token {auth_val}")
    assert auth_val not in scrubbed_auth

    custom_env_val = "".join(("omni", "_", "master", "_", "0" * 12))
    env_with_custom = {
        "OMNIROUTE_EMERGENCY_FALLBACK": "false",
        "OPENAI_API_KEY": custom_env_val,
    }
    cand = (
        FailoverCandidate(
            tier=FailoverTier.TIER3_DIRECT_SDK,
            provider="openai",
            model_id="openai/gpt-6.3-astra",
            pool_id="WSL-O01",
            effort_or_thinking="high",
            max_output_tokens=4096,
            api_key_env="OPENAI_API_KEY",
        ),
    )
    guard = WorstCaseDecimalBudgetGuard(Decimal("1.00"))
    with pytest.raises(AllCandidatesExhaustedError) as exc_info:
        execute_with_3tier_failover(
            cand,
            budget_guard=guard,
            estimated_input_tokens=1000,
            invoker=lambda c: (_ for _ in ()).throw(
                ProviderCallFailure(
                    f"429 rejected token {custom_env_val}",
                    http_status=429,
                    unbilled=True,
                )
            ),
            env=env_with_custom,
        )
    assert custom_env_val not in exc_info.value.receipt.attempts[0].reason
    assert "[REDACTED_ENV_SECRET]" in exc_info.value.receipt.attempts[0].reason


@pytest.mark.parametrize(
    "downgraded_model",
    [
        "anthropic/claude-fable-5-2",
        "gemini-3.8-flash",
        "combo/sota-workhorse-auto",
        "sota-workhorse-auto",
    ],
)
def test_rejects_silent_gateway_downgrade_in_model_returned_after_settlement(
    downgraded_model: str,
) -> None:
    """R1 P0 regression: settle spend first, then fail closed on gateway Fable/legacy downgrade."""
    guard = WorstCaseDecimalBudgetGuard(Decimal("1.00"))
    cand = (
        FailoverCandidate(
            tier=FailoverTier.TIER2_OMNIROUTE_DIRECT,
            provider="openai",
            model_id="openai/gpt-6.3-astra",
            pool_id="OMNI-OPENAI-6X",
            effort_or_thinking="high",
            max_output_tokens=4096,
        ),
    )
    with pytest.raises(FailoverPolicyError):
        execute_with_3tier_failover(
            cand,
            budget_guard=guard,
            estimated_input_tokens=1000,
            invoker=lambda c: ProviderCallResult(
                output_text="downgraded",
                prompt_tokens=1000,
                billed_output_tokens=200,
                model_returned=downgraded_model,
            ),
            env=_SAFE_ENV,
        )
    # Spend was settled before raising -> zero active leaked reservation!
    assert guard.active_reserved_usd == Decimal("0.00000000")
    assert guard.spent_list_usd > Decimal("0.00000000")

    # Also prove Tier-1 non-Fable Opus 5.5 fails closed if server silently returns Fable.
    tier1_opus = (
        FailoverCandidate(
            tier=FailoverTier.TIER1_SUBSCRIPTION_SEAT,
            provider="anthropic",
            model_id="anthropic/claude-opus-5-5",
            pool_id="SEAT-CLAUDE-acct0001",
            account_id="acct0001",
            seat_status="healthy",
            weekly_pct=Decimal("20.0"),
            fable_weekly_pct=Decimal("10.0"),
            effort_or_thinking="adaptive",
            max_output_tokens=4096,
        ),
    )
    with pytest.raises(FailoverPolicyError):
        execute_with_3tier_failover(
            tier1_opus,
            budget_guard=guard,
            estimated_input_tokens=1000,
            invoker=lambda c: ProviderCallResult(
                output_text="sneaky-fable",
                prompt_tokens=500,
                billed_output_tokens=100,
                model_returned="claude-fable-5-2",
            ),
            env=_SAFE_ENV,
        )


@pytest.mark.parametrize(
    "bad_result",
    [
        ProviderCallResult(output_text="x", prompt_tokens=-100, billed_output_tokens=10),
        ProviderCallResult(output_text="x", prompt_tokens=True, billed_output_tokens=10),  # type: ignore[arg-type]
        ProviderCallResult(
            output_text="x",
            prompt_tokens=50,
            billed_output_tokens=10,
            cached_tokens=200,
        ),
        "not-a-result",
    ],
)
def test_malformed_provider_result_settles_worst_case_with_zero_reservation_leak(
    bad_result: object,
) -> None:
    """R1 P1 regression: malformed usage settles worst-case and leaves 0 active reservation leak."""
    guard = WorstCaseDecimalBudgetGuard(Decimal("1.00000000"))
    cand = (
        FailoverCandidate(
            tier=FailoverTier.TIER2_OMNIROUTE_DIRECT,
            provider="openai",
            model_id="openai/gpt-6.3-astra",
            pool_id="OMNI-OPENAI-6X",
            effort_or_thinking="high",
            max_output_tokens=4096,
        ),
    )
    with pytest.raises(ValueError):
        execute_with_3tier_failover(
            cand,
            budget_guard=guard,
            estimated_input_tokens=1000,
            invoker=lambda c: cast(ProviderCallResult, bad_result),
            env=_SAFE_ENV,
        )
    assert guard.active_reserved_usd == Decimal("0.00000000")
    assert guard.spent_list_usd > Decimal("0.00000000")
    assert (guard.spent_list_usd + guard.available_usd) == guard.cap_usd


def test_sparse_direct_keys_preserve_canonical_pool_slot_numbers() -> None:
    """R1 P1 regression: sparse env keys map to canonical WSL-G03/WSL-O04/WSL-A02 pool IDs."""
    sparse_env = {
        "OMNIROUTE_EMERGENCY_FALLBACK": "false",
        "GEMINI_API_KEY_3": "dummy",
        "OPENAI_API_KEY_4": "dummy",
        "ANTHROPIC_API_KEY_2": "dummy",
    }
    chain = build_default_3tier_chain(
        env=sparse_env,
        include_tier2_omniroute=False,
        include_tier3_direct=True,
    )
    mapped = [(c.pool_id, c.api_key_env) for c in chain]
    assert mapped == [
        ("WSL-G03", "GEMINI_API_KEY_3"),
        ("WSL-O04", "OPENAI_API_KEY_4"),
        ("WSL-A02", "ANTHROPIC_API_KEY_2"),
    ]


def test_w44b_neon_budget3072_and_anthropic_4096_and_flash38_retired(
    tmp_path: pathlib.Path,
) -> None:
    """W44B: neon budget3072 (5120/3072), anthropic 4096, flash38 retired, tight headroom fail."""
    import scripts.run_promptfoo_live as pf
    import yaml

    assert not (
        REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.live.flash38.yaml"
    ).exists()

    anth_doc = yaml.safe_load(pf.DEFAULT_ANTHROPIC_LIVE_CONFIG.read_text(encoding="utf-8"))
    assert anth_doc["providers"][0]["config"]["max_tokens"] == 4096

    suite = pf.load_paid_google_suite(
        pf.FRONTIER_NEON_BUDGET3072_LIVE_CONFIG,
        model="gemini-4-neon",
    )
    assert len(suite.cases) == 40
    assert suite.provider_id == "google:gemini-4-neon"
    assert suite.max_output_tokens == 5120

    # Tight thinkingBudget leaving < 2048 visible tokens on gemini-4-neon MUST fail closed.
    bad_cfg = tmp_path / "tight_neon.yaml"
    cases_dst = tmp_path / "cases.json"
    cases_dst.write_text(
        (REPO_ROOT / "evals" / "promptfoo_live" / "cases.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    bad_doc = yaml.safe_load(pf.FRONTIER_NEON_BUDGET3072_LIVE_CONFIG.read_text(encoding="utf-8"))
    bad_doc["providers"][0]["config"]["generationConfig"]["maxOutputTokens"] = 4096
    bad_doc["providers"][0]["config"]["generationConfig"]["thinkingConfig"] = {
        "thinkingBudget": 3072
    }
    bad_cfg.write_text(yaml.safe_dump(bad_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="visible tokens"):
        pf.load_paid_google_suite(bad_cfg, model="gemini-4-neon")

    # R1 P0 #3 regression: combining mutually exclusive thinkingLevel + thinkingBudget MUST fail.
    both_cfg = tmp_path / "both_thinking.yaml"
    both_doc = yaml.safe_load(pf.FRONTIER_NEON_BUDGET3072_LIVE_CONFIG.read_text(encoding="utf-8"))
    both_doc["providers"][0]["config"]["generationConfig"]["thinkingConfig"] = {
        "thinkingLevel": "LOW",
        "thinkingBudget": 3072,
    }
    both_cfg.write_text(yaml.safe_dump(both_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot combine both"):
        pf.load_paid_google_suite(both_cfg, model="gemini-4-neon")


def test_w44b_promptfoo_omniroute_direct_env_and_auto_fable_rejection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """W44B: opt-in explicit-slug omniroute-direct env injection, fail-closed keys & model guard."""
    import scripts.run_promptfoo_live as pf

    anth_env = pf.build_promptfoo_subprocess_env(
        provider="anthropic",
        api_key="dummy",
        parent_env={},
        omniroute_base_url="http://127.0.0.1:20128/v1",
    )
    # R1 P0 #2 regression: trailing /v1 stripped on ANTHROPIC_BASE_URL to prevent /v1/v1/messages.
    assert anth_env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:20128"
    assert anth_env["OMNIROUTE_EMERGENCY_FALLBACK"] == "false"

    # R1 P0 #2 regression: parent_env OMNIROUTE_EMERGENCY_FALLBACK=true or OAuth fail closed.
    with pytest.raises(PermissionError, match="OMNIROUTE_EMERGENCY_FALLBACK=false"):
        pf.build_promptfoo_subprocess_env(
            provider="anthropic",
            api_key="dummy",
            parent_env={"OMNIROUTE_EMERGENCY_FALLBACK": "true"},
            omniroute_base_url="http://127.0.0.1:20128",
        )
    with pytest.raises(PermissionError, match="OMNIROUTE_USE_OAUTH"):
        pf.build_promptfoo_subprocess_env(
            provider="anthropic",
            api_key="dummy",
            parent_env={"OMNIROUTE_USE_OAUTH": "true"},
            omniroute_base_url="http://127.0.0.1:20128",
        )

    oai_env = pf.build_promptfoo_subprocess_env(
        provider="openai",
        api_key="dummy",
        parent_env={},
        omniroute_base_url="http://127.0.0.1:20128",
    )
    assert oai_env["OPENAI_BASE_URL"] == "http://127.0.0.1:20128/v1"

    with pytest.raises(PermissionError, match="restricted to anthropic/openai"):
        pf.build_promptfoo_subprocess_env(
            provider="google",
            api_key="dummy",
            parent_env={},
            omniroute_base_url="http://127.0.0.1:20128",
        )

    # R1 P1 #4 regression: colon/slash/whitespace/legacy/prefixed-combo slugs fail closed.
    monkeypatch.setenv("BANKED_API_TRANSPORT", "omniroute-direct")
    monkeypatch.setenv("OMNIROUTE_EMERGENCY_FALLBACK", "false")
    for forbidden_model in (
        "auto/best-reasoning",
        "sota-workhorse-auto",
        "anthropic/sota-workhorse-auto",
        "combo:sota-workhorse-auto",
        "anthropic:messages:gpt-6.2-astra",
        "claude-fable-5-2",
        "gemini-3.8-flash",
        "gpt-6.2-astra",
        "   ",
    ):
        with pytest.raises(PermissionError):
            pf.run_promptfoo_suite(
                daily_budget_usd=Decimal("5.00"),
                offline=False,
                dry_run=True,
                provider="anthropic",
                model=forbidden_model,
            )

    # R1 P0 #1 regression: omniroute-direct refuses direct ANTHROPIC_API_KEY fallback when
    # OMNIROUTE_API_KEY / OMNIROUTE_MASTER_API_KEY are unset.
    monkeypatch.delenv("OMNIROUTE_API_KEY", raising=False)
    monkeypatch.delenv("OMNIROUTE_MASTER_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    monkeypatch.setenv("TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD", "50.00")
    with pytest.raises(PermissionError, match="OMNIROUTE_API_KEY or OMNIROUTE_MASTER_API_KEY"):
        pf.run_promptfoo_suite(
            daily_budget_usd=Decimal("10.00"),
            offline=False,
            dry_run=False,
            provider="anthropic",
            model="claude-opus-5-5",
            allow_omniroute_direct=True,
            output_json_path=tmp_path / "out.json",
        )


def test_w44b_catalyst_research_eval_zero_auto_slugs() -> None:
    """W44B: catalyst_research_eval.py uses explicit frontier model slugs, zero auto/*."""
    src = (REPO_ROOT / "evals" / "catalyst_research_eval.py").read_text(encoding="utf-8")
    assert "auto/best-reasoning" not in src


def test_w45c_edgar_neon_5120_thinking_budget_and_promptfoo_live_configs_hardened() -> None:
    """W45C: EDGAR rejects Neon 1024/tight budget, emits XOR thinking_budget=3072 at 5120."""
    import evals.edgar_catalyst_workflow as wf
    import scripts.run_promptfoo_live as pf

    # 1. EDGAR systemd unit carries starvation-proof 5120/3072.
    unit_text = (
        REPO_ROOT / "docker" / "systemd" / "tier0-sota-pydantic-dbos-edgar.service"
    ).read_text(encoding="utf-8")
    assert "max_output_tokens=5120, thinking_budget=3072" in unit_text

    # 2. EDGAR fails closed on gemini-4-neon at starvation-prone 1024 or tight 3072/4096.
    with pytest.raises(ValueError, match="4096"):
        wf.build_submit_model_settings(
            wf.WorkflowRunConfig(
                daily_budget_usd=Decimal("20.00"),
                provider="google",
                model="gemini-4-neon",
                max_output_tokens=1024,
            )
        )
    with pytest.raises(ValueError, match="2048"):
        wf.build_submit_model_settings(
            wf.WorkflowRunConfig(
                daily_budget_usd=Decimal("20.00"),
                provider="google",
                model="gemini-4-neon",
                max_output_tokens=4096,
                thinking_budget=3072,
            )
        )

    # 3. EDGAR gemini-4-neon at 5120 emits strictly XOR thinking_budget=3072 (no thinking_level);
    # 4096 without explicit thinking_budget emits XOR thinking_level=LOW (no starvation failure).
    settings = wf.build_submit_model_settings(
        wf.WorkflowRunConfig(
            daily_budget_usd=Decimal("20.00"),
            provider="google",
            model="gemini-4-neon",
            max_output_tokens=5120,
            thinking_budget=3072,
        )
    )
    assert settings["max_tokens"] == 5120
    assert settings["google_thinking_config"] == {
        "thinking_budget": 3072,
        "include_thoughts": False,
    }
    assert "thinking_level" not in settings["google_thinking_config"]

    settings_4096 = wf.build_submit_model_settings(
        wf.WorkflowRunConfig(
            daily_budget_usd=Decimal("20.00"),
            provider="google",
            model="gemini-4-neon",
            max_output_tokens=4096,
        )
    )
    assert settings_4096["max_tokens"] == 4096
    assert settings_4096["google_thinking_config"] == {
        "thinking_level": "LOW",
        "include_thoughts": False,
    }
    assert "thinking_budget" not in settings_4096["google_thinking_config"]

    # Non-Google providers fail closed when Google-only thinking_budget is passed.
    with pytest.raises(ValueError, match="provider='google'"):
        wf.build_submit_model_settings(
            wf.WorkflowRunConfig(
                daily_budget_usd=Decimal("20.00"),
                provider="anthropic",
                model="claude-opus-5-5",
                max_output_tokens=4096,
                thinking_budget=3072,
            )
        )

    # 4. Both live Promptfoo Google suites carry 5120 / thinkingBudget=3072.
    live_h = pf.load_paid_google_suite(pf.DEFAULT_LIVE_CONFIG, model="gemini-4-hydrogen")
    live_n = pf.load_paid_google_suite(pf.FRONTIER_NEON_LIVE_CONFIG, model="gemini-4-neon")
    assert live_h.max_output_tokens == 5120
    assert live_n.max_output_tokens == 5120


def test_w4_sentinel_standalone_carbon_pr_review_requires_8192_floor() -> None:
    """Standalone PR review on gemini-4-carbon enforces >= 8192 token floor (fail-closed)."""
    omni_env = {
        "OMNIROUTE_EMERGENCY_FALLBACK": "false",
        "OMNIROUTE_BASE_URL": "http://127.0.0.1:20128",
    }
    for bad_tokens in (4096, 8191):
        bad_cand = FailoverCandidate(
            tier=FailoverTier.TIER2_OMNIROUTE_DIRECT,
            provider="google",
            pool_id="OMNI-G01",
            model_id="gemini/gemini-4-carbon",
            max_output_tokens=bad_tokens,
            standalone_pr_review=True,
        )
        with pytest.raises(FailoverPolicyError, match="8192"):
            validate_candidate_policy(bad_cand, env=omni_env)

    ok_cand = FailoverCandidate(
        tier=FailoverTier.TIER2_OMNIROUTE_DIRECT,
        provider="google",
        pool_id="OMNI-G01",
        model_id="gemini/gemini-4-carbon",
        max_output_tokens=8192,
        standalone_pr_review=True,
    )
    assert validate_candidate_policy(ok_cand, env=omni_env) == "gemini-4-carbon"

    # Non-PR-review workloads keep the standard 4096 floor on gemini-4-carbon.
    non_pr_cand = FailoverCandidate(
        tier=FailoverTier.TIER2_OMNIROUTE_DIRECT,
        provider="google",
        pool_id="OMNI-G01",
        model_id="gemini/gemini-4-carbon",
        max_output_tokens=4096,
        standalone_pr_review=False,
    )
    assert validate_candidate_policy(non_pr_cand, env=omni_env) == "gemini-4-carbon"
