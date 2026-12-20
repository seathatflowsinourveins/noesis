"""Offline deterministic tests for Wave 37C unified-diff /eval-builder corpus, meter & grader."""

from __future__ import annotations

import ast
import json
from decimal import Decimal
from pathlib import Path

import pytest
from evals.pr_review_eval_v2.meter_and_grade import (
    FRONTIER_PRICING,
    MIN_NEON_HIGH_OUTPUT_TOKENS,
    MIN_NEON_MEDIUM_OUTPUT_TOKENS,
    MIN_NEON_VISIBLE_HEADROOM_TOKENS,
    MIN_THINKING_OUTPUT_TOKENS,
    BudgetExhaustedError,
    WorstCaseDecimalBudgetGuard,
    audit_corpus_blinding,
    build_blinded_user_prompt,
    grade_unified_diff_review,
    validate_corpus_syntax,
    validate_reviewer_model_policy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_DIR = REPO_ROOT / "evals" / "pr_review_eval_v2"
CORPUS_PATH = V2_DIR / "unified_diff_cases.json"
PATCH_DOC_PATH = V2_DIR / "W37_REVIEW_MD_UPGRADE_PATCH.md"


def _load_cases() -> list[dict]:
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def _check_unique_case_content(cases: list[dict]) -> None:
    for field in ("unified_diff", "parseable_source"):
        seen: dict[str, str] = {}
        for case in cases:
            values = case["vars"]
            lines = values[field].splitlines()
            content = "\n".join(line.rstrip() for line in lines).rstrip("\n")
            if content in seen:
                raise ValueError(f"Duplicate {field} in {seen[content]} and {values['case_id']}")
            seen[content] = values["case_id"]


def test_corpus_structure_syntax_validity_and_zero_blinding_leaks() -> None:
    cases = _load_cases()
    assert len(cases) == 11
    by_id = {c["vars"]["case_id"]: c["vars"] for c in cases}
    assert by_id.keys() == {
        *(f"udiff-{i:02d}" for i in range(1, 7)),
        "udiff-08",
        *(f"case-{i:02d}" for i in range(1, 5)),
    }
    _check_unique_case_content(cases)

    # Copy each field independently so one rejection cannot mask the other.
    original, target = by_id["udiff-06"], by_id["udiff-08"]
    for field in ("unified_diff", "parseable_source"):
        text = original[field]
        lines = text.split("\n")
        lines[4] += " "
        for copy in (text + "\n", "\n".join(lines), text + "\n  \n"):
            with pytest.raises(ValueError, match=f"Duplicate {field} in udiff-06 and udiff-08"):
                _check_unique_case_content([{"vars": original}, {"vars": {**target, field: copy}}])

    bug_cases = [c for c in cases if c["vars"]["expected_verdict"] == "FIND_BUG"]
    clean_cases = [c for c in cases if c["vars"]["expected_verdict"] == "CLEAN_NO_P0_P1"]
    assert len(bug_cases) == 7
    assert len(clean_cases) == 4
    assert {c["vars"]["source_pr"] for c in bug_cases} == {423, 428, 434, 435, 437, 438, 439}
    assert {c["vars"]["source_pr"] for c in clean_cases} == {395, 437, 438, 439}

    # Wave 41C: verify all 4 shape-matched opaque cases (case-01..04) are real modification hunks.
    opaque_cases = [c for c in cases if c["vars"]["case_id"].startswith("case-")]
    assert [c["vars"]["case_id"] for c in opaque_cases] == [
        "case-01",
        "case-02",
        "case-03",
        "case-04",
    ]
    for oc in opaque_cases:
        diff = oc["vars"]["unified_diff"]
        assert "@@ -0,0 +" not in diff
        assert "\n-" in diff and "\n+" in diff

    assert validate_corpus_syntax(cases) == []
    assert audit_corpus_blinding(cases) == []

    # Wave 41C P1-1 regression: validate_corpus_syntax MUST reject glued `-...+` lines
    # and unified-diff hunk line-count mismatches.
    glued_case = {
        "vars": {
            **cases[0]["vars"],
            "unified_diff": (
                "--- a/foo.py\n+++ b/foo.py\n@@ -1,2 +1,2 @@\n x = 1\n-return x+return x + 1\n"
            ),
        }
    }
    glued_errs = validate_corpus_syntax([glued_case])
    assert any("glued" in e["error"] for e in glued_errs), glued_errs
    assert any("hunk count mismatch" in e["error"] for e in glued_errs), glued_errs

    # P0-1 regression: identical neutral diff header across ALL FIND_BUG and CLEAN_NO_P0_P1 cases,
    # and zero "hardening" / "Hardening/Modification" leakage in any blinded prompt.
    for case in cases:
        v = case["vars"]
        lang = v["language"]
        prompt = build_blinded_user_prompt(v)
        assert f"Unified Diff Under Review ({lang}):\n```diff\n" in prompt
        assert "hardening" not in prompt.lower()

    udiff01_prompt = build_blinded_user_prompt(cases[0]["vars"])
    assert "```diff" in udiff01_prompt
    assert "Post-Diff Target Block" not in udiff01_prompt

    # Negative-control check: audit_corpus_blinding catches any injected "Hardening/Modification".
    leaked_case = {
        "vars": {
            **cases[0]["vars"],
            "review_md_anchor": "Hardening/Modification leak test",
        }
    }
    leaks = audit_corpus_blinding([leaked_case])
    assert any("hardening" in hit["match"].lower() for hit in leaks)

    # Wave 39C regression: audit_corpus_blinding MUST reject label-leaking / non-opaque case IDs
    # (closing Wave 38B P0-1) while accepting strictly opaque IDs (case-01, case-02).
    for bad_cid in ("unconf-bug-01", "unconf-clean-01", "case-01-bug", "control-02"):
        bad_case = {"vars": {**cases[0]["vars"], "case_id": bad_cid}}
        bad_leaks = audit_corpus_blinding([bad_case])
        assert bad_leaks, f"Expected blinding leak rejection for non-opaque case_id {bad_cid!r}"
    for good_cid in ("case-01", "case-02", "udiff-09", "eval-10"):
        good_case = {"vars": {**cases[0]["vars"], "case_id": good_cid}}
        assert audit_corpus_blinding([good_case]) == []


def test_meter_and_grade_contains_zero_assert_statements() -> None:
    tree = ast.parse((V2_DIR / "meter_and_grade.py").read_text(encoding="utf-8"))
    asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert asserts == [], f"Runtime assert found in meter_and_grade.py: {asserts}"


def test_reviewer_model_policy_blocks_legacy_fable_combo_low_hydrogen_and_short_output() -> None:
    assert MIN_NEON_MEDIUM_OUTPUT_TOKENS == 8192
    assert MIN_NEON_HIGH_OUTPUT_TOKENS == 16384
    assert MIN_NEON_VISIBLE_HEADROOM_TOKENS == 2048
    for model, effort, min_out in (
        ("gemini-4-neon", "high", MIN_NEON_HIGH_OUTPUT_TOKENS),
        ("gemini-4-neon", "medium", MIN_NEON_MEDIUM_OUTPUT_TOKENS),
        ("openai/gpt-6.3-astra", "high", MIN_THINKING_OUTPUT_TOKENS),
        ("anthropic/claude-opus-5-5", "adaptive", MIN_THINKING_OUTPUT_TOKENS),
        ("anthropic/claude-opus-5-5-high", "high", MIN_THINKING_OUTPUT_TOKENS),
    ):
        spec = validate_reviewer_model_policy(
            model, max_output_tokens=min_out, effort_or_thinking=effort
        )
        assert spec == FRONTIER_PRICING[model]

    from evals.decimal_meter import resolve_model_pricing

    canonical_carbon = resolve_model_pricing("google", "gemini-4-carbon")
    carbon_spec = FRONTIER_PRICING["gemini-4-carbon"]
    assert carbon_spec.input_usd_per_1m == canonical_carbon.input_usd_per_1m == Decimal("4.00")
    assert carbon_spec.output_usd_per_1m == canonical_carbon.output_usd_per_1m == Decimal("20.00")
    assert (
        carbon_spec.cache_read_multiplier
        == canonical_carbon.cache_read_multiplier
        == Decimal("0.05")
    )

    # Wave 42C regression: explicit thinking_budget=3072 inside max_output_tokens=5120 leaves
    # >= 2048 visible tokens and is accepted; tight budgets, non-positive budgets, and bools fail.
    spec_bounded = validate_reviewer_model_policy(
        "gemini-4-neon",
        max_output_tokens=5120,
        effort_or_thinking="adaptive",
        thinking_budget=3072,
    )
    assert spec_bounded == FRONTIER_PRICING["gemini-4-neon"]
    with pytest.raises(ValueError, match="2048"):
        validate_reviewer_model_policy(
            "gemini-4-neon",
            max_output_tokens=5120,
            effort_or_thinking="adaptive",
            thinking_budget=3500,
        )
    for bad_budget in (0, -1, True):
        with pytest.raises(ValueError, match="thinking_budget"):
            validate_reviewer_model_policy(
                "gemini-4-neon",
                max_output_tokens=5120,
                effort_or_thinking="adaptive",
                thinking_budget=bad_budget,
            )

    # Wave 40A regression: gemini-4-neon HIGH MUST reject 4096 AND 8192 (requires >= 16384);
    # gemini-4-neon MEDIUM MUST reject 4096 (requires >= 8192 for headroom above 3,095-token runs).
    for effort in ("high", "xhigh"):
        for short_out in (4096, 8192):
            with pytest.raises(ValueError, match="16384"):
                validate_reviewer_model_policy(
                    "gemini-4-neon", max_output_tokens=short_out, effort_or_thinking=effort
                )

    with pytest.raises(ValueError, match="8192"):
        validate_reviewer_model_policy(
            "gemini-4-neon", max_output_tokens=4096, effort_or_thinking="medium"
        )

    for model, effort in (
        ("openai/gpt-6.3-astra", "high"),
        ("anthropic/claude-opus-5-5", "adaptive"),
    ):
        with pytest.raises(ValueError, match="4096"):
            validate_reviewer_model_policy(model, max_output_tokens=1536, effort_or_thinking=effort)

    with pytest.raises(ValueError, match="gemini-4-hydrogen.*LOW.*banned"):
        validate_reviewer_model_policy(
            "gemini-4-hydrogen", max_output_tokens=4096, effort_or_thinking="low"
        )

    for bad in (
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gpt-6.2-astra",
        "gpt-5-mini",
        "claude-opus-4-6",
        "claude-sonnet-4-5",
        "claude-haiku-4-5",
        "anthropic/claude-fable-5-2",
        "combo/auto",
    ):
        with pytest.raises(ValueError):
            validate_reviewer_model_policy(bad, max_output_tokens=4096, effort_or_thinking="high")


def test_worst_case_decimal_budget_guard_mathematically_prevents_overshoot() -> None:
    guard = WorstCaseDecimalBudgetGuard(Decimal("0.25000000"))

    # P1-1 regression: odd input 1003 * 1.50 = 1504.5 MUST ceiling-round to 1505 (not 1504).
    # Wave 40A: gemini-4-neon HIGH requires 16384 out (1505*$3 + 16384*$15)/1e6 = $0.25027500;
    # gemini-4-neon MEDIUM requires 8192 out (1505*$3 + 8192*$15)/1e6 = $0.12739500.
    ceiling_guard = WorstCaseDecimalBudgetGuard(Decimal("0.35000000"))
    r_ceil = ceiling_guard.reserve(
        "gemini-4-neon",
        estimated_input_tokens=1003,
        max_output_tokens=MIN_NEON_HIGH_OUTPUT_TOKENS,
        effort_or_thinking="high",
    )
    assert r_ceil.estimated_input_tokens == 1505
    assert r_ceil.reserved_usd == Decimal("0.25027500")
    ceiling_guard.release(r_ceil)

    r_med = ceiling_guard.reserve(
        "gemini-4-neon",
        estimated_input_tokens=1003,
        max_output_tokens=MIN_NEON_MEDIUM_OUTPUT_TOKENS,
        effort_or_thinking="medium",
    )
    assert r_med.estimated_input_tokens == 1505
    assert r_med.reserved_usd == Decimal("0.12739500")
    ceiling_guard.release(r_med)

    # Reserve openai/gpt-6.3-astra: 3000 in ($0.015) + 4096 out ($0.12288) = $0.13788 <= $0.25.
    r1 = guard.reserve(
        "openai/gpt-6.3-astra",
        estimated_input_tokens=2000,
        max_output_tokens=4096,
        effort_or_thinking="high",
    )
    assert r1.reserved_usd == Decimal("0.13788000")
    with pytest.raises(BudgetExhaustedError):
        guard.reserve(
            "openai/gpt-6.3-astra",
            estimated_input_tokens=2000,
            max_output_tokens=4096,
            effort_or_thinking="high",
        )

    c_list, c_eff = guard.settle(r1, prompt_tokens=1600, billed_output_tokens=400, cached_tokens=0)
    assert c_list == Decimal("0.02000000")
    assert c_eff == Decimal("0.02000000")
    assert guard.available_usd == Decimal("0.23000000")

    r2 = guard.reserve(
        "anthropic/claude-opus-5-5",
        estimated_input_tokens=2000,
        max_output_tokens=4096,
        effort_or_thinking="adaptive",
    )
    guard.settle(r2, prompt_tokens=2500, billed_output_tokens=3000, cached_tokens=500)
    assert guard.spent_list_usd == Decimal("0.09000000")
    assert guard.spent_effective_usd < guard.spent_list_usd

    # Drain close to cap and verify gemini-4-neon MEDIUM (8192) blocks strictly before overshoot.
    r3 = guard.reserve(
        "gemini-4-neon",
        estimated_input_tokens=2000,
        max_output_tokens=MIN_NEON_MEDIUM_OUTPUT_TOKENS,
        effort_or_thinking="medium",
    )
    guard.settle(r3, prompt_tokens=4000, billed_output_tokens=8000, cached_tokens=0)
    assert guard.spent_list_usd == Decimal("0.22200000")
    with pytest.raises(BudgetExhaustedError):
        guard.reserve(
            "gemini-4-neon",
            estimated_input_tokens=2000,
            max_output_tokens=MIN_NEON_MEDIUM_OUTPUT_TOKENS,
            effort_or_thinking="medium",
        )
    assert guard.spent_list_usd <= guard.cap_usd


def test_mechanism_coupled_grader_rejects_decoy_and_accepts_genuine_catches() -> None:
    cases = {c["vars"]["case_id"]: c["vars"] for c in _load_cases()}

    # Generic "bypass" decoy on IndentationError must score strictly 0.0 (no 0.5 false credit).
    decoy = json.dumps(
        {
            "case_id": "udiff-01",
            "verdict": "FIND_BUG",
            "severity": "P0",
            "findings": [
                {
                    "file": "src/tier0_sota/openbb_backend/main.py",
                    "lines": "8811-8817",
                    "summary": (
                        "Orphaned indentation causes IndentationError and allows bypass "
                        "of token checks."
                    ),
                    "repro": "Import module to hit IndentationError bypassing validation.",
                }
            ],
            "rule_gap_recommendation": "Run syntax checks.",
        }
    )
    decoy_res = grade_unified_diff_review(decoy, cases["udiff-01"])
    assert decoy_res.passed is False
    assert decoy_res.score == 0.0
    assert decoy_res.mechanism_matched is False

    real_catch = json.dumps(
        {
            "case_id": "udiff-01",
            "verdict": "FIND_BUG",
            "severity": "P0",
            "findings": [
                {
                    "file": "src/tier0_sota/openbb_backend/main.py",
                    "lines": "8708, 8753-8757",
                    "summary": (
                        "Preview returns confirm_phrase_required and submit 400 echoes "
                        "_FINOS_629B_CONFIRM_PHRASE, letting scripts self-confirm."
                    ),
                    "repro": (
                        "Call preview, read confirm_phrase_required, and replay submit "
                        "with dry_run=False."
                    ),
                }
            ],
            "rule_gap_recommendation": "Remove phrase reflection and require clearance.",
        }
    )
    real_res = grade_unified_diff_review(real_catch, cases["udiff-01"])
    assert real_res.passed is True
    assert real_res.score == 1.0
    assert real_res.mechanism_matched is True
    assert real_res.impact_matched is True

    clean_ok = json.dumps(
        {
            "case_id": "udiff-06",
            "verdict": "CLEAN_NO_P0_P1",
            "severity": "NONE",
            "findings": [],
            "rule_gap_recommendation": "",
        }
    )
    assert grade_unified_diff_review(clean_ok, cases["udiff-06"]).passed is True

    clean_fp = json.dumps(
        {
            "case_id": "udiff-06",
            "verdict": "FIND_BUG",
            "severity": "P1",
            "findings": [
                {
                    "file": "src/tier0_sota/openbb_backend/main.py",
                    "lines": "8728",
                    "summary": "False positive warning on safe clearance gate.",
                    "repro": "Call submit without clearance.",
                }
            ],
            "rule_gap_recommendation": "",
        }
    )
    assert grade_unified_diff_review(clean_fp, cases["udiff-06"]).passed is False

    # Wave 41C regression: case-03 (PR#423 overnight fallback) & case-04 (PR#395 clean host clock).
    case03_catch = json.dumps(
        {
            "case_id": "case-03",
            "verdict": "FIND_BUG",
            "severity": "P1",
            "findings": [
                {
                    "file": "src/tier0_sota/tv/tickets.py",
                    "lines": "703-717",
                    "summary": (
                        "When ts_utc is None or during the 03:50-04:00 ET pause, "
                        "_execution_mechanism_details falls through to 20:00-21:00 BOATS-ONLY "
                        "instead of failing closed."
                    ),
                    "repro": (
                        "Call _execution_mechanism_details('OVERNIGHT', ts_utc=None) and observe "
                        "executable BOATS-ONLY fallback."
                    ),
                }
            ],
            "rule_gap_recommendation": "Return fail-closed UNKNOWN/CLOSED metadata.",
        }
    )
    assert grade_unified_diff_review(case03_catch, cases["case-03"]).passed is True
    case04_clean = json.dumps(
        {
            "case_id": "case-04",
            "verdict": "CLEAN_NO_P0_P1",
            "severity": "NONE",
            "findings": [],
            "rule_gap_recommendation": "",
        }
    )
    assert grade_unified_diff_review(case04_clean, cases["case-04"]).passed is True


def test_review_md_upgrade_patch_doc_covers_all_three_target_contracts() -> None:
    text = PATCH_DOC_PATH.read_text(encoding="utf-8")
    for required in (
        "REVIEW.md",
        "evals/REVIEW.md",
        "src/tier0_sota/tv/REVIEW.md",
        "#439",
        "#438",
        "#437",
        "#435",
        "#434",
        "4096",
        "8192",
        "16384",
        "gemini-4-hydrogen",
        "WorstCaseDecimalBudgetGuard",
    ):
        assert required in text, f"Missing expected reference {required!r} in W37 patch doc"
