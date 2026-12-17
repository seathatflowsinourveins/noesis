"""Wave 37C unified-diff /eval-builder corpus, Decimal meter, and mechanism-coupled grader."""

from __future__ import annotations

from evals.pr_review_eval_v2.meter_and_grade import (
    CASE_ID_OPAQUE_RE,
    CASE_ID_VERDICT_LEAK_RE,
    FRONTIER_PRICING,
    MIN_NEON_HIGH_OUTPUT_TOKENS,
    MIN_NEON_MEDIUM_OUTPUT_TOKENS,
    MIN_NEON_VISIBLE_HEADROOM_TOKENS,
    MIN_THINKING_OUTPUT_TOKENS,
    UNIFIED_DIFF_SYSTEM_PROMPT,
    BudgetExhaustedError,
    BudgetReservation,
    GradeResult,
    ModelPricingSpec,
    WorstCaseDecimalBudgetGuard,
    audit_corpus_blinding,
    build_blinded_user_prompt,
    grade_unified_diff_review,
    validate_corpus_syntax,
    validate_reviewer_model_policy,
)

__all__ = [
    "CASE_ID_OPAQUE_RE",
    "CASE_ID_VERDICT_LEAK_RE",
    "FRONTIER_PRICING",
    "MIN_NEON_HIGH_OUTPUT_TOKENS",
    "MIN_NEON_MEDIUM_OUTPUT_TOKENS",
    "MIN_NEON_VISIBLE_HEADROOM_TOKENS",
    "MIN_THINKING_OUTPUT_TOKENS",
    "UNIFIED_DIFF_SYSTEM_PROMPT",
    "BudgetExhaustedError",
    "BudgetReservation",
    "GradeResult",
    "ModelPricingSpec",
    "WorstCaseDecimalBudgetGuard",
    "audit_corpus_blinding",
    "build_blinded_user_prompt",
    "grade_unified_diff_review",
    "validate_corpus_syntax",
    "validate_reviewer_model_policy",
]
