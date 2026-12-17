"""Wave 37C unified-diff /eval-builder corpus, Decimal meter, and mechanism-coupled grader."""

from __future__ import annotations

from evals.pr_review_eval_v2.meter_and_grade import (
    FRONTIER_PRICING,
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
    "FRONTIER_PRICING",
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
