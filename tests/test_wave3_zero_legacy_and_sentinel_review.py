"""Wave 3 additive verification for post-#429 active legacy model purge & Sentinel REVIEW.md."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

from evals import catalyst_research_eval, edgar_catalyst_workflow, prompt_cache_bank
from scripts import run_promptfoo_live

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RISK_KERNEL_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

LEGACY_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "claude-sonnet-4-5-20250929",
    "gpt-5-mini",
)


def test_active_off_hot_path_defaults_are_dec2026_frontier() -> None:
    """All active programmatic defaults use Dec-2026 frontier models (zero active legacy models)."""
    assert edgar_catalyst_workflow.DEFAULT_GOOGLE_MODEL_ID == "gemini-4-hydrogen"
    assert edgar_catalyst_workflow.FRONTIER_GOOGLE_MODEL_ID == "gemini-4-neon"
    assert edgar_catalyst_workflow.DEFAULT_MODEL_ID == "claude-opus-5-6"
    assert run_promptfoo_live.DEFAULT_MODEL_ID == "claude-opus-5-6"
    assert run_promptfoo_live.DEFAULT_GOOGLE_MODEL_ID == "gemini-4-hydrogen"
    assert run_promptfoo_live.FRONTIER_GOOGLE_MODEL_ID == "gemini-4-neon"
    assert "gemini-4-hydrogen" in run_promptfoo_live.DEFAULT_GOOGLE_LIVE_CONFIGS_BY_MODEL
    assert "gemini-4-neon" in run_promptfoo_live.DEFAULT_GOOGLE_LIVE_CONFIGS_BY_MODEL
    assert "gemini-3.5-flash-lite" not in run_promptfoo_live.DEFAULT_GOOGLE_LIVE_CONFIGS_BY_MODEL
    assert "gemini-3.8-flash" not in run_promptfoo_live.DEFAULT_GOOGLE_LIVE_CONFIGS_BY_MODEL

    cat_sig = inspect.signature(catalyst_research_eval.build_cached_sec_catalyst_rubric_batch)
    assert cat_sig.parameters["anthropic_model"].default == "claude-opus-5-6"
    assert cat_sig.parameters["openai_model"].default == "gpt-6.3-astra"

    pcb_sig = inspect.signature(prompt_cache_bank.build_sec_dilution_catalyst_workload)
    assert pcb_sig.parameters["anthropic_model"].default == "claude-opus-5-6"
    assert pcb_sig.parameters["openai_model"].default == "gpt-6.3-astra"

    live_yaml = (REPO_ROOT / "evals/promptfoo_live/promptfooconfig.live.yaml").read_text(
        encoding="utf-8"
    )
    assert "id: google:gemini-4-hydrogen" in live_yaml
    assert "maxOutputTokens: 5120" in live_yaml
    assert "thinkingBudget: 3072" in live_yaml
    assert "thinkingLevel:" not in live_yaml
    for legacy in LEGACY_MODELS:
        assert legacy not in live_yaml


def test_sentinel_review_md_and_risk_kernel_immutability() -> None:
    """REVIEW.md codifies Sentinel rubric, Decisive->Cautious ordering, and immutable risk.py."""
    risk_sha = hashlib.sha256((REPO_ROOT / "src/tier0_sota/risk.py").read_bytes()).hexdigest()
    assert risk_sha == EXPECTED_RISK_KERNEL_SHA256

    review = (REPO_ROOT / "REVIEW.md").read_text(encoding="utf-8")
    assert "## Adversarial Sentinel Rubric & Decisive->Cautious Cross-Family Ordering" in review
    assert EXPECTED_RISK_KERNEL_SHA256 in review
    assert "author_family != reviewer_family" in review
    assert "Required `protect-main.json` Merge Checks" in review or (
        "Deterministic `protect-main.json` Merge Checks" in review
    )
