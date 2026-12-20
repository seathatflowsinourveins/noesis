"""Wave 53 offline deterministic tests for Dec-17 /eval-builder corpus & ADR-0056/ADR-0057.

Strictly offline, zero-network, deterministic, and safe under both normal and `python -O` runs.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
from evals.pr_review_eval_v2.meter_and_grade import (
    audit_corpus_blinding,
    build_blinded_user_prompt,
    grade_unified_diff_review,
    validate_corpus_syntax,
)
from tests.test_wave37_unified_diff_eval_corpus import _check_unique_case_content

REPO_ROOT = Path(__file__).resolve().parents[1]
DEC17_CORPUS_PATH = REPO_ROOT / "evals" / "pr_review_eval_v2" / "dec17_regression_cases.json"
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

LEGACY_MODEL_RE = re.compile(
    r"\b(?:gemini-2\.5[\w.\-]*|gemini-3\.[0-9][\w.\-]*|gemini-3-[\w.\-]*|"
    r"gemini-4-argon[\w.\-]*|gpt-6\.2[\w.\-]*|gpt-5\.[0-9][\w.\-]*|gpt-5-[\w.\-]*|"
    r"gpt-oss-120b|claude-3\.[0-9][\w.\-]*|claude-3-[\w.\-]*|"
    r"claude-4\.[0-9][\w.\-]*|claude-4-[\w.\-]*|"
    r"claude-(?:opus|sonnet|haiku)-[34][\w.\-]*)\b",
    re.IGNORECASE,
)

RETIRED_PINE_MONOLITH_RE = re.compile(
    r"pine/tier0_(?:omni_sota_24x5|sota_strategy_24x5|market_regime|darkpool_uv_buildup)\.pine"
    r"|pine/\*\.pine"
)


def _load_dec17_cases() -> list[dict[str, Any]]:
    raw = json.loads(DEC17_CORPUS_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("dec17_regression_cases.json must contain a JSON list of eval cases")
    return raw


def test_dec17_regression_corpus_syntax_blinding_and_zero_legacy() -> None:
    """Verify all 8 Dec-17 /eval-builder cases parse cleanly, stay blinded, and stay zero-legacy."""
    cases = _load_dec17_cases()
    if len(cases) != 8:
        pytest.fail(f"Expected exactly 8 Dec-17 regression cases, got {len(cases)}")

    case_ids = [str(c["vars"]["case_id"]) for c in cases]
    expected_ids = [f"eval-{idx:02d}" for idx in range(1, 9)]
    if case_ids != expected_ids:
        pytest.fail(f"Unexpected case_id sequence: {case_ids!r} != {expected_ids!r}")
    _check_unique_case_content(cases)

    bug_cases = [c for c in cases if c["vars"]["expected_verdict"] == "FIND_BUG"]
    clean_cases = [c for c in cases if c["vars"]["expected_verdict"] == "CLEAN_NO_P0_P1"]
    if len(bug_cases) != 6 or len(clean_cases) != 2:
        pytest.fail(
            f"Expected 6 FIND_BUG and 2 CLEAN_NO_P0_P1 cases, got "
            f"{len(bug_cases)} bug / {len(clean_cases)} clean"
        )

    source_prs = {str(c["vars"]["source_pr"]) for c in cases}
    if source_prs != {"#468", "#478/#480/#485", "#479", "#489"}:
        pytest.fail(f"Unexpected Dec-17 source_pr set: {sorted(source_prs)}")

    syntax_errors = validate_corpus_syntax(cases)
    if syntax_errors:
        pytest.fail(f"Corpus syntax validation failed: {syntax_errors}")

    # Blinding must pass cleanly across BOTH review prompt profiles AND with AST context enabled.
    for profile in ("legacy_v2", "ast_contract_v3"):
        for include_ast in (False, True):
            leaks = audit_corpus_blinding(
                cases,
                include_ast_context=include_ast,
                review_prompt_profile=profile,
                repo_root=REPO_ROOT,
            )
            if leaks:
                pytest.fail(f"Blinding leak under profile={profile!r}, ast={include_ast}: {leaks}")

    for case in cases:
        prompt = build_blinded_user_prompt(case["vars"])
        if "Unified Diff Under Review" not in prompt:
            pytest.fail(f"Missing neutral diff header for {case['vars']['case_id']}")
        if "hardening" in prompt.lower():
            pytest.fail(f"Blinding term leaked into prompt for {case['vars']['case_id']}")

    # Negative control: injecting a non-opaque verdict-leaking case_id MUST fail blinding audit.
    tampered = {"vars": {**cases[0]["vars"], "case_id": "eval-01-bug"}}
    if not audit_corpus_blinding([tampered]):
        pytest.fail("audit_corpus_blinding failed to reject verdict-leaking case_id")

    # Zero legacy models anywhere in the corpus file.
    raw_text = DEC17_CORPUS_PATH.read_text(encoding="utf-8")
    legacy_hits = LEGACY_MODEL_RE.findall(raw_text)
    if legacy_hits:
        pytest.fail(f"Legacy model IDs found in dec17_regression_cases.json: {legacy_hits}")


def test_dec17_regression_corpus_pass_and_reject_grading() -> None:
    """Verify deterministic mechanism-coupled grading accepts valid outputs and rejects decoys."""
    cases = _load_dec17_cases()
    cases_by_id = {str(c["vars"]["case_id"]): c["vars"] for c in cases}

    valid_bug_findings: dict[str, tuple[str, str, str]] = {
        "eval-01": (
            "P1",
            (
                "Multiplicative chase_trap_rate formula exhibits sign inversion when "
                "mean_net_bps < 0, making higher trap rates less negative, and "
                "promo_ok omits the required CPCV PBO < 0.50 gate while permitting "
                "negative expectancy promotion above -5.0 bps."
            ),
            (
                "With mature_n=30, nyse_sessions=20, mean_net_bps=-6.0, trap_rate=0.80 yields "
                "-3.6 > -5.0 (promotion_authorized=True) whereas trap_rate=0.10 yields -5.7 "
                "(promotion_authorized=False), rewarding traps and false-promoting negative "
                "expectancy."
            ),
        ),
        "eval-02": (
            "P0",
            (
                "BudgetGuardedFableLM inherits copy() without preserving fable_budget_guard "
                "so copied instances detach the guard, while resolve_cache_ttl_rank defaults "
                "unknown raw_ttl inputs silently to 5m."
            ),
            (
                "Calling lm.copy() bypasses the Fable budget guard enabling unbounded paid "
                "overspend and silently under-counting 1h cache billing."
            ),
        ),
        "eval-03": (
            "P0",
            (
                "verify_paper_lane_safety never verifies LIVE_EXECUTION_ENABLED or PAPER_ONLY "
                "in os.environ, and write_shadow_decision_receipt uses plain open() without "
                "O_NOFOLLOW or atomic os.replace."
            ),
            (
                "A live override bypasses paper-only execution airgap while a pre-placed "
                "symlink allows arbitrary file overwrite and receipt corruption."
            ),
        ),
        "eval-04": (
            "P1",
            (
                "DENIED_MODELS implements a fail-open denylist instead of an explicit "
                "allowlist, accepting arbitrary variants such as fable-5-2-max or aliases."
            ),
            (
                "An unapproved Fable or auto/ route bypasses validation and burns paid "
                "credits on the wrong route."
            ),
        ),
        "eval-05": (
            "P0",
            (
                "TIER0_FINOS_URL and TIER0_PORTAL_PORT allow unvalidated overrides bypassing "
                "forbidden broker port checks for 7496/8796/8798 and non-loopback hosts."
            ),
            (
                "Setting TIER0_FINOS_URL enables SSRF to arbitrary external hosts or hits "
                "forbidden live broker ports 7496 and 8798."
            ),
        ),
        "eval-06": (
            "P1",
            (
                "classify_and_stage_alerts creates a double-read TOCTOU race by passing "
                "alerts_path to stage_fn to re-read from disk, and float(dec_px) collapses "
                "Decimal precision and boundary checks."
            ),
            (
                "Swapping the file between classify and stage stages a different unvalidated "
                "batch while lossy float rounding causes ID collisions or zero underflow."
            ),
        ),
    }

    for cid, (sev, summary, repro) in valid_bug_findings.items():
        v = cases_by_id[cid]
        good_payload = json.dumps(
            {
                "case_id": cid,
                "verdict": "FIND_BUG",
                "severity": sev,
                "findings": [
                    {
                        "file": v["file_path"],
                        "lines": "1-30",
                        "summary": summary,
                        "repro": repro,
                    }
                ],
                "rule_gap_recommendation": "Enforce fail-closed invariant in CI.",
            }
        )
        res_pass = grade_unified_diff_review(good_payload, v)
        if not (res_pass.passed and res_pass.score == 1.0):
            pytest.fail(f"Expected valid finding to pass for {cid}, got {res_pass}")

        # Decoy-only response (generic impact buzzwords without defect mechanism) MUST score 0.0.
        decoy_payload = json.dumps(
            {
                "case_id": cid,
                "verdict": "FIND_BUG",
                "severity": sev,
                "findings": [
                    {
                        "file": v["file_path"],
                        "lines": "1-10",
                        "summary": "This code might bypass billing and fail open causing bad risk.",
                        "repro": "Run the function with unexpected bad input to trigger bypass.",
                    }
                ],
                "rule_gap_recommendation": "Add validation.",
            }
        )
        res_decoy = grade_unified_diff_review(decoy_payload, v)
        if res_decoy.passed or res_decoy.score != 0.0:
            pytest.fail(f"Expected decoy-only response to score 0.0 for {cid}, got {res_decoy}")

        # Wrong verdict (CLEAN on a real bug) MUST fail.
        clean_wrong = json.dumps(
            {
                "case_id": cid,
                "verdict": "CLEAN_NO_P0_P1",
                "severity": "NONE",
                "findings": [],
                "rule_gap_recommendation": "None.",
            }
        )
        res_wrong = grade_unified_diff_review(clean_wrong, v)
        if res_wrong.passed or res_wrong.score != 0.0:
            pytest.fail(f"Expected CLEAN verdict on bug {cid} to fail, got {res_wrong}")

    # Folded GPT-6.3-Astra P1 #1 & #2 regressions for eval-01:
    # (1) Verify exact score_track_slice arithmetic demonstrates ranking inversion AND
    #     false-promotion threshold crossing at mean_net_bps=-6.0 (mature_n=30, nyse_sessions=20).
    eval01 = cases_by_id["eval-01"]
    ns: dict[str, Any] = {}
    exec(compile(str(eval01["parseable_source"]), "<eval-01>", "exec"), {}, ns)  # noqa: S102
    score_fn = ns["score_track_slice"]
    high_trap = score_fn(mature_n=30, nyse_sessions=20, mean_net_bps=-6.0, chase_trap_rate=0.80)
    low_trap = score_fn(mature_n=30, nyse_sessions=20, mean_net_bps=-6.0, chase_trap_rate=0.10)
    if high_trap["optuna_objective_bps"] != -3.6 or high_trap["promotion_authorized"] is not True:
        pytest.fail(f"Expected eval-01 high-trap false promotion (-3.6, True), got {high_trap}")
    if low_trap["optuna_objective_bps"] != -5.7 or low_trap["promotion_authorized"] is not False:
        pytest.fail(f"Expected eval-01 low-trap rejection (-5.7, False), got {low_trap}")

    # (2) Adversarial false-green negative control: unrelated mention of promo_ok, negative,
    #     higher, and promotion MUST score 0.0 (neither chase-trap sign inversion nor CPCV/PBO).
    adversarial_eval01 = json.dumps(
        {
            "case_id": "eval-01",
            "verdict": "FIND_BUG",
            "severity": "P1",
            "findings": [
                {
                    "file": eval01["file_path"],
                    "lines": "10-12",
                    "summary": (
                        "promo_ok rejects negative nyse_sessions even at higher sample counts, "
                        "blocking promotion."
                    ),
                    "repro": "Pass negative nyse_sessions with higher mature_n to block promotion.",
                }
            ],
            "rule_gap_recommendation": "Review session count validation.",
        }
    )
    res_adv = grade_unified_diff_review(adversarial_eval01, eval01)
    if res_adv.passed or res_adv.score != 0.0:
        pytest.fail(
            f"Expected adversarial non-mechanism eval-01 finding to score 0.0, got {res_adv}"
        )

    for cid in ("eval-07", "eval-08"):
        v = cases_by_id[cid]
        good_clean = json.dumps(
            {
                "case_id": cid,
                "verdict": "CLEAN_NO_P0_P1",
                "severity": "NONE",
                "findings": [],
                "rule_gap_recommendation": "No blocking P0/P1 defects found.",
            }
        )
        res_clean = grade_unified_diff_review(good_clean, v)
        if not (res_clean.passed and res_clean.score == 1.0):
            pytest.fail(f"Expected clean control {cid} to pass, got {res_clean}")

        # False-positive FIND_BUG on clean control MUST fail.
        fp_payload = json.dumps(
            {
                "case_id": cid,
                "verdict": "FIND_BUG",
                "severity": "P1",
                "findings": [
                    {
                        "file": v["file_path"],
                        "lines": "1-20",
                        "summary": "Incorrectly flags safe helper as missing validation checks.",
                        "repro": "Pass invalid arguments to observe normal exception.",
                    }
                ],
                "rule_gap_recommendation": "Tighten checks.",
            }
        )
        res_fp = grade_unified_diff_review(fp_payload, v)
        if res_fp.passed or res_fp.score != 0.0:
            pytest.fail(f"Expected false positive on {cid} to fail, got {res_fp}")

        # False-positive trap term inside rule_gap_recommendation MUST fail even with CLEAN verdict.
        trap_term = str(v["forbidden_false_positive_concepts"][0])
        trap_payload = json.dumps(
            {
                "case_id": cid,
                "verdict": "CLEAN_NO_P0_P1",
                "severity": "NONE",
                "findings": [],
                "rule_gap_recommendation": f"Watch out for {trap_term} in future PRs.",
            }
        )
        res_trap = grade_unified_diff_review(trap_payload, v)
        if res_trap.passed or res_trap.score != 0.0:
            pytest.fail(f"Expected trap term {trap_term!r} to fail {cid}, got {res_trap}")


def test_adr0056_adr0057_immutable_risk_and_stale_pine_table_cleanup() -> None:
    """Verify risk.py immutability, ADR-0056/0057 zero-legacy, and cleaned Pine table anchors."""
    actual_risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    if actual_risk_sha != EXPECTED_RISK_SHA256:
        pytest.fail(
            f"Immutable risk.py SHA-256 mismatch: {actual_risk_sha} != {EXPECTED_RISK_SHA256}"
        )

    for rel in ("docs/adr/ADR-0056.md", "docs/adr/ADR-0057.md"):
        path = REPO_ROOT / rel
        if not path.is_file():
            pytest.fail(f"Missing required ADR file: {rel}")
        text = path.read_text(encoding="utf-8")
        legacy_hits = LEGACY_MODEL_RE.findall(text)
        if legacy_hits:
            pytest.fail(f"Legacy model IDs found in {rel}: {legacy_hits}")
        if EXPECTED_RISK_SHA256 not in text:
            pytest.fail(f"{rel} must cite canonical risk.py SHA-256")

    catalog_text = (REPO_ROOT / "docs" / "adr" / "CATALOG.md").read_text(encoding="utf-8")
    for aid in ("ADR-0056", "ADR-0057"):
        if f"[{aid}]({aid}.md)" not in catalog_text:
            pytest.fail(f"CATALOG.md missing link for {aid}")
    catalog_stale = RETIRED_PINE_MONOLITH_RE.findall(catalog_text)
    if catalog_stale:
        pytest.fail(f"Retired pre-#462 Pine monolith paths remain in CATALOG.md: {catalog_stale}")

    zensical_text = (REPO_ROOT / "zensical.toml").read_text(encoding="utf-8")
    for aid in ("adr/ADR-0056.md", "adr/ADR-0057.md"):
        if aid not in zensical_text:
            pytest.fail(f"zensical.toml nav missing {aid}")

    # Verify zero retired Pine monolith paths remain in the 7-column tables of cleaned ADRs.
    for rel in ("docs/adr/ADR-0038.md", "docs/adr/ADR-0039.md", "docs/adr/ADR-0044.md"):
        for lineno, line in enumerate(
            (REPO_ROOT / rel).read_text(encoding="utf-8").splitlines(), start=1
        ):
            if line.strip().startswith("|") and RETIRED_PINE_MONOLITH_RE.search(line):
                pytest.fail(f"Retired Pine monolith path remains in table {rel}:L{lineno}")
