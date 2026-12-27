"""Head-policy OPA verification for policy/causal_promotion.rego (L11-T1 / ADR-0062).

Closes Review 06 P2-1 without weakening `.github/workflows/policy-gate.yml` or
`policy/live_surface.rego`: executes `opa check --strict`, `opa fmt -d`,
`opa test --fail-on-empty --strict-builtin-errors`, and direct `opa eval`
positive/negative JSON fixtures (including authentic Draft 2020-12
`UnifiedSotaBacktestManifestV2` pairs and all six P1 counterexamples) inside
regular CI pytest shards.
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml
from tests.test_gate1_fail_closed_and_manifest_v2 import _build_full_manifest_v2_payload

from tier0_sota.provenance import (
    EXPECTED_RISK_SHA256,
    PREWALL_FIT_MAX_UTC_NS,
    PREWALL_WALL_UTC_NS,
    build_unified_sota_backtest_manifest_v2,
    compute_unified_manifest_v2_sha256,
    load_unified_sota_backtest_manifest_v2_schema,
    validate_unified_sota_backtest_manifest_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = REPO_ROOT / "policy"
CAUSAL_POLICY = POLICY_DIR / "causal_promotion.rego"

EVAL_UTC_NS = 1_798_315_200_000_000_000  # 2026-12-26T20:00:00Z
FUTURE_DEC27_NS = 1_798_400_000_000_000_000  # 2026-12-27T19:33:20Z (Review 06 P1-6)
SEC_ACCEPTED_NS = 1_790_863_200_000_000_000  # 2026-10-01T14:00:00Z (10:00:00 ET)
SEC_LAG_NS = 90_000_000_000  # 90 s measured dissemination lag
SEC_OBSERVED_NS = SEC_ACCEPTED_NS + SEC_LAG_NS  # 2026-10-01T14:01:30Z (10:01:30 ET)
PREREG_REG_NS = 1_792_503_000_000_000_000  # 2026-10-20T13:30:00Z
FORWARD_START_NS = 1_792_589_400_000_000_000  # 2026-10-21T13:30:00Z
FORWARD_END_NS = 1_795_208_400_000_000_000  # 2026-11-20T21:00:00Z
FIRST_DEC_NS = 1_793_629_800_000_000_000  # 2026-11-02T14:30:00Z
LAST_DEC_NS = 1_798_058_700_000_000_000  # 2026-12-23T20:45:00Z
HORIZON_NS = 900_000_000_000  # 15m label horizon

SPA_ARMS: list[str] = ["arm_a", "arm_b", "arm_c", "arm_d", "loser_arm", "primary"]


def _require_opa() -> str:
    opa = shutil.which("opa")
    assert opa is not None, (
        "Pinned OPA binary is required on PATH to test policy/causal_promotion.rego "
        "(install via `mise install --locked opa`)"
    )
    return opa


def _run_opa(*args: str, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    opa = _require_opa()
    return subprocess.run(
        [opa, *args],
        cwd=REPO_ROOT,
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _eval_causal_policy(payload: dict[str, Any]) -> tuple[bool, set[str]]:
    proc = _run_opa(
        "eval",
        "--strict-builtin-errors",
        "--format",
        "json",
        "--data",
        str(CAUSAL_POLICY),
        "--stdin-input",
        '{"admit": data.causal_promotion.admit, "deny": data.causal_promotion.deny}',
        stdin_text=json.dumps(payload),
    )
    assert proc.returncode == 0, f"opa eval failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    parsed = json.loads(proc.stdout)
    value = parsed["result"][0]["expressions"][0]["value"]
    admit = value["admit"]
    deny_list = value["deny"]
    assert isinstance(admit, bool)
    assert isinstance(deny_list, list)
    return admit, set(deny_list)


def _prepare_causal_v2_manifest(
    *,
    window: str,
    refit_per_fold: bool,
    parent_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    raw = _build_full_manifest_v2_payload(
        window=window,
        synthetic=False,
        parent_manifest_sha256=parent_manifest_sha256,
    )
    for direction in ("LONG", "SHORT", "COMBINED"):
        cpcv = raw["legs"]["primary"][direction]["cpcv"]
        cpcv["refit_per_fold"] = refit_per_fold
        cpcv["params_fitted"] = ["threshold_z"] if refit_per_fold else []
        cpcv["label_horizon_ns"] = HORIZON_NS
        cpcv["purge_min_ns"] = HORIZON_NS
        cpcv["embargo_min_ns"] = HORIZON_NS
    # Include a second fully eligible strategy so top-level promotion_eligible can stay True
    # while mutating the selected strategy ("primary") in P1-4 negative tests.
    raw["legs"]["other_winner"] = copy.deepcopy(raw["legs"]["primary"])
    built = build_unified_sota_backtest_manifest_v2(raw)
    validate_unified_sota_backtest_manifest_v2(built)
    validator = jsonschema.Draft202012Validator(load_unified_sota_backtest_manifest_v2_schema())
    schema_errors = list(validator.iter_errors(built))
    assert schema_errors == [], [e.message for e in schema_errors[:5]]
    return built


def _build_admission(
    fit: dict[str, Any],
    holdout: dict[str, Any],
    *,
    holdout_custody: dict[str, Any],
) -> dict[str, Any]:
    return {
        "evaluation_utc_ns": EVAL_UTC_NS,
        "kind": "primary",
        "selected_strategy_id": "primary",
        "active_legs": ["LONG", "SHORT"],
        "target_lane": "paper",
        "risk_kernel_sha256": EXPECTED_RISK_SHA256,
        "live_execution_enabled": False,
        "preregistered_spa_arms": list(SPA_ARMS),
        "declared_spa_arms": list(SPA_ARMS),
        "holdout_custody": holdout_custody,
        "manifest_seals": {
            "fit": {
                "schema_draft_2020_12_valid": True,
                "provenance_v2_validated": True,
                "verified_canonical_sha256": fit["manifest_sha256"],
            },
            "holdout": {
                "schema_draft_2020_12_valid": True,
                "provenance_v2_validated": True,
                "verified_canonical_sha256": holdout["manifest_sha256"],
            },
        },
        "sec_clock": {
            "clock_mode": "observed_public_dissemination",
            "raw_acceptance_as_public_forbidden": True,
            "mef_and_pos_462b_exceptions_handled": True,
            "zero_pre_dissemination_reads": True,
            "accepted_ts_ns": SEC_ACCEPTED_NS,
            "dissemination_lag_ns": SEC_LAG_NS,
            "observed_public_ts_ns": SEC_OBSERVED_NS,
        },
        "finra_vintage": "first-seen",
        "ats_weekly_role": "context",
        "corporate_actions_key": "knowledge-time",
        "delisted_coverage": {
            "vendor_delisted_availability_ratio": 0.96,
            "backtest_universe_delisted_coverage_ratio": 0.96,
            "delisting_returns_imputed_or_observed": True,
        },
        "cpcv_causality": {
            "chronological_train_strictly_before_test": True,
            "symmetric_future_train_folds_forbidden": True,
            "pbo_date_aligned_et": True,
        },
        "prospective": {
            "prereg_registered_ns": PREREG_REG_NS,
            "first_decision_ts_ns": FIRST_DEC_NS,
            "last_decision_ts_ns": LAST_DEC_NS,
            "prereg_sha256": fit["prereg_sha256"],
            "decision_ledger_sha256": "1" * 64,
            "receipt_bundle_sha256": "2" * 64,
            "long_trades": 48,
            "short_trades": 48,
            "all_six_gates_passed": True,
            "excess_return_mean_positive": True,
            "unbound_rows_excluded": True,
        },
        "owner_confirmed_out_of_band": True,
    }


def _reseal_doc(doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    out["fit"]["manifest_sha256"] = compute_unified_manifest_v2_sha256(out["fit"])
    out["holdout"]["parent_manifest_sha256"] = out["fit"]["manifest_sha256"]
    out["holdout"]["manifest_sha256"] = compute_unified_manifest_v2_sha256(out["holdout"])
    out["admission"]["manifest_seals"]["fit"]["verified_canonical_sha256"] = out["fit"][
        "manifest_sha256"
    ]
    out["admission"]["manifest_seals"]["holdout"]["verified_canonical_sha256"] = out["holdout"][
        "manifest_sha256"
    ]
    return out


@pytest.fixture(scope="module")
def good_v2_bundle() -> dict[str, Any]:
    """Authentic Draft 2020-12 FIT + HOLDOUT manifest v2 pair with valid admission."""
    fit = _prepare_causal_v2_manifest(window="FIT", refit_per_fold=True)
    holdout = _prepare_causal_v2_manifest(
        window="HOLDOUT",
        refit_per_fold=False,
        parent_manifest_sha256=fit["manifest_sha256"],
    )
    custody = {
        "mode": "preserved_sealed_october",
        "new_october_reads": 0,
        "derivative_october_testing": False,
    }
    return {
        "fit": fit,
        "holdout": holdout,
        "admission": _build_admission(fit, holdout, holdout_custody=custody),
    }


def test_opa_strict_check_format_and_policy_suite() -> None:
    """Run strict OPA syntax, formatting, and full Rego unit test suite on HEAD policy/."""
    chk = _run_opa("check", "--strict", "policy/")
    assert chk.returncode == 0, chk.stdout + chk.stderr

    fmt = _run_opa("fmt", "-d", "policy/")
    assert fmt.returncode == 0 and fmt.stdout == "", fmt.stdout + fmt.stderr

    tst = _run_opa("test", "--fail-on-empty", "--strict-builtin-errors", "policy/")
    assert tst.returncode == 0, tst.stdout + tst.stderr
    assert "PASS:" in tst.stdout


def test_real_v2_manifest_pair_admits_preserved_sealed_october(
    good_v2_bundle: dict[str, Any],
) -> None:
    """Authentic Draft 2020-12 FIT + sealed October HOLDOUT manifests admit cleanly."""
    admit, denials = _eval_causal_policy(good_v2_bundle)
    assert admit is True, sorted(denials)
    assert denials == set()


def test_superseded_non_overlapping_forward_window_admits(
    good_v2_bundle: dict[str, Any],
) -> None:
    """Formally superseded non-overlapping forward window with dual-custodian sign-off admits."""
    doc = copy.deepcopy(good_v2_bundle)
    fwd = doc["holdout"]
    fwd["schema_version"] = "tier0.forward-eval-manifest.v1"
    fwd["window"] = "FORWARD_EVAL"
    fwd["holdout_rows_accessed"] = 0
    fwd["window_start_ns"] = FORWARD_START_NS
    fwd["max_input_ts_ns"] = FORWARD_END_NS
    fwd["max_label_end_ns"] = FORWARD_END_NS
    doc["admission"]["holdout_custody"] = {
        "mode": "superseded_forward_window",
        "superseding_adr_id": "ADR-0099",
        "superseding_adr_status": "accepted",
        "new_october_reads": 0,
        "derivative_october_testing": False,
        "dual_custodian_signoff": [
            {
                "custodian_id": "noesis-owner",
                "signed_at_ns": 1_798_300_000_000_000_000,
                "attestation_sha256": "3" * 64,
            },
            {
                "custodian_id": "independent-sentinel",
                "signed_at_ns": 1_798_305_000_000_000_000,
                "attestation_sha256": "4" * 64,
            },
        ],
    }
    doc = _reseal_doc(doc)
    admit, denials = _eval_causal_policy(doc)
    assert admit is True, sorted(denials)
    assert denials == set()


def test_p1_1_holdout_leakage_and_refit_boundary_denied(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P1-1: Refuse HOLDOUT refit, FIT non-refit, October reuse, and invalid supersession."""
    # HOLDOUT refit_per_fold=True MUST be denied (refitting restricted to FIT <= 2026-10-01).
    bad_holdout_refit = copy.deepcopy(good_v2_bundle)
    bad_holdout_refit["holdout"]["legs"]["primary"]["LONG"]["cpcv"]["refit_per_fold"] = True
    admit, denials = _eval_causal_policy(_reseal_doc(bad_holdout_refit))
    assert admit is False
    assert "holdout LONG: CPCV must not refit per fold outside FIT <= 2026-10-01" in denials

    # FIT refit_per_fold=False MUST be denied.
    bad_fit_refit = copy.deepcopy(good_v2_bundle)
    bad_fit_refit["fit"]["legs"]["primary"]["SHORT"]["cpcv"]["refit_per_fold"] = False
    admit, denials = _eval_causal_policy(_reseal_doc(bad_fit_refit))
    assert admit is False
    assert "fit SHORT: CPCV must refit per fold inside FIT <= 2026-10-01" in denials

    # New October reads or derivative October testing MUST be denied.
    bad_reads = copy.deepcopy(good_v2_bundle)
    bad_reads["admission"]["holdout_custody"]["new_october_reads"] = 1
    admit, denials = _eval_causal_policy(bad_reads)
    assert admit is False
    assert "holdout: custody boundary, hash chain, or timestamp bounds invalid" in denials


def test_p1_2_sec_bare_acceptance_and_mef_pos462b_denied(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P1-2: Reject bare SEC acceptance clock, zero lag, early read, and missing MEF/POS 462B."""
    mutations: list[tuple[str, Any]] = [
        ("clock_mode", "acceptance"),
        ("dissemination_lag_ns", 0),
        ("observed_public_ts_ns", SEC_ACCEPTED_NS + 1_000_000_000),  # 10:00:01 vs 10:01:30
        ("mef_and_pos_462b_exceptions_handled", False),
        ("raw_acceptance_as_public_forbidden", False),
    ]
    for field, bad_val in mutations:
        doc = copy.deepcopy(good_v2_bundle)
        doc["admission"]["sec_clock"][field] = bad_val
        admit, denials = _eval_causal_policy(doc)
        assert admit is False, (field, bad_val)
        assert any("SEC clock" in msg for msg in denials), (field, denials)


def test_p1_3_canonical_seal_drift_and_toy_digests_denied(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P1-3: Reject -1 ns unsealed FIT/HOLDOUT drift, toy digests, and invalid Draft 2020-12."""
    # Review 06 exact counterexample: FIT input time shifted by -1 ns without resealing.
    drift_fit = copy.deepcopy(good_v2_bundle)
    drift_fit["fit"]["max_input_ts_ns"] = PREWALL_FIT_MAX_UTC_NS - 1
    admit, denials = _eval_causal_policy(drift_fit)
    assert admit is False
    assert any("canonical seals" in msg for msg in denials)

    # Toy digests ("f"/"p") MUST fail closed.
    toy = copy.deepcopy(good_v2_bundle)
    toy["fit"]["manifest_sha256"] = "f"
    toy["fit"]["prereg_sha256"] = "p"
    toy["admission"]["manifest_seals"]["fit"]["verified_canonical_sha256"] = "f"
    admit, denials = _eval_causal_policy(toy)
    assert admit is False
    assert any("canonical seals" in msg for msg in denials)

    # Draft 2020-12 schema invalidity MUST fail closed.
    bad_schema = copy.deepcopy(good_v2_bundle)
    bad_schema["admission"]["manifest_seals"]["holdout"]["schema_draft_2020_12_valid"] = False
    admit, denials = _eval_causal_policy(bad_schema)
    assert admit is False
    assert any("canonical seals" in msg for msg in denials)


def test_p1_4_spa_arm_equality_and_selected_leg_1x_2x_binding_denied(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P1-4: Reject dropped/substituted SPA arms and ineligible selected HOLDOUT SHORT leg."""
    dropped = copy.deepcopy(good_v2_bundle)
    dropped["admission"]["declared_spa_arms"] = [a for a in SPA_ARMS if a != "loser_arm"]
    admit, denials = _eval_causal_policy(dropped)
    assert admit is False
    assert "SPA arm membership mismatch or selected strategy unbound" in denials

    substituted = copy.deepcopy(good_v2_bundle)
    substituted["admission"]["declared_spa_arms"] = [
        "arm_a",
        "arm_b",
        "arm_c",
        "arm_d",
        "fake_winner",
        "primary",
    ]
    admit, denials = _eval_causal_policy(substituted)
    assert admit is False
    assert "SPA arm membership mismatch or selected strategy unbound" in denials

    # Review 06 exact counterexample: top-level holdout.promotion_eligible remains True
    # (because other_winner passes), while selected primary HOLDOUT SHORT is False.
    short_fail = copy.deepcopy(good_v2_bundle)
    short_fail["holdout"]["legs"]["primary"]["SHORT"]["promotion_eligible"] = False
    assert short_fail["holdout"]["promotion_eligible"] is True
    admit, denials = _eval_causal_policy(_reseal_doc(short_fail))
    assert admit is False
    assert (
        "holdout SHORT: selected strategy leg is not promotion_eligible "
        "across 1x and 2x cost panels" in denials
    )

    # 2x cost panel SPA failure MUST deny even when 1x passes.
    bad_2x_spa = copy.deepcopy(good_v2_bundle)
    bad_2x_spa["holdout"]["joint_spa"]["2x"]["spa_p_upper"] = 0.08
    admit, denials = _eval_causal_policy(_reseal_doc(bad_2x_spa))
    assert admit is False
    assert "SPA arm membership mismatch or selected strategy unbound" in denials


def test_p1_5_chronological_cpcv_and_nonzero_purge_embargo_denied(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P1-5: Reject symmetric future-fold CPCV and zero/undersized purge or embargo durations."""
    non_chrono = copy.deepcopy(good_v2_bundle)
    non_chrono["admission"]["cpcv_causality"]["chronological_train_strictly_before_test"] = False
    admit, denials = _eval_causal_policy(non_chrono)
    assert admit is False
    assert "CPCV causality: chronological decision-time training required" in denials

    # Review 06 exact counterexample: embargo_min_ns=0 with positive label_horizon_ns.
    zero_embargo = copy.deepcopy(good_v2_bundle)
    zero_embargo["fit"]["legs"]["primary"]["LONG"]["cpcv"]["embargo_min_ns"] = 0
    admit, denials = _eval_causal_policy(_reseal_doc(zero_embargo))
    assert admit is False
    assert (
        "fit LONG: CPCV purge_min_ns and embargo_min_ns must be positive and >= label_horizon_ns"
        in denials
    )

    zero_purge = copy.deepcopy(good_v2_bundle)
    zero_purge["holdout"]["legs"]["primary"]["SHORT"]["cpcv"]["purge_min_ns"] = 0
    admit, denials = _eval_causal_policy(_reseal_doc(zero_purge))
    assert admit is False
    assert (
        "holdout SHORT: CPCV purge_min_ns and embargo_min_ns must be positive "
        "and >= label_horizon_ns" in denials
    )


def test_p1_6_four_typed_counterexamples_and_future_timestamp_denied(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P1-6: Explicitly verify all 4 Review 06 counterexamples + future decision date deny."""
    # Counterexample 1: fit.max_label_end_ns = null
    c1 = copy.deepcopy(good_v2_bundle)
    c1["fit"]["max_label_end_ns"] = None
    for variant in (c1, _reseal_doc(c1)):
        admit, denials = _eval_causal_policy(variant)
        assert admit is False
        assert (
            "fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows"
            in denials
        )

    # Counterexample 2: holdout.max_input_ts_ns = 1792108800000000000 (1 ns past wall_ns)
    c2 = copy.deepcopy(good_v2_bundle)
    c2["holdout"]["max_input_ts_ns"] = PREWALL_WALL_UTC_NS + 1
    assert c2["holdout"]["max_input_ts_ns"] == 1_792_108_800_000_000_000
    for variant in (c2, _reseal_doc(c2)):
        admit, denials = _eval_causal_policy(variant)
        assert admit is False
        assert "holdout: custody boundary, hash chain, or timestamp bounds invalid" in denials

    # Counterexample 3: admission.prospective.long_trades = "0"
    c3 = copy.deepcopy(good_v2_bundle)
    c3["admission"]["prospective"]["long_trades"] = "0"
    admit, denials = _eval_causal_policy(c3)
    assert admit is False
    assert "prospective PAPER evidence missing, untyped, future-dated, or incomplete" in denials

    # Counterexample 4: admission.delisted_coverage = "unknown"
    c4 = copy.deepcopy(good_v2_bundle)
    c4["admission"]["delisted_coverage"] = "unknown"
    admit, denials = _eval_causal_policy(c4)
    assert admit is False
    assert (
        "delisted availability or backtest universe delisted coverage invalid or below floor"
        in denials
    )

    # Future prospective decision timestamp (2026-12-27T19:33:20Z > evaluation_utc_ns).
    c5 = copy.deepcopy(good_v2_bundle)
    c5["admission"]["prospective"]["first_decision_ts_ns"] = FUTURE_DEC27_NS
    admit, denials = _eval_causal_policy(c5)
    assert admit is False
    assert "prospective PAPER evidence missing, untyped, future-dated, or incomplete" in denials

    # Float-encoded integer (48.0 alongside int 48) MUST fail closed (no OPA memoization bleed).
    c6 = copy.deepcopy(good_v2_bundle)
    c6["admission"]["prospective"]["long_trades"] = 48.0
    admit, denials = _eval_causal_policy(c6)
    assert admit is False
    assert "prospective PAPER evidence missing, untyped, future-dated, or incomplete" in denials

    # Empty input fails closed.
    admit, denials = _eval_causal_policy({})
    assert admit is False
    assert len(denials) >= 15


def test_p2_2_vendor_delisted_availability_separated_from_universe_coverage(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P2-2: Passing 48/50 vendor pilot MUST NOT pass when backtest universe delisted ratio is 0."""
    doc = copy.deepcopy(good_v2_bundle)
    doc["admission"]["delisted_coverage"]["vendor_delisted_availability_ratio"] = 0.96
    doc["admission"]["delisted_coverage"]["backtest_universe_delisted_coverage_ratio"] = 0.0
    admit, denials = _eval_causal_policy(doc)
    assert admit is False
    assert (
        "delisted availability or backtest universe delisted coverage invalid or below floor"
        in denials
    )


def test_p2_1_head_policy_tested_in_pytest_without_weakening_policy_gate() -> None:
    """P2-1: Regular CI shards and release install locked OPA; policy-gate stays intact."""
    mise_lock = tomllib.loads((REPO_ROOT / "mise.lock").read_text(encoding="utf-8"))
    assert mise_lock["tools"]["opa"][0]["version"] == "1.23.3"

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests"]
    assert (REPO_ROOT / "tests" / "test_causal_promotion_policy.py").is_file()
    assert (POLICY_DIR / "causal_promotion.rego").is_file()
    assert (POLICY_DIR / "causal_promotion_test.rego").is_file()

    for wf_name in ("_pytest-shard.yml", "release.yml"):
        wf = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / wf_name).read_text("utf-8"))
        steps = [
            step
            for job in wf["jobs"].values()
            for step in job.get("steps", [])
            if str(step.get("uses", "")).startswith("jdx/mise-action@")
        ]
        assert len(steps) == 1, wf_name
        tokens = set(str(steps[0]["with"]["install_args"]).split())
        assert {"--locked", "just", "opa"} <= tokens, (wf_name, tokens)

    # Confirm policy-gate.yml stays strictly base-anchored on live_surface.rego.
    pg = (REPO_ROOT / ".github" / "workflows" / "policy-gate.yml").read_text(encoding="utf-8")
    assert "data.live_surface.deny" in pg
    assert "causal_promotion" not in pg
