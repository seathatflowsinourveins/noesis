"""Head-policy OPA verification for policy/causal_promotion.rego (L11-T1 / ADR-0062).

Closes Review 06 P1-1..P1-6 & P2-1..P2-3 plus Fix Round 1 P1-1..P1-11 & P2-1..P2-2
without weakening `.github/workflows/policy-gate.yml` or `policy/live_surface.rego`:
executes `opa check --strict`, `opa fmt -d`, standalone and full `opa test`, Draft
2020-12 / Python `provenance.py` validation of both Python and Rego fixtures, and
direct `opa eval` positive/negative counterexamples inside regular CI pytest shards.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pytest
import yaml
from tests.test_gate1_fail_closed_and_manifest_v2 import _build_full_manifest_v2_payload

from tier0_sota.provenance import (
    EXPECTED_RISK_SHA256,
    PREWALL_FIT_MAX_UTC_NS,
    PREWALL_FIT_START_UTC_NS,
    PREWALL_HOLDOUT_START_UTC_NS,
    PREWALL_WALL_UTC_NS,
    build_unified_sota_backtest_manifest_v2,
    compute_unified_manifest_v2_sha256,
    load_unified_sota_backtest_manifest_v2_schema,
    validate_unified_sota_backtest_manifest_v2,
)
from tier0_sota.research import _cpcv

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = REPO_ROOT / "policy"
CAUSAL_POLICY = POLICY_DIR / "causal_promotion.rego"
CAUSAL_POLICY_TEST = POLICY_DIR / "causal_promotion_test.rego"

EVAL_UTC_NS = 1_798_315_200_000_000_000  # 2026-12-26T20:00:00Z
FUTURE_DEC27_NS = 1_798_400_000_000_000_000  # 2026-12-27T19:33:20Z (Review 06 P1-6)
YEAR_2100_NS = 4_102_444_800_000_000_000  # 2100-01-01T00:00:00Z (P1-10)
SEC_ACCEPTED_NS = 1_790_863_200_000_000_000  # 2026-10-01T14:00:00Z (10:00:00 ET)
SEC_LAG_NS = 90_000_000_000  # 90 s measured dissemination lag
SEC_OBSERVED_NS = SEC_ACCEPTED_NS + SEC_LAG_NS  # 2026-10-01T14:01:30Z (10:01:30 ET)
SEC_DECISION_NS = SEC_OBSERVED_NS + 210_000_000_000  # 2026-10-01T14:05:00Z
PREREG_REG_NS = 1_792_503_000_000_000_000  # 2026-10-20T13:30:00Z
FORWARD_AUTH_NS = 1_792_503_000_000_000_000  # 2026-10-20T13:30:00Z (prior to start)
FORWARD_SIGN_A_NS = 1_792_499_400_000_000_000  # 2026-10-20T12:30:00Z
FORWARD_SIGN_B_NS = 1_792_501_200_000_000_000  # 2026-10-20T13:00:00Z
FORWARD_START_NS = 1_792_589_400_000_000_000  # 2026-10-21T13:30:00Z
FORWARD_END_NS = 1_795_208_400_000_000_000  # 2026-11-20T21:00:00Z
FORWARD_GEN_NS = 1_795_212_000_000_000_000  # 2026-11-20T22:00:00Z
FIRST_DEC_NS = 1_793_629_800_000_000_000  # 2026-11-02T14:30:00Z
LAST_DEC_NS = 1_798_058_700_000_000_000  # 2026-12-23T20:45:00Z
HORIZON_NS = 900_000_000_000  # 15m label horizon

SPA_ARMS: list[str] = ["loser_arm", "other_winner", "primary"]

PREREG_SHA = hashlib.sha256(b"noesis:adr0062:prereg:v2").hexdigest()
DATASET_SHA = hashlib.sha256(b"noesis:adr0062:dataset:v2").hexdigest()
CATALOG_SHA = hashlib.sha256(b"noesis:adr0062:catalog:v2").hexdigest()
UNIVERSE_SHA = hashlib.sha256(b"noesis:adr0062:universe:v2").hexdigest()
LEDGER_SHA = hashlib.sha256(b"noesis:adr0062:decision-ledger:v2").hexdigest()
RECEIPT_SHA = hashlib.sha256(b"noesis:adr0062:receipt-bundle:v2").hexdigest()
CUSTODIAN_A_SHA = hashlib.sha256(b"noesis:adr0062:custodian-owner:v2").hexdigest()
CUSTODIAN_B_SHA = hashlib.sha256(b"noesis:adr0062:custodian-sentinel:v2").hexdigest()
SUPERSEDING_ADR_SHA = hashlib.sha256(b"noesis:adr0065:supersedes-adr0050:v1").hexdigest()

STRATEGY_IDS: dict[str, tuple[str, str, str]] = {
    "primary": (
        "h110_mtf_parity",
        hashlib.sha256(b"src:primary:v2").hexdigest(),
        hashlib.sha256(b"params:primary:v2").hexdigest(),
    ),
    "other_winner": (
        "h115_orb_vwap",
        hashlib.sha256(b"src:other_winner:v2").hexdigest(),
        hashlib.sha256(b"params:other_winner:v2").hexdigest(),
    ),
    "loser_arm": (
        "h119_loser_arm",
        hashlib.sha256(b"src:loser_arm:v2").hexdigest(),
        hashlib.sha256(b"params:loser_arm:v2").hexdigest(),
    ),
}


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


def _canonical_manifest_json(manifest: dict[str, Any]) -> str:
    body = {str(k): v for k, v in manifest.items() if str(k) != "manifest_sha256"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _prospective_lineage_sha256(prospective: dict[str, Any]) -> str:
    payload = {
        "decision_ledger_sha256": prospective["decision_ledger_sha256"],
        "leg_identities": prospective["leg_identities"],
        "prereg_sha256": prospective["prereg_sha256"],
        "receipt_bundle_sha256": prospective["receipt_bundle_sha256"],
        "selected_strategy_id": prospective["selected_strategy_id"],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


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


def _stamp_strategy_legs(
    legs_matrix: dict[str, Any],
    *,
    prefix: str,
    src_sha: str,
    params_sha: str,
    refit_per_fold: bool,
    is_winner: bool,
) -> dict[str, Any]:
    out = copy.deepcopy(legs_matrix)
    for direction in ("LONG", "SHORT", "COMBINED"):
        leg = out[direction]
        leg["definition_id"] = f"{prefix}_{direction.lower()}_v2"
        leg["source_sha256"] = src_sha
        leg["params_sha256"] = params_sha
        cpcv = leg["cpcv"]
        cpcv["refit_per_fold"] = refit_per_fold
        cpcv["params_fitted"] = ["threshold_z"] if refit_per_fold else []
        cpcv["label_horizon_ns"] = HORIZON_NS
        cpcv["purge_min_ns"] = HORIZON_NS
        cpcv["embargo_min_ns"] = HORIZON_NS
        leg["joint_spa_member_1x"] = True
        leg["joint_spa_member_2x"] = True
        if not is_winner:
            leg["promotion_eligible"] = False
            for gate_key in ("gate2", "gate3", "gate4", "gate5", "gate6", "all_passed"):
                leg["gates"][gate_key] = False
            for fk in ("falsification_1x", "falsification_2x"):
                leg[fk]["sharpe"] = -0.15
                leg[fk]["dsr"] = 0.25
                leg[fk]["pbo"] = 0.65
                leg[fk]["spa_p_consistent"] = 0.45
                leg[fk]["spa_p_upper"] = 0.55
                leg[fk]["hac_t_minus_hlz_hurdle"] = -1.25
    return out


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
    raw["prereg_sha256"] = PREREG_SHA
    raw["dataset_digest"] = DATASET_SHA
    raw["catalog_snapshot_sha256"] = CATALOG_SHA
    raw["universe_sha256"] = UNIVERSE_SHA
    base_legs = raw["legs"]["primary"]
    raw["legs"] = {
        strat: _stamp_strategy_legs(
            base_legs,
            prefix=prefix,
            src_sha=src_sha,
            params_sha=params_sha,
            refit_per_fold=refit_per_fold,
            is_winner=(strat != "loser_arm"),
        )
        for strat, (prefix, src_sha, params_sha) in STRATEGY_IDS.items()
    }
    built = build_unified_sota_backtest_manifest_v2(raw)
    validate_unified_sota_backtest_manifest_v2(built)
    validator = jsonschema.Draft202012Validator(load_unified_sota_backtest_manifest_v2_schema())
    schema_errors = list(validator.iter_errors(built))
    assert schema_errors == [], [e.message for e in schema_errors[:5]]
    return built


def _build_leg_identities(fit: dict[str, Any], strat: str) -> dict[str, dict[str, str]]:
    return {
        d: {
            "definition_id": fit["legs"][strat][d]["definition_id"],
            "params_sha256": fit["legs"][strat][d]["params_sha256"],
            "source_sha256": fit["legs"][strat][d]["source_sha256"],
        }
        for d in ("LONG", "SHORT", "COMBINED")
    }


def _build_admission(
    fit: dict[str, Any],
    holdout: dict[str, Any],
    *,
    holdout_custody: dict[str, Any],
) -> dict[str, Any]:
    prospective: dict[str, Any] = {
        "selected_strategy_id": "primary",
        "leg_identities": _build_leg_identities(fit, "primary"),
        "prereg_registered_ns": PREREG_REG_NS,
        "first_decision_ts_ns": FIRST_DEC_NS,
        "last_decision_ts_ns": LAST_DEC_NS,
        "prereg_sha256": fit["prereg_sha256"],
        "decision_ledger_sha256": LEDGER_SHA,
        "receipt_bundle_sha256": RECEIPT_SHA,
        "long_trades": 48,
        "short_trades": 48,
        "all_six_gates_passed": True,
        "excess_return_mean_positive": True,
        "unbound_rows_excluded": True,
    }
    prospective["receipt_lineage_sha256"] = _prospective_lineage_sha256(prospective)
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
            "min_public_lag_ns": SEC_LAG_NS,
            "dissemination_lag_ns": SEC_LAG_NS,
            "accepted_ts_ns": SEC_ACCEPTED_NS,
            "observed_public_ts_ns": SEC_OBSERVED_NS,
            "decision_ts_ns": SEC_DECISION_NS,
            "events": [
                {
                    "form": "8-K",
                    "accepted_ts_ns": SEC_ACCEPTED_NS,
                    "observed_public_ts_ns": SEC_OBSERVED_NS,
                    "known_at_ns": SEC_OBSERVED_NS,
                    "event_decision_ts_ns": SEC_DECISION_NS,
                },
                {
                    "form": "S-3MEF",
                    "accepted_ts_ns": SEC_ACCEPTED_NS + 60_000_000_000,
                    "observed_public_ts_ns": SEC_ACCEPTED_NS + 150_000_000_000,
                    "known_at_ns": SEC_ACCEPTED_NS + 150_000_000_000,
                    "event_decision_ts_ns": SEC_DECISION_NS + 60_000_000_000,
                },
            ],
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
            "pbo_common_et_trade_dates": 64,
            "splits": [
                {
                    "train_min_ts_ns": PREWALL_FIT_START_UTC_NS,
                    "train_max_ts_ns": 1_740_000_000_000_000_000,
                    "test_min_ts_ns": 1_740_003_600_000_000_000,
                    "test_max_ts_ns": 1_760_000_000_000_000_000,
                },
                {
                    "train_min_ts_ns": PREWALL_FIT_START_UTC_NS,
                    "train_max_ts_ns": 1_760_000_000_000_000_000,
                    "test_min_ts_ns": 1_760_003_600_000_000_000,
                    "test_max_ts_ns": PREWALL_FIT_MAX_UTC_NS,
                },
            ],
        },
        "prospective": prospective,
        "owner_confirmed_out_of_band": True,
    }


def _reseal_doc(doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    fit_raw = _canonical_manifest_json(out["fit"])
    out["fit"]["manifest_sha256"] = compute_unified_manifest_v2_sha256(out["fit"])
    assert hashlib.sha256(fit_raw.encode("utf-8")).hexdigest() == out["fit"]["manifest_sha256"]
    out["fit_canonical_json"] = fit_raw

    out["holdout"]["parent_manifest_sha256"] = out["fit"]["manifest_sha256"]
    holdout_raw = _canonical_manifest_json(out["holdout"])
    out["holdout"]["manifest_sha256"] = compute_unified_manifest_v2_sha256(out["holdout"])
    assert (
        hashlib.sha256(holdout_raw.encode("utf-8")).hexdigest() == out["holdout"]["manifest_sha256"]
    )
    out["holdout_canonical_json"] = holdout_raw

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
        "fit_canonical_json": _canonical_manifest_json(fit),
        "holdout_canonical_json": _canonical_manifest_json(holdout),
        "admission": _build_admission(fit, holdout, holdout_custody=custody),
    }


def _parse_opa_pass_count(stdout: str) -> tuple[int, int]:
    match = re.search(r"PASS:\s*(\d+)/(\d+)", stdout)
    assert match is not None, f"Missing PASS count in opa test output:\n{stdout}"
    return int(match.group(1)), int(match.group(2))


def test_opa_strict_check_format_and_policy_suite() -> None:
    """P2-1 & P1-4: Strict OPA checks, direct causal test count >= 42, and Rego good v2 parity."""
    chk = _run_opa("check", "--strict", "policy/")
    assert chk.returncode == 0, chk.stdout + chk.stderr

    fmt = _run_opa("fmt", "-d", "policy/")
    assert fmt.returncode == 0 and fmt.stdout == "", fmt.stdout + fmt.stderr

    # P2-1: Execute causal_promotion tests directly so an empty test file can never pass silently.
    causal_tst = _run_opa(
        "test",
        "--fail-on-empty",
        "--strict-builtin-errors",
        str(CAUSAL_POLICY),
        str(CAUSAL_POLICY_TEST),
    )
    assert causal_tst.returncode == 0, causal_tst.stdout + causal_tst.stderr
    c_passed, c_total = _parse_opa_pass_count(causal_tst.stdout)
    assert c_passed == c_total and c_passed >= 42, (c_passed, c_total)

    full_tst = _run_opa("test", "--fail-on-empty", "--strict-builtin-errors", "policy/")
    assert full_tst.returncode == 0, full_tst.stdout + full_tst.stderr
    f_passed, f_total = _parse_opa_pass_count(full_tst.stdout)
    assert f_passed == f_total and f_passed >= 171, (f_passed, f_total)

    # P1-4: Prove policy/causal_promotion_test.rego's `good` fixture passes genuine
    # Draft 2020-12 JSON Schema AND Python provenance.py v2 validation.
    eval_good = _run_opa(
        "eval",
        "--strict-builtin-errors",
        "--format",
        "json",
        "--data",
        "policy/",
        "data.causal_promotion_test.good",
    )
    assert eval_good.returncode == 0, eval_good.stdout + eval_good.stderr
    rego_good = json.loads(eval_good.stdout)["result"][0]["expressions"][0]["value"]
    validator = jsonschema.Draft202012Validator(load_unified_sota_backtest_manifest_v2_schema())
    for key in ("fit", "holdout"):
        errs = list(validator.iter_errors(rego_good[key]))
        assert errs == [], (key, [e.message for e in errs[:5]])
        validate_unified_sota_backtest_manifest_v2(rego_good[key])


def test_real_v2_manifest_pair_admits_preserved_sealed_october(
    good_v2_bundle: dict[str, Any],
) -> None:
    """Authentic Draft 2020-12 manifests admit cleanly, including Unicode/R&D seals & clock."""
    admit, denials = _eval_causal_policy(good_v2_bundle)
    assert admit is True, sorted(denials)
    assert denials == set()

    # P1-5: "café", "R&D", and "R&D <test>" resealed by Python provenance.py MUST admit
    # under both Python v2 validation and OPA, while tampered/Go-escaped/raw-UTF8 bytes deny.
    for study_id in ("café", "R&D", "R&D <test>"):
        doc = copy.deepcopy(good_v2_bundle)
        doc["fit"]["study_id"] = study_id
        doc = _reseal_doc(doc)
        validate_unified_sota_backtest_manifest_v2(doc["fit"])
        validate_unified_sota_backtest_manifest_v2(doc["holdout"])
        admit, denials = _eval_causal_policy(doc)
        assert admit is True, (study_id, sorted(denials))
        assert denials == set()

        # Tampered canonical JSON bytes MUST deny.
        tampered = copy.deepcopy(doc)
        tampered["fit_canonical_json"] = tampered["fit_canonical_json"] + " "
        admit_bad, denials_bad = _eval_causal_policy(tampered)
        assert admit_bad is False
        assert any("canonical seals" in msg for msg in denials_bad)

    # Raw UTF-8 "café" (diverging from Python ensure_ascii=True) MUST deny even if self-sealed.
    raw_utf8 = copy.deepcopy(good_v2_bundle)
    raw_utf8["fit"]["study_id"] = "café"
    bad_utf8_json = json.dumps(
        {k: v for k, v in raw_utf8["fit"].items() if k != "manifest_sha256"},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    bad_utf8_sha = hashlib.sha256(bad_utf8_json.encode("utf-8")).hexdigest()
    raw_utf8["fit"]["manifest_sha256"] = bad_utf8_sha
    raw_utf8["fit_canonical_json"] = bad_utf8_json
    raw_utf8["admission"]["manifest_seals"]["fit"]["verified_canonical_sha256"] = bad_utf8_sha
    admit_utf8, denials_utf8 = _eval_causal_policy(raw_utf8)
    assert admit_utf8 is False
    assert any("canonical seals" in msg for msg in denials_utf8)

    # Go json.marshal HTML-escaped "\u0026" for "R&D" MUST deny even if self-sealed.
    go_rd = copy.deepcopy(good_v2_bundle)
    go_rd["fit"]["study_id"] = "R&D"
    go_rd = _reseal_doc(go_rd)
    bad_go_json = go_rd["fit_canonical_json"].replace("R&D", r"R\u0026D")
    bad_go_sha = hashlib.sha256(bad_go_json.encode("utf-8")).hexdigest()
    go_rd["fit"]["manifest_sha256"] = bad_go_sha
    go_rd["fit_canonical_json"] = bad_go_json
    go_rd["admission"]["manifest_seals"]["fit"]["verified_canonical_sha256"] = bad_go_sha
    admit_go, denials_go = _eval_causal_policy(go_rd)
    assert admit_go is False
    assert any("canonical seals" in msg for msg in denials_go)

    # P2-2: Unconflated exact evaluation-clock boundary (last_decision_ts_ns == EVAL_UTC_NS) admits.
    exact_clock = copy.deepcopy(good_v2_bundle)
    exact_clock["admission"]["prospective"]["last_decision_ts_ns"] = EVAL_UTC_NS
    admit_exact, denials_exact = _eval_causal_policy(exact_clock)
    assert admit_exact is True, sorted(denials_exact)
    assert denials_exact == set()


def test_superseded_non_overlapping_forward_window_admits(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P1-2: Grounded prior-authorized superseding ADR admits; synthetic/post-hoc/dup deny."""
    doc = copy.deepcopy(good_v2_bundle)
    fwd = doc["holdout"]
    fwd["schema_version"] = "tier0.forward-eval-manifest.v1"
    fwd["window"] = "FORWARD_EVAL"
    fwd["run_seq"] = 3
    fwd["generated_at_ns"] = FORWARD_GEN_NS
    fwd["holdout_rows_accessed"] = 0
    fwd["window_start_ns"] = FORWARD_START_NS
    fwd["max_input_ts_ns"] = FORWARD_END_NS
    fwd["max_label_end_ns"] = FORWARD_END_NS
    doc["accepted_superseding_adrs"] = {
        "ADR-0065": {
            "adr_id": "ADR-0065",
            "status": "Accepted",
            "supersedes": "ADR-0050",
            "adr_sha256": SUPERSEDING_ADR_SHA,
            "authorized_at_ns": FORWARD_AUTH_NS,
        }
    }
    doc["admission"]["holdout_custody"] = {
        "mode": "superseded_forward_window",
        "superseding_adr_id": "ADR-0065",
        "superseding_adr_status": "Accepted",
        "superseding_adr_sha256": SUPERSEDING_ADR_SHA,
        "authorized_at_ns": FORWARD_AUTH_NS,
        "new_october_reads": 0,
        "derivative_october_testing": False,
        "dual_custodian_signoff": [
            {
                "custodian_id": "noesis-owner",
                "signed_at_ns": FORWARD_SIGN_A_NS,
                "attestation_sha256": CUSTODIAN_A_SHA,
            },
            {
                "custodian_id": "independent-sentinel",
                "signed_at_ns": FORWARD_SIGN_B_NS,
                "attestation_sha256": CUSTODIAN_B_SHA,
            },
        ],
    }
    doc = _reseal_doc(doc)
    admit, denials = _eval_causal_policy(doc)
    assert admit is True, sorted(denials)
    assert denials == set()

    # P1-2 negatives: ADR-0000, missing registry, duplicate custodian digests, post-window auth.
    bad_adr0000 = copy.deepcopy(doc)
    bad_adr0000["admission"]["holdout_custody"]["superseding_adr_id"] = "ADR-0000"

    no_registry = copy.deepcopy(doc)
    del no_registry["accepted_superseding_adrs"]

    dup_digest = copy.deepcopy(doc)
    dup_digest["admission"]["holdout_custody"]["dual_custodian_signoff"][1][
        "attestation_sha256"
    ] = CUSTODIAN_A_SHA

    post_auth = copy.deepcopy(doc)
    post_auth["accepted_superseding_adrs"]["ADR-0065"]["authorized_at_ns"] = FORWARD_START_NS + 1
    post_auth["admission"]["holdout_custody"]["authorized_at_ns"] = FORWARD_START_NS + 1

    post_sign = copy.deepcopy(doc)
    post_sign["admission"]["holdout_custody"]["dual_custodian_signoff"][0]["signed_at_ns"] = (
        1_798_300_000_000_000_000  # Dec 26 after Nov 20 window!
    )

    for variant in (bad_adr0000, no_registry, dup_digest, post_auth, post_sign):
        admit_bad, denials_bad = _eval_causal_policy(variant)
        assert admit_bad is False
        assert "holdout: custody boundary, hash chain, or timestamp bounds invalid" in denials_bad


def test_p1_1_holdout_leakage_and_refit_boundary_denied(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P1-1: Refuse HOLDOUT refit or params_fitted on ANY strategy/leg (including COMBINED)."""
    # Every holdout strategy/leg refit mutation (including COMBINED and other_winner) MUST deny.
    for strat, leg in (("primary", "LONG"), ("primary", "COMBINED"), ("other_winner", "LONG")):
        bad_refit = copy.deepcopy(good_v2_bundle)
        bad_refit["holdout"]["legs"][strat][leg]["cpcv"]["refit_per_fold"] = True
        admit, denials = _eval_causal_policy(_reseal_doc(bad_refit))
        assert admit is False, (strat, leg)
        assert any(f"holdout {strat} {leg}:" in msg for msg in denials), denials

    # Non-empty params_fitted with refit_per_fold=False MUST deny.
    bad_params = copy.deepcopy(good_v2_bundle)
    bad_params["holdout"]["legs"]["primary"]["LONG"]["cpcv"]["params_fitted"] = ["threshold_z"]
    admit, denials = _eval_causal_policy(_reseal_doc(bad_params))
    assert admit is False
    assert any("holdout primary LONG:" in msg and "params_fitted" in msg for msg in denials)

    # FIT refit_per_fold=False MUST be denied.
    bad_fit_refit = copy.deepcopy(good_v2_bundle)
    bad_fit_refit["fit"]["legs"]["primary"]["SHORT"]["cpcv"]["refit_per_fold"] = False
    admit, denials = _eval_causal_policy(_reseal_doc(bad_fit_refit))
    assert admit is False
    assert "fit primary SHORT: CPCV must refit per fold inside FIT <= 2026-10-01" in denials

    # New October reads MUST be denied.
    bad_reads = copy.deepcopy(good_v2_bundle)
    bad_reads["admission"]["holdout_custody"]["new_october_reads"] = 1
    admit, denials = _eval_causal_policy(bad_reads)
    assert admit is False
    assert "holdout: custody boundary, hash chain, or timestamp bounds invalid" in denials


def test_p1_2_sec_bare_acceptance_and_mef_pos462b_denied(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P1-3 & P1-11: Reject SEC post-decision/bare-acceptance/S-3MEF clocks & bad ATS roles."""
    mutations: list[tuple[str, Any]] = [
        ("clock_mode", "acceptance"),
        ("dissemination_lag_ns", 0),
        ("observed_public_ts_ns", SEC_ACCEPTED_NS + 1_000_000_000),
        ("mef_and_pos_462b_exceptions_handled", False),
        ("raw_acceptance_as_public_forbidden", False),
        ("events", []),
    ]
    for field, bad_val in mutations:
        doc = copy.deepcopy(good_v2_bundle)
        doc["admission"]["sec_clock"][field] = bad_val
        admit, denials = _eval_causal_policy(doc)
        assert admit is False, (field, bad_val)
        assert any("SEC clock" in msg for msg in denials), (field, denials)

    # Codex P1-3 exact counterexample: SEC accepted_ts_ns = LAST_DEC_NS + 1 (+90s observed).
    after_last = copy.deepcopy(good_v2_bundle)
    after_last["admission"]["sec_clock"]["accepted_ts_ns"] = LAST_DEC_NS + 1
    after_last["admission"]["sec_clock"]["observed_public_ts_ns"] = LAST_DEC_NS + 1 + SEC_LAG_NS
    after_last["admission"]["sec_clock"]["decision_ts_ns"] = LAST_DEC_NS + 1 + SEC_LAG_NS
    admit, denials = _eval_causal_policy(after_last)
    assert admit is False
    assert any("SEC clock" in msg for msg in denials)

    # Current catalyst_feeds.py S-3MEF / POS 462B behavior: known_at_ns == accepted_ts_ns.
    s3mef_raw = copy.deepcopy(good_v2_bundle)
    s3mef_raw["admission"]["sec_clock"]["events"][1]["known_at_ns"] = s3mef_raw["admission"][
        "sec_clock"
    ]["events"][1]["accepted_ts_ns"]
    admit, denials = _eval_causal_policy(s3mef_raw)
    assert admit is False
    assert any("SEC clock" in msg for msg in denials)

    # P1-11: Strict ats_weekly_role allowlist (only "context" admitted).
    for bad_role in ("trigger", "trigger ", "TRIGGER", "unknown"):
        bad_ats = copy.deepcopy(good_v2_bundle)
        bad_ats["admission"]["ats_weekly_role"] = bad_role
        admit, denials = _eval_causal_policy(bad_ats)
        assert admit is False, bad_role
        assert "FINRA files are not first-seen vintages or weekly ATS role not allowlisted" in (
            denials
        )


def test_p1_3_canonical_seal_drift_and_toy_digests_denied(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P1-3 & P1-4: Reject unsealed drift, toy digests, and ALL 6 direct-manifest mutations."""
    drift_fit = copy.deepcopy(good_v2_bundle)
    drift_fit["fit"]["max_input_ts_ns"] = PREWALL_FIT_MAX_UTC_NS - 1
    admit, denials = _eval_causal_policy(drift_fit)
    assert admit is False
    assert any("canonical seals" in msg for msg in denials)

    toy = copy.deepcopy(good_v2_bundle)
    toy["fit"]["manifest_sha256"] = "f"
    toy["fit"]["prereg_sha256"] = "p"
    toy["admission"]["manifest_seals"]["fit"]["verified_canonical_sha256"] = "f"
    admit, denials = _eval_causal_policy(toy)
    assert admit is False
    assert any("canonical seals" in msg for msg in denials)

    bad_schema = copy.deepcopy(good_v2_bundle)
    bad_schema["admission"]["manifest_seals"]["holdout"]["schema_draft_2020_12_valid"] = False
    admit, denials = _eval_causal_policy(bad_schema)
    assert admit is False
    assert any("canonical seals" in msg for msg in denials)

    # P1-4: Direct manifest field checks (even with resealed digests & caller booleans=True).
    no_split = copy.deepcopy(good_v2_bundle)
    del no_split["fit"]["split_config"]

    ext_tuning = copy.deepcopy(good_v2_bundle)
    ext_tuning["fit"]["split_config"]["tuning_window"] = "2024-01-01..2026-10-15"

    oct2_univ = copy.deepcopy(good_v2_bundle)
    oct2_univ["holdout"]["universe_selected_at_ns"] = PREWALL_HOLDOUT_START_UTC_NS

    bar_zero = copy.deepcopy(good_v2_bundle)
    bar_zero["fit"]["legs"]["primary"]["LONG"]["causality_counts"]["bar_close"]["checked"] = 0

    dsr_zero = copy.deepcopy(good_v2_bundle)
    dsr_zero["holdout"]["legs"]["primary"]["SHORT"]["falsification_2x"]["dsr"] = 0.0

    wrong_2x_cost = copy.deepcopy(good_v2_bundle)
    wrong_2x_cost["holdout"]["legs"]["primary"]["SHORT"]["falsification_2x"][
        "cost_bps_per_side"
    ] = "4.00"

    for label, variant in (
        ("remove_split_config", no_split),
        ("extend_tuning_window", ext_tuning),
        ("holdout_universe_oct2", oct2_univ),
        ("bar_close_checked_zero", bar_zero),
        ("falsification_2x_dsr_zero", dsr_zero),
        ("wrong_2x_cost_4bps", wrong_2x_cost),
    ):
        admit_bad, denials_bad = _eval_causal_policy(_reseal_doc(variant))
        assert admit_bad is False, label
        assert len(denials_bad) >= 1, label


def test_p1_4_spa_arm_equality_and_selected_leg_1x_2x_binding_denied(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P1-6 & P1-7: Bind SPA arms to manifests & bind FIT == HOLDOUT == PAPER strategy identity."""
    # P1-6: Shrinking BOTH arm arrays to ["primary"] while manifests keep 3 arms MUST deny.
    both_shrunk = copy.deepcopy(good_v2_bundle)
    both_shrunk["admission"]["preregistered_spa_arms"] = ["primary"]
    both_shrunk["admission"]["declared_spa_arms"] = ["primary"]
    admit, denials = _eval_causal_policy(both_shrunk)
    assert admit is False
    assert "SPA arm membership mismatch or selected strategy unbound" in denials

    dropped = copy.deepcopy(good_v2_bundle)
    dropped["admission"]["declared_spa_arms"] = [a for a in SPA_ARMS if a != "loser_arm"]
    admit, denials = _eval_causal_policy(dropped)
    assert admit is False
    assert "SPA arm membership mismatch or selected strategy unbound" in denials

    # P1-6: Removing other_winner.LONG from FIT 2x panel MUST deny.
    dropped_2x_cell = copy.deepcopy(good_v2_bundle)
    dropped_2x_cell["fit"]["legs"]["other_winner"]["LONG"]["joint_spa_member_2x"] = False
    admit, denials = _eval_causal_policy(_reseal_doc(dropped_2x_cell))
    assert admit is False
    assert "SPA arm membership mismatch or selected strategy unbound" in denials

    # P1-7: Selected strategy HOLDOUT identity mutations MUST deny.
    for field, bad_val in (
        ("params_sha256", hashlib.sha256(b"tampered:params").hexdigest()),
        ("definition_id", "NewHypothesis"),
        ("source_sha256", hashlib.sha256(b"tampered:source").hexdigest()),
    ):
        mut = copy.deepcopy(good_v2_bundle)
        mut["holdout"]["legs"]["primary"]["LONG"][field] = bad_val
        admit, denials = _eval_causal_policy(_reseal_doc(mut))
        assert admit is False, field
        assert any("FIT and HOLDOUT identity mismatch" in msg for msg in denials), denials

    # P1-7: Making primary.COMBINED ineligible & dropping 2x membership MUST deny.
    comb_fail = copy.deepcopy(good_v2_bundle)
    comb_fail["holdout"]["legs"]["primary"]["COMBINED"]["promotion_eligible"] = False
    comb_fail["holdout"]["legs"]["primary"]["COMBINED"]["joint_spa_member_2x"] = False
    admit, denials = _eval_causal_policy(_reseal_doc(comb_fail))
    assert admit is False
    assert (
        "holdout COMBINED: selected strategy leg is not promotion_eligible "
        "across 1x and 2x cost panels" in denials
    )

    # P1-7: Switching selected strategy to other_winner while keeping primary PAPER receipts denies.
    switched = copy.deepcopy(good_v2_bundle)
    switched["admission"]["kind"] = "other_winner"
    switched["admission"]["selected_strategy_id"] = "other_winner"
    admit, denials = _eval_causal_policy(switched)
    assert admit is False
    assert any("unbound to strategy revision" in msg for msg in denials)

    # P1-7: Placeholder 64-zero prospective receipt digests MUST deny.
    for field in ("decision_ledger_sha256", "receipt_bundle_sha256"):
        zero_dig = copy.deepcopy(good_v2_bundle)
        zero_dig["admission"]["prospective"][field] = "0" * 64
        admit, denials = _eval_causal_policy(zero_dig)
        assert admit is False, field
        assert any("prospective PAPER evidence" in msg for msg in denials)

    # Selected HOLDOUT SHORT ineligible & 2x joint SPA fail MUST deny.
    short_fail = copy.deepcopy(good_v2_bundle)
    short_fail["holdout"]["legs"]["primary"]["SHORT"]["promotion_eligible"] = False
    admit, denials = _eval_causal_policy(_reseal_doc(short_fail))
    assert admit is False
    assert (
        "holdout SHORT: selected strategy leg is not promotion_eligible "
        "across 1x and 2x cost panels" in denials
    )

    bad_2x_spa = copy.deepcopy(good_v2_bundle)
    bad_2x_spa["holdout"]["joint_spa"]["2x"]["spa_p_upper"] = 0.08
    admit, denials = _eval_causal_policy(_reseal_doc(bad_2x_spa))
    assert admit is False
    assert "SPA arm membership mismatch or selected strategy unbound" in denials


def test_p1_5_chronological_cpcv_and_nonzero_purge_embargo_denied(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P1-8: Mechanically deny real symmetric skfolio _cpcv() splits & zero purge/embargo."""
    # Run the repository's live symmetric _cpcv() splitter on 48 FIT timestamps and verify
    # OPA mechanically DENIES its future-to-past splits even when all 3 booleans are True!
    n_obs = 48
    ts_grid = np.linspace(
        PREWALL_FIT_START_UTC_NS,
        PREWALL_FIT_MAX_UTC_NS,
        num=n_obs,
        dtype=np.int64,
    )
    sym_splits = []
    for tri, tei in _cpcv().split(np.zeros((n_obs, 1))):
        tr = np.concatenate(tri) if isinstance(tri, (list, tuple)) else tri
        te = np.concatenate(tei) if isinstance(tei, (list, tuple)) else tei
        sym_splits.append(
            {
                "train_min_ts_ns": int(ts_grid[tr].min()),
                "train_max_ts_ns": int(ts_grid[tr].max()),
                "test_min_ts_ns": int(ts_grid[te].min()),
                "test_max_ts_ns": int(ts_grid[te].max()),
            }
        )
    assert any(s["train_max_ts_ns"] >= s["test_min_ts_ns"] for s in sym_splits)

    sym_doc = copy.deepcopy(good_v2_bundle)
    sym_doc["admission"]["cpcv_causality"]["splits"] = sym_splits
    admit, denials = _eval_causal_policy(sym_doc)
    assert admit is False
    assert any("CPCV causality" in msg for msg in denials)

    # Empty splits, undersized purge gap, and <48 common ET trade dates MUST deny.
    empty_splits = copy.deepcopy(good_v2_bundle)
    empty_splits["admission"]["cpcv_causality"]["splits"] = []

    short_gap = copy.deepcopy(good_v2_bundle)
    short_gap["admission"]["cpcv_causality"]["splits"][0]["test_min_ts_ns"] = (
        short_gap["admission"]["cpcv_causality"]["splits"][0]["train_max_ts_ns"] + 1
    )

    low_et_dates = copy.deepcopy(good_v2_bundle)
    low_et_dates["admission"]["cpcv_causality"]["pbo_common_et_trade_dates"] = 47

    non_chrono = copy.deepcopy(good_v2_bundle)
    non_chrono["admission"]["cpcv_causality"]["chronological_train_strictly_before_test"] = False

    for variant in (empty_splits, short_gap, low_et_dates, non_chrono):
        admit_bad, denials_bad = _eval_causal_policy(variant)
        assert admit_bad is False
        assert any("CPCV causality" in msg for msg in denials_bad)

    zero_embargo = copy.deepcopy(good_v2_bundle)
    zero_embargo["fit"]["legs"]["primary"]["LONG"]["cpcv"]["embargo_min_ns"] = 0
    admit, denials = _eval_causal_policy(_reseal_doc(zero_embargo))
    assert admit is False
    assert (
        "fit primary LONG: CPCV purge_min_ns and embargo_min_ns must be positive "
        "and >= label_horizon_ns" in denials
    )

    zero_purge = copy.deepcopy(good_v2_bundle)
    zero_purge["holdout"]["legs"]["primary"]["SHORT"]["cpcv"]["purge_min_ns"] = 0
    admit, denials = _eval_causal_policy(_reseal_doc(zero_purge))
    assert admit is False
    assert (
        "holdout primary SHORT: CPCV purge_min_ns and embargo_min_ns must be positive "
        "and >= label_horizon_ns" in denials
    )


def test_p1_6_four_typed_counterexamples_and_future_timestamp_denied(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P1-6, P1-9, P1-10 & P2-2: Typed counterexamples, SHORT floats, clocks & boundaries."""
    # Review 06 Counterexample 1: fit.max_label_end_ns = null
    c1 = copy.deepcopy(good_v2_bundle)
    c1["fit"]["max_label_end_ns"] = None
    for variant in (c1, _reseal_doc(c1)):
        admit, denials = _eval_causal_policy(variant)
        assert admit is False
        assert (
            "fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows"
            in denials
        )

    # Review 06 Counterexample 2: holdout.max_input_ts_ns = 1792108800000000000 (1 ns past wall_ns)
    c2 = copy.deepcopy(good_v2_bundle)
    c2["holdout"]["max_input_ts_ns"] = PREWALL_WALL_UTC_NS + 1
    assert c2["holdout"]["max_input_ts_ns"] == 1_792_108_800_000_000_000
    for variant in (c2, _reseal_doc(c2)):
        admit, denials = _eval_causal_policy(variant)
        assert admit is False
        assert "holdout: custody boundary, hash chain, or timestamp bounds invalid" in denials

    # Review 06 Counterexample 3: admission.prospective.long_trades = "0"
    c3 = copy.deepcopy(good_v2_bundle)
    c3["admission"]["prospective"]["long_trades"] = "0"
    admit, denials = _eval_causal_policy(c3)
    assert admit is False
    assert any("prospective PAPER evidence" in msg for msg in denials)

    # Review 06 Counterexample 4: admission.delisted_coverage = "unknown"
    c4 = copy.deepcopy(good_v2_bundle)
    c4["admission"]["delisted_coverage"] = "unknown"
    admit, denials = _eval_causal_policy(c4)
    assert admit is False
    assert (
        "delisted availability or backtest universe delisted coverage invalid or below floor"
        in denials
    )

    # P2-2: Unconflated last_decision_ts_ns == EVAL_UTC_NS + 1 AND first==last==FUTURE_DEC27_NS.
    c5_last_plus_1 = copy.deepcopy(good_v2_bundle)
    c5_last_plus_1["admission"]["prospective"]["last_decision_ts_ns"] = EVAL_UTC_NS + 1
    admit, denials = _eval_causal_policy(c5_last_plus_1)
    assert admit is False
    assert any("prospective PAPER evidence" in msg for msg in denials)

    c5_future_both = copy.deepcopy(good_v2_bundle)
    c5_future_both["admission"]["prospective"]["first_decision_ts_ns"] = FUTURE_DEC27_NS
    c5_future_both["admission"]["prospective"]["last_decision_ts_ns"] = FUTURE_DEC27_NS
    admit, denials = _eval_causal_policy(c5_future_both)
    assert admit is False
    assert any("prospective PAPER evidence" in msg for msg in denials)

    # P1-9: ALL FOUR nested SHORT float-encoded integers (zero OPA memoization bleed).
    short_float_cases: list[tuple[str, tuple[str, ...], float]] = [
        ("purge", ("cpcv", "purge_min_ns"), 900_000_000_000.0),
        ("n_obs", ("falsification_1x", "n_obs"), 64.0),
        ("bar_close", ("causality_counts", "bar_close", "checked"), 64.0),
        ("sec_viol", ("causality_counts", "sec_acceptance", "violations"), 0.0),
    ]
    for label, key_path, bad_float in short_float_cases:
        sf = copy.deepcopy(good_v2_bundle)
        cursor: dict[str, Any] = sf["holdout"]["legs"]["primary"]["SHORT"]
        for k in key_path[:-1]:
            cursor = cursor[k]
        cursor[key_path[-1]] = bad_float
        admit, denials = _eval_causal_policy(_reseal_doc(sf))
        assert admit is False, label
        assert len(denials) >= 1, label

    # Float-encoded integer in prospective.long_trades.
    c6 = copy.deepcopy(good_v2_bundle)
    c6["admission"]["prospective"]["long_trades"] = 48.0
    admit, denials = _eval_causal_policy(c6)
    assert admit is False
    assert any("prospective PAPER evidence" in msg for msg in denials)

    # P1-10: Future generated_at_ns, null generated_at_ns, year-2100 clock, stale FIT universe.
    fut_gen = copy.deepcopy(good_v2_bundle)
    fut_gen["holdout"]["generated_at_ns"] = FUTURE_DEC27_NS
    admit, denials = _eval_causal_policy(_reseal_doc(fut_gen))
    assert admit is False
    assert any("generated_at_ns" in msg for msg in denials)

    null_gen = copy.deepcopy(good_v2_bundle)
    null_gen["holdout"]["generated_at_ns"] = None
    admit, denials = _eval_causal_policy(_reseal_doc(null_gen))
    assert admit is False
    assert any("generated_at_ns" in msg for msg in denials)

    y2100 = copy.deepcopy(good_v2_bundle)
    y2100["admission"]["evaluation_utc_ns"] = YEAR_2100_NS
    y2100["admission"]["prospective"]["last_decision_ts_ns"] = YEAR_2100_NS - 1
    admit, denials = _eval_causal_policy(y2100)
    assert admit is False
    assert any("evaluation clock" in msg for msg in denials)

    stale_univ = copy.deepcopy(good_v2_bundle)
    stale_univ["fit"]["max_input_ts_ns"] = PREWALL_FIT_MAX_UTC_NS - 86_400_000_000_000
    stale_univ["fit"]["max_label_end_ns"] = PREWALL_FIT_MAX_UTC_NS - 86_400_000_000_000
    admit, denials = _eval_causal_policy(_reseal_doc(stale_univ))
    assert admit is False
    assert (
        "fit: input, label, or universe crosses 2026-10-01 or accesses holdout/post-wall rows"
        in denials
    )

    # Empty input fails closed.
    admit, denials = _eval_causal_policy({})
    assert admit is False
    assert len(denials) >= 18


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
    assert CAUSAL_POLICY.is_file()
    assert CAUSAL_POLICY_TEST.is_file()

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
