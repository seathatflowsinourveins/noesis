"""Head-policy OPA verification for policy/causal_promotion.rego (L11-T1 / ADR-0062).

Closes Review 06 P1-1..P1-6 & P2-1..P2-3, Round 1 P1-1..P1-11 & P2-1..P2-2, and
Round 2 P1-01..P1-11 & P2-01..P2-03 without weakening `.github/workflows/policy-gate.yml`
or `policy/live_surface.rego`: executes `opa check --strict`, `opa fmt -d`, standalone
and full `opa test`, Draft 2020-12 / Python `provenance.py` validation of both Python
and Rego fixtures, and direct `opa eval` positive/negative counterexamples inside
regular CI pytest shards.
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

SEALED_OCTOBER_MODE = "october_sealed_2026_10_02_to_15"

EVAL_UTC_NS = 1_798_315_200_000_000_000  # 2026-12-26T20:00:00Z
FUTURE_DEC27_NS = 1_798_400_000_000_000_000  # 2026-12-27T19:33:20Z (Review 06 P1-6)
YEAR_2100_NS = 4_102_444_800_000_000_000  # 2100-01-01T00:00:00Z
SEC_ACCEPTED_NS = 1_790_863_200_000_000_000  # 2026-10-01T14:00:00Z (10:00:00 ET)
SEC_LAG_NS = 90_000_000_000  # 90 s measured dissemination lag
SEC_OBSERVED_NS = SEC_ACCEPTED_NS + SEC_LAG_NS  # 2026-10-01T14:01:30Z (10:01:30 ET)
SEC_DECISION_NS = SEC_OBSERVED_NS + 210_000_000_000  # 2026-10-01T14:05:00Z
PREREG_REG_NS = 1_792_503_000_000_000_000  # 2026-10-20T13:30:00Z
FIRST_DEC_NS = 1_793_629_800_000_000_000  # 2026-11-02T14:30:00Z
LAST_DEC_NS = 1_798_058_700_000_000_000  # 2026-12-23T20:45:00Z
HORIZON_NS = 900_000_000_000  # 15m label horizon

SPA_ARMS: list[str] = ["loser_arm", "other_winner", "primary"]

DATASET_SHA = hashlib.sha256(b"noesis:adr0062:dataset:v2").hexdigest()
CATALOG_SHA = hashlib.sha256(b"noesis:adr0062:catalog:v2").hexdigest()
UNIVERSE_SHA = hashlib.sha256(b"noesis:adr0062:universe:v2").hexdigest()
LEDGER_ENTRIES_SHA = hashlib.sha256(b"noesis:adr0062:ledger-entries:v2").hexdigest()
BROKER_RECEIPTS_SHA = hashlib.sha256(b"noesis:adr0062:broker-receipts:v2").hexdigest()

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


def _canonical_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _canonical_sha256(obj: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _canonical_manifest_json(manifest: dict[str, Any]) -> str:
    body = {str(k): v for k, v in manifest.items() if str(k) != "manifest_sha256"}
    return _canonical_json(body)


def _prospective_lineage_sha256(prospective: dict[str, Any]) -> str:
    return _canonical_sha256(
        {
            "decision_ledger_sha256": prospective["decision_ledger_sha256"],
            "leg_identities": prospective["leg_identities"],
            "prereg_sha256": prospective["prereg_sha256"],
            "receipt_bundle_sha256": prospective["receipt_bundle_sha256"],
            "selected_strategy_id": prospective["selected_strategy_id"],
        }
    )


def _build_prospective(
    *,
    selected_strategy_id: str,
    leg_identities: dict[str, dict[str, str]],
    prereg_sha256: str,
    ledger_entries_sha256: str = LEDGER_ENTRIES_SHA,
    broker_receipts_sha256: str = BROKER_RECEIPTS_SHA,
) -> dict[str, Any]:
    dlm = {
        "selected_strategy_id": selected_strategy_id,
        "prereg_sha256": prereg_sha256,
        "leg_identities": copy.deepcopy(leg_identities),
        "ledger_entries_sha256": ledger_entries_sha256,
    }
    ledger_digest = _canonical_sha256(dlm)
    rbm = {
        "selected_strategy_id": selected_strategy_id,
        "prereg_sha256": prereg_sha256,
        "leg_identities": copy.deepcopy(leg_identities),
        "decision_ledger_sha256": ledger_digest,
        "broker_receipts_sha256": broker_receipts_sha256,
    }
    receipt_digest = _canonical_sha256(rbm)
    prospective: dict[str, Any] = {
        "selected_strategy_id": selected_strategy_id,
        "leg_identities": copy.deepcopy(leg_identities),
        "prereg_registered_ns": PREREG_REG_NS,
        "first_decision_ts_ns": FIRST_DEC_NS,
        "last_decision_ts_ns": LAST_DEC_NS,
        "prereg_sha256": prereg_sha256,
        "decision_ledger_manifest": dlm,
        "decision_ledger_sha256": ledger_digest,
        "receipt_bundle_manifest": rbm,
        "receipt_bundle_sha256": receipt_digest,
        "long_trades": 48,
        "short_trades": 48,
        "all_six_gates_passed": True,
        "excess_return_mean_positive": True,
        "unbound_rows_excluded": True,
    }
    prospective["receipt_lineage_sha256"] = _prospective_lineage_sha256(prospective)
    return prospective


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


def _build_leg_identities(manifest: dict[str, Any], strat: str) -> dict[str, dict[str, str]]:
    return {
        d: {
            "definition_id": manifest["legs"][strat][d]["definition_id"],
            "params_sha256": manifest["legs"][strat][d]["params_sha256"],
            "source_sha256": manifest["legs"][strat][d]["source_sha256"],
        }
        for d in ("LONG", "SHORT", "COMBINED")
    }


def _build_preregistration_doc(fit: dict[str, Any]) -> dict[str, Any]:
    return {
        "arms": {strat: _build_leg_identities(fit, strat) for strat in fit["legs"]},
        "thresholds": copy.deepcopy(fit["thresholds"]),
    }


def _build_chronological_splits(count: int = 56) -> list[dict[str, int]]:
    base = 1_730_000_000_000_000_000
    day = 86_400_000_000_000
    hour = 3_600_000_000_000
    return [
        {
            "fold_id": i,
            "train_min_ts_ns": PREWALL_FIT_START_UTC_NS,
            "train_max_ts_ns": base + i * day,
            "test_min_ts_ns": base + i * day + hour,
            "test_max_ts_ns": base + i * day + day,
        }
        for i in range(count)
    ]


def _prepare_causal_v2_manifest(
    *,
    window: str,
    refit_per_fold: bool,
    parent_manifest_sha256: str | None = None,
    prereg_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = _build_full_manifest_v2_payload(
        window=window,
        synthetic=False,
        parent_manifest_sha256=parent_manifest_sha256,
    )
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
    prereg_doc = _build_preregistration_doc(raw)
    raw["prereg_sha256"] = prereg_sha256 or _canonical_sha256(prereg_doc)
    built = build_unified_sota_backtest_manifest_v2(raw)
    validate_unified_sota_backtest_manifest_v2(built)
    validator = jsonschema.Draft202012Validator(load_unified_sota_backtest_manifest_v2_schema())
    schema_errors = list(validator.iter_errors(built))
    assert schema_errors == [], [e.message for e in schema_errors[:5]]
    return built, prereg_doc


def _build_admission(
    fit: dict[str, Any],
    holdout: dict[str, Any],
    prereg_doc: dict[str, Any],
) -> dict[str, Any]:
    prospective = _build_prospective(
        selected_strategy_id="primary",
        leg_identities=_build_leg_identities(fit, "primary"),
        prereg_sha256=fit["prereg_sha256"],
    )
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
        "preregistration_doc": prereg_doc,
        "holdout_custody": {
            "mode": SEALED_OCTOBER_MODE,
            "new_october_reads": 0,
            "derivative_october_testing": False,
        },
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
            "splits": _build_chronological_splits(56),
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
    fit, prereg_doc = _prepare_causal_v2_manifest(window="FIT", refit_per_fold=True)
    holdout, _ = _prepare_causal_v2_manifest(
        window="HOLDOUT",
        refit_per_fold=False,
        parent_manifest_sha256=fit["manifest_sha256"],
        prereg_sha256=fit["prereg_sha256"],
    )
    return {
        "fit": fit,
        "holdout": holdout,
        "fit_canonical_json": _canonical_manifest_json(fit),
        "holdout_canonical_json": _canonical_manifest_json(holdout),
        "admission": _build_admission(fit, holdout, prereg_doc),
    }


def _parse_opa_pass_count(stdout: str) -> tuple[int, int]:
    match = re.search(r"PASS:\s*(\d+)/(\d+)", stdout)
    assert match is not None, f"Missing PASS count in opa test output:\n{stdout}"
    return int(match.group(1)), int(match.group(2))


def test_opa_strict_check_format_and_policy_suite() -> None:
    """Strict OPA checks, direct causal test count >= 33, and Rego good v2 parity."""
    chk = _run_opa("check", "--strict", "policy/")
    assert chk.returncode == 0, chk.stdout + chk.stderr

    fmt = _run_opa("fmt", "-d", "policy/")
    assert fmt.returncode == 0 and fmt.stdout == "", fmt.stdout + fmt.stderr

    causal_tst = _run_opa(
        "test",
        "--fail-on-empty",
        "--strict-builtin-errors",
        str(CAUSAL_POLICY),
        str(CAUSAL_POLICY_TEST),
    )
    assert causal_tst.returncode == 0, causal_tst.stdout + causal_tst.stderr
    c_passed, c_total = _parse_opa_pass_count(causal_tst.stdout)
    assert c_passed == c_total and c_passed >= 33, (c_passed, c_total)

    full_tst = _run_opa("test", "--fail-on-empty", "--strict-builtin-errors", "policy/")
    assert full_tst.returncode == 0, full_tst.stdout + full_tst.stderr
    f_passed, f_total = _parse_opa_pass_count(full_tst.stdout)
    assert f_passed == f_total and f_passed >= 162, (f_passed, f_total)

    # Prove policy/causal_promotion_test.rego's `good` fixture passes genuine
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
    """P1-03 & P2-01: Authentic v2 manifests admit, including &/< /> parity & strict preimages."""
    admit, denials = _eval_causal_policy(good_v2_bundle)
    assert admit is True, sorted(denials)
    assert denials == set()

    # Printable ASCII containing &, <, >, / matches Python provenance.py byte-for-byte.
    special_study = copy.deepcopy(good_v2_bundle)
    special_study["fit"]["study_id"] = "R&D <alpha> / beta"
    special_study = _reseal_doc(special_study)
    validate_unified_sota_backtest_manifest_v2(special_study["fit"])
    validate_unified_sota_backtest_manifest_v2(special_study["holdout"])
    admit_s, denials_s = _eval_causal_policy(special_study)
    assert admit_s is True, sorted(denials_s)
    assert denials_s == set()

    # P2-01: Printable ASCII strategy IDs ("R&D", "A<B>", "A/B") admit cleanly across
    # FIT, HOLDOUT, preregistration_doc, and prospective PAPER manifests/lineage.
    for sid in ("R&D", "A<B>", "A/B"):
        doc = copy.deepcopy(good_v2_bundle)
        doc["fit"]["legs"][sid] = doc["fit"]["legs"].pop("primary")
        doc["holdout"]["legs"][sid] = doc["holdout"]["legs"].pop("primary")
        new_pd = _build_preregistration_doc(doc["fit"])
        new_psha = _canonical_sha256(new_pd)
        doc["fit"]["prereg_sha256"] = new_psha
        doc["holdout"]["prereg_sha256"] = new_psha
        doc["admission"]["kind"] = sid
        doc["admission"]["selected_strategy_id"] = sid
        doc["admission"]["preregistered_spa_arms"] = sorted(doc["fit"]["legs"])
        doc["admission"]["declared_spa_arms"] = sorted(doc["fit"]["legs"])
        doc["admission"]["preregistration_doc"] = new_pd
        doc["admission"]["prospective"] = _build_prospective(
            selected_strategy_id=sid,
            leg_identities=_build_leg_identities(doc["fit"], sid),
            prereg_sha256=new_psha,
        )
        doc = _reseal_doc(doc)
        validate_unified_sota_backtest_manifest_v2(doc["fit"])
        validate_unified_sota_backtest_manifest_v2(doc["holdout"])
        admit_id, denials_id = _eval_causal_policy(doc)
        assert admit_id is True, (sid, sorted(denials_id))
        assert denials_id == set()

    # Non-ASCII "café" is cleanly rejected by the printable-ASCII canonical scope (zero divergence).
    cafe_doc = copy.deepcopy(good_v2_bundle)
    cafe_doc["fit"]["study_id"] = "café"
    cafe_doc = _reseal_doc(cafe_doc)
    admit_cafe, denials_cafe = _eval_causal_policy(cafe_doc)
    assert admit_cafe is False
    assert any("canonical seals" in msg for msg in denials_cafe)

    # P1-03: Trailing space, duplicate raw key, & preimage float — EVEN WITH recomputed SHA-256!
    for label, mutated_raw in (
        ("trailing_space", good_v2_bundle["holdout_canonical_json"] + " "),
        (
            "duplicate_key",
            good_v2_bundle["holdout_canonical_json"].replace(
                '"live_execution_enabled":false',
                '"live_execution_enabled":true,"live_execution_enabled":false',
            ),
        ),
        (
            "preimage_float",
            good_v2_bundle["holdout_canonical_json"].replace('"n_obs":64', '"n_obs":64.0'),
        ),
    ):
        bad = copy.deepcopy(good_v2_bundle)
        bad_sha = hashlib.sha256(mutated_raw.encode("utf-8")).hexdigest()
        bad["holdout_canonical_json"] = mutated_raw
        bad["holdout"]["manifest_sha256"] = bad_sha
        bad["admission"]["manifest_seals"]["holdout"]["verified_canonical_sha256"] = bad_sha
        admit_bad, denials_bad = _eval_causal_policy(bad)
        assert admit_bad is False, label
        assert any("canonical seals" in msg for msg in denials_bad), (label, denials_bad)

    # Unconflated exact evaluation-clock boundary (last_decision_ts_ns == EVAL_UTC_NS) admits.
    exact_clock = copy.deepcopy(good_v2_bundle)
    exact_clock["admission"]["prospective"]["last_decision_ts_ns"] = EVAL_UTC_NS
    admit_exact, denials_exact = _eval_causal_policy(exact_clock)
    assert admit_exact is True, sorted(denials_exact)
    assert denials_exact == set()


def test_superseded_non_overlapping_forward_window_admits(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P1-01/P1-02: Forward-window supersession remains fail-closed until committed ADR & v3 schema.

    Node ID retained verbatim for Mode B `.test_durations` parity.
    """
    fwd_mode = copy.deepcopy(good_v2_bundle)
    fwd_mode["admission"]["holdout_custody"]["mode"] = "superseded_forward_window"

    legacy_mode = copy.deepcopy(good_v2_bundle)
    legacy_mode["admission"]["holdout_custody"]["mode"] = "preserved_sealed_october"

    self_registry = copy.deepcopy(fwd_mode)
    self_registry["accepted_superseding_adrs"] = {
        "ADR-9999": {"adr_id": "ADR-9999", "status": "Accepted", "supersedes": "ADR-0050"}
    }

    post_wall_rows = copy.deepcopy(good_v2_bundle)
    post_wall_rows["holdout"]["post_wall_rows_accessed"] = 1000
    post_wall_rows = _reseal_doc(post_wall_rows)

    for label, variant in (
        ("superseded_forward_window", fwd_mode),
        ("legacy_mode_string", legacy_mode),
        ("self_supplied_registry", self_registry),
        ("post_wall_rows_1000", post_wall_rows),
    ):
        admit, denials = _eval_causal_policy(variant)
        assert admit is False, label
        assert "holdout: custody boundary, hash chain, or timestamp bounds invalid" in denials


def test_p1_1_holdout_leakage_and_refit_boundary_denied(
    good_v2_bundle: dict[str, Any],
) -> None:
    """Refuse HOLDOUT refit or params_fitted on ANY strategy/leg (including COMBINED)."""
    for strat, leg in (("primary", "LONG"), ("primary", "COMBINED"), ("other_winner", "LONG")):
        bad_refit = copy.deepcopy(good_v2_bundle)
        bad_refit["holdout"]["legs"][strat][leg]["cpcv"]["refit_per_fold"] = True
        admit, denials = _eval_causal_policy(_reseal_doc(bad_refit))
        assert admit is False, (strat, leg)
        assert any(f"holdout {strat} {leg}:" in msg for msg in denials), denials

    bad_params = copy.deepcopy(good_v2_bundle)
    bad_params["holdout"]["legs"]["primary"]["LONG"]["cpcv"]["params_fitted"] = ["threshold_z"]
    admit, denials = _eval_causal_policy(_reseal_doc(bad_params))
    assert admit is False
    assert any("holdout primary LONG:" in msg and "params_fitted" in msg for msg in denials)

    bad_fit_refit = copy.deepcopy(good_v2_bundle)
    bad_fit_refit["fit"]["legs"]["primary"]["SHORT"]["cpcv"]["refit_per_fold"] = False
    admit, denials = _eval_causal_policy(_reseal_doc(bad_fit_refit))
    assert admit is False
    assert "fit primary SHORT: CPCV must refit per fold inside FIT <= 2026-10-01" in denials

    bad_reads = copy.deepcopy(good_v2_bundle)
    bad_reads["admission"]["holdout_custody"]["new_october_reads"] = 1
    admit, denials = _eval_causal_policy(bad_reads)
    assert admit is False
    assert "holdout: custody boundary, hash chain, or timestamp bounds invalid" in denials


def test_p1_2_sec_bare_acceptance_and_mef_pos462b_denied(
    good_v2_bundle: dict[str, Any],
) -> None:
    """Reject SEC post-decision/bare-acceptance/S-3MEF clocks & non-allowlisted ATS roles."""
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

    after_last = copy.deepcopy(good_v2_bundle)
    after_last["admission"]["sec_clock"]["accepted_ts_ns"] = LAST_DEC_NS + 1
    after_last["admission"]["sec_clock"]["observed_public_ts_ns"] = LAST_DEC_NS + 1 + SEC_LAG_NS
    after_last["admission"]["sec_clock"]["decision_ts_ns"] = LAST_DEC_NS + 1 + SEC_LAG_NS
    admit, denials = _eval_causal_policy(after_last)
    assert admit is False
    assert any("SEC clock" in msg for msg in denials)

    s3mef_raw = copy.deepcopy(good_v2_bundle)
    s3mef_raw["admission"]["sec_clock"]["events"][1]["known_at_ns"] = s3mef_raw["admission"][
        "sec_clock"
    ]["events"][1]["accepted_ts_ns"]
    admit, denials = _eval_causal_policy(s3mef_raw)
    assert admit is False
    assert any("SEC clock" in msg for msg in denials)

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
    """P1-07, P1-09, P1-10, P1-11: Seals, FIT==HOLDOUT thresholds, Gate 1, stats, & PIT checks."""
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

    # P1-07: HOLDOUT relaxing FIT spa_alpha (0.02 -> 0.05 with spa_p_upper=0.04) MUST deny.
    relaxed_spa = copy.deepcopy(good_v2_bundle)
    relaxed_spa["fit"]["thresholds"]["spa_alpha"] = 0.02
    relaxed_spa["holdout"]["thresholds"]["spa_alpha"] = 0.05
    relaxed_spa["holdout"]["joint_spa"]["2x"]["spa_p_upper"] = 0.04
    admit, denials = _eval_causal_policy(_reseal_doc(relaxed_spa))
    assert admit is False
    assert any("thresholds" in msg for msg in denials)

    # Direct manifest mutations + P1-09 + P1-10 + P1-11 counterexamples.
    mutations: list[tuple[str, Any]] = []

    no_split = copy.deepcopy(good_v2_bundle)
    del no_split["fit"]["split_config"]
    mutations.append(("remove_split_config", no_split))

    ext_tuning = copy.deepcopy(good_v2_bundle)
    ext_tuning["fit"]["split_config"]["tuning_window"] = "2024-01-01..2026-10-15"
    mutations.append(("extend_tuning_window", ext_tuning))

    oct2_univ = copy.deepcopy(good_v2_bundle)
    oct2_univ["holdout"]["universe_selected_at_ns"] = PREWALL_HOLDOUT_START_UTC_NS
    mutations.append(("holdout_universe_oct2", oct2_univ))

    bar_zero = copy.deepcopy(good_v2_bundle)
    bar_zero["fit"]["legs"]["primary"]["LONG"]["causality_counts"]["bar_close"]["checked"] = 0
    mutations.append(("bar_close_checked_zero", bar_zero))

    dsr_zero = copy.deepcopy(good_v2_bundle)
    dsr_zero["holdout"]["legs"]["primary"]["SHORT"]["falsification_2x"]["dsr"] = 0.0
    mutations.append(("falsification_2x_dsr_zero", dsr_zero))

    wrong_2x = copy.deepcopy(good_v2_bundle)
    wrong_2x["holdout"]["legs"]["primary"]["SHORT"]["falsification_2x"]["cost_bps_per_side"] = (
        "4.00"
    )
    mutations.append(("wrong_2x_cost_4bps", wrong_2x))

    # P1-09: Gate 1 contradictory L1 evidence.
    bad_markout = copy.deepcopy(good_v2_bundle)
    bad_markout["holdout"]["legs"]["primary"]["SHORT"]["l1"]["markout_bps"] = -21.0
    mutations.append(("p1_09_markout_minus21", bad_markout))

    not_sub = copy.deepcopy(good_v2_bundle)
    not_sub["holdout"]["legs"]["primary"]["SHORT"]["l1"]["passive_order_submitted"] = False
    mutations.append(("p1_09_passive_submitted_false", not_sub))

    eng_err = copy.deepcopy(good_v2_bundle)
    eng_err["holdout"]["legs"]["primary"]["SHORT"]["l1"]["replay_audit"]["order_outcomes"][0][
        "engine_error"
    ] = True
    mutations.append(("p1_09_engine_error_true", eng_err))

    # P1-10: Strict pbo < 0.50, min_trl_obs_ratio <= 1.0, hlz_t_hurdle >= floor, observed_oos_paths.
    pbo_half = copy.deepcopy(good_v2_bundle)
    pbo_half["holdout"]["legs"]["primary"]["SHORT"]["falsification_2x"]["pbo"] = 0.5
    mutations.append(("p1_10_pbo_eq_half", pbo_half))

    mintrl_2 = copy.deepcopy(good_v2_bundle)
    mintrl_2["holdout"]["legs"]["primary"]["SHORT"]["falsification_2x"]["min_trl_obs_ratio"] = 2.0
    mutations.append(("p1_10_mintrl_2", mintrl_2))

    zero_oos = copy.deepcopy(good_v2_bundle)
    zero_oos["holdout"]["legs"]["primary"]["SHORT"]["cpcv"]["observed_oos_paths"] = 0
    mutations.append(("p1_10_observed_oos_paths_0", zero_oos))

    zero_hlz = copy.deepcopy(good_v2_bundle)
    zero_hlz["fit"]["thresholds"]["hlz_t_hurdle"] = 0.0
    zero_hlz["holdout"]["thresholds"]["hlz_t_hurdle"] = 0.0
    zero_hlz_pd = _build_preregistration_doc(zero_hlz["fit"])
    zero_hlz_psha = _canonical_sha256(zero_hlz_pd)
    zero_hlz["fit"]["prereg_sha256"] = zero_hlz_psha
    zero_hlz["holdout"]["prereg_sha256"] = zero_hlz_psha
    zero_hlz["admission"]["preregistration_doc"] = zero_hlz_pd
    zero_hlz["admission"]["prospective"] = _build_prospective(
        selected_strategy_id="primary",
        leg_identities=_build_leg_identities(zero_hlz["fit"], "primary"),
        prereg_sha256=zero_hlz_psha,
    )
    mutations.append(("p1_10_hlz_hurdle_0", zero_hlz))

    # P1-11: Protective exit reserve >= 0.10, all_triggers_scored=True, mtf_asof_lag_ns >= 0.
    zero_res = copy.deepcopy(good_v2_bundle)
    zero_res["holdout"]["legs"]["primary"]["SHORT"]["risk_invariants"][
        "protective_exit_rate_reserve_pct"
    ] = "0.0000"
    mutations.append(("p1_11_exit_reserve_zero", zero_res))

    unscored = copy.deepcopy(good_v2_bundle)
    unscored["holdout"]["legs"]["primary"]["SHORT"]["all_triggers_scored"] = False
    mutations.append(("p1_11_all_triggers_scored_false", unscored))

    neg_mtf = copy.deepcopy(good_v2_bundle)
    neg_mtf["holdout"]["mtf_asof_lag_ns"] = -1
    mutations.append(("p1_11_mtf_asof_lag_minus1", neg_mtf))

    for label, variant in mutations:
        admit_bad, denials_bad = _eval_causal_policy(_reseal_doc(variant))
        assert admit_bad is False, label
        assert len(denials_bad) >= 1, label


def test_p1_4_spa_arm_equality_and_selected_leg_1x_2x_binding_denied(
    good_v2_bundle: dict[str, Any],
) -> None:
    """P1-06, P1-08 & P2-03: All-arm prereg binding, unforgeable PAPER receipts, & placeholders."""
    # P1-06: Replacing non-selected other_winner.SHORT.source_sha256 with primary's digest denies.
    sub_other = copy.deepcopy(good_v2_bundle)
    sub_other["holdout"]["legs"]["other_winner"]["SHORT"]["source_sha256"] = STRATEGY_IDS[
        "primary"
    ][1]
    admit, denials = _eval_causal_policy(_reseal_doc(sub_other))
    assert admit is False
    assert any("preregistration content binding" in msg for msg in denials)

    # P1-06: Setting non-selected loser_arm.SHORT.params_sha256 to 64 zeroes denies.
    zero_loser = copy.deepcopy(good_v2_bundle)
    zero_loser["holdout"]["legs"]["loser_arm"]["SHORT"]["params_sha256"] = "0" * 64
    admit, denials = _eval_causal_policy(_reseal_doc(zero_loser))
    assert admit is False
    assert any("preregistration content binding" in msg for msg in denials)

    # P1-06: Removing loser_arm from BOTH manifests & BOTH admission arrays while retaining
    # the original prereg_sha256 MUST deny (both with original & mutated preregistration_doc).
    drop_both = copy.deepcopy(good_v2_bundle)
    del drop_both["fit"]["legs"]["loser_arm"]
    del drop_both["holdout"]["legs"]["loser_arm"]
    drop_both["admission"]["preregistered_spa_arms"] = ["other_winner", "primary"]
    drop_both["admission"]["declared_spa_arms"] = ["other_winner", "primary"]
    drop_both_sealed = _reseal_doc(drop_both)
    admit1, denials1 = _eval_causal_policy(drop_both_sealed)
    assert admit1 is False
    assert any("preregistration content binding" in msg for msg in denials1)

    drop_doc = copy.deepcopy(drop_both_sealed)
    del drop_doc["admission"]["preregistration_doc"]["arms"]["loser_arm"]
    admit2, denials2 = _eval_causal_policy(drop_doc)
    assert admit2 is False
    assert any("preregistration content binding" in msg for msg in denials2)

    # Removing other_winner.LONG from FIT 2x panel MUST deny.
    dropped_2x_cell = copy.deepcopy(good_v2_bundle)
    dropped_2x_cell["fit"]["legs"]["other_winner"]["LONG"]["joint_spa_member_2x"] = False
    admit, denials = _eval_causal_policy(_reseal_doc(dropped_2x_cell))
    assert admit is False
    assert "SPA arm membership mismatch or selected strategy unbound" in denials

    # P1-08: Switch kind/selected_strategy_id/prospective.selected_strategy_id/leg_identities to
    # other_winner AND recompute receipt_lineage_sha256 while preserving primary's digests -> DENY!
    sw = copy.deepcopy(good_v2_bundle)
    sw["admission"]["kind"] = "other_winner"
    sw["admission"]["selected_strategy_id"] = "other_winner"
    sw_p = sw["admission"]["prospective"]
    sw_p["selected_strategy_id"] = "other_winner"
    sw_p["leg_identities"] = _build_leg_identities(sw["fit"], "other_winner")
    sw_p["receipt_lineage_sha256"] = _prospective_lineage_sha256(sw_p)
    admit, denials = _eval_causal_policy(sw)
    assert admit is False
    assert any("unbound to strategy revision" in msg for msg in denials)

    # P2-03: Isolated placeholder-digest tests — recompute ALL dependent hashes so ONLY the
    # placeholder guard fires (zero conflation with lineage mismatch).
    zeros = "0" * 64
    for kwargs in (
        {"ledger_entries_sha256": zeros, "broker_receipts_sha256": BROKER_RECEIPTS_SHA},
        {"ledger_entries_sha256": LEDGER_ENTRIES_SHA, "broker_receipts_sha256": zeros},
    ):
        ph = copy.deepcopy(good_v2_bundle)
        ph["admission"]["prospective"] = _build_prospective(
            selected_strategy_id="primary",
            leg_identities=_build_leg_identities(ph["fit"], "primary"),
            prereg_sha256=ph["fit"]["prereg_sha256"],
            **kwargs,
        )
        admit_ph, denials_ph = _eval_causal_policy(ph)
        assert admit_ph is False, kwargs
        assert any("prospective PAPER evidence" in msg for msg in denials_ph)

    # Selected HOLDOUT COMBINED / SHORT ineligible & 2x joint SPA fail MUST deny.
    comb_fail = copy.deepcopy(good_v2_bundle)
    comb_fail["holdout"]["legs"]["primary"]["COMBINED"]["promotion_eligible"] = False
    comb_fail["holdout"]["legs"]["primary"]["COMBINED"]["joint_spa_member_2x"] = False
    admit, denials = _eval_causal_policy(_reseal_doc(comb_fail))
    assert admit is False
    assert (
        "holdout COMBINED: selected strategy leg is not promotion_eligible "
        "across 1x and 2x cost panels" in denials
    )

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
    """P1-05 & P2-02: Live integer-grid _cpcv(), partial splits, copies, & non-selected horizon."""
    # P2-02: Exact integer arithmetic grid strictly inside [FIT_START, FIT_MAX] (zero rounding).
    n_obs = 48
    step = (PREWALL_FIT_MAX_UTC_NS - PREWALL_FIT_START_UTC_NS) // (n_obs - 1)
    ts_grid = [PREWALL_FIT_START_UTC_NS + i * step for i in range(n_obs)]
    assert ts_grid[0] == PREWALL_FIT_START_UTC_NS
    assert ts_grid[-1] <= PREWALL_FIT_MAX_UTC_NS

    sym_splits = []
    for idx, (tri, tei) in enumerate(_cpcv().split(np.zeros((n_obs, 1)))):
        tr = np.concatenate(tri) if isinstance(tri, (list, tuple)) else tri
        te = np.concatenate(tei) if isinstance(tei, (list, tuple)) else tei
        sym_splits.append(
            {
                "fold_id": idx,
                "train_min_ts_ns": ts_grid[int(tr.min())],
                "train_max_ts_ns": ts_grid[int(tr.max())],
                "test_min_ts_ns": ts_grid[int(te.min())],
                "test_max_ts_ns": ts_grid[int(te.max())],
            }
        )
    assert len(sym_splits) == 56
    assert any(s["train_max_ts_ns"] >= s["test_min_ts_ns"] for s in sym_splits)
    final_chrono = [s for s in sym_splits if s["train_max_ts_ns"] < s["test_min_ts_ns"]][-1]

    # Case 1: All 56 symmetric splits -> DENIED purely on chronological ordering.
    sym_doc = copy.deepcopy(good_v2_bundle)
    sym_doc["admission"]["cpcv_causality"]["splits"] = sym_splits

    # Case 2 (P1-05): Submitting ONLY the final chronological split (1 != 56) -> DENIED.
    only_final = copy.deepcopy(good_v2_bundle)
    only_final["admission"]["cpcv_causality"]["splits"] = [dict(final_chrono, fold_id=0)]

    # Case 3 (P1-05): 56 copies of that final split (even with fold_id 0..55) -> DENIED.
    copies_56 = copy.deepcopy(good_v2_bundle)
    copies_56["admission"]["cpcv_causality"]["splits"] = [
        dict(final_chrono, fold_id=i) for i in range(56)
    ]

    # Case 4 (P1-05): Non-selected loser_arm.SHORT 2h purge & horizon > 1h split gap -> DENIED.
    loser_2h = copy.deepcopy(good_v2_bundle)
    two_hours = 7_200_000_000_000
    loser_cpcv = loser_2h["fit"]["legs"]["loser_arm"]["SHORT"]["cpcv"]
    loser_cpcv["label_horizon_ns"] = two_hours
    loser_cpcv["purge_min_ns"] = two_hours
    loser_cpcv["embargo_min_ns"] = two_hours
    loser_2h = _reseal_doc(loser_2h)

    low_et_dates = copy.deepcopy(good_v2_bundle)
    low_et_dates["admission"]["cpcv_causality"]["pbo_common_et_trade_dates"] = 47

    for label, variant in (
        ("all_56_symmetric_splits", sym_doc),
        ("only_final_split", only_final),
        ("56_copies_same_split", copies_56),
        ("loser_arm_2h_horizon", loser_2h),
        ("low_et_dates", low_et_dates),
    ):
        admit_bad, denials_bad = _eval_causal_policy(variant)
        assert admit_bad is False, label
        assert any("CPCV causality" in msg for msg in denials_bad), (label, denials_bad)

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
    """P1-04 & P1-6: Typed counterexamples, ALL 8 SHORT floats (unsealed & resealed), & clocks."""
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

    # Unconflated last_decision_ts_ns == EVAL_UTC_NS + 1 AND first==last==FUTURE_DEC27_NS.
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

    # P1-04: ALL EIGHT nested SHORT float-encoded integers (tested BOTH unsealed AND resealed!).
    short_float_cases: list[tuple[str, tuple[str, ...], float]] = [
        ("observed_splits", ("cpcv", "observed_splits"), 56.0),
        ("events_replayed", ("l1", "events_replayed"), 21400.0),
        ("spa_reps", ("falsification_1x", "spa_reps"), 300.0),
        ("hac_lags", ("falsification_2x", "hac_lags"), 3.0),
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
        for mode_lbl, variant in (("unsealed", sf), ("resealed", _reseal_doc(sf))):
            admit, denials = _eval_causal_policy(variant)
            assert admit is False, (label, mode_lbl)
            assert len(denials) >= 1, (label, mode_lbl)

    c6 = copy.deepcopy(good_v2_bundle)
    c6["admission"]["prospective"]["long_trades"] = 48.0
    admit, denials = _eval_causal_policy(c6)
    assert admit is False
    assert any("prospective PAPER evidence" in msg for msg in denials)

    # Future generated_at_ns, null generated_at_ns, year-2100 clock, stale FIT universe.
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

    admit, denials = _eval_causal_policy({})
    assert admit is False
    assert len(denials) >= 18


def test_p2_2_vendor_delisted_availability_separated_from_universe_coverage(
    good_v2_bundle: dict[str, Any],
) -> None:
    """Passing 48/50 vendor pilot MUST NOT pass when backtest universe delisted ratio is 0."""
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
    """Regular CI shards and release install locked OPA; policy-gate stays intact."""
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
