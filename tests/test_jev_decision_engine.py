"""Comprehensive unit & adversarial tests for Wave 36 ADR-0048 JEV Decision Engine."""

from __future__ import annotations

import ast
import decimal
import hashlib
import sys
import types
from datetime import UTC, datetime, timedelta
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Any, Self, cast

import numpy as np
import pytest
from evals.jev_decision_engine import (
    ABSTAIN_OPTION,
    BANNED_TDM_REPOS,
    DEFAULT_CONTEXT_METADATA_ALLOWLIST,
    DEFAULT_CONTEXT_METADATA_ENUMS,
    IMMUTABLE_RISK_PY_SHA256,
    LIVE_EXECUTION_ENABLED,
    MAC_BROKER_PORTS,
    OFFICIAL_JEV_ORG,
    ORDER_ELIGIBLE,
    PAPER_ONLY,
    SEMI_AUTO_CONFIRMED,
    TRACK_1_DEFAULT_POLICY,
    BlindAuditError,
    CalibrationTradeRow,
    DeterministicMathMismatchError,
    EarlyIgnitionSignal,
    FirewallViolationError,
    HistoricalBaseRateEvidence,
    HistoricalPriorShiftCalibrator,
    JevDecisionEngineError,
    JevDecisionReceipt,
    MeanEdgeConfidenceBound,
    ModelBaseRateEvidence,
    OrderAggregationError,
    PitIntegrityError,
    PriorShiftCalibrationError,
    ReceiptVerificationError,
    SplitConformalInterval,
    TabularSerializationError,
    UnshiftedProbabilityError,
    WeightIntegrityError,
    _calibrated_prob_digest_payload,
    _conformal_seal_payload,
    _mean_edge_seal_payload,
    _receipt_seal_payload,
    aggregate_bidirectional_order,
    assert_paper_only_environment,
    build_early_ignition_decision_card,
    build_historical_base_rate_evidence,
    build_model_base_rate_evidence,
    canonical_sha256,
    compute_calibrated_decision_ev,
    compute_ece,
    compute_mean_edge_confidence_bound,
    compute_split_conformal_interval,
    prepare_blind_audit_payload,
    prior_shift_probability,
    serialize_kv_decision_card,
    validate_tdm_source_firewall,
    verify_bidirectional_order_aggregation,
    verify_blind_audit_payload,
    verify_calibrated_decision_ev,
    verify_calibrated_probability,
    verify_decision_receipt,
    verify_deterministic_card_math,
    verify_mean_edge_confidence_bound,
    verify_risk_py_integrity,
    verify_split_conformal_interval,
    verify_tdm_firewall_receipt,
    verify_tdm_weight_integrity,
    verify_weight_integrity_receipt,
)
from evals.pit_seal import SealedHoldoutViolationError
from pydantic import BaseModel, ValidationError

FIT_DECISION_TS = datetime(2026, 9, 25, 14, 30, 0, tzinfo=UTC)
FIT_SIGNAL_TS = datetime(2026, 9, 25, 14, 29, 55, tzinfo=UTC)
SEALED_HOLDOUT_TS = datetime(2026, 10, 8, 15, 0, 0, tzinfo=UTC)
POSTWALL_LIVE_TS = datetime(2026, 10, 20, 15, 0, 0, tzinfo=UTC)
DATASET_SHA = hashlib.sha256(b"pit-base-rate-dataset-2026-q3").hexdigest()


def _make_base_rate_evidence(
    *,
    track: Any = "TRACK_1_TECH_MID_LARGE",
    n_observations: int = 100,
    n_positives: int = 40,
    window_start_utc: datetime | None = None,
    window_end_utc: datetime | None = None,
    label_horizon_seconds: int = 300,
    allow_postwall_live: bool = False,
) -> HistoricalBaseRateEvidence:
    end = window_end_utc or (FIT_DECISION_TS - timedelta(days=1))
    start = window_start_utc or (end - timedelta(days=30))
    return build_historical_base_rate_evidence(
        track=track,
        window_start_utc=start,
        window_end_utc=end,
        n_observations=n_observations,
        n_positives=n_positives,
        dataset_sha256=DATASET_SHA,
        label_horizon_seconds=label_horizon_seconds,
        allow_postwall_live=allow_postwall_live,
    )


def _make_model_base_rate_evidence(
    *,
    track: Any = "TRACK_1_TECH_MID_LARGE",
    model_id: str = "typesafe-ai/jev",
    mean_prob: str = "0.50",
    n_predictions: int = 40,
    window_start_utc: datetime | None = None,
    window_end_utc: datetime | None = None,
    allow_postwall_live: bool = False,
) -> ModelBaseRateEvidence:
    end = window_end_utc or (FIT_DECISION_TS - timedelta(hours=1))
    start = window_start_utc or (end - timedelta(days=14))
    return build_model_base_rate_evidence(
        track=track,
        model_id=model_id,
        window_start_utc=start,
        window_end_utc=end,
        unlabelled_raw_predictions=[Decimal(mean_prob)] * n_predictions,
        allow_postwall_live=allow_postwall_live,
    )


def _make_calibration_rows(
    n: int = 20,
    *,
    n_wins: int = 14,
    raw_p: Decimal = Decimal("0.78"),
    win_payoff_bps: Decimal = Decimal("180"),
    loss_payoff_bps: Decimal = Decimal("80"),
    roundtrip_cost_bps: Decimal = Decimal("4"),
    anchor_ts: datetime = FIT_DECISION_TS,
    horizon_seconds: int = 300,
) -> tuple[CalibrationTradeRow, ...]:
    """Build non-overlapping strict-PIT two-point binary CalibrationTradeRow history."""
    embargo_buffer = timedelta(seconds=horizon_seconds + 60)
    step = timedelta(seconds=horizon_seconds)
    rows: list[CalibrationTradeRow] = []
    for idx in range(n):
        ts = anchor_ts - embargo_buffer - step * (n - idx)
        rows.append(
            CalibrationTradeRow(
                timestamp_utc=ts,
                raw_p=raw_p,
                realized_win=(idx < n_wins),
                win_payoff_bps=win_payoff_bps,
                loss_payoff_bps=loss_payoff_bps,
                roundtrip_cost_bps=roundtrip_cost_bps,
            )
        )
    return tuple(rows)


def _rehash_receipt(receipt: JevDecisionReceipt) -> JevDecisionReceipt:
    fields = {k: getattr(receipt, k) for k in JevDecisionReceipt.model_fields}
    return receipt.model_copy(
        update={"receipt_sha256": canonical_sha256(_receipt_seal_payload(fields))}
    )


def _make_calibration_series(
    n: int = 20,
    residual_scale: Decimal = Decimal("4.0"),
    *,
    anchor_ts: datetime = FIT_DECISION_TS,
    horizon_seconds: int = 300,
) -> tuple[list[Decimal], list[Decimal], list[datetime]]:
    preds: list[Decimal] = []
    outcomes: list[Decimal] = []
    timestamps: list[datetime] = []
    embargo_buffer = timedelta(seconds=horizon_seconds + 60)
    for idx in range(n):
        pred = Decimal("25.0") + Decimal(idx)
        sign = Decimal("1") if idx % 2 == 0 else Decimal("-1")
        err = sign * (residual_scale * Decimal(idx + 1) / Decimal(n))
        preds.append(pred)
        outcomes.append(pred + err)
        timestamps.append(anchor_ts - embargo_buffer - timedelta(minutes=n - idx))
    return preds, outcomes, timestamps


def _make_track1_signal(**overrides: Any) -> EarlyIgnitionSignal:
    payload: dict[str, Any] = {
        "symbol": "NVDA",
        "track": "TRACK_1_TECH_MID_LARGE",
        "direction": "LONG",
        "decision_ts_utc": FIT_DECISION_TS,
        "signal_ts_utc": FIT_SIGNAL_TS,
        "ofi_5s": Decimal("0.55"),
        "one_sided_vol_ratio": Decimal("0.80"),
        "rvol_5s": Decimal("3.2"),
        "vwap_dist_natr": Decimal("0.65"),
        "loo_centroid_margin": Decimal("0.28"),
        "entry_spread_bps": Decimal("4.0"),
        "mtf_agreement": "ALIGNED",
        "allow_postwall_live": False,
    }
    payload.update(overrides)
    return EarlyIgnitionSignal(**payload)


def _make_track2_signal(**overrides: Any) -> EarlyIgnitionSignal:
    payload: dict[str, Any] = {
        "symbol": "SMCP",
        "track": "TRACK_2_SMALL_CAP_EARLY_EXTREME",
        "direction": "LONG",
        "decision_ts_utc": FIT_DECISION_TS,
        "signal_ts_utc": FIT_SIGNAL_TS,
        "ofi_5s": Decimal("0.72"),
        "one_sided_vol_ratio": Decimal("0.84"),
        "rvol_5s": Decimal("5.5"),
        "vwap_dist_natr": Decimal("0.85"),
        "loo_centroid_margin": Decimal("0.42"),
        "entry_spread_bps": Decimal("18.0"),
        "mtf_agreement": None,
        "allow_postwall_live": False,
    }
    payload.update(overrides)
    return EarlyIgnitionSignal(**payload)


# ---------------------------------------------------------------------------
# 0. Safety Locks, Zero-Assert Hygiene (Direct + Transitive), & Context Isolation
# ---------------------------------------------------------------------------


def test_zero_assert_statements_and_immutable_safety_locks() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    for rel in ("evals/jev_decision_engine.py", "evals/pit_seal.py"):
        tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"))
        assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert assert_nodes == [], f"{rel} must contain zero assert statements"

    assert PAPER_ONLY is True
    assert LIVE_EXECUTION_ENABLED is False
    assert ORDER_ELIGIBLE is False
    assert SEMI_AUTO_CONFIRMED is False
    assert MAC_BROKER_PORTS == 0
    assert OFFICIAL_JEV_ORG == "github.com/typesafe-ai"


def test_paper_only_environment_and_risk_py_integrity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("LIVE_EXECUTION_ENABLED", raising=False)
    monkeypatch.delenv("MAC_BROKER_PORTS", raising=False)
    assert_paper_only_environment()

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setenv("MAC_BROKER_PORTS", "0")
    assert_paper_only_environment()

    for bad in ("true", "1", "YES", "on"):
        monkeypatch.setenv("LIVE_EXECUTION_ENABLED", bad)
        with pytest.raises(JevDecisionEngineError, match="LIVE_EXECUTION_ENABLED"):
            assert_paper_only_environment()

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setenv("MAC_BROKER_PORTS", "1")
    with pytest.raises(JevDecisionEngineError, match="MAC_BROKER_PORTS"):
        assert_paper_only_environment()

    monkeypatch.setenv("MAC_BROKER_PORTS", "0")
    assert verify_risk_py_integrity() == IMMUTABLE_RISK_PY_SHA256

    tampered = tmp_path / "risk.py"
    tampered.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(WeightIntegrityError, match="SHA-256 mismatch"):
        verify_risk_py_integrity(tampered)

    empty_file = tmp_path / "empty_risk.py"
    empty_file.write_bytes(b"")
    with pytest.raises(WeightIntegrityError, match="empty"):
        verify_risk_py_integrity(empty_file)

    symlinked = tmp_path / "risk_link.py"
    symlinked.symlink_to(tampered)
    with pytest.raises(WeightIntegrityError, match="symlink"):
        verify_risk_py_integrity(symlinked)


def test_decimal_context_isolation() -> None:
    cal_rows = _make_calibration_rows(win_payoff_bps=Decimal("180"), loss_payoff_bps=Decimal("90"))
    hist_ev = _make_base_rate_evidence(n_observations=100, n_positives=40)
    model_ev = _make_model_base_rate_evidence(mean_prob="0.50")
    signal = _make_track1_signal()
    fwd = {"DECIDE_EARLY_IGNITION": "0.78", "REJECT_CHASE_TRAP": "0.14", "cannot_tell": "0.08"}
    rev = {"DECIDE_EARLY_IGNITION": "0.74", "REJECT_CHASE_TRAP": "0.18", "cannot_tell": "0.08"}

    baseline = build_early_ignition_decision_card(
        signal,
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=model_ev,
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="90",
        calibration_rows=cal_rows,
    )

    with decimal.localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = ROUND_FLOOR
        under_hostile_ctx = build_early_ignition_decision_card(
            signal,
            forward_probs=fwd,
            reverse_probs=rev,
            model_base_rate_evidence=model_ev,
            historical_base_rate_evidence=hist_ev,
            win_payoff_bps="180",
            loss_payoff_bps="90",
            calibration_rows=cal_rows,
        )

    assert baseline.receipt_sha256 == under_hostile_ctx.receipt_sha256
    assert baseline.calibrated_probability == under_hostile_ctx.calibrated_probability
    assert baseline.calibrated_ev == under_hostile_ctx.calibrated_ev
    assert baseline.mean_edge_bound == under_hostile_ctx.mean_edge_bound


# ---------------------------------------------------------------------------
# Pillar 1: Prior Shift, Base-Rate Horizon Embargo, & P0-4 Re-Hash Forgery
# ---------------------------------------------------------------------------


def test_prior_shift_exact_bayes_and_base_rate_horizon_embargo() -> None:
    # ADR-0048 QQQ 4-week decline & crash examples
    shifted = prior_shift_probability("0.48", pi_model="0.48", pi_hist="0.38")
    assert shifted.prior_shifted is True
    assert shifted.calibrated_p == Decimal("0.38")
    assert verify_calibrated_probability(shifted) is True

    crash = prior_shift_probability("0.20", pi_model="0.20", pi_hist="0.04")
    assert crash.calibrated_p == Decimal("0.04")

    # Inverse round-trip
    forward = prior_shift_probability("0.73", pi_model="0.55", pi_hist="0.22")
    recovered = prior_shift_probability(forward.calibrated_p, pi_model="0.22", pi_hist="0.55")
    assert abs(recovered.calibrated_p - Decimal("0.73")) < Decimal("1e-30")

    # P0-3 PoC: Base-rate window_end before wall, but label horizon spills into sealed holdout!
    with pytest.raises(SealedHoldoutViolationError):
        build_historical_base_rate_evidence(
            track="TRACK_1_TECH_MID_LARGE",
            window_start_utc=datetime(2026, 9, 1, tzinfo=UTC),
            window_end_utc=datetime(2026, 10, 1, 23, 50, tzinfo=UTC),  # 19:50 EDT
            label_horizon_seconds=900,  # 20:05 EDT -> inside sealed holdout 2026-10-02!
            n_observations=100,
            n_positives=62,
            dataset_sha256=DATASET_SHA,
        )

    # P0-3 lookahead variant: window_end = FIT_DECISION_TS - 1s with 300s label horizon
    leaky_ev = _make_base_rate_evidence(
        window_end_utc=FIT_DECISION_TS - timedelta(seconds=1),
        label_horizon_seconds=300,
    )
    cal_rows = _make_calibration_rows()
    with pytest.raises(PitIntegrityError, match="label-horizon embargo"):
        build_early_ignition_decision_card(
            _make_track1_signal(),
            forward_probs={
                "DECIDE_EARLY_IGNITION": "0.80",
                "REJECT_CHASE_TRAP": "0.12",
                "cannot_tell": "0.08",
            },
            reverse_probs={
                "DECIDE_EARLY_IGNITION": "0.76",
                "REJECT_CHASE_TRAP": "0.16",
                "cannot_tell": "0.08",
            },
            model_base_rate_evidence=_make_model_base_rate_evidence(),
            historical_base_rate_evidence=leaky_ev,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cal_rows,
        )


@pytest.mark.parametrize(
    "bad_val",
    [0, 1, Decimal("0"), Decimal("1"), -0.1, 1.05, float("nan"), float("inf"), True, False, None],
)
def test_prior_shift_rejects_closed_or_invalid_endpoints(bad_val: Any) -> None:
    with pytest.raises(PriorShiftCalibrationError):
        prior_shift_probability(bad_val, pi_model="0.48", pi_hist="0.38")
    with pytest.raises(PriorShiftCalibrationError):
        prior_shift_probability("0.48", pi_model=bad_val, pi_hist="0.38")
    with pytest.raises(PriorShiftCalibrationError):
        prior_shift_probability("0.48", pi_model="0.48", pi_hist=bad_val)


def test_historical_prior_shift_calibrator_and_numpy_ece() -> None:
    raw_probs = [Decimal("0.48")] * 100
    outcomes = [np.int64(1)] * 38 + [np.int64(0)] * 62

    raw_ece = compute_ece(raw_probs, cast(Any, outcomes), n_bins=10)
    assert raw_ece.ece == Decimal("0.10")

    hist_ev = _make_base_rate_evidence(n_observations=100, n_positives=38)
    model_ev = _make_model_base_rate_evidence(mean_prob="0.48", n_predictions=100)
    calibrator = HistoricalPriorShiftCalibrator(
        base_rate_evidence=hist_ev, model_base_rate_evidence=model_ev
    )
    shifted = calibrator.calibrate_batch(raw_probs)
    cal_ece = compute_ece([r.calibrated_p for r in shifted], cast(Any, outcomes), n_bins=10)
    assert cal_ece.ece == Decimal("0")
    assert cal_ece.brier_score < raw_ece.brier_score


def test_compute_calibrated_decision_ev_guards_and_risk_notional_caps() -> None:
    for raw_input in cast(
        tuple[Any, ...], (0.65, Decimal("0.65"), "0.65", {"calibrated_p": "0.65"})
    ):
        with pytest.raises(UnshiftedProbabilityError):
            compute_calibrated_decision_ev(raw_input, win_payoff_bps=200, loss_payoff_bps=100)

    # Unattested identity shift rejected (and non-identity too; see P1-C test below)
    unattested_ident = prior_shift_probability("0.65", pi_model="0.50", pi_hist="0.50")
    with pytest.raises(UnshiftedProbabilityError, match="Unattested prior shift"):
        compute_calibrated_decision_ev(unattested_ident, win_payoff_bps=200, loss_payoff_bps=100)

    # Attested identity shift WITH both Historical & Model evidence succeeds
    ev50 = _make_base_rate_evidence(n_observations=100, n_positives=50)
    mod50 = _make_model_base_rate_evidence(mean_prob="0.50")
    cal = prior_shift_probability("0.60", base_rate_evidence=ev50, model_base_rate_evidence=mod50)
    ev = compute_calibrated_decision_ev(
        cal,
        win_payoff_bps="200",
        loss_payoff_bps="100",
        kelly_fraction_scale="0.25",
        max_risk_fraction="0.01",
        max_notional_fraction="0.25",
    )
    assert ev.gross_ev_bps == Decimal("80")
    assert ev.full_kelly_risk_fraction == Decimal("0.40")
    assert ev.bounded_notional_fraction == Decimal("0.25")
    assert ev.bounded_risk_fraction == Decimal("0.0025")

    # Hard cap enforcement: max_risk_fraction > 0.02 or payoff > 10000 rejected
    with pytest.raises(PriorShiftCalibrationError, match="max_risk_fraction"):
        compute_calibrated_decision_ev(
            cal, win_payoff_bps="200", loss_payoff_bps="100", max_risk_fraction="0.50"
        )
    with pytest.raises(PriorShiftCalibrationError, match="win_payoff_bps"):
        compute_calibrated_decision_ev(cal, win_payoff_bps="50000", loss_payoff_bps="100")

    forged_ev = ev.model_copy(update={"bounded_notional_fraction": Decimal("0.99")})
    with pytest.raises(ReceiptVerificationError):
        verify_calibrated_decision_ev(forged_ev)


# ---------------------------------------------------------------------------
# Pillar 2: Explicit KV Tabular Serialization & Bidirectional Order Averaging
# ---------------------------------------------------------------------------


def test_serialize_kv_decision_card_and_bidirectional_standalone_verifier() -> None:
    card = serialize_kv_decision_card(
        rows={
            "NVDA": {"ofi_5s": Decimal("0.62"), "spread_bps": Decimal("4.5"), "mtf": None},
            "AMD": {"ofi_5s": Decimal("0.15"), "spread_bps": Decimal("6.0"), "mtf": "ALIGNED"},
        },
        columns=["ofi_5s", "spread_bps", "mtf"],
        question="Select early ignition candidate.",
        options=["yes", "no"],
    )
    assert card.forward_options == ("yes", "no", ABSTAIN_OPTION)
    assert card.reverse_options == (ABSTAIN_OPTION, "no", "yes")
    assert "|---" not in card.rendered_text
    assert card.cell_lines[0] == "NVDA | ofi_5s: 0.62"

    # Unicode separator, pipe, comma, cannot_tell lookalike, & audit column injection rejected
    for bad_rows, bad_cols, bad_opts in [
        ({"NVDA": {"note": "x\u2028NVDA | spread_bps: 1"}}, ["note"], ["yes", "no"]),
        ({"NVDA": {"note": "a | b"}}, ["note"], ["yes", "no"]),
        ({"NVDA": {"ofi_5s": 1, "outcome": "WIN"}}, ["ofi_5s", "outcome"], ["yes", "no"]),
        ({"NVDA": {"ofi_5s": 1}}, ["ofi_5s"], ["yes, no", "no"]),
        ({"NVDA": {"ofi_5s": 1}}, ["ofi_5s"], ["Cannot_Tell"]),
    ]:
        with pytest.raises(TabularSerializationError):
            serialize_kv_decision_card(bad_rows, bad_cols, options=bad_opts)

    agg = aggregate_bidirectional_order(
        {"yes": "0.80", "no": "0.14", "cannot_tell": "0.06"},
        {"yes": "0.74", "no": "0.18", "cannot_tell": "0.08"},
    )
    assert verify_bidirectional_order_aggregation(agg) is True
    forged_agg = agg.model_copy(update={"selected_option": "no"})
    with pytest.raises(OrderAggregationError, match="selected_option mismatch"):
        verify_bidirectional_order_aggregation(forged_agg)

    # Argmax flip fails closed by default
    flipped = aggregate_bidirectional_order(
        {"DECIDE_EARLY_IGNITION": "0.52", "REJECT_CHASE_TRAP": "0.40", "cannot_tell": "0.08"},
        {"DECIDE_EARLY_IGNITION": "0.44", "REJECT_CHASE_TRAP": "0.48", "cannot_tell": "0.08"},
    )
    assert flipped.status == "ABSTAIN_ORDER_UNSTABLE"


# ---------------------------------------------------------------------------
# Pillar 3: P0-1 Zero-Leak Blind Audit, P0-2 Allowlist/Denylist PoC, & Card Math
# ---------------------------------------------------------------------------


def test_p0_1_zero_leak_win_loss_key_swap_and_p0_2_poc_dict() -> None:
    # P0-1 + P1-A: Exact model_dump() equality across WIN vs LOSS key-encoded labels & NO count!
    a = prepare_blind_audit_payload({"sector": "XLK", "outcome_WIN": 1})
    b = prepare_blind_audit_payload({"sector": "XLK", "outcome_LOSS": 1})
    assert a.model_dump() == b.model_dump()
    assert not hasattr(a, "stripped_count")
    assert not hasattr(a, "stripped_key_paths")
    assert verify_blind_audit_payload(a) is True

    # P0-2 PoC: Denylist catches all non-string-smuggled label variants cleanly
    poc_keys_only = {
        "sector": "XLK",
        "y": 1,
        "win": True,
        "fwd_1d": 0.042,
        "ret_fwd_5m": 12.5,
        "next_day_return": 0.031,
        "mfe_bps": 85,
        "exit_price": 101.2,
        "kv": {"metric": "pnl", "value": 500},
        "pairs": [["outcome", "WIN"]],
    }
    stripped_poc = prepare_blind_audit_payload(poc_keys_only)
    assert stripped_poc.sanitized_payload == {"sector": "XLK", "pairs": []}

    # String-encoded smuggling raises BlindAuditError in standalone denylist mode
    with pytest.raises(BlindAuditError, match="Value-encoded"):
        prepare_blind_audit_payload({"note": "answer: DECIDE_EARLY_IGNITION"})
    with pytest.raises(BlindAuditError, match="Value-encoded"):
        prepare_blind_audit_payload({"blob": '{"label": 1}'})

    # P0-2 PoC run through builder: mandatory strict scalar allowlist strips ALL non-allowed keys!
    full_poc_dict = {
        "sector": "XLK",
        **poc_keys_only,
        "note": "answer: DECIDE_EARLY_IGNITION",
        "blob": '{"label": 1}',
        "symbol": "NVDA",
    }
    cal_rows = _make_calibration_rows()
    fwd = {"DECIDE_EARLY_IGNITION": "0.80", "REJECT_CHASE_TRAP": "0.12", "cannot_tell": "0.08"}
    rev = {"DECIDE_EARLY_IGNITION": "0.76", "REJECT_CHASE_TRAP": "0.16", "cannot_tell": "0.08"}
    hist_ev = _make_base_rate_evidence()
    mod_ev = _make_model_base_rate_evidence()

    r_win = build_early_ignition_decision_card(
        _make_track1_signal(),
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=mod_ev,
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="80",
        calibration_rows=cal_rows,
        raw_context_metadata={"sector": "XLK", "outcome_WIN": 1},
    )
    r_loss = build_early_ignition_decision_card(
        _make_track1_signal(),
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=mod_ev,
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="80",
        calibration_rows=cal_rows,
        raw_context_metadata={"sector": "XLK", "outcome_LOSS": 1},
    )
    # P0-1 outer seal equality: receipt_sha256 is IDENTICAL between outcome_WIN and outcome_LOSS!
    assert r_win.receipt_sha256 == r_loss.receipt_sha256

    r_poc = build_early_ignition_decision_card(
        _make_track1_signal(),
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=mod_ev,
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="80",
        calibration_rows=cal_rows,
        raw_context_metadata=full_poc_dict,
    )
    assert r_poc.blind_audit_payload is not None
    assert r_poc.blind_audit_payload.sanitized_payload == {"sector": "XLK"}
    assert r_poc.blind_audit_payload.allowlist_enforced is True
    assert r_poc.blind_audit_payload.strict_scalar_allowlist is True
    assert r_poc.receipt_sha256 == r_win.receipt_sha256
    assert verify_decision_receipt(r_poc) is True

    # BaseModel & non-ASCII homoglyph refusal
    class _RawRow(BaseModel):
        sector: str
        answer: str

    bm = prepare_blind_audit_payload(_RawRow(sector="XLK", answer="yes"))
    assert bm.sanitized_payload == {"sector": "XLK"}
    with pytest.raises(BlindAuditError, match="Non-ASCII"):
        prepare_blind_audit_payload({"sector": "XLK", "l\u0430bel": "WIN"})


def test_verify_deterministic_card_math_case_insensitive_and_strict() -> None:
    good_card = {
        "side": "LONG",
        "gross_bps": Decimal("120.0"),
        "fee_bps": Decimal("2.5"),
        "slippage_bps": Decimal("7.5"),
        "cost_bps": Decimal("10.0"),
        "net_bps": Decimal("110.0"),
        "bid": Decimal("99.95"),
        "ask": Decimal("100.05"),
        "spread_bps": Decimal("10.0"),
        "entry_price": Decimal("100.00"),
        "stop_price": Decimal("98.00"),
        "take_profit_price": Decimal("106.00"),
        "risk_reward_r": Decimal("3.0"),
        "open_price": Decimal("100.00"),
        "close_price": Decimal("104.50"),
        "pct_change": Decimal("4.50"),
    }
    assert verify_deterministic_card_math(good_card).passed is True

    with pytest.raises(DeterministicMathMismatchError, match="net_bps"):
        verify_deterministic_card_math(
            {
                "bid": Decimal("99.95"),
                "ask": Decimal("100.05"),
                "spread_bps": Decimal("10"),
                "netBps": Decimal("9999"),
            }
        )
    with pytest.raises(DeterministicMathMismatchError, match="explicit side"):
        verify_deterministic_card_math(
            {"entry_price": Decimal("100"), "exit_price": Decimal("101"), "net_bps": Decimal("100")}
        )
    with pytest.raises(DeterministicMathMismatchError, match="tolerance_bps"):
        verify_deterministic_card_math(good_card, tolerance_bps=Decimal("1000"))


# ---------------------------------------------------------------------------
# Pillar 4: Firewall & Local Runtime Weight-Integrity Binding (P1-5)
# ---------------------------------------------------------------------------


def test_tdm_source_firewall_and_local_runtime_weight_binding(tmp_path: Path) -> None:
    receipt = validate_tdm_source_firewall("https://github.com/typesafe-ai/jev")
    assert verify_tdm_firewall_receipt(receipt) is True
    with pytest.raises(FirewallViolationError):
        verify_tdm_firewall_receipt(receipt.model_copy(update={"org": "jev-ai"}))

    for bad_ref in [
        "https://github.com/jev-ai/jev",
        "https://thejevai.com",
        "https://github.com@thejevai.com/typesafe-ai/jev",
        "https://github.com/typesafe-ai/%2e%2e/jev-ai/jev",
        "https://github.com/typesafe-ai/jev.git.git",  # P2: repeated .git rejected upfront
        "http://github.com/typesafe-ai/jev",
        "typesafe-ai/jev",
        "https://github.com:notaport/typesafe-ai/jev",
    ]:
        with pytest.raises(FirewallViolationError):
            validate_tdm_source_firewall(bad_ref)

    for slug in BANNED_TDM_REPOS:
        with pytest.raises(FirewallViolationError):
            validate_tdm_source_firewall(f"https://github.com/{slug}")

    # P1-5, P1-D, P1-E: local_calibrated_runtime requires pinned WeightIntegrityReceipt,
    # trusted pinned_digest_registry, AND matching ModelBaseRateEvidence.model_id!
    cal_rows = _make_calibration_rows()
    fwd = {"DECIDE_EARLY_IGNITION": "0.80", "REJECT_CHASE_TRAP": "0.12", "cannot_tell": "0.08"}
    rev = {"DECIDE_EARLY_IGNITION": "0.76", "REJECT_CHASE_TRAP": "0.16", "cannot_tell": "0.08"}
    hist_ev = _make_base_rate_evidence()
    mod_ev_official = _make_model_base_rate_evidence(model_id="typesafe-ai/jev")
    mod_ev_ollaya = _make_model_base_rate_evidence(model_id="ollaya-jev-1.14")

    with pytest.raises(WeightIntegrityError, match="requires a pinned WeightIntegrityReceipt"):
        build_early_ignition_decision_card(
            _make_track1_signal(),
            forward_probs=fwd,
            reverse_probs=rev,
            model_base_rate_evidence=mod_ev_ollaya,
            historical_base_rate_evidence=hist_ev,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cal_rows,
            tdm_source_url="https://github.com/ollaya-dev/ollaya",
            tdm_source_kind="local_calibrated_runtime",
            weight_integrity_receipt=None,
        )

    weight_bytes = b"pinned-ollaya-weights-v2"
    weight_sha = hashlib.sha256(weight_bytes).hexdigest()
    weight_file = tmp_path / "ollaya.bin"
    weight_file.write_bytes(weight_bytes)
    registry = {"ollaya-jev-1.14": weight_sha}

    unpinned_rec = verify_tdm_weight_integrity(
        model_id="ollaya-jev-1.14",
        runtime_profile="ollaya",
        source_url="https://github.com/ollaya-dev/ollaya",
        expected_sha256=weight_sha,
        artifact_path=weight_file,
    )
    with pytest.raises(WeightIntegrityError, match="pinned_registry_verified=True"):
        build_early_ignition_decision_card(
            _make_track1_signal(),
            forward_probs=fwd,
            reverse_probs=rev,
            model_base_rate_evidence=mod_ev_ollaya,
            historical_base_rate_evidence=hist_ev,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cal_rows,
            tdm_source_url="https://github.com/ollaya-dev/ollaya",
            tdm_source_kind="local_calibrated_runtime",
            weight_integrity_receipt=unpinned_rec,
            pinned_digest_registry=registry,
        )

    pinned_rec = verify_tdm_weight_integrity(
        model_id="ollaya-jev-1.14",
        runtime_profile="ollaya",
        source_url="https://github.com/ollaya-dev/ollaya",
        expected_sha256=weight_sha,
        artifact_path=weight_file,
        pinned_digest_registry=registry,
    )
    assert (
        verify_weight_integrity_receipt(
            pinned_rec,
            pinned_digest_registry=registry,
            artifact_path=weight_file,
            require_pinned_registry=True,
        )
        is True
    )

    # Mismatched firewall (ollaya weight receipt + typesafe-ai source) rejected!
    with pytest.raises(WeightIntegrityError, match="firewall_receipt must match"):
        build_early_ignition_decision_card(
            _make_track1_signal(),
            forward_probs=fwd,
            reverse_probs=rev,
            model_base_rate_evidence=mod_ev_official,
            historical_base_rate_evidence=hist_ev,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cal_rows,
            tdm_source_url="https://github.com/typesafe-ai/jev",
            tdm_source_kind="jev_official",
            weight_integrity_receipt=pinned_rec,
            pinned_digest_registry=registry,
        )

    # Matching local runtime + trusted pinned registry + bound model_id succeeds end-to-end!
    local_receipt = build_early_ignition_decision_card(
        _make_track1_signal(),
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=mod_ev_ollaya,
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="80",
        calibration_rows=cal_rows,
        tdm_source_url="https://github.com/ollaya-dev/ollaya",
        tdm_source_kind="local_calibrated_runtime",
        weight_integrity_receipt=pinned_rec,
        pinned_digest_registry=registry,
    )
    assert verify_decision_receipt(local_receipt, pinned_digest_registry=registry) is True


# ---------------------------------------------------------------------------
# Pillar 5: Conformal (Live MAPIE + Fake "higher" + Fallback), P0-4, P1-1, P1-3
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "alpha_str", "expected_rank", "expect_mapie"),
    [
        (10, "0.10", 10, False),  # Below MAPIE n > 1/alpha threshold -> MAPIE exact only
        (11, "0.10", 11, True),
        (19, "0.10", 18, True),  # Exact integer (n+1)*(1-alpha) = 18.0
        (20, "0.10", 19, True),
        (25, "0.20", 21, True),
        (30, "0.05", 30, True),
    ],
)
def test_split_conformal_live_mapie_cross_check_and_fallback_parity(
    monkeypatch: pytest.MonkeyPatch,
    n: int,
    alpha_str: str,
    expected_rank: int,
    expect_mapie: bool,
) -> None:
    import mapie

    preds, outcomes, timestamps = _make_calibration_series(n=n, residual_scale=Decimal("10.0"))

    def compute(use_mapie: bool) -> SplitConformalInterval:
        return compute_split_conformal_interval(
            point_pred_bps=Decimal("40.0"),
            calibration_predictions_bps=preds,
            calibration_outcomes_bps=outcomes,
            calibration_timestamps_utc=timestamps,
            decision_ts_utc=FIT_DECISION_TS,
            alpha=Decimal(alpha_str),
            use_mapie=use_mapie,
        )

    live = compute(True)
    assert live.order_statistic_rank == expected_rank
    assert live.mapie_cross_checked is expect_mapie
    assert live.backend == (
        "mapie_split_conformal" if expect_mapie else "mapie_exact_split_conformal"
    )
    assert live.mapie_version == mapie.__version__
    assert verify_split_conformal_interval(live)

    exact = compute(False)
    monkeypatch.setitem(sys.modules, "mapie.regression", None)
    blocked = compute(True)
    assert blocked == exact
    assert exact.backend == "mapie_exact_split_conformal"
    assert exact.mapie_cross_checked is False
    assert exact.mapie_version == mapie.__version__
    assert exact.conformal_quantile_bps == live.conformal_quantile_bps
    assert exact.interval_sha256 == live.interval_sha256
    assert verify_split_conformal_interval(exact)
    assert verify_split_conformal_interval(blocked)

    legacy = exact.model_copy(
        update={"backend": "stdlib_exact_split_conformal", "mapie_version": None}
    )
    assert verify_split_conformal_interval(legacy)
    assert legacy.interval_sha256 == exact.interval_sha256

    for backend, version, checked in (
        ("stdlib_exact_split_conformal", None, False),
        ("mapie_exact_split_conformal", mapie.__version__, False),
        ("mapie_split_conformal", mapie.__version__, True),
    ):
        for bad_version in (None, mapie.__version__):
            for bad_check in (False, True):
                if (bad_version, bad_check) == (version, checked):
                    continue
                forged = live.model_copy(
                    update={
                        "backend": backend,
                        "mapie_version": bad_version,
                        "mapie_cross_checked": bad_check,
                    }
                )
                with pytest.raises(ReceiptVerificationError, match="attestation"):
                    verify_split_conformal_interval(forged)


def _assert_mapie_quantile_contract() -> None:
    """Pin mapie.utils._compute_regression_quantile on synthetic Decimal rank boundaries."""
    from mapie.utils import _compute_regression_quantile

    def quantile(scores: list[int], coverage: str) -> float:
        return _compute_regression_quantile(np.array(scores), np.array([Decimal(coverage)])).item()

    assert quantile([7, 2], "0.5") == 7
    assert quantile([9, 3, 1, 3], "0.6") == 3
    assert quantile([4, 1, 2, 3], "0.59999999999999999999") == 3
    assert quantile([4, 1, 2, 3], "0.6") == 3
    assert quantile([4, 1, 2, 3], "0.60000000000000000001") == 4
    with pytest.raises(ValueError, match="exceeds 1.0"):
        quantile([1, 2], "0.9")


def _assert_mapie_dependency_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    import mapie
    import mapie.utils

    preds, outcomes, stamps = _make_calibration_series()

    def compute(use_mapie: bool) -> SplitConformalInterval:
        return compute_split_conformal_interval(
            point_pred_bps=40,
            calibration_predictions_bps=preds,
            calibration_outcomes_bps=outcomes,
            calibration_timestamps_utc=stamps,
            decision_ts_utc=FIT_DECISION_TS,
            use_mapie=use_mapie,
        )

    ci = compute(False)

    def assert_refused() -> None:
        for use_mapie in (True, False):
            with pytest.raises(JevDecisionEngineError, match="MAPIE") as failure:
                compute(use_mapie)
            assert type(failure.value) is JevDecisionEngineError
        with pytest.raises(ReceiptVerificationError, match="MAPIE"):
            verify_split_conformal_interval(ci)

    for module in ("mapie", "mapie.conformity_scores"):
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, module, None)
            assert_refused()
    with monkeypatch.context() as patch:
        patch.delattr(mapie.utils, "_compute_regression_quantile")
        assert_refused()
    with monkeypatch.context() as patch:
        patch.delattr(mapie, "__version__")
        assert_refused()
    for version in ("1.5.9", "1.7.0", "1.7.0rc1", "2.0.0", "1.10.0", "1.6.0rc1", "", None, 160):
        with monkeypatch.context() as patch:
            patch.setattr(mapie, "__version__", version)
            assert_refused()
    with monkeypatch.context() as patch:
        patch.setattr(mapie, "__version__", "1.6.0.post1")
        for use_mapie in (True, False):
            post = compute(use_mapie)
            assert post.mapie_version == "1.6.0.post1"
            assert verify_split_conformal_interval(post)


def test_split_conformal_fake_mapie_higher_quantile_and_zero_quantile_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preds, outcomes, timestamps = _make_calibration_series(n=20, residual_scale=Decimal("10.0"))

    _assert_mapie_quantile_contract()
    _assert_mapie_dependency_errors(monkeypatch)

    # P1-4: Fake MAPIE returning conservative method="higher" X_(k+1) cross-checks cleanly!
    fake_mod = types.ModuleType("mapie.regression")

    class _FakeHigherMapie:
        def __init__(self, *, estimator: Any, confidence_level: float, **kwargs: Any) -> None:
            self._conf = confidence_level
            self._q = 0.0

        def conformalize(self, x_cal: np.ndarray, y_cal: np.ndarray) -> Self:
            scores = np.abs(y_cal - x_cal[:, 0])
            n_s = len(scores)
            q_level = min(1.0, float(np.ceil((n_s + 1) * self._conf) / n_s))
            self._q = float(np.quantile(scores, q_level, method="higher"))
            return self

        def predict_interval(self, x_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            pt = float(x_new[0, 0])
            return np.array([pt]), np.array([[[pt - self._q], [pt + self._q]]])

    cast(Any, fake_mod).SplitConformalRegressor = _FakeHigherMapie
    monkeypatch.setitem(sys.modules, "mapie.regression", fake_mod)

    ci_higher = compute_split_conformal_interval(
        point_pred_bps=Decimal("40.0"),
        calibration_predictions_bps=preds,
        calibration_outcomes_bps=outcomes,
        calibration_timestamps_utc=timestamps,
        decision_ts_utc=FIT_DECISION_TS,
        alpha=Decimal("0.10"),
        use_mapie=True,
    )
    assert ci_higher.mapie_cross_checked is True
    assert ci_higher.conformal_quantile_bps == Decimal("9.5")  # Always seals exact X_(19)

    # Degenerate predictions == outcomes (q == 0) rejected by default (P1-2)
    with pytest.raises(JevDecisionEngineError, match="Degenerate zero conformal quantile"):
        compute_split_conformal_interval(
            point_pred_bps=Decimal("40.0"),
            calibration_predictions_bps=preds,
            calibration_outcomes_bps=preds,
            calibration_timestamps_utc=timestamps,
            decision_ts_utc=FIT_DECISION_TS,
            alpha=Decimal("0.10"),
        )


def test_p0_4_pi_hist_forgery_p1_1_gate_loosening_and_p1_3_mapie_flip() -> None:
    pytest.importorskip("mapie")
    cal_rows = _make_calibration_rows(win_payoff_bps=Decimal("150"), loss_payoff_bps=Decimal("100"))
    hist_ev = _make_base_rate_evidence(n_observations=100, n_positives=40)
    mod_ev = _make_model_base_rate_evidence(mean_prob="0.50")
    hmac_key = b"hmac-key-for-r3-adversarial-tests!"
    fwd_weak = {"DECIDE_EARLY_IGNITION": "0.35", "REJECT_CHASE_TRAP": "0.55", "cannot_tell": "0.10"}
    rev_weak = {"DECIDE_EARLY_IGNITION": "0.37", "REJECT_CHASE_TRAP": "0.53", "cannot_tell": "0.10"}

    # Honest receipt (negative EV -> REJECT/ABSTAIN)
    honest = build_early_ignition_decision_card(
        _make_track1_signal(),
        forward_probs=fwd_weak,
        reverse_probs=rev_weak,
        model_base_rate_evidence=mod_ev,
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="150",
        loss_payoff_bps="100",
        calibration_rows=cal_rows,
        hmac_key=hmac_key,
    )
    assert honest.conformal_interval.mapie_cross_checked is True
    assert honest.conformal_interval.backend == "mapie_split_conformal"
    assert verify_decision_receipt(honest, hmac_key=hmac_key, require_hmac=True) is True

    # P0-4 PoC: Forge pi_hist=0.97 while keeping 40/100 evidence & re-hashing
    forged_cp = prior_shift_probability(
        honest.calibrated_probability.raw_p,
        pi_model=honest.calibrated_probability.model_base_rate,
        pi_hist="0.97",
        source_id=honest.calibrated_probability.source_id,
        calibration_regime=honest.calibrated_probability.calibration_regime,
    )
    forged_cp = forged_cp.model_copy(
        update={
            "base_rate_evidence": honest.historical_base_rate_evidence,
            "base_rate_evidence_sha256": honest.historical_base_rate_evidence.evidence_sha256,
            "model_base_rate_evidence": honest.model_base_rate_evidence,
            "model_base_rate_evidence_sha256": honest.model_base_rate_evidence.evidence_sha256,
        }
    )
    forged_cp = forged_cp.model_copy(
        update={
            "calibration_receipt_sha256": canonical_sha256(
                _calibrated_prob_digest_payload(
                    schema_version=forged_cp.schema_version,
                    prior_shifted=True,
                    identity_shift=False,
                    raw_p=forged_cp.raw_p,
                    model_base_rate=forged_cp.model_base_rate,
                    historical_base_rate=forged_cp.historical_base_rate,
                    calibrated_p=forged_cp.calibrated_p,
                    log_odds_shift=forged_cp.log_odds_shift,
                    source_id=forged_cp.source_id,
                    calibration_regime=forged_cp.calibration_regime,
                    base_rate_evidence_sha256=forged_cp.base_rate_evidence_sha256,
                    model_base_rate_evidence_sha256=forged_cp.model_base_rate_evidence_sha256,
                )
            )
        }
    )
    with pytest.raises(UnshiftedProbabilityError, match="historical_base_rate disagrees"):
        verify_calibrated_probability(forged_cp)

    # P1-3 PoC: Flipping MAPIE attestation fields under HMAC MUST fail!
    flipped_ci = honest.conformal_interval.model_copy(
        update={
            "backend": "stdlib_exact_split_conformal",
            "mapie_version": None,
            "mapie_cross_checked": False,
        }
    )
    with pytest.raises(ReceiptVerificationError, match="SHA-256 seal mismatch"):
        verify_decision_receipt(
            honest.model_copy(update={"conformal_interval": flipped_ci}),
            hmac_key=hmac_key,
            require_hmac=True,
        )

    # Non-ASCII receipt_sha256 raises ReceiptVerificationError (not TypeError)
    with pytest.raises(ReceiptVerificationError, match="SHA-256 seal mismatch"):
        verify_decision_receipt(
            honest.model_copy(update={"receipt_sha256": "\u00e9" * 64}),
            hmac_key=hmac_key,
        )

    # P1-1 PoCs: Loosening policy, max_flip_delta, alpha, or horizon embargo ALL refused!
    fwd_good = {"DECIDE_EARLY_IGNITION": "0.80", "REJECT_CHASE_TRAP": "0.12", "cannot_tell": "0.08"}
    rev_good = {"DECIDE_EARLY_IGNITION": "0.76", "REJECT_CHASE_TRAP": "0.16", "cannot_tell": "0.08"}
    cal_good = _make_calibration_rows()

    loose_policy = TRACK_1_DEFAULT_POLICY.model_copy(update={"max_vwap_dist_natr": Decimal("1000")})
    with pytest.raises(JevDecisionEngineError, match="loosens max_vwap_dist_natr"):
        build_early_ignition_decision_card(
            _make_track1_signal(vwap_dist_natr=Decimal("2.45")),
            forward_probs=fwd_good,
            reverse_probs=rev_good,
            model_base_rate_evidence=mod_ev,
            historical_base_rate_evidence=hist_ev,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cal_good,
            policy=loose_policy,
        )
    with pytest.raises(OrderAggregationError, match="max_flip_delta"):
        build_early_ignition_decision_card(
            _make_track1_signal(),
            forward_probs=fwd_good,
            reverse_probs=rev_good,
            model_base_rate_evidence=mod_ev,
            historical_base_rate_evidence=hist_ev,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cal_good,
            max_flip_delta="1.0",
        )
    with pytest.raises(JevDecisionEngineError, match="Conformal alpha"):
        build_early_ignition_decision_card(
            _make_track1_signal(),
            forward_probs=fwd_good,
            reverse_probs=rev_good,
            model_base_rate_evidence=mod_ev,
            historical_base_rate_evidence=hist_ev,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cal_good,
            alpha="0.99",
        )
    with pytest.raises(PitIntegrityError, match="calibration_horizon_seconds"):
        build_early_ignition_decision_card(
            _make_track1_signal(),
            forward_probs=fwd_good,
            reverse_probs=rev_good,
            model_base_rate_evidence=mod_ev,
            historical_base_rate_evidence=hist_ev,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cal_good,
            calibration_horizon_seconds=0,
        )

    # P1-1 timestamp-driven anonymization: pre-wall timestamp with allow_postwall_live=True
    # STILL anonymizes ticker & strips absolute timestamps!
    prewall_flagged = build_early_ignition_decision_card(
        _make_track1_signal(allow_postwall_live=True),
        forward_probs=fwd_good,
        reverse_probs=rev_good,
        model_base_rate_evidence=mod_ev,
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="80",
        calibration_rows=cal_good,
    )
    assert "NVDA" not in prewall_flagged.kv_decision_card.rendered_text
    assert "2026-09-25" not in prewall_flagged.kv_decision_card.rendered_text
    assert verify_decision_receipt(prewall_flagged) is True


def test_track2_postwall_live_and_holdout_rejection() -> None:
    cal_rows_postwall = _make_calibration_rows(
        n=20,
        n_wins=14,
        win_payoff_bps=Decimal("250"),
        loss_payoff_bps=Decimal("100"),
        roundtrip_cost_bps=Decimal("18"),
        anchor_ts=POSTWALL_LIVE_TS,
    )
    # Straddling window [2026-09-19, 2026-10-19] across sealed holdout 2026-10-02..15 refused!
    with pytest.raises(SealedHoldoutViolationError, match="spans across"):
        _make_base_rate_evidence(
            track="TRACK_2_SMALL_CAP_EARLY_EXTREME",
            window_start_utc=datetime(2026, 9, 19, 15, 0, tzinfo=UTC),
            window_end_utc=POSTWALL_LIVE_TS - timedelta(days=1),
            allow_postwall_live=True,
        )

    postwall_start = datetime(2026, 10, 16, 13, 30, tzinfo=UTC)
    ev_postwall = _make_base_rate_evidence(
        track="TRACK_2_SMALL_CAP_EARLY_EXTREME",
        n_observations=100,
        n_positives=40,
        window_start_utc=postwall_start,
        window_end_utc=POSTWALL_LIVE_TS - timedelta(days=1),
        allow_postwall_live=True,
    )
    mod_postwall = _make_model_base_rate_evidence(
        track="TRACK_2_SMALL_CAP_EARLY_EXTREME",
        mean_prob="0.50",
        window_start_utc=postwall_start,
        window_end_utc=POSTWALL_LIVE_TS - timedelta(hours=1),
        allow_postwall_live=True,
    )
    fwd = {"DECIDE_EARLY_IGNITION": "0.80", "REJECT_CHASE_TRAP": "0.12", "cannot_tell": "0.08"}
    rev = {"DECIDE_EARLY_IGNITION": "0.76", "REJECT_CHASE_TRAP": "0.16", "cannot_tell": "0.08"}

    t2_live = _make_track2_signal(
        direction="SHORT",
        ofi_5s=Decimal("-0.80"),
        vwap_dist_natr=Decimal("-0.75"),
        decision_ts_utc=POSTWALL_LIVE_TS,
        signal_ts_utc=POSTWALL_LIVE_TS - timedelta(seconds=5),
        allow_postwall_live=True,
    )
    receipt = build_early_ignition_decision_card(
        t2_live,
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=mod_postwall,
        historical_base_rate_evidence=ev_postwall,
        win_payoff_bps="250",
        loss_payoff_bps="100",
        calibration_rows=cal_rows_postwall,
    )
    assert receipt.verdict == "DECIDE_EARLY_IGNITION"
    assert receipt.mean_edge_bound.mean_edge_lcb_bps > Decimal("0")
    assert "SMCP" in receipt.kv_decision_card.rendered_text
    assert verify_decision_receipt(receipt) is True

    # Sealed holdout 2026-10-02..2026-10-15 unconditionally refused
    with pytest.raises(ValidationError, match="sealed holdout"):
        _make_track1_signal(
            decision_ts_utc=SEALED_HOLDOUT_TS,
            signal_ts_utc=SEALED_HOLDOUT_TS - timedelta(seconds=5),
            allow_postwall_live=True,
        )

    # Chase-trap relabel forgery (R1 PoC A) still rejected!
    chase = build_early_ignition_decision_card(
        _make_track1_signal(vwap_dist_natr=Decimal("2.45"), mtf_agreement="ALIGNED"),
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=_make_model_base_rate_evidence(),
        historical_base_rate_evidence=_make_base_rate_evidence(),
        win_payoff_bps="200",
        loss_payoff_bps="80",
        calibration_rows=_make_calibration_rows(win_payoff_bps=Decimal("200")),
    )
    assert chase.verdict == "REJECT_CHASE_TRAP"
    forged_a = _rehash_receipt(
        chase.model_copy(
            update={
                "verdict": "DECIDE_EARLY_IGNITION",
                "verdict_reasons": ("ok",),
                "advisory_risk_fraction": chase.calibrated_ev.bounded_risk_fraction,
                "advisory_notional_fraction": chase.calibrated_ev.bounded_notional_fraction,
            }
        )
    )
    with pytest.raises(ReceiptVerificationError, match="derived verdict mismatch"):
        verify_decision_receipt(forged_a)


# ---------------------------------------------------------------------------
# Wave 37 R4 Hardening Regressions: P1-A through P1-F, P2s, & Verifier Forgeries
# ---------------------------------------------------------------------------


def test_r3_p1_a_zero_cardinality_side_channel() -> None:
    """P1-A: Asymmetric presence/count of dropped keys produces identical blind payload & seal."""
    with_pnl = prepare_blind_audit_payload({"sector": "XLK", "realized_pnl_bps": 12})
    without_pnl = prepare_blind_audit_payload({"sector": "XLK"})
    with_many = prepare_blind_audit_payload(
        {
            "sector": "XLK",
            "exit_price": 105.0,
            "mfe_bps": 80,
            "mae_bps": -5,
            "extra_noise": "dropped",
        },
        allowed_feature_keys=DEFAULT_CONTEXT_METADATA_ALLOWLIST,
        strict_scalar_allowlist=True,
    )
    clean_strict = prepare_blind_audit_payload(
        {"sector": "XLK"},
        allowed_feature_keys=DEFAULT_CONTEXT_METADATA_ALLOWLIST,
        strict_scalar_allowlist=True,
    )
    assert with_pnl.model_dump() == without_pnl.model_dump()
    assert with_many.model_dump() == clean_strict.model_dump()
    assert not hasattr(with_pnl, "stripped_count")
    assert "stripped_count" not in with_pnl.model_dump()

    cal_rows = _make_calibration_rows()
    fwd = {"DECIDE_EARLY_IGNITION": "0.80", "REJECT_CHASE_TRAP": "0.12", "cannot_tell": "0.08"}
    rev = {"DECIDE_EARLY_IGNITION": "0.76", "REJECT_CHASE_TRAP": "0.16", "cannot_tell": "0.08"}
    hist_ev = _make_base_rate_evidence()
    mod_ev = _make_model_base_rate_evidence()

    r1 = build_early_ignition_decision_card(
        _make_track1_signal(),
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=mod_ev,
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="80",
        calibration_rows=cal_rows,
        raw_context_metadata={"sector": "XLK", "realized_pnl_bps": 12, "exit_price": 105.0},
    )
    r2 = build_early_ignition_decision_card(
        _make_track1_signal(),
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=mod_ev,
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="80",
        calibration_rows=cal_rows,
        raw_context_metadata={"sector": "XLK"},
    )
    assert r1.blind_audit_payload is not None and r2.blind_audit_payload is not None
    assert r1.blind_audit_payload.model_dump() == r2.blind_audit_payload.model_dump()
    assert r1.receipt_sha256 == r2.receipt_sha256
    assert verify_decision_receipt(r1) is True


def test_r3_p1_b_value_level_screening_closed_enums_and_p2_1_single_letter_ticker() -> None:
    """P1-B + P2-1: Strict value screening for labels/dates/tickers & 1-char tickers."""
    # Exact R3 P1-B PoCs fail closed standalone AND through builder
    for bad_meta in [
        {"regime_tag": "WIN"},
        {"regime_tag": "LOSS"},
        {"desk_tag": "outcome_WIN"},
        {"session": "2026-09-25"},
        {"session": "20260925"},
        {"sector": "NVDA"},
        {"desk_tag": "AAPL"},
        {"sector": 123},
        {"regime_tag": True},
    ]:
        with pytest.raises(BlindAuditError):
            prepare_blind_audit_payload(
                bad_meta,
                allowed_feature_keys=DEFAULT_CONTEXT_METADATA_ALLOWLIST,
                strict_scalar_allowlist=True,
                allowed_value_enums=DEFAULT_CONTEXT_METADATA_ENUMS,
                forbid_dates=True,
                fit_window=True,
                forbidden_symbol="NVDA",
            )

    # Even without allowed_value_enums, strict mode catches labels, dates, epochs (s/ms/us/ns),
    # YYYYMMDD ints, letter-glued years (R4-P2-7), pair-shaped values (R4-P2-1), & FIT tickers
    for bad_custom in [
        {"custom_tag": "WIN"},
        {"custom_tag": "LOSS"},
        {"custom_tag": "outcome_WIN"},
        {"custom_tag": "cannot_tell"},
        {"custom_tag": "2026-09-25"},
        {"custom_tag": "20260925"},
        {"custom_tag": 20260925},
        {"custom_tag": "Q3_2026"},
        {"custom_tag": "regime2026"},
        {"custom_tag": 1758810600},
        {"custom_tag": "1758810600000000"},
        {"custom_tag": 1758810600000000000},
        {"custom_tag": "AAPL"},
        {"custom_tag": "NVDA_DESK"},
        {"custom_tag": ["win", 1]},
    ]:
        with pytest.raises(BlindAuditError):
            prepare_blind_audit_payload(
                bad_custom,
                allowed_feature_keys={"custom_tag"},
                strict_scalar_allowlist=True,
                forbid_dates=True,
                fit_window=True,
                forbidden_symbol="NVDA",
            )

    # R4-P1-1: Forbidden key synonyms (won, is_winner, hit_tp, stopped_out, was_profitable)
    # and bare str allowlists fail closed in standalone strict mode too!
    for bad_key in ("won", "is_winner", "hit_tp", "stopped_out", "was_profitable"):
        with pytest.raises(BlindAuditError):
            prepare_blind_audit_payload(
                {bad_key: True},
                allowed_feature_keys={bad_key},
                strict_scalar_allowlist=True,
            )
    with pytest.raises(BlindAuditError, match="not str"):
        prepare_blind_audit_payload(
            {"sector": "XLK"},
            allowed_feature_keys="sector",
            strict_scalar_allowlist=True,
        )

    # R4-P2-1: Pair-shaped value on closed-enum key raises instead of silently dropping
    with pytest.raises(BlindAuditError):
        prepare_blind_audit_payload(
            {"sector": ["win", 1]},
            allowed_feature_keys=DEFAULT_CONTEXT_METADATA_ALLOWLIST,
            strict_scalar_allowlist=True,
            allowed_value_enums=DEFAULT_CONTEXT_METADATA_ENUMS,
        )

    # Benign custom snake_case value passes in FIT mode
    ok_custom = prepare_blind_audit_payload(
        {"custom_tag": "high_liquidity"},
        allowed_feature_keys={"custom_tag"},
        strict_scalar_allowlist=True,
        forbid_dates=True,
        fit_window=True,
        forbidden_symbol="NVDA",
    )
    assert ok_custom.sanitized_payload == {"custom_tag": "high_liquidity"}

    # Every default closed-enum value passes strict FIT validation cleanly
    for key, vocab in DEFAULT_CONTEXT_METADATA_ENUMS.items():
        for val in vocab:
            out = prepare_blind_audit_payload(
                {key: val},
                allowed_feature_keys=DEFAULT_CONTEXT_METADATA_ALLOWLIST,
                strict_scalar_allowlist=True,
                allowed_value_enums=DEFAULT_CONTEXT_METADATA_ENUMS,
                forbid_dates=True,
                fit_window=True,
                forbidden_symbol="NVDA",
            )
            assert (
                verify_blind_audit_payload(
                    out,
                    required_allowlist=DEFAULT_CONTEXT_METADATA_ALLOWLIST,
                    require_strict_scalar=True,
                    allowed_value_enums=DEFAULT_CONTEXT_METADATA_ENUMS,
                    forbid_dates=True,
                    fit_window=True,
                    forbidden_symbol="NVDA",
                )
                is True
            )

    cal_rows = _make_calibration_rows()
    fwd = {"DECIDE_EARLY_IGNITION": "0.80", "REJECT_CHASE_TRAP": "0.12", "cannot_tell": "0.08"}
    rev = {"DECIDE_EARLY_IGNITION": "0.76", "REJECT_CHASE_TRAP": "0.16", "cannot_tell": "0.08"}
    hist_ev = _make_base_rate_evidence()
    mod_ev = _make_model_base_rate_evidence()

    # Builder rejects P1-B PoCs
    for bad_meta in [
        {"regime_tag": "WIN"},
        {"desk_tag": "outcome_WIN"},
        {"session": "2026-09-25"},
    ]:
        with pytest.raises(BlindAuditError):
            build_early_ignition_decision_card(
                _make_track1_signal(),
                forward_probs=fwd,
                reverse_probs=rev,
                model_base_rate_evidence=mod_ev,
                historical_base_rate_evidence=hist_ev,
                win_payoff_bps="180",
                loss_payoff_bps="80",
                calibration_rows=cal_rows,
                raw_context_metadata=bad_meta,
            )

    # R4-P1-1: Builder rejects ALL custom/non-closed-enum keys, label synonyms, & bare str!
    for bad_allow, bad_meta in [
        ({"won"}, {"won": True}),
        ({"is_winner"}, {"is_winner": 1}),
        ({"hit_tp"}, {"hit_tp": True}),
        ({"custom_tag"}, {"custom_tag": 20260925}),
        ({"custom_tag"}, {"custom_tag": "1758810600000000"}),
        ({"symbol"}, {"symbol": "NVDA"}),
        ({"ticker"}, {"ticker": "NVDA"}),
        ({"trade_date"}, {"trade_date": "2026-09-25"}),
        ({"event_timestamp"}, {"event_timestamp": 1758810600}),
    ]:
        with pytest.raises(BlindAuditError):
            build_early_ignition_decision_card(
                _make_track1_signal(),
                forward_probs=fwd,
                reverse_probs=rev,
                model_base_rate_evidence=mod_ev,
                historical_base_rate_evidence=hist_ev,
                win_payoff_bps="180",
                loss_payoff_bps="80",
                calibration_rows=cal_rows,
                context_metadata_allowlist=bad_allow,
                raw_context_metadata=bad_meta,
            )
    with pytest.raises(BlindAuditError, match="not str/bytes"):
        build_early_ignition_decision_card(
            _make_track1_signal(),
            forward_probs=fwd,
            reverse_probs=rev,
            model_base_rate_evidence=mod_ev,
            historical_base_rate_evidence=hist_ev,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cal_rows,
            context_metadata_allowlist="sector",
        )

    # P2-1: Single-letter ticker "T" does NOT false-positive on {"sector": "TECH"} in FIT mode,
    # while explicit token leak "NYSE/T" IS rejected in standalone strict FIT mode!
    r_single_letter = build_early_ignition_decision_card(
        _make_track1_signal(symbol="T"),
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=mod_ev,
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="80",
        calibration_rows=cal_rows,
        raw_context_metadata={"sector": "TECH"},
    )
    assert verify_decision_receipt(r_single_letter) is True

    with pytest.raises(BlindAuditError, match="signal symbol"):
        prepare_blind_audit_payload(
            {"custom_tag": "NYSE/T"},
            allowed_feature_keys={"custom_tag"},
            strict_scalar_allowlist=True,
            fit_window=True,
            forbidden_symbol="T",
        )

    # Signal's own ETF symbol ("XLK") still blocked in FIT mode even if in sector enum!
    with pytest.raises(BlindAuditError, match="signal symbol"):
        build_early_ignition_decision_card(
            _make_track1_signal(symbol="XLK"),
            forward_probs=fwd,
            reverse_probs=rev,
            model_base_rate_evidence=mod_ev,
            historical_base_rate_evidence=hist_ev,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cal_rows,
            raw_context_metadata={"sector": "XLK"},
        )


def test_r3_p1_c_standalone_ev_rejects_unattested_non_identity_shifts() -> None:
    """P1-C: Exact R3 PoC — unattested non-identity shifts fail closed in standalone EV API."""
    # Exact R3 PoC: arbitrary unattested pi_model / pi_hist without evidence
    cp_forged = prior_shift_probability("0.30", pi_model="0.05", pi_hist="0.40")
    with pytest.raises(UnshiftedProbabilityError, match="Unattested prior shift"):
        compute_calibrated_decision_ev(cp_forged, win_payoff_bps=180, loss_payoff_bps=80)

    # Half-attested shifts (only one of the two evidence records) ALSO fail closed
    hist_ev = _make_base_rate_evidence(n_observations=100, n_positives=40)
    mod_ev = _make_model_base_rate_evidence(mean_prob="0.50")
    cp_only_hist = prior_shift_probability("0.30", pi_model="0.05", base_rate_evidence=hist_ev)
    cp_only_mod = prior_shift_probability("0.30", pi_hist="0.40", model_base_rate_evidence=mod_ev)
    with pytest.raises(UnshiftedProbabilityError, match="Unattested prior shift"):
        compute_calibrated_decision_ev(cp_only_hist, win_payoff_bps=180, loss_payoff_bps=80)
    with pytest.raises(UnshiftedProbabilityError, match="Unattested prior shift"):
        compute_calibrated_decision_ev(cp_only_mod, win_payoff_bps=180, loss_payoff_bps=80)

    # Explicit opt-in allow_unattested_shift=True works standalone & is cryptographically sealed
    ev_optin = compute_calibrated_decision_ev(
        cp_forged,
        win_payoff_bps=180,
        loss_payoff_bps=80,
        allow_unattested_shift=True,
    )
    assert ev_optin.allow_unattested_shift is True
    assert verify_calibrated_decision_ev(ev_optin) is True
    with pytest.raises(UnshiftedProbabilityError, match="Unattested prior shift"):
        verify_calibrated_decision_ev(ev_optin.model_copy(update={"allow_unattested_shift": False}))


def test_r3_p1_d_and_p1_e_model_id_binding_and_trusted_registry_enforcement(
    tmp_path: Path,
) -> None:
    """P1-D + P1-E: Cross-bind ModelBaseRateEvidence.model_id & enforce trusted digest registry."""
    cal_rows = _make_calibration_rows()
    fwd = {"DECIDE_EARLY_IGNITION": "0.80", "REJECT_CHASE_TRAP": "0.12", "cannot_tell": "0.08"}
    rev = {"DECIDE_EARLY_IGNITION": "0.76", "REJECT_CHASE_TRAP": "0.16", "cannot_tell": "0.08"}
    hist_ev = _make_base_rate_evidence()

    # P1-D: Official source firewall org/repo ("typesafe-ai/jev") rejects mismatched model_id
    wrong_official_mod = _make_model_base_rate_evidence(model_id="typesafe-ai/jev-other")
    with pytest.raises(PriorShiftCalibrationError, match="ModelBaseRateEvidence.model_id"):
        build_early_ignition_decision_card(
            _make_track1_signal(),
            forward_probs=fwd,
            reverse_probs=rev,
            model_base_rate_evidence=wrong_official_mod,
            historical_base_rate_evidence=hist_ev,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cal_rows,
        )

    # P1-E exact R3 PoC: Self-asserted fake registry fails closed at builder AND verifier!
    attacker_bytes = b"anything"
    attacker_sha = hashlib.sha256(attacker_bytes).hexdigest()
    self_asserted_rec = verify_tdm_weight_integrity(
        model_id="x",
        runtime_profile="ollaya",
        source_url="https://github.com/ollaya-dev/ollaya",
        expected_sha256=attacker_sha,
        artifact_bytes=attacker_bytes,
        pinned_digest_registry={"x": attacker_sha},
    )
    assert self_asserted_rec.pinned_registry_verified is True

    # Standalone verify_weight_integrity_receipt(require_pinned_registry=True) refuses None registry
    with pytest.raises(WeightIntegrityError, match="trusted pinned_digest_registry"):
        verify_weight_integrity_receipt(self_asserted_rec, require_pinned_registry=True)

    trusted_bytes = b"trusted-ollaya-weights-v3"
    trusted_sha = hashlib.sha256(trusted_bytes).hexdigest()
    trusted_file = tmp_path / "trusted_ollaya.bin"
    trusted_file.write_bytes(trusted_bytes)
    trusted_registry = {"ollaya-jev-1.14": trusted_sha}

    mod_ev_x = _make_model_base_rate_evidence(model_id="x")
    # Builder refuses omitted pinned_digest_registry & refuses attacker receipt vs trusted registry
    with pytest.raises(WeightIntegrityError, match="trusted pinned_digest_registry"):
        build_early_ignition_decision_card(
            _make_track1_signal(),
            forward_probs=fwd,
            reverse_probs=rev,
            model_base_rate_evidence=mod_ev_x,
            historical_base_rate_evidence=hist_ev,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cal_rows,
            tdm_source_url="https://github.com/ollaya-dev/ollaya",
            tdm_source_kind="local_calibrated_runtime",
            weight_integrity_receipt=self_asserted_rec,
            pinned_digest_registry=None,
        )
    with pytest.raises(WeightIntegrityError, match="absent from pinned_digest_registry"):
        build_early_ignition_decision_card(
            _make_track1_signal(),
            forward_probs=fwd,
            reverse_probs=rev,
            model_base_rate_evidence=mod_ev_x,
            historical_base_rate_evidence=hist_ev,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cal_rows,
            tdm_source_url="https://github.com/ollaya-dev/ollaya",
            tdm_source_kind="local_calibrated_runtime",
            weight_integrity_receipt=self_asserted_rec,
            pinned_digest_registry=trusted_registry,
        )

    # Valid trusted local runtime receipt
    trusted_rec = verify_tdm_weight_integrity(
        model_id="ollaya-jev-1.14",
        runtime_profile="ollaya",
        source_url="https://github.com/ollaya-dev/ollaya",
        expected_sha256=trusted_sha,
        artifact_path=trusted_file,
        pinned_digest_registry=trusted_registry,
    )
    # P1-D: Local runtime rejects official model_id mismatched with weight receipt model_id
    with pytest.raises(PriorShiftCalibrationError, match="ModelBaseRateEvidence.model_id"):
        build_early_ignition_decision_card(
            _make_track1_signal(),
            forward_probs=fwd,
            reverse_probs=rev,
            model_base_rate_evidence=_make_model_base_rate_evidence(model_id="typesafe-ai/jev"),
            historical_base_rate_evidence=hist_ev,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cal_rows,
            tdm_source_url="https://github.com/ollaya-dev/ollaya",
            tdm_source_kind="local_calibrated_runtime",
            weight_integrity_receipt=trusted_rec,
            pinned_digest_registry=trusted_registry,
        )

    local_receipt = build_early_ignition_decision_card(
        _make_track1_signal(),
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=_make_model_base_rate_evidence(model_id="ollaya-jev-1.14"),
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="80",
        calibration_rows=cal_rows,
        tdm_source_url="https://github.com/ollaya-dev/ollaya",
        tdm_source_kind="local_calibrated_runtime",
        weight_integrity_receipt=trusted_rec,
        pinned_digest_registry=trusted_registry,
    )
    # Verifier fails closed if trusted registry is omitted OR contains a different digest!
    with pytest.raises(WeightIntegrityError, match="trusted pinned_digest_registry"):
        verify_decision_receipt(local_receipt)
    with pytest.raises(WeightIntegrityError, match="disagrees with pinned registry"):
        verify_decision_receipt(
            local_receipt, pinned_digest_registry={"ollaya-jev-1.14": attacker_sha}
        )
    assert verify_decision_receipt(local_receipt, pinned_digest_registry=trusted_registry) is True


def test_r3_p1_f_honest_two_point_outcomes_and_mean_edge_lcb_gate() -> None:
    """P1-F: Honest two-point binary outcomes drive DECIDE via mean-edge LCB & report conformal."""
    pytest.importorskip("mapie")
    hist_ev = _make_base_rate_evidence(n_observations=100, n_positives=40)
    mod_ev = _make_model_base_rate_evidence(mean_prob="0.50")
    # Exact R3 Track 1 numbers: avg raw_p = 0.78 -> calibrated_p = 0.7027027...;
    # W=180, L=80, cost=4 -> net_ev_bps ≈ 98.7027
    fwd = {"DECIDE_EARLY_IGNITION": "0.80", "REJECT_CHASE_TRAP": "0.12", "cannot_tell": "0.08"}
    rev = {"DECIDE_EARLY_IGNITION": "0.76", "REJECT_CHASE_TRAP": "0.16", "cannot_tell": "0.08"}

    # 1. Honest well-calibrated binary trades: 14/20 wins (70% matching calibrated_p ≈ 70.27%)
    honest_rows = _make_calibration_rows(n=20, n_wins=14, raw_p=Decimal("0.78"))
    decided = build_early_ignition_decision_card(
        _make_track1_signal(),
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=mod_ev,
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="80",
        calibration_rows=honest_rows,
    )
    assert decided.verdict == "DECIDE_EARLY_IGNITION"
    assert decided.advisory_risk_fraction > Decimal("0")
    assert decided.advisory_notional_fraction > Decimal("0")
    assert decided.mean_edge_bound.mean_edge_lcb_bps > Decimal("25")
    assert verify_mean_edge_confidence_bound(decided.mean_edge_bound) is True
    # Exact single-trade split-conformal interval is STILL reported & MAPIE cross-checked
    # (showing honest single-trade stop-loss downside lower_bps ≈ -84.00 < 0!)
    assert decided.conformal_interval.mapie_cross_checked is True
    assert abs(
        decided.conformal_interval.conformal_quantile_bps - Decimal("182.7027027")
    ) < Decimal("0.01")
    assert decided.conformal_interval.lower_bps < Decimal("-80")
    assert verify_decision_receipt(decided) is True

    # 2. Overconfident model: predicts 70.27%, empirically only 10/20 wins (50%) -> ABSTAIN!
    overconfident_rows = _make_calibration_rows(n=20, n_wins=10, raw_p=Decimal("0.78"))
    abstained_overconf = build_early_ignition_decision_card(
        _make_track1_signal(),
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=mod_ev,
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="80",
        calibration_rows=overconfident_rows,
    )
    assert abstained_overconf.mean_edge_bound.mean_edge_lcb_bps <= Decimal("0")
    assert abstained_overconf.verdict == "ABSTAIN_UNCERTAIN"
    assert abstained_overconf.advisory_risk_fraction == Decimal("0")
    assert verify_decision_receipt(abstained_overconf) is True

    # 3. Adversarial Attack 1: 0/20 wins calibrated at raw_p=0.01 (near-zero prob bias,
    #    but negative cohort realized edge!) -> blocked by cohort_realized_lcb_bps <= 0!
    zero_win_rows = _make_calibration_rows(n=20, n_wins=0, raw_p=Decimal("0.01"))
    abstained_zero_win = build_early_ignition_decision_card(
        _make_track1_signal(),
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=mod_ev,
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="80",
        calibration_rows=zero_win_rows,
    )
    assert abstained_zero_win.mean_edge_bound.cohort_realized_lcb_bps < Decimal("0")
    assert abstained_zero_win.verdict == "ABSTAIN_UNCERTAIN"

    # 4. Adversarial Attack 2: Strong 14/20 history, weak current signal (small positive EV)
    #    -> blocked by bias_adjusted_lcb_bps <= 0!
    fwd_marginal = {
        "DECIDE_EARLY_IGNITION": "0.52",
        "REJECT_CHASE_TRAP": "0.38",
        "cannot_tell": "0.10",
    }
    rev_marginal = {
        "DECIDE_EARLY_IGNITION": "0.50",
        "REJECT_CHASE_TRAP": "0.40",
        "cannot_tell": "0.10",
    }
    abstained_weak = build_early_ignition_decision_card(
        _make_track1_signal(),
        forward_probs=fwd_marginal,
        reverse_probs=rev_marginal,
        model_base_rate_evidence=mod_ev,
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="80",
        calibration_rows=honest_rows,
    )
    assert abstained_weak.calibrated_ev.edge_positive is True
    assert abstained_weak.mean_edge_bound.bias_adjusted_lcb_bps <= Decimal("0")
    assert abstained_weak.verdict == "ABSTAIN_UNCERTAIN"

    # 5. Adversarial Attack 3: Cloned/overlapping calibration timestamps rejected fail-closed!
    cloned_ts = FIT_DECISION_TS - timedelta(hours=1)
    cloned_rows = tuple(
        CalibrationTradeRow(
            timestamp_utc=cloned_ts,
            raw_p=Decimal("0.78"),
            realized_win=True,
            win_payoff_bps=Decimal("180"),
            loss_payoff_bps=Decimal("80"),
            roundtrip_cost_bps=Decimal("4"),
        )
        for _ in range(20)
    )
    with pytest.raises(PitIntegrityError, match="non-overlapping"):
        build_early_ignition_decision_card(
            _make_track1_signal(),
            forward_probs=fwd,
            reverse_probs=rev,
            model_base_rate_evidence=mod_ev,
            historical_base_rate_evidence=hist_ev,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cloned_rows,
        )

    # 6. Strict bool enforced on CalibrationTradeRow.realized_win
    with pytest.raises(ValidationError, match="strict bool"):
        CalibrationTradeRow(
            timestamp_utc=cloned_ts,
            raw_p=Decimal("0.78"),
            realized_win=cast(Any, 1),
            win_payoff_bps=Decimal("180"),
            loss_payoff_bps=Decimal("80"),
        )


def _assert_v1_receipt_compatibility(
    base: JevDecisionReceipt, hmac_key: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Signed-base 98dae7e1 synthetic fixture, originally generated with use_mapie=False.
    ci = base.conformal_interval
    assert (
        base.historical_base_rate_evidence.evidence_sha256,
        base.model_base_rate_evidence.evidence_sha256,
        base.calibrated_probability.calibration_receipt_sha256,
        base.calibrated_ev.ev_receipt_sha256,
        base.mean_edge_bound.bound_sha256,
        ci.interval_sha256,
    ) == (
        "a04d3e4260efd0cc0d9ac38c79a7645b856eecd10041ea42e07ffff857ee075a",
        "6abe0722b4823dc523158e948f83c9d118833e885b215ebc8dd1795962f70db1",
        "73ba143c2aa8e018a7cb2b4ef7c3b787bd6d11c6efdc2bfe381cb159d2d89907",
        "68e093346ffa89f9de4324d0bee9c701cdd3131d2b101471d3915ce6624356dc",
        "0c4bb11d3187dcfeb4ee749ef77692ad90f2ec1cc270e895cea2cbf6e920c0b4",
        "0a2857559b1c1ef57df1e7a8423f17a0e1cbde9ab66d049cbfbafa2bc0cb0283",
    )
    legacy = base.model_copy(
        update={
            "conformal_interval": ci.model_copy(
                update={
                    "backend": "stdlib_exact_split_conformal",
                    "mapie_version": None,
                    "mapie_cross_checked": False,
                }
            ),
            "receipt_sha256": "b8313d39a7d23e500ccf43a83a0cf1f664da8a7e1f51da76ed6118f2cd74172b",
            "receipt_hmac_sha256": (
                "dda144d44878fc2b648bfdc70283e54d94659650512d473731d04ee4b6a1631a"
            ),
        }
    )
    loaded = JevDecisionReceipt.model_validate_json(legacy.model_dump_json())
    assert verify_decision_receipt(loaded, hmac_key=hmac_key, require_hmac=True)

    # Simulate adding and renaming metadata in both the schema and the payload.
    fields = ci.model_dump()
    for name in ("future_metadata", "renamed_metadata"):
        with monkeypatch.context() as patch:
            patch.setitem(
                SplitConformalInterval.model_fields,
                name,
                SplitConformalInterval.model_fields["track"],
            )
            extended = {**fields, name: "unsealed"}
            assert canonical_sha256(_conformal_seal_payload(extended)) == ci.interval_sha256
    fields["alpha"] = Decimal("0.09")
    assert canonical_sha256(_conformal_seal_payload(fields)) != ci.interval_sha256
    del fields["alpha"]
    with pytest.raises(KeyError, match="alpha"):
        _conformal_seal_payload(fields)


def _assert_rebound_failures(receipt: JevDecisionReceipt) -> None:
    ev = receipt.calibrated_ev
    assert receipt.conformal_interval.alpha == Decimal("0.10")
    for rows, reason in (
        (_make_calibration_rows(n=5), "Insufficient calibration samples"),
        # At 50-digit precision these near-certain losses have exactly zero residuals.
        (_make_calibration_rows(n_wins=0, raw_p=Decimal("1e-60")), "Degenerate zero"),
    ):
        bound = compute_mean_edge_confidence_bound(
            calibration_rows=rows,
            model_base_rate_evidence=receipt.model_base_rate_evidence,
            historical_base_rate_evidence=receipt.historical_base_rate_evidence,
            current_point_ev_bps=ev.net_ev_bps,
            current_win_payoff_bps=ev.win_payoff_bps,
            current_loss_payoff_bps=ev.loss_payoff_bps,
            current_roundtrip_cost_bps=ev.roundtrip_cost_bps,
            decision_ts_utc=receipt.decision_ts_utc,
            track=receipt.track,
        )
        forged = receipt.model_copy(update={"calibration_rows": rows, "mean_edge_bound": bound})
        with pytest.raises(ReceiptVerificationError) as failure:
            verify_decision_receipt(_rehash_receipt(forged))
        assert type(failure.value.__cause__) is JevDecisionEngineError
        assert reason in str(failure.value.__cause__)


def test_r3_verifier_forged_receipts_p2_fixes_and_json_roundtrip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test verifier-side loosening/embargo/straddle forgeries, P2 fixes, & JSON round-trip."""
    cal_rows = _make_calibration_rows()
    hist_ev = _make_base_rate_evidence(n_observations=100, n_positives=40)
    mod_ev = _make_model_base_rate_evidence(mean_prob="0.50")
    fwd = {"DECIDE_EARLY_IGNITION": "0.80", "REJECT_CHASE_TRAP": "0.12", "cannot_tell": "0.08"}
    rev = {"DECIDE_EARLY_IGNITION": "0.76", "REJECT_CHASE_TRAP": "0.16", "cannot_tell": "0.08"}
    hmac_key = b"r4-json-roundtrip-hmac-key-2026!!"

    base = build_early_ignition_decision_card(
        _make_track1_signal(),
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=mod_ev,
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="80",
        calibration_rows=cal_rows,
        raw_context_metadata={"sector": "XLK", "session": "RTH"},
        hmac_key=hmac_key,
        use_mapie=False,
    )
    assert base.conformal_interval.backend == "mapie_exact_split_conformal"
    assert base.conformal_interval.mapie_cross_checked is False
    assert base.conformal_interval.mapie_version

    # 1. Full persistence round-trip: model_dump_json -> model_validate_json -> verify!
    loaded = JevDecisionReceipt.model_validate_json(base.model_dump_json())
    assert loaded.receipt_sha256 == base.receipt_sha256
    assert verify_decision_receipt(loaded, hmac_key=hmac_key, require_hmac=True) is True

    _assert_v1_receipt_compatibility(base, hmac_key, monkeypatch)

    # Also JSON round-trip for local_calibrated_runtime with trusted pinned_digest_registry
    w_bytes = b"roundtrip-ollaya-weights"
    w_sha = hashlib.sha256(w_bytes).hexdigest()
    w_file = tmp_path / "rt.bin"
    w_file.write_bytes(w_bytes)
    reg = {"ollaya-rt-1": w_sha}
    w_rec = verify_tdm_weight_integrity(
        model_id="ollaya-rt-1",
        runtime_profile="ollaya",
        source_url="https://github.com/ollaya-dev/ollaya",
        expected_sha256=w_sha,
        artifact_path=w_file,
        pinned_digest_registry=reg,
    )
    local_base = build_early_ignition_decision_card(
        _make_track1_signal(),
        forward_probs=fwd,
        reverse_probs=rev,
        model_base_rate_evidence=_make_model_base_rate_evidence(model_id="ollaya-rt-1"),
        historical_base_rate_evidence=hist_ev,
        win_payoff_bps="180",
        loss_payoff_bps="80",
        calibration_rows=cal_rows,
        tdm_source_url="https://github.com/ollaya-dev/ollaya",
        tdm_source_kind="local_calibrated_runtime",
        weight_integrity_receipt=w_rec,
        pinned_digest_registry=reg,
    )
    local_loaded = JevDecisionReceipt.model_validate_json(local_base.model_dump_json())
    assert verify_decision_receipt(local_loaded, pinned_digest_registry=reg) is True

    # 2. Verifier-side loosening with validly re-hashed forged receipts!
    unsigned = _rehash_receipt(base.model_copy(update={"receipt_hmac_sha256": None}))
    assert verify_decision_receipt(unsigned) is True

    _assert_rebound_failures(unsigned)

    # 2a. Loosened policy on forged receipt
    forged_policy = _rehash_receipt(
        unsigned.model_copy(
            update={
                "policy": unsigned.policy.model_copy(update={"max_vwap_dist_natr": Decimal("50")})
            }
        )
    )
    with pytest.raises(JevDecisionEngineError, match="loosens max_vwap_dist_natr"):
        verify_decision_receipt(forged_policy)

    # 2b. Loosened max_flip_delta, fail_on_argmax_flip=False, sum_tolerance=0.01 (P2-3)
    for bad_agg in [
        aggregate_bidirectional_order(
            fwd,
            rev,
            max_flip_delta=Decimal("1.0"),
            forward_question_fingerprint=unsigned.kv_decision_card.forward_question_fingerprint,
            reverse_question_fingerprint=unsigned.kv_decision_card.reverse_question_fingerprint,
        ),
        aggregate_bidirectional_order(
            fwd,
            rev,
            fail_on_argmax_flip=False,
            forward_question_fingerprint=unsigned.kv_decision_card.forward_question_fingerprint,
            reverse_question_fingerprint=unsigned.kv_decision_card.reverse_question_fingerprint,
        ),
        aggregate_bidirectional_order(
            fwd,
            rev,
            sum_tolerance=Decimal("0.01"),
            forward_question_fingerprint=unsigned.kv_decision_card.forward_question_fingerprint,
            reverse_question_fingerprint=unsigned.kv_decision_card.reverse_question_fingerprint,
        ),
    ]:
        with pytest.raises(ReceiptVerificationError):
            verify_decision_receipt(
                _rehash_receipt(unsigned.model_copy(update={"order_aggregation": bad_agg}))
            )

    # 2c. Loosened conformal alpha=0.50 on forged receipt
    preds_syn, outs_syn, ts_syn = _make_calibration_series(n=20)
    ci_loose_alpha = compute_split_conformal_interval(
        point_pred_bps=unsigned.calibrated_ev.net_ev_bps,
        calibration_predictions_bps=preds_syn,
        calibration_outcomes_bps=outs_syn,
        calibration_timestamps_utc=ts_syn,
        decision_ts_utc=FIT_DECISION_TS,
        alpha=Decimal("0.50"),
        track="TRACK_1_TECH_MID_LARGE",
    )
    with pytest.raises(ReceiptVerificationError, match="alpha"):
        verify_decision_receipt(
            _rehash_receipt(unsigned.model_copy(update={"conformal_interval": ci_loose_alpha}))
        )

    # 2d. Loosened calibration_horizon_seconds=0 on forged receipt
    ci_zero_horizon = compute_split_conformal_interval(
        point_pred_bps=unsigned.calibrated_ev.net_ev_bps,
        calibration_predictions_bps=preds_syn,
        calibration_outcomes_bps=outs_syn,
        calibration_timestamps_utc=ts_syn,
        decision_ts_utc=FIT_DECISION_TS,
        alpha=Decimal("0.10"),
        calibration_horizon_seconds=0,
        track="TRACK_1_TECH_MID_LARGE",
    )
    with pytest.raises(PitIntegrityError, match="calibration_horizon_seconds"):
        verify_decision_receipt(
            _rehash_receipt(unsigned.model_copy(update={"conformal_interval": ci_zero_horizon}))
        )

    # 2e. Forged receipt with decoupled SplitConformalInterval (unrelated residuals) rejected!
    ci_decoupled = compute_split_conformal_interval(
        point_pred_bps=unsigned.calibrated_ev.net_ev_bps,
        calibration_predictions_bps=preds_syn,
        calibration_outcomes_bps=outs_syn,
        calibration_timestamps_utc=ts_syn,
        decision_ts_utc=FIT_DECISION_TS,
        alpha=Decimal("0.10"),
        calibration_horizon_seconds=300,
        track="TRACK_1_TECH_MID_LARGE",
    )
    with pytest.raises(ReceiptVerificationError, match="not bound to sealed predictor"):
        verify_decision_receipt(
            _rehash_receipt(unsigned.model_copy(update={"conformal_interval": ci_decoupled}))
        )

    # 2f. Verifier-side embargo check on forged HistoricalBaseRateEvidence & ModelBaseRateEvidence
    leaky_hist = _make_base_rate_evidence(
        window_end_utc=FIT_DECISION_TS - timedelta(seconds=10), label_horizon_seconds=300
    )
    with pytest.raises(PitIntegrityError, match="label-horizon embargo"):
        verify_decision_receipt(
            _rehash_receipt(
                unsigned.model_copy(update={"historical_base_rate_evidence": leaky_hist})
            )
        )
    leaky_mod = _make_model_base_rate_evidence(
        window_end_utc=FIT_DECISION_TS + timedelta(seconds=1)
    )
    with pytest.raises(PitIntegrityError, match="strictly precede"):
        verify_decision_receipt(
            _rehash_receipt(unsigned.model_copy(update={"model_base_rate_evidence": leaky_mod}))
        )

    # 2g. Verifier-side straddle check on forged SplitConformalInterval / MeanEdgeConfidenceBound
    ci_fields = {
        k: getattr(unsigned.conformal_interval, k)
        for k in unsigned.conformal_interval.__class__.model_fields
    }
    ci_fields["allow_postwall_live"] = True
    ci_fields["calibration_window_start_utc"] = datetime(2026, 9, 20, 14, 0, tzinfo=UTC)
    ci_fields["calibration_window_end_utc"] = POSTWALL_LIVE_TS - timedelta(hours=1)
    ci_fields["decision_ts_utc"] = POSTWALL_LIVE_TS
    ci_fields["interval_sha256"] = canonical_sha256(_conformal_seal_payload(ci_fields))
    straddle_ci = unsigned.conformal_interval.model_copy(update=ci_fields)
    with pytest.raises(SealedHoldoutViolationError, match="spans across"):
        verify_decision_receipt(
            _rehash_receipt(unsigned.model_copy(update={"conformal_interval": straddle_ci}))
        )

    me_fields = {
        k: getattr(unsigned.mean_edge_bound, k) for k in MeanEdgeConfidenceBound.model_fields
    }
    me_fields["allow_postwall_live"] = True
    me_fields["calibration_window_start_utc"] = datetime(2026, 9, 20, 14, 0, tzinfo=UTC)
    me_fields["calibration_window_end_utc"] = POSTWALL_LIVE_TS - timedelta(hours=1)
    me_fields["decision_ts_utc"] = POSTWALL_LIVE_TS
    me_fields["bound_sha256"] = canonical_sha256(_mean_edge_seal_payload(me_fields))
    straddle_me = unsigned.mean_edge_bound.model_copy(update=me_fields)
    with pytest.raises(SealedHoldoutViolationError, match="spans across"):
        verify_mean_edge_confidence_bound(straddle_me)

    # 2h. P2-4: Horizon mismatch between HistoricalBaseRateEvidence & calibration_horizon_seconds
    hist_600 = _make_base_rate_evidence(label_horizon_seconds=600)
    with pytest.raises(PitIntegrityError, match="label_horizon_seconds"):
        build_early_ignition_decision_card(
            _make_track1_signal(),
            forward_probs=fwd,
            reverse_probs=rev,
            model_base_rate_evidence=mod_ev,
            historical_base_rate_evidence=hist_600,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=cal_rows,
            calibration_horizon_seconds=300,
        )

    # 2i. P2-6: Standalone HistoricalPriorShiftCalibrator enforces decision_ts_utc embargo!
    with pytest.raises(PitIntegrityError, match="label-horizon embargo"):
        HistoricalPriorShiftCalibrator(
            base_rate_evidence=leaky_hist,
            model_base_rate_evidence=mod_ev,
            decision_ts_utc=FIT_DECISION_TS,
        )

    # 2j. P2-2: Fake MAPIE raising AttributeError/IndexError/KeyError wraps cleanly
    for exc_type in (AttributeError, IndexError, KeyError):
        bad_mod = types.ModuleType("mapie.regression")

        class _BrokenMapie:
            def __init__(self, **kwargs: Any) -> None:
                pass

            def conformalize(self, x_cal: Any, y_cal: Any) -> Self:
                return self

            def predict_interval(self, x_new: Any, _exc: type[Exception] = exc_type) -> Any:
                raise _exc("api drift")

        cast(Any, bad_mod).SplitConformalRegressor = _BrokenMapie
        monkeypatch.setitem(sys.modules, "mapie.regression", bad_mod)
        with pytest.raises(JevDecisionEngineError, match="MAPIE cross-check failed"):
            compute_split_conformal_interval(
                point_pred_bps=Decimal("40.0"),
                calibration_predictions_bps=preds_syn,
                calibration_outcomes_bps=outs_syn,
                calibration_timestamps_utc=ts_syn,
                decision_ts_utc=FIT_DECISION_TS,
                alpha=Decimal("0.10"),
                use_mapie=True,
            )

    # 2k. Standalone compute_mean_edge_confidence_bound matches receipt bound
    standalone_bound = compute_mean_edge_confidence_bound(
        calibration_rows=cal_rows,
        model_base_rate_evidence=mod_ev,
        historical_base_rate_evidence=hist_ev,
        current_point_ev_bps=unsigned.calibrated_ev.net_ev_bps,
        current_win_payoff_bps=unsigned.calibrated_ev.win_payoff_bps,
        current_loss_payoff_bps=unsigned.calibrated_ev.loss_payoff_bps,
        current_roundtrip_cost_bps=unsigned.calibrated_ev.roundtrip_cost_bps,
        decision_ts_utc=FIT_DECISION_TS,
        track="TRACK_1_TECH_MID_LARGE",
    )
    assert standalone_bound == unsigned.mean_edge_bound

    # 2l. Verifier-side forged receipts: P1-B/R4-P1-1 blind-audit leaks, P1-C opt-in,
    #     P1-D model_id mismatch, & R4 §4 test gaps (flipped row win, forged cohort radius,
    #     builder-level straddling calibration_rows, & standalone track mismatch) ALL fail closed!
    assert unsigned.blind_audit_payload is not None
    for bad_sanitized in [{"regime_tag": "WIN"}, {"session": "2026-09-25"}]:
        bad_san_sha = canonical_sha256(bad_sanitized)
        bad_prov_sha = canonical_sha256(
            {
                "schema_version": "tier0.blind-audit-payload.v1",
                "blind_verified": True,
                "allowlist_enforced": True,
                "strict_scalar_allowlist": True,
                "sanitized_payload_sha256": bad_san_sha,
            }
        )
        forged_blind = unsigned.blind_audit_payload.model_copy(
            update={
                "sanitized_payload": bad_sanitized,
                "sanitized_payload_sha256": bad_san_sha,
                "blind_audit_provenance_sha256": bad_prov_sha,
            }
        )
        with pytest.raises(BlindAuditError):
            verify_decision_receipt(
                _rehash_receipt(
                    unsigned.model_copy(
                        update={
                            "blind_audit_payload": forged_blind,
                            "blind_audit_provenance_sha256": bad_prov_sha,
                        }
                    )
                )
            )

    # R4-P1-1 forged verifier regressions: custom keys {"won": True}, {"is_winner": 1},
    # {"hit_tp": True}, {"custom_tag": 20260925}, {"custom_tag": "1758810600000000"}
    for bad_key, bad_val in [
        ("won", True),
        ("is_winner", 1),
        ("hit_tp", True),
        ("custom_tag", 20260925),
        ("custom_tag", "1758810600000000"),
    ]:
        bad_dict = {bad_key: bad_val}
        bad_san_sha = canonical_sha256(bad_dict)
        bad_prov_sha = canonical_sha256(
            {
                "schema_version": "tier0.blind-audit-payload.v1",
                "blind_verified": True,
                "allowlist_enforced": True,
                "strict_scalar_allowlist": True,
                "sanitized_payload_sha256": bad_san_sha,
            }
        )
        forged_blind = unsigned.blind_audit_payload.model_copy(
            update={
                "sanitized_payload": bad_dict,
                "sanitized_payload_sha256": bad_san_sha,
                "blind_audit_provenance_sha256": bad_prov_sha,
            }
        )
        with pytest.raises(ReceiptVerificationError):
            verify_decision_receipt(
                _rehash_receipt(
                    unsigned.model_copy(
                        update={
                            "context_metadata_allowlist": (bad_key,),
                            "blind_audit_payload": forged_blind,
                            "blind_audit_provenance_sha256": bad_prov_sha,
                        }
                    )
                )
            )

    # R4 §4 gap #2: Flip one calibration_rows[i].realized_win while keeping stale mean_edge_bound
    flipped_rows = (
        unsigned.calibration_rows[0].model_copy(
            update={"realized_win": not unsigned.calibration_rows[0].realized_win}
        ),
        *unsigned.calibration_rows[1:],
    )
    with pytest.raises(ReceiptVerificationError, match="disagrees with sealed calibration_rows"):
        verify_decision_receipt(
            _rehash_receipt(unsigned.model_copy(update={"calibration_rows": flipped_rows}))
        )

    # R4 §4 gap #3: Re-sealed MeanEdgeConfidenceBound with forged shrunk cohort_realized_radius_bps
    shrunk_fields = {
        k: getattr(unsigned.mean_edge_bound, k) for k in MeanEdgeConfidenceBound.model_fields
    }
    shrunk_fields["cohort_realized_radius_bps"] = Decimal("0.01")
    shrunk_fields["cohort_realized_lcb_bps"] = shrunk_fields["mean_realized_edge_bps"] - Decimal(
        "0.01"
    )
    shrunk_fields["mean_edge_lcb_bps"] = min(
        shrunk_fields["cohort_realized_lcb_bps"], shrunk_fields["bias_adjusted_lcb_bps"]
    )
    shrunk_fields["bound_sha256"] = canonical_sha256(_mean_edge_seal_payload(shrunk_fields))
    shrunk_bound = unsigned.mean_edge_bound.model_copy(update=shrunk_fields)
    with pytest.raises(ReceiptVerificationError, match="disagrees with sealed calibration_rows"):
        verify_decision_receipt(
            _rehash_receipt(unsigned.model_copy(update={"mean_edge_bound": shrunk_bound}))
        )

    # R4 §4 gap #4: calibration_rows straddling the sealed holdout rejected directly in builder!
    postwall_start = datetime(2026, 10, 16, 13, 30, tzinfo=UTC)
    ev_pw = _make_base_rate_evidence(
        window_start_utc=postwall_start,
        window_end_utc=POSTWALL_LIVE_TS - timedelta(days=1),
        allow_postwall_live=True,
    )
    mod_pw = _make_model_base_rate_evidence(
        window_start_utc=postwall_start,
        window_end_utc=POSTWALL_LIVE_TS - timedelta(hours=1),
        allow_postwall_live=True,
    )
    straddle_rows = (
        CalibrationTradeRow(
            timestamp_utc=datetime(2026, 9, 20, 14, 0, tzinfo=UTC),
            raw_p=Decimal("0.78"),
            realized_win=True,
            win_payoff_bps=Decimal("180"),
            loss_payoff_bps=Decimal("80"),
            roundtrip_cost_bps=Decimal("4"),
        ),
        *_make_calibration_rows(n=19, n_wins=13, anchor_ts=POSTWALL_LIVE_TS),
    )
    with pytest.raises(SealedHoldoutViolationError, match="spans across"):
        build_early_ignition_decision_card(
            _make_track1_signal(
                decision_ts_utc=POSTWALL_LIVE_TS,
                signal_ts_utc=POSTWALL_LIVE_TS - timedelta(seconds=5),
                allow_postwall_live=True,
            ),
            forward_probs=fwd,
            reverse_probs=rev,
            model_base_rate_evidence=mod_pw,
            historical_base_rate_evidence=ev_pw,
            win_payoff_bps="180",
            loss_payoff_bps="80",
            calibration_rows=straddle_rows,
        )

    # R4-P2-8: Standalone prior_shift_probability rejects cross-track evidence mismatch!
    mod_t2 = _make_model_base_rate_evidence(track="TRACK_2_SMALL_CAP_EARLY_EXTREME")
    with pytest.raises(PriorShiftCalibrationError, match="base_rate_evidence.track"):
        prior_shift_probability("0.70", base_rate_evidence=hist_ev, model_base_rate_evidence=mod_t2)

    forged_ev_optin = compute_calibrated_decision_ev(
        unsigned.calibrated_probability,
        win_payoff_bps=unsigned.calibrated_ev.win_payoff_bps,
        loss_payoff_bps=unsigned.calibrated_ev.loss_payoff_bps,
        roundtrip_cost_bps=unsigned.calibrated_ev.roundtrip_cost_bps,
        allow_unattested_shift=True,
    )
    with pytest.raises(ReceiptVerificationError, match="allow_unattested_shift=True"):
        verify_decision_receipt(
            _rehash_receipt(unsigned.model_copy(update={"calibrated_ev": forged_ev_optin}))
        )

    wrong_mod_ev = _make_model_base_rate_evidence(model_id="typesafe-ai/wrong-model")
    with pytest.raises(PriorShiftCalibrationError, match="ModelBaseRateEvidence.model_id"):
        verify_decision_receipt(
            _rehash_receipt(unsigned.model_copy(update={"model_base_rate_evidence": wrong_mod_ev}))
        )
    with pytest.raises(PriorShiftCalibrationError, match="ModelBaseRateEvidence.model_id"):
        verify_decision_receipt(
            _rehash_receipt(
                local_base.model_copy(
                    update={"model_base_rate_evidence": _make_model_base_rate_evidence()}
                )
            ),
            pinned_digest_registry=reg,
        )
