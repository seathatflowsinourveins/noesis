"""Wave 5 Sentinel regressions for JEV."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from tier0_sota import paper_jev_shadow_advisor as jev


class _IdentityCalibrator:
    """Minimal duck-typed JEV calibrator satisfying JevCalibratorProtocol."""

    def calibrate(self, raw_prob: Decimal, *, as_of_utc: datetime | None = None) -> Decimal:
        return raw_prob


def test_p1_01_jev_advisor_enforces_fit_cutoff_and_sealed_holdout_exclusion() -> None:
    """P1 #1 (#479): Oct 6 holdout & post-Oct-1 timestamps cannot yield valid or eligible."""
    cal = _IdentityCalibrator()
    ev = jev.StatisticalPromotionEvidence(
        track_id=jev.TRACK_1_CATALYST_IGNITION,
        cpcv_pbo=Decimal("0.15"),
        dsr=Decimal("0.98"),
        sample_count=50,
    )

    # Sealed holdout (Oct 6) and post-FIT (Dec 1) last_calibration_utc MUST raise fail-closed!
    for bad_cal_ts in (
        datetime(2026, 10, 6, 15, 0, tzinfo=UTC),
        datetime(2026, 10, 2, 0, 1, tzinfo=UTC),
        datetime(2026, 12, 1, 14, 0, tzinfo=UTC),
    ):
        with pytest.raises(ValueError, match="holdout|FIT cutoff"):
            jev.PaperJevShadowAdvisor(
                track_id=jev.TRACK_1_CATALYST_IGNITION,
                calibrator=cal,
                last_calibration_utc=bad_cal_ts,
                promotion_evidence=ev,
            )

    # CalibrationObservation inside Oct 2..15 or post-FIT MUST also raise fail-closed!
    with pytest.raises(ValueError, match="holdout"):
        jev.CalibrationObservation(
            observation_id="obs_oct6",
            track_id=jev.TRACK_1_CATALYST_IGNITION,
            observed_at_utc=datetime(2026, 10, 6, 15, 0, tzinfo=UTC),
            predicted_prob=Decimal("0.75"),
            outcome=True,
        )

    # Valid pre-wall advisor (FIT <= 2026-10-01) evaluating an Oct 6 signal MUST NOT pass!
    advisor = jev.PaperJevShadowAdvisor(
        track_id=jev.TRACK_1_CATALYST_IGNITION,
        calibrator=cal,
        last_calibration_utc=datetime(2026, 10, 1, 20, 0, tzinfo=UTC),
        promotion_evidence=ev,
    )
    oct6_signal = jev.PaperJevSignalInput(
        signal_id="sig_oct6",
        symbol="NVDA",
        track_id=jev.TRACK_1_CATALYST_IGNITION,
        as_of_utc=datetime(2026, 10, 6, 15, 0, tzinfo=UTC),
        raw_prob=Decimal("0.85"),
    )
    dec = advisor.evaluate_signal(oct6_signal)
    assert dec.causal_pit_valid is False
    assert dec.action == "NO_TRADE"
    assert dec.abstained is True
    assert "SEALED_HOLDOUT_WINDOW_VIOLATION" in dec.abstention_reasons
    assert dec.promotion_status == "PAPER_SHADOW_ONLY"
    assert "SEALED_HOLDOUT_WINDOW_VIOLATION" in dec.promotion_blocking_reasons

    with pytest.raises(ValueError, match="holdout"):
        advisor.evaluate_signal(oct6_signal, strict_causal_raise=True)
