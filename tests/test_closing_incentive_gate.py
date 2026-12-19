"""Black-box acceptance, boundary, TCA, manifest, and schema tests for ALPACA_PA2 closing gate."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

import jsonschema
import pytest
from pydantic import ValidationError

from tier0_sota.engine import (
    compute_collared_limit_price,
    get_session_protection_profile,
    select_pooled_trailing_schedule,
)
from tier0_sota.live.alert_after_manifest import (
    ALERT_AFTER_MANIFEST_SCHEMA,
    AlertAfterBar,
    build_alert_after_performance_manifest,
)
from tier0_sota.live.alert_pregate import AlertTelemetryPacketV3
from tier0_sota.live.closing_incentive_gate import (
    DESIGNATED_ACCOUNT,
    DESIGNATED_LANE_ID,
    ClosingIncentiveCandidateInput,
    ClosingIncentiveEligibilityVerdict,
    Side,
    build_closing_incentive_alert_after_event,
    compute_closing_incentive_tca_attribution,
    evaluate_closing_incentive_pa2_gate,
    evaluate_nyse_session_maturity,
    get_closing_incentive_verdict_json_schema,
)
from tier0_sota.live.paper_farm import compute_tca_record
from tier0_sota.live.ranking_contract import RISK_KERNEL_SHA256
from tier0_sota.risk import MAX_STOP_LOSS_PCT, TICK_DOLLAR

_NY_TZ = ZoneInfo("America/New_York")
_PINNED_ANT_AS_OF_UTC = datetime(2026, 12, 19, 0, 43, 2, tzinfo=UTC)
_REGULAR_RTH_POWER_HOUR_ET = datetime(2026, 12, 18, 15, 52, 0, tzinfo=_NY_TZ)


def _ant_snapshot_payload(
    *,
    as_of_utc: datetime = _PINNED_ANT_AS_OF_UTC,
    **overrides: Any,
) -> dict[str, Any]:
    """Build the pinned 2026-12-19T00:43:02Z NASDAQ:ANT snapshot payload."""
    bar_ts = as_of_utc - timedelta(seconds=12)
    filed_ts = as_of_utc - timedelta(seconds=10)
    payload: dict[str, Any] = {
        "case_id": "ANT-20261219-004302Z",
        "symbol": "ANT",
        "side": "LONG",
        "as_of_utc": as_of_utc,
        "filed_at_utc": filed_ts,
        "bar_ts_utc": bar_ts,
        "bar_timeframe": "1m",
        "scan_source_age_secs": Decimal("4.5"),
        "alert_age_sec": Decimal("10.0"),
        "clock_skew_sec": Decimal("0.25"),
        "paper_only": True,
        "live_execution_enabled": False,
        "l06_hard_locked": True,
        "semi_auto_confirmed": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
        "pa2_equity_usd": Decimal("93893.12"),
        "pa2_breaker_latched": False,
        "pa2_exit_reserve_intact": True,
        "daily_dd_pct": Decimal("-0.18"),
        "existing_lock_account": None,
        "venue_profile": "ALPACA_PAPER_200",
        "port": 4002,
        "coverage_manifest_readable": True,
        "last_price": Decimal("153.60"),
        "take_profit_price": None,
        "dollar_vol": Decimal("87046197043.20"),
        "adv_20_shares": Decimal("163555046.0"),
        "spread_bps": Decimal("9.1"),
        "natr_pct": Decimal("0.000897"),
        "halted": False,
        "halt_proximity_flag": False,
        "trading_status": "ACTIVE",
        "ssr_active": False,
        "etb_available": True,
        "sec_flag": "NONE",
        "rule612_boundary_crossed": False,
        "barstate_isconfirmed": True,
        "grand_rank": 18,
        "opportunity_track": "APPROACHING_REVERSAL_POINT",
        "trigger_family": "TREND_CONTINUATION",
        "session_bucket": "AFTER_HOURS",
        "lane": "PAPER_OBSERVATIONAL_UNGATED",
        "opportunity_quality_score": Decimal("68.9"),
        "confidence_score": Decimal("62.2"),
        "tod_rvol": Decimal("3.46"),
        "daily_change_pct": Decimal("11.71"),
        "ret_from_open_pct": Decimal("4.20"),
        "vwap_dist_atr": Decimal("0.95"),
        "upper_wick_frac": Decimal("0.15"),
        "xs_pct_rank_1m": Decimal("0.72"),
        "xs_rank_jump_3m": Decimal("0.08"),
        "xs_rank_jump": Decimal("0.08"),
        "day_event_crowding_count": 1,
        "mtf_aligned_count": 4,
        "mtf_substantiated_count": 5,
        "closed_bar_finality_attested": True,
        "closed_bar_source_refs": (
            "alpaca_stream_closed_bar:1m",
            "alpaca_stream_closed_bar:5m",
            "alpaca_stream_closed_bar:15m",
            "alpaca_stream_closed_bar:1h",
        ),
    }
    payload.update(overrides)
    return payload


def _assert_custody_invariants(verdict: ClosingIncentiveEligibilityVerdict) -> None:
    assert verdict.paper_only is True
    assert verdict.live_execution_enabled is False
    assert verdict.l06_hard_locked is True
    assert verdict.holdout_outcome_reads == 0
    assert verdict.order_eligible is False


def test_pinned_ant_after_hours_admission_onto_pa2() -> None:
    candidate = ClosingIncentiveCandidateInput.model_validate(_ant_snapshot_payload())
    verdict = evaluate_closing_incentive_pa2_gate(candidate)

    _assert_custody_invariants(verdict)
    assert verdict.admitted is True
    assert verdict.designated_account == DESIGNATED_ACCOUNT == "ALPACA_PA2"
    assert verdict.designated_lane_id == DESIGNATED_LANE_ID == "L2_STRUCTURAL_TREND"
    assert verdict.closing_window == "AFTER_HOURS_CATALYST"
    assert verdict.rejection_reasons == ()
    assert verdict.h128_advisory_band == "CALM_NON_CHASED_ADMIT"

    spec = verdict.protection_spec
    assert spec is not None
    assert spec.account == "ALPACA_PA2"
    assert spec.lane_id == "L2_STRUCTURAL_TREND"
    assert spec.closing_window == "AFTER_HOURS_CATALYST"
    assert spec.protection_mode == "COLLARED_STOP_LIMIT_SUPERVISED"
    assert spec.alpaca_order_class == "COLLARED_EXTENDED_LIMIT"
    assert spec.sized_shares >= 1
    assert spec.unprotected_shares_count == 0
    assert spec.synthetically_supervised_shares == spec.sized_shares
    assert spec.natively_protected_shares == 0
    assert spec.compulsory_trim_1550_guard_active is False
    assert spec.rth_to_after_hours_handover_ready is True

    _, schedule_map = select_pooled_trailing_schedule(candidate.natr_pct)
    prof_after = get_session_protection_profile("AFTER_HOURS", schedule_map)
    expected_stop_limit = compute_collared_limit_price(
        spec.stop_price,
        "LONG",
        prof_after.limit_collar_pct,
    )
    assert spec.stop_limit_price == expected_stop_limit
    assert spec.stop_limit_price == spec.stop_limit_price.quantize(TICK_DOLLAR)
    assert Decimal("0") < spec.stop_limit_price <= spec.stop_price < spec.entry_limit_price
    assert (spec.entry_limit_price - spec.stop_price) / spec.entry_limit_price <= MAX_STOP_LOSS_PCT


@pytest.mark.parametrize(
    ("take_profit_price", "expected_order_class", "expected_mode"),
    [
        (None, "OTO", "NATIVE_OTO_STOP"),
        (Decimal("158.50"), "BRACKET", "NATIVE_BRACKET_STOP"),
    ],
)
def test_pinned_ant_rth_power_hour_moc_admission_oto_and_bracket(
    take_profit_price: Decimal | None,
    expected_order_class: str,
    expected_mode: str,
) -> None:
    payload = _ant_snapshot_payload(
        as_of_utc=_REGULAR_RTH_POWER_HOUR_ET.astimezone(UTC),
        session_bucket="RTH",
        take_profit_price=take_profit_price,
    )
    verdict = evaluate_closing_incentive_pa2_gate(payload)

    _assert_custody_invariants(verdict)
    assert verdict.admitted is True
    assert verdict.designated_account == "ALPACA_PA2"
    assert verdict.designated_lane_id == "L2_STRUCTURAL_TREND"
    assert verdict.closing_window == "RTH_POWER_HOUR_MOC"
    assert verdict.rejection_reasons == ()

    spec = verdict.protection_spec
    assert spec is not None
    assert spec.alpaca_order_class == expected_order_class
    assert spec.protection_mode == expected_mode
    assert spec.take_profit_price == take_profit_price
    assert spec.natively_protected_shares == spec.sized_shares
    assert spec.synthetically_supervised_shares == 0
    assert spec.unprotected_shares_count == 0
    assert spec.compulsory_trim_1550_guard_active is True
    assert spec.rth_to_after_hours_handover_ready is True

    _, schedule_map = select_pooled_trailing_schedule(Decimal("0.000897"))
    prof_after = get_session_protection_profile("AFTER_HOURS", schedule_map)
    expected_handover_limit = compute_collared_limit_price(
        spec.stop_price,
        "LONG",
        prof_after.limit_collar_pct,
    )
    assert spec.stop_limit_price == expected_handover_limit
    assert spec.stop_limit_price == spec.stop_limit_price.quantize(TICK_DOLLAR)


def test_rth_power_hour_before_1550_et_leaves_trim_guard_inactive_and_supports_short() -> None:
    as_of_et = datetime(2026, 12, 18, 15, 20, 0, tzinfo=_NY_TZ)
    verdict = evaluate_closing_incentive_pa2_gate(
        _ant_snapshot_payload(
            as_of_utc=as_of_et.astimezone(UTC),
            session_bucket="RTH",
            side="SHORT",
            daily_change_pct=Decimal("-11.71"),
            take_profit_price=Decimal("148.00"),
        )
    )
    assert verdict.admitted is True
    assert verdict.protection_spec is not None
    assert verdict.protection_spec.compulsory_trim_1550_guard_active is False
    assert verdict.protection_spec.alpaca_order_class == "BRACKET"
    assert verdict.protection_spec.stop_price > verdict.protection_spec.entry_limit_price
    assert verdict.protection_spec.stop_limit_price >= verdict.protection_spec.stop_price


def test_drifted_ant_snapshot_004752z_rejected_by_confidence_floor() -> None:
    drifted_ts = datetime(2026, 12, 19, 0, 47, 52, tzinfo=UTC)
    verdict = evaluate_closing_incentive_pa2_gate(
        _ant_snapshot_payload(
            as_of_utc=drifted_ts,
            grand_rank=16,
            opportunity_track="EARLY_MOMENTUM_IGNITION",
            opportunity_quality_score=Decimal("77.9"),
            confidence_score=Decimal("56.29"),
            spread_bps=Decimal("10.4"),
        )
    )
    _assert_custody_invariants(verdict)
    assert verdict.admitted is False
    assert verdict.designated_account is None
    assert verdict.protection_spec is None
    assert "CONFIDENCE_SCORE_BELOW_MIN" in verdict.rejection_reasons


@pytest.mark.parametrize(
    ("overrides", "expected_reason"),
    [
        ({"daily_change_pct": Decimal("12.0")}, "H128_DAILY_CHANGE_EXHAUSTED"),
        ({"daily_change_pct": Decimal("-12.0")}, "H128_DAILY_CHANGE_EXHAUSTED"),
        ({"daily_change_pct": Decimal("15.0")}, "H128_DAILY_CHANGE_EXHAUSTED"),
        (
            {
                "xs_pct_rank_1m": Decimal("0.92"),
                "xs_rank_jump_3m": Decimal("0.22"),
                "xs_rank_jump": Decimal("0.22"),
                "vwap_dist_atr": Decimal("2.10"),
            },
            "H128_CLIMAX_CHASE_EXHAUSTION",
        ),
        (
            {
                "as_of_utc": datetime(2026, 10, 2, 20, 30, 0, tzinfo=UTC),
                "filed_at_utc": datetime(2026, 10, 2, 20, 29, 50, tzinfo=UTC),
                "bar_ts_utc": datetime(2026, 10, 2, 20, 29, 48, tzinfo=UTC),
            },
            "SEALED_HOLDOUT_VIOLATION",
        ),
        (
            {
                "as_of_utc": datetime(2026, 10, 15, 20, 30, 0, tzinfo=UTC),
                "filed_at_utc": datetime(2026, 10, 15, 20, 29, 50, tzinfo=UTC),
                "bar_ts_utc": datetime(2026, 10, 15, 20, 29, 48, tzinfo=UTC),
            },
            "SEALED_HOLDOUT_VIOLATION",
        ),
        ({"paper_only": False}, "PAPER_ONLY_REQUIRED"),
        ({"live_execution_enabled": True}, "LIVE_EXECUTION_DISABLED_REQUIRED"),
        ({"l06_hard_locked": False}, "L06_HARD_LOCK_REQUIRED"),
        ({"semi_auto_confirmed": True}, "SEMI_AUTO_CONFIRMED_FORBIDDEN"),
        ({"risk_kernel_sha256": "0" * 64}, "RISK_KERNEL_SHA256_MISMATCH"),
        ({"port": 4001}, "FORBIDDEN_LIVE_PORT"),
        ({"port": 7496}, "FORBIDDEN_LIVE_PORT"),
        ({"port": 8798}, "FORBIDDEN_LIVE_PORT"),
        ({"port": 8796}, "FORBIDDEN_LIVE_PORT"),
        ({"port": 8080}, "INVALID_PAPER_PORT"),
        ({"pa2_breaker_latched": True}, "PA2_BREAKER_LATCHED"),
        ({"pa2_exit_reserve_intact": False}, "PA2_EXIT_RESERVE_BREACHED"),
        ({"daily_dd_pct": Decimal("-1.50")}, "DAILY_DRAWDOWN_FUSE_BREACHED"),
        ({"existing_lock_account": "ALPACA_PA1"}, "CROSS_LANE_SYMBOL_LOCK"),
        ({"existing_lock_account": "ALPACA_PA3"}, "CROSS_LANE_SYMBOL_LOCK"),
        ({"last_price": Decimal("19.99")}, "PRICE_BELOW_LARGE_CAP_MIN"),
        ({"dollar_vol": Decimal("99999999.99")}, "DOLLAR_VOL_BELOW_LARGE_CAP_MIN"),
        ({"spread_bps": Decimal("18.01")}, "SPREAD_BPS_TOO_WIDE"),
        ({"halted": True}, "HALT_OR_TRADING_STATUS_BLOCKED"),
        ({"halt_proximity_flag": True}, "HALT_OR_TRADING_STATUS_BLOCKED"),
        ({"sec_flag": "ATM_424B5_DILUTION"}, "ADVERSE_DILUTION_SEC_FLAG"),
        ({"sec_flag": "EQUITY_OFFERING_424B5"}, "ADVERSE_DILUTION_SEC_FLAG"),
        ({"mtf_aligned_count": 3}, "MTF_ALIGNMENT_INSUFFICIENT"),
        ({"mtf_substantiated_count": 3, "mtf_aligned_count": 3}, "MTF_ALIGNMENT_INSUFFICIENT"),
        ({"closed_bar_finality_attested": False}, "CLOSED_BAR_FINALITY_UNATTESTED"),
        ({"closed_bar_source_refs": ()}, "CLOSED_BAR_FINALITY_UNATTESTED"),
        ({"grand_rank": 26}, "GRAND_RANK_OUT_OF_RANGE"),
        ({"opportunity_quality_score": Decimal("64.99")}, "OPPORTUNITY_QUALITY_BELOW_MIN"),
        ({"tod_rvol": Decimal("1.49")}, "TOD_RVOL_BELOW_MIN"),
        ({"barstate_isconfirmed": False}, "UNCONFIRMED_BAR"),
        ({"rule612_boundary_crossed": True}, "RULE612_BOUNDARY_CROSSED"),
        ({"side": "SHORT", "ssr_active": True}, "SHORT_SSR_OR_NOT_ETB"),
        ({"side": "SHORT", "etb_available": False}, "SHORT_SSR_OR_NOT_ETB"),
        ({"take_profit_price": Decimal("158.50")}, "BRACKET_REQUIRES_RTH"),
        (
            {
                "as_of_utc": _REGULAR_RTH_POWER_HOUR_ET.astimezone(UTC),
                "filed_at_utc": _REGULAR_RTH_POWER_HOUR_ET.astimezone(UTC) - timedelta(seconds=10),
                "bar_ts_utc": _REGULAR_RTH_POWER_HOUR_ET.astimezone(UTC) - timedelta(seconds=12),
                "take_profit_price": Decimal("150.00"),
            },
            "INVALID_TAKE_PROFIT_PRICE",
        ),
        (
            {
                "as_of_utc": _REGULAR_RTH_POWER_HOUR_ET.astimezone(UTC),
                "filed_at_utc": _REGULAR_RTH_POWER_HOUR_ET.astimezone(UTC) - timedelta(seconds=10),
                "bar_ts_utc": _REGULAR_RTH_POWER_HOUR_ET.astimezone(UTC) - timedelta(seconds=12),
                "take_profit_price": Decimal("153.60"),
            },
            "INVALID_TAKE_PROFIT_PRICE",
        ),
        (
            {
                "as_of_utc": _REGULAR_RTH_POWER_HOUR_ET.astimezone(UTC),
                "filed_at_utc": _REGULAR_RTH_POWER_HOUR_ET.astimezone(UTC) - timedelta(seconds=10),
                "bar_ts_utc": _REGULAR_RTH_POWER_HOUR_ET.astimezone(UTC) - timedelta(seconds=12),
                "side": "SHORT",
                "daily_change_pct": Decimal("-11.71"),
                "take_profit_price": Decimal("154.00"),
            },
            "INVALID_TAKE_PROFIT_PRICE",
        ),
        (
            {
                "as_of_utc": _REGULAR_RTH_POWER_HOUR_ET.astimezone(UTC),
                "filed_at_utc": _REGULAR_RTH_POWER_HOUR_ET.astimezone(UTC) - timedelta(seconds=10),
                "bar_ts_utc": _REGULAR_RTH_POWER_HOUR_ET.astimezone(UTC) - timedelta(seconds=12),
                "take_profit_price": Decimal("0"),
            },
            "INVALID_TAKE_PROFIT_PRICE",
        ),
    ],
)
def test_fail_closed_negative_boundaries(
    overrides: dict[str, Any],
    expected_reason: str,
) -> None:
    payload = _ant_snapshot_payload(**overrides)
    verdict = evaluate_closing_incentive_pa2_gate(payload)

    _assert_custody_invariants(verdict)
    assert verdict.admitted is False
    assert verdict.designated_account is None
    assert verdict.designated_lane_id is None
    assert verdict.protection_spec is None
    assert expected_reason in verdict.rejection_reasons


def test_rth_take_profit_boundary_at_entry_limit_rejected() -> None:
    rth_as_of = _REGULAR_RTH_POWER_HOUR_ET.astimezone(UTC)
    oto_verdict = evaluate_closing_incentive_pa2_gate(
        _ant_snapshot_payload(as_of_utc=rth_as_of, session_bucket="RTH")
    )
    assert oto_verdict.admitted is True
    assert oto_verdict.protection_spec is not None
    entry_limit = oto_verdict.protection_spec.entry_limit_price

    for bad_tp in (entry_limit, entry_limit - TICK_DOLLAR):
        rejected = evaluate_closing_incentive_pa2_gate(
            _ant_snapshot_payload(
                as_of_utc=rth_as_of,
                session_bucket="RTH",
                take_profit_price=bad_tp,
            )
        )
        assert rejected.admitted is False
        assert "INVALID_TAKE_PROFIT_PRICE" in rejected.rejection_reasons

    accepted = evaluate_closing_incentive_pa2_gate(
        _ant_snapshot_payload(
            as_of_utc=rth_as_of,
            session_bucket="RTH",
            take_profit_price=entry_limit + TICK_DOLLAR,
        )
    )
    assert accepted.admitted is True
    assert accepted.protection_spec is not None
    assert accepted.protection_spec.alpaca_order_class == "BRACKET"


def test_invalid_raw_dict_and_non_mapping_fail_closed() -> None:
    missing_field_payload = _ant_snapshot_payload()
    del missing_field_payload["last_price"]

    extra_field_payload = _ant_snapshot_payload(unexpected_extra_key="bad")
    nan_payload = _ant_snapshot_payload(last_price=float("nan"))

    bad_inputs: tuple[Any, ...] = (
        missing_field_payload,
        extra_field_payload,
        nan_payload,
        "not-a-dict",
    )
    for bad_input in bad_inputs:
        verdict = evaluate_closing_incentive_pa2_gate(bad_input)
        _assert_custody_invariants(verdict)
        assert verdict.admitted is False
        assert verdict.designated_account is None
        assert verdict.protection_spec is None
        assert verdict.rejection_reasons == ("INVALID_OR_MISSING_INPUT",)


def test_extreme_decimal_1e400_and_pre_epoch_timestamp_fail_closed() -> None:
    pre_epoch = datetime(1969, 12, 31, 20, 0, 0, tzinfo=UTC)
    extreme_cases: tuple[dict[str, Any], ...] = (
        {"vwap_dist_atr": Decimal("1e400")},
        {"last_price": Decimal("1e400")},
        {"natr_pct": Decimal("1e400")},
        {"ret_from_open_pct": Decimal("1e400")},
        {
            "as_of_utc": pre_epoch,
            "filed_at_utc": pre_epoch - timedelta(seconds=10),
            "bar_ts_utc": pre_epoch - timedelta(seconds=12),
        },
    )
    for overrides in extreme_cases:
        verdict = evaluate_closing_incentive_pa2_gate(_ant_snapshot_payload(**overrides))
        _assert_custody_invariants(verdict)
        assert verdict.admitted is False
        assert verdict.designated_account is None
        assert verdict.protection_spec is None
        assert len(verdict.rejection_reasons) >= 1


def test_same_account_lock_and_exempt_sec_flag_remain_admissible() -> None:
    verdict = evaluate_closing_incentive_pa2_gate(
        _ant_snapshot_payload(
            existing_lock_account="ALPACA_PA2",
            sec_flag="WKSI_S3ASR_ROUTINE",
        )
    )
    assert verdict.admitted is True
    assert verdict.designated_account == "ALPACA_PA2"


@pytest.mark.parametrize(
    ("et_hour", "et_minute", "expected_admitted", "expected_window", "expected_trim_guard"),
    [
        (12, 30, True, "RTH_POWER_HOUR_MOC", False),
        (12, 52, True, "RTH_POWER_HOUR_MOC", True),
        (13, 30, True, "AFTER_HOURS_CATALYST", False),
        (17, 5, False, None, False),
    ],
)
def test_early_close_xnys_day_boundaries(
    et_hour: int,
    et_minute: int,
    expected_admitted: bool,
    expected_window: str | None,
    expected_trim_guard: bool,
) -> None:
    as_of_et = datetime(2026, 11, 27, et_hour, et_minute, 0, tzinfo=_NY_TZ)
    verdict = evaluate_closing_incentive_pa2_gate(
        _ant_snapshot_payload(as_of_utc=as_of_et.astimezone(UTC))
    )

    _assert_custody_invariants(verdict)
    assert verdict.admitted is expected_admitted
    assert verdict.closing_window == expected_window
    if expected_admitted:
        assert verdict.protection_spec is not None
        assert verdict.protection_spec.compulsory_trim_1550_guard_active is expected_trim_guard
    else:
        assert verdict.protection_spec is None
        assert "OUTSIDE_CLOSING_INCENTIVE_WINDOW" in verdict.rejection_reasons


@pytest.mark.parametrize(
    ("side", "decision_px", "arrival_px", "fill_px", "filled_qty"),
    [
        ("LONG", Decimal("153.50"), Decimal("153.65"), Decimal("153.60"), 181),
        ("SHORT", Decimal("153.50"), Decimal("153.30"), Decimal("153.40"), 120),
    ],
)
def test_tca_perold_decimal_identity_long_and_short(
    side: Side,
    decision_px: Decimal,
    arrival_px: Decimal,
    fill_px: Decimal,
    filled_qty: int,
) -> None:
    tca = compute_closing_incentive_tca_attribution(
        symbol="ant",
        side=side,
        filled_qty=filled_qty,
        decision_price=decision_px,
        arrival_price=arrival_px,
        fill_price=fill_px,
    )
    assert tca.symbol == "ANT"
    assert tca.account == "ALPACA_PA2"
    assert tca.lane_id == "L2_STRUCTURAL_TREND"
    assert tca.delay_bps + tca.execution_bps == tca.implementation_shortfall_bps


@pytest.mark.parametrize(
    ("side", "filled_qty", "decision_px", "arrival_px", "fill_px"),
    [
        ("LONG", 1, Decimal("20.00"), Decimal("20.00000049"), Decimal("20.00000099")),
        ("SHORT", 3, Decimal("25.00"), Decimal("25.0000004"), Decimal("24.9999996")),
    ],
)
def test_tca_high_precision_matches_paper_farm_compute_tca_record(
    side: Side,
    filled_qty: int,
    decision_px: Decimal,
    arrival_px: Decimal,
    fill_px: Decimal,
) -> None:
    gate_tca = compute_closing_incentive_tca_attribution(
        symbol="ANT",
        side=side,
        filled_qty=filled_qty,
        decision_price=decision_px,
        arrival_price=arrival_px,
        fill_price=fill_px,
    )
    farm_tca = compute_tca_record(
        account="ALPACA_PA2",
        lane_id="L2_STRUCTURAL_TREND",
        broker_order_id="SIM-ANT-1",
        symbol="ANT",
        side=side,
        order_qty=filled_qty,
        filled_qty=filled_qty,
        decision_price=decision_px,
        arrival_price=arrival_px,
        fill_price=fill_px,
    )
    assert gate_tca.delay_bps == farm_tca.delay_bps
    assert gate_tca.execution_bps == farm_tca.execution_bps
    assert gate_tca.implementation_shortfall_bps == farm_tca.implementation_shortfall_bps


def test_alert_after_performance_manifest_roundtrip() -> None:
    candidate = ClosingIncentiveCandidateInput.model_validate(_ant_snapshot_payload())
    verdict = evaluate_closing_incentive_pa2_gate(candidate)
    assert verdict.admitted is True

    event = build_closing_incentive_alert_after_event(
        candidate,
        verdict,
        bar_close_to_scan_ms=180,
        scan_to_publish_ms=45,
        publish_to_intake_ms=22,
        intake_to_submit_ms=35,
        submit_to_fill_ms=140,
    )
    assert event.entry_origin == "CLOSING_MARKET_INCENTIVE_PA2"
    assert event.session_window == "AFTER_HOURS_CATALYST"
    assert event.venue_profile == "ALPACA_PAPER_200"
    assert isinstance(event.packet, AlertTelemetryPacketV3)
    assert event.packet.order_eligible is False

    bar_ts = candidate.bar_ts_utc
    bars = [
        AlertAfterBar(
            symbol="ANT",
            bar_ts_utc=bar_ts + timedelta(minutes=offset),
            close=Decimal("153.60") + Decimal(offset) * Decimal("0.10"),
        )
        for offset in (0, 1, 5, 15, 60)
    ]
    manifest = build_alert_after_performance_manifest(
        events=[event],
        bars=bars,
        mode="prospective_paper",
        generated_at_utc=bar_ts + timedelta(minutes=65),
    )

    assert manifest["schema_version"] == ALERT_AFTER_MANIFEST_SCHEMA
    assert manifest["holdout_outcome_reads"] == 0
    assert manifest["order_eligible"] is False
    assert manifest["live_execution_enabled"] is False
    assert manifest["cohort_summary"]["alerts_total"] == 1
    row = manifest["rows"][0]
    assert row["symbol"] == "ANT"
    assert row["order_eligible"] is False
    assert row["delay_and_venue_attribution"]["entry_origin"] == "CLOSING_MARKET_INCENTIVE_PA2"
    assert row["delay_and_venue_attribution"]["session_window"] == "AFTER_HOURS_CATALYST"


def test_alert_after_event_rejects_zero_explicit_refs() -> None:
    candidate = ClosingIncentiveCandidateInput.model_validate(_ant_snapshot_payload())
    verdict = evaluate_closing_incentive_pa2_gate(candidate)
    assert verdict.admitted is True

    with pytest.raises((ValueError, ValidationError)):
        build_closing_incentive_alert_after_event(
            candidate,
            verdict,
            entry_price_ref=Decimal("0"),
        )

    with pytest.raises((ValueError, ValidationError)):
        build_closing_incentive_alert_after_event(
            candidate,
            verdict,
            rule612_stop_ref=Decimal("0"),
        )


def test_nyse_session_maturity_1_to_20_and_holdout_rejection() -> None:
    one = evaluate_nyse_session_maturity([date(2026, 12, 18)])
    assert one.nyse_sessions_observed == 1
    assert one.maturity_progress == "1/20"
    assert one.optuna_ready is False
    assert "INSUFFICIENT_NYSE_SESSIONS" in one.optuna_refusal_reasons
    assert one.holdout_rows_opened == 0

    twenty_sessions: list[date] = []
    probe = date(2026, 11, 2)
    while len(twenty_sessions) < 20:
        status_probe = evaluate_nyse_session_maturity([probe], min_nyse_sessions=1)
        if status_probe.nyse_sessions_observed == 1:
            twenty_sessions.append(probe)
        probe += timedelta(days=1)

    twenty = evaluate_nyse_session_maturity(twenty_sessions)
    assert twenty.nyse_sessions_observed == 20
    assert twenty.maturity_progress == "20/20"
    assert twenty.optuna_ready is True
    assert twenty.optuna_refusal_reasons == ()
    assert twenty.holdout_rows_opened == 0

    contaminated = evaluate_nyse_session_maturity([*twenty_sessions, "2026-10-08", "2026-12-20"])
    assert contaminated.nyse_sessions_observed == 20
    assert contaminated.optuna_ready is False
    assert "SEALED_HOLDOUT_CONTAMINATION" in contaminated.optuna_refusal_reasons
    assert date(2026, 10, 8) in contaminated.rejected_holdout_dates
    assert date(2026, 12, 20) in contaminated.rejected_non_session_dates
    assert contaminated.holdout_rows_opened == 0


def test_verdict_json_schema_draft202012_validation() -> None:
    schema = get_closing_incentive_verdict_json_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)

    admitted_after_hours = evaluate_closing_incentive_pa2_gate(_ant_snapshot_payload())
    admitted_rth_bracket = evaluate_closing_incentive_pa2_gate(
        _ant_snapshot_payload(
            as_of_utc=_REGULAR_RTH_POWER_HOUR_ET.astimezone(UTC),
            take_profit_price=Decimal("158.50"),
        )
    )
    rejected = evaluate_closing_incentive_pa2_gate(
        _ant_snapshot_payload(confidence_score=Decimal("56.29"))
    )

    for verdict in (admitted_after_hours, admitted_rth_bracket, rejected):
        validator.validate(verdict.model_dump(mode="json"))
