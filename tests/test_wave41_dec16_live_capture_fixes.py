"""Shadow ticket policy and timestamp boundary tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from tier0_sota.tv.dec16_live_capture_adapter import Track2EarlyIgnitionPolicy


def test_track2_policy_rejects_invalid_bounds_under_python_O(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid price/move bounds raise ValueError even under `python -O`."""
    from tier0_sota.tv import dec16_live_capture_adapter as adapter

    policy = Track2EarlyIgnitionPolicy()
    row = dict(last_price=2, daily_change_pct=5, tod_rvol=3, dollar_vol=3000000, spread_bps=1)
    assert adapter._is_track2_early_candidate(row, policy)
    for key in row:
        for bad in (True, False, "bad", "NaN", "1x"):
            assert not adapter._is_track2_early_candidate({**row, key: bad}, policy)

    # Decimal(str(True)) would mask the loss of the explicit bool guard.
    class ForbiddenConversion(Decimal):
        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("bool reached Decimal")

    with monkeypatch.context() as local:
        local.setattr(adapter, "Decimal", ForbiddenConversion)
        assert adapter._finite_decimal(True) is None

    with pytest.raises(ValueError, match="min_price_usd"):
        Track2EarlyIgnitionPolicy(min_price_usd=Decimal("10.00"))
    with pytest.raises(ValueError, match="min_abs_move_pct"):
        Track2EarlyIgnitionPolicy(
            min_abs_move_pct=Decimal("25.0"), max_abs_move_pct_exclusive=Decimal("25.0")
        )


def _make_extended_hours_movers_doc(now_utc: datetime) -> dict[str, Any]:
    bar_close = (now_utc - timedelta(minutes=1)).replace(second=0, microsecond=0).isoformat()
    return {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": now_utc.isoformat(),
        "scan_code_digest": "a" * 64,
        "feed_sources": ["alpaca_sip"],
        "macro_regime": {"regime": 1},
        "entries": [],
        "early_stage_ignition_movers": [
            {
                "symbol": "ABSI",
                "last_price": 7.96,
                "price_tier": "SMALLCAP_EARLY_1_TO_10",
                "daily_change_pct": 11.4,
                "session_move_pct": 11.4,
                "tod_rvol": 19.65,
                "rvol": 19.65,
                "dollar_vol": 8_500_000.0,
                "spread_bps": 100.4,
                "early_ignition_detected": True,
                "bar_close_utc": bar_close,
                "natr_pct": 0.03,
                "shortable": True,
                "easy_to_borrow": True,
                "rank": 1,
            },
            {
                "symbol": "AMIX",
                "last_price": 2.63,
                "price_tier": "SMALLCAP_EARLY_1_TO_10",
                "daily_change_pct": 157.84,
                "session_move_pct": 157.84,
                "tod_rvol": 174.81,
                "rvol": 174.81,
                "dollar_vol": 25_000_000.0,
                "spread_bps": 38.0,
                "early_ignition_detected": True,
                "bar_close_utc": bar_close,
                "natr_pct": 0.05,
                "rank": 2,
            },
            {
                "symbol": "PENNY",
                "last_price": 0.45,
                "price_tier": "SMALLCAP_EARLY_1_TO_10",
                "daily_change_pct": 12.0,
                "session_move_pct": 12.0,
                "tod_rvol": 10.0,
                "rvol": 10.0,
                "dollar_vol": 5_000_000.0,
                "spread_bps": 40.0,
                "early_ignition_detected": True,
                "bar_close_utc": bar_close,
                "natr_pct": 0.04,
                "rank": 3,
            },
            {
                "symbol": "WIDE",
                "last_price": 4.10,
                "price_tier": "SMALLCAP_EARLY_1_TO_10",
                "daily_change_pct": 9.2,
                "session_move_pct": 9.2,
                "tod_rvol": 6.0,
                "rvol": 6.0,
                "dollar_vol": 3_000_000.0,
                "spread_bps": 450.0,
                "early_ignition_detected": True,
                "bar_close_utc": bar_close,
                "natr_pct": 0.03,
                "rank": 4,
            },
        ],
    }


def test_tickets_track2_default_off_preserves_10_dollar_floor() -> None:
    """Default build_half_auto_tickets preserves $10.00 Track-1 floor (zero regressions)."""
    from tier0_sota.tv.tickets import (
        SESSION_EARLY_IGNITION_MIN_PRICE,
        SESSION_EARLY_IGNITION_TRACK2_MIN_PRICE,
        build_half_auto_tickets,
    )

    track1_floor = SESSION_EARLY_IGNITION_MIN_PRICE
    track2_floor = SESSION_EARLY_IGNITION_TRACK2_MIN_PRICE
    assert track1_floor == Decimal("10.00")
    assert track2_floor == Decimal("1.00")

    # Extended-hours PRE_MARKET: 2026-12-16 08:30 EST = 13:30 UTC
    now_pre = datetime(2026, 12, 16, 13, 30, 0, tzinfo=UTC)
    movers = _make_extended_hours_movers_doc(now_pre)
    doc = build_half_auto_tickets(movers, now_utc=now_pre, venue="ALPACA")
    assert doc["tickets"] == []


def test_tickets_track2_opt_in_admits_non_parabolic_smallcap_shadow_fail_closed() -> None:
    """Opt-in allow_track2_smallcap_shadow admits ABSI ($7.96) fail-closed & blocks chases."""
    from tier0_sota.tv.tickets import build_half_auto_tickets

    now_pre = datetime(2026, 12, 16, 13, 30, 0, tzinfo=UTC)
    movers = _make_extended_hours_movers_doc(now_pre)
    doc = build_half_auto_tickets(
        movers,
        now_utc=now_pre,
        venue="ALPACA",
        allow_track2_smallcap_shadow=True,
    )
    tickets = doc["tickets"]
    assert len(tickets) == 1
    t = tickets[0]
    assert t["symbol"] == "ABSI"
    assert t["action_gate"] == "SESSION_EARLY_IGNITION_TRACK2_SHADOW"
    assert t["preset_tier"] == "SESSION_EARLY_IGNITION_PRESET"
    assert t["extreme_mover_eligible"] is False
    assert t["paper_only"] is True
    assert t["order_eligible"] is False
    assert t["semi_auto_confirmed"] is False
    assert t["track2_smallcap_shadow"] is True
    assert t["tv_alert_preset"]["semi_auto_confirmed"] is False
    assert t["tv_alert_preset"]["qty"] == 1
    assert t["order_preset_id"].startswith("EARLY_IGNITION_T2:PRE_MARKET:")
    for key, outside in (
        ("tod_rvol", "1.9999999"),
        ("dollar_vol", "1999999.999"),
        ("spread_bps", "350.00001"),
        ("daily_change_pct", "-2.99999999"),
        ("tod_rvol", "1.999999999999999999999"),
    ):
        original = movers["early_stage_ignition_movers"][0]
        row: dict[str, Any] = dict(
            original, tod_rvol=2, dollar_vol=2000000, spread_bps=350, daily_change_pct=3
        )
        sample = dict(movers, early_stage_ignition_movers=[row])
        assert build_half_auto_tickets(
            sample, now_utc=now_pre, venue="ALPACA", allow_track2_smallcap_shadow=True
        )["tickets"]
        row[key] = outside
        assert not build_half_auto_tickets(
            sample, now_utc=now_pre, venue="ALPACA", allow_track2_smallcap_shadow=True
        )["tickets"], key


def test_tickets_track2_opt_in_rejects_sealed_holdout_et_boundary() -> None:
    """Opt-in Track-2 shadow path rejects 2026-10-16T00:05:00Z (= 2026-10-15 20:05 EDT)."""
    from tier0_sota.tv.tickets import build_half_auto_tickets

    holdout_et = datetime(2026, 10, 16, 0, 5, 0, tzinfo=UTC)
    movers = _make_extended_hours_movers_doc(holdout_et)
    with pytest.raises(ValueError, match="Sealed holdout violation"):
        build_half_auto_tickets(
            movers,
            now_utc=holdout_et,
            venue="ALPACA",
            allow_track2_smallcap_shadow=True,
        )


def test_tickets_track2_opt_in_blocks_holdout_manifest_bar_and_naive_timestamps() -> None:
    """R2 regression (Probes A1, A2, naive now_utc/generated_at_utc, bar_open & quote ts)."""
    from tier0_sota.tv.tickets import build_half_auto_tickets

    # Probe A1a: now_utc 1m outside holdout (00:01 EDT), generated_at_utc & bar inside holdout
    now_a1 = datetime(2026, 10, 16, 4, 1, 0, tzinfo=UTC)
    movers_a1 = _make_extended_hours_movers_doc(now_a1)
    movers_a1["generated_at_utc"] = "2026-10-16T03:59:30+00:00"
    movers_a1["early_stage_ignition_movers"][0]["bar_close_utc"] = "2026-10-16T03:59:00+00:00"
    with pytest.raises(ValueError, match="Sealed holdout violation on generated_at_utc"):
        build_half_auto_tickets(
            movers_a1, now_utc=now_a1, venue="ALPACA", allow_track2_smallcap_shadow=True
        )

    # Probe A1b: generated_at_utc outside holdout, bar_close_utc inside holdout (23:59 EDT)
    movers_a1b = _make_extended_hours_movers_doc(now_a1)
    movers_a1b["generated_at_utc"] = "2026-10-16T04:00:30+00:00"
    movers_a1b["early_stage_ignition_movers"][0]["bar_close_utc"] = "2026-10-16T03:59:00+00:00"
    with pytest.raises(ValueError, match="Sealed holdout violation on bar_close_utc"):
        build_half_auto_tickets(
            movers_a1b, now_utc=now_a1, venue="ALPACA", allow_track2_smallcap_shadow=True
        )

    # Probe A1c: bar_close_utc at 04:00 UTC (00:00 EDT) straddles 03:59 UTC (23:59 EDT) bar_open
    movers_a1c = _make_extended_hours_movers_doc(now_a1)
    movers_a1c["generated_at_utc"] = "2026-10-16T04:00:30+00:00"
    movers_a1c["early_stage_ignition_movers"][0]["bar_close_utc"] = "2026-10-16T04:00:00+00:00"
    with pytest.raises(ValueError, match="Sealed holdout violation on bar_open_utc"):
        build_half_auto_tickets(
            movers_a1c, now_utc=now_a1, venue="ALPACA", allow_track2_smallcap_shadow=True
        )

    # Probe A1d: optional entry quote timestamp inside holdout
    now_safe = datetime(2026, 10, 16, 4, 2, 0, tzinfo=UTC)
    movers_a1d = _make_extended_hours_movers_doc(now_safe)
    movers_a1d["early_stage_ignition_movers"][0]["bar_close_utc"] = "2026-10-16T04:01:00+00:00"
    movers_a1d["early_stage_ignition_movers"][0]["latest_quote_timestamp_utc"] = (
        "2026-10-16T03:59:59+00:00"
    )
    with pytest.raises(ValueError, match="Sealed holdout violation on latest_quote_timestamp_utc"):
        build_half_auto_tickets(
            movers_a1d, now_utc=now_safe, venue="ALPACA", allow_track2_smallcap_shadow=True
        )

    # Probe A2: now_utc 30s before UTC holdout, generated_at_utc 15s inside UTC holdout
    now_a2 = datetime(2026, 10, 1, 23, 59, 30, tzinfo=UTC)
    movers_a2 = _make_extended_hours_movers_doc(now_a2)
    movers_a2["generated_at_utc"] = "2026-10-02T00:00:15+00:00"
    with pytest.raises(ValueError, match="Sealed holdout violation on generated_at_utc"):
        build_half_auto_tickets(
            movers_a2, now_utc=now_a2, venue="ALPACA", allow_track2_smallcap_shadow=True
        )

    # Naive now_utc and naive generated_at_utc must both fail closed
    naive_now = datetime(2026, 12, 16, 13, 30, 0)
    movers_ok = _make_extended_hours_movers_doc(datetime(2026, 12, 16, 13, 30, 0, tzinfo=UTC))
    with pytest.raises(ValueError, match="now_utc must be timezone-aware UTC"):
        build_half_auto_tickets(
            movers_ok, now_utc=naive_now, venue="ALPACA", allow_track2_smallcap_shadow=True
        )

    movers_naive_gen = _make_extended_hours_movers_doc(
        datetime(2026, 12, 16, 13, 30, 0, tzinfo=UTC)
    )
    movers_naive_gen["generated_at_utc"] = "2026-12-16T13:30:00"
    with pytest.raises(ValueError, match="generated_at_utc must be timezone-aware UTC"):
        build_half_auto_tickets(
            movers_naive_gen,
            now_utc=datetime(2026, 12, 16, 13, 30, 0, tzinfo=UTC),
            venue="ALPACA",
            allow_track2_smallcap_shadow=True,
        )


def test_tickets_track2_opt_in_blocks_track1_bleed_in_from_early_stage_pool() -> None:
    """R2 regression (Probe B): >= $10 rows in early_stage_ignition_movers never bleed in."""
    from tier0_sota.tv.tickets import build_half_auto_tickets

    now_pre = datetime(2026, 12, 16, 13, 30, 0, tzinfo=UTC)
    bar_close = (now_pre - timedelta(minutes=1)).replace(second=0, microsecond=0).isoformat()
    movers = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": now_pre.isoformat(),
        "scan_code_digest": "b" * 64,
        "feed_sources": ["alpaca_sip"],
        "macro_regime": {"regime": 1},
        "entries": [],
        "early_stage_ignition_movers": [
            {
                "symbol": "BIGT1",
                "last_price": 25.00,
                "price_tier": "INSTITUTIONAL_GE10",
                "daily_change_pct": 8.5,
                "session_move_pct": 8.5,
                "tod_rvol": 6.0,
                "rvol": 6.0,
                "dollar_vol": 50_000_000.0,
                "spread_bps": 12.0,
                "early_ignition_detected": True,
                "bar_close_utc": bar_close,
                "natr_pct": 0.02,
                "shortable": True,
                "easy_to_borrow": True,
                "rank": 1,
            },
        ],
    }
    doc_off = build_half_auto_tickets(movers, now_utc=now_pre, venue="ALPACA")
    doc_on = build_half_auto_tickets(
        movers, now_utc=now_pre, venue="ALPACA", allow_track2_smallcap_shadow=True
    )
    assert doc_off["tickets"] == []
    assert doc_on["tickets"] == []


def test_tickets_track2_subcent_9_99996_boundary_never_rounds_into_track1() -> None:
    """R2 regression (Probe C): $9.99996 stays strictly < $10.00 across both flags."""
    from tier0_sota.tv.tickets import build_half_auto_tickets

    now_pre = datetime(2026, 12, 16, 13, 30, 0, tzinfo=UTC)
    bar_close = (now_pre - timedelta(minutes=1)).replace(second=0, microsecond=0).isoformat()
    chase999 = {
        "symbol": "CHASE999",
        "last_price": 9.99996,
        "price_tier": "SMALLCAP_EARLY_1_TO_10",
        "daily_change_pct": 157.84,
        "session_move_pct": 157.84,
        "tod_rvol": 174.81,
        "rvol": 174.81,
        "dollar_vol": 25_000_000.0,
        "spread_bps": 450.0,
        "early_ignition_detected": True,
        "bar_close_utc": bar_close,
        "natr_pct": 0.05,
        "rank": 1,
    }
    chase999_tight = {**chase999, "symbol": "CHASE999T", "spread_bps": 40.0}
    early999 = {
        "symbol": "EARLY999",
        "last_price": 9.99996,
        "price_tier": "SMALLCAP_EARLY_1_TO_10",
        "daily_change_pct": 11.0,
        "session_move_pct": 11.0,
        "tod_rvol": 8.0,
        "rvol": 8.0,
        "dollar_vol": 8_000_000.0,
        "spread_bps": 60.0,
        "early_ignition_detected": True,
        "bar_close_utc": bar_close,
        "natr_pct": 0.03,
        "rank": 2,
    }
    movers_chase = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": now_pre.isoformat(),
        "scan_code_digest": "c" * 64,
        "feed_sources": ["alpaca_sip"],
        "macro_regime": {"regime": 1},
        "entries": [chase999, chase999_tight],
        "early_stage_ignition_movers": [chase999, chase999_tight],
    }
    assert build_half_auto_tickets(movers_chase, now_utc=now_pre, venue="ALPACA")["tickets"] == []
    assert (
        build_half_auto_tickets(
            movers_chase, now_utc=now_pre, venue="ALPACA", allow_track2_smallcap_shadow=True
        )["tickets"]
        == []
    )

    movers_early = {**movers_chase, "entries": [], "early_stage_ignition_movers": [early999]}
    assert build_half_auto_tickets(movers_early, now_utc=now_pre, venue="ALPACA")["tickets"] == []
    doc_t2 = build_half_auto_tickets(
        movers_early, now_utc=now_pre, venue="ALPACA", allow_track2_smallcap_shadow=True
    )
    assert len(doc_t2["tickets"]) == 1
    row = doc_t2["tickets"][0]
    assert row["symbol"] == "EARLY999"
    assert row["action_gate"] == "SESSION_EARLY_IGNITION_TRACK2_SHADOW"
    assert row["track2_smallcap_shadow"] is True
    assert row["paper_only"] is True
    assert row["order_eligible"] is False
    assert row["semi_auto_confirmed"] is False
    assert row["order_preset_id"].startswith("EARLY_IGNITION_T2:PRE_MARKET:")
