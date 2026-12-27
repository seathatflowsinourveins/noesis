"""Deterministic Hypothesis CI & unit parity tests for IBKR XNYS calendar and Rule 612 SSR."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import exchange_calendars as ec
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from tests.test_ibkr_paper_native_submitter import _du_test_account, _StubIbkrTransport

from tier0_sota import engine
from tier0_sota.live.ibkr_submitter import (
    _classify_active_ibkr_session_at_et,
    classify_ibkr_session_et,
    resolve_ibkr_session_order_contract,
)
from tier0_sota.live.paper_farm import IbkrPaperAdapter, evaluate_pretrade_ssr_short_entry

NY_TZ = ZoneInfo("America/New_York")

# Deterministic Hypothesis CI settings (Review 07 verified safe-to-land settings;
# applied per-test so importing this module never mutates global Hypothesis state).
_CI_HYPOTHESIS_SETTINGS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=100,
    suppress_health_check=[HealthCheck.too_slow],
)

_REAL_SESSION_DAY = engine._session_day
_REAL_NYSE_ROWS = engine._nyse_extended_hours_rows


def _et_to_utc(year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=NY_TZ).astimezone(UTC)


@pytest.fixture
def fresh_calendar_caches() -> Iterator[None]:
    """Reset engine session/NYSE calendar caches around fault-injection tests."""

    def _clear() -> None:
        _REAL_SESSION_DAY.cache_clear()
        _REAL_NYSE_ROWS.cache_clear()

    _clear()
    yield
    _clear()


def _arm_filled_short_adapter(
    work_dir: Path,
    *,
    client_id: int,
    account_suffix: str,
    entry_utc: datetime,
    cid: str,
) -> tuple[IbkrPaperAdapter, _StubIbkrTransport, dict[str, object]]:
    """Build an isolated IBKR paper adapter with a filled EARLY short and armed synthetic stop."""
    work_dir.mkdir(parents=True, exist_ok=True)
    adapter = IbkrPaperAdapter(work_dir, port=4002, client_id=client_id)
    transport = _StubIbkrTransport()
    adapter.attach_native_submitter(
        account_id=_du_test_account(account_suffix), transport=transport
    )
    assert adapter.submitter is not None
    adapter.write_status(
        gateway_ready=True, equity=200_000.0, tcp_reachable=True, now_utc=entry_utc
    )
    adapter.submitter.early_permission_verified = True
    adapter.submitter.synthetic_supervisor_armed = True
    assert adapter.submitter.heartbeat_synthetic_supervisor(now_utc=entry_utc) is not None

    entry = adapter.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=Decimal("140.00"),
        session="EARLY",
        now_utc=entry_utc,
        client_order_id=cid,
    )
    assert entry["admitted"] is True
    assert entry["session"] == "EARLY"
    assert entry["venue"] == "EARLY"
    assert entry["omit_outside_rth"] is True

    transport.executions.append(
        {
            "exec_id": f"EXEC-{cid}",
            "client_order_id": cid,
            "venue_order_id": entry["broker_order_id"],
            "symbol": "NVDA",
            "side": "SHORT",
            "filled_qty": entry["qty"],
            "fill_price": 140.0,
            "session": "EARLY",
            "exec_time_utc": entry_utc.isoformat(),
        }
    )
    transport.positions.append({"symbol": "NVDA", "qty": -entry["qty"]})
    adapter.reconcile_broker_state(now_utc=entry_utc)
    assert adapter.submitter.enforceable_managed_covered_shares == entry["qty"]
    assert adapter.submitter.unprotected_shares_count == 0
    return adapter, transport, entry


@pytest.mark.parametrize(
    ("et_tuple", "expected"),
    [
        # Regular trading week (Mon Dec 7, 2026)
        ((2026, 12, 7, 2, 0), "OVERNIGHT"),
        ((2026, 12, 7, 3, 49), "OVERNIGHT"),
        ((2026, 12, 7, 3, 50), "CLOSED"),
        ((2026, 12, 7, 3, 59), "CLOSED"),
        ((2026, 12, 7, 4, 0), "PRE_MARKET"),
        ((2026, 12, 7, 9, 29), "PRE_MARKET"),
        ((2026, 12, 7, 9, 30), "RTH"),
        ((2026, 12, 7, 15, 59), "RTH"),
        ((2026, 12, 7, 16, 0), "AFTER_HOURS"),
        ((2026, 12, 7, 19, 59), "AFTER_HOURS"),
        ((2026, 12, 7, 20, 0), "EARLY"),
        ((2026, 12, 7, 20, 59), "EARLY"),
        ((2026, 12, 7, 21, 0), "OVERNIGHT"),
        # Sunday evening before regular Monday (Sun Dec 6, 2026)
        ((2026, 12, 6, 17, 59), "CLOSED"),
        ((2026, 12, 6, 18, 0), "EARLY"),
        ((2026, 12, 6, 20, 59), "EARLY"),
        ((2026, 12, 6, 21, 0), "OVERNIGHT"),
        # Sunday evening before Monday US holiday (Sun Jan 18 before MLK Day Mon Jan 19, 2026)
        ((2026, 1, 18, 18, 30), "CLOSED"),
        ((2026, 1, 18, 20, 30), "CLOSED"),
        ((2026, 1, 18, 21, 30), "CLOSED"),
        # MLK Day 2026 & 2027 (IBKR FAQ 377201257: EARLY opens 18:00 ET when Tue is open)
        ((2026, 1, 19, 1, 30), "CLOSED"),
        ((2026, 1, 19, 10, 30), "CLOSED"),
        ((2026, 1, 19, 17, 59), "CLOSED"),
        ((2026, 1, 19, 18, 0), "EARLY"),
        ((2026, 1, 19, 18, 30), "EARLY"),
        ((2026, 1, 19, 19, 59), "EARLY"),
        ((2026, 1, 19, 20, 30), "EARLY"),
        ((2026, 1, 19, 21, 30), "OVERNIGHT"),
        ((2027, 1, 18, 17, 59), "CLOSED"),
        ((2027, 1, 18, 18, 30), "EARLY"),
        ((2027, 1, 18, 21, 0), "OVERNIGHT"),
        # Thanksgiving Eve (Wed Nov 25, 2026): evening closed because Thu Nov 26 is Thanksgiving
        ((2026, 11, 25, 19, 59), "AFTER_HOURS"),
        ((2026, 11, 25, 20, 0), "CLOSED"),
        ((2026, 11, 25, 21, 30), "CLOSED"),
        # Thanksgiving Day (Thu Nov 26, 2026): FAQ 377201257 EARLY opens 18:00 ET for Black Friday
        ((2026, 11, 26, 1, 0), "CLOSED"),
        ((2026, 11, 26, 12, 0), "CLOSED"),
        ((2026, 11, 26, 17, 59), "CLOSED"),
        ((2026, 11, 26, 18, 0), "EARLY"),
        ((2026, 11, 26, 19, 59), "EARLY"),
        ((2026, 11, 26, 20, 30), "EARLY"),
        ((2026, 11, 26, 21, 30), "OVERNIGHT"),
        # Black Friday early close (Fri Nov 27, 2026): RTH ends 13:00 ET, AH ends 17:00 ET
        ((2026, 11, 27, 2, 0), "OVERNIGHT"),
        ((2026, 11, 27, 3, 55), "CLOSED"),
        ((2026, 11, 27, 12, 59), "RTH"),
        ((2026, 11, 27, 13, 0), "AFTER_HOURS"),
        ((2026, 11, 27, 16, 59), "AFTER_HOURS"),
        ((2026, 11, 27, 17, 0), "CLOSED"),
        ((2026, 11, 27, 20, 30), "CLOSED"),
        # Christmas Eve early close (Thu Dec 24, 2026): RTH 13:00, AH 17:00, evening CLOSED (Dec 25)
        ((2026, 12, 24, 12, 59), "RTH"),
        ((2026, 12, 24, 13, 0), "AFTER_HOURS"),
        ((2026, 12, 24, 16, 59), "AFTER_HOURS"),
        ((2026, 12, 24, 17, 0), "CLOSED"),
        ((2026, 12, 24, 20, 30), "CLOSED"),
        ((2026, 12, 24, 21, 30), "CLOSED"),
        # Christmas Day full holiday (Fri Dec 25, 2026): next day Sat -> closed all 24h incl. 18:00
        ((2026, 12, 25, 1, 0), "CLOSED"),
        ((2026, 12, 25, 10, 30), "CLOSED"),
        ((2026, 12, 25, 15, 0), "CLOSED"),
        ((2026, 12, 25, 18, 30), "CLOSED"),
        ((2026, 12, 25, 20, 30), "CLOSED"),
        ((2026, 12, 25, 22, 0), "CLOSED"),
    ],
    ids=[
        "regular-mon-0200-overnight",
        "regular-mon-0349-overnight",
        "regular-mon-0350-pause-closed",
        "regular-mon-0359-pause-closed",
        "regular-mon-0400-premarket",
        "regular-mon-0929-premarket",
        "regular-mon-0930-rth",
        "regular-mon-1559-rth",
        "regular-mon-1600-afterhours",
        "regular-mon-1959-afterhours",
        "regular-mon-2000-early",
        "regular-mon-2059-early",
        "regular-mon-2100-overnight",
        "regular-sun-1759-closed",
        "regular-sun-1800-early",
        "regular-sun-2059-early",
        "regular-sun-2100-overnight",
        "holiday-eve-sun-1830-closed-before-mlk",
        "holiday-eve-sun-2030-closed-before-mlk",
        "holiday-eve-sun-2130-closed-before-mlk",
        "mlk-2026-0130-closed",
        "mlk-2026-1030-closed",
        "mlk-2026-1759-closed",
        "mlk-2026-1800-early-faq377201257",
        "mlk-2026-1830-early-faq377201257",
        "mlk-2026-1959-early-faq377201257",
        "mlk-2026-2030-early-for-tue",
        "mlk-2026-2130-overnight-for-tue",
        "mlk-2027-1759-closed",
        "mlk-2027-1830-early-faq377201257",
        "mlk-2027-2100-overnight-for-tue",
        "thanksgiving-eve-1959-afterhours",
        "thanksgiving-eve-2000-closed",
        "thanksgiving-eve-2130-closed",
        "thanksgiving-0100-closed",
        "thanksgiving-1200-closed",
        "thanksgiving-1759-closed",
        "thanksgiving-1800-early-faq377201257",
        "thanksgiving-1959-early-faq377201257",
        "thanksgiving-2030-early-for-black-friday",
        "thanksgiving-2130-overnight-for-black-friday",
        "black-friday-0200-overnight",
        "black-friday-0355-pause-closed",
        "black-friday-1259-rth",
        "black-friday-1300-afterhours",
        "black-friday-1659-afterhours",
        "black-friday-1700-closed",
        "black-friday-2030-closed",
        "xmas-eve-1259-rth",
        "xmas-eve-1300-afterhours",
        "xmas-eve-1659-afterhours",
        "xmas-eve-1700-closed",
        "xmas-eve-2030-closed-before-xmas",
        "xmas-eve-2130-closed-before-xmas",
        "xmas-day-0100-closed",
        "xmas-day-1030-closed",
        "xmas-day-1500-closed",
        "xmas-day-1830-closed",
        "xmas-day-2030-closed",
        "xmas-day-2200-closed",
    ],
)
def test_ibkr_session_holidays_and_early_closes_gated_by_xnys(
    et_tuple: tuple[int, int, int, int, int],
    expected: str,
) -> None:
    utc_dt = _et_to_utc(*et_tuple)
    actual = _classify_active_ibkr_session_at_et(utc_dt)
    assert actual == expected
    if expected == "CLOSED":
        contract = resolve_ibkr_session_order_contract("OVERNIGHT", now_utc=utc_dt)
        assert contract.ibkr_session == "CLOSED"
        assert contract.admitted is False
    elif expected == "EARLY":
        contract = resolve_ibkr_session_order_contract("EARLY", now_utc=utc_dt)
        assert contract.admitted is True
        assert contract.venue == "EARLY"
        assert contract.omit_outside_rth is True
        assert not any("outsideRth" in tag for tag in contract.format_nautilus_tags())
    elif expected == "OVERNIGHT":
        contract = resolve_ibkr_session_order_contract("OVERNIGHT", now_utc=utc_dt)
        assert contract.admitted is True
        assert contract.venue == "SMART"
        assert contract.outside_rth is True
        assert contract.omit_outside_rth is False
        assert contract.include_overnight is False


@_CI_HYPOTHESIS_SETTINGS
@given(
    day_offset=st.integers(min_value=0, max_value=364),
    minute_of_day=st.integers(min_value=0, max_value=1439),
)
@example(day_offset=357, minute_of_day=13 * 60)  # Dec 24, 2026 13:00 ET early close
@example(day_offset=358, minute_of_day=10 * 60)  # Dec 25, 2026 10:00 ET Christmas holiday
@example(day_offset=329, minute_of_day=18 * 60)  # Nov 26, 2026 18:00 ET Thanksgiving EARLY open
@example(day_offset=330, minute_of_day=17 * 60)  # Nov 27, 2026 17:00 ET Black Friday AH close
@example(day_offset=17, minute_of_day=20 * 60 + 30)  # Sun Jan 18, 2026 20:30 ET before MLK Day
@example(day_offset=18, minute_of_day=18 * 60 + 30)  # Mon Jan 19, 2026 18:30 ET MLK EARLY open
@example(day_offset=340, minute_of_day=3 * 60 + 55)  # Mon Dec 7, 2026 03:55 ET closed pause
def test_ibkr_session_hypothesis_ci_calendar_and_pause_invariants(
    day_offset: int,
    minute_of_day: int,
) -> None:
    """Deterministic Hypothesis CI invariant check against XNYS + FAQ 377201257 across 2026."""
    ny_day = date(2026, 1, 1) + timedelta(days=day_offset)
    et_dt = datetime(
        ny_day.year, ny_day.month, ny_day.day, minute_of_day // 60, minute_of_day % 60, tzinfo=NY_TZ
    )
    utc_dt = et_dt.astimezone(UTC)
    label = _classify_active_ibkr_session_at_et(utc_dt)

    xnys = ec.get_calendar("XNYS")
    today_is_session = xnys.is_session(ny_day.isoformat())
    next_is_session = xnys.is_session((ny_day + timedelta(days=1)).isoformat())
    bounds = engine.us_equity_session_bounds_et(ny_day)

    # 1. Daily 03:50-04:00 ET transition pause is ALWAYS CLOSED.
    if 3 * 60 + 50 <= minute_of_day < 4 * 60:
        assert label == "CLOSED"
        return

    # 2. Post-midnight 00:00-03:50 ET is OVERNIGHT iff today is an XNYS session.
    if minute_of_day < 3 * 60 + 50:
        assert label == ("OVERNIGHT" if today_is_session else "CLOSED")
        return

    # 3. Evening EARLY/OVERNIGHT opens ONLY if tomorrow is an XNYS session (no holiday jump):
    #    Sunday & Mon-Thu US holidays open EARLY at 18:00 ET (FAQ 377201257); open Mon-Thu at 20:00.
    is_sun_ev = ny_day.weekday() == 6 and minute_of_day >= 18 * 60
    is_hol_ev = (
        ny_day.weekday() in (0, 1, 2, 3) and not today_is_session and minute_of_day >= 18 * 60
    )
    is_open_wk_ev = (
        ny_day.weekday() in (0, 1, 2, 3) and today_is_session and minute_of_day >= 20 * 60
    )
    if is_sun_ev or is_hol_ev or is_open_wk_ev:
        if not next_is_session:
            assert label == "CLOSED"
        else:
            assert label == ("EARLY" if minute_of_day < 21 * 60 else "OVERNIGHT")
        return

    # 4. Full holidays and weekends are ALWAYS CLOSED outside verified evening openers.
    if not today_is_session:
        assert label == "CLOSED"
        return

    # 5. Active trading days match exact upstream XNYS/NYSE regular & early-close bounds.
    assert bounds is not None
    rth_close_min = bounds.regular_close.hour * 60 + bounds.regular_close.minute
    post_close_min = bounds.post_close.hour * 60 + bounds.post_close.minute
    if 4 * 60 <= minute_of_day < 9 * 60 + 30:
        assert label == "PRE_MARKET"
    elif 9 * 60 + 30 <= minute_of_day < rth_close_min:
        assert label == "RTH"
    elif rth_close_min <= minute_of_day < post_close_min:
        assert label == "AFTER_HOURS"
    else:
        assert label == "CLOSED"

    # 6. classify_ibkr_session_et matches active session when queried with active label.
    assert classify_ibkr_session_et(label, now_utc=utc_dt) == label


def test_ibkr_calendar_fallback_out_of_range_and_exception_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fresh_calendar_caches: None,
) -> None:
    """P1-3: Calendar fallback, OSError, out-of-range dates & exceptions fail closed everywhere."""
    # 1. Mocked _nyse_extended_hours_rows raising OSError on Dec 24, 2026 17:30 ET must NOT
    #    fall back to AFTER_HOURS (20:00 ET) — it MUST fail closed to CLOSED and clear coverage.
    dec24_1730_utc = _et_to_utc(2026, 12, 24, 17, 30)
    entry_utc = _et_to_utc(2026, 12, 23, 20, 30)  # Wed Dec 23 20:30 ET -> EARLY for Dec 24
    adapter_oserr, _t1, entry1 = _arm_filled_short_adapter(
        tmp_path / "oserr_fallback",
        client_id=211,
        account_suffix="7711223",
        entry_utc=entry_utc,
        cid="cid-cal-oserr-entry",
    )
    assert adapter_oserr.submitter is not None

    def _raise_oserror() -> None:
        raise OSError("simulated nyse schedule unavailable")

    monkeypatch.setattr(engine, "_nyse_extended_hours_rows", _raise_oserror)
    _REAL_SESSION_DAY.cache_clear()
    assert engine.session_calendar_consistency(date(2026, 12, 24))["source"] == "fallback"
    assert _classify_active_ibkr_session_at_et(dec24_1730_utc) == "CLOSED"
    assert (
        resolve_ibkr_session_order_contract("AFTER_HOURS", now_utc=dec24_1730_utc).admitted is False
    )

    breach_px1 = Decimal(str(entry1["stop_price"])) + Decimal("0.50")
    oserr_exit = adapter_oserr.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=breach_px1,
        session=None,
        now_utc=dec24_1730_utc,
        client_order_id="cid-cal-oserr-exit",
    )
    assert oserr_exit["admitted"] is False
    assert oserr_exit["triggered"] is True
    assert oserr_exit["synthetic_exit_route_verified"] is False
    assert adapter_oserr.submitter._is_synthetic_exit_route_verified_locked(dec24_1730_utc) is False
    assert adapter_oserr.submitter.enforceable_managed_covered_shares == 0
    assert adapter_oserr.submitter.unprotected_shares_count == entry1["qty"]

    # 2. Restore real upstream calendar; dynamically derive an out-of-range weekday past XNYS's
    #    rolling last_session (never hardcoding a calendar date that rolls past UTC midnight).
    monkeypatch.undo()
    _REAL_SESSION_DAY.cache_clear()
    _REAL_NYSE_ROWS.cache_clear()
    out_of_range_day = ec.get_calendar("XNYS").last_session.date() + timedelta(days=1)
    oor_weekday = out_of_range_day
    while oor_weekday.weekday() >= 5:
        oor_weekday += timedelta(days=1)
    oor_report = engine.session_calendar_consistency(oor_weekday)
    assert oor_report["reason"] == "exchange_calendars_out_of_range"
    assert oor_report["source"] == "fallback"
    for hh, mm in ((2, 0), (10, 30), (17, 30), (21, 30)):
        oor_utc = _et_to_utc(oor_weekday.year, oor_weekday.month, oor_weekday.day, hh, mm)
        assert _classify_active_ibkr_session_at_et(oor_utc) == "CLOSED"
        assert resolve_ibkr_session_order_contract("RTH", now_utc=oor_utc).admitted is False

    oor_utc_exit = _et_to_utc(oor_weekday.year, oor_weekday.month, oor_weekday.day, 10, 30)
    adapter_oor, _t2, entry2 = _arm_filled_short_adapter(
        tmp_path / "oor_fallback",
        client_id=212,
        account_suffix="7711224",
        entry_utc=_et_to_utc(2026, 12, 7, 20, 30),
        cid="cid-cal-oor-entry",
    )
    assert adapter_oor.submitter is not None
    oor_exit = adapter_oor.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=Decimal(str(entry2["stop_price"])) + Decimal("0.50"),
        session=None,
        now_utc=oor_utc_exit,
        client_order_id="cid-cal-oor-exit",
    )
    assert oor_exit["admitted"] is False
    assert oor_exit["triggered"] is True
    assert oor_exit["synthetic_exit_route_verified"] is False
    assert adapter_oor.submitter._is_synthetic_exit_route_verified_locked(oor_utc_exit) is False
    assert adapter_oor.submitter.enforceable_managed_covered_shares == 0
    assert adapter_oor.submitter.unprotected_shares_count == entry2["qty"]

    # 3. Direct calendar exception inside session_calendar_consistency fails closed cleanly.
    adapter_exc, _t3, entry3 = _arm_filled_short_adapter(
        tmp_path / "calendar_exc",
        client_id=213,
        account_suffix="7711225",
        entry_utc=_et_to_utc(2026, 12, 7, 20, 30),
        cid="cid-cal-exc-entry",
    )
    assert adapter_exc.submitter is not None
    later_ovn_utc = _et_to_utc(2026, 12, 7, 21, 15)

    def _boom(_day: date) -> dict[str, object]:
        raise RuntimeError("simulated calendar fault")

    monkeypatch.setattr(engine, "session_calendar_consistency", _boom)
    assert _classify_active_ibkr_session_at_et(later_ovn_utc) == "CLOSED"
    exc_exit = adapter_exc.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=Decimal(str(entry3["stop_price"])) + Decimal("0.50"),
        session=None,
        now_utc=later_ovn_utc,
        client_order_id="cid-cal-exc-exit",
    )
    assert exc_exit["admitted"] is False
    assert exc_exit["triggered"] is True
    assert exc_exit["synthetic_exit_route_verified"] is False
    assert adapter_exc.submitter._is_synthetic_exit_route_verified_locked(later_ovn_utc) is False
    assert adapter_exc.submitter.enforceable_managed_covered_shares == 0
    assert adapter_exc.submitter.unprotected_shares_count == entry3["qty"]


@pytest.mark.parametrize(
    ("case_id", "et_tuple", "fail_call_index"),
    [
        ("nov26-1830-early-call1-fault", (2026, 11, 26, 18, 30), 1),
        ("nov26-1830-early-call2-fault", (2026, 11, 26, 18, 30), 2),
        ("nov26-2115-overnight-call1-fault", (2026, 11, 26, 21, 15), 1),
        ("nov26-2115-overnight-call2-fault", (2026, 11, 26, 21, 15), 2),
    ],
    ids=[
        "nov26-1830-early-call1-fault",
        "nov26-1830-early-call2-fault",
        "nov26-2115-overnight-call1-fault",
        "nov26-2115-overnight-call2-fault",
    ],
)
def test_ibkr_transient_calendar_failure_preserves_fail_closed_without_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fresh_calendar_caches: None,
    case_id: str,
    et_tuple: tuple[int, int, int, int, int],
    fail_call_index: int,
) -> None:
    """P1-1: Single transient calendar RuntimeError never retries or overrides CLOSED with EARLY."""
    entry_utc = _et_to_utc(2026, 11, 26, 18, 5)
    target_utc = _et_to_utc(*et_tuple)
    adapter, _transport, entry = _arm_filled_short_adapter(
        tmp_path / case_id,
        client_id=220 + fail_call_index,
        account_suffix="7711330",
        entry_utc=entry_utc,
        cid=f"cid-{case_id}-entry",
    )
    assert adapter.submitter is not None

    real_consistency = engine.session_calendar_consistency
    calls = {"n": 0}

    def _fail_once(day: date) -> dict[str, object]:
        calls["n"] += 1
        if calls["n"] == fail_call_index:
            raise RuntimeError(f"transient calendar fault #{fail_call_index}")
        return real_consistency(day)

    monkeypatch.setattr(engine, "session_calendar_consistency", _fail_once)

    res = adapter.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=Decimal(str(entry["stop_price"])) + Decimal("0.50"),
        session=None,
        now_utc=target_utc,
        client_order_id=f"cid-{case_id}-exit",
    )
    assert res["admitted"] is False
    assert res["triggered"] is True
    assert res["reason"] == "IBKR_SESSION_CALENDAR_UNVERIFIED"
    assert res["synthetic_exit_route_verified"] is False
    assert res["enforceable_managed_covered_shares"] == 0
    assert res["unprotected_shares_count"] == entry["qty"]
    assert adapter.submitter.enforceable_managed_covered_shares == 0
    assert adapter.submitter.unprotected_shares_count == entry["qty"]
    assert adapter.submitter._is_synthetic_exit_route_verified_locked(target_utc) is False
    # Single-decision check: never re-queried after failing on fail_call_index.
    assert calls["n"] == fail_call_index
    # Subsequent timestamp recovers cleanly once transient fault passes.
    assert (
        adapter.submitter._is_synthetic_exit_route_verified_locked(
            target_utc + timedelta(seconds=1)
        )
        is True
    )


@pytest.mark.parametrize(
    "bad_report",
    [
        {"consistent": True, "source": "upstream", "is_session": None},
        {"consistent": True, "source": "upstream", "is_session": 0},
        {"consistent": True, "source": "upstream", "is_session": 1},
        {"consistent": True, "source": "upstream", "is_session": "true"},
        {"consistent": True, "source": "upstream", "is_session": "false"},
        {"consistent": True, "source": "upstream"},
    ],
    ids=[
        "is_session-none",
        "is_session-int-0",
        "is_session-int-1",
        "is_session-str-true",
        "is_session-str-false",
        "is_session-omitted",
    ],
)
def test_ibkr_non_bool_is_session_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    fresh_calendar_caches: None,
    bad_report: dict[str, object],
) -> None:
    """P1-2: Non-boolean or omitted is_session fails closed to CLOSED (never holiday EARLY)."""
    real_consistency = engine.session_calendar_consistency
    nov26 = date(2026, 11, 26)

    def _corrupt_today(day: date) -> dict[str, object]:
        if day == nov26:
            return dict(bad_report)
        return real_consistency(day)

    monkeypatch.setattr(engine, "session_calendar_consistency", _corrupt_today)
    # 18:30 ET on Thanksgiving would classify as EARLY if non-bool is_session were treated as False.
    for hh, mm in ((10, 30), (18, 30), (21, 15)):
        ts_utc = _et_to_utc(2026, 11, 26, hh, mm)
        assert _classify_active_ibkr_session_at_et(ts_utc) == "CLOSED"
        assert resolve_ibkr_session_order_contract("EARLY", now_utc=ts_utc).admitted is False
        assert resolve_ibkr_session_order_contract("OVERNIGHT", now_utc=ts_utc).admitted is False


def test_ibkr_early_to_overnight_stop_rollover_and_rule612_subpenny_rejection(
    tmp_path: Path,
) -> None:
    """Verify independent chronological EARLY->OVERNIGHT rollover, refusals & P2-1 Rule 612."""
    # Scenario A (chronological): Thanksgiving 18:30 ET EARLY (FAQ 377201257) -> 21:15 ET OVERNIGHT.
    thu_early_utc = _et_to_utc(2026, 11, 26, 18, 30)
    thu_ovn_utc = _et_to_utc(2026, 11, 26, 21, 15)
    adapter_roll, _t_roll, entry_roll = _arm_filled_short_adapter(
        tmp_path / "scenario_rollover",
        client_id=203,
        account_suffix="8877665",
        entry_utc=thu_early_utc,
        cid="cid-cal-early-roll",
    )
    assert adapter_roll.submitter is not None
    rolled = adapter_roll.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=Decimal(str(entry_roll["stop_price"])) + Decimal("0.50"),
        session=None,
        now_utc=thu_ovn_utc,
        client_order_id="cid-cal-ovn-rollover",
    )
    assert rolled["admitted"] is True
    assert rolled["session"] == "OVERNIGHT"
    assert rolled["venue"] == "SMART"
    assert rolled["outside_rth"] is True
    assert rolled["omit_outside_rth"] is False
    assert rolled["synthetic_exit_route_verified"] is True
    assert rolled["unprotected_shares_count"] == 0

    # Scenario B (independent, chronological): EARLY -> 03:55 ET closed transition pause refusal.
    fri_pause_utc = _et_to_utc(2026, 11, 27, 3, 55)
    adapter_pause, _t_pause, entry_pause = _arm_filled_short_adapter(
        tmp_path / "scenario_pause",
        client_id=204,
        account_suffix="8877666",
        entry_utc=_et_to_utc(2026, 11, 26, 20, 30),
        cid="cid-cal-pause-entry",
    )
    assert adapter_pause.submitter is not None
    pause_exit = adapter_pause.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=Decimal(str(entry_pause["stop_price"])) + Decimal("0.50"),
        session=None,
        now_utc=fri_pause_utc,
        client_order_id="cid-cal-pause-refused",
    )
    assert pause_exit["admitted"] is False
    assert pause_exit["triggered"] is True
    assert pause_exit["synthetic_exit_route_verified"] is False
    assert adapter_pause.submitter._is_synthetic_exit_route_verified_locked(fri_pause_utc) is False
    assert adapter_pause.submitter.enforceable_managed_covered_shares == 0
    assert adapter_pause.submitter.unprotected_shares_count == entry_pause["qty"]

    # Scenario C (independent, chronological): Wed Dec 23 EARLY -> Fri Dec 25 Christmas refusal.
    xmas_utc = _et_to_utc(2026, 12, 25, 11, 0)
    adapter_xmas, _t_xmas, entry_xmas = _arm_filled_short_adapter(
        tmp_path / "scenario_xmas",
        client_id=205,
        account_suffix="8877667",
        entry_utc=_et_to_utc(2026, 12, 23, 20, 30),
        cid="cid-cal-xmas-entry",
    )
    assert adapter_xmas.submitter is not None
    xmas_exit = adapter_xmas.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=Decimal(str(entry_xmas["stop_price"])) + Decimal("0.50"),
        session=None,
        now_utc=xmas_utc,
        client_order_id="cid-cal-xmas-refused",
    )
    assert xmas_exit["admitted"] is False
    assert xmas_exit["triggered"] is True
    assert xmas_exit["synthetic_exit_route_verified"] is False
    assert adapter_xmas.submitter._is_synthetic_exit_route_verified_locked(xmas_utc) is False
    assert adapter_xmas.submitter.enforceable_managed_covered_shares == 0
    assert adapter_xmas.submitter.unprotected_shares_count == entry_xmas["qty"]

    # P2-1 aligned to paper_farm.py:3995-4008: sub-penny >= $1.00 bid & off-grid price checks.
    subpenny_bid_101 = evaluate_pretrade_ssr_short_entry(
        symbol="NVDA",
        side="SHORT",
        ssr_active=True,
        order_price=Decimal("1.01"),
        best_bid=Decimal("1.0001"),
    )
    assert subpenny_bid_101.allowed is False
    assert subpenny_bid_101.reason == "REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB"
    assert subpenny_bid_101.repriced_price == Decimal("1.02")

    subpenny_bid_102 = evaluate_pretrade_ssr_short_entry(
        symbol="NVDA",
        side="SHORT",
        ssr_active=True,
        order_price=Decimal("1.02"),
        best_bid=Decimal("1.0001"),
    )
    assert subpenny_bid_102.allowed is True
    assert subpenny_bid_102.reason == "REG_SHO_201_PASSIVE_ABOVE_NBB"

    sub_dollar_boundary = evaluate_pretrade_ssr_short_entry(
        symbol="PENNY",
        side="SHORT",
        ssr_active=True,
        order_price=Decimal("1.00"),
        best_bid=Decimal("0.9999"),
    )
    assert sub_dollar_boundary.allowed is True
    assert sub_dollar_boundary.reason == "REG_SHO_201_PASSIVE_ABOVE_NBB"

    off_grid_order = evaluate_pretrade_ssr_short_entry(
        symbol="NVDA",
        side="SHORT",
        ssr_active=True,
        order_price=Decimal("1.011"),
        best_bid=Decimal("1.00"),
    )
    assert off_grid_order.allowed is False
    assert off_grid_order.reason == "REG_SHO_201_SSR_OFF_GRID_PRICE"
    assert off_grid_order.repriced_price == Decimal("1.02")


@_CI_HYPOTHESIS_SETTINGS
@given(
    sub_cents=st.integers(min_value=1, max_value=99),
    whole_dollars=st.integers(min_value=1, max_value=500),
)
@example(sub_cents=1, whole_dollars=1)  # best_bid=1.0001 vs order_price=1.01 (Review 07 P2-1)
def test_hypothesis_ci_subpenny_ge_one_dollar_rule612_rejection(
    sub_cents: int,
    whole_dollars: int,
) -> None:
    """Off-grid sub-penny orders >= $1.00 reject; sub-penny bids require +$0.02 uptick."""
    off_grid_px = Decimal(whole_dollars) + Decimal(sub_cents) / Decimal("10000")
    if (off_grid_px % Decimal("0.01")) != Decimal("0"):
        res_off = evaluate_pretrade_ssr_short_entry(
            symbol="TEST",
            side="SHORT",
            ssr_active=True,
            order_price=off_grid_px,
            best_bid=Decimal(whole_dollars),
        )
        assert res_off.allowed is False
        assert res_off.reason == "REG_SHO_201_SSR_OFF_GRID_PRICE"
        assert res_off.repriced_price is not None
        assert (res_off.repriced_price % Decimal("0.01")) == Decimal("0")

        plus_one_cent = Decimal(whole_dollars) + Decimal("0.01")
        res_bid = evaluate_pretrade_ssr_short_entry(
            symbol="TEST",
            side="SHORT",
            ssr_active=True,
            order_price=plus_one_cent,
            best_bid=off_grid_px,
        )
        assert res_bid.allowed is False
        assert res_bid.reason == "REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB"
        assert res_bid.repriced_price is not None
        assert res_bid.repriced_price >= Decimal(whole_dollars) + Decimal("0.02")
