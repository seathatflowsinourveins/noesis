"""Stage-400 Decision-11 permitted-source envelope & local bridge intake tests."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from tier0_sota.live import ranking_contract as rc
from tier0_sota.tv import bridge

SCAN_DIGEST = "a" * 64
GENERATED_AT_UTC = "2026-12-03T15:00:05+00:00"
SCAN_ID = rc.build_scan_id(GENERATED_AT_UTC, SCAN_DIGEST)

BAR_CLOSE_1M_UTC = "2026-12-03T15:00:00+00:00"
BAR_CLOSE_1M_MS = int(datetime.fromisoformat(BAR_CLOSE_1M_UTC).timestamp() * 1000)

BAR_CLOSES_5SLOT: dict[str, str] = {
    "1m": "2026-12-03T15:00:00+00:00",
    "5m": "2026-12-03T15:00:00+00:00",
    "15m": "2026-12-03T15:00:00+00:00",
    "1h": "2026-12-03T15:00:00+00:00",
}
PRIOR_SESSION_DATE = "2026-12-02"
PRIOR_CLOSE_UTC = "2026-12-02T21:00:00+00:00"
PRIOR_CLOSE_MS = int(datetime.fromisoformat(PRIOR_CLOSE_UTC).timestamp() * 1000)


def _closed_intraday_slot(
    *,
    symbol: str = "NVDA",
    interval: str = "1m",
    bar_close_utc: str = BAR_CLOSE_1M_UTC,
    scan_id: str = SCAN_ID,
    vote: int = 1,
    finality_source: str = "original_synthetic_closed_bar_clock",
    source_ref: str | None = None,
) -> dict[str, Any]:
    ref = source_ref or f"original_synthetic:bar:{symbol}:{interval}:{bar_close_utc}"
    return {
        "interval": interval,
        "bar_state": "CLOSED",
        "bar_complete": True,
        "bar_close_utc": bar_close_utc,
        "vote": vote,
        "source_ref": ref,
        "producer_finality": {
            "attested": True,
            "finality_source": finality_source,
            "symbol": symbol,
            "interval": interval,
            "bar_close_utc": bar_close_utc,
            "scan_id": scan_id,
        },
    }


def _closed_daily_slot(
    *,
    symbol: str = "NVDA",
    scan_id: str = SCAN_ID,
    vote: int = 1,
    one_m_close_utc: str = BAR_CLOSE_1M_UTC,
    finality_source: str = "alpaca_sip_daily_close",
    source_ref: str | None = None,
) -> dict[str, Any]:
    ref = source_ref or f"alpaca_sip:daily:{symbol}:{PRIOR_SESSION_DATE}"
    return {
        "interval": "1D",
        "prior_bar_state": "CLOSED",
        "prior_session_date": PRIOR_SESSION_DATE,
        "prior_close_utc": PRIOR_CLOSE_UTC,
        "current_bar_state": "PENDING",
        "current_session_date": "2026-12-03",
        "current_session_1m_bar_close_utc": one_m_close_utc,
        "vote": vote,
        "source_ref": ref,
        "producer_finality": {
            "attested": True,
            "finality_source": finality_source,
            "symbol": symbol,
            "interval": "1D",
            "prior_close_utc": PRIOR_CLOSE_UTC,
            "scan_id": scan_id,
        },
    }


def _build_5slot_mtf(
    votes: tuple[int, int, int, int, int],
    *,
    symbol: str = "NVDA",
    scan_id: str = SCAN_ID,
    finality_source: str = "alpaca_sip_bar_close",
) -> dict[str, dict[str, Any]]:
    v1m, v5m, v15m, v1h, v1d = votes
    return {
        "1m": _closed_intraday_slot(
            symbol=symbol,
            interval="1m",
            bar_close_utc=BAR_CLOSES_5SLOT["1m"],
            scan_id=scan_id,
            vote=v1m,
            finality_source=finality_source,
            source_ref=f"alpaca_sip:bar:{symbol}:1m:{BAR_CLOSES_5SLOT['1m']}",
        ),
        "5m": _closed_intraday_slot(
            symbol=symbol,
            interval="5m",
            bar_close_utc=BAR_CLOSES_5SLOT["5m"],
            scan_id=scan_id,
            vote=v5m,
            finality_source=finality_source,
            source_ref=f"alpaca_sip:bar:{symbol}:5m:{BAR_CLOSES_5SLOT['5m']}",
        ),
        "15m": _closed_intraday_slot(
            symbol=symbol,
            interval="15m",
            bar_close_utc=BAR_CLOSES_5SLOT["15m"],
            scan_id=scan_id,
            vote=v15m,
            finality_source=finality_source,
            source_ref=f"alpaca_sip:bar:{symbol}:15m:{BAR_CLOSES_5SLOT['15m']}",
        ),
        "1h": _closed_intraday_slot(
            symbol=symbol,
            interval="1h",
            bar_close_utc=BAR_CLOSES_5SLOT["1h"],
            scan_id=scan_id,
            vote=v1h,
            finality_source=finality_source,
            source_ref=f"alpaca_sip:bar:{symbol}:1h:{BAR_CLOSES_5SLOT['1h']}",
        ),
        "1D": _closed_daily_slot(
            symbol=symbol,
            scan_id=scan_id,
            vote=v1d,
            one_m_close_utc=BAR_CLOSES_5SLOT["1m"],
            finality_source=finality_source,
        ),
    }


def _build_calibration_pin(
    *,
    long_qualified: int = 0,
    short_qualified: int = 0,
    cohorts_per_side: int = 15,
) -> tuple[dict[str, Any], bytes, str]:
    cohorts: list[dict[str, Any]] = []
    sessions = ("PRE_MARKET", "RTH", "AFTER_HOURS")
    tiers = ("A", "B", "C", "D", "E")
    for direction, q_count in (("LONG", long_qualified), ("SHORT", short_qualified)):
        idx = 0
        for sess in sessions:
            for tier in tiers:
                if idx >= cohorts_per_side:
                    break
                cohorts.append(
                    {
                        "cohort_id": f"{direction}|CORE|{sess}|{tier}",
                        "direction": direction,
                        "kind": "CORE",
                        "session": sess,
                        "quality_tier": tier,
                        "qualified": idx < q_count,
                    }
                )
                idx += 1
    payload: dict[str, Any] = {
        "schema_version": "tier0.calibration-pin.v1",
        "evidence_id": "cal-stage400-decision11-2026-12-03",
        "data_cutoff_date": "2026-10-15",
        "fit_end_exclusive_utc": "2026-10-16T00:00:00+00:00",
        "cohorts": cohorts,
    }
    raw_bytes = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return payload, raw_bytes, digest


def _make_envelope(
    *,
    source_kind: str = "ORIGINAL_SYNTHETIC",
    transfer_mode: str = "MANUAL",
    acquisition_evidence: dict[str, Any] | None = None,
    generated_at_utc: str = GENERATED_AT_UTC,
    scan_code_digest: str = SCAN_DIGEST,
    scan_id: str | None = None,
    symbol: str = "NVDA",
    side: str = "LONG",
    event_disposition: str = "DIAGNOSTIC",
    alert_type: str = "SYNTHETIC_CLOSED_BAR_DIAGNOSTIC_A",
    bar_timeframe: str = "1m",
    bar_close_utc_ms: int = BAR_CLOSE_1M_MS,
    bar_slot: dict[str, Any] | None = None,
    one_minute_bar_slot: dict[str, Any] | None = None,
    mtf_bar_slots: dict[str, dict[str, Any]] | None = None,
    event_id: str | None = None,
    paper_route: str = "ALPACA_PAPER_1000",
    lane_profile: str = "ALPACA_PA1",
    paper_only: bool = True,
    live_execution_enabled: bool = False,
) -> dict[str, Any]:
    eff_scan_id = (
        scan_id if scan_id is not None else rc.build_scan_id(generated_at_utc, scan_code_digest)
    )
    if acquisition_evidence is None:
        if source_kind == "ORIGINAL_SYNTHETIC":
            acquisition_evidence = {
                "market_data_feed": "original_synthetic",
                "feed_sources": ["original_synthetic_paper_diagnostic"],
                "entitled_source_present": False,
                "synthetic_generator_id": "stage400-decision11-synthetic-generator.v1",
                "synthetic_seed": 40011,
                "universe_scanned": 1,
            }
        else:
            acquisition_evidence = {
                "market_data_feed": "sip",
                "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
                "entitled_source_present": True,
                "universe_scanned": 12000,
            }
    if bar_slot is None:
        finality_src = (
            "original_synthetic_closed_bar_clock"
            if source_kind == "ORIGINAL_SYNTHETIC"
            else "alpaca_sip_bar_close"
        )
        bar_ref = (
            f"original_synthetic:bar:{symbol}:{bar_timeframe}:{BAR_CLOSE_1M_UTC}"
            if source_kind == "ORIGINAL_SYNTHETIC"
            else f"alpaca_sip:bar:{symbol}:{bar_timeframe}:{BAR_CLOSE_1M_UTC}"
        )
        bar_slot = _closed_intraday_slot(
            symbol=symbol,
            interval=bar_timeframe,
            bar_close_utc=BAR_CLOSE_1M_UTC,
            scan_id=eff_scan_id,
            vote=1 if side == "LONG" else -1,
            finality_source=finality_src,
            source_ref=bar_ref,
        )
    eff_event_id = (
        event_id
        if event_id is not None
        else rc.compute_tv_alert_event_id(
            alert_type=alert_type,
            symbol=symbol.strip().upper(),
            side=side,
            bar_timeframe=bar_timeframe,
            bar_close_utc_ms=bar_close_utc_ms,
            event_disposition=event_disposition,
        )
    )
    doc: dict[str, Any] = {
        "schema_version": bridge.DECISION11_INTAKE_SCHEMA_VERSION,
        "source_kind": source_kind,
        "transfer_mode": transfer_mode,
        "acquisition_evidence": acquisition_evidence,
        "generated_at_utc": generated_at_utc,
        "scan_code_digest": scan_code_digest,
        "scan_id": eff_scan_id,
        "symbol": symbol,
        "side": side,
        "event_disposition": event_disposition,
        "alert_type": alert_type,
        "bar_timeframe": bar_timeframe,
        "bar_close_utc_ms": bar_close_utc_ms,
        "bar_slot": bar_slot,
        "event_id": eff_event_id,
        "paper_route": paper_route,
        "lane_profile": lane_profile,
        "paper_only": paper_only,
        "live_execution_enabled": live_execution_enabled,
    }
    if one_minute_bar_slot is not None:
        doc["one_minute_bar_slot"] = one_minute_bar_slot
    if mtf_bar_slots is not None:
        doc["mtf_bar_slots"] = mtf_bar_slots
    return doc


def test_master_synthetic_paper_diagnostic_two_ids_one_bar_one_retry_zero_presets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Primary MASTER proof: 2 distinct event_ids on 1 closed bar + 1 byte-identical retry."""
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    cal_pin, cal_bytes, cal_sha = _build_calibration_pin(long_qualified=0, short_qualified=0)

    shared_bar = _closed_intraday_slot(
        symbol="NVDA",
        interval="1m",
        bar_close_utc=BAR_CLOSE_1M_UTC,
        scan_id=SCAN_ID,
        vote=1,
        finality_source="original_synthetic_closed_bar_clock",
        source_ref=f"original_synthetic:bar:NVDA:1m:{BAR_CLOSE_1M_UTC}",
    )

    event_a = _make_envelope(
        source_kind="ORIGINAL_SYNTHETIC",
        transfer_mode="MANUAL",
        symbol="NVDA",
        side="LONG",
        event_disposition="DIAGNOSTIC",
        alert_type="SYNTHETIC_CLOSED_BAR_BREAKOUT_DIAG",
        bar_timeframe="1m",
        bar_close_utc_ms=BAR_CLOSE_1M_MS,
        bar_slot=copy.deepcopy(shared_bar),
        paper_route="ALPACA_PAPER_1000",
        lane_profile="ALPACA_PA1",
    )
    event_b = _make_envelope(
        source_kind="ORIGINAL_SYNTHETIC",
        transfer_mode="MANUAL",
        symbol="NVDA",
        side="SHORT",
        event_disposition="DIAGNOSTIC",
        alert_type="SYNTHETIC_CLOSED_BAR_REVERSAL_DIAG",
        bar_timeframe="1m",
        bar_close_utc_ms=BAR_CLOSE_1M_MS,
        bar_slot=copy.deepcopy(shared_bar),
        paper_route="ALPACA_PAPER_1000",
        lane_profile="ALPACA_PA1",
    )
    assert event_a["event_id"] != event_b["event_id"]
    assert event_a["bar_close_utc_ms"] == event_b["bar_close_utc_ms"] == BAR_CLOSE_1M_MS
    assert event_a["scan_id"] == event_b["scan_id"] == SCAN_ID

    t0 = datetime(2026, 12, 3, 15, 0, 6, tzinfo=UTC)
    t1 = datetime(2026, 12, 3, 15, 0, 7, tzinfo=UTC)
    t2 = datetime(2026, 12, 3, 15, 0, 8, tzinfo=UTC)

    res_1 = bridge.ingest_decision11_intake_event(
        event_a,
        calibration_pin=cal_pin,
        calibration_raw_bytes=cal_bytes,
        calibration_expected_sha256=cal_sha,
        now_utc=t0,
    )
    res_2 = bridge.ingest_decision11_intake_event(
        event_b,
        calibration_pin=cal_pin,
        calibration_raw_bytes=cal_bytes,
        calibration_expected_sha256=cal_sha,
        now_utc=t1,
    )
    res_3 = bridge.ingest_decision11_intake_event(
        copy.deepcopy(event_a),
        calibration_pin=cal_pin,
        calibration_raw_bytes=cal_bytes,
        calibration_expected_sha256=cal_sha,
        now_utc=t2,
    )

    assert res_1["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
    assert res_1["is_duplicate"] is False
    assert res_2["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
    assert res_2["is_duplicate"] is False
    assert res_3["outcome"] == bridge.DECISION11_OUTCOME_DUPLICATE
    assert res_3["is_duplicate"] is True

    emitted_presets = [
        *res_1["actionable_presets"],
        *res_2["actionable_presets"],
        *res_3["actionable_presets"],
    ]
    assert emitted_presets == []

    for res in (res_1, res_2, res_3):
        assert res["ok"] is True
        assert res["paper_only"] is True
        assert res["live_execution_enabled"] is False
        assert res["actionable_preset_emitted"] is False
        assert res["abstain_by_side"] == {"LONG": True, "SHORT": True}
        assert res["calibration"]["sides"]["LONG"]["qualified_count"] == 0
        assert res["calibration"]["sides"]["LONG"]["cohort_count"] == 15
        assert res["calibration"]["sides"]["SHORT"]["qualified_count"] == 0
        assert res["calibration"]["sides"]["SHORT"]["cohort_count"] == 15

    # Durable readback from isolated TIER0_DATA_ROOT DuckDB on a fresh read-only connection.
    state = bridge.load_decision11_intake_state()
    expected_db = tmp_path / "manifests" / bridge.DECISION11_INTAKE_DB_FILENAME
    assert Path(state["intake_db_path"]) == expected_db
    assert expected_db.is_file()

    attempts = state["tv_intake_attempts"]
    receipts = state["tv_intake_receipts"]
    assert len(attempts) == 3
    assert [a["attempt_seq"] for a in attempts] == [1, 2, 3]
    assert [a["outcome"] for a in attempts] == [
        bridge.DECISION11_OUTCOME_ACCEPTED,
        bridge.DECISION11_OUTCOME_ACCEPTED,
        bridge.DECISION11_OUTCOME_DUPLICATE,
    ]
    assert [a["is_duplicate"] for a in attempts] == [False, False, True]
    assert all(a["actionable_preset_emitted"] is False for a in attempts)
    assert attempts[0]["event_id"] == event_a["event_id"]
    assert attempts[1]["event_id"] == event_b["event_id"]
    assert attempts[2]["event_id"] == event_a["event_id"]
    assert attempts[2]["payload_sha256"] == attempts[0]["payload_sha256"]

    assert len(receipts) == 2
    assert [r["event_id"] for r in receipts] == [event_a["event_id"], event_b["event_id"]]
    assert receipts[0]["received_at_utc"] == t0.isoformat()
    assert receipts[1]["received_at_utc"] == t1.isoformat()
    for rec in receipts:
        assert rec["event_disposition"] == "DIAGNOSTIC"
        assert rec["source_kind"] == "ORIGINAL_SYNTHETIC"
        assert rec["transfer_mode"] == "MANUAL"
        assert rec["scan_id"] == SCAN_ID
        assert rec["symbol"] == "NVDA"
        assert rec["bar_timeframe"] == "1m"
        assert rec["bar_close_utc_ms"] == BAR_CLOSE_1M_MS
        assert rec["paper_route"] == "ALPACA_PAPER_1000"
        assert rec["lane_profile"] == "ALPACA_PA1"
        assert rec["actionable_preset_emitted"] is False
        cal_by_side = rec["calibration_status_by_side"]
        assert cal_by_side["LONG"]["abstain"] is True
        assert cal_by_side["LONG"]["qualified_count"] == 0
        assert cal_by_side["LONG"]["cohort_count"] == 15
        assert cal_by_side["SHORT"]["abstain"] is True
        assert cal_by_side["SHORT"]["qualified_count"] == 0
        assert cal_by_side["SHORT"]["cohort_count"] == 15


def test_licensed_local_sip_boats_ibkr_and_daily_positive_diagnostics(
    tmp_path: Path,
) -> None:
    """Positive LICENSED_LOCAL controls across SIP, overnight BOATS, IBKR_PAPER_4002, and 1D."""
    sip_event = _make_envelope(
        source_kind="LICENSED_LOCAL",
        transfer_mode="UNATTENDED",
        acquisition_evidence={
            "market_data_feed": "sip",
            "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
            "entitled_source_present": True,
            "universe_scanned": 12000,
        },
        symbol="nvda",
        side="LONG",
        event_disposition="DIAGNOSTIC",
        alert_type="LICENSED_SIP_DIAGNOSTIC",
        paper_route="ALPACA_PAPER_1000",
        lane_profile="ALPACA_PA2",
    )
    res_sip = bridge.ingest_decision11_intake_event(sip_event, data_root=tmp_path)
    assert res_sip["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
    assert res_sip["symbol"] == "NVDA"
    assert res_sip["actionable_presets"] == []
    assert res_sip["abstain_by_side"] == {"LONG": True, "SHORT": True}
    assert res_sip["calibration"]["reason"] == rc.CALIBRATION_EVIDENCE_NOT_SUPPLIED

    boats_event = _make_envelope(
        source_kind="LICENSED_LOCAL",
        transfer_mode="UNATTENDED",
        acquisition_evidence={
            "market_data_feed": "boats",
            "feed_sources": ["alpaca_boats"],
            "entitled_source_present": True,
            "universe_scanned": 4200,
        },
        symbol="TSLA",
        side="LONG",
        event_disposition="DIAGNOSTIC",
        alert_type="LICENSED_BOATS_OVERNIGHT_DIAGNOSTIC",
        paper_route="ALPACA_PAPER_200",
        lane_profile="ALPACA_PA3",
    )
    res_boats = bridge.ingest_decision11_intake_event(boats_event, data_root=tmp_path)
    assert res_boats["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
    assert res_boats["actionable_presets"] == []

    one_m = _closed_intraday_slot(
        symbol="AAPL",
        interval="1m",
        bar_close_utc=BAR_CLOSE_1M_UTC,
        scan_id=SCAN_ID,
        vote=1,
        finality_source="alpaca_sip_bar_close",
        source_ref=f"alpaca_sip:bar:AAPL:1m:{BAR_CLOSE_1M_UTC}",
    )
    daily_slot = _closed_daily_slot(
        symbol="AAPL",
        scan_id=SCAN_ID,
        vote=1,
        one_m_close_utc=BAR_CLOSE_1M_UTC,
        finality_source="alpaca_sip_daily_close",
    )
    ibkr_daily_event = _make_envelope(
        source_kind="LICENSED_LOCAL",
        transfer_mode="MANUAL",
        acquisition_evidence={
            "market_data_feed": "overnight",
            "feed_sources": ["alpaca_boats", "ibkr_overnight"],
            "entitled_source_present": True,
            "universe_scanned": 3000,
        },
        symbol="AAPL",
        side="LONG",
        event_disposition="DIAGNOSTIC",
        alert_type="LICENSED_IBKR_DAILY_DIAGNOSTIC",
        bar_timeframe="1D",
        bar_close_utc_ms=PRIOR_CLOSE_MS,
        bar_slot=daily_slot,
        one_minute_bar_slot=one_m,
        paper_route="IBKR_PAPER_4002",
        lane_profile="IBKR_DU_4002",
    )
    res_daily = bridge.ingest_decision11_intake_event(ibkr_daily_event, data_root=tmp_path)
    assert res_daily["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
    assert res_daily["actionable_presets"] == []
    assert len(bridge.load_decision11_intake_receipts(data_root=tmp_path)) == 3
    assert len(bridge.load_decision11_intake_attempts(data_root=tmp_path)) == 3


def test_conflicting_payload_retry_fails_closed_leaving_first_receipt_untouched(
    tmp_path: Path,
) -> None:
    """Same event_id with modified payload_sha256 -> REJECTED_ID_CONFLICT, 0 presets."""
    first = _make_envelope(
        transfer_mode="MANUAL",
        alert_type="CONFLICT_TEST_DIAG",
    )
    t0 = datetime(2026, 12, 3, 15, 0, 10, tzinfo=UTC)
    t1 = datetime(2026, 12, 3, 15, 0, 11, tzinfo=UTC)
    r1 = bridge.ingest_decision11_intake_event(first, data_root=tmp_path, now_utc=t0)
    assert r1["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED

    conflicting = copy.deepcopy(first)
    conflicting["transfer_mode"] = "UNATTENDED"  # Same six-part event_id, different payload hash!
    assert conflicting["event_id"] == first["event_id"]

    r2 = bridge.ingest_decision11_intake_event(conflicting, data_root=tmp_path, now_utc=t1)
    assert r2["ok"] is False
    assert r2["accepted"] is False
    assert r2["outcome"] == bridge.DECISION11_OUTCOME_ID_CONFLICT
    assert r2["is_duplicate"] is False
    assert r2["actionable_presets"] == []
    assert r2["actionable_preset_emitted"] is False

    receipts = bridge.load_decision11_intake_receipts(data_root=tmp_path)
    attempts = bridge.load_decision11_intake_attempts(data_root=tmp_path)
    assert len(receipts) == 1
    assert receipts[0]["transfer_mode"] == "MANUAL"
    assert receipts[0]["payload_sha256"] == r1["payload_sha256"]
    assert receipts[0]["received_at_utc"] == t0.isoformat()
    assert len(attempts) == 2
    assert attempts[1]["outcome"] == bridge.DECISION11_OUTCOME_ID_CONFLICT
    assert attempts[1]["payload_sha256"] != attempts[0]["payload_sha256"]


@pytest.mark.parametrize(
    "bad_disposition",
    [None, "", "   ", "entry", "diagnostic", "SIGNAL", "AUTO", 1, True],
)
def test_missing_or_unknown_event_disposition_fails_closed_no_default_entry(
    tmp_path: Path,
    bad_disposition: Any,
) -> None:
    """Absent, null, blank, or unknown event_disposition fails closed with zero default ENTRY."""
    env = _make_envelope()
    if bad_disposition is None:
        env.pop("event_disposition")
    else:
        env["event_disposition"] = bad_disposition
    res = bridge.ingest_decision11_intake_event(env, data_root=tmp_path)
    assert res["ok"] is False
    assert res["outcome"] == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    assert res["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path) == []


@pytest.mark.parametrize(
    "forged_event_id",
    [
        None,
        "",
        "0" * 64,
        "A" * 64,
        "not-a-sha256",
        123456,
    ],
)
def test_forged_or_mismatched_event_id_fails_closed(
    tmp_path: Path,
    forged_event_id: Any,
) -> None:
    """Absent, malformed, or mismatched six-part event_id fails closed."""
    env = _make_envelope()
    if forged_event_id is None:
        env.pop("event_id")
    else:
        env["event_id"] = forged_event_id
    res = bridge.ingest_decision11_intake_event(env, data_root=tmp_path)
    assert res["ok"] is False
    assert res["outcome"] == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    assert res["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path) == []


@pytest.mark.parametrize(
    ("label", "mutate_bar"),
    [
        ("forming_bar", lambda s: s.update(bar_state="FORMING", bar_complete=False)),
        ("unattested_no_finality", lambda s: s.pop("producer_finality")),
        (
            "h04_self_asserted",
            lambda s: s["producer_finality"].update(finality_source="self_asserted"),
        ),
        (
            "h04_floored_quote",
            lambda s: s["producer_finality"].update(finality_source="floored_quote"),
        ),
        ("h04_relabeled", lambda s: s["producer_finality"].update(finality_source="relabeled")),
        (
            "h04_unattested_src",
            lambda s: s["producer_finality"].update(finality_source="unattested"),
        ),
        ("attested_false", lambda s: s["producer_finality"].update(attested=False)),
        (
            "wrong_scan_id",
            lambda s: s["producer_finality"].update(scan_id="b" * 64 + "@" + GENERATED_AT_UTC),
        ),
        ("wrong_symbol", lambda s: s["producer_finality"].update(symbol="AMD")),
        ("placeholder_true", lambda s: s.update(placeholder=True)),
        ("bar_complete_false", lambda s: s.update(bar_complete=False)),
        (
            "tv_finality_source",
            lambda s: s["producer_finality"].update(finality_source="tradingview_pine"),
        ),
        (
            "off_grid_close",
            lambda s: (
                s.update(bar_close_utc="2026-12-03T15:00:03+00:00"),
                s["producer_finality"].update(bar_close_utc="2026-12-03T15:00:03+00:00"),
            ),
        ),
        (
            "future_bar_close",
            lambda s: (
                s.update(bar_close_utc="2026-12-03T15:01:00+00:00"),
                s["producer_finality"].update(bar_close_utc="2026-12-03T15:01:00+00:00"),
            ),
        ),
    ],
)
def test_forming_unattested_relabeled_h04_offgrid_or_future_bar_fails_closed(
    tmp_path: Path,
    label: str,
    mutate_bar: Any,
) -> None:
    """Every forming, unattested, relabeled, off-grid, future, or H04 probe fails closed."""
    env = _make_envelope()
    mutate_bar(env["bar_slot"])
    if label == "off_grid_close":
        off_ms = int(datetime.fromisoformat("2026-12-03T15:00:03+00:00").timestamp() * 1000)
        env["bar_close_utc_ms"] = off_ms
        env["event_id"] = rc.compute_tv_alert_event_id(
            alert_type=env["alert_type"],
            symbol=env["symbol"],
            side=env["side"],
            bar_timeframe=env["bar_timeframe"],
            bar_close_utc_ms=off_ms,
            event_disposition=env["event_disposition"],
        )
    elif label == "future_bar_close":
        fut_ms = int(datetime.fromisoformat("2026-12-03T15:01:00+00:00").timestamp() * 1000)
        env["bar_close_utc_ms"] = fut_ms
        env["event_id"] = rc.compute_tv_alert_event_id(
            alert_type=env["alert_type"],
            symbol=env["symbol"],
            side=env["side"],
            bar_timeframe=env["bar_timeframe"],
            bar_close_utc_ms=fut_ms,
            event_disposition=env["event_disposition"],
        )
    res = bridge.ingest_decision11_intake_event(env, data_root=tmp_path)
    assert res["ok"] is False, label
    assert res["outcome"] == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE, label
    assert res["actionable_presets"] == [], label
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path) == [], label


@pytest.mark.parametrize(
    ("source_kind", "acq"),
    [
        (
            "TRADINGVIEW_SCRAPE",
            {
                "market_data_feed": "sip",
                "feed_sources": ["alpaca_sip"],
                "entitled_source_present": True,
            },
        ),
        (
            "LICENSED_LOCAL",
            {
                "market_data_feed": "sip",
                "feed_sources": ["alpaca_opra_options"],
                "entitled_source_present": True,
            },
        ),
        (
            "LICENSED_LOCAL",
            {
                "market_data_feed": "sip",
                "feed_sources": ["alpaca_sip", "tradingview_watchlist"],
                "entitled_source_present": True,
            },
        ),
        (
            "LICENSED_LOCAL",
            {
                "market_data_feed": "sip",
                "feed_sources": ["alpaca_sip", "tv_scrape"],
                "entitled_source_present": True,
            },
        ),
        (
            "LICENSED_LOCAL",
            {
                "market_data_feed": "boats",
                "feed_sources": ["alpaca_sip"],
                "entitled_source_present": True,
            },
        ),
        (
            "LICENSED_LOCAL",
            {
                "market_data_feed": "sip",
                "feed_sources": ["alpaca_sip"],
                "entitled_source_present": False,
            },
        ),
        (
            "ORIGINAL_SYNTHETIC",
            {
                "market_data_feed": "original_synthetic",
                "feed_sources": ["original_synthetic_bars"],
                "entitled_source_present": True,
                "synthetic_generator_id": "gen-1",
            },
        ),
        (
            "ORIGINAL_SYNTHETIC",
            {
                "market_data_feed": "original_synthetic",
                "feed_sources": ["original_synthetic_tv_scrape"],
                "entitled_source_present": False,
                "synthetic_generator_id": "gen-1",
            },
        ),
        (
            "ORIGINAL_SYNTHETIC",
            {
                "market_data_feed": "original_synthetic",
                "feed_sources": ["original_synthetic_bars"],
                "entitled_source_present": False,
            },
        ),
    ],
)
def test_unentitled_tradingview_scrape_or_options_only_source_fails_closed(
    tmp_path: Path,
    source_kind: str,
    acq: dict[str, Any],
) -> None:
    """Unentitled, TradingView-origin, scrape-origin, or options-only sources fail closed."""
    env = _make_envelope(source_kind=source_kind, acquisition_evidence=acq)
    res = bridge.ingest_decision11_intake_event(env, data_root=tmp_path)
    assert res["ok"] is False
    assert res["outcome"] == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    assert res["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path) == []


@pytest.mark.parametrize(
    "mutator",
    [
        lambda e: e.update(paper_route="IBKR_LIVE_3000"),
        lambda e: e.update(paper_route="ALPACA_LIVE_PRO_LINE_1000"),
        lambda e: e.update(paper_route="UNBOUND_ROUTE"),
        lambda e: e.update(lane_profile="ALPACA_LIVE1"),
        lambda e: e.update(lane_profile="IBKR_DU_4002"),  # mismatched with ALPACA_PAPER_1000
        lambda e: e.update(paper_route="IBKR_PAPER_4002", lane_profile="ALPACA_PA1"),
        lambda e: e.update(paper_only=False),
        lambda e: e.update(live_execution_enabled=True),
        lambda e: e["bar_slot"].update(source_ref="https://api.alpaca.markets/v2/orders"),
        lambda e: e["bar_slot"].update(source_ref="ibkr-gw:4001/bar"),
        lambda e: e["bar_slot"].update(source_ref="tws:7496/bar"),
        lambda e: e["bar_slot"].update(source_ref="relay:8798/bar"),
        lambda e: e["bar_slot"].update(source_ref="relay:8796/bar"),
    ],
)
def test_live_broker_port_host_or_unauthorized_route_fails_closed(
    tmp_path: Path,
    mutator: Any,
) -> None:
    """Live ports/hosts (4001/7496/8798/8796/api.alpaca.markets) and unbound routes fail closed."""
    env = _make_envelope()
    mutator(env)
    res = bridge.ingest_decision11_intake_event(env, data_root=tmp_path)
    assert res["ok"] is False
    assert res["outcome"] == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    assert res["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path) == []


def test_entry_with_abstaining_calibration_fails_closed_zero_presets(
    tmp_path: Path,
) -> None:
    """ENTRY with 0/15 LONG / 0/15 SHORT or absent pin -> REJECTED_CALIBRATION_ABSTAIN."""
    mtf_5of5 = _build_5slot_mtf((1, 1, 1, 1, 1))
    entry_env = _make_envelope(
        source_kind="LICENSED_LOCAL",
        transfer_mode="UNATTENDED",
        side="LONG",
        event_disposition="ENTRY",
        alert_type="UNANIMITY_5OF5_LONG_ENTRY",
        bar_slot=copy.deepcopy(mtf_5of5["1m"]),
        mtf_bar_slots=mtf_5of5,
    )

    # Case 1: Explicit 0/15 LONG, 0/15 SHORT calibration pin.
    cal_pin, cal_bytes, cal_sha = _build_calibration_pin(long_qualified=0, short_qualified=0)
    r_zero = bridge.ingest_decision11_intake_event(
        entry_env,
        data_root=tmp_path,
        calibration_pin=cal_pin,
        calibration_raw_bytes=cal_bytes,
        calibration_expected_sha256=cal_sha,
    )
    assert r_zero["ok"] is False
    assert r_zero["outcome"] == bridge.DECISION11_OUTCOME_CALIBRATION_ABSTAIN
    assert r_zero["abstain_by_side"] == {"LONG": True, "SHORT": True}
    assert r_zero["actionable_presets"] == []
    assert r_zero["actionable_preset_emitted"] is False

    # Case 2: Absent calibration pin (defaults to CALIBRATION_EVIDENCE_NOT_SUPPLIED abstention).
    r_absent = bridge.ingest_decision11_intake_event(entry_env, data_root=tmp_path)
    assert r_absent["ok"] is False
    assert r_absent["outcome"] == bridge.DECISION11_OUTCOME_CALIBRATION_ABSTAIN
    assert r_absent["abstain_by_side"] == {"LONG": True, "SHORT": True}
    assert r_absent["actionable_presets"] == []

    # Case 3: ORIGINAL_SYNTHETIC ENTRY fails closed even if calibration pin is supplied.
    syn_entry = _make_envelope(
        source_kind="ORIGINAL_SYNTHETIC",
        transfer_mode="MANUAL",
        side="LONG",
        event_disposition="ENTRY",
        alert_type="SYNTHETIC_ENTRY_NOT_ALLOWED",
        mtf_bar_slots=mtf_5of5,
    )
    r_syn = bridge.ingest_decision11_intake_event(syn_entry, data_root=tmp_path)
    assert r_syn["ok"] is False
    assert r_syn["outcome"] == bridge.DECISION11_OUTCOME_UNENTITLED_ENTRY
    assert r_syn["actionable_presets"] == []

    assert bridge.load_decision11_intake_receipts(data_root=tmp_path) == []
    assert len(bridge.load_decision11_intake_attempts(data_root=tmp_path)) == 3


def test_entry_four_of_five_unanimity_emits_zero_presets_while_five_of_five_qualified_succeeds(
    tmp_path: Path,
) -> None:
    """Mere 4-of-5 unanimity emits 0 actionable presets even under QUALIFIED calibration."""
    cal_pin, cal_bytes, cal_sha = _build_calibration_pin(long_qualified=1, short_qualified=0)

    # 4-of-5 (1D opposes): MUST fail closed with 0 actionable presets.
    mtf_4of5 = _build_5slot_mtf((1, 1, 1, 1, -1))
    env_4of5 = _make_envelope(
        source_kind="LICENSED_LOCAL",
        transfer_mode="UNATTENDED",
        side="LONG",
        event_disposition="ENTRY",
        alert_type="UNANIMITY_FOUR_OF_FIVE_REJECT",
        bar_slot=copy.deepcopy(mtf_4of5["1m"]),
        mtf_bar_slots=mtf_4of5,
    )
    r_4of5 = bridge.ingest_decision11_intake_event(
        env_4of5,
        data_root=tmp_path,
        calibration_pin=cal_pin,
        calibration_raw_bytes=cal_bytes,
        calibration_expected_sha256=cal_sha,
    )
    assert r_4of5["ok"] is False
    assert r_4of5["outcome"] == bridge.DECISION11_OUTCOME_UNANIMITY_NOT_SATISFIED
    assert r_4of5["reason"] == "FOUR_OF_FIVE_NOT_ACTIONABLE"
    assert r_4of5["mtf_inventory"]["four_of_five_observed"] is True
    assert r_4of5["mtf_inventory"]["four_of_five_actionable"] is False
    assert r_4of5["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path) == []

    # 5-of-5 + QUALIFIED LONG calibration + entitled LICENSED_LOCAL: emits 1 paper-only preset;
    # byte-identical retry emits 0 additional presets.
    mtf_5of5 = _build_5slot_mtf((1, 1, 1, 1, 1))
    env_5of5 = _make_envelope(
        source_kind="LICENSED_LOCAL",
        transfer_mode="UNATTENDED",
        side="LONG",
        event_disposition="ENTRY",
        alert_type="UNANIMITY_FIVE_OF_FIVE_QUALIFIED",
        bar_slot=copy.deepcopy(mtf_5of5["1m"]),
        mtf_bar_slots=mtf_5of5,
    )
    r_5of5 = bridge.ingest_decision11_intake_event(
        env_5of5,
        data_root=tmp_path,
        calibration_pin=cal_pin,
        calibration_raw_bytes=cal_bytes,
        calibration_expected_sha256=cal_sha,
    )
    assert r_5of5["ok"] is True
    assert r_5of5["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
    assert r_5of5["actionable_preset_emitted"] is True
    assert len(r_5of5["actionable_presets"]) == 1
    preset = r_5of5["actionable_presets"][0]
    assert preset["qty"] == 1
    assert preset["paper_only"] is True
    assert preset["semi_auto_confirmed"] is False
    assert preset["live_execution_enabled"] is False
    assert preset["event_id"] == env_5of5["event_id"]

    # Retry of the accepted ENTRY is idempotent and emits 0 presets.
    r_retry = bridge.ingest_decision11_intake_event(
        copy.deepcopy(env_5of5),
        data_root=tmp_path,
        calibration_pin=cal_pin,
        calibration_raw_bytes=cal_bytes,
        calibration_expected_sha256=cal_sha,
    )
    assert r_retry["ok"] is True
    assert r_retry["outcome"] == bridge.DECISION11_OUTCOME_DUPLICATE
    assert r_retry["is_duplicate"] is True
    assert r_retry["actionable_presets"] == []
    assert r_retry["actionable_preset_emitted"] is False
    assert len(bridge.load_decision11_intake_receipts(data_root=tmp_path)) == 1
    assert len(bridge.load_decision11_intake_attempts(data_root=tmp_path)) == 3


def test_strict_schema_symbol_identity_scan_binding_and_isolated_root_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Extra keys, strict coercion, symbol/id conflict, scan_id mismatch, unset root fail closed."""
    # Extra field rejected (extra="forbid")
    extra_env = _make_envelope()
    extra_env["unexpected_extra"] = "nope"
    assert (
        bridge.ingest_decision11_intake_event(extra_env, data_root=tmp_path)["outcome"]
        == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    )

    # Strict bool/int coercion rejected (strict=True)
    coerced_env = _make_envelope()
    coerced_env["paper_only"] = 1  # type: ignore[assignment]
    assert (
        bridge.ingest_decision11_intake_event(coerced_env, data_root=tmp_path)["outcome"]
        == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    )
    coerced_live = _make_envelope()
    coerced_live["live_execution_enabled"] = 0  # type: ignore[assignment]
    assert (
        bridge.ingest_decision11_intake_event(coerced_live, data_root=tmp_path)["outcome"]
        == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    )

    # Symbol/id disagreement rejected via resolve_canonical_symbol_identity
    sym_conflict = _make_envelope()
    sym_conflict["id"] = "AMD"
    assert (
        bridge.ingest_decision11_intake_event(sym_conflict, data_root=tmp_path)["outcome"]
        == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    )

    # scan_id mismatch rejected
    bad_scan = _make_envelope(scan_id="c" * 64 + "@" + GENERATED_AT_UTC)
    assert (
        bridge.ingest_decision11_intake_event(bad_scan, data_root=tmp_path)["outcome"]
        == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    )

    # Non-UTC generated_at_utc rejected
    non_utc = _make_envelope()
    non_utc["generated_at_utc"] = "2026-12-03T10:00:05-05:00"
    assert (
        bridge.ingest_decision11_intake_event(non_utc, data_root=tmp_path)["outcome"]
        == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    )

    # Unset TIER0_DATA_ROOT without explicit path fails closed (never writes production DB)
    monkeypatch.delenv("TIER0_DATA_ROOT", raising=False)
    with pytest.raises(ValueError, match="TIER0_DATA_ROOT"):
        bridge.resolve_decision11_intake_db_path()
