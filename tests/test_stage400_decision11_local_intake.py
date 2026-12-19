"""Stage-400 Decision-11 permitted-source envelope & local bridge intake tests."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tier0_sota.live import ranking_contract as rc
from tier0_sota.tv import bridge
from tier0_sota.tv import publisher as tv_pub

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

BOOT_ID = "11111111-2222-3333-4444-555555555555"
OTHER_BOOT_ID = "99999999-8888-7777-6666-555555555555"
ENTITLEMENT_REF = "alpaca-sip-entitled-acct-01"
OTHER_ENTITLEMENT_REF = "alpaca-sip-entitled-acct-02"
BOATS_ENTITLEMENT_REF = "alpaca-boats-entitled-acct-01"
_SAME_AS_INCOMING: Any = object()


def _utc_iso_us(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="microseconds")


def _make_same_boot_clocks(
    *,
    generated_at_utc: str = GENERATED_AT_UTC,
    scan_code_digest: str = SCAN_DIGEST,
    age_us: int = 5_000_000,
    boot_id: str = BOOT_ID,
    resolution_us: int = 1,
    scan_capture_delay_us: int = 0,
    receiver_wall_override_utc: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build deterministic same-boot scan & receiver clock evidence pairs for tests."""
    gen_dt = datetime.fromisoformat(generated_at_utc).astimezone(UTC)
    cap_dt = gen_dt + timedelta(microseconds=scan_capture_delay_us)
    base_boot_ns = 1_000_000_000_000
    scan_clock = rc.capture_scan_clock_evidence(
        generated_at_utc=generated_at_utc,
        scan_code_digest=scan_code_digest,
        wall_utc=_utc_iso_us(cap_dt),
        boot_id=boot_id,
        boottime_ns=base_boot_ns,
        monotonic_ns=base_boot_ns,
        clock_resolution_us=resolution_us,
        read_host_clock=False,
    )
    recv_dt = (
        datetime.fromisoformat(receiver_wall_override_utc).astimezone(UTC)
        if receiver_wall_override_utc is not None
        else gen_dt + timedelta(microseconds=age_us)
    )
    elapsed_ns = (age_us - scan_capture_delay_us) * 1000
    recv_boot_ns = max(0, base_boot_ns + elapsed_ns)
    recv_clock = rc.capture_observer_clock_evidence(
        observer_id="test-decision11-receiver",
        wall_utc=_utc_iso_us(recv_dt),
        boot_id=boot_id,
        boottime_ns=recv_boot_ns,
        monotonic_ns=recv_boot_ns,
        clock_resolution_us=resolution_us,
        read_host_clock=False,
    )
    return scan_clock, recv_clock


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
    bar_close_1m_utc: str = BAR_CLOSE_1M_UTC,
    finality_source: str = "alpaca_sip_bar_close",
    source_prefix: str = "alpaca_sip",
) -> dict[str, dict[str, Any]]:
    v1m, v5m, v15m, v1h, v1d = votes
    closes = {
        "1m": bar_close_1m_utc,
        "5m": bar_close_1m_utc,
        "15m": bar_close_1m_utc,
        "1h": bar_close_1m_utc,
    }
    return {
        "1m": _closed_intraday_slot(
            symbol=symbol,
            interval="1m",
            bar_close_utc=closes["1m"],
            scan_id=scan_id,
            vote=v1m,
            finality_source=finality_source,
            source_ref=f"{source_prefix}:bar:{symbol}:1m:{closes['1m']}",
        ),
        "5m": _closed_intraday_slot(
            symbol=symbol,
            interval="5m",
            bar_close_utc=closes["5m"],
            scan_id=scan_id,
            vote=v5m,
            finality_source=finality_source,
            source_ref=f"{source_prefix}:bar:{symbol}:5m:{closes['5m']}",
        ),
        "15m": _closed_intraday_slot(
            symbol=symbol,
            interval="15m",
            bar_close_utc=closes["15m"],
            scan_id=scan_id,
            vote=v15m,
            finality_source=finality_source,
            source_ref=f"{source_prefix}:bar:{symbol}:15m:{closes['15m']}",
        ),
        "1h": _closed_intraday_slot(
            symbol=symbol,
            interval="1h",
            bar_close_utc=closes["1h"],
            scan_id=scan_id,
            vote=v1h,
            finality_source=finality_source,
            source_ref=f"{source_prefix}:bar:{symbol}:1h:{closes['1h']}",
        ),
        "1D": _closed_daily_slot(
            symbol=symbol,
            scan_id=scan_id,
            vote=v1d,
            one_m_close_utc=closes["1m"],
            finality_source=finality_source,
            source_ref=f"{source_prefix}:daily:{symbol}:{PRIOR_SESSION_DATE}",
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


def _build_governing_scan_pair(
    *,
    symbol: str = "NVDA",
    side: str = "BUY",
    mtf_bar_slots: dict[str, dict[str, Any]],
    scan_clock_evidence: dict[str, Any],
    generated_at_utc: str = GENERATED_AT_UTC,
    scan_code_digest: str = SCAN_DIGEST,
    market_data_feed: str = "sip",
    feed_sources: list[str] | None = None,
    extreme_mover_eligible: bool = True,
    disarmed: bool = False,
    disarm_reasons: list[str] | None = None,
    volume_breakpoint_trigger: bool = False,
    reversal_stage: str = "NONE",
    last_price: float = 125.0,
    entitlement_ref: str | None = None,
    use_rights_ref: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build a valid (ranking_doc, movers_doc, candidate) governed scan pair.

    ``entitlement_ref`` / ``use_rights_ref`` are the producer's own retained use-rights
    references, stamped on both held documents (never on the incoming envelope).
    """
    sources = feed_sources if feed_sources is not None else ["alpaca_sip", "finra_trf_exchange_d"]
    candidate: dict[str, Any] = {
        "symbol": symbol,
        "side": side,
        "exchange": "NASDAQ",
        "last_price": last_price,
        "natr_pct": 0.015,
        "grand_rank": 1,
        "grand_rank_score": 92.5,
        "confidence_score": 0.85,
        "confidence_tier": "A",
        "opportunity_track": "EXTREME_MOMENTUM",
        "opportunity_quality_score": 0.90,
        "symbol_quality_tier": "A",
        "rvol": 4.2,
        "extreme_mover_eligible": extreme_mover_eligible,
        "mtf_bar_slots": copy.deepcopy(mtf_bar_slots),
        "volume_breakpoint": {
            "extreme_early_vol_breakpoint": volume_breakpoint_trigger,
            "tod_rvol": 4.2,
            "vol_buildup_ratio": 3.1,
        },
        "reversal_convergence": {
            "reversal_stage": reversal_stage,
            "reconcile_level_px": last_price,
        },
    }
    if side == "SELL":
        candidate.update(
            {
                "shortable": True,
                "easy_to_borrow": True,
                "borrow_source": "alpaca_paper_asset",
                "borrow_as_of_utc": generated_at_utc,
            }
        )
    if disarmed:
        candidate["disarmed"] = True
        candidate["disarm_reasons"] = list(disarm_reasons or ["OPERATOR_DISARMED"])
    ranking_doc: dict[str, Any] = {
        "schema_version": rc.GRAND_MARKET_RANKING_SCHEMA,
        "generated_at_utc": generated_at_utc,
        "scan_code_digest": scan_code_digest,
        "scan_clock_evidence": copy.deepcopy(scan_clock_evidence),
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": rc.RISK_KERNEL_SHA256,
        "universe_scanned": 12000,
        "top_candidates": [copy.deepcopy(candidate)],
        "disarmed_symbols": [symbol] if disarmed else [],
        "disarmed_candidates": [copy.deepcopy(candidate)] if disarmed else [],
    }
    for ref_key, ref_val in (
        ("entitlement_ref", entitlement_ref),
        ("use_rights_ref", use_rights_ref),
    ):
        if ref_val is not None:
            ranking_doc[ref_key] = ref_val
    movers_doc: dict[str, Any] = {
        "schema_version": rc.WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": generated_at_utc,
        "scan_code_digest": scan_code_digest,
        "scan_clock_evidence": copy.deepcopy(scan_clock_evidence),
        "market_data_feed": market_data_feed,
        "feed_sources": list(sources),
        "universe_scanned": 12000,
        "entries": [copy.deepcopy(candidate)],
        "grand_market_ranking": copy.deepcopy(ranking_doc),
    }
    for ref_key, ref_val in (
        ("entitlement_ref", entitlement_ref),
        ("use_rights_ref", use_rights_ref),
    ):
        if ref_val is not None:
            movers_doc[ref_key] = ref_val
    return ranking_doc, movers_doc, candidate


def _make_envelope(
    *,
    source_kind: str = "ORIGINAL_SYNTHETIC",
    transfer_mode: str = "MANUAL",
    acquisition_evidence: dict[str, Any] | None = None,
    generated_at_utc: str = GENERATED_AT_UTC,
    scan_code_digest: str = SCAN_DIGEST,
    scan_id: str | None = None,
    symbol: str = "NVDA",
    side: str = "BUY",
    event_disposition: str = "DIAGNOSTIC",
    alert_type: str = "SYNTHETIC_CLOSED_BAR_DIAGNOSTIC_A",
    bar_timeframe: str = "1m",
    bar_close_utc: str = BAR_CLOSE_1M_UTC,
    bar_close_utc_ms: int | None = None,
    bar_slot: dict[str, Any] | None = None,
    one_minute_bar_slot: dict[str, Any] | None = None,
    mtf_bar_slots: dict[str, dict[str, Any]] | None = None,
    scan_clock_evidence: dict[str, Any] | None = None,
    trigger_evidence: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
    event_id: str | None = None,
    paper_route: str = "ALPACA_PAPER_1000",
    lane_profile: str = "ALPACA_PA1",
    paper_only: bool = True,
    live_execution_enabled: bool = False,
) -> dict[str, Any]:
    eff_scan_id = (
        scan_id if scan_id is not None else rc.build_scan_id(generated_at_utc, scan_code_digest)
    )
    eff_close_ms = (
        bar_close_utc_ms
        if bar_close_utc_ms is not None
        else int(datetime.fromisoformat(bar_close_utc).astimezone(UTC).timestamp() * 1000)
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
                "entitlement_ref": ENTITLEMENT_REF,
                "universe_scanned": 12000,
            }
    if bar_slot is None:
        if source_kind == "ORIGINAL_SYNTHETIC":
            finality_src = "original_synthetic_closed_bar_clock"
            bar_ref = f"original_synthetic:bar:{symbol}:{bar_timeframe}:{bar_close_utc}"
        else:
            primary_src = (
                acquisition_evidence["feed_sources"][0]
                if acquisition_evidence.get("feed_sources")
                else "alpaca_sip"
            )
            finality_src = f"{primary_src}_bar_close"
            bar_ref = f"{primary_src}:bar:{symbol}:{bar_timeframe}:{bar_close_utc}"
        bar_slot = _closed_intraday_slot(
            symbol=symbol,
            interval=bar_timeframe,
            bar_close_utc=bar_close_utc,
            scan_id=eff_scan_id,
            vote=1 if side in ("BUY", "LONG") else -1,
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
            bar_close_utc_ms=eff_close_ms,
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
        "bar_close_utc_ms": eff_close_ms,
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
    if scan_clock_evidence is not None:
        doc["scan_clock_evidence"] = scan_clock_evidence
    if trigger_evidence is not None:
        doc["trigger_evidence"] = trigger_evidence
    if payload is not None:
        doc["payload"] = payload
    return doc


def _make_governed_entry_bundle(
    *,
    symbol: str = "NVDA",
    side: str = "BUY",
    alert_type: str = "MEGA_TREND_MTF_UNANIMOUS",
    votes: tuple[int, int, int, int, int] = (1, 1, 1, 1, 1),
    long_qualified: int = 1,
    short_qualified: int = 0,
    extreme_mover_eligible: bool = True,
    disarmed: bool = False,
    volume_breakpoint_trigger: bool = False,
    reversal_stage: str = "NONE",
    market_data_feed: str = "sip",
    feed_sources: list[str] | None = None,
    entitlement_ref: str | None = ENTITLEMENT_REF,
    use_rights_ref: str | None = None,
    source_prefix: str = "alpaca_sip",
    paper_route: str = "ALPACA_PAPER_1000",
    lane_profile: str = "ALPACA_PA1",
    generated_at_utc: str = GENERATED_AT_UTC,
    bar_close_utc: str = BAR_CLOSE_1M_UTC,
    age_us: int = 5_000_000,
    resolution_us: int = 1,
    receiver_wall_override_utc: str | None = None,
    held_feed_sources: list[str] | None = None,
    held_entitlement_ref: str | None | object = _SAME_AS_INCOMING,
    held_use_rights_ref: str | None | object = _SAME_AS_INCOMING,
) -> dict[str, Any]:
    """Build a complete governed ENTRY fixture bundle with scan pair, clocks, and calibration.

    ``held_*`` describe the receiver's independently retained producer evidence (the held
    movers/ranking documents and ``retained_acq``); by default they equal the incoming
    envelope's acquisition declaration.
    """
    eff_scan_id = rc.build_scan_id(generated_at_utc, SCAN_DIGEST)
    eff_sources = (
        list(feed_sources) if feed_sources is not None else [source_prefix, "finra_trf_exchange_d"]
    )
    eff_held_sources = list(held_feed_sources) if held_feed_sources is not None else eff_sources
    eff_held_ent = (
        entitlement_ref if held_entitlement_ref is _SAME_AS_INCOMING else held_entitlement_ref
    )
    eff_held_use = (
        use_rights_ref if held_use_rights_ref is _SAME_AS_INCOMING else held_use_rights_ref
    )
    assert eff_held_ent is None or isinstance(eff_held_ent, str)
    assert eff_held_use is None or isinstance(eff_held_use, str)
    mtf = _build_5slot_mtf(
        votes,
        symbol=symbol,
        scan_id=eff_scan_id,
        bar_close_1m_utc=bar_close_utc,
        finality_source=f"{source_prefix}_bar_close",
        source_prefix=source_prefix,
    )
    scan_clock, recv_clock = _make_same_boot_clocks(
        generated_at_utc=generated_at_utc,
        scan_code_digest=SCAN_DIGEST,
        age_us=age_us,
        resolution_us=resolution_us,
        receiver_wall_override_utc=receiver_wall_override_utc,
    )
    ranking_doc, movers_doc, candidate = _build_governing_scan_pair(
        symbol=symbol,
        side=side,
        mtf_bar_slots=mtf,
        scan_clock_evidence=scan_clock,
        generated_at_utc=generated_at_utc,
        scan_code_digest=SCAN_DIGEST,
        market_data_feed=market_data_feed,
        feed_sources=eff_held_sources,
        extreme_mover_eligible=extreme_mover_eligible,
        disarmed=disarmed,
        volume_breakpoint_trigger=volume_breakpoint_trigger,
        reversal_stage=reversal_stage,
        entitlement_ref=eff_held_ent,
        use_rights_ref=eff_held_use,
    )
    retained_acq: dict[str, Any] = {
        "market_data_feed": market_data_feed,
        "feed_sources": list(eff_held_sources),
    }
    if eff_held_ent is not None:
        retained_acq["entitlement_ref"] = eff_held_ent
    if eff_held_use is not None:
        retained_acq["use_rights_ref"] = eff_held_use
    cal_pin, cal_bytes, cal_sha = _build_calibration_pin(
        long_qualified=long_qualified,
        short_qualified=short_qualified,
    )
    shared_gate = bridge.evaluate_decision11_governing_gate(
        ranking_doc=ranking_doc,
        movers_doc=movers_doc,
        expected_code_digest=SCAN_DIGEST,
        observed_clock=recv_clock,
        calibration_pin=cal_pin,
        calibration_raw_bytes=cal_bytes,
        calibration_expected_sha256=cal_sha,
    )
    acq: dict[str, Any] = {
        "market_data_feed": market_data_feed,
        "feed_sources": eff_sources,
        "entitled_source_present": True,
        "universe_scanned": 12000,
    }
    if entitlement_ref is not None:
        acq["entitlement_ref"] = entitlement_ref
    if use_rights_ref is not None:
        acq["use_rights_ref"] = use_rights_ref
    trigger_ev: dict[str, Any] | None = None
    if alert_type == "EARLY_EXTREME_VOL_BREAKPOINT":
        trigger_ev = {
            "volume_breakpoint": {"extreme_early_vol_breakpoint": volume_breakpoint_trigger}
        }
    elif alert_type in (
        "DECISIVE_REVERSAL_RECONCILE_AUTO_REVERSE",
        "APPROACHING_REVERSAL_EARLY_WARN",
    ):
        trigger_ev = {"reversal_convergence": {"reversal_stage": reversal_stage}}

    envelope = _make_envelope(
        source_kind="LICENSED_LOCAL",
        transfer_mode="UNATTENDED",
        acquisition_evidence=acq,
        generated_at_utc=generated_at_utc,
        scan_code_digest=SCAN_DIGEST,
        symbol=symbol,
        side=side,
        event_disposition="ENTRY",
        alert_type=alert_type,
        bar_timeframe="1m",
        bar_close_utc=bar_close_utc,
        bar_slot=copy.deepcopy(mtf["1m"]),
        mtf_bar_slots=mtf,
        scan_clock_evidence=scan_clock,
        trigger_evidence=trigger_ev,
        paper_route=paper_route,
        lane_profile=lane_profile,
    )
    return {
        "envelope": envelope,
        "mtf": mtf,
        "scan_clock": scan_clock,
        "recv_clock": recv_clock,
        "ranking_doc": ranking_doc,
        "movers_doc": movers_doc,
        "candidate": candidate,
        "shared_gate": shared_gate,
        "retained_acq": retained_acq,
        "cal_pin": cal_pin,
        "cal_bytes": cal_bytes,
        "cal_sha": cal_sha,
    }


def _recompute_shared_gate(bundle: dict[str, Any]) -> dict[str, Any]:
    """Re-evaluate the receiver-held governing gate from the bundle's (mutated) held documents."""
    bundle["shared_gate"] = bridge.evaluate_decision11_governing_gate(
        ranking_doc=bundle["ranking_doc"],
        movers_doc=bundle["movers_doc"],
        expected_code_digest=SCAN_DIGEST,
        observed_clock=bundle["recv_clock"],
        calibration_pin=bundle["cal_pin"],
        calibration_raw_bytes=bundle["cal_bytes"],
        calibration_expected_sha256=bundle["cal_sha"],
    )
    return bundle["shared_gate"]


def _mutate_held_candidate(bundle: dict[str, Any], mutate: Any) -> None:
    """Apply ``mutate`` to every receiver-held copy of the canonical candidate, then re-gate."""
    for row in (
        bundle["candidate"],
        *bundle["ranking_doc"]["top_candidates"],
        *bundle["movers_doc"]["entries"],
        *bundle["movers_doc"]["grand_market_ranking"]["top_candidates"],
    ):
        mutate(row)
    _recompute_shared_gate(bundle)


def _ingest_bundle(
    bundle: dict[str, Any],
    *,
    data_root: Path,
    use_scan_docs: bool = False,
    override_envelope: dict[str, Any] | None = None,
    override_recv_clock: dict[str, Any] | None = None,
    override_shared_gate: dict[str, Any] | None = None,
    pass_calibration: bool = True,
    pass_retained_clock: bool = True,
    pass_retained_candidate: bool = True,
    pass_retained_acq: bool = True,
    override_retained_clock: dict[str, Any] | None = None,
    override_retained_acq: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ingest through the receiver with its independently retained producer evidence.

    With ``use_scan_docs`` the receiver holds the raw ranking/movers documents (which carry
    the producer clock, candidate rows and use-rights reference). Otherwise it holds a
    precomputed governing gate plus, unless disabled, the retained producer clock, the
    retained canonical candidate and the retained producer acquisition evidence.
    """
    kwargs: dict[str, Any] = {
        "data_root": data_root,
        "receiver_clock_evidence": override_recv_clock or bundle["recv_clock"],
        "historical_replay": True,
    }
    if pass_calibration:
        kwargs["calibration_pin"] = bundle["cal_pin"]
        kwargs["calibration_raw_bytes"] = bundle["cal_bytes"]
        kwargs["calibration_expected_sha256"] = bundle["cal_sha"]
    if use_scan_docs:
        kwargs["ranking_doc"] = bundle["ranking_doc"]
        kwargs["movers_doc"] = bundle["movers_doc"]
        kwargs["expected_code_digest"] = SCAN_DIGEST
    else:
        kwargs["shared_ranking_gate"] = (
            override_shared_gate if override_shared_gate is not None else bundle["shared_gate"]
        )
        if pass_retained_clock:
            kwargs["scan_clock_evidence"] = override_retained_clock or bundle["scan_clock"]
        if pass_retained_candidate:
            kwargs["candidate"] = bundle["candidate"]
        if pass_retained_acq:
            kwargs["retained_acquisition_evidence"] = (
                override_retained_acq or bundle["retained_acq"]
            )
    return bridge.ingest_decision11_intake_event(
        override_envelope if override_envelope is not None else bundle["envelope"],
        **kwargs,
    )


# --------------------------------------------------------------------------------------
# Preserved diagnostic proof, conflict preservation, and schema/safety boundary tests
# --------------------------------------------------------------------------------------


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
        side="BUY",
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
        side="SELL",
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
    assert [r["side"] for r in receipts] == ["BUY", "SELL"]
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
        side="BUY",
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
        side="BUY",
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
        finality_source="alpaca_boats_bar_close",
        source_ref=f"alpaca_boats:bar:AAPL:1m:{BAR_CLOSE_1M_UTC}",
    )
    daily_slot = _closed_daily_slot(
        symbol="AAPL",
        scan_id=SCAN_ID,
        vote=1,
        one_m_close_utc=BAR_CLOSE_1M_UTC,
        finality_source="alpaca_boats_daily_close",
        source_ref=f"alpaca_boats:daily:AAPL:{PRIOR_SESSION_DATE}",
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
        side="BUY",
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


@pytest.mark.parametrize(
    ("paper_route", "lane_profile", "allowed"),
    [
        ("ALPACA_PAPER_1000", "ALPACA_PA1", True),
        ("ALPACA_PAPER_1000", "ALPACA_PA2", True),
        ("ALPACA_PAPER_1000", "ALPACA_PA3", True),
        ("ALPACA_PAPER_1000", "IBKR_DU_4002", False),
        ("ALPACA_PAPER_200", "ALPACA_PA1", True),
        ("ALPACA_PAPER_200", "ALPACA_PA2", True),
        ("ALPACA_PAPER_200", "ALPACA_PA3", True),
        ("ALPACA_PAPER_200", "IBKR_DU_4002", False),
        ("IBKR_PAPER_4002", "IBKR_DU_4002", True),
        ("IBKR_PAPER_4002", "ALPACA_PA1", False),
        ("IBKR_PAPER_4002", "ALPACA_PA2", False),
        ("IBKR_PAPER_4002", "ALPACA_PA3", False),
    ],
)
def test_paper_venue_and_lane_3x4_policy_matrix(
    tmp_path: Path,
    paper_route: str,
    lane_profile: str,
    allowed: bool,
) -> None:
    """Full 3x4 paper venue/lane matrix: 7 permitted pairs accept, 5 crossed pairs reject."""
    bundle = _make_governed_entry_bundle(
        paper_route=paper_route,
        lane_profile=lane_profile,
    )
    res = _ingest_bundle(bundle, data_root=tmp_path)
    if allowed:
        assert res["ok"] is True
        assert res["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
        assert len(res["actionable_presets"]) == 1
        assert res["actionable_presets"][0]["paper_route"] == paper_route
        assert res["actionable_presets"][0]["lane_profile"] == lane_profile
        assert len(bridge.load_decision11_intake_receipts(data_root=tmp_path)) == 1
    else:
        assert res["ok"] is False
        assert res["outcome"] == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
        assert res["actionable_presets"] == []
        assert bridge.load_decision11_intake_receipts(data_root=tmp_path) == []


def test_entry_with_abstaining_calibration_fails_closed_zero_presets(
    tmp_path: Path,
) -> None:
    """ENTRY with 0/15 LONG / 0/15 SHORT or absent pin -> REJECTED_CALIBRATION_ABSTAIN."""
    bundle = _make_governed_entry_bundle(long_qualified=0, short_qualified=0)

    # Case 1: Explicit 0/15 LONG, 0/15 SHORT calibration pin.
    r_zero = _ingest_bundle(bundle, data_root=tmp_path, pass_calibration=True)
    assert r_zero["ok"] is False
    assert r_zero["outcome"] == bridge.DECISION11_OUTCOME_CALIBRATION_ABSTAIN
    assert r_zero["abstain_by_side"] == {"LONG": True, "SHORT": True}
    assert r_zero["actionable_presets"] == []
    assert r_zero["actionable_preset_emitted"] is False

    # Case 2: Absent calibration pin (defaults to CALIBRATION_EVIDENCE_NOT_SUPPLIED abstention).
    r_absent = _ingest_bundle(bundle, data_root=tmp_path, pass_calibration=False)
    assert r_absent["ok"] is False
    assert r_absent["outcome"] == bridge.DECISION11_OUTCOME_CALIBRATION_ABSTAIN
    assert r_absent["abstain_by_side"] == {"LONG": True, "SHORT": True}
    assert r_absent["actionable_presets"] == []

    # Case 3: ORIGINAL_SYNTHETIC ENTRY fails closed even if calibration pin is supplied.
    syn_mtf = _build_5slot_mtf(
        (1, 1, 1, 1, 1),
        finality_source="original_synthetic_closed_bar_clock",
        source_prefix="original_synthetic",
    )
    syn_entry = _make_envelope(
        source_kind="ORIGINAL_SYNTHETIC",
        transfer_mode="MANUAL",
        side="BUY",
        event_disposition="ENTRY",
        alert_type="MEGA_TREND_MTF_UNANIMOUS",
        bar_slot=copy.deepcopy(syn_mtf["1m"]),
        mtf_bar_slots=syn_mtf,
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
    """Mega-trend 4-of-5 emits 0 presets; 5-of-5 qualified emits 1 paper preset; retry emits 0."""
    # 4-of-5 (1D opposes): MUST fail closed with 0 actionable presets on MEGA_TREND_MTF_UNANIMOUS.
    b_4of5 = _make_governed_entry_bundle(
        alert_type="MEGA_TREND_MTF_UNANIMOUS",
        votes=(1, 1, 1, 1, -1),
        long_qualified=1,
        short_qualified=0,
    )
    r_4of5 = _ingest_bundle(b_4of5, data_root=tmp_path)
    assert r_4of5["ok"] is False
    assert r_4of5["outcome"] == bridge.DECISION11_OUTCOME_UNANIMITY_NOT_SATISFIED
    assert r_4of5["reason"] == "FOUR_OF_FIVE_NOT_ACTIONABLE"
    assert r_4of5["mtf_inventory"]["four_of_five_observed"] is True
    assert r_4of5["mtf_inventory"]["four_of_five_actionable"] is False
    assert r_4of5["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path) == []

    # 5-of-5 + QUALIFIED LONG calibration + entitled LICENSED_LOCAL + governing row + fresh clock:
    b_5of5 = _make_governed_entry_bundle(
        alert_type="MEGA_TREND_MTF_UNANIMOUS",
        votes=(1, 1, 1, 1, 1),
        long_qualified=1,
        short_qualified=0,
    )
    r_5of5 = _ingest_bundle(b_5of5, data_root=tmp_path)
    assert r_5of5["ok"] is True
    assert r_5of5["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
    assert r_5of5["actionable_preset_emitted"] is True
    assert len(r_5of5["actionable_presets"]) == 1
    preset = r_5of5["actionable_presets"][0]
    assert preset["qty"] == 1
    assert preset["side"] == "BUY"
    assert preset["paper_only"] is True
    assert preset["semi_auto_confirmed"] is False
    assert preset["live_execution_enabled"] is False
    assert preset["event_id"] == b_5of5["envelope"]["event_id"]

    # Retry of the accepted ENTRY is idempotent (even with abstaining calibration) and emits 0.
    r_retry = _ingest_bundle(
        b_5of5,
        data_root=tmp_path,
        override_envelope=copy.deepcopy(b_5of5["envelope"]),
        pass_calibration=False,
    )
    assert r_retry["ok"] is True
    assert r_retry["outcome"] == bridge.DECISION11_OUTCOME_DUPLICATE
    assert r_retry["is_duplicate"] is True
    assert r_retry["actionable_presets"] == []
    assert r_retry["actionable_preset_emitted"] is False
    assert len(bridge.load_decision11_intake_receipts(data_root=tmp_path)) == 1
    assert len(bridge.load_decision11_intake_attempts(data_root=tmp_path)) == 3


def test_short_sell_qualified_entry_positive_and_wrong_side_calibration_abstain(
    tmp_path: Path,
) -> None:
    """SELL maps to SHORT calibration (-1 votes); LONG-only calibration abstains on SELL."""
    b_sell_abstain = _make_governed_entry_bundle(
        side="SELL",
        alert_type="MEGA_TREND_MTF_UNANIMOUS",
        votes=(-1, -1, -1, -1, -1),
        long_qualified=2,
        short_qualified=0,
    )
    r_abs = _ingest_bundle(b_sell_abstain, data_root=tmp_path / "abs")
    assert r_abs["ok"] is False
    assert r_abs["outcome"] == bridge.DECISION11_OUTCOME_CALIBRATION_ABSTAIN
    assert r_abs["calibration_side"] == "SHORT"
    assert r_abs["actionable_presets"] == []

    b_sell_ok = _make_governed_entry_bundle(
        side="SELL",
        alert_type="MEGA_TREND_MTF_UNANIMOUS",
        votes=(-1, -1, -1, -1, -1),
        long_qualified=0,
        short_qualified=1,
    )
    r_ok = _ingest_bundle(b_sell_ok, data_root=tmp_path / "ok")
    assert r_ok["ok"] is True
    assert r_ok["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
    assert r_ok["side"] == "SELL"
    assert r_ok["calibration_side"] == "SHORT"
    assert len(r_ok["actionable_presets"]) == 1
    assert r_ok["actionable_presets"][0]["side"] == "SELL"
    # R9 P1-10: ENTRY SELL without nested payload STILL checks borrow/SSR vs held scan/cand
    b_sell_noshort = _make_governed_entry_bundle(
        side="SELL",
        alert_type="MEGA_TREND_MTF_UNANIMOUS",
        votes=(-1, -1, -1, -1, -1),
        long_qualified=0,
        short_qualified=1,
    )
    _mutate_held_candidate(
        b_sell_noshort, lambda r: r.update({"shortable": False, "ssr_active": True})
    )
    r_noshort = _ingest_bundle(
        b_sell_noshort, data_root=tmp_path / "sell_noshort", use_scan_docs=True
    )
    assert (
        r_noshort["ok"] is False and "DECISION11_PRESET_ELIGIBILITY_FAILED" in r_noshort["reason"]
    )
    assert r_noshort["actionable_presets"] == []


def test_strict_schema_symbol_identity_scan_binding_and_isolated_root_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Extra keys, strict coercion, symbol/id conflict, scan_id mismatch, unset root fail closed."""
    extra_env = _make_envelope()
    extra_env["unexpected_extra"] = "nope"
    assert (
        bridge.ingest_decision11_intake_event(extra_env, data_root=tmp_path)["outcome"]
        == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    )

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

    sym_conflict = _make_envelope()
    sym_conflict["id"] = "AMD"
    assert (
        bridge.ingest_decision11_intake_event(sym_conflict, data_root=tmp_path)["outcome"]
        == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    )

    bad_scan = _make_envelope(scan_id="c" * 64 + "@" + GENERATED_AT_UTC)
    assert (
        bridge.ingest_decision11_intake_event(bad_scan, data_root=tmp_path)["outcome"]
        == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    )

    non_utc = _make_envelope()
    non_utc["generated_at_utc"] = "2026-12-03T10:00:05-05:00"
    assert (
        bridge.ingest_decision11_intake_event(non_utc, data_root=tmp_path)["outcome"]
        == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    )

    monkeypatch.delenv("TIER0_DATA_ROOT", raising=False)
    with pytest.raises(ValueError, match="TIER0_DATA_ROOT"):
        bridge.resolve_decision11_intake_db_path()


# --------------------------------------------------------------------------------------
# P1 #1: Authenticate ENTRY bar provenance against entitled acquisition & use-rights ref
# --------------------------------------------------------------------------------------


def test_p1_1_licensed_local_rejects_synthetic_bars_generator_seed_unjoined_source_and_missing_ref(
    tmp_path: Path,
) -> None:
    """Sentinel 498 P1 #1 counterexamples: synthetic bars/seed/unjoined/missing ref fail closed."""
    # 1a. Sentinel 498 exact counterexample: SIP + alpaca_sip declared while event bar & all 5
    #     voting bars explicitly name original_synthetic -> 0 presets, 0 receipts.
    b_syn_bars = _make_governed_entry_bundle()
    syn_mtf = _build_5slot_mtf(
        (1, 1, 1, 1, 1),
        finality_source="original_synthetic_closed_bar_clock",
        source_prefix="original_synthetic",
    )
    env_syn_bars = copy.deepcopy(b_syn_bars["envelope"])
    env_syn_bars["bar_slot"] = copy.deepcopy(syn_mtf["1m"])
    env_syn_bars["mtf_bar_slots"] = syn_mtf
    r_syn_bars = _ingest_bundle(
        b_syn_bars,
        data_root=tmp_path / "syn_bars",
        override_envelope=env_syn_bars,
    )
    assert r_syn_bars["ok"] is False
    assert r_syn_bars["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path / "syn_bars") == []

    # 1b. Synthetic generator & seed coexisting with LICENSED_LOCAL acquisition -> 0 presets.
    env_syn_gen = copy.deepcopy(b_syn_bars["envelope"])
    env_syn_gen["acquisition_evidence"]["synthetic_generator_id"] = "fake-gen-1"
    env_syn_gen["acquisition_evidence"]["synthetic_seed"] = 99
    r_syn_gen = _ingest_bundle(
        b_syn_bars,
        data_root=tmp_path / "syn_gen",
        override_envelope=env_syn_gen,
    )
    assert r_syn_gen["ok"] is False
    assert r_syn_gen["outcome"] == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    assert r_syn_gen["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path / "syn_gen") == []

    # 1c. Mock/fixture/simulated origin in any voting bar under LICENSED_LOCAL -> 0 presets.
    for bad_origin in ("fixture_bar_clock", "mock_bar_close", "simulated_exchange_close"):
        env_bad_orig = copy.deepcopy(b_syn_bars["envelope"])
        env_bad_orig["mtf_bar_slots"]["5m"]["producer_finality"]["finality_source"] = bad_origin
        r_bad = _ingest_bundle(
            b_syn_bars,
            data_root=tmp_path / f"orig_{bad_origin}",
            override_envelope=env_bad_orig,
        )
        assert r_bad["ok"] is False, bad_origin
        assert r_bad["actionable_presets"] == [], bad_origin
        assert (
            bridge.load_decision11_intake_receipts(data_root=tmp_path / f"orig_{bad_origin}") == []
        )

    # 1d. Unjoined primary source: declares sip/alpaca_sip, bar comes from alpaca_iex -> 0 presets.
    b_unjoined = _make_governed_entry_bundle(
        market_data_feed="sip",
        feed_sources=["alpaca_sip"],
        source_prefix="alpaca_iex",
    )
    r_unjoined = _ingest_bundle(b_unjoined, data_root=tmp_path / "unjoined")
    assert r_unjoined["ok"] is False
    assert r_unjoined["outcome"] == bridge.DECISION11_OUTCOME_UNENTITLED_ENTRY
    assert "NOT_JOINED_TO_ENTITLED_ACQUISITION" in (r_unjoined["reason"] or "")
    assert r_unjoined["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path / "unjoined") == []

    # 1e. Missing explicit non-synthetic entitlement_ref / use_rights_ref on ENTRY -> 0 presets.
    b_no_ref = _make_governed_entry_bundle(entitlement_ref=None, use_rights_ref=None)
    r_no_ref = _ingest_bundle(b_no_ref, data_root=tmp_path / "no_ref")
    assert r_no_ref["ok"] is False
    assert r_no_ref["outcome"] == bridge.DECISION11_OUTCOME_UNENTITLED_ENTRY
    assert "USE_RIGHTS_OR_ENTITLEMENT_REF" in (r_no_ref["reason"] or "")
    assert r_no_ref["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path / "no_ref") == []

    # 1f. Synthetic or self-asserted use_rights_ref rejected -> 0 presets.
    for bad_ref in ("self_asserted", "synthetic-license-01", "mock-entitlement", "none"):
        env_bad_ref = copy.deepcopy(b_no_ref["envelope"])
        env_bad_ref["acquisition_evidence"]["use_rights_ref"] = bad_ref
        r_ref = _ingest_bundle(
            b_no_ref,
            data_root=tmp_path / f"bad_ref_{bad_ref}",
            override_envelope=env_bad_ref,
        )
        assert r_ref["ok"] is False, bad_ref
        assert r_ref["actionable_presets"] == [], bad_ref

    # 1g. Positive BOATS ENTRY with explicit use_rights_ref and joined alpaca_boats bars -> 1.
    b_boats = _make_governed_entry_bundle(
        market_data_feed="boats",
        feed_sources=["alpaca_boats"],
        entitlement_ref=None,
        use_rights_ref=BOATS_ENTITLEMENT_REF,
        source_prefix="alpaca_boats",
        paper_route="ALPACA_PAPER_200",
        lane_profile="ALPACA_PA2",
    )
    r_boats = _ingest_bundle(b_boats, data_root=tmp_path / "boats_ok")
    assert r_boats["ok"] is True
    assert r_boats["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
    assert len(r_boats["actionable_presets"]) == 1


# --------------------------------------------------------------------------------------
# P1 #2: Consume governing shared ranking gate row (eligible=True, disarmed=False)
# --------------------------------------------------------------------------------------


def test_p1_2_disarmed_ineligible_missing_or_mismatched_governing_row_fails_closed(
    tmp_path: Path,
) -> None:
    """Sentinel 498 P1 #2 counterexamples: disarmed/ineligible/absent governing row -> 0 presets."""
    # 2a. Disarmed symbol (disarmed=True, in disarmed_symbols_union) -> 0 presets, 0 receipts.
    b_disarmed = _make_governed_entry_bundle(extreme_mover_eligible=True, disarmed=True)
    assert b_disarmed["shared_gate"]["rows"][0]["disarmed"] is True
    assert b_disarmed["shared_gate"]["rows"][0]["eligible"] is False
    r_disarmed = _ingest_bundle(b_disarmed, data_root=tmp_path / "disarmed")
    assert r_disarmed["ok"] is False
    assert r_disarmed["outcome"] == bridge.DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE
    assert "GOVERNING_ROW_DISARMED" in (r_disarmed["reason"] or "")
    assert r_disarmed["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path / "disarmed") == []

    # 2b. Canonically ineligible symbol (extreme_mover_eligible=False, disarmed=False) -> 0 presets.
    b_ineligible = _make_governed_entry_bundle(extreme_mover_eligible=False, disarmed=False)
    assert b_ineligible["shared_gate"]["rows"][0]["disarmed"] is False
    assert b_ineligible["shared_gate"]["rows"][0]["eligible"] is False
    r_ineligible = _ingest_bundle(b_ineligible, data_root=tmp_path / "ineligible")
    assert r_ineligible["ok"] is False
    assert r_ineligible["outcome"] == bridge.DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE
    assert "GOVERNING_ROW_INELIGIBLE" in (r_ineligible["reason"] or "")
    assert r_ineligible["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path / "ineligible") == []

    # 2c. Omitting both shared_ranking_gate and ranking_doc on ENTRY -> 0 presets, 0 receipts.
    b_ok = _make_governed_entry_bundle()
    r_missing_gate = bridge.ingest_decision11_intake_event(
        b_ok["envelope"],
        data_root=tmp_path / "missing_gate",
        calibration_pin=b_ok["cal_pin"],
        calibration_raw_bytes=b_ok["cal_bytes"],
        calibration_expected_sha256=b_ok["cal_sha"],
        receiver_clock_evidence=b_ok["recv_clock"],
    )
    assert r_missing_gate["ok"] is False
    assert r_missing_gate["outcome"] == bridge.DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE
    assert r_missing_gate["reason"] == "ENTRY_REQUIRES_GOVERNING_SHARED_RANKING_GATE"
    assert r_missing_gate["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path / "missing_gate") == []

    # 2d. Governing gate from a different scan_id -> 0 presets, 0 receipts.
    other_b = _make_governed_entry_bundle(generated_at_utc="2026-12-03T15:00:09+00:00")
    r_wrong_scan = _ingest_bundle(
        b_ok,
        data_root=tmp_path / "wrong_scan",
        override_shared_gate=other_b["shared_gate"],
    )
    assert r_wrong_scan["ok"] is False
    assert r_wrong_scan["outcome"] == bridge.DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE
    assert r_wrong_scan["reason"] == "GOVERNING_SCAN_ID_MISMATCH"
    assert r_wrong_scan["actionable_presets"] == []

    # 2e. Positive control via direct ranking_doc + movers_doc evaluation inside bridge -> 1 preset.
    r_direct = _ingest_bundle(b_ok, data_root=tmp_path / "direct_ok", use_scan_docs=True)
    assert r_direct["ok"] is True
    assert r_direct["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
    assert r_direct["governing_row"]["eligible"] is True
    assert r_direct["governing_row"]["disarmed"] is False
    assert len(r_direct["actionable_presets"]) == 1


# --------------------------------------------------------------------------------------
# P1 #3: Enforce receipt-time freshness & closed-at-receipt check for ENTRY
# --------------------------------------------------------------------------------------


def test_p1_3_receipt_time_freshness_boundaries_and_unclosed_bar_at_receipt_fail_closed(
    tmp_path: Path,
) -> None:
    """Sentinel 498 P1 #3 counterexamples: 16:00-at-15:59, -1us future, 180s, 86400s, unverified."""
    # 3a. 16:00:00 bar submitted at 15:59:00 even with forged generated_at_utc=16:00:05 -> REJECTED.
    b_unclosed = _make_governed_entry_bundle(
        generated_at_utc="2026-12-03T16:00:05+00:00",
        bar_close_utc="2026-12-03T16:00:00+00:00",
        age_us=5_000_000,
    )
    # Receiver clock is at 15:59:00 (60s before the 16:00 bar even closes!).
    _, recv_1559 = _make_same_boot_clocks(
        generated_at_utc="2026-12-03T16:00:05+00:00",
        age_us=-65_000_000,
        receiver_wall_override_utc="2026-12-03T15:59:00+00:00",
    )
    r_unclosed = _ingest_bundle(
        b_unclosed,
        data_root=tmp_path / "unclosed_1559",
        override_recv_clock=recv_1559,
    )
    assert r_unclosed["ok"] is False
    assert r_unclosed["outcome"] == bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED
    assert r_unclosed["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path / "unclosed_1559") == []

    # 3b. Scan -1 us into the future -> REJECTED.
    b_fresh = _make_governed_entry_bundle(age_us=5_000_000, resolution_us=0)
    _, recv_future_1us = _make_same_boot_clocks(
        generated_at_utc=GENERATED_AT_UTC,
        age_us=-1,
        resolution_us=0,
    )
    r_future = _ingest_bundle(
        b_fresh,
        data_root=tmp_path / "future_1us",
        override_recv_clock=recv_future_1us,
    )
    assert r_future["ok"] is False
    assert r_future["outcome"] == bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED
    assert r_future["actionable_presets"] == []

    # 3c. Scan aged exactly 180 seconds (180_000_000 us) -> REJECTED.
    _, recv_180s = _make_same_boot_clocks(
        generated_at_utc=GENERATED_AT_UTC,
        age_us=180_000_000,
        resolution_us=0,
    )
    r_180s = _ingest_bundle(
        b_fresh,
        data_root=tmp_path / "stale_180s",
        override_recv_clock=recv_180s,
    )
    assert r_180s["ok"] is False
    assert r_180s["outcome"] == bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED
    assert rc.UNAVAILABLE_STALE in (r_180s["reason"] or "")
    assert r_180s["actionable_presets"] == []

    # 3d. Scan aged 86,400 seconds (24 hours) -> REJECTED.
    _, recv_86400s = _make_same_boot_clocks(
        generated_at_utc=GENERATED_AT_UTC,
        age_us=86_400_000_000,
        resolution_us=0,
    )
    r_86400s = _ingest_bundle(
        b_fresh,
        data_root=tmp_path / "stale_86400s",
        override_recv_clock=recv_86400s,
    )
    assert r_86400s["ok"] is False
    assert r_86400s["outcome"] == bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED
    assert rc.UNAVAILABLE_STALE in (r_86400s["reason"] or "")
    assert r_86400s["actionable_presets"] == []

    # 3e. Non-comparable clocks (different boot_id, no offset_evidence) -> REJECTED.
    _, recv_other_boot = _make_same_boot_clocks(
        generated_at_utc=GENERATED_AT_UTC,
        age_us=5_000_000,
        boot_id="99999999-8888-7777-6666-555555555555",
    )
    r_unverified = _ingest_bundle(
        b_fresh,
        data_root=tmp_path / "unverified_clock",
        override_recv_clock=recv_other_boot,
    )
    assert r_unverified["ok"] is False
    assert r_unverified["outcome"] == bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED
    assert rc.UNAVAILABLE_CLOCK_UNVERIFIED in (r_unverified["reason"] or "")
    assert r_unverified["actionable_presets"] == []

    # 3f. No retained producer scan_clock_evidence on ENTRY (and none incoming) -> REJECTED.
    env_no_clock = copy.deepcopy(b_fresh["envelope"])
    env_no_clock.pop("scan_clock_evidence")
    r_no_clock = _ingest_bundle(
        b_fresh,
        data_root=tmp_path / "no_clock",
        override_envelope=env_no_clock,
        pass_retained_clock=False,
    )
    assert r_no_clock["ok"] is False
    assert r_no_clock["outcome"] == bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED
    assert r_no_clock["reason"] == "RECEIPT_FRESHNESS_SCAN_CLOCK_MISSING"
    assert r_no_clock["actionable_presets"] == []

    # 3g. Positive boundary control: 179.999999s (< 180s) with 0 resolution -> ACCEPTED (1 preset).
    _, recv_179_999999 = _make_same_boot_clocks(
        generated_at_utc=GENERATED_AT_UTC,
        age_us=179_999_999,
        resolution_us=0,
    )
    r_edge_ok = _ingest_bundle(
        b_fresh,
        data_root=tmp_path / "edge_ok",
        override_recv_clock=recv_179_999999,
    )
    assert r_edge_ok["ok"] is True
    assert r_edge_ok["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
    assert r_edge_ok["receipt_freshness"]["verdict"] == rc.FRESHNESS_AVAILABLE
    assert len(r_edge_ok["actionable_presets"]) == 1

    # 3h. Positive cross-clock control with measured paired two-way ClockOffsetEvidence -> ACCEPTED.
    offset_ev = rc.ClockOffsetEvidence(
        bound_evidence_kind=rc.BOUND_KIND_PAIRED_TWO_WAY_EXCHANGE,
        bound_provenance="ptp-two-way-paired-exchange",
        bound_record_sha256="f" * 64,
        measurement_start_utc="2026-12-03T14:55:00+00:00",
        measurement_end_utc="2026-12-03T14:55:01+00:00",
        bound_valid_from_utc="2026-12-03T14:55:00+00:00",
        bound_valid_until_utc="2026-12-03T15:10:00+00:00",
        bound_validity_clock="observer_wall_utc",
        includes_drift_and_resolution=True,
        offset_lo_us=-500,
        offset_hi_us=500,
    )
    r_xclock = bridge.ingest_decision11_intake_event(
        b_fresh["envelope"],
        data_root=tmp_path / "xclock_ok",
        shared_ranking_gate=b_fresh["shared_gate"],
        calibration_pin=b_fresh["cal_pin"],
        calibration_raw_bytes=b_fresh["cal_bytes"],
        calibration_expected_sha256=b_fresh["cal_sha"],
        receiver_clock_evidence=recv_other_boot,
        clock_offset_evidence=offset_ev,
        scan_clock_evidence=b_fresh["scan_clock"],
        candidate=b_fresh["candidate"],
        retained_acquisition_evidence=b_fresh["retained_acq"],
        historical_replay=True,
    )
    assert r_xclock["ok"] is True
    assert r_xclock["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
    assert r_xclock["receipt_freshness"]["verdict"] == rc.FRESHNESS_AVAILABLE
    assert len(r_xclock["actionable_presets"]) == 1


# --------------------------------------------------------------------------------------
# P1 #4 & P1 #5: BUY/SELL 1-to-1 event_id join with publisher.py + scoped triggers
# --------------------------------------------------------------------------------------


def test_p1_4_pinned_buy_event_id_vectors_and_long_short_rejection(
    tmp_path: Path,
) -> None:
    """Verify pinned BUY vectors match ranking_contract and LONG/SHORT side values are rejected."""
    # Pinned vectors from test_stage400_ranking_contract_and_scanner_clock.py:125
    syna_close_ms = 1799161200000
    syna_close_utc = datetime.fromtimestamp(syna_close_ms / 1000, tz=UTC).isoformat()
    syna_gen_utc = (
        datetime.fromtimestamp(syna_close_ms / 1000, tz=UTC) + timedelta(seconds=5)
    ).isoformat()
    syna_scan_id = rc.build_scan_id(syna_gen_utc, SCAN_DIGEST)
    syna_bar = _closed_intraday_slot(
        symbol="SYNA",
        interval="1m",
        bar_close_utc=syna_close_utc,
        scan_id=syna_scan_id,
        vote=1,
        finality_source="original_synthetic_closed_bar_clock",
        source_ref=f"original_synthetic:bar:SYNA:1m:{syna_close_utc}",
    )
    diag_env = _make_envelope(
        symbol="SYNA",
        side="BUY",
        event_disposition="DIAGNOSTIC",
        alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
        bar_timeframe="1m",
        generated_at_utc=syna_gen_utc,
        bar_close_utc=syna_close_utc,
        bar_close_utc_ms=syna_close_ms,
        bar_slot=syna_bar,
    )
    assert (
        diag_env["event_id"] == "97d6cf2915b2be9233d25d687bbd54801a0f94d165ff4efcf7e52f265226e4f3"
    )
    res_diag = bridge.ingest_decision11_intake_event(diag_env, data_root=tmp_path / "vec_diag")
    assert res_diag["ok"] is True
    assert (
        res_diag["event_id"] == "97d6cf2915b2be9233d25d687bbd54801a0f94d165ff4efcf7e52f265226e4f3"
    )

    # Non-canonical LONG / SHORT side must be rejected (zero divergent second hashes!).
    for legacy_side in ("LONG", "SHORT"):
        bad_env = _make_envelope(side="BUY")
        bad_env["side"] = legacy_side
        bad_env["event_id"] = rc.compute_tv_alert_event_id(
            alert_type=bad_env["alert_type"],
            symbol=bad_env["symbol"],
            side=legacy_side,
            bar_timeframe=bad_env["bar_timeframe"],
            bar_close_utc_ms=bad_env["bar_close_utc_ms"],
            event_disposition=bad_env["event_disposition"],
        )
        res_bad = bridge.ingest_decision11_intake_event(
            bad_env, data_root=tmp_path / f"legacy_{legacy_side}"
        )
        assert res_bad["ok"] is False
        assert res_bad["outcome"] == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
        assert res_bad["actionable_presets"] == []
        assert (
            bridge.load_decision11_intake_receipts(data_root=tmp_path / f"legacy_{legacy_side}")
            == []
        )


def test_p1_4_and_p1_5_exact_publisher_preview_event_id_join_and_non_mega_trigger_dispatch(
    tmp_path: Path,
) -> None:
    """Direct 1-to-1 join with publisher.ranked_preview + P1 #5 scoped unanimity & triggers."""
    # (a) Eligible, entitled, LONG-qualified EARLY_EXTREME_VOL_BREAKPOINT on 4 agreeing votes
    #     with verified trigger -> ACCEPTED (1 preset) and IDENTICAL event_id to publisher.py!
    b_vol_4of5 = _make_governed_entry_bundle(
        symbol="NVDA",
        side="BUY",
        alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
        votes=(1, 1, 1, 1, -1),
        long_qualified=1,
        short_qualified=0,
        volume_breakpoint_trigger=True,
        paper_route="IBKR_PAPER_4002",
        lane_profile="IBKR_DU_4002",
    )
    meta_row_4of5 = tv_pub._meta_row(
        b_vol_4of5["shared_gate"]["rows"][0],
        b_vol_4of5["candidate"],
        None,
    )
    pub_preview_vol = tv_pub.ranked_preview(
        b_vol_4of5["candidate"],
        meta_row_4of5,
        alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
        disposition="ENTRY",
        session="RTH",
        venue="IBKR",
        profile="IBKR_PAPER_4002",
        macro=0,
        compute_event_id=rc.compute_tv_alert_event_id,
    )
    assert pub_preview_vol is not None

    adapted_env = bridge.build_decision11_intake_envelope_from_publisher_preview(
        pub_preview_vol,
        acquisition_evidence=b_vol_4of5["envelope"]["acquisition_evidence"],
        generated_at_utc=GENERATED_AT_UTC,
        scan_code_digest=SCAN_DIGEST,
        bar_slot=copy.deepcopy(b_vol_4of5["mtf"]["1m"]),
        mtf_bar_slots=b_vol_4of5["mtf"],
        scan_clock_evidence=b_vol_4of5["scan_clock"],
        lane_profile="IBKR_DU_4002",
        candidate=b_vol_4of5["candidate"],
    )
    assert adapted_env["event_id"] == pub_preview_vol["event_id"]
    assert adapted_env["event_id"] == b_vol_4of5["envelope"]["event_id"]

    r_vol_ok = _ingest_bundle(
        b_vol_4of5,
        data_root=tmp_path / "vol_4of5_ok",
        override_envelope=adapted_env,
        use_scan_docs=True,
    )
    assert r_vol_ok["ok"] is True
    assert r_vol_ok["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
    assert r_vol_ok["event_id"] == pub_preview_vol["event_id"]
    assert r_vol_ok["receipt"]["event_id"] == pub_preview_vol["event_id"]
    assert len(r_vol_ok["actionable_presets"]) == 1
    assert r_vol_ok["actionable_presets"][0]["event_id"] == pub_preview_vol["event_id"]

    # (b) EARLY_EXTREME_VOL_BREAKPOINT with 5 agreeing votes and trigger=False -> REJECTED (0).
    b_vol_false_5of5 = _make_governed_entry_bundle(
        symbol="NVDA",
        side="BUY",
        alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
        votes=(1, 1, 1, 1, 1),
        long_qualified=1,
        short_qualified=0,
        volume_breakpoint_trigger=False,
    )
    meta_row_5of5 = tv_pub._meta_row(
        b_vol_false_5of5["shared_gate"]["rows"][0],
        b_vol_false_5of5["candidate"],
        None,
    )
    assert (
        tv_pub.ranked_preview(
            b_vol_false_5of5["candidate"],
            meta_row_5of5,
            alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
            disposition="ENTRY",
            session="RTH",
            venue="ALPACA",
            profile="ALPACA_PAPER_1000",
            macro=0,
            compute_event_id=rc.compute_tv_alert_event_id,
        )
        is None
    )
    r_vol_false = _ingest_bundle(
        b_vol_false_5of5,
        data_root=tmp_path / "vol_false_5of5",
        use_scan_docs=True,
    )
    assert r_vol_false["ok"] is False
    assert r_vol_false["outcome"] == bridge.DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED
    assert r_vol_false["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path / "vol_false_5of5") == []

    # (c) Unknown alert_type on ENTRY -> REJECTED (0 presets, 0 receipts).
    b_unknown = _make_governed_entry_bundle(
        alert_type="UNKNOWN_CUSTOM_ENTRY_RULE",
        votes=(1, 1, 1, 1, 1),
        long_qualified=1,
    )
    r_unknown = _ingest_bundle(b_unknown, data_root=tmp_path / "unknown_type")
    assert r_unknown["ok"] is False
    assert r_unknown["outcome"] == bridge.DECISION11_OUTCOME_UNRECOGNIZED_ENTRY_TYPE
    assert r_unknown["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path / "unknown_type") == []

    # (d) MEGA_TREND_MTF_UNANIMOUS on 5 votes matches publisher.py preview event_id 1-to-1!
    b_mega_5 = _make_governed_entry_bundle(
        symbol="NVDA",
        side="BUY",
        alert_type="MEGA_TREND_MTF_UNANIMOUS",
        votes=(1, 1, 1, 1, 1),
        long_qualified=1,
        paper_route="ALPACA_PAPER_1000",
        lane_profile="ALPACA_PA1",
    )
    meta_mega = tv_pub._meta_row(
        b_mega_5["shared_gate"]["rows"][0],
        b_mega_5["candidate"],
        None,
    )
    pub_preview_mega = tv_pub.ranked_preview(
        b_mega_5["candidate"],
        meta_mega,
        alert_type="MEGA_TREND_MTF_UNANIMOUS",
        disposition="ENTRY",
        session="RTH",
        venue="ALPACA",
        profile="ALPACA_PAPER_1000",
        macro=0,
        compute_event_id=rc.compute_tv_alert_event_id,
    )
    assert pub_preview_mega is not None
    adapted_mega = bridge.build_decision11_intake_envelope_from_publisher_preview(
        pub_preview_mega,
        acquisition_evidence=b_mega_5["envelope"]["acquisition_evidence"],
        generated_at_utc=GENERATED_AT_UTC,
        scan_code_digest=SCAN_DIGEST,
        bar_slot=copy.deepcopy(b_mega_5["mtf"]["1m"]),
        mtf_bar_slots=b_mega_5["mtf"],
        scan_clock_evidence=b_mega_5["scan_clock"],
        lane_profile="ALPACA_PA1",
    )
    assert adapted_mega["event_id"] == pub_preview_mega["event_id"]
    r_mega_ok = _ingest_bundle(
        b_mega_5,
        data_root=tmp_path / "mega_5_ok",
        override_envelope=adapted_mega,
        use_scan_docs=True,
    )
    assert r_mega_ok["ok"] is True
    assert r_mega_ok["event_id"] == pub_preview_mega["event_id"]
    assert len(r_mega_ok["actionable_presets"]) == 1

    # (e) Other recognized non-mega types: DECISIVE_REVERSAL & APPROACHING_REVERSAL_EARLY_WARN.
    b_rev_ok = _make_governed_entry_bundle(
        alert_type="DECISIVE_REVERSAL_RECONCILE_AUTO_REVERSE",
        votes=(1, 1, 1, 1, -1),
        long_qualified=1,
        reversal_stage="AT_DECISIVE_REVERSAL",
    )
    r_rev_ok = _ingest_bundle(b_rev_ok, data_root=tmp_path / "rev_ok", use_scan_docs=True)
    assert r_rev_ok["ok"] is True
    assert len(r_rev_ok["actionable_presets"]) == 1

    b_rev_bad = _make_governed_entry_bundle(
        alert_type="DECISIVE_REVERSAL_RECONCILE_AUTO_REVERSE",
        votes=(1, 1, 1, 1, 1),
        long_qualified=1,
        reversal_stage="APPROACHING_REVERSAL_POINT",
    )
    r_rev_bad = _ingest_bundle(b_rev_bad, data_root=tmp_path / "rev_bad", use_scan_docs=True)
    assert r_rev_bad["ok"] is False
    assert r_rev_bad["outcome"] == bridge.DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED
    assert r_rev_bad["actionable_presets"] == []

    b_warn_ok = _make_governed_entry_bundle(
        alert_type="APPROACHING_REVERSAL_EARLY_WARN",
        votes=(1, -1, 1, 1, -1),
        long_qualified=1,
        reversal_stage="APPROACHING_REVERSAL_POINT",
    )
    r_warn_ok = _ingest_bundle(b_warn_ok, data_root=tmp_path / "warn_ok", use_scan_docs=True)
    assert r_warn_ok["ok"] is True
    assert len(r_warn_ok["actionable_presets"]) == 1

    # (f) Tampered nested publisher wire (mismatched side or forbidden annotation) fails closed.
    bad_wire_env = copy.deepcopy(adapted_mega)
    bad_wire_env["payload"]["calibrated_category"] = "EARLY_EXTREME_VOL_BREAKPOINT"
    r_bad_wire = _ingest_bundle(
        b_mega_5,
        data_root=tmp_path / "bad_wire",
        override_envelope=bad_wire_env,
    )
    assert r_bad_wire["ok"] is False
    assert r_bad_wire["outcome"] == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    assert r_bad_wire["actionable_presets"] == []


# --------------------------------------------------------------------------------------
# P1 #6: Single attributable vote & source consistency between target bar & mtf_bar_slots
# --------------------------------------------------------------------------------------


def test_p1_6_contradictory_target_bar_and_mtf_slot_copy_fails_closed(
    tmp_path: Path,
) -> None:
    """Sentinel 498 P1 #6 counterexample: target 1m vote=-1 vs mtf_bar_slots['1m'] vote=+1."""
    b_mega = _make_governed_entry_bundle(
        side="BUY",
        alert_type="MEGA_TREND_MTF_UNANIMOUS",
        votes=(1, 1, 1, 1, 1),
        long_qualified=1,
    )

    # 6a. Exact Sentinel 498 counterexample: target 1m vote = -1, mtf_bar_slots['1m'] vote = +1.
    env_vote_conflict = copy.deepcopy(b_mega["envelope"])
    env_vote_conflict["bar_slot"]["vote"] = -1
    assert env_vote_conflict["mtf_bar_slots"]["1m"]["vote"] == 1
    r_vote = _ingest_bundle(
        b_mega,
        data_root=tmp_path / "vote_conflict",
        override_envelope=env_vote_conflict,
    )
    assert r_vote["ok"] is False
    assert r_vote["outcome"] == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    assert "vote" in (r_vote["reason"] or "").lower()
    assert r_vote["actionable_presets"] == []
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path / "vote_conflict") == []

    # 6b. Conflicting finality_source between bar_slot and mtf_bar_slots['1m'] -> REJECTED.
    env_fsrc_conflict = copy.deepcopy(b_mega["envelope"])
    env_fsrc_conflict["bar_slot"]["producer_finality"]["finality_source"] = "alpaca_sip_alt_clock"
    r_fsrc = _ingest_bundle(
        b_mega,
        data_root=tmp_path / "fsrc_conflict",
        override_envelope=env_fsrc_conflict,
    )
    assert r_fsrc["ok"] is False
    assert r_fsrc["outcome"] == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    assert "finality_source" in (r_fsrc["reason"] or "")
    assert r_fsrc["actionable_presets"] == []

    # 6c. Conflicting source_ref between bar_slot and mtf_bar_slots['1m'] -> REJECTED.
    env_ref_conflict = copy.deepcopy(b_mega["envelope"])
    env_ref_conflict["bar_slot"]["source_ref"] = f"alpaca_sip:bar:NVDA:1m:alt:{BAR_CLOSE_1M_UTC}"
    r_ref = _ingest_bundle(
        b_mega,
        data_root=tmp_path / "ref_conflict",
        override_envelope=env_ref_conflict,
    )
    assert r_ref["ok"] is False
    assert r_ref["outcome"] == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    assert "source_ref" in (r_ref["reason"] or "")
    assert r_ref["actionable_presets"] == []

    # 6d. Target 1m closed while mtf_bar_slots['1m'] is FORMING -> REJECTED.
    env_state_conflict = copy.deepcopy(b_mega["envelope"])
    env_state_conflict["mtf_bar_slots"]["1m"]["bar_state"] = "FORMING"
    env_state_conflict["mtf_bar_slots"]["1m"]["bar_complete"] = False
    r_state = _ingest_bundle(
        b_mega,
        data_root=tmp_path / "state_conflict",
        override_envelope=env_state_conflict,
    )
    assert r_state["ok"] is False
    assert r_state["outcome"] == bridge.DECISION11_OUTCOME_INVALID_ENVELOPE
    assert r_state["actionable_presets"] == []


# --------------------------------------------------------------------------------------
# Round 3: Sentinel 498 Round-2 five remaining P1s at the durable receipt boundary.
#
# Each counterexample below is a builder returning ``(result, data_root)`` so the same
# scenarios drive the regression tests and any before/after witness run. Every one must
# end with zero presets, zero first receipts and exactly one rejected durable attempt.
# --------------------------------------------------------------------------------------

_VOL = "EARLY_EXTREME_VOL_BREAKPOINT"
_DECISIVE = "DECISIVE_REVERSAL_RECONCILE_AUTO_REVERSE"
_APPROACHING = "APPROACHING_REVERSAL_EARLY_WARN"
_MEGA = "MEGA_TREND_MTF_UNANIMOUS"
_FIN_REF_A = f"alpaca_sip:finality-receipt:NVDA:1m:{BAR_CLOSE_1M_UTC}:A"
_FIN_REF_B = f"alpaca_sip:finality-receipt:NVDA:1m:{BAR_CLOSE_1M_UTC}:B"


def _set_bar_refs(slots: list[dict[str, Any]], key: str, value: str) -> None:
    for slot in slots:
        slot["producer_finality"][key] = value


def _incoming_bar_slots(env: dict[str, Any]) -> list[dict[str, Any]]:
    slots = [env["bar_slot"]]
    if env.get("one_minute_bar_slot") is not None:
        slots.append(env["one_minute_bar_slot"])
    slots.extend((env.get("mtf_bar_slots") or {}).values())
    return slots


def _held_bar_slots(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    rows = (
        bundle["candidate"],
        *bundle["ranking_doc"]["top_candidates"],
        *bundle["movers_doc"]["entries"],
        *bundle["movers_doc"]["grand_market_ranking"]["top_candidates"],
    )
    return [slot for row in rows for slot in row["mtf_bar_slots"].values()]


# ---- P1 #1: counted primary & use-rights reference vs retained producer evidence ----


def _ce_p1_1_agreement_b_vs_held_a(root: Path, *, use_docs: bool) -> tuple[dict[str, Any], Path]:
    """Held scan and each held bar attest agreement A; envelope and its bars declare B."""
    b = _make_governed_entry_bundle(
        entitlement_ref=OTHER_ENTITLEMENT_REF, held_entitlement_ref=ENTITLEMENT_REF
    )
    _set_bar_refs(_held_bar_slots(b), "entitlement_ref", ENTITLEMENT_REF)
    _recompute_shared_gate(b)
    env = copy.deepcopy(b["envelope"])
    _set_bar_refs(_incoming_bar_slots(env), "entitlement_ref", OTHER_ENTITLEMENT_REF)
    return _ingest_bundle(b, data_root=root, override_envelope=env, use_scan_docs=use_docs), root


def _ce_p1_1_held_ref_absent(root: Path, *, use_docs: bool) -> tuple[dict[str, Any], Path]:
    """Incoming declares agreement A; retained producer evidence carries no rights reference."""
    b = _make_governed_entry_bundle(held_entitlement_ref=None, held_use_rights_ref=None)
    return _ingest_bundle(b, data_root=root, use_scan_docs=use_docs), root


def _ce_p1_1_held_ref_conflict(root: Path) -> tuple[dict[str, Any], Path]:
    """Held movers attest agreement A while the held ranking attests agreement B."""
    b = _make_governed_entry_bundle()
    b["ranking_doc"]["entitlement_ref"] = OTHER_ENTITLEMENT_REF
    _recompute_shared_gate(b)
    return _ingest_bundle(b, data_root=root, use_scan_docs=True), root


def _ce_p1_1_delayed_sip(
    root: Path, *, incoming_sources: list[str], use_docs: bool
) -> tuple[dict[str, Any], Path]:
    """Held delayed_sip scan names only alpaca_delayed_sip; incoming bars name alpaca_sip."""
    b = _make_governed_entry_bundle(
        market_data_feed="delayed_sip",
        feed_sources=incoming_sources,
        held_feed_sources=["alpaca_delayed_sip"],
        source_prefix="alpaca_sip",
    )
    return _ingest_bundle(b, data_root=root, use_scan_docs=use_docs), root


# ---- P1 #2: retained governing target must be affirmatively CLOSED ----


def _ce_p1_2_retained_target_not_closed(
    root: Path, *, how: str, use_docs: bool
) -> tuple[dict[str, Any], Path]:
    """Ordinary non-mega volume ENTRY, no mtf_bar_slots; retained target minute not closed."""
    b = _make_governed_entry_bundle(
        alert_type=_VOL, votes=(1, 1, 1, 1, -1), volume_breakpoint_trigger=True
    )
    if how == "FORMING":
        _mutate_held_candidate(
            b,
            lambda row: row["mtf_bar_slots"]["1m"].update(bar_state="FORMING", bar_complete=False),
        )
    else:
        _mutate_held_candidate(b, lambda row: row["mtf_bar_slots"].pop("1m"))
    env = copy.deepcopy(b["envelope"])
    env.pop("mtf_bar_slots")
    return _ingest_bundle(b, data_root=root, override_envelope=env, use_scan_docs=use_docs), root


# ---- P1 #3: cached gate freshness bound to the retained producer clock ----


def _ce_p1_3_cached_clock(root: Path, *, retained: str | None) -> tuple[dict[str, Any], Path]:
    """Cached gate evaluated on producer clock A; incoming sample and receiver on clock B."""
    b = _make_governed_entry_bundle()  # held scan + cached gate on clock A (BOOT_ID)
    scan_b, recv_b = _make_same_boot_clocks(boot_id=OTHER_BOOT_ID)
    env = copy.deepcopy(b["envelope"])
    env["scan_clock_evidence"] = scan_b
    return (
        _ingest_bundle(
            b,
            data_root=root,
            override_envelope=env,
            override_recv_clock=recv_b,
            pass_retained_clock=retained is not None,
            override_retained_clock=scan_b if retained == "B" else None,
        ),
        root,
    )


# ---- P1 #4: trigger and direction from the same retained canonical candidate ----

_TRIGGER_KEY: dict[str, str] = {
    _VOL: "volume_breakpoint",
    _DECISIVE: "reversal_convergence",
    _APPROACHING: "reversal_convergence",
}


def _directional_bundle(alert_type: str, side: str) -> dict[str, Any]:
    sign = 1 if side == "BUY" else -1
    votes: tuple[int, int, int, int, int] = (
        (sign, sign, sign, sign, sign) if alert_type == _MEGA else (sign, sign, sign, sign, -sign)
    )
    stage = {
        _DECISIVE: "AT_DECISIVE_REVERSAL",
        _APPROACHING: "APPROACHING_REVERSAL_POINT",
    }.get(alert_type, "NONE")
    return _make_governed_entry_bundle(
        side=side,
        alert_type=alert_type,
        votes=votes,
        long_qualified=1 if side == "BUY" else 0,
        short_qualified=1 if side == "SELL" else 0,
        volume_breakpoint_trigger=alert_type == _VOL,
        reversal_stage=stage,
    )


def _ce_p1_4_retained_trigger_missing(
    root: Path, *, alert_type: str, use_docs: bool
) -> tuple[dict[str, Any], Path]:
    """Retained candidate lacks the trigger sub-object; incoming envelope claims it True."""
    b = _directional_bundle(alert_type, "BUY")
    assert b["envelope"]["trigger_evidence"] is not None
    _mutate_held_candidate(b, lambda row: row.pop(_TRIGGER_KEY[alert_type]))
    return _ingest_bundle(b, data_root=root, use_scan_docs=use_docs), root


def _ce_p1_4_no_retained_candidate(root: Path) -> tuple[dict[str, Any], Path]:
    """Cached gate only, no retained candidate: incoming trigger evidence alone is not enough."""
    b = _directional_bundle(_VOL, "BUY")
    return _ingest_bundle(b, data_root=root, pass_retained_candidate=False), root


def _ce_p1_4_opposite_direction(
    root: Path, *, alert_type: str, side: str
) -> tuple[dict[str, Any], Path]:
    """Retained candidate names the opposite side of the incoming BUY/SELL event."""
    b = _directional_bundle(alert_type, side)
    opposite = "SELL" if side == "BUY" else "BUY"
    _mutate_held_candidate(b, lambda row: row.update(side=opposite))
    return _ingest_bundle(b, data_root=root, use_scan_docs=True), root


# ---- P1 #5: raw producer_finality.source_ref across duplicated target evidence ----


def _ce_p1_5_fin_refs(root: Path, *, target_ref: str, copy_ref: str) -> tuple[dict[str, Any], Path]:
    """Mega BUY whose outer source_refs agree but explicit producer_finality refs contradict."""
    b = _make_governed_entry_bundle(alert_type=_MEGA)
    env = copy.deepcopy(b["envelope"])
    env["bar_slot"]["producer_finality"]["source_ref"] = target_ref
    env["mtf_bar_slots"]["1m"]["producer_finality"]["source_ref"] = copy_ref
    assert env["bar_slot"]["source_ref"] == env["mtf_bar_slots"]["1m"]["source_ref"]
    return _ingest_bundle(b, data_root=root, override_envelope=env), root


def _daily_licensed_envelope(
    one_minute_fin_ref: str | None, copy_fin_ref: str | None
) -> dict[str, Any]:
    mtf = _build_5slot_mtf((1, 1, 1, 1, 1))
    one_m = copy.deepcopy(mtf["1m"])
    if one_minute_fin_ref is not None:
        one_m["producer_finality"]["source_ref"] = one_minute_fin_ref
    if copy_fin_ref is not None:
        mtf["1m"]["producer_finality"]["source_ref"] = copy_fin_ref
    return _make_envelope(
        source_kind="LICENSED_LOCAL",
        transfer_mode="MANUAL",
        symbol="NVDA",
        side="BUY",
        event_disposition="DIAGNOSTIC",
        alert_type="LICENSED_DAILY_DUPLICATE_DIAGNOSTIC",
        bar_timeframe="1D",
        bar_close_utc_ms=PRIOR_CLOSE_MS,
        bar_slot=copy.deepcopy(mtf["1D"]),
        one_minute_bar_slot=one_m,
        mtf_bar_slots=mtf,
    )


def _ce_p1_5_daily_one_minute_copy(root: Path) -> tuple[dict[str, Any], Path]:
    """1D intake whose 1m dependency and same-minute inventory copy name different receipts."""
    env = _daily_licensed_envelope(_FIN_REF_A, _FIN_REF_B)
    return bridge.ingest_decision11_intake_event(env, data_root=root), root


R3_COUNTEREXAMPLES: dict[str, tuple[Any, str, str]] = {
    # name: (builder(root) -> (result, root), expected outcome, expected reason fragment)
    "p1_1_agreement_b_vs_held_a_docs": (
        lambda r: _ce_p1_1_agreement_b_vs_held_a(r, use_docs=True),
        bridge.DECISION11_OUTCOME_UNENTITLED_ENTRY,
        "ENTRY_USE_RIGHTS_REF_NOT_RETAINED",
    ),
    "p1_1_agreement_b_vs_held_a_cached_gate": (
        lambda r: _ce_p1_1_agreement_b_vs_held_a(r, use_docs=False),
        bridge.DECISION11_OUTCOME_UNENTITLED_ENTRY,
        "ENTRY_USE_RIGHTS_REF_NOT_RETAINED",
    ),
    "p1_1_held_rights_ref_absent_docs": (
        lambda r: _ce_p1_1_held_ref_absent(r, use_docs=True),
        bridge.DECISION11_OUTCOME_UNENTITLED_ENTRY,
        "ENTRY_RETAINED_PRODUCER_USE_RIGHTS_REF_MISSING",
    ),
    "p1_1_held_rights_ref_absent_cached_gate": (
        lambda r: _ce_p1_1_held_ref_absent(r, use_docs=False),
        bridge.DECISION11_OUTCOME_UNENTITLED_ENTRY,
        "ENTRY_RETAINED_PRODUCER_USE_RIGHTS_REF_MISSING",
    ),
    "p1_1_held_rights_ref_conflict": (
        _ce_p1_1_held_ref_conflict,
        bridge.DECISION11_OUTCOME_UNENTITLED_ENTRY,
        "ENTRY_RETAINED_USE_RIGHTS_REF_CONFLICT",
    ),
    "p1_1_delayed_sip_incoming_alpaca_sip_docs": (
        lambda r: _ce_p1_1_delayed_sip(r, incoming_sources=["alpaca_sip"], use_docs=True),
        bridge.DECISION11_OUTCOME_UNENTITLED_ENTRY,
        "ENTRY_ACQUISITION_PRIMARY_NOT_RETAINED",
    ),
    "p1_1_delayed_sip_bars_alpaca_sip_docs": (
        lambda r: _ce_p1_1_delayed_sip(
            r, incoming_sources=["alpaca_delayed_sip", "alpaca_sip"], use_docs=True
        ),
        bridge.DECISION11_OUTCOME_UNENTITLED_ENTRY,
        "ENTRY_ACQUISITION_PRIMARY_NOT_RETAINED",
    ),
    "p1_1_delayed_sip_bars_alpaca_sip_cached_gate": (
        lambda r: _ce_p1_1_delayed_sip(r, incoming_sources=["alpaca_sip"], use_docs=False),
        bridge.DECISION11_OUTCOME_UNENTITLED_ENTRY,
        "ENTRY_ACQUISITION_PRIMARY_NOT_RETAINED",
    ),
    "p1_2_volume_retained_target_forming_docs": (
        lambda r: _ce_p1_2_retained_target_not_closed(r, how="FORMING", use_docs=True),
        bridge.DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
        "GOVERNING_ROW_TARGET_NOT_CLOSED:1m:FORMING",
    ),
    "p1_2_volume_retained_target_forming_cached_gate": (
        lambda r: _ce_p1_2_retained_target_not_closed(r, how="FORMING", use_docs=False),
        bridge.DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
        "GOVERNING_ROW_TARGET_NOT_CLOSED:1m:FORMING",
    ),
    "p1_2_volume_retained_target_unavailable_docs": (
        lambda r: _ce_p1_2_retained_target_not_closed(r, how="UNAVAILABLE", use_docs=True),
        bridge.DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
        "GOVERNING_ROW_TARGET_NOT_CLOSED:1m:",
    ),
    "p1_3_cached_gate_clock_a_incoming_b_no_retained": (
        lambda r: _ce_p1_3_cached_clock(r, retained=None),
        bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED,
        "RECEIPT_FRESHNESS_SCAN_CLOCK_MISSING",
    ),
    "p1_3_cached_gate_clock_a_retained_b_incoming_b": (
        lambda r: _ce_p1_3_cached_clock(r, retained="B"),
        bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED,
        f"RECEIPT_FRESHNESS_CACHED_GATE_CLOCK_MISMATCH:{rc.UNAVAILABLE_CLOCK_UNVERIFIED}",
    ),
    "p1_4_retained_missing_volume_breakpoint_docs": (
        lambda r: _ce_p1_4_retained_trigger_missing(r, alert_type=_VOL, use_docs=True),
        bridge.DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED,
        "ENTRY_RETAINED_CANDIDATE_TRIGGER_MISSING",
    ),
    "p1_4_retained_missing_volume_breakpoint_cached_gate": (
        lambda r: _ce_p1_4_retained_trigger_missing(r, alert_type=_VOL, use_docs=False),
        bridge.DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED,
        "ENTRY_RETAINED_CANDIDATE_TRIGGER_MISSING",
    ),
    "p1_4_retained_missing_decisive_reversal_docs": (
        lambda r: _ce_p1_4_retained_trigger_missing(r, alert_type=_DECISIVE, use_docs=True),
        bridge.DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED,
        "ENTRY_RETAINED_CANDIDATE_TRIGGER_MISSING",
    ),
    "p1_4_retained_missing_approaching_reversal_docs": (
        lambda r: _ce_p1_4_retained_trigger_missing(r, alert_type=_APPROACHING, use_docs=True),
        bridge.DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED,
        "ENTRY_RETAINED_CANDIDATE_TRIGGER_MISSING",
    ),
    "p1_4_no_retained_candidate_cached_gate": (
        _ce_p1_4_no_retained_candidate,
        bridge.DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED,
        "ENTRY_RETAINED_CANDIDATE_MISSING",
    ),
    "p1_4_volume_retained_sell_incoming_buy": (
        lambda r: _ce_p1_4_opposite_direction(r, alert_type=_VOL, side="BUY"),
        bridge.DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED,
        "ENTRY_RETAINED_CANDIDATE_DIRECTION_MISMATCH",
    ),
    "p1_4_volume_retained_buy_incoming_sell": (
        lambda r: _ce_p1_4_opposite_direction(r, alert_type=_VOL, side="SELL"),
        bridge.DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED,
        "ENTRY_RETAINED_CANDIDATE_DIRECTION_MISMATCH",
    ),
    "p1_4_mega_retained_sell_incoming_buy": (
        lambda r: _ce_p1_4_opposite_direction(r, alert_type=_MEGA, side="BUY"),
        bridge.DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED,
        "ENTRY_RETAINED_CANDIDATE_DIRECTION_MISMATCH",
    ),
    "p1_4_mega_retained_buy_incoming_sell": (
        lambda r: _ce_p1_4_opposite_direction(r, alert_type=_MEGA, side="SELL"),
        bridge.DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED,
        "ENTRY_RETAINED_CANDIDATE_DIRECTION_MISMATCH",
    ),
    "p1_5_mega_target_vs_copy_fin_ref_differ": (
        lambda r: _ce_p1_5_fin_refs(r, target_ref=_FIN_REF_A, copy_ref=_FIN_REF_B),
        bridge.DECISION11_OUTCOME_INVALID_ENVELOPE,
        "producer_finality.source_ref",
    ),
    "p1_5_mega_fin_refs_agree_but_contradict_outer": (
        lambda r: _ce_p1_5_fin_refs(r, target_ref=_FIN_REF_A, copy_ref=_FIN_REF_A),
        bridge.DECISION11_OUTCOME_INVALID_ENVELOPE,
        "producer_finality.source_ref",
    ),
    "p1_5_daily_one_minute_copy_fin_ref_differ": (
        _ce_p1_5_daily_one_minute_copy,
        bridge.DECISION11_OUTCOME_INVALID_ENVELOPE,
        "producer_finality.source_ref",
    ),
}


def _assert_zero_durable_admission(res: dict[str, Any], root: Path, outcome: str) -> None:
    assert res["outcome"] == outcome, res["reason"]
    assert res["accepted"] is False
    assert res["actionable_preset_emitted"] is False
    assert res["actionable_presets"] == []
    state = bridge.load_decision11_intake_state(data_root=root)  # fresh read-only connections
    assert state["tv_intake_receipts"] == []
    attempts = state["tv_intake_attempts"]
    assert len(attempts) == 1
    assert attempts[0]["outcome"] == outcome
    assert attempts[0]["actionable_preset_emitted"] is False
    assert attempts[0]["is_duplicate"] is False


@pytest.mark.parametrize("name", sorted(R3_COUNTEREXAMPLES))
def test_r3_sentinel_498_round2_counterexamples_fail_closed_at_durable_boundary(
    tmp_path: Path,
    name: str,
) -> None:
    """Every R2 counterexample: 0 presets, 0 first receipts, 1 rejected attempt read back."""
    builder, outcome, reason_fragment = R3_COUNTEREXAMPLES[name]
    res, root = builder(tmp_path / name)
    assert reason_fragment in (res["reason"] or ""), res["reason"]
    _assert_zero_durable_admission(res, root, outcome)


def test_r3_p1_2_publisher_withholds_preview_on_the_same_retained_rows(tmp_path: Path) -> None:
    """The landed builder returns no preview on held FORMING/UNAVAILABLE minutes either."""
    for how in ("FORMING", "UNAVAILABLE"):
        b = _make_governed_entry_bundle(
            alert_type=_VOL, votes=(1, 1, 1, 1, -1), volume_breakpoint_trigger=True
        )
        if how == "FORMING":
            _mutate_held_candidate(
                b,
                lambda row: row["mtf_bar_slots"]["1m"].update(
                    bar_state="FORMING", bar_complete=False
                ),
            )
        else:
            _mutate_held_candidate(b, lambda row: row["mtf_bar_slots"].pop("1m"))
        row = b["shared_gate"]["rows"][0]
        assert row["eligible"] is True
        assert row["mtf_inventory"]["slots"]["1m"]["bar_state"] != rc.BAR_STATE_CLOSED
        meta = tv_pub._meta_row(row, b["candidate"], None)
        preview = tv_pub.ranked_preview(
            b["candidate"],
            meta,
            alert_type=_VOL,
            disposition="ENTRY",
            session="RTH",
            venue="ALPACA",
            profile="ALPACA_PAPER_1000",
            macro=0,
            compute_event_id=rc.compute_tv_alert_event_id,
        )
        assert preview is None, how
    assert not (tmp_path / "manifests").exists()


def test_r3_p1_4_publisher_withholds_preview_when_retained_trigger_absent() -> None:
    """The landed builder withholds volume and both reversal previews on the same held rows."""
    for alert_type in (_VOL, _DECISIVE, _APPROACHING):
        b = _directional_bundle(alert_type, "BUY")
        _mutate_held_candidate(b, lambda row, k=_TRIGGER_KEY[alert_type]: row.pop(k))
        meta = tv_pub._meta_row(b["shared_gate"]["rows"][0], b["candidate"], None)
        preview = tv_pub.ranked_preview(
            b["candidate"],
            meta,
            alert_type=alert_type,
            disposition="ENTRY",
            session="RTH",
            venue="ALPACA",
            profile="ALPACA_PAPER_1000",
            macro=0,
            compute_event_id=rc.compute_tv_alert_event_id,
        )
        assert preview is None, alert_type


def test_r3_p1_3_retained_clock_custody_controls(tmp_path: Path) -> None:
    """Retained A + incoming B rejects; matching retained clock (incoming optional) accepts."""
    # Retained original clock A alongside the cached gate rejects the incoming clock-B sample.
    res_ab, root_ab = _ce_p1_3_cached_clock(tmp_path / "retained_a", retained="A")
    assert (res_ab["reason"] or "").startswith("RECEIPT_FRESHNESS_INCOMING_SCAN_CLOCK_MISMATCH")
    assert rc.UNAVAILABLE_CLOCK_UNVERIFIED in res_ab["reason"]
    _assert_zero_durable_admission(
        res_ab, root_ab, bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED
    )

    # Retained clock A, incoming A, receiver on another boot without offset evidence: unverified.
    b = _make_governed_entry_bundle()
    _, recv_b = _make_same_boot_clocks(boot_id=OTHER_BOOT_ID)
    r_cross = _ingest_bundle(b, data_root=tmp_path / "cross_boot", override_recv_clock=recv_b)
    assert rc.UNAVAILABLE_CLOCK_UNVERIFIED in (r_cross["reason"] or "")
    _assert_zero_durable_admission(
        r_cross, tmp_path / "cross_boot", bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED
    )

    # Positive: cached gate A + retained A + incoming A + receiver on the same boot -> 1 preset.
    r_ok = _ingest_bundle(b, data_root=tmp_path / "ok")
    assert r_ok["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
    assert r_ok["receipt_freshness"]["produced_timebase_id"] == f"linux-boottime:{BOOT_ID}"
    assert len(r_ok["actionable_presets"]) == 1

    # Positive: the incoming envelope may omit its producer sample when the receiver retains it.
    env_no_clock = copy.deepcopy(b["envelope"])
    env_no_clock.pop("scan_clock_evidence")
    r_ok_no_incoming = _ingest_bundle(
        b, data_root=tmp_path / "ok_no_incoming", override_envelope=env_no_clock
    )
    assert r_ok_no_incoming["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED
    assert len(r_ok_no_incoming["actionable_presets"]) == 1


def test_r3_p1_1_retained_producer_evidence_positive_controls(tmp_path: Path) -> None:
    """Held agreement A = incoming A (docs, cached, held bars) and all-delayed SIP accept."""
    b = _make_governed_entry_bundle()
    _set_bar_refs(_held_bar_slots(b), "entitlement_ref", ENTITLEMENT_REF)
    _recompute_shared_gate(b)
    env = copy.deepcopy(b["envelope"])
    _set_bar_refs(_incoming_bar_slots(env), "entitlement_ref", ENTITLEMENT_REF)
    for use_docs in (True, False):
        root = tmp_path / f"agreement_a_{use_docs}"
        res = _ingest_bundle(b, data_root=root, override_envelope=env, use_scan_docs=use_docs)
        assert res["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED, res["reason"]
        assert len(bridge.load_decision11_intake_receipts(data_root=root)) == 1

    b_delayed = _make_governed_entry_bundle(
        market_data_feed="delayed_sip",
        feed_sources=["alpaca_delayed_sip"],
        source_prefix="alpaca_delayed_sip",
    )
    for use_docs in (True, False):
        root = tmp_path / f"delayed_{use_docs}"
        res = _ingest_bundle(b_delayed, data_root=root, use_scan_docs=use_docs)
        assert res["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED, res["reason"]
        assert len(res["actionable_presets"]) == 1

    # A retained acquisition record that disagrees with the governing scan's sources rejects.
    res_kept = _ingest_bundle(
        b_delayed,
        data_root=tmp_path / "kept_disagrees",
        override_retained_acq={**b_delayed["retained_acq"], "feed_sources": ["alpaca_sip"]},
    )
    assert res_kept["reason"] == "ENTRY_RETAINED_ACQUISITION_DISAGREES_WITH_GOVERNING_SCAN"
    _assert_zero_durable_admission(
        res_kept, tmp_path / "kept_disagrees", bridge.DECISION11_OUTCOME_UNENTITLED_ENTRY
    )


def test_r3_p1_2_and_p1_5_positive_controls(tmp_path: Path) -> None:
    """Retained CLOSED target without inventory accepts; consistent explicit receipt refs accept."""
    b_vol = _make_governed_entry_bundle(
        alert_type=_VOL, votes=(1, 1, 1, 1, -1), volume_breakpoint_trigger=True
    )
    env = copy.deepcopy(b_vol["envelope"])
    env.pop("mtf_bar_slots")
    for use_docs in (True, False):
        res = _ingest_bundle(
            b_vol,
            data_root=tmp_path / f"vol_{use_docs}",
            override_envelope=env,
            use_scan_docs=use_docs,
        )
        assert res["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED, res["reason"]

    b_mega = _make_governed_entry_bundle(alert_type=_MEGA)
    outer = b_mega["envelope"]["bar_slot"]["source_ref"]
    res_same, _ = _ce_p1_5_fin_refs(tmp_path / "fin_same", target_ref=outer, copy_ref=outer)
    assert res_same["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED, res_same["reason"]

    daily_ok = _daily_licensed_envelope(None, None)
    res_daily = bridge.ingest_decision11_intake_event(daily_ok, data_root=tmp_path / "daily_ok")
    assert res_daily["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED, res_daily["reason"]
    assert res_daily["actionable_presets"] == []


_R3_JOIN_CASES = [
    (alert_type, side)
    for alert_type in (_MEGA, _VOL, _DECISIVE, _APPROACHING)
    for side in ("BUY", "SELL")
]


@pytest.mark.parametrize(("alert_type", "side"), _R3_JOIN_CASES)
def test_r3_eight_publisher_preview_joins_reach_first_receipt_on_both_receiver_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alert_type: str,
    side: str,
) -> None:
    """All 4 governed ENTRY types x BUY/SELL: real preview -> adapter -> first receipt, same ID."""
    b = _directional_bundle(alert_type, side)
    meta = tv_pub._meta_row(b["shared_gate"]["rows"][0], b["candidate"], None)
    preview = tv_pub.ranked_preview(
        b["candidate"],
        meta,
        alert_type=alert_type,
        disposition="ENTRY",
        session="RTH",
        venue="ALPACA",
        profile="ALPACA_PAPER_1000",
        macro=0,
        compute_event_id=rc.compute_tv_alert_event_id,
    )
    assert preview is not None
    expected_id = rc.compute_tv_alert_event_id(
        alert_type=alert_type,
        symbol="NVDA",
        side=side,
        bar_timeframe="1m",
        bar_close_utc_ms=BAR_CLOSE_1M_MS,
        event_disposition="ENTRY",
    )
    assert preview["event_id"] == expected_id
    adapted = bridge.build_decision11_intake_envelope_from_publisher_preview(
        preview,
        acquisition_evidence=b["envelope"]["acquisition_evidence"],
        generated_at_utc=GENERATED_AT_UTC,
        scan_code_digest=SCAN_DIGEST,
        bar_slot=copy.deepcopy(b["mtf"]["1m"]),
        mtf_bar_slots=b["mtf"],
        scan_clock_evidence=b["scan_clock"],
        lane_profile="ALPACA_PA1",
        candidate=b["candidate"],
    )
    assert adapted["event_id"] == expected_id
    assert adapted["payload"] == preview["payload"]
    for use_docs in (True, False):
        root = tmp_path / f"docs_{use_docs}"
        res = _ingest_bundle(b, data_root=root, override_envelope=adapted, use_scan_docs=use_docs)
        assert res["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED, res["reason"]
        assert [p["event_id"] for p in res["actionable_presets"]] == [expected_id]
        assert res["actionable_presets"][0]["side"] == side
        assert res["actionable_presets"][0]["qty"] == 1
        receipts = bridge.load_decision11_intake_receipts(data_root=root)
        assert [(r["event_id"], r["side"]) for r in receipts] == [(expected_id, side)]


# --------------------------------------------------------------------------------------
# Round 4: Sentinel 498 Round-3 three remaining P1s (run on the repaired revision only).
# --------------------------------------------------------------------------------------


def _assert_zero_admission_reason(
    res: dict[str, Any], root: Path, outcome: str, reason_fragment: str
) -> None:
    assert reason_fragment in (res["reason"] or ""), res["reason"]
    _assert_zero_durable_admission(res, root, outcome)


# ---- R4 P1 #1: a cached gate is bound to the exact producer observation it evaluated ----


def _clock_swap_bundle() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Gate cached at +4 s on a 1,500,000 us producer sample; a 1 us sample on same boot/label."""
    b = _make_governed_entry_bundle()
    gen_dt = datetime.fromisoformat(GENERATED_AT_UTC)

    def _sample(resolution_us: int) -> dict[str, Any]:
        return rc.capture_scan_clock_evidence(
            generated_at_utc=GENERATED_AT_UTC,
            scan_code_digest=SCAN_DIGEST,
            wall_utc=_utc_iso_us(gen_dt),
            boot_id=BOOT_ID,
            boottime_ns=1_000_000_000_000,
            monotonic_ns=1_000_000_000_000,
            clock_resolution_us=resolution_us,
            read_host_clock=False,
        )

    coarse, fine = _sample(1_500_000), _sample(1)
    for doc in (b["ranking_doc"], b["movers_doc"], b["movers_doc"]["grand_market_ranking"]):
        doc["scan_clock_evidence"] = copy.deepcopy(coarse)
    b["envelope"]["scan_clock_evidence"] = copy.deepcopy(coarse)
    b["scan_clock"] = coarse
    _, b["recv_clock"] = _make_same_boot_clocks(age_us=4_000_000)
    _recompute_shared_gate(b)  # the cached gate, evaluated at +4 s
    assert b["shared_gate"]["freshness_result"]["verdict"] == rc.FRESHNESS_AVAILABLE
    _, recv_179 = _make_same_boot_clocks(age_us=179_000_000)
    return b, fine, recv_179


def test_r4_p1_1_cached_gate_bound_to_exact_producer_observation(tmp_path: Path) -> None:
    """Sentinel's swap: a finer second sample can never turn an unverified gate into a receipt."""
    b, fine, recv_179 = _clock_swap_bundle()
    coarse = b["scan_clock"]

    # The original coarse sample at +179 s spans the 180 s ceiling and refuses.
    coarse_179 = rc.evaluate_clock_freshness(coarse, recv_179)
    assert (coarse_179["lower_bound_us"], coarse_179["upper_bound_us"]) == (
        177_499_999,
        180_500_001,
    )
    assert coarse_179["verdict"] == rc.UNAVAILABLE_CLOCK_UNVERIFIED
    fine_179 = rc.evaluate_clock_freshness(fine, recv_179)
    assert (fine_179["lower_bound_us"], fine_179["upper_bound_us"]) == (178_999_998, 179_000_002)
    assert fine_179["verdict"] == rc.FRESHNESS_AVAILABLE

    r_coarse = _ingest_bundle(b, data_root=tmp_path / "coarse_179", override_recv_clock=recv_179)
    _assert_zero_admission_reason(
        r_coarse,
        tmp_path / "coarse_179",
        bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED,
        rc.UNAVAILABLE_CLOCK_UNVERIFIED,
    )

    # The fine second sample (matching envelope, same boot/scan/label) against the same cache.
    env_fine = copy.deepcopy(b["envelope"])
    env_fine["scan_clock_evidence"] = copy.deepcopy(fine)
    r_fine = _ingest_bundle(
        b,
        data_root=tmp_path / "fine_179",
        override_envelope=env_fine,
        override_recv_clock=recv_179,
        override_retained_clock=fine,
    )
    _assert_zero_admission_reason(
        r_fine,
        tmp_path / "fine_179",
        bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED,
        "RECEIPT_FRESHNESS_CACHED_GATE_CLOCK_MISMATCH",
    )

    # A raw, unbound ranking_contract gate cannot be combined with any producer sample.
    unbound = {
        k: v for k, v in b["shared_gate"].items() if k != bridge.DECISION11_GATE_CLOCK_BINDING_KEY
    }
    r_unbound = _ingest_bundle(
        b,
        data_root=tmp_path / "unbound",
        override_envelope=env_fine,
        override_recv_clock=recv_179,
        override_retained_clock=fine,
        override_shared_gate=unbound,
    )
    _assert_zero_admission_reason(
        r_unbound,
        tmp_path / "unbound",
        bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED,
        "RECEIPT_FRESHNESS_CACHED_GATE_UNBOUND",
    )

    # Rebinding the cache to the fine sample without re-evaluating breaks its integrity digests.
    forged = copy.deepcopy(b["shared_gate"])
    forged[bridge.DECISION11_GATE_CLOCK_BINDING_KEY]["retained_producer_clock"] = copy.deepcopy(
        fine
    )
    r_forged = _ingest_bundle(
        b,
        data_root=tmp_path / "forged",
        override_envelope=env_fine,
        override_recv_clock=recv_179,
        override_retained_clock=fine,
        override_shared_gate=forged,
    )
    _assert_zero_admission_reason(
        r_forged,
        tmp_path / "forged",
        bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED,
        "RECEIPT_FRESHNESS_CACHED_GATE_BINDING_INVALID",
    )

    # Fresh re-evaluation from held documents reaches the same refusal at +179 s.
    r_docs = _ingest_bundle(
        b, data_root=tmp_path / "docs_179", override_recv_clock=recv_179, use_scan_docs=True
    )
    assert r_docs["outcome"] == bridge.DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE or (
        r_docs["outcome"] == bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED
    )
    assert rc.UNAVAILABLE_CLOCK_UNVERIFIED in (r_docs["reason"] or "")
    assert bridge.load_decision11_intake_receipts(data_root=tmp_path / "docs_179") == []

    # Positive: the bound cache with its exact producer sample, received at +4 s, is accepted,
    # with the same first receipt as fresh re-evaluation from the held documents.
    r_bound = _ingest_bundle(b, data_root=tmp_path / "bound_ok")
    r_fresh = _ingest_bundle(b, data_root=tmp_path / "fresh_ok", use_scan_docs=True)
    for res in (r_bound, r_fresh):
        assert res["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED, res["reason"]
        assert len(res["actionable_presets"]) == 1
    assert r_bound["actionable_presets"] == r_fresh["actionable_presets"]
    assert bridge.load_decision11_intake_receipts(
        data_root=tmp_path / "bound_ok"
    ) == bridge.load_decision11_intake_receipts(data_root=tmp_path / "fresh_ok")


def test_r4_p1_1_held_movers_manifest_alone_is_re_evaluated_not_trusted(tmp_path: Path) -> None:
    """A held movers manifest re-evaluates its embedded ranking instead of trusting a cache."""
    b, _, recv_179 = _clock_swap_bundle()
    res = bridge.ingest_decision11_intake_event(
        b["envelope"],
        data_root=tmp_path,
        movers_doc=b["movers_doc"],
        expected_code_digest=SCAN_DIGEST,
        shared_ranking_gate=b["shared_gate"],
        receiver_clock_evidence=recv_179,
        calibration_pin=b["cal_pin"],
        calibration_raw_bytes=b["cal_bytes"],
        calibration_expected_sha256=b["cal_sha"],
        historical_replay=True,
    )
    # Re-evaluated at +179 s the held scan is clock-unverified, which contradicts the cache.
    assert res["reason"] == "GOVERNING_SHARED_RANKING_GATE_CONFLICT"
    _assert_zero_durable_admission(
        res, tmp_path, bridge.DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE
    )


# ---- R4 P1 #2: real scanner -> ranking -> publisher preview, held docs vs bound cache ----

_R4_TFS = ("1m", "5m", "15m", "1h", "1D")


def _scanner_raw_mover(
    side: str, votes: tuple[int, int, int, int, int], *, scan_id: str = SCAN_ID
) -> dict[str, Any]:
    """A flat scanner mover row: raw metrics, no ranked-only nested trigger objects."""
    sign = 1 if side == "BUY" else -1
    row: dict[str, Any] = {
        "symbol": "NVDA",
        "exchange": "NASDAQ",
        "side": side,
        "last_price": 142.5,
        "daily_change_pct": 4.2 * sign,
        "dollar_vol": 450_000_000.0,
        "spread_bps": 3.2,
        "tod_rvol": 3.8,
        "bar_vol_ratio": 4.6,
        "vol_zscore": 3.9,
        "vol_buildup_ratio": 2.6,
        "hidden_volume_ratio": 2.4,
        "darkpool_trf_ratio": 0.48,
        "vwap_dist_pct": 1.4 * sign,
        "natr_pct": 0.015,
        "technical_alignment_score": 88.0,
        "is_flagship_liquid": True,
        "extreme_mover_eligible": True,
        "mtf_summary": {
            "mtf_alignment_score": 92.0,
            "intervals_aligned_long": sum(1 for v in votes if v == 1),
            "intervals_aligned_short": sum(1 for v in votes if v == -1),
            "intervals_available_count": 5,
            "per_interval_votes": dict(zip(_R4_TFS, votes, strict=True)),
        },
        "early_detection": {"bar_close_utc": BAR_CLOSE_1M_UTC},
        "mtf_bar_slots": _build_5slot_mtf(votes, scan_id=scan_id),
        rc.SCAN_CODE_DIGEST_FIELD: SCAN_DIGEST,
    }
    if side == "SELL":
        row.update(
            {
                "shortable": True,
                "easy_to_borrow": True,
                "borrow_source": "alpaca_paper_asset",
                "borrow_as_of_utc": GENERATED_AT_UTC,
            }
        )
    return row


def _real_scanner_bundle(
    alert_type: str,
    side: str,
    tmp_path: Path,
    *,
    generated_at_utc: str = GENERATED_AT_UTC,
    quiet_volume: bool = False,
    held_1m_refs: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Run the real ``scanner.build_grand_market_ranking`` over flat movers, unmodified.

    ``generated_at_utc`` selects the scan generation (its scan ID reaches the producer
    receipts), ``quiet_volume`` withholds the volume breakpoint, and ``held_1m_refs`` sets the
    receiver-held 1m slot's (outer, nested producer_finality) references before ranking.
    """
    from tier0_sota.live import scanner

    sign = 1 if side == "BUY" else -1
    votes: tuple[int, int, int, int, int] = (
        (sign, sign, sign, sign, sign) if alert_type == _MEGA else (sign, sign, sign, sign, -sign)
    )
    stage = {
        _DECISIVE: "AT_DECISIVE_REVERSAL",
        _APPROACHING: "APPROACHING_REVERSAL_POINT",
    }.get(alert_type, "NONE")
    scan_id = rc.build_scan_id(generated_at_utc, SCAN_DIGEST)
    raw = _scanner_raw_mover(side, votes, scan_id=scan_id)
    if held_1m_refs is not None:
        raw["mtf_bar_slots"]["1m"]["source_ref"] = held_1m_refs[0]
        raw["mtf_bar_slots"]["1m"]["producer_finality"]["source_ref"] = held_1m_refs[1]
    if quiet_volume or alert_type in (_DECISIVE, _APPROACHING):
        for key in ("tod_rvol", "bar_vol_ratio", "vol_zscore", "vol_buildup_ratio"):
            raw[key] = 1.0  # no volume breakpoint: reversals stand on their own predicate
    scan_clock, recv_clock = _make_same_boot_clocks(generated_at_utc=generated_at_utc)
    ranking = scanner.build_grand_market_ranking(
        [copy.deepcopy(raw)],
        market_indicator_mtf_sync={
            "mtf_sync_state": "STRONG_LONG" if side == "BUY" else "STRONG_SHORT"
        },
        macro_regime=0,
        active_session="RTH",
        universe_scanned=12_000,
        generated_at_utc=generated_at_utc,
        calibration_study_path=tmp_path / "no_calibration_study.json",
        manifest_dir=None,
        top_n=15,
        scan_code_digest=SCAN_DIGEST,
        scan_clock_evidence=scan_clock,
        reversal_by_symbol={"NVDA": {"reversal_stage": stage}},
    )
    movers: dict[str, Any] = {
        "schema_version": rc.WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": generated_at_utc,
        rc.SCAN_CODE_DIGEST_FIELD: SCAN_DIGEST,
        "scan_clock_evidence": copy.deepcopy(scan_clock),
        "market_data_feed": "sip",
        "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
        "entitlement_ref": ENTITLEMENT_REF,
        "universe_scanned": 12_000,
        "entries": [copy.deepcopy(raw)],  # the raw input row, never the ranked candidate
        "full_market_top_movers": [],
        "early_stage_ignition_movers": [],
        "grand_market_ranking": copy.deepcopy(ranking),
    }
    cal_pin, cal_bytes, cal_sha = _build_calibration_pin(
        long_qualified=1 if side == "BUY" else 0,
        short_qualified=1 if side == "SELL" else 0,
    )
    return {
        "generated_at_utc": generated_at_utc,
        "raw": raw,
        "ranking": ranking,
        "movers": movers,
        "scan_clock": scan_clock,
        "recv_clock": recv_clock,
        "cal": (cal_pin, cal_bytes, cal_sha),
        "acq": {
            "market_data_feed": "sip",
            "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
            "entitled_source_present": True,
            "entitlement_ref": ENTITLEMENT_REF,
            "universe_scanned": 12_000,
        },
    }


def _real_scanner_gate(rb: dict[str, Any]) -> dict[str, Any]:
    cal_pin, cal_bytes, cal_sha = rb["cal"]
    return bridge.evaluate_decision11_governing_gate(
        ranking_doc=rb["ranking"],
        movers_doc=rb["movers"],
        expected_code_digest=SCAN_DIGEST,
        observed_clock=rb["recv_clock"],
        calibration_pin=cal_pin,
        calibration_raw_bytes=cal_bytes,
        calibration_expected_sha256=cal_sha,
    )


def _real_scanner_ingest(
    rb: dict[str, Any], envelope: dict[str, Any], root: Path, *, cached: bool
) -> dict[str, Any]:
    cal_pin, cal_bytes, cal_sha = rb["cal"]
    kwargs: dict[str, Any] = {
        "data_root": root,
        "receiver_clock_evidence": rb["recv_clock"],
        "calibration_pin": cal_pin,
        "calibration_raw_bytes": cal_bytes,
        "calibration_expected_sha256": cal_sha,
        "historical_replay": True,
    }
    if cached:
        kwargs.update(
            shared_ranking_gate=_real_scanner_gate(rb),
            scan_clock_evidence=rb["scan_clock"],
            candidate=rb["ranking"]["top_candidates"][0],
            watchlist_manifest={"entries": [rb["raw"]]},
            retained_acquisition_evidence={
                "market_data_feed": "sip",
                "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
                "entitlement_ref": ENTITLEMENT_REF,
            },
        )
    else:
        kwargs.update(
            ranking_doc=rb["ranking"], movers_doc=rb["movers"], expected_code_digest=SCAN_DIGEST
        )
    return bridge.ingest_decision11_intake_event(envelope, **kwargs)


def _real_scanner_preview(rb: dict[str, Any], alert_type: str) -> dict[str, Any] | None:
    """The real publisher's preview for the bundle's ranked candidate (None when withheld)."""
    ranked = rb["ranking"]["top_candidates"][0]
    row = next(r for r in _real_scanner_gate(rb)["rows"] if r["symbol"] == "NVDA")
    return tv_pub.ranked_preview(
        ranked,
        tv_pub._meta_row(row, ranked, None),
        alert_type=alert_type,
        disposition="ENTRY",
        session="RTH",
        venue="ALPACA",
        profile="ALPACA_PAPER_1000",
        macro=0,
        compute_event_id=rc.compute_tv_alert_event_id,
    )


def _adapt_preview(
    preview: dict[str, Any],
    rb: dict[str, Any],
    *,
    incoming_slots: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Adapt a preview with ``rb``'s scan metadata, bars and producer clock (operator path)."""
    mtf = copy.deepcopy(incoming_slots or rb["raw"]["mtf_bar_slots"])
    return bridge.build_decision11_intake_envelope_from_publisher_preview(
        preview,
        acquisition_evidence=rb["acq"],
        generated_at_utc=rb["generated_at_utc"],
        scan_code_digest=SCAN_DIGEST,
        bar_slot=copy.deepcopy(mtf["1m"]),
        mtf_bar_slots=mtf,
        scan_clock_evidence=rb["scan_clock"],
        lane_profile="ALPACA_PA1",
    )


def _real_scanner_preview_envelope(
    rb: dict[str, Any], alert_type: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    ranked = rb["ranking"]["top_candidates"][0]
    gate = _real_scanner_gate(rb)
    row = next(r for r in gate["rows"] if r["symbol"] == "NVDA")
    assert row["eligible"] is True and row["disarmed"] is False
    preview = tv_pub.ranked_preview(
        ranked,
        tv_pub._meta_row(row, ranked, None),
        alert_type=alert_type,
        disposition="ENTRY",
        session="RTH",
        venue="ALPACA",
        profile="ALPACA_PAPER_1000",
        macro=0,
        compute_event_id=rc.compute_tv_alert_event_id,
    )
    assert preview is not None, alert_type
    mtf = rb["raw"]["mtf_bar_slots"]
    envelope = bridge.build_decision11_intake_envelope_from_publisher_preview(
        preview,
        acquisition_evidence=rb["acq"],
        generated_at_utc=GENERATED_AT_UTC,
        scan_code_digest=SCAN_DIGEST,
        bar_slot=copy.deepcopy(mtf["1m"]),
        mtf_bar_slots=copy.deepcopy(mtf),
        scan_clock_evidence=rb["scan_clock"],
        lane_profile="ALPACA_PA1",
    )
    return preview, envelope


@pytest.mark.parametrize(("alert_type", "side"), _R3_JOIN_CASES)
def test_r4_p1_2_real_scanner_previews_reach_identical_receipts_on_docs_and_bound_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alert_type: str,
    side: str,
) -> None:
    """Real flat movers -> real ranking -> real preview: 8/8 held docs and 8/8 bound cache."""
    rb = _real_scanner_bundle(alert_type, side, tmp_path)
    ranked = rb["ranking"]["top_candidates"][0]
    raw_entry = rb["movers"]["entries"][0]
    # The raw mover carries none of the ranked-only nested trigger objects.
    assert "volume_breakpoint" not in raw_entry and "reversal_convergence" not in raw_entry
    assert ranked["side"] == side
    preview, envelope = _real_scanner_preview_envelope(rb, alert_type)
    results = {
        cached: _real_scanner_ingest(rb, envelope, tmp_path / f"cached_{cached}", cached=cached)
        for cached in (False, True)
    }
    for res in results.values():
        assert res["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED, res["reason"]
        assert [p["event_id"] for p in res["actionable_presets"]] == [preview["event_id"]]
        assert res["actionable_presets"][0]["qty"] == 1
        assert res["actionable_presets"][0]["side"] == side
    assert results[False]["actionable_presets"] == results[True]["actionable_presets"]
    assert results[False]["receipt"] == results[True]["receipt"]
    docs_rows = bridge.load_decision11_intake_receipts(data_root=tmp_path / "cached_False")
    cache_rows = bridge.load_decision11_intake_receipts(data_root=tmp_path / "cached_True")
    assert docs_rows == cache_rows and len(docs_rows) == 1


def test_r4_p1_2_raw_mover_without_side_is_not_required_to_copy_ranked_fields(
    tmp_path: Path,
) -> None:
    """A raw mover that omits ``side`` entirely is not a ranked candidate and is not demanded."""
    rb = _real_scanner_bundle(_VOL, "BUY", tmp_path)
    _, envelope = _real_scanner_preview_envelope(rb, _VOL)
    rb["movers"]["entries"][0].pop("side")
    res = _real_scanner_ingest(rb, envelope, tmp_path / "no_side", cached=False)
    assert res["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED, res["reason"]


@pytest.mark.parametrize(
    "case",
    ["ranked_trigger_missing", "ranked_opposite_side", "raw_opposite_side", "raw_other_scan"],
)
def test_r4_p1_2_real_scanner_ranked_contradictions_still_refuse(tmp_path: Path, case: str) -> None:
    """Missing ranked trigger, opposite ranked side, or an explicit raw contradiction: 0/0."""
    rb = _real_scanner_bundle(_VOL, "BUY", tmp_path)
    _, envelope = _real_scanner_preview_envelope(rb, _VOL)
    ranked_copies = [
        *rb["ranking"]["top_candidates"],
        *rb["movers"]["grand_market_ranking"]["top_candidates"],
    ]
    if case == "ranked_trigger_missing":
        for row in ranked_copies:
            row.pop("volume_breakpoint")
        fragment = "ENTRY_RETAINED_CANDIDATE_TRIGGER_MISSING"
    elif case == "ranked_opposite_side":
        for row in ranked_copies:
            row["side"] = "SELL"
        fragment = "ENTRY_RETAINED_CANDIDATE_DIRECTION_MISMATCH"
    elif case == "raw_opposite_side":
        rb["movers"]["entries"][0]["side"] = "SHORT"
        fragment = "ENTRY_RAW_MOVER_DIRECTION_CONTRADICTION"
    else:
        rb["movers"]["entries"][0]["generated_at_utc"] = "2026-12-03T15:00:09+00:00"
        fragment = "GOVERNING_ROW_INELIGIBLE"  # the shared gate forces it ineligible first
    root = tmp_path / case
    res = _real_scanner_ingest(rb, envelope, root, cached=False)
    outcome = (
        bridge.DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE
        if case == "raw_other_scan"
        else bridge.DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED
    )
    _assert_zero_admission_reason(res, root, outcome, fragment)


# ---- R4 P1 #3: each target's explicit receipt reference vs its own outer reference ----


@pytest.mark.parametrize("with_inventory", [False, True])
def test_r4_p1_3_single_and_duplicated_target_explicit_reference_contradiction(
    tmp_path: Path, with_inventory: bool
) -> None:
    """Outer ref names the retained closed minute; nested receipt ref names another minute."""
    b = _make_governed_entry_bundle(
        alert_type=_VOL, votes=(1, 1, 1, 1, -1), volume_breakpoint_trigger=True
    )
    other_minute = "alpaca_sip:bar:NVDA:1m:2026-12-03T14:59:00+00:00"
    env_bad = copy.deepcopy(b["envelope"])
    if not with_inventory:
        env_bad.pop("mtf_bar_slots")
    env_bad["bar_slot"]["producer_finality"]["source_ref"] = other_minute
    root = tmp_path / f"contradiction_{with_inventory}"
    res = _ingest_bundle(b, data_root=root, override_envelope=env_bad)
    _assert_zero_admission_reason(
        res, root, bridge.DECISION11_OUTCOME_INVALID_ENVELOPE, "contradicts its own outer"
    )

    for bad_value in ("", "   ", None, 7):
        env_blank = copy.deepcopy(b["envelope"])
        if not with_inventory:
            env_blank.pop("mtf_bar_slots")
        env_blank["bar_slot"]["producer_finality"]["source_ref"] = bad_value
        root_b = tmp_path / f"blank_{with_inventory}_{bad_value!r}"
        res_b = _ingest_bundle(b, data_root=root_b, override_envelope=env_blank)
        _assert_zero_admission_reason(
            res_b, root_b, bridge.DECISION11_OUTCOME_INVALID_ENVELOPE, "non-blank string"
        )

    # Consistent explicit reference (equal to the outer one) passes on both shapes.
    env_ok = copy.deepcopy(b["envelope"])
    if not with_inventory:
        env_ok.pop("mtf_bar_slots")
    env_ok["bar_slot"]["producer_finality"]["source_ref"] = env_ok["bar_slot"]["source_ref"]
    if with_inventory:
        slot_1m = env_ok["mtf_bar_slots"]["1m"]
        slot_1m["producer_finality"]["source_ref"] = slot_1m["source_ref"]
    res_ok = _ingest_bundle(
        b, data_root=tmp_path / f"ok_{with_inventory}", override_envelope=env_ok
    )
    assert res_ok["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED, res_ok["reason"]
    assert len(res_ok["actionable_presets"]) == 1


def test_r4_p1_3_contradiction_inside_an_inventory_slot_refuses(tmp_path: Path) -> None:
    """A voting slot whose own nested receipt ref contradicts its outer ref is refused too."""
    b = _make_governed_entry_bundle(alert_type=_MEGA)
    env = copy.deepcopy(b["envelope"])
    env["mtf_bar_slots"]["15m"]["producer_finality"]["source_ref"] = "alpaca_sip:bar:NVDA:15m:x"
    res = _ingest_bundle(b, data_root=tmp_path, override_envelope=env)
    _assert_zero_admission_reason(
        res, tmp_path, bridge.DECISION11_OUTCOME_INVALID_ENVELOPE, "mtf_bar_slots['15m']"
    )


# --------------------------------------------------------------------------------------
# Round 5: Sentinel 498 Round-4 two remaining P1s (run on the corrected revision only).
# --------------------------------------------------------------------------------------

_R5_EARLIER_GEN = "2026-12-03T15:00:01+00:00"
_R5_CURRENT_GEN = "2026-12-03T15:00:03+00:00"


def _r5_ingest(
    rb: dict[str, Any],
    envelope: dict[str, Any],
    root: Path,
    *,
    cached: bool,
    candidate: dict[str, Any] | None = None,
    pass_candidate: bool = True,
) -> dict[str, Any]:
    """Public intake with ``rb`` as the receiver's current held scan (docs or bound cache)."""
    cal_pin, cal_bytes, cal_sha = rb["cal"]
    kwargs: dict[str, Any] = {
        "data_root": root,
        "receiver_clock_evidence": rb["recv_clock"],
        "calibration_pin": cal_pin,
        "calibration_raw_bytes": cal_bytes,
        "calibration_expected_sha256": cal_sha,
        "historical_replay": True,
    }
    if cached:
        kwargs.update(
            shared_ranking_gate=_real_scanner_gate(rb),
            scan_clock_evidence=rb["scan_clock"],
            retained_acquisition_evidence={
                "market_data_feed": "sip",
                "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
                "entitlement_ref": ENTITLEMENT_REF,
            },
        )
    else:
        kwargs.update(
            ranking_doc=rb["ranking"], movers_doc=rb["movers"], expected_code_digest=SCAN_DIGEST
        )
    if pass_candidate and (cached or candidate is not None):
        kwargs["candidate"] = (
            candidate if candidate is not None else rb["ranking"]["top_candidates"][0]
        )
    return bridge.ingest_decision11_intake_event(envelope, **kwargs)


def _assert_durable(res: dict[str, Any], root: Path, attempts: int, receipts: int) -> None:
    state = bridge.load_decision11_intake_state(data_root=root)  # fresh read-only connections
    assert len(state["tv_intake_attempts"]) == attempts
    assert len(state["tv_intake_receipts"]) == receipts
    presets = sum(1 for a in state["tv_intake_attempts"] if a["actionable_preset_emitted"])
    assert presets == receipts == len(res["actionable_presets"])


def test_r5_p1_1_cached_gate_binds_current_scan_ranked_trigger(tmp_path: Path) -> None:
    """Earlier true trigger, current cleared trigger: only the current scan's evidence counts."""
    earlier = _real_scanner_bundle(_VOL, "BUY", tmp_path / "g1", generated_at_utc=_R5_EARLIER_GEN)
    current = _real_scanner_bundle(
        _VOL, "BUY", tmp_path / "g2", generated_at_utc=_R5_CURRENT_GEN, quiet_volume=True
    )
    current_true = _real_scanner_bundle(
        _VOL, "BUY", tmp_path / "g2t", generated_at_utc=_R5_CURRENT_GEN
    )
    earlier_row = earlier["ranking"]["top_candidates"][0]
    current_row = current["ranking"]["top_candidates"][0]
    assert earlier_row["volume_breakpoint"]["extreme_early_vol_breakpoint"] is True
    assert current_row["volume_breakpoint"]["extreme_early_vol_breakpoint"] is False
    assert "generated_at_utc" not in earlier_row  # real ranked rows carry no top-level stamp
    assert _real_scanner_preview(current, _VOL) is None  # the publisher withholds it
    earlier_preview = _real_scanner_preview(earlier, _VOL)
    assert earlier_preview is not None
    binding = _real_scanner_gate(current)[bridge.DECISION11_GATE_CLOCK_BINDING_KEY]
    assert binding["governing_scan_id"] == rc.build_scan_id(_R5_CURRENT_GEN, SCAN_DIGEST)
    assert binding["ranked_candidates_by_symbol"]["NVDA"][0] == current_row

    # Positive: current scan with a true trigger and its matching bound cache / candidate.
    pos_env = _adapt_preview(_real_scanner_preview(current_true, _VOL) or {}, current_true)
    # R7 P1-14: omitting now_utc with historical_replay=False rejects Dec-3 evidence.
    live_wall_rej = bridge.ingest_decision11_intake_event(
        pos_env,
        data_root=tmp_path / "live_wall_rej",
        ranking_doc=current_true["ranking"],
        movers_doc=current_true["movers"],
        expected_code_digest=SCAN_DIGEST,
        calibration_pin=current_true["cal"][0],
        calibration_raw_bytes=current_true["cal"][1],
        calibration_expected_sha256=current_true["cal"][2],
        receiver_clock_evidence=current_true["recv_clock"],
    )
    assert live_wall_rej["outcome"] == bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED
    assert live_wall_rej["reason"] == "RECEIPT_FRESHNESS_STALE_RECEIVER_CLOCK"

    for cached in (False, True):
        root = tmp_path / f"positive_{cached}"
        res = _r5_ingest(current_true, pos_env, root, cached=cached)
        assert res["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED, res["reason"]
        _assert_durable(res, root, 1, 1)

    # Earlier genuine preview adapted with the current scan's metadata, bars and clock.
    adapted = _adapt_preview(earlier_preview, current)
    refusals: dict[str, dict[str, Any]] = {
        "current_false_docs": dict(cached=False),
        "current_false_cache_current_candidate": dict(cached=True),
        "stale_ranked_row_current_cache": dict(cached=True, candidate=earlier_row),
        "prior_preview_current_cache": dict(cached=True, candidate=earlier_row),
        "prior_plus_current_docs": dict(cached=False, candidate=earlier_row),
    }
    for name, kw in refusals.items():
        root = tmp_path / name
        res = _r5_ingest(current, adapted, root, **kw)
        assert res["outcome"] == bridge.DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED, (
            name,
            res["reason"],
        )
        assert res["receipt"] is None and res["actionable_presets"] == [], name
        _assert_durable(res, root, 1, 0)
    stale = _r5_ingest(
        current, adapted, tmp_path / "stale_reason", cached=True, candidate=earlier_row
    )
    assert (stale["reason"] or "").startswith("ENTRY_RETAINED_CANDIDATE_NOT_CURRENT_SCAN")

    # Earlier preview carrying its original scan evidence against the current cache.
    original_env = _adapt_preview(earlier_preview, earlier)
    root = tmp_path / "prior_original_scan_current_cache"
    res = _r5_ingest(current, original_env, root, cached=True, candidate=earlier_row)
    assert res["reason"] == "GOVERNING_SCAN_ID_MISMATCH"
    _assert_durable(res, root, 1, 0)

    # Cached path requires the retained candidate and refuses a doctored bound snapshot.
    root = tmp_path / "cache_without_candidate"
    res = _r5_ingest(current_true, pos_env, root, cached=True, pass_candidate=False)
    assert (res["reason"] or "").startswith("ENTRY_RETAINED_CANDIDATE_MISSING")
    _assert_durable(res, root, 1, 0)
    doctored = _real_scanner_gate(current)
    doctored[bridge.DECISION11_GATE_CLOCK_BINDING_KEY]["ranked_candidates_by_symbol"]["NVDA"] = [
        copy.deepcopy(earlier_row)
    ]
    cal_pin, cal_bytes, cal_sha = current["cal"]
    root = tmp_path / "doctored_snapshot"
    res = bridge.ingest_decision11_intake_event(
        adapted,
        data_root=root,
        shared_ranking_gate=doctored,
        scan_clock_evidence=current["scan_clock"],
        candidate=earlier_row,
        retained_acquisition_evidence={
            "market_data_feed": "sip",
            "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
            "entitlement_ref": ENTITLEMENT_REF,
        },
        receiver_clock_evidence=current["recv_clock"],
        calibration_pin=cal_pin,
        calibration_raw_bytes=cal_bytes,
        calibration_expected_sha256=cal_sha,
        historical_replay=True,
    )
    assert (res["reason"] or "").startswith("RECEIPT_FRESHNESS_CACHED_GATE_BINDING_INVALID")
    _assert_durable(res, root, 1, 0)


_R5_TARGET = "alpaca_sip:fiction498:NVDA:1m"
_R5_HELD_REF_CASES = {
    "consistent": ((_R5_TARGET, _R5_TARGET), True),
    "timeframe_scoped_outer_target_bar_nested": (
        (_R5_TARGET, "alpaca_sip:fiction498:NVDA:2026-12-03T15:00:00Z"),
        True,
    ),
    "different_retained_minute": (
        (_R5_TARGET, "alpaca_sip:fiction498:NVDA:2026-12-03T14:59:00Z"),
        False,
    ),
    "different_retained_primary": (
        (_R5_TARGET, "alpaca_delayed_sip:fiction498:NVDA:2026-12-03T15:00:00Z"),
        False,
    ),
}


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("case", sorted(_R5_HELD_REF_CASES))
def test_r5_p1_2_receiver_held_target_references_validated_before_projection(
    tmp_path: Path, case: str, cached: bool
) -> None:
    """Incoming refs agree; the receiver-held 1m receipt varies. Both paths, durable readback."""
    held_refs, accepted = _R5_HELD_REF_CASES[case]
    rb = _real_scanner_bundle(_VOL, "BUY", tmp_path / "scan", held_1m_refs=held_refs)
    gate_row = next(r for r in _real_scanner_gate(rb)["rows"] if r["symbol"] == "NVDA")
    target = gate_row["mtf_inventory"]["slots"]["1m"]
    assert target["bar_state"] == rc.BAR_STATE_CLOSED and target["source_ref"] == _R5_TARGET
    preview = _real_scanner_preview(rb, _VOL)
    assert preview is not None  # the publisher projects a closed target in every case
    incoming = copy.deepcopy(rb["raw"]["mtf_bar_slots"])
    incoming["1m"]["source_ref"] = _R5_TARGET
    incoming["1m"]["producer_finality"]["source_ref"] = _R5_TARGET
    envelope = _adapt_preview(preview, rb, incoming_slots=incoming)
    root = tmp_path / f"{case}_{cached}"
    res = _r5_ingest(rb, envelope, root, cached=cached)
    if accepted:
        assert res["outcome"] == bridge.DECISION11_OUTCOME_ACCEPTED, res["reason"]
        assert [p["event_id"] for p in res["actionable_presets"]] == [preview["event_id"]]
        _assert_durable(res, root, 1, 1)
    else:
        assert res["outcome"] == bridge.DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE
        assert (res["reason"] or "").startswith("GOVERNING_HELD_TARGET_REF_CONTRADICTION")
        _assert_durable(res, root, 1, 0)


def test_r5_p1_2_contradictory_receiver_supplied_candidate_slot_refuses(tmp_path: Path) -> None:
    """A receiver-supplied candidate row's own contradictory target reference also refuses."""
    rb = _real_scanner_bundle(_VOL, "BUY", tmp_path / "scan")
    preview = _real_scanner_preview(rb, _VOL)
    assert preview is not None
    envelope = _adapt_preview(preview, rb)
    bad = copy.deepcopy(rb["ranking"]["top_candidates"][0])
    bad["mtf_bar_slots"]["1m"]["producer_finality"]["source_ref"] = (
        "alpaca_delayed_sip:fiction498:NVDA:2026-12-03T15:00:00Z"
    )
    res = _r5_ingest(rb, envelope, tmp_path / "led", cached=False, candidate=bad)
    assert (res["reason"] or "").startswith("GOVERNING_HELD_TARGET_REF_CONTRADICTION:candidate")
    _assert_durable(res, tmp_path / "led", 1, 0)


def test_wave1b_bridge_cli_ingest_decision11_diagnostic_entry_and_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """bridge.py --ingest-decision11 accepts valid envelopes, dedupes retries, and fails closed."""
    intake_db = tmp_path / "tv_decision11_intake.duckdb"
    staged_path = tmp_path / "staged_tv_presets.json"
    cal_pin, cal_bytes, cal_sha = _build_calibration_pin(long_qualified=1, short_qualified=0)
    cal_path = tmp_path / "cal_pin.json"
    cal_path.write_bytes(cal_bytes)

    # 1. Valid ORIGINAL_SYNTHETIC DIAGNOSTIC envelope -> exit 0, zero staged presets.
    diag_env = _make_envelope(
        source_kind="ORIGINAL_SYNTHETIC",
        transfer_mode="MANUAL",
        symbol="NVDA",
        side="BUY",
        event_disposition="DIAGNOSTIC",
        alert_type="SYNTHETIC_CLI_DIAG",
        paper_route="ALPACA_PAPER_1000",
        lane_profile="ALPACA_PA1",
    )
    diag_path = tmp_path / "diag_env.json"
    diag_path.write_text(json.dumps(diag_env), encoding="utf-8")
    bridge.main(
        [
            "--ingest-decision11",
            str(diag_path),
            "--intake-db-path",
            str(intake_db),
            "--staged-path",
            str(staged_path),
            "--calibration-pin",
            str(cal_path),
            "--calibration-sha256",
            cal_sha,
        ]
    )
    first_out = json.loads(capsys.readouterr().out)
    assert first_out["ok"] is True
    assert first_out["accepted_count"] == 1
    assert first_out["duplicate_count"] == 0
    assert first_out["staged_count"] == 0
    assert not staged_path.exists()

    # Byte-identical retry is idempotent.
    bridge.main(
        [
            "--ingest-decision11",
            str(diag_path),
            "--intake-db-path",
            str(intake_db),
            "--staged-path",
            str(staged_path),
            "--calibration-pin",
            str(cal_path),
            "--calibration-sha256",
            cal_sha,
        ]
    )
    retry_out = json.loads(capsys.readouterr().out)
    assert retry_out["ok"] is True
    assert retry_out["accepted_count"] == 0
    assert retry_out["duplicate_count"] == 1
    assert len(bridge.load_decision11_intake_state(intake_db)["tv_intake_receipts"]) == 1

    # 2. Valid LICENSED_LOCAL ENTRY envelope via CLI -> stages qty=1, semi_auto_confirmed=False.
    rb = _real_scanner_bundle(_VOL, "BUY", tmp_path / "scan")
    preview = _real_scanner_preview(rb, _VOL)
    assert preview is not None
    entry_env = _adapt_preview(preview, rb)
    entry_path = tmp_path / "entry_env.json"
    movers_path = tmp_path / "movers.json"
    ranking_path = tmp_path / "ranking.json"
    entry_cal_path = tmp_path / "entry_cal.json"
    entry_path.write_text(json.dumps(entry_env), encoding="utf-8")
    movers_path.write_text(json.dumps(rb["movers"]), encoding="utf-8")
    ranking_path.write_text(json.dumps(rb["ranking"]), encoding="utf-8")
    entry_cal_path.write_bytes(rb["cal"][1])
    monkeypatch.setattr(
        rc, "verify_release_code_digest", lambda release_dir=None: (SCAN_DIGEST, None)
    )
    monkeypatch.setattr(
        rc,
        "capture_observer_clock_evidence",
        lambda **kwargs: copy.deepcopy(rb["recv_clock"]),
    )
    bridge.main(
        [
            "--ingest-decision11",
            str(entry_path),
            "--intake-db-path",
            str(intake_db),
            "--staged-path",
            str(staged_path),
            "--movers-path",
            str(movers_path),
            "--ranking-path",
            str(ranking_path),
            "--calibration-pin",
            str(entry_cal_path),
            "--calibration-sha256",
            rb["cal"][2],
            "--historical-replay",
        ]
    )
    entry_out = json.loads(capsys.readouterr().out)
    assert entry_out["ok"] is True
    assert entry_out["accepted_count"] == 1
    assert entry_out["staged_count"] == 1
    staged_doc = json.loads(staged_path.read_text(encoding="utf-8"))
    assert staged_doc["paper_only"] is True
    assert staged_doc["semi_auto_confirmed"] is False
    assert staged_doc["live_execution_enabled"] is False
    assert len(staged_doc["presets"]) == 1
    assert staged_doc["presets"][0]["qty"] == 1
    assert staged_doc["presets"][0]["semi_auto_confirmed"] is False
    aid = staged_doc["presets"][0]["alert_id"]
    assert staged_doc["preset_contracts_by_alert_id"][aid]["input_form"] == "tv_decision11_intake"

    # 3. Disallowed origin envelope fails closed with SystemExit(1) and stages nothing.
    bad_env = copy.deepcopy(diag_env)
    bad_env["source_kind"] = "TV_SCRAPED_UNVERIFIED"
    bad_path = tmp_path / "bad_env.json"
    bad_path.write_text(json.dumps(bad_env), encoding="utf-8")
    with pytest.raises(SystemExit) as exc_info:
        bridge.main(
            [
                "--ingest-decision11",
                str(bad_path),
                "--intake-db-path",
                str(intake_db),
                "--staged-path",
                str(staged_path),
            ]
        )
    assert exc_info.value.code == 1
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["ok"] is False
    assert bad_out["rejected_count"] == 1
    assert bad_out["staged_count"] == 0

    # 4. Mixed batch [valid ENTRY, bad origin] fails closed and stages ZERO presets atomically.
    mixed_staged = tmp_path / "mixed_staged.json"
    mixed_db = tmp_path / "mixed_intake.duckdb"
    mixed_path = tmp_path / "mixed_batch.json"
    mixed_path.write_text(json.dumps([entry_env, bad_env]), encoding="utf-8")
    with pytest.raises(SystemExit) as mixed_exc:
        bridge.main(
            [
                "--ingest-decision11",
                str(mixed_path),
                "--intake-db-path",
                str(mixed_db),
                "--staged-path",
                str(mixed_staged),
                "--movers-path",
                str(movers_path),
                "--ranking-path",
                str(ranking_path),
                "--calibration-pin",
                str(entry_cal_path),
                "--calibration-sha256",
                rb["cal"][2],
                "--historical-replay",
            ]
        )
    assert mixed_exc.value.code == 1
    mixed_out = json.loads(capsys.readouterr().out)
    assert mixed_out["ok"] is False
    assert mixed_out["rejected_count"] == 1
    assert mixed_out["staged_count"] == 0
    assert not mixed_staged.exists()


def test_wave1b_bridge_cli_duplicate_recovery_refuses_expired_envelope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Envelope CLI duplicate recovery refuses staging when the duplicate is no longer fresh."""
    intake_db = tmp_path / "cli_exp_intake.duckdb"
    staged_path = tmp_path / "cli_exp_staged.json"
    rb = _real_scanner_bundle(_VOL, "BUY", tmp_path / "scan")
    preview = _real_scanner_preview(rb, _VOL)
    assert preview is not None
    entry_env = _adapt_preview(preview, rb)
    entry_path = tmp_path / "entry_env.json"
    movers_path = tmp_path / "movers.json"
    ranking_path = tmp_path / "ranking.json"
    entry_cal_path = tmp_path / "entry_cal.json"
    entry_path.write_text(json.dumps(entry_env), encoding="utf-8")
    movers_path.write_text(json.dumps(rb["movers"]), encoding="utf-8")
    ranking_path.write_text(json.dumps(rb["ranking"]), encoding="utf-8")
    entry_cal_path.write_bytes(rb["cal"][1])

    monkeypatch.setattr(
        rc, "verify_release_code_digest", lambda release_dir=None: (SCAN_DIGEST, None)
    )
    monkeypatch.setattr(
        rc,
        "capture_observer_clock_evidence",
        lambda **kwargs: copy.deepcopy(rb["recv_clock"]),
    )
    # First run: commit intake receipt without staging (--no-stage simulates pre-stage crash).
    bridge.main(
        [
            "--ingest-decision11",
            str(entry_path),
            "--intake-db-path",
            str(intake_db),
            "--staged-path",
            str(staged_path),
            "--movers-path",
            str(movers_path),
            "--ranking-path",
            str(ranking_path),
            "--calibration-pin",
            str(entry_cal_path),
            "--calibration-sha256",
            rb["cal"][2],
            "--no-stage",
            "--historical-replay",
        ]
    )
    first_out = json.loads(capsys.readouterr().out)
    assert first_out["ok"] is True
    assert first_out["accepted_count"] == 1
    assert first_out["staged_count"] == 0
    assert not staged_path.exists()

    # Second run 1 hour later: duplicate recovery MUST refuse staging the expired signal.
    stale_clock = copy.deepcopy(rb["recv_clock"])
    stale_dt = datetime.fromisoformat(stale_clock["wall_utc"]) + timedelta(hours=1)
    stale_clock["wall_utc"] = stale_dt.isoformat()
    stale_clock["boottime_ns"] = int(stale_clock["boottime_ns"]) + 3_600_000_000_000
    stale_clock["monotonic_ns"] = int(stale_clock["monotonic_ns"]) + 3_600_000_000_000
    monkeypatch.setattr(
        rc,
        "capture_observer_clock_evidence",
        lambda **kwargs: copy.deepcopy(stale_clock),
    )
    bridge.main(
        [
            "--ingest-decision11",
            str(entry_path),
            "--intake-db-path",
            str(intake_db),
            "--staged-path",
            str(staged_path),
            "--movers-path",
            str(movers_path),
            "--ranking-path",
            str(ranking_path),
            "--calibration-pin",
            str(entry_cal_path),
            "--calibration-sha256",
            rb["cal"][2],
            "--historical-replay",
        ]
    )
    stale_out = json.loads(capsys.readouterr().out)
    assert stale_out["ok"] is True
    assert stale_out["duplicate_count"] == 1
    assert stale_out["staged_count"] == 0
    assert stale_out["results"][0]["recovery_eligible"] is False
    assert (
        stale_out["results"][0]["recovery_refused_outcome"]
        == bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED
    )
    assert not staged_path.exists()
