"""Watched OpenBB projections of the scanner's v2 publication and terminal feed clocks."""

from __future__ import annotations

import json
import sqlite3
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from alpaca.data.enums import DataFeed

from tier0_sota.engine import classify_us_equity_session_et, us_equity_session_bounds_et
from tier0_sota.live.ranking_contract import (
    SOURCE_FRESHNESS_CEILING_SECONDS,
    WHOLE_MARKET_MOVERS_SCHEMA,
    build_scan_id,
    evaluate_daily_bar_finality,
)
from tier0_sota.live.scanner import resolve_session_market_feed
from tier0_sota.live.stage_manifest import extract_scan_code_digest
from tier0_sota.live.terminal_feed_store import (
    TERMINAL_FEED_MANIFEST_FILENAME,
    TERMINAL_FEED_MANIFEST_SCHEMA,
)
from tier0_sota.openbb_backend import display_store as store
from tier0_sota.openbb_backend.observations import (
    NA,
    coverage,
    denominators,
    exact_minutes,
    first_observations,
    move,
    number,
)
from tier0_sota.terminal.manifest import (
    MAX_ALLOWED_STALENESS_SEC,
    build_terminal_generation_manifest,
    evaluate_feed_clock_freshness,
    parse_utc_instant_strict,
)

NY = ZoneInfo("America/New_York")
MOVERS = "live_whole_market_movers_manifest.json"
RANKING = "grand_market_ranking_manifest.json"
ALERT_SETS = (
    "early_stage_ignition_movers",
    "first_hint_unusual_volume_movers",
    "unusual_volume_anomalies",
)
POOLS = ("full_market_top_movers", *ALERT_SETS, "entries")
# Display policy fixed before the session. Never optimize against the observed rows.
MIN_PRICE_USD = 1.0
# The feed is judged as a whole, never by one quiet name. Two limits, so either can move alone.
EVENT_MAX_LAG_S = MAX_ALLOWED_STALENESS_SEC  # newest event, before the terminal's publication
PUBLICATION_MAX_AGE_S = MAX_ALLOWED_STALENESS_SEC  # that publication, when the screen reads
OTHER_SESSION = "scan from another session"
LABELS = {"display_only": True, "order_eligible": False, "set": "WATCHED"}
WATCHED_VIEW = {
    "ranking_scope": "WATCHED ONLY",
    "seconds_status": "UNAVAILABLE · scanner v2 has no execution tape",
    # Event age is measurable. Neither the provider delay nor a five-second tape is supplied.
    "feed_delay_s": "UNKNOWN",
    "observed_5s": NA,
    "eligible_5s": NA,
}
NO_RANKS = {"rank": NA, "rank_signed": NA, "rank_1m": NA, "rank_signed_1m": NA, "rank_5s": NA}
NO_TOTALS = dict.fromkeys(
    (
        "queried",
        "loaded",
        "eligible",
        "observed",
        "ranked",
        "observed_1m",
        "ranked_1m",
        "drops",
        "coverage",
        "breadth_pct",
    ),
    NA,
)
# Display boundary supplied by the desk. No horizon, grade or account inference.
DEFINITION_UTC = datetime(2026, 12, 14, 5, 14, 59, tzinfo=UTC)
type Row = dict[str, Any]
type Reader = Callable[[Path], Row]
_INVALID = (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError)
_STATE_ERRORS = (OSError, sqlite3.Error, *_INVALID)


@dataclass(frozen=True)
class DestinationReceipt:
    identity: str
    received: datetime
    destination: str


def _safe_parse_utc(raw: Any) -> datetime | None:
    try:
        return parse_utc_instant_strict(raw)
    except (ValueError, TypeError, OverflowError):
        return None


def alert_evidence(
    emitted: str | None,
    *,
    identity: str | None = None,
    receipt: DestinationReceipt | None = None,
    reported_grade: str | None = None,
    missing_reason: str | None = None,
    later_revised: bool | None = None,
) -> Row:
    """Render supplied evidence. No scanner field attests delivery, a deadline or a grade."""
    stamp = _safe_parse_utc(emitted)
    fields: Row = {
        "definition_status": "UNKNOWN",
        "delivery_status": "UNKNOWN",
        "delivered_utc": "UNKNOWN",
        "receipt_source": "UNKNOWN",
        "outcome_status": "UNKNOWN",
        "grade_status": "UNKNOWN",
        "pending_reason": "UNKNOWN",
        "missing_reason": "UNKNOWN",
        "decided_on_later_revised_event": "UNKNOWN" if later_revised is None else later_revised,
    }
    if stamp is None:
        return fields
    if stamp < DEFINITION_UTC:
        fields.update(definition_status="PRE_DEFINITION", pending_reason="before definition")
    else:
        fields["definition_status"] = "AT_OR_AFTER_DEFINITION"
        if reported_grade == "NOT_YET_DUE":
            fields.update(grade_status=reported_grade, pending_reason="not yet due")
        elif reported_grade == "DUE_MISSING" and missing_reason and missing_reason.strip():
            fields.update(grade_status=reported_grade, missing_reason=missing_reason)
    if receipt and identity and identity == receipt.identity and receipt.destination.strip():
        received = parse_utc_instant_strict(receipt.received)
        if received and received >= stamp:
            fields.update(
                delivery_status="RECEIVED",
                delivered_utc=received.isoformat(),
                receipt_source=receipt.destination,
            )
    return fields


def current_feed(now: datetime) -> Row:
    ns = int(now.timestamp()) * 1_000_000_000
    session = classify_us_equity_session_et(ns)
    feed = resolve_session_market_feed(session, ns)
    et = now.astimezone(NY)
    day = et.date() - timedelta(days=et.hour < 20)
    boats = datetime(day.year, day.month, day.day, 20, tzinfo=NY).astimezone(UTC)
    bounds = us_equity_session_bounds_et(day + timedelta(days=1))
    sip_start = None
    if bounds:
        # The scanner switches once during the night, or at premarket on older dates.
        minutes = range(int(boats.timestamp()), int(bounds.pre_open.timestamp()), 60)
        offset = bisect_left(
            minutes,
            True,
            key=lambda ts: resolve_session_market_feed("OVERNIGHT", ts * 10**9) == DataFeed.SIP,
        )
        sip_start = (boats + timedelta(minutes=offset)).isoformat()
    return {
        "session": session,
        "feed_source": f"alpaca_{feed.value}" if session != "CLOSED" else NA,
        "boats_start_utc": boats.isoformat() if bounds else None,
        "sip_start_utc": sip_start,
    }


def validate_scan(scan: Row) -> str:
    """Use the writer's scan identity and require every emitted pool, including empty ones."""
    digest = extract_scan_code_digest(scan)
    sweep = scan["full_market_sweep_summary"]
    raw_observer = scan.get("observer", {})
    if not isinstance(raw_observer, dict):
        raise ValueError("invalid scanner observer")
    observer: Row = raw_observer
    raw_stages = observer.get("stage_status", {})
    if not isinstance(raw_stages, dict):
        raise ValueError("invalid scanner stage_status")
    stages: Row = raw_stages
    if (
        scan["schema_version"] != WHOLE_MARKET_MOVERS_SCHEMA
        or not digest
        or _safe_parse_utc(scan["generated_at_utc"]) is None
        or scan["market_data_feed"] not in {"boats", "sip"}
        or not isinstance(scan["feed_sources"], list)
        or f"alpaca_{scan['market_data_feed']}" not in scan["feed_sources"]
        or observer.get("degraded_count", 0) != 0
        or scan.get("live_execution_enabled", False) is not False
        or scan.get("synthetic")
        or scan.get("delayed")
        or sweep["enabled"] is not True
        or type(sweep["universe_scanned"]) is not int
        or sweep["universe_scanned"] < 1
        or sweep.get("error")
        or sweep.get("failed")
        or sweep.get("status", "ok") not in {"ok", "OK", "COMPLETE"}
        or any(state != "ok" for state in stages.values())
    ):
        raise ValueError("invalid scanner source")
    emitted = parse_utc_instant_strict(scan["generated_at_utc"])
    if not emitted:
        raise ValueError("missing scan clock")
    publication = current_feed(emitted)
    if publication["feed_source"] != f"alpaca_{scan['market_data_feed']}":
        raise ValueError("wrong feed at emission")
    for pool in POOLS:
        if not isinstance(scan[pool], list):
            raise ValueError("invalid pool")
        for row in scan[pool]:
            if row.get("session") and row["session"] != publication["session"]:
                raise ValueError("other-session mover")
            if row.get("synthetic") or row.get("delayed"):
                raise ValueError("unverified observation")
            if not isinstance(row["symbol"], str) or not row["symbol"].strip():
                raise ValueError("missing symbol")
            if pool in ALERT_SETS and (
                not isinstance(row["stage"], str) or not row["stage"].strip()
            ):
                raise ValueError("missing alert class")
    return build_scan_id(scan["generated_at_utc"], digest)


def _last_regular_session(before: datetime) -> date:
    day = before.astimezone(NY).date()
    while not (bounds := us_equity_session_bounds_et(day)) or bounds.regular_close > before:
        day -= timedelta(days=1)
    return day


def prior_close(row: Row, scan_id: str, emitted: str, session: date) -> Row:
    raw_slots = row.get("mtf_bar_slots")
    raw_daily = raw_slots.get("1D") if isinstance(raw_slots, dict) else None
    slot = raw_daily if isinstance(raw_daily, dict) else {}
    daily = evaluate_daily_bar_finality(
        slot, expected_symbol=row["symbol"], expected_scan_id=scan_id, as_of_utc=emitted
    )
    raw_proof = slot.get("prior_session_evidence")
    proof = raw_proof if isinstance(raw_proof, dict) else {}
    prior = number(proof.get("prior_close"))
    factor = number(proof.get("split_factor"))
    adjusted = proof.get("split_adjusted")
    closed = _safe_parse_utc(daily["prior_close_utc"])
    dates = {daily["prior_session_date"], proof.get("prior_session_date")}
    if (
        daily["prior_bar_state"] != "CLOSED"
        or slot.get("producer_finality", {}).get("finality_source")
        != "alpaca_snapshot_previous_daily_bar"
        or proof.get("prior_close_fallback_used") is not False
        or slot.get("prior_close_fallback_used") is True
        or prior is None
        or prior <= 0
        or factor is None
        or factor <= 0
        or type(adjusted) is not bool
        or adjusted != (factor != 1)
        or closed is None
        or closed.astimezone(NY).date() != session
        or dates != {session.isoformat()}
        # A newer scanner also dates the close on the row. All dates must agree.
        or row.get("prior_close_date", session.isoformat()) != session.isoformat()
    ):
        return {"prior_close": NA, "prior_close_utc": NA, "adjustment": NA}
    # The scanner has already applied the split factor to this value.
    return {
        "prior_close": prior,
        "prior_close_utc": daily["prior_close_utc"],
        "adjustment": f"split x{factor:g}" if adjusted else "raw",
    }


def _rank(rows: list[Row], field: str, target: str, signed: str) -> None:
    eligible = [r for r in rows if r["ranking_status"] == "CURRENT" and r[field] != NA]
    eligible.sort(key=lambda r: (-abs(r[field]), r["symbol"]))
    for index, row in enumerate(eligible, 1):
        row[target] = index
    eligible.sort(key=lambda r: (-r[field], r["symbol"]))
    for index, row in enumerate(eligible, 1):
        row[signed] = index


def _feed_state(terminal: Row, event: Any, now: datetime, start: datetime | None) -> str:
    """CURRENT only while the newest event of any name and the publication are both recent."""
    published = _safe_parse_utc(terminal.get("published_at_utc"))
    stamp = _safe_parse_utc(event)
    clocks = ((stamp, published, EVENT_MAX_LAG_S), (published, now, PUBLICATION_MAX_AGE_S))
    states = {
        evaluate_feed_clock_freshness(clock, at, max_allowed_staleness_sec=limit)[0]
        for clock, at, limit in clocks
    }
    if "UNAVAILABLE" in states or stamp is None or start is None:
        return NA
    live = states == {"CURRENT"} and terminal.get("status") == "SUPERVISING" and stamp >= start
    return "CURRENT" if live else "STALE"


def _subscriptions(terminal: Row) -> set[str]:
    if (
        terminal["schema_version"] != TERMINAL_FEED_MANIFEST_SCHEMA
        or terminal.get("live_execution_enabled") is not False
        or terminal.get("read_only") is not True
        or terminal.get("delayed")
        or terminal.get("synthetic")
        or not isinstance(terminal["subscribed_symbols"], list)
    ):
        raise ValueError("invalid terminal source")
    watched = set(terminal["subscribed_symbols"])
    if not watched or any(not isinstance(s, str) or not s.strip() for s in watched):
        raise ValueError("unavailable watched set")
    return watched


def project(
    scan: Row,
    terminal: Row,
    scan_id: str,
    now: datetime,
    schedule: Row,
    types: dict[str, str],
    listing: str,
) -> list[Row]:
    """Intersect subscriptions with the scanner pools. Never infer whole-market coverage."""
    feed = DataFeed(scan["market_data_feed"])
    emitted = scan["generated_at_utc"]
    start = parse_utc_instant_strict(schedule.get(f"{feed.value}_start_utc"))
    stamp = parse_utc_instant_strict(emitted)
    session = schedule["session"]
    opened = parse_utc_instant_strict(schedule.get("boats_start_utc"))  # 20:00 New York
    bounds = us_equity_session_bounds_et(now.astimezone(NY).date())
    if bounds and session in {"PRE_MARKET", "RTH", "AFTER_HOURS"}:
        opened = {
            "PRE_MARKET": bounds.pre_open,
            "RTH": bounds.regular_open,
            "AFTER_HOURS": bounds.regular_close,
        }[session].astimezone(UTC)
    if stamp and (current_feed(stamp)["session"] != session or (opened and stamp < opened)):
        raise ValueError(OTHER_SESSION)
    if (
        not stamp
        or (start and stamp < start)
        or schedule["feed_source"] != f"alpaca_{feed.value}"
        or terminal.get("session") != schedule["session"]
        or not isinstance(terminal["symbols"], dict)
    ):
        raise ValueError("feed transition or invalid terminal source")
    watched = _subscriptions(terminal)
    records = {name: rec for name, rec in terminal["symbols"].items() if isinstance(rec, dict)}
    regular = session == "RTH"
    if start and opened:
        start = max(start, opened)
    events = terminal.get("feed_last_event_utc")
    event = events.get(feed.value) if isinstance(events, dict) else None
    live = _feed_state(terminal, event, now, start)
    clocks = {
        "terminal_published_utc": terminal.get("published_at_utc") or NA,
        "terminal_age_s": _age(terminal.get("published_at_utc"), now),
        "newest_event_utc": event or NA,
        "event_age_s": _age(event, now),
    }
    base = _last_regular_session(stamp)
    candidates: dict[str, Row] = {}
    alerts: dict[str, set[str]] = {}
    for pool in POOLS:
        for item in scan[pool]:
            symbol = item["symbol"]
            if symbol in watched:
                candidates.setdefault(symbol, item)
                if pool in ALERT_SETS:
                    alerts.setdefault(symbol, set()).add(item["stage"])
    rows: list[Row] = []
    for symbol, item in candidates.items():
        rec = records.get(symbol, {})
        match = (
            rec.get("symbol") == symbol
            and rec.get("subscribed") is True
            and rec.get("feed") == feed.value
            and not rec.get("synthetic")
            and not rec.get("delayed")
        )
        trade = rec.get("last_trade_utc") if match else None
        age = _age(trade, now)
        executed = _safe_parse_utc(trade)
        traded = bool(age != NA and executed and start and executed >= start)
        kind = types.get(symbol, store.UNKNOWN)
        price = number(item.get("last_price"))
        priced = _safe_parse_utc(item.get("latest_trade_timestamp_utc"))
        prior = prior_close(item, scan_id, emitted, base)
        halted = True in (rec.get("halted"), item.get("halted"), item.get("halt_latched"))
        foreign = bool(priced and opened and priced < opened)
        told = _safe_parse_utc(item.get("status_timestamp_utc"))
        observed = bool(told and opened and opened <= told <= now) and item.get("status_observed")
        shown = age != NA and not halted and not foreign
        gain = move(price, prior["prior_close"]) if shown else NA
        status = NA if halted or age == NA else live if traded else "STALE"
        # One reason, the first that fits.
        reason = ""
        if kind != "stock":
            reason = kind
        elif halted:
            reason = "halted"
        elif price is None or price <= 0:
            reason = "no valid price"
        elif not traded:  # section 10 of the terms wants this before a price of another session
            reason = "no trade record in this session"
        elif foreign:
            reason = "no valid price"
        rankable = not reason and price is not None and price >= MIN_PRICE_USD
        if not reason and gain == NA:
            reason = "missing prior regular close"
        elif not reason and not rankable:
            reason = "below the display floor"
        minutes = exact_minutes(
            rec if regular and age != NA and not halted else {}, feed, now, start
        )
        rows.append(
            {
                **LABELS,
                **WATCHED_VIEW,
                **schedule,
                **prior,
                **minutes,
                "minute_horizons": NA,
                "minute_reason": "no outcome source" if regular else "outside RTH",
                **alert_evidence(emitted if symbol in alerts else None),
                "emission_status": "EMITTED" if symbol in alerts else "NONE",
                "symbol": symbol,
                "symbol_coverage": "COVERED"
                if status == "CURRENT" and price and price > 0
                else "UNCOVERED",
                "instrument": kind,
                "generated_at_utc": emitted,
                "source": MOVERS,
                "source_status": "AVAILABLE",
                "listing": listing,
                "feed_status": status,
                "feed_age_s": age,
                "last_feed_trade_utc": trade or NA,
                **clocks,
                "last_price": price if price and price > 0 and age != NA else NA,
                "scan_price": price if price and price > 0 and age != NA else NA,
                "scan_price_utc": priced.isoformat() if priced else "price time not supplied",
                "price_source": "scanner snapshot",
                "last_price_source": "scanner snapshot",
                "coverage_source": "SIP consolidated" if feed == DataFeed.SIP else "BOATS ATS",
                "prior_source": "Alpaca previous regular daily close",
                "session_move_pct": gain,
                "price_floor_usd": MIN_PRICE_USD,
                "drop_reason": reason,
                "trading_status": "halted"
                if halted
                else "status observed"
                if observed is True
                else "status not observed",
                "alert_classes": ", ".join(sorted(alerts.get(symbol, ()))) or "NONE",
                **NO_RANKS,
                "ranking_status": "CURRENT" if rankable else NA,
            }
        )
    # The terminal subscriptions define membership. Absence from a capped scanner
    # pool explains a gap, but cannot remove that name from the watched view.
    for symbol in watched - candidates.keys():
        kind = types.get(symbol, store.UNKNOWN)
        halted = records.get(symbol, {}).get("halted") is True
        rows.append(
            _unavailable(now, schedule, "not loaded" if kind == "stock" else kind, emitted)
            | {
                "symbol": symbol,
                "instrument": kind,
                "trading_status": "halted" if halted else "status not observed",
                "listing": listing,
                "generated_at_utc": emitted,
                **clocks,
            }
        )
    if live != "CURRENT":
        lost = {
            "drop_reason": "feed not live",
            "ranking_status": NA,
            "symbol_coverage": "UNCOVERED",
        }
        rows.sort(key=lambda row: (row["instrument"], row["symbol"]))
        return [row | NO_TOTALS | lost for row in rows]
    _rank(rows, "session_move_pct", "rank", "rank_signed")
    _rank(rows, "move_1m_pct", "rank_1m", "rank_signed_1m")
    # A name that lacks only its prior close stays eligible and keeps its one-minute rank.
    eligible = sum(row["ranking_status"] == "CURRENT" for row in rows)
    for row in rows:
        if row["drop_reason"]:
            row["ranking_status"] = NA
    ranked = [row for row in rows if row["rank"] != NA]
    counts = denominators(len(watched), len(candidates), eligible, len(ranked))
    drops = Counter(row["drop_reason"] for row in rows if row["drop_reason"])
    summary = {
        **counts,
        "observed": sum(row["symbol_coverage"] == "COVERED" for row in rows),
        "observed_1m": sum(row["move_1m_pct"] != NA for row in rows),
        "ranked_1m": sum(row["rank_1m"] != NA for row in rows),
        "drops": ", ".join(f"{key} ({n})" for key, n in sorted(drops.items())) or "NONE",
        "breadth_pct": round(
            sum(float(r["session_move_pct"]) > 0 for r in ranked) / len(ranked) * 100, 2
        )
        if ranked
        else NA,
        # The scanner publishes top pools, never an exhaustive bars page receipt.
        "coverage": coverage(watched, set(candidates), capped=True, continuation=False),
    }
    rows.sort(key=lambda row: (row["rank"] == NA, row["rank"], row["instrument"], row["symbol"]))
    return [row | summary for row in rows]


def _fault(schedule: Row, source: str, exc: Exception) -> str:
    if schedule["session"] == "CLOSED":
        return "no session is running"
    return OTHER_SESSION if str(exc) == OTHER_SESSION else f"{source}_{type(exc).__name__}"


def _age(raw: Any, now: datetime) -> float | str:
    stamp = _safe_parse_utc(raw)
    return (now - stamp).total_seconds() if stamp and stamp <= now else NA


def _unavailable(now: datetime, schedule: Row, reason: str, emitted: Any = None) -> Row:
    return {
        **LABELS,
        **WATCHED_VIEW,
        **schedule,
        "symbol": NA,
        "source_status": "UNKNOWN",
        **NO_TOTALS,
        "symbol_coverage": "UNCOVERED",
        "emission_status": NA,
        **alert_evidence(None),
        "minute_outcome": "MISSING",
        "minute_horizons": NA,
        "minute_reason": "unavailable source",
        "last_price": NA,
        "scan_price": NA,
        "scan_price_utc": NA,
        "trading_status": NA,
        "last_feed_trade_utc": NA,
        "ranking_status": NA,
        "feed_status": NA,
        "source": MOVERS,
        "source_age_s": _age(emitted, now),
        "feed_age_s": NA,
        "terminal_published_utc": NA,
        "terminal_age_s": NA,
        "newest_event_utc": NA,
        "drop_reason": reason,
        **NO_RANKS,
        "move_1m_pct": NA,
        "move_5m_pct": NA,
        "move_15m_pct": NA,
        "session_move_pct": NA,
        "price_floor_usd": MIN_PRICE_USD,
    }


def _stale(rows: list[Row], now: datetime, reason: str = "STALE_SCANNER") -> list[Row]:
    return [
        {
            **row,
            **LABELS,
            **WATCHED_VIEW,
            **alert_evidence(
                row["generated_at_utc"] if row.get("emission_status") == "EMITTED" else None
            ),
            "symbol_coverage": "UNCOVERED",
            "source_status": "STALE",
            "ranking_status": "STALE",
            **NO_TOTALS,
            "drop_reason": reason,
            "feed_status": "STALE",
            "source_age_s": _age(row["generated_at_utc"], now),
            "feed_age_s": _age(row["last_feed_trade_utc"], now),
            "event_age_s": _age(row["newest_event_utc"], now),
            "terminal_age_s": _age(row.get("terminal_published_utc"), now),
            **NO_RANKS,
        }
        for row in rows
    ]


def _uncovered(error: Row, prior: list[Row], manifest_dir: Path, read: Reader) -> list[Row]:
    """Retain known names even when no usable scan or cached generation exists."""
    try:
        watched = _subscriptions(read(manifest_dir / TERMINAL_FEED_MANIFEST_FILENAME))
    except (OSError, *_INVALID) as exc:
        error = error | {"drop_reason": f"{error['drop_reason']}, TERMINAL_{type(exc).__name__}"}
        watched = set()
    # A retained generation proves identity and age only. Clear prior measurements,
    # alerts and quote overlays when the current source cannot be read.
    metadata = {
        "symbol",
        "generation_hash",
        "scan_id",
        "generated_at_utc",
        "source_age_s",
        "feed_age_s",
        "feed_source",
        "feed_status",
        "ranking_status",
    }
    retained = [error | {key: row[key] for key in metadata if key in row} for row in prior]
    unseen = watched - {row["symbol"] for row in prior}
    gaps = [error | {"symbol": symbol} for symbol in sorted(unseen)]
    return [error, *retained, *gaps] if prior or not gaps else gaps


def _history(db: sqlite3.Connection, before: int | None) -> list[Row]:
    rows = []
    for seq, identity, emitted, feed, pool, payload in db.execute(
        """SELECT seq, identity, emitted, feed, pool, payload FROM alerts
           WHERE seq < ? ORDER BY seq DESC LIMIT 250""",
        (before if before is not None else 2**63 - 1,),
    ):
        item = json.loads(payload)
        stamp = _safe_parse_utc(emitted)
        session = current_feed(stamp)["session"] if stamp else NA
        raw_slots = item.get("mtf_bar_slots")
        raw_minute = raw_slots.get("1m") if isinstance(raw_slots, dict) else None
        slot = raw_minute if isinstance(raw_minute, dict) else {}
        revisions = number(slot.get("revision_count"))
        minute = "MISSING"
        if revisions is not None and revisions > 0:
            minute = "REVISED"
        elif (
            revisions == 0
            and slot.get("bar_complete") is True
            and slot.get("bar_state") == "CLOSED"
        ):
            minute = "ORIGINAL"
        rows.append(
            {
                **LABELS,
                **alert_evidence(emitted, identity=identity),
                **first_observations(()),
                "scan_id": json.loads(identity)[0],
                "declared_side": item.get("side")
                if item.get("side") in ("BUY", "SELL", "LONG", "SHORT")
                else "no side",
                "emission_session": session,
                "emission_date_et": stamp.astimezone(NY).date().isoformat() if stamp else NA,
                "minute_horizons": NA,
                "minute_reason": "no outcome source" if session == "RTH" else "outside RTH",
                "emission_status": "EMITTED",
                "minute_outcome": minute,
                "seq": seq,
                "symbol": item["symbol"],
                "emitted_utc": emitted,
                "class": item["stage"],
                "feed": feed,
                "set": pool,
                "status": "HISTORY",
                "last_price": number(item.get("last_price")) or NA,
                "tod_rvol": value if (value := number(item.get("tod_rvol"))) is not None else NA,
                "format": "SQLite",
            }
        )
    return rows


def _capture(db: sqlite3.Connection, scan: Row, scan_id: str, emitted: str, schedule: Row) -> Row:
    feed = scan["market_data_feed"]
    for pool in ALERT_SETS:
        for item in scan[pool]:
            store.append_alert(db, scan_id, emitted, feed, pool, item)
    # Report the first scan we saw in the scheduled window. Neither clock is a
    # claim to have witnessed a provider subscription change.
    scheduled = schedule.get(f"{feed}_start_utc")
    stamp = parse_utc_instant_strict(emitted)
    if (
        scheduled
        and stamp
        and schedule["feed_source"] == f"alpaca_{feed}"
        and (stamp >= datetime.fromisoformat(scheduled))
    ):
        db.execute("INSERT OR IGNORE INTO feed_windows VALUES (?, ?)", (scheduled, emitted))
    windows = dict(
        db.execute(
            "SELECT scheduled, first_scan FROM feed_windows WHERE scheduled IN (?, ?)",
            (schedule.get("boats_start_utc"), schedule.get("sip_start_utc")),
        )
    )
    return {
        f"{name}_first_scan_utc": windows.get(schedule.get(f"{name}_start_utc"), NA)
        for name in ("boats", "sip")
    }


def _display_scan_id(manifest_dir: Path, read: Reader, scan: Row, scan_id: str) -> str:
    explicit_scan = scan.get("scan_id")
    if isinstance(explicit_scan, str) and explicit_scan.strip():
        return explicit_scan.strip()
    ranking = scan.get("grand_market_ranking")
    if ranking is None:
        try:
            ranking = read(manifest_dir / RANKING)
        except (OSError, *_INVALID):
            ranking = None
    if isinstance(ranking, dict):
        explicit_rank = ranking.get("scan_id")
        if isinstance(explicit_rank, str) and explicit_rank.strip():
            scan_stamp = _safe_parse_utc(scan.get("generated_at_utc"))
            rank_stamp = _safe_parse_utc(
                ranking.get("generated_at_utc") or ranking.get("as_of_utc")
            )
            if scan_stamp is not None and rank_stamp == scan_stamp:
                return explicit_rank.strip()
    return scan_id


def _snapshot(
    manifest_dir: Path,
    read: Reader,
    scan: Row,
    scan_id: str,
    display_scan_id: str,
    clock: Callable[[], datetime],
) -> list[Row]:
    terminal = read(manifest_dir / TERMINAL_FEED_MANIFEST_FILENAME)
    ranking = scan.get("grand_market_ranking")
    if ranking is None:
        try:
            ranking = read(manifest_dir / RANKING)
        except FileNotFoundError:
            ranking = scan
    # Read first, then look at the clock: the terminal publishes while the files are read.
    now = clock()
    types, listing = store.listings(now)
    rows = project(scan, terminal, scan_id, now, current_feed(now), types, listing)
    manifest = build_terminal_generation_manifest(
        manifest_dir=manifest_dir,
        ranking_manifest=ranking,
        feed_snapshot=terminal,
        evaluated_at_utc=now.isoformat(),
    )
    for row in rows:
        row.update(generation_hash=manifest.generation_hash, scan_id=display_scan_id)
    return rows


def display(
    manifest_dir: Path,
    protected: Sequence[Path],
    read: Reader,
    clock: Callable[[], datetime],
    *,
    history: bool = False,
    before: int | None = None,
) -> list[Row]:
    """All delivery paths use the same projection and private append-only alert table."""
    now = clock()
    schedule = current_feed(now)
    emitted: str | None = None
    try:
        store.validate_root([manifest_dir, *protected])
    except _STATE_ERRORS:
        return [_unavailable(now, schedule, "UNSAFE_DISPLAY_PATH")]
    try:
        scan = read(manifest_dir / MOVERS)
        emitted = scan["generated_at_utc"]
        if not isinstance(emitted, str):
            raise ValueError("missing timestamp")
        scan_id = validate_scan(scan)
        age = _age(emitted, now)
        if isinstance(age, str):
            raise ValueError("invalid generation clock")
    except (OSError, *_INVALID) as exc:
        error = _unavailable(now, schedule, _fault(schedule, "SCANNER", exc), emitted)
        try:
            with store.database(create=False) as db:
                prior = _history(db, before) if history else _stale(store.previous(db), now)
        except FileNotFoundError:
            prior = []
        except _STATE_ERRORS:
            error["history_status"] = NA
            return [error]
        return [error, *prior] if history else _uncovered(error, prior, manifest_dir, read)

    # A missing terminal clock cannot invalidate an independently emitted scanner alert.
    display_scan_id = _display_scan_id(manifest_dir, read, scan, scan_id)
    failure = None
    rows: list[Row] = []
    if not history:
        try:
            rows = _snapshot(manifest_dir, read, scan, scan_id, display_scan_id, clock)
        except (OSError, *_INVALID) as exc:
            failure = _unavailable(now, schedule, _fault(schedule, "SNAPSHOT", exc), emitted)

    try:
        with store.database(create=True) as db:
            prior = store.previous(db)
            stamp = _safe_parse_utc(emitted)
            previous_stamp = _safe_parse_utc(prior[0]["generated_at_utc"]) if prior else None
            seen_stamps = [
                ts
                for (raw_ts,) in db.execute("SELECT DISTINCT emitted FROM alerts")
                if (ts := _safe_parse_utc(raw_ts)) is not None
            ]
            if previous_stamp is not None:
                seen_stamps.append(previous_stamp)
            watermark = max(seen_stamps) if seen_stamps else None
            is_replay = bool(watermark and stamp and stamp < watermark)
            if is_replay:
                if history:
                    log = _history(db, before)
                    if age > SOURCE_FRESHNESS_CEILING_SECONDS:
                        return [_unavailable(now, schedule, "STALE_SCANNER", emitted), *log]
                    return log or [_unavailable(now, schedule, "NO_ALERTS", emitted)]
                return [
                    _unavailable(now, schedule, "REPLAY", emitted),
                    *_stale(prior, now, "REPLAY"),
                ]
            switches = _capture(db, scan, display_scan_id, emitted, schedule)
            if history:
                log = _history(db, before)
                if age > SOURCE_FRESHNESS_CEILING_SECONDS:
                    return [_unavailable(now, schedule, "STALE_SCANNER", emitted), *log]
                return log or [_unavailable(now, schedule, "NO_ALERTS", emitted)]
            if failure:
                return _uncovered(failure | switches, _stale(prior, now), manifest_dir, read)
            for row in rows:
                row.update(switches, source_age_s=age)
            if not any(scan[pool] for pool in POOLS):
                error = _unavailable(now, schedule, "EMPTY_SCANNER", emitted) | switches
                retained = {row["symbol"] for row in prior}
                prior.extend(row for row in rows if row["symbol"] not in retained)
                return [error, *_stale(prior, now, "EMPTY_SCANNER")]
            if age > SOURCE_FRESHNESS_CEILING_SECONDS:
                return _stale(rows, now)
            if any(row["feed_status"] == "CURRENT" for row in rows) and stamp != previous_stamp:
                db.execute(
                    "INSERT OR REPLACE INTO snapshot VALUES(1, ?)",
                    (json.dumps(rows, allow_nan=False),),
                )
        return rows
    except _STATE_ERRORS as exc:
        return [_unavailable(now, schedule, f"DISPLAY_STATE_{type(exc).__name__}", emitted)]
