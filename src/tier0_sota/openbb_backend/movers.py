"""Watched OpenBB projections of the scanner's v2 publication and terminal feed clocks."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from alpaca.data.enums import DataFeed

from tier0_sota.engine import classify_us_equity_session_et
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
    move,
    number,
)
from tier0_sota.terminal.manifest import (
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
LABELS = {"display_only": True, "order_eligible": False, "set": "WATCHED"}
# Display boundary supplied by the desk. No horizon, grade or account inference.
DEFINITION_UTC = datetime(2026, 12, 14, 5, 14, 59, tzinfo=UTC)
type Row = dict[str, Any]
type Reader = Callable[[Path], Row]
_INVALID = (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError)
_STATE_ERRORS = (OSError, sqlite3.Error, *_INVALID)


def alert_evidence(emitted: str | None, *, reported_grade: str | None = None) -> Row:
    """Render evidence only. The scanner supplies no grade status or destination receipt."""
    stamp = parse_utc_instant_strict(emitted)
    definition = "UNKNOWN"
    grade = "UNKNOWN"
    if stamp is not None:
        if stamp < DEFINITION_UTC:
            definition = "PRE_DEFINITION"
        else:
            definition = "AT_OR_AFTER_DEFINITION"
            if reported_grade in ("NOT_YET_DUE", "DUE_MISSING"):
                grade = reported_grade
    return {
        "definition_status": definition,
        "delivery_status": "UNKNOWN",
        "delivered_utc": "UNKNOWN",
        "outcome_status": "UNKNOWN",
        "grade_status": grade,
    }


def current_feed(now: datetime) -> Row:
    ns = int(now.timestamp()) * 1_000_000_000
    session = classify_us_equity_session_et(ns)
    feed = resolve_session_market_feed(session, ns)
    et = now.astimezone(NY)
    day = et.date() - timedelta(days=et.hour < 20)
    return {
        "session": session,
        "feed_source": f"alpaca_{feed.value}" if session != "CLOSED" else NA,
        "boats_start_utc": datetime(day.year, day.month, day.day, 20, tzinfo=NY)
        .astimezone(UTC)
        .isoformat(),
        "sip_start_utc": datetime(day.year, day.month, day.day, 21, tzinfo=NY)
        .astimezone(UTC)
        .isoformat(),
    }


def validate_scan(scan: Row) -> str:
    """Use the writer's scan identity and require every emitted pool, including empty ones."""
    digest = extract_scan_code_digest(scan)
    sweep = scan["full_market_sweep_summary"]
    stages = scan.get("observer", {}).get("stage_status", {})
    if (
        scan["schema_version"] != WHOLE_MARKET_MOVERS_SCHEMA
        or not digest
        or parse_utc_instant_strict(scan["generated_at_utc"]) is None
        or scan["market_data_feed"] not in {"boats", "sip"}
        or not isinstance(scan["feed_sources"], list)
        or f"alpaca_{scan['market_data_feed']}" not in scan["feed_sources"]
        or scan.get("observer", {}).get("degraded_count", 0) != 0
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
    for pool in POOLS:
        if not isinstance(scan[pool], list):
            raise ValueError("invalid pool")
        for row in scan[pool]:
            if row.get("synthetic") or row.get("delayed"):
                raise ValueError("unverified observation")
            if not isinstance(row["symbol"], str) or not row["symbol"].strip():
                raise ValueError("missing symbol")
            if pool in ALERT_SETS and (
                not isinstance(row["stage"], str) or not row["stage"].strip()
            ):
                raise ValueError("missing alert class")
    return build_scan_id(scan["generated_at_utc"], digest)


def prior_close(row: Row, scan_id: str, emitted: str) -> Row:
    slot = row.get("mtf_bar_slots", {}).get("1D", {})
    daily = evaluate_daily_bar_finality(
        slot, expected_symbol=row["symbol"], expected_scan_id=scan_id, as_of_utc=emitted
    )
    proof = slot.get("prior_session_evidence", {})
    prior = number(proof.get("prior_close"))
    factor = number(proof.get("split_factor"))
    adjusted = proof.get("split_adjusted")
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
    ):
        return {"prior_close": NA, "prior_close_utc": NA, "adjustment": NA}
    # The scanner has already applied the split factor to this value.
    return {
        "prior_close": prior,
        "prior_close_utc": daily["prior_close_utc"],
        "adjustment": f"split x{factor:g}" if adjusted else "raw",
    }


def _rank(rows: list[Row], field: str, target: str) -> None:
    eligible = [r for r in rows if not r["drop_reason"] and r[field] != NA]
    eligible.sort(key=lambda r: (-abs(r[field]), r["symbol"]))
    for index, row in enumerate(eligible, 1):
        row[target] = index


def _window_clock(raw: Any, now: datetime, start: datetime | None) -> tuple[str, float | None]:
    status, age = evaluate_feed_clock_freshness(raw, now)
    stamp = parse_utc_instant_strict(raw)
    if status == "CURRENT" and start and stamp and stamp < start:
        return "STALE", age
    return status, age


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
    if (
        not stamp
        or (start and stamp < start)
        or schedule["feed_source"] != f"alpaca_{feed.value}"
        or terminal.get("session") != schedule["session"]
        or not isinstance(terminal["symbols"], dict)
    ):
        raise ValueError("feed transition or invalid terminal source")
    watched = _subscriptions(terminal)
    event = terminal["feed_last_event_utc"].get(feed.value)
    event_state, event_age = _window_clock(event, now, start)
    published = terminal.get("published_at_utc")
    publish_state, publish_age = _window_clock(published, now, start)
    if publish_state != "CURRENT":
        event_state = publish_state
    elif terminal["status"] != "SUPERVISING":
        event_state = "STALE" if event_age is not None else NA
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
        rec = terminal["symbols"].get(symbol, {})
        match = (
            rec.get("symbol") == symbol
            and rec.get("subscribed") is True
            and rec.get("feed") == feed.value
            and not rec.get("synthetic")
            and not rec.get("delayed")
        )
        trade = rec.get("last_trade_utc") if match else None
        status, age = _window_clock(trade, now, start)
        if status == "CURRENT" and event_state != "CURRENT":
            status = event_state
        kind = types.get(symbol, "type unknown")
        price = number(item.get("last_price"))
        prior = prior_close(item, scan_id, emitted)
        halted = rec.get("halted") is True or item.get("halted") is True
        reason = ""
        if halted:
            reason = "halted"
            status = NA
        elif status != "CURRENT":
            reason = "no current print"
        elif price is None or price <= 0:
            reason = "no price"
        elif kind != "stock":
            reason = kind
        elif price < MIN_PRICE_USD:
            reason = "below display floor"
        minutes = exact_minutes(rec if age is not None and not halted else {}, feed, now, start)
        rows.append(
            {
                **LABELS,
                **schedule,
                **prior,
                **minutes,
                **alert_evidence(emitted if symbol in alerts else None),
                "emission_status": "EMITTED" if symbol in alerts else "NONE",
                "symbol": symbol,
                "symbol_coverage": "COVERED"
                if status == "CURRENT" and price and price > 0
                else "UNCOVERED",
                "instrument": kind,
                "generated_at_utc": emitted,
                "source": MOVERS,
                "listing": listing,
                "feed_status": status,
                "feed_age_s": age if age is not None else NA,
                "last_feed_trade_utc": trade or NA,
                "terminal_published_utc": published if publish_age is not None else NA,
                "terminal_age_s": publish_age if publish_age is not None else NA,
                "newest_event_utc": event or NA,
                "event_age_s": event_age if event_age is not None else NA,
                "last_price": price if price and price > 0 and age is not None else NA,
                "scan_price": price if price and price > 0 and age is not None else NA,
                "price_source": "scanner snapshot",
                "coverage_source": "SIP consolidated" if feed == DataFeed.SIP else "BOATS ATS",
                "prior_source": "Alpaca previous regular daily close",
                "session_move_pct": move(price, prior["prior_close"])
                if age is not None and not halted
                else NA,
                "price_floor_usd": MIN_PRICE_USD,
                "drop_reason": reason,
                "alert_classes": ", ".join(sorted(alerts.get(symbol, ()))) or "NONE",
                "rank": NA,
                "rank_1m": NA,
                "rank_5s": NA,
                "ranking_status": "CURRENT" if not reason else NA,
            }
        )
    # The terminal subscriptions define membership. Absence from a capped scanner
    # pool explains a gap, but cannot remove that name from the watched view.
    for symbol in watched - candidates.keys():
        rows.append(
            _unavailable(now, schedule, "absent from scanner", emitted)
            | {
                "symbol": symbol,
                "instrument": types.get(symbol, "type unknown"),
                "listing": listing,
                "generated_at_utc": emitted,
                "terminal_published_utc": published if publish_age is not None else NA,
                "terminal_age_s": publish_age if publish_age is not None else NA,
                "newest_event_utc": event or NA,
                "event_age_s": event_age if event_age is not None else NA,
            }
        )
    _rank(rows, "session_move_pct", "rank")
    _rank(rows, "move_1m_pct", "rank_1m")
    eligible = sum(not row["drop_reason"] for row in rows)
    for row in rows:
        if not row["drop_reason"] and row["rank"] == NA:
            row["drop_reason"] = "missing prior close"
            row["ranking_status"] = NA
    ranked = [row for row in rows if row["rank"] != NA]
    counts = denominators(len(watched), len(candidates), eligible, len(ranked))
    drops = Counter(row["drop_reason"] for row in rows if row["drop_reason"])
    summary = {
        **counts,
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


def _age(raw: Any, now: datetime) -> float | str:
    stamp = parse_utc_instant_strict(raw)
    return (now - stamp).total_seconds() if stamp and stamp <= now else NA


def _unavailable(now: datetime, schedule: Row, reason: str, emitted: Any = None) -> Row:
    return {
        **LABELS,
        **schedule,
        "symbol": NA,
        "symbol_coverage": "UNCOVERED",
        "emission_status": NA,
        **alert_evidence(None),
        "minute_outcome": "MISSING",
        "last_price": NA,
        "scan_price": NA,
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
        "rank": NA,
        "queried": NA,
        "loaded": NA,
        "eligible": NA,
        "ranked": NA,
        "rank_5s": NA,
        "rank_1m": NA,
        "move_1m_pct": NA,
        "move_5m_pct": NA,
        "move_15m_pct": NA,
        "breadth_pct": NA,
        "session_move_pct": NA,
        "price_floor_usd": MIN_PRICE_USD,
    }


def _stale(rows: list[Row], now: datetime) -> list[Row]:
    return [
        {
            **row,
            **LABELS,
            **alert_evidence(
                row["generated_at_utc"] if row.get("emission_status") == "EMITTED" else None
            ),
            "symbol_coverage": "UNCOVERED",
            "ranking_status": "STALE",
            "feed_status": "STALE",
            "source_age_s": _age(row["generated_at_utc"], now),
            "feed_age_s": _age(row["last_feed_trade_utc"], now),
            "event_age_s": _age(row["newest_event_utc"], now),
            "terminal_age_s": _age(row.get("terminal_published_utc"), now),
            "rank": NA,
            "rank_1m": NA,
            "rank_5s": NA,
        }
        for row in rows
    ]


def _uncovered(error: Row, prior: list[Row], manifest_dir: Path, read: Reader) -> list[Row]:
    """Retain known names even when no usable scan or cached generation exists."""
    try:
        watched = _subscriptions(read(manifest_dir / TERMINAL_FEED_MANIFEST_FILENAME))
    except (OSError, *_INVALID) as exc:
        return [
            error | {"drop_reason": f"{error['drop_reason']}, TERMINAL_{type(exc).__name__}"},
            *prior,
        ]
    unseen = watched - {row["symbol"] for row in prior}
    gaps = [error | {"symbol": symbol} for symbol in sorted(unseen)]
    return [error, *prior, *gaps] if prior else gaps


def _history(db: sqlite3.Connection, before: int | None) -> list[Row]:
    rows = []
    for seq, emitted, feed, pool, payload in db.execute(
        """SELECT seq, emitted, feed, pool, payload FROM alerts
           WHERE seq < ? ORDER BY seq DESC LIMIT 250""",
        (before if before is not None else 2**63 - 1,),
    ):
        item = json.loads(payload)
        slot = item.get("mtf_bar_slots", {}).get("1m", {})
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
                **alert_evidence(emitted),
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


def _snapshot(
    manifest_dir: Path, read: Reader, scan: Row, scan_id: str, now: datetime, schedule: Row
) -> list[Row]:
    terminal = read(manifest_dir / TERMINAL_FEED_MANIFEST_FILENAME)
    types, listing = store.listings()
    rows = project(scan, terminal, scan_id, now, schedule, types, listing)
    ranking = scan.get("grand_market_ranking")
    if ranking is None:
        try:
            ranking = read(manifest_dir / RANKING)
        except FileNotFoundError:
            ranking = scan
    manifest = build_terminal_generation_manifest(
        manifest_dir=manifest_dir,
        ranking_manifest=ranking,
        feed_snapshot=terminal,
        evaluated_at_utc=now.isoformat(),
    )
    for row in rows:
        row.update(generation_hash=manifest.generation_hash, scan_id=manifest.scan_id)
    return rows


def display(
    manifest_dir: Path,
    protected: Sequence[Path],
    read: Reader,
    now: datetime,
    *,
    history: bool = False,
    before: int | None = None,
) -> list[Row]:
    """All delivery paths use the same projection and private append-only alert table."""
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
        error = _unavailable(now, schedule, f"SCANNER_{type(exc).__name__}", emitted)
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
    failure = None
    rows: list[Row] = []
    if not history:
        try:
            rows = _snapshot(manifest_dir, read, scan, scan_id, now, schedule)
        except (OSError, *_INVALID) as exc:
            failure = _unavailable(now, schedule, f"SNAPSHOT_{type(exc).__name__}", emitted)

    try:
        with store.database(create=True) as db:
            prior = store.previous(db)
            switches = _capture(db, scan, scan_id, emitted, schedule)
            if history:
                log = _history(db, before)
                if age >= SOURCE_FRESHNESS_CEILING_SECONDS:
                    return [_unavailable(now, schedule, "STALE_SCANNER", emitted), *log]
                return log or [_unavailable(now, schedule, "NO_ALERTS", emitted)]
            if failure:
                return _uncovered(failure | switches, _stale(prior, now), manifest_dir, read)
            for row in rows:
                row.update(switches, source_age_s=age)
            if not any(scan[pool] for pool in POOLS):
                retained = {row["symbol"] for row in prior}
                return [
                    _unavailable(now, schedule, "EMPTY_SCANNER", emitted) | switches,
                    *_stale(prior, now),
                    *(row for row in rows if row["symbol"] not in retained),
                ]
            stamp = parse_utc_instant_strict(emitted)
            previous_stamp = (
                parse_utc_instant_strict(prior[0]["generated_at_utc"]) if prior else None
            )
            if previous_stamp and stamp and stamp < previous_stamp:
                return [_unavailable(now, schedule, "REPLAY", emitted), *_stale(prior, now)]
            if age >= SOURCE_FRESHNESS_CEILING_SECONDS:
                return _stale(rows, now)
            if any(row["feed_status"] == "CURRENT" for row in rows) and stamp != previous_stamp:
                db.execute(
                    "INSERT OR REPLACE INTO snapshot VALUES(1, ?)",
                    (json.dumps(rows, allow_nan=False),),
                )
        return rows
    except _STATE_ERRORS as exc:
        return [_unavailable(now, schedule, f"DISPLAY_STATE_{type(exc).__name__}", emitted)]
