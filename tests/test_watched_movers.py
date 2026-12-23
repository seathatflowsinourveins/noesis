"""Item 971. All inputs are invented and confined to a fresh pytest directory."""

from __future__ import annotations

import builtins
import io
import json
import os
import socket
import sqlite3
import subprocess
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.movers_support import NOW, Row, candidate, minute, scanner, terminal, type_list

from tier0_sota.live.terminal_feed_store import (
    TERMINAL_FEED_MANIFEST_FILENAME,
    notify_terminal_feed_updated,
)
from tier0_sota.openbb_backend import display_store as store
from tier0_sota.openbb_backend import main, movers
from tier0_sota.openbb_backend.observations import NA, denominators, move

GRID = "/tier0/finos-live-movers"
HISTORY = "/tier0/first-hint-unusual-volume"
WS = "/ws/finos_live_movers"
RTH = datetime(2026, 12, 14, 16, 3, 5, tzinfo=UTC)
TYPES = {"RAYZ": "Common Stock", "GLIM": "ADR", "THUD": "ETP", "UNKN": "type unknown"}
LISTED = datetime(2026, 12, 13, 6, 10, tzinfo=UTC)


@dataclass
class Source:
    root: Path
    scan: Row
    feed: Row
    clock: datetime

    @property
    def movers_path(self) -> Path:
        return self.root / movers.MOVERS

    @property
    def feed_path(self) -> Path:
        return self.root / TERMINAL_FEED_MANIFEST_FILENAME

    def write(self) -> None:
        for path, data in ((self.movers_path, self.scan), (self.feed_path, self.feed)):
            tmp = path.with_suffix(".stage")
            tmp.write_text(json.dumps(data))
            tmp.replace(path)

    def publish(
        self,
        now: datetime,
        feed: str = "sip",
        symbols: tuple[str, ...] = ("RAYZ",),
        *,
        session: str = "OVERNIGHT",
    ) -> None:
        self.clock = now
        stamp = now.isoformat()
        rows = [candidate(sym, stamp) for sym in symbols]
        self.scan = scanner(rows, stamp, feed)
        self.scan[movers.ALERT_SETS[0]] = [deepcopy(rows[0])]
        self.feed = terminal(list(symbols), stamp, feed, session)
        self.write()

    def rows(self) -> list[Row]:
        self.write()
        return main.finos_live_movers()["rowData"]


@pytest.fixture
def source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Source:
    root = tmp_path / "invented"
    root.mkdir()
    src = Source(root, {}, {}, NOW)
    display = tmp_path / "noesis-openbb"
    display.mkdir(mode=0o700)
    type_list(display, TYPES, LISTED)
    monkeypatch.setattr(store, "DISPLAY_ROOT", display)
    monkeypatch.setenv("TIER0_VALKEY_ENABLED", "0")
    monkeypatch.setattr(main, "MANIFEST_DIR", root)
    monkeypatch.setattr(main, "LIVE_MANIFEST_DIR", tmp_path / "forbidden")

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return src.clock.astimezone(tz)

    monkeypatch.setattr(main, "datetime", Clock)
    src.publish(NOW)
    return src


@pytest.mark.parametrize("minute_et,feed", [(0, "boats"), (59, "boats"), (60, "sip"), (63, "sip")])
def test_e28891_switch_pair(source: Source, minute_et: int, feed: str) -> None:
    now = datetime(2026, 12, 14, 1, tzinfo=UTC) + timedelta(minutes=minute_et)
    source.publish(now, feed)
    other = "boats" if feed == "sip" else "sip"
    source.feed["feed_last_event_utc"][other] = (now - timedelta(hours=1)).isoformat()
    row = source.rows()[0]
    assert row["feed_source"] == "alpaca_" + feed
    assert row["newest_event_utc"] == row["last_feed_trade_utc"] == now.isoformat()
    assert row["boats_start_utc"] == "2026-12-14T01:00:00+00:00"
    assert row["sip_start_utc"] == "2026-12-14T02:00:00+00:00"
    assert row["feed_status"] == "CURRENT"
    del source.feed["feed_last_event_utc"][feed]
    row = source.rows()[0]
    assert row["newest_event_utc"] == row["feed_status"] == row["rank"] == NA


def test_e28891_switch_does_not_restamp_overnight(
    source: Source, subtests: pytest.Subtests
) -> None:
    before = datetime(2026, 12, 14, 1, 59, 59, tzinfo=UTC)
    source.publish(before, "boats")
    assert source.rows()[0]["rank"] == 1
    source.clock = before + timedelta(seconds=2)
    error, prior = source.rows()
    assert error["feed_source"] == "alpaca_sip" and error["feed_status"] == NA
    assert prior["feed_status"] == "STALE" and prior["feed_source"] == "alpaca_boats"
    source.publish(source.clock)
    source.feed["symbols"]["RAYZ"]["last_trade_utc"] = before.isoformat()
    row = source.rows()[0]
    assert row["feed_status"] == "STALE" and row["rank"] == NA

    for local, session, chosen in [
        ("04 03:59:59", "OVERNIGHT", "alpaca_boats"),
        ("04 04:00:00", "PRE_MARKET", "alpaca_sip"),
        ("04 21:00:00", "CLOSED", NA),
        ("06 21:00:00", "OVERNIGHT", "alpaca_sip"),
        ("07 20:59:59", "OVERNIGHT", "alpaca_boats"),
        ("07 21:00:00", "OVERNIGHT", "alpaca_sip"),
        ("07 23:59:59", "OVERNIGHT", "alpaca_sip"),
        ("08 00:00:00", "OVERNIGHT", "alpaca_sip"),
        ("08 04:00:00", "PRE_MARKET", "alpaca_sip"),
        ("11 20:59:59", "CLOSED", NA),
        ("25 21:00:00", "CLOSED", NA),
    ]:
        with subtests.test(local=local):
            now = datetime.fromisoformat(f"2026-12-{local}").replace(tzinfo=movers.NY)
            source.clock = now.astimezone(UTC)
            schedule = movers.current_feed(source.clock)
            assert (schedule["session"], schedule["feed_source"]) == (session, chosen)
            if session != "CLOSED":
                start = datetime.fromisoformat(schedule["sip_start_utc"]).astimezone(movers.NY)
                assert start.hour == (4 if now.day == 4 else 21)
            for observed in ("boats", "sip"):
                stamp = source.clock.isoformat()
                result = main._resolve_feed_telemetry(
                    session, {"last_trade_utc": {observed: stamp}}
                )
                assert result["feed_source"] == chosen
                assert result[f"{observed}_last_trade_utc"] == stamp
                assert result["last_feed_trade_utc"] == (
                    stamp if chosen == f"alpaca_{observed}" else ""
                )
                row = main._expand_execution_status_valkey_rows(
                    {
                        "active_session": session,
                        "last_trade_utc": {observed: stamp},
                        "active_positions": [{"symbol": "RAYZ"}],
                    }
                )[0]
                assert result.items() <= row.items()


def test_e28891_publication_clock_and_feed_window(source: Source) -> None:
    switch = datetime(2026, 12, 14, 2, tzinfo=UTC)
    source.publish(switch + timedelta(seconds=1))
    row = source.rows()[0]
    assert row["terminal_age_s"] == 0 and row["rank"] == 1
    source.feed["published_at_utc"] = (switch - timedelta(seconds=20)).isoformat()
    row = source.rows()[0]
    assert row["terminal_age_s"] == 21 and row["feed_age_s"] == 0
    assert row["feed_status"] == row["rank"] == NA and row["drop_reason"] == "feed not live"
    source.feed["published_at_utc"] = source.clock.isoformat()
    source.feed["feed_last_event_utc"]["sip"] = (switch - timedelta(seconds=1)).isoformat()
    row = source.rows()[0]
    assert row["event_age_s"] == 2 and row["feed_status"] == "STALE" and row["rank"] == NA
    source.feed["feed_last_event_utc"]["sip"] = source.clock.isoformat()
    source.scan["generated_at_utc"] = (switch - timedelta(seconds=1)).isoformat()
    assert source.rows()[0]["feed_status"] == NA


def test_e28891_minutes_cannot_bridge_feed_switch_or_missing_print(source: Source) -> None:
    rec = source.feed["symbols"]["RAYZ"]
    rec["closed_bars"] = {"1m": [minute("RAYZ", i, 10) for i in range(16)]}
    row = source.rows()[0]
    assert row["move_1m_pct"] == row["move_5m_pct"] == row["move_15m_pct"] == NA
    assert row["minute_horizons"] == NA and row["minute_reason"] == "outside RTH"
    del rec["last_trade_utc"]
    row = source.rows()[0]
    assert row["move_1m_pct"] == row["rank_1m"] == NA


def test_e28886_openbb_delivery_and_firewall(source: Source) -> None:
    operational = {
        "execution_state": "NOT FOR DISPLAY",
        "protection_reason": "guard",
        "active_account": "shadow",
        "reverse_armed": True,
        "initial_stop_px": 18,
        "reentry_cooldown_until_utc": NOW.isoformat(),
        "sector": "invented",
        "display_only": False,
        "order_eligible": True,
    }
    for pool in ("full_market_top_movers", movers.ALERT_SETS[0]):
        source.scan[pool][0].update(operational)
    source.write()
    client = TestClient(main.app)
    widgets = client.get("/widgets.json").json()
    widget = widgets["tier0_finos_live_movers"]
    assert widget["endpoint"] == GRID[1:] and widget["data"]["streamEndpoint"] == WS
    assert widget["type"] == "aggrid-livegrid" and "live" not in widget["name"].lower()
    assert widgets["tier0_first_hint_unusual_volume"]["endpoint"] == HISTORY[1:]
    snapshot = client.get(GRID).json()
    fields = {col["field"] for col in snapshot["columnDefs"]}
    assert {"display_only", "order_eligible", "set", "move_1m_pct", "feed_status"} <= fields
    with client.websocket_connect(WS) as ws:
        initial = ws.receive_json()
        assert initial["op"] == "snapshot"
        assert initial["rows"][0]["generation_hash"] == snapshot["rowData"][0]["generation_hash"]
        source.publish(NOW + timedelta(seconds=1))
        source.scan["full_market_top_movers"][0]["last_price"] = 13
        source.write()
        notify_terminal_feed_updated(source.movers_path)
        update = ws.receive_json()
        assert update["op"] == "upsert" and update["rows"][0]["last_price"] == 13
    rows = snapshot["rowData"] + initial["rows"] + update["rows"] + client.get(HISTORY).json()
    for row in rows:
        assert row["display_only"] is True and row["order_eligible"] is False
        assert not (set(operational) - {"display_only", "order_eligible"}) & (fields | row.keys())
    assert snapshot["rowData"][0]["set"] == "WATCHED"
    assert snapshot["rowData"][0]["alert_classes"] == "EARLY_STAGE_WATCH"
    assert (
        main._extract_movers_partial_fields(operational | {"feed_status": "LIVE", "rank": 2}) == {}
    )
    assert (
        main._prepare_movers_partial_valkey_update(
            {"symbol": "RAYZ", "last_price": 20, "feed_source": "alpaca_boats"}
        )
        is None
    )


@pytest.mark.parametrize(
    "symbol,kind",
    [("RAYZ", "stock"), ("THUD", "fund"), ("UNKN", "type unknown"), ("ZZZZ", "type unknown")],
)
def test_e28745a_pinned_listing(source: Source, symbol: str, kind: str) -> None:
    source.publish(NOW, symbols=(symbol,))
    row = source.rows()[0]
    path = store.DISPLAY_ROOT / store.LISTING
    digest = json.loads(path.read_text())["answers_sha256"]
    assert row["listing"] == f"OpenFIGI 2026-12-13 sha256:{digest[:12]}, 1 of 4 unknown"
    assert row["instrument"] == kind
    assert row["rank"] == (1 if kind == "stock" else NA)
    assert row["eligible"] == int(kind == "stock")
    path.write_bytes(path.read_bytes() + b"corrupt")
    row = source.rows()[0]
    assert row["ranking_status"] == NA and row["instrument"] == "type unknown"
    assert row["listing"] == "type unknown (type list refused: JSONDecodeError)"


def test_e28745a_missing_pin(source: Source) -> None:
    (store.DISPLAY_ROOT / store.LISTING).unlink()
    row = source.rows()[0]
    assert row["listing"] == "type unknown (no type list)"
    assert row["drop_reason"] == "type unknown" and row["eligible"] == 0
    assert row["instrument"] == "type unknown" and row["rank"] == NA
    assert row["breadth_pct"] == NA


@pytest.mark.parametrize("price,rank", [(1.0, 1), (0.999, NA), (None, NA)])
def test_e28745b_fixed_floor(source: Source, price: float | None, rank: Any) -> None:
    source.scan["full_market_sweep_summary"]["min_price_usd"] = 0.01
    source.scan["full_market_top_movers"][0]["last_price"] = price
    row = source.rows()[0]
    assert row["price_floor_usd"] == 1.0 and row["rank"] == rank


def test_e28745c_seven_queried_eleven_loaded_assets(source: Source) -> None:
    symbols = ("GLIM", "RAYZ", "THUD", "UNKN", "QAA", "QBB", "QCC")
    type_list(store.DISPLAY_ROOT, TYPES | {"QCC": "REIT"}, LISTED)
    source.publish(NOW, symbols=symbols)
    pool = source.scan["full_market_top_movers"]
    pool.pop()
    pool.extend(candidate(f"EXTRA{i}", NOW.isoformat()) for i in range(5))
    pool[0].pop("mtf_bar_slots")
    assert len(pool) == 11
    rows = source.rows()
    assert {r["symbol"] for r in rows} == set(symbols)
    row = rows[0]
    assert [row[key] for key in ("ranked", "eligible", "loaded", "queried")] == [1, 2, 6, 7]
    assert row["drops"] == (
        "fund (1), missing prior regular close (1), not loaded (1), type unknown (3)"
    )
    assert row["coverage"] == "PARTIAL"
    assert not any("universe" in key for key in row)


@pytest.mark.parametrize("bad", [(7, 11, 11, 1), (7, 6, 7, 1), (7, 6, 5, 6), (7, 6, 5, -1)])
def test_e28745c_broken_denominators(bad: tuple[int, ...]) -> None:
    assert denominators(7, 6, 4, 2)["eligible"] == 4
    with pytest.raises(ValueError, match="denominators"):
        denominators(*bad)


@pytest.mark.parametrize("price,expected", [(10, 0.0), (9, -10.0), (11, 10.0)])
def test_e28694_zero_missing_and_split(source: Source, price: float, expected: float) -> None:
    item = source.scan["full_market_top_movers"][0]
    proof = item["mtf_bar_slots"]["1D"]["prior_session_evidence"]
    item.update(last_price=price, prior_close=20, session_move_pct=777)
    proof.update(split_adjusted=True, split_factor=0.5)
    row = source.rows()[0]
    assert row["prior_close"] == 10 and row["adjustment"] == "split x0.5"
    assert row["prior_close_utc"] == "2026-12-11T21:00:00+00:00"
    assert row["session_move_pct"] == expected
    assert row["breadth_pct"] == (100 if expected > 0 else 0)
    proof["prior_close"] = None
    row = source.rows()[0]
    assert row["session_move_pct"] == row["breadth_pct"] == row["rank"] == NA


@pytest.mark.parametrize(
    "field,value",
    [("prior_close_fallback_used", True), ("split_factor", 0), ("split_adjusted", True)],
)
def test_e28745d_unattested_prior(source: Source, field: str, value: Any) -> None:
    item = source.scan["full_market_top_movers"][0]
    assert source.rows()[0]["adjustment"] == "raw"
    daily = item["mtf_bar_slots"]["1D"]
    daily["prior_session_evidence"][field] = value
    assert source.rows()[0]["prior_close"] == NA
    daily["producer_finality"]["scan_id"] = "other"
    assert source.rows()[0]["rank"] == NA


def test_e28846_signed_vs_exact_minutes(source: Source) -> None:
    now = RTH + timedelta(minutes=16)
    source.publish(now, symbols=("RAYZ", "GLIM"), session="RTH")
    source.scan["full_market_top_movers"][0]["last_price"] = 8
    for sym, last in (("RAYZ", 10), ("GLIM", 13)):
        bars = [minute(sym, i, 10, now=now) for i in range(16)]
        bars[0] = minute(sym, 0, last, now=now)
        source.feed["symbols"][sym]["closed_bars"] = {"1m": bars}
    first, second = source.rows()
    assert first["session_move_pct"] == -20 and first["rank"] == 1 and first["rank_1m"] == 2
    assert second["move_1m_pct"] == 30 and second["rank_1m"] == 1
    assert first["move_15m_pct"] == first["move_5m_pct"] == 0 and first["rank_5s"] == NA
    assert first["minute_end_utc"] == "2026-12-14T16:19:00+00:00"
    source.feed["symbols"]["RAYZ"]["closed_bars"]["1m"].pop(1)
    row = source.rows()[0]
    assert row["rank"] == 1 and row["move_1m_pct"] == row["rank_1m"] == row["move_5m_pct"] == NA


@pytest.mark.parametrize(
    "change",
    [
        {"feed": "boats"},
        {"is_updated": True},
        {"trade_count": 0},
        {"volume": 0},
        {"finality_source": "synthetic"},
        {"symbol": "UNKN"},
        {"bar_close_utc": NOW.isoformat()},
    ],
)
def test_e28748_exact_minute_rejection(source: Source, change: Row) -> None:
    source.publish(RTH, session="RTH")
    rec = source.feed["symbols"]["RAYZ"]
    bars = [minute("RAYZ", i, 10, now=source.clock) for i in range(2)]
    rec["closed_bars"] = {"1m": bars}
    assert source.rows()[0]["move_1m_pct"] == 0.0
    bars[0].update(change)
    assert source.rows()[0]["move_1m_pct"] == NA


@pytest.mark.parametrize(
    "defect",
    [
        "missing",
        "corrupt",
        "gzip",
        "duplicate",
        "empty",
        "blocked",
        "sweep",
        "schema",
        "digest",
        "timestamp",
        "unversioned",
    ],
)
def test_e28696_last_valid_generation(source: Source, defect: str) -> None:
    baseline = source.rows()[0]
    assert baseline["feed_status"] == "CURRENT" and baseline["rank"] == 1
    path = source.movers_path
    source.clock += timedelta(seconds=17)
    if defect == "missing":
        path.unlink()
    elif defect in {"corrupt", "gzip", "duplicate"}:
        path.write_bytes(
            {"gzip": b"\x1f\x8bbad", "corrupt": b"{", "duplicate": b'{"x":1,"x":2}'}[defect]
        )
    elif defect == "blocked":
        path.chmod(0)
    else:
        if defect == "sweep":
            source.scan["observer"] = {"stage_status": {"sweep": "timeout"}}
        elif defect == "empty":
            for pool in movers.POOLS:
                source.scan[pool] = []
        elif defect == "schema":
            source.scan["schema_version"] = "unknown"
        elif defect == "unversioned":
            del source.scan["schema_version"]
        elif defect == "digest":
            source.scan[movers.ALERT_SETS[0]][0]["scan_code_digest"] = "a" * 64
        else:
            source.scan["generated_at_utc"] = "not a time"
        source.write()
    error, stale = main.finos_live_movers()["rowData"]
    assert error["feed_status"] == NA and error["rank"] == NA
    assert stale["generation_hash"] == baseline["generation_hash"]
    assert stale["feed_status"] == "STALE" and stale["feed_age_s"] == 17
    assert stale["rank"] == NA and stale["source_age_s"] == 17


@pytest.mark.parametrize("missing", [movers.MOVERS, TERMINAL_FEED_MANIFEST_FILENAME])
def test_e28846_missing_source(source: Source, missing: str) -> None:
    (source.root / missing).unlink()
    rows = main.finos_live_movers()["rowData"]
    assert len(rows) == 1
    assert rows[0]["feed_age_s"] == rows[0]["newest_event_utc"] == rows[0]["rank"] == NA
    if missing == movers.MOVERS:
        assert not (store.DISPLAY_ROOT / store.DATABASE).exists()
    else:
        with store.database(create=False) as db:
            assert db.execute("SELECT COUNT(*) FROM alerts").fetchone() == (1,)
            assert store.previous(db) == []
        assert main.first_hint_unusual_volume()[0]["symbol"] == "RAYZ"


@pytest.mark.parametrize(
    "failure",
    [
        "no_print",
        "delayed",
        "synthetic",
        "halt",
        "wrong_feed",
        "unsubscribed",
        "stale",
        "future",
        "no_sweep",
    ],
)
def test_e28846_never_live(source: Source, failure: str) -> None:
    rec = source.feed["symbols"]["RAYZ"]
    if failure == "no_print":
        del rec["last_trade_utc"]
    elif failure == "halt":
        rec["halted"] = True
    elif failure == "wrong_feed":
        rec["feed"] = "overnight"
    elif failure == "unsubscribed":
        rec["subscribed"] = False
    elif failure == "no_sweep":
        source.scan["full_market_sweep_summary"]["enabled"] = False
    elif failure in {"stale", "future"}:
        moved = (NOW + timedelta(seconds=-6 if failure == "stale" else 1)).isoformat()
        rec["last_trade_utc"] = moved
        if failure == "stale":
            source.feed["feed_last_event_utc"]["sip"] = moved
    else:
        source.scan[failure] = True
    row = source.rows()[0]
    assert row["ranking_status"] != "CURRENT" and row["rank"] == NA
    assert "LIVE" not in row.values()
    if failure == "stale":
        assert row["feed_status"] == "STALE" and row["feed_age_s"] == 6
    if failure == "no_print":
        assert row["last_feed_trade_utc"] == row["session_move_pct"] == NA
    if failure == "halt":
        assert row["drop_reason"] == "halted"


def test_e28846_history_identity_and_pages(source: Source) -> None:
    original = source.scan[movers.ALERT_SETS[0]][0]
    original.update(tod_rvol=0.0, execution_state="invisible")
    for pool in movers.ALERT_SETS:
        source.scan[pool] = [original, original]
    assert source.rows()[0]["alert_classes"] == "EARLY_STAGE_WATCH"
    history = main.first_hint_unusual_volume()
    assert len(history) == 3 and {r["set"] for r in history} == set(movers.ALERT_SETS)
    assert all(r["feed"] == "sip" and r["emitted_utc"] == NOW.isoformat() for r in history)
    assert all(r["class"] == original["stage"] and r["tod_rvol"] == 0 for r in history)
    assert all("execution_state" not in r and r["format"] == "SQLite" for r in history)
    assert main.first_hint_unusual_volume(before=history[0]["seq"]) == history[1:]
    assert main.first_hint_unusual_volume() == history
    with store.database(create=False) as db:
        assert all(json.loads(r[0]) == original for r in db.execute("SELECT payload FROM alerts"))
    source.publish(NOW + timedelta(seconds=1))
    source.scan[movers.ALERT_SETS[0]][0]["stage"] = "UPDATED"
    source.rows()
    revised = main.first_hint_unusual_volume()
    assert revised[1:] == history and revised[0]["class"] == "UPDATED"
    source.publish(NOW)
    source.scan[movers.ALERT_SETS[0]] = [original]
    rows = source.rows()
    assert rows[0]["drop_reason"] == "REPLAY" and rows[1]["feed_status"] == "STALE"
    assert main.first_hint_unusual_volume() == revised
    source.movers_path.unlink()
    assert main.first_hint_unusual_volume()[1:] == revised


def test_e28748_conflicting_replay_rolls_back_all_state(source: Source) -> None:
    original = source.scan[movers.ALERT_SETS[0]][0]
    source.scan[movers.ALERT_SETS[2]] = [original]
    source.rows()
    db_path = store.DISPLAY_ROOT / store.DATABASE
    before = db_path.read_bytes()
    source.scan[movers.ALERT_SETS[1]] = [original | {"stage": "NEW"}]
    source.scan[movers.ALERT_SETS[2]] = [original | {"last_price": 555}]
    assert source.rows()[0]["drop_reason"].startswith("DISPLAY_STATE_")
    assert db_path.read_bytes() == before
    with store.database(create=False) as db:
        assert db.execute("SELECT COUNT(*) FROM alerts").fetchone() == (2,)


@pytest.mark.parametrize("first", [True, False])
def test_e28748_atomic_failure(
    source: Source, monkeypatch: pytest.MonkeyPatch, first: bool
) -> None:
    path = store.DISPLAY_ROOT / store.DATABASE
    if not first:
        source.rows()
        source.publish(NOW + timedelta(seconds=1))
    before = {p.name: p.read_bytes() for p in store.DISPLAY_ROOT.iterdir()}
    append = store.append_alert

    def fail(*args: Any) -> None:
        append(*args)
        raise sqlite3.OperationalError("invented interruption")

    monkeypatch.setattr(store, "append_alert", fail)
    assert source.rows()[0]["ranking_status"] == NA
    assert path.exists() != first
    assert {p.name: p.read_bytes() for p in store.DISPLAY_ROOT.iterdir()} == before


@pytest.mark.parametrize("failure", ["blocked", "corrupt", "alias", "journal", "empty"])
def test_e28696_blocked_state_never_overwrites(source: Source, failure: str) -> None:
    source.rows()
    db = store.DISPLAY_ROOT / store.DATABASE
    if failure == "blocked":
        db.chmod(0o200)
    if failure in {"corrupt", "empty"}:
        db.write_bytes(b"corrupt" if failure == "corrupt" else b"")
    if failure == "alias":
        target = db.rename(db.with_suffix(".original"))
        db.symlink_to(target)
    if failure == "journal":
        db.with_suffix(".sqlite3-journal").symlink_to(db)
    before = db.stat()
    source.publish(NOW + timedelta(seconds=1))
    assert source.rows()[0]["ranking_status"] == NA
    after = db.stat()
    assert (before.st_mode, before.st_size, before.st_mtime_ns) == (
        after.st_mode,
        after.st_size,
        after.st_mtime_ns,
    )


@pytest.mark.parametrize("protected", ["research", "simulation", "paper", "funded", "held", "live"])
def test_e28748_output_separation(
    source: Source, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protected: str
) -> None:
    forbidden = tmp_path / protected
    store.validate_root([source.root, forbidden])
    monkeypatch.setattr(store, "DISPLAY_ROOT", tmp_path / protected.upper() / "noesis-openbb")
    with pytest.raises(PermissionError):
        store.validate_root([forbidden])
    monkeypatch.setenv("TIER0_DATA_ROOT", str(forbidden))
    assert source.rows()[0]["drop_reason"] == "UNSAFE_DISPLAY_PATH"
    assert not store.DISPLAY_ROOT.exists()


@pytest.mark.parametrize(
    "alias",
    [
        "file",
        "directory",
        "double-slash",
        "hardlink",
        "parent",
        "display-directory",
        "display-slash",
        "listing",
    ],
)
def test_e28748_aliases(
    source: Source, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alias: str
) -> None:
    if alias == "file":
        source.movers_path.unlink()
        source.movers_path.symlink_to(source.feed_path)
    if alias == "hardlink":
        (tmp_path / "second").hardlink_to(source.movers_path)
    if alias == "directory":
        linked = tmp_path / "linked"
        linked.symlink_to(source.root, target_is_directory=True)
        monkeypatch.setattr(main, "MANIFEST_DIR", linked)
    if alias == "double-slash":
        monkeypatch.setattr(main, "MANIFEST_DIR", Path("/" + str(source.root)))
    if alias == "parent":
        monkeypatch.setattr(main, "MANIFEST_DIR", source.root / ".." / source.root.name)
    if alias == "display-directory":
        real = store.DISPLAY_ROOT.rename(tmp_path / "actual")
        store.DISPLAY_ROOT.symlink_to(real, target_is_directory=True)
    if alias == "display-slash":
        monkeypatch.setattr(store, "DISPLAY_ROOT", Path("/" + str(store.DISPLAY_ROOT)))
    if alias == "listing":
        path = store.DISPLAY_ROOT / store.LISTING
        path.symlink_to(path.rename(tmp_path / "alias.txt"))
    row = main.finos_live_movers()["rowData"][0]
    if alias == "listing":
        # The feed is live, only the type is lost. No rank without a type.
        assert row["listing"] == "type unknown (type list refused: OSError)"
        assert row["feed_status"] == "CURRENT" and row["rank"] == NA
    else:
        assert row["feed_status"] == NA
        assert not (store.DISPLAY_ROOT / store.DATABASE).exists()


@pytest.mark.parametrize(
    "argument", ["fixture", "status", "gzip_cache", "input", "output", "format"]
)
def test_e28748_no_alternate_inputs(source: Source, tmp_path: Path, argument: str) -> None:
    target = tmp_path / "decoy"
    target.write_bytes(b"corrupt gzip")
    mode = store.DISPLAY_ROOT.stat().st_mode
    client = TestClient(main.app)
    response = client.get(GRID, params={argument: str(target)})
    assert response.json()["rowData"][0]["symbol"] == "RAYZ"
    response = client.get(HISTORY, params={argument: str(target)})
    assert response.json()[0]["format"] == "SQLite"
    assert target.read_bytes() == b"corrupt gzip" and store.DISPLAY_ROOT.stat().st_mode == mode
    assert {p.name for p in store.DISPLAY_ROOT.iterdir()} == {store.DATABASE, store.LISTING}


def test_e28830_e28832_isolated_offline(source: Source, monkeypatch: pytest.MonkeyPatch) -> None:
    """Deny network, launch, alternate file reads, ledger stats and credential lookups."""
    # Warm upstream calendar caches before fencing the display's I/O.
    movers.current_feed(NOW)
    reads: set[str] = set()
    read, getenv, stat = store.read_bytes, os.getenv, os.stat

    def guarded(path: Path) -> bytes:
        assert path.parent in {source.root, store.DISPLAY_ROOT}
        assert path.name in {
            movers.MOVERS,
            movers.RANKING,
            TERMINAL_FEED_MANIFEST_FILENAME,
            store.LISTING,
        }
        reads.add(path.name)
        return read(path)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("unexpected host I/O")

    file_open = io.open

    def descriptors_only(file: Any, *args: Any, **kwargs: Any) -> Any:
        assert isinstance(file, int)
        return file_open(file, *args, **kwargs)

    def safe_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if "ledger" in str(path).lower() or "sota-data" in str(path):
            pytest.fail("operational stat")
        return stat(path, *args, **kwargs)

    def safe_getenv(key: str, default: Any = None) -> Any:
        assert not any(word in key.upper() for word in ("KEY", "SECRET", "TOKEN", "AUTH"))
        return getenv(key, default)

    with monkeypatch.context() as mp:
        mp.setattr(store, "read_bytes", guarded)
        mp.setattr(socket.socket, "connect", forbidden)
        mp.setattr(socket.socket, "connect_ex", forbidden)
        mp.setattr(socket, "getaddrinfo", forbidden)
        mp.setattr(subprocess, "Popen", forbidden)
        mp.setattr(os, "system", forbidden)
        mp.setattr(os, "stat", safe_stat)
        mp.setattr(os, "getenv", safe_getenv)
        mp.setattr(builtins, "open", forbidden)
        mp.setattr(main, "_load_json", forbidden)
        mp.setattr(main, "_read_evidence", forbidden)
        mp.setattr(main, "_fetch_loopback_json", forbidden)
        mp.setattr(io, "open", descriptors_only)
        assert main.finos_live_movers()["rowData"][0]["rank"] == 1
        assert main.first_hint_unusual_volume()[0]["symbol"] == "RAYZ"
    assert reads == {movers.MOVERS, movers.RANKING, TERMINAL_FEED_MANIFEST_FILENAME, store.LISTING}


def test_e28886_existing_scanner_writer(source: Source, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the real scanner file writer against this repository's invented client doubles."""
    from tests.test_stage400_ranking_contract_and_scanner_clock import _offline_scanner

    from tier0_sota.live import scanner as producer

    now = datetime(2026, 12, 15, 2, 3, tzinfo=UTC)
    source.clock = now
    monkeypatch.setattr(producer, "_load_persymbol_mtf_playback_lookup", lambda *a, **kw: {})
    monkeypatch.setattr(producer, "load_historical_edge_bridge", lambda **kw: ({}, {}))
    monkeypatch.setattr(producer, "resolve_running_code_digest", lambda: "c" * 64)
    sc = _offline_scanner(source.root, now)
    emitted = sc.scan(top_k=10, output_path=source.movers_path, now_utc=now)
    source.feed_path.write_text(json.dumps(terminal(["CBRS"], now.isoformat(), "sip", "OVERNIGHT")))
    row = main.finos_live_movers()["rowData"][0]
    assert row["symbol"] == "CBRS", row
    assert row["feed_source"] == "alpaca_sip" and row["display_only"]
    expected = {
        (pool, alert["symbol"], alert["stage"])
        for pool in movers.ALERT_SETS
        for alert in emitted[pool]
    }
    assert expected
    history = main.first_hint_unusual_volume()
    assert {(r["set"], r["symbol"], r["class"]) for r in history} == expected
    source.movers_path.unlink()
    assert main.finos_live_movers()["rowData"][0]["ranking_status"] == NA


def test_e28891_observed_switch_times(source: Source) -> None:
    boats = datetime(2026, 12, 14, 1, 33, tzinfo=UTC)
    source.publish(boats, "boats")
    row = source.rows()[0]
    assert row["boats_first_scan_utc"] == boats.isoformat()
    assert row["sip_first_scan_utc"] == NA and row["coverage_source"] == "BOATS ATS"
    source.publish(NOW)
    assert source.rows()[0]["sip_first_scan_utc"] == NOW.isoformat()
    source.publish(NOW + timedelta(minutes=1))
    row = source.rows()[0]
    assert row["boats_first_scan_utc"] == boats.isoformat()
    assert (
        row["sip_first_scan_utc"] == NOW.isoformat()
        and row["coverage_source"] == "SIP consolidated"
    )
    assert [r["feed"] for r in main.first_hint_unusual_volume()] == ["sip", "sip", "boats"]


def test_e28694_scan_age_is_not_refresh_age(source: Source, subtests: pytest.Subtests) -> None:
    # Trades keep arriving while the original scan ages out.
    source.clock = NOW + timedelta(seconds=181)
    source.feed = terminal(["RAYZ"], source.clock.isoformat(), "sip", "OVERNIGHT")
    first = source.rows()
    row = first[0]
    assert row["feed_age_s"] == 0 and row["source_age_s"] == 181
    assert row["ranking_status"] == "STALE" and row["rank"] == NA
    assert main.first_hint_unusual_volume()[0]["drop_reason"] == "STALE_SCANNER"

    fresh = NOW + timedelta(minutes=4)
    source.publish(fresh)
    assert source.rows()[0]["breadth_pct"] == 100
    quote = {"symbol": "RAYZ", "last_price": 99, "ranked": 999}
    for age in (180, 181):
        source.clock = fresh + timedelta(seconds=age)
        source.feed = terminal(["RAYZ"], source.clock.isoformat(), "sip", "OVERNIGHT")
        source.write()
        update = main._prepare_movers_partial_valkey_update(quote)
        if age == 180:
            assert update and update[0]["ranked"] == 1
        else:
            assert update is None
    refresh = main._build_live_movers_stream_rows()

    source.publish(source.clock + timedelta(seconds=1), symbols=("RAYZ", "GLIM"))
    for pool in movers.POOLS:
        source.scan[pool] = []
    empty = source.rows()
    assert {row["symbol"] for row in empty} == {"RAYZ", "GLIM", NA}

    source.publish(fresh - timedelta(seconds=1))
    source.clock = fresh + timedelta(minutes=4)
    replay = source.rows()
    source.clock += timedelta(minutes=15)
    source.movers_path.unlink()
    restart = main.finos_live_movers()["rowData"]

    for path, rows, reason in (
        ("first", first, "STALE_SCANNER"),
        ("refresh", refresh, "STALE_SCANNER"),
        ("empty", empty, "EMPTY_SCANNER"),
        ("replay", replay, "REPLAY"),
        ("restart", restart, "SCANNER_FileNotFoundError"),
    ):
        with subtests.test(path=path):
            assert "RAYZ" in {row["symbol"] for row in rows}
            for row in rows:
                for key in (
                    "queried",
                    "loaded",
                    "eligible",
                    "observed",
                    "ranked",
                    "observed_1m",
                    "ranked_1m",
                    "eligible_5s",
                    "observed_5s",
                    "drops",
                    "coverage",
                    "breadth_pct",
                ):
                    assert row[key] == NA
                assert row["drop_reason"] == reason
    source.publish(source.clock)
    restored = source.rows()[0]
    assert restored["ranked"] == 1 and restored["breadth_pct"] == 100


def test_e28886_quote_cannot_reprice_rank_or_alert(source: Source) -> None:
    before = source.rows()[0]
    quote = {
        "symbol": "RAYZ",
        "last_price": 99,
        "order_eligible": True,
        "session_move_pct": 999,
        "rank_5s": 1,
        "class": "injected",
    }
    update = main._prepare_movers_partial_valkey_update(quote)
    assert update is not None
    changed = update[0]
    assert changed["last_price"] == 99 and changed["scan_price"] == before["last_price"]
    assert changed["price_source"] == before["price_source"] == "scanner snapshot"
    assert before["last_price_source"] == "scanner snapshot"
    assert changed["last_price_source"] == "Valkey quote"
    assert changed["session_move_pct"] == before["session_move_pct"]
    assert changed["rank_5s"] == NA and changed["order_eligible"] is False
    assert "injected" not in changed.values()
    assert main._prepare_movers_partial_valkey_update(quote | {"delayed": True}) is None
    assert main.first_hint_unusual_volume()[0]["last_price"] == before["last_price"]
    source.clock += timedelta(seconds=10)
    stale = source.rows()[0]
    assert main._with_quote(stale, quote) == stale
    assert main._prepare_movers_partial_valkey_update(quote) is None


def test_e28846_unknown_observation_and_outcome(source: Source) -> None:
    source.publish(RTH, session="RTH")
    assert source.rows()[0]["rank_1m"] == NA
    rec = source.feed["symbols"]["RAYZ"]
    rec["closed_bars"] = {"1m": [minute("RAYZ", 0, 10, now=RTH), minute("RAYZ", 1, 10, now=RTH)]}
    assert source.rows()[0]["move_1m_pct"] == 0
    rec["revising_buckets"] = {"1m": [rec["closed_bars"]["1m"][0]]}
    assert source.rows()[0]["move_1m_pct"] == NA
    rec["revising_buckets"] = {}
    source.scan["full_market_top_movers"][0].pop("mtf_bar_slots")
    row = source.rows()[0]
    assert row["session_move_pct"] == NA and row["rank_1m"] == 1
    assert main.first_hint_unusual_volume()[0]["status"] == "HISTORY"


def test_971_watched_subset_is_not_all_symbols(source: Source) -> None:
    widget = main.WIDGETS["tier0_finos_live_movers"]
    assert "Watched" in widget["name"] and "USD 1" in widget["name"]
    assert "absolute" in widget["description"]
    source.publish(NOW, symbols=("RAYZ", "GLIM"))
    pool = source.scan["full_market_top_movers"]
    pool[0]["last_price"] = 7
    pool[1]["last_price"] = 0.75
    pool.append(candidate("OUTSIDE", NOW.isoformat(), price=30))
    winner, excluded = source.rows()
    assert winner["symbol"] == "RAYZ" and winner["session_move_pct"] == -30
    assert winner["rank"] == 1 and excluded["rank"] == NA
    assert excluded["drop_reason"] == "below the display floor"
    for row in (winner, excluded):
        assert row["set"] == "WATCHED" and row["price_floor_usd"] == 1
        assert row["coverage"] == "PARTIAL" and row["queried"] == 2


def test_971_uncovered_watched_names_remain_visible(source: Source) -> None:
    names = ["RAYZ", "GLIM", *(f"MISS{i}" for i in range(62))]
    source.publish(NOW, symbols=("RAYZ", "GLIM"))
    type_list(store.DISPLAY_ROOT, TYPES | {"MISS61": "Common Stock"}, LISTED)
    source.feed = terminal(names, NOW.isoformat(), "sip", "OVERNIGHT")
    del source.feed["symbols"]["GLIM"]
    grid = {row["symbol"]: row for row in source.rows()}
    assert set(grid) == set(names)
    assert grid["RAYZ"]["symbol_coverage"] == "COVERED"
    assert grid["GLIM"]["drop_reason"] == "no trade record in this session"
    assert grid["MISS61"]["drop_reason"] == "not loaded"
    assert grid["MISS0"]["drop_reason"] == "type unknown"
    for symbol in names[1:]:
        row = grid[symbol]
        assert row["symbol_coverage"] == "UNCOVERED"
        assert row["rank"] == row["last_price"] == NA
        assert row["queried"] == 64 and row["loaded"] == 2 and row["ranked"] == 1
        assert row["display_only"] and not row["order_eligible"]
    assert (
        main._prepare_movers_partial_valkey_update({"symbol": "MISS61", "last_price": 12}) is None
    )
    source.feed = terminal(["MISS0", "MISS1"], NOW.isoformat(), "sip", "OVERNIGHT")
    rows = source.rows()
    assert {row["symbol"] for row in rows} == {"MISS0", "MISS1"}
    assert all(row["symbol_coverage"] == "UNCOVERED" and row["rank"] == NA for row in rows)


def test_971_emission_is_not_delivery_or_outcome(source: Source) -> None:
    alert = source.scan[movers.ALERT_SETS[0]][0]
    alert.update(
        delivery_status="DELIVERED", outcome_status="SUCCESS", delivered_utc=NOW.isoformat()
    )
    row = source.rows()[0]
    original = main.first_hint_unusual_volume()[0]
    assert original["emitted_utc"] == NOW.isoformat()
    for record in (row, original):
        assert record["emission_status"] == "EMITTED"
        assert record["delivery_status"] == "UNKNOWN" and record["delivered_utc"] == "UNKNOWN"
        assert record["outcome_status"] == "UNKNOWN"
        assert record["minute_outcome"] == "MISSING"
    source.publish(RTH, session="RTH")
    item = source.scan[movers.ALERT_SETS[0]][0]
    item["mtf_bar_slots"]["1m"] = {"bar_state": "FORMING", "revision_count": 1}
    rec = source.feed["symbols"]["RAYZ"]
    bars = [minute("RAYZ", i, 10, now=source.clock) for i in range(2)]
    rec["closed_bars"] = {"1m": bars}
    assert source.rows()[0]["minute_outcome"] == "ORIGINAL"
    rec["revising_buckets"] = {"1m": [bars[0]]}
    revised = source.rows()[0]
    assert revised["minute_outcome"] == "REVISED" and revised["rank_1m"] == NA
    latest, older = main.first_hint_unusual_volume()
    assert latest["minute_outcome"] == "REVISED" and older == original
    assert latest["outcome_status"] == "UNKNOWN" and latest["delivery_status"] == "UNKNOWN"


def test_971_clock_socket_and_http_are_not_delivery_receipts(source: Source) -> None:
    client = TestClient(main.app)
    response = client.get(GRID)
    assert response.status_code == 200
    first = response.json()["rowData"][0]
    source.clock += timedelta(seconds=1)
    refreshed = client.get(GRID).json()["rowData"][0]
    assert first["stream_ts_utc"] < refreshed["stream_ts_utc"]
    assert first["generated_at_utc"] == refreshed["generated_at_utc"]
    with client.websocket_connect(WS) as ws:
        sent = ws.receive_json()
        assert sent["op"] == "snapshot"
    history = client.get(HISTORY)
    assert history.status_code == 200 and len(history.json()) == 1
    for row in [first, refreshed, *sent["rows"], *history.json()]:
        assert row["emission_status"] == "EMITTED"
        assert row["delivery_status"] == "UNKNOWN"
        assert row["delivered_utc"] == "UNKNOWN"
        assert row["outcome_status"] == "UNKNOWN"


def test_971_missing_scanner_keeps_known_subscriptions(source: Source) -> None:
    source.publish(NOW, symbols=("GLIM", "RAYZ"))
    source.movers_path.unlink()
    rows = main.finos_live_movers()["rowData"]
    assert {row["symbol"] for row in rows} == {"GLIM", "RAYZ"}
    assert all(row["symbol_coverage"] == "UNCOVERED" and row["loaded"] == NA for row in rows)
    assert not (store.DISPLAY_ROOT / store.DATABASE).exists()
    source.publish(NOW)
    assert source.rows()[0]["rank"] == 1
    source.publish(NOW, symbols=("GLIM", "RAYZ"))
    source.movers_path.unlink()
    error, prior, gap = main.finos_live_movers()["rowData"]
    assert error["feed_status"] == NA
    assert prior["symbol"] == "RAYZ" and prior["feed_status"] == "STALE"
    assert gap["symbol"] == "GLIM" and gap["symbol_coverage"] == "UNCOVERED"


def test_971_absent_outcome_is_not_a_due_missing_grade(source: Source) -> None:
    after = datetime(2026, 12, 14, 5, 15, tzinfo=UTC)
    source.publish(after)
    row = source.rows()[0]
    emission = main.first_hint_unusual_volume()[0]
    for record in (row, emission):
        assert record["outcome_status"] == record["grade_status"] == "UNKNOWN"
        assert record["definition_status"] == "AT_OR_AFTER_DEFINITION"
    # Invented, already reported labels only. The scanner has no grade or due flag.
    due = movers.alert_evidence(
        after.isoformat(), reported_grade="DUE_MISSING", missing_reason="feed gap"
    )
    assert due["missing_reason"] == "feed gap"
    assert due["grade_status"] == "DUE_MISSING" and due["outcome_status"] == "UNKNOWN"
    assert due["grade_status"] != emission["grade_status"]


def test_971_not_due_pre_definition_and_unobservable_are_not_failures(source: Source) -> None:
    freeze = datetime(2026, 12, 14, 5, 14, 59, tzinfo=UTC)
    source.publish(freeze - timedelta(microseconds=1))
    source.rows()
    source.publish(freeze)
    source.rows()
    at_freeze, earlier = main.first_hint_unusual_volume()
    assert earlier["definition_status"] == "PRE_DEFINITION"
    assert at_freeze["definition_status"] == "AT_OR_AFTER_DEFINITION"
    assert earlier["grade_status"] == at_freeze["grade_status"] == "UNKNOWN"
    not_due = movers.alert_evidence(freeze.isoformat(), reported_grade="NOT_YET_DUE")
    assert not_due["grade_status"] == "NOT_YET_DUE"
    for row in (earlier, at_freeze, not_due):
        assert row["grade_status"] not in ("DUE_MISSING", "FAILED", 0)
        assert row["delivery_status"] == row["delivered_utc"] == "UNKNOWN"
        assert row["outcome_status"] == "UNKNOWN"
        assert not {"grade", "failed", "failure_count", "score"} & row.keys()


def test_971_missing_fields_stay_unknown_without_account_inference(source: Source) -> None:
    injected = {"account": "invented", "active_account": "invented", "grade": 0, "due": True}
    for pool in (movers.ALERT_SETS[0], "full_market_top_movers"):
        source.scan[pool][0].update(injected)
    row = source.rows()[0]
    for record in (row, main.first_hint_unusual_volume()[0]):
        assert not set(injected) & record.keys()
        assert not any("account" in key for key in record)
        assert record["grade_status"] == record["outcome_status"] == "UNKNOWN"
        assert record["delivery_status"] == "UNKNOWN"
    source.movers_path.unlink()
    missing = main.finos_live_movers()["rowData"][0]
    assert missing["definition_status"] == missing["grade_status"] == "UNKNOWN"


def test_971_idle_minute_without_bars_does_not_publish_a_new_end(source: Source) -> None:
    source.publish(RTH.replace(second=59, microsecond=900000), session="RTH")
    before = source.rows()[0]
    source.clock += timedelta(milliseconds=200)
    after = source.rows()[0]
    assert main._row_diff_fingerprint(after) == main._row_diff_fingerprint(before)
    assert after["minute_end_utc"] == before["minute_end_utc"] == NA


def test_971_scope_denominators_delay_and_horizons(source: Source) -> None:
    source.publish(RTH, symbols=("RAYZ", "THUD"), session="RTH")
    source.feed["subscribed_symbols"].append("MISSING")
    rec = source.feed["symbols"]["RAYZ"]
    rec["closed_bars"] = {"1m": [minute("RAYZ", i, 10, now=RTH) for i in range(2)]}
    row = source.rows()[0]
    assert row["ranking_scope"] == "WATCHED ONLY" and row["coverage"] == "PARTIAL"
    assert [row[k] for k in ("queried", "eligible", "observed", "ranked")] == [3, 1, 2, 1]
    assert row["observed_1m"] == row["ranked_1m"] == row["rank_1m"] == 1
    assert row["eligible_5s"] == row["observed_5s"] == row["rank_5s"] == NA
    assert row["feed_source"] == "alpaca_sip" and row["feed_delay_s"] == "UNKNOWN"
    assert row["event_age_s"] == 0 and row["outcome_status"] == "UNKNOWN"
    source.clock += timedelta(seconds=10)
    assert all(r["rank_1m"] == NA and r["rank"] == NA for r in source.rows())


def test_971_excludes_tradingview_trading_and_merit_records(
    source: Source, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed = {
        source.movers_path,
        source.feed_path,
        source.root / movers.RANKING,
        store.DISPLAY_ROOT / store.LISTING,
    }
    read = store.read_bytes

    def only_publications(path: Path) -> bytes:
        assert path in allowed, path.name
        return read(path)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("unexpected TradingView, trading, P&L or merit input")

    for name in ("_read_evidence", "_load_json", "_live_snapshot", "_fetch_loopback_json"):
        monkeypatch.setattr(main, name, forbidden)
    monkeypatch.setattr(store, "read_bytes", only_publications)
    payload = {
        "tradingview": "excluded",
        "trading_record": "excluded",
        "merit": "excluded",
        "paper_pnl": 999,
    }
    source.scan.update(payload)
    source.scan["full_market_top_movers"][0].update(payload)
    row = source.rows()[0]
    assert row["session_move_pct"] == 10 and row["rank"] == 1
    assert all(
        not record.keys() & payload.keys() for record in (row, main.first_hint_unusual_volume()[0])
    )


def test_971_previous_session_is_not_current(source: Source) -> None:
    at_open = RTH.replace(hour=14, minute=30, second=1)
    source.publish(at_open - timedelta(seconds=2), session="PRE")
    source.clock = at_open
    source.feed = terminal(["RAYZ"], at_open.isoformat(), "sip", "RTH")
    assert source.rows()[0]["feed_status"] == NA
    source.publish(at_open, session="RTH")
    source.scan[movers.ALERT_SETS[0]][0]["session"] = "OVERNIGHT"
    assert source.rows()[0]["rank"] == NA
    assert not any(
        row.get("emitted_utc") == at_open.isoformat() for row in main.first_hint_unusual_volume()
    )


def test_971_signal_receipt_revision_pending_and_missing_are_distinct(source: Source) -> None:
    source.publish(RTH, session="RTH")
    source.rows()
    alert = main.first_hint_unusual_volume()[0]
    assert alert["declared_side"] == "no side"
    assert alert["decided_on_later_revised_event"] == "UNKNOWN"
    assert alert["delivery_status"] == alert["grade_status"] == "UNKNOWN"
    assert alert["first_observed_print_utc"] == alert["first_eligible_print_utc"] == "UNKNOWN"
    assert alert["first_valid_quote_utc"] == alert["delivered_utc"] == "UNKNOWN"
    assert not any("borrow" in key for key in alert)
    stamp = RTH.isoformat()
    later = RTH + timedelta(seconds=1)
    receipt = movers.DestinationReceipt("frozen-a", later, "invented destination")
    assert (
        movers.alert_evidence(stamp, identity="other", receipt=receipt)["delivery_status"]
        == "UNKNOWN"
    )
    received = movers.alert_evidence(
        stamp, identity="frozen-a", receipt=receipt, later_revised=True
    )
    assert (
        received["delivery_status"] == "RECEIVED" and received["delivered_utc"] == later.isoformat()
    )
    assert received["decided_on_later_revised_event"] is True
    assert received["grade_status"] == received["outcome_status"] == "UNKNOWN"
    assert movers.alert_evidence(stamp, reported_grade="DUE_MISSING")["grade_status"] == "UNKNOWN"
    pending = movers.alert_evidence(stamp, reported_grade="NOT_YET_DUE")
    before = movers.alert_evidence(
        NOW.isoformat(), reported_grade="DUE_MISSING", missing_reason="feed gap"
    )
    missing = movers.alert_evidence(stamp, reported_grade="DUE_MISSING", missing_reason="feed gap")
    assert before["pending_reason"] == "before definition"
    assert pending["pending_reason"] == "not yet due"
    assert missing["missing_reason"] == "feed gap" and missing["grade_status"] == "DUE_MISSING"
    assert all(row["outcome_status"] == "UNKNOWN" for row in (before, pending, missing))
    source.publish(later, session="RTH")
    source.scan[movers.ALERT_SETS[0]][0]["side"] = "SELL"
    source.rows()
    newest, older = main.first_hint_unusual_volume()
    assert newest["declared_side"] == "SELL" and older == alert


def test_971_signed_gainers_and_absolute_movers_are_distinct(source: Source) -> None:
    names = ("RAYZ", "TWIN", "GLIM", "FLAT", "VOID")
    source.publish(RTH, symbols=names, session="RTH")
    type_list(store.DISPLAY_ROOT, dict.fromkeys(names, "Common Stock"), LISTED)
    for item, price in zip(
        source.scan["full_market_top_movers"], (6, 11, 11, 10, None), strict=True
    ):
        item["last_price"] = price
        if price is not None:
            sym = item["symbol"]
            source.feed["symbols"][sym]["closed_bars"] = {
                "1m": [minute(sym, 0, price, now=RTH), minute(sym, 1, 10, now=RTH)]
            }
    source.write()
    client = TestClient(main.app)
    absolute = client.get(GRID).json()
    signed = client.get(GRID, params={"view": "gainers"}).json()
    assert client.get(GRID, params={"view": "complete-market"}).status_code == 422
    assert [r["symbol"] for r in absolute["rowData"]] == ["RAYZ", "GLIM", "TWIN", "FLAT", "VOID"]
    rows = signed["rowData"]
    assert [r["symbol"] for r in rows] == ["GLIM", "TWIN", "FLAT", "RAYZ", "VOID"]
    assert [r["session_move_pct"] for r in rows] == [10, 10, 0, -40, NA]
    assert [r["rank_signed"] for r in rows] == [1, 2, 3, 4, NA]
    assert [r["rank_signed_1m"] for r in rows] == [1, 2, 3, 4, NA]
    assert all(r["ranking_scope"] == "WATCHED ONLY" for r in rows)
    for view, visible, hidden in (
        (absolute, "rank", "rank_signed"),
        (signed, "rank_signed", "rank"),
    ):
        columns = {c["field"] for c in view["columnDefs"]}
        assert visible in columns and hidden not in columns
    with client.websocket_connect(WS + "?view=gainers") as ws:
        assert [r["symbol"] for r in ws.receive_json()["rows"]] == [r["symbol"] for r in rows]
    source.movers_path.unlink()
    assert all(row["rank_signed"] == NA for row in main.finos_live_movers("gainers")["rowData"])


def test_971_five_second_rank_is_unavailable_with_schema_reason(source: Source) -> None:
    response = main.finos_live_movers()
    fields = {col["field"] for col in response["columnDefs"]}
    assert "rank_5s" not in fields and "seconds_status" in fields
    for row in response["rowData"]:
        assert row["rank_5s"] == NA
        assert "UNAVAILABLE" in row["seconds_status"] and "execution tape" in row["seconds_status"]
    source.movers_path.unlink()
    assert all(
        "UNAVAILABLE" in row["seconds_status"] for row in main.finos_live_movers()["rowData"]
    )


def test_971_codex_p2_session_boundary_scan_id_replay_null_slot_and_overflow(
    source: Source,
) -> None:
    # 1. Previous-session prints across OVERNIGHT->PRE_MARKET and RTH->AFTER_HOURS stay STALE.
    pre_open = RTH.replace(hour=9, minute=0, second=1)  # 04:00:01 ET
    source.publish(pre_open, session="PRE_MARKET")
    source.feed["symbols"]["RAYZ"]["last_trade_utc"] = (pre_open - timedelta(seconds=2)).isoformat()
    source.write()
    pre_row = source.rows()[0]
    assert pre_row["feed_status"] == "STALE" and pre_row["rank"] == NA

    ah_open = RTH.replace(hour=21, minute=0, second=1)  # 16:00:01 ET
    source.publish(ah_open, session="AFTER_HOURS")
    source.feed["symbols"]["RAYZ"]["last_trade_utc"] = (ah_open - timedelta(seconds=2)).isoformat()
    source.write()
    ah_row = source.rows()[0]
    assert ah_row["feed_status"] == "STALE" and ah_row["rank"] == NA

    # 2. Grid and history expose identical scan_id when ranking has no custom scan_id.
    source.publish(ah_open + timedelta(seconds=5), session="AFTER_HOURS")
    grid_rows = source.rows()
    hist_rows = main.first_hint_unusual_volume()
    assert grid_rows[0]["feed_status"] == "CURRENT" and grid_rows[0]["rank"] == 1
    assert grid_rows[0]["scan_id"] == hist_rows[0]["scan_id"]
    before_replay_count = len(hist_rows)

    # 3. Replay rejection happens before alert capture; older unseen alerts do not enter history.
    source.publish(ah_open - timedelta(seconds=60), symbols=("GLIM",), session="RTH")
    replay_rows = source.rows()
    assert replay_rows[0]["drop_reason"] == "REPLAY"
    after_replay_hist = main.first_hint_unusual_volume()
    assert len(after_replay_hist) == before_replay_count
    assert all(row["symbol"] != "GLIM" for row in after_replay_hist)

    # 4. Persisted alert with {"1m": None} renders minute_outcome=MISSING without hiding history.
    source.publish(ah_open + timedelta(seconds=10), session="AFTER_HOURS")
    source.scan[movers.ALERT_SETS[0]][0]["mtf_bar_slots"] = {"1m": None}
    source.write()
    assert source.rows()[0]["feed_status"] == "CURRENT"
    null_slot_hist = main.first_hint_unusual_volume()
    assert null_slot_hist[0].get("drop_reason") is None
    assert null_slot_hist[0]["minute_outcome"] == "MISSING"
    assert len(null_slot_hist) == before_replay_count + 1

    # 5. Overflowing boundary ISO timestamp returns unavailable row instead of HTTP 500.
    source.scan["generated_at_utc"] = "0001-01-01T00:00:00+01:00"
    source.write()
    client = TestClient(main.app, raise_server_exceptions=False)
    grid_resp = client.get(GRID)
    hist_resp = client.get("/tier0/first-hint-unusual-volume")
    assert grid_resp.status_code == 200
    assert hist_resp.status_code == 200
    assert grid_resp.json()["rowData"][0]["drop_reason"].startswith("SCANNER_")
    assert hist_resp.json()[0]["drop_reason"].startswith("SCANNER_")

    # 6. Explicit scan_id takes precedence over ranking and stale ranking never masks a newer scan.
    t_explicit = ah_open + timedelta(seconds=20)
    (source.root / movers.RANKING).write_text(
        json.dumps({"as_of_utc": ah_open.isoformat(), "scan_id": "stale-rank-id"}),
        encoding="utf-8",
    )
    source.publish(t_explicit, session="AFTER_HOURS")
    source.scan["scan_id"] = "scan-explicit-971"
    source.write()
    assert source.rows()[0]["scan_id"] == "scan-explicit-971"
    assert main.first_hint_unusual_volume()[0]["scan_id"] == "scan-explicit-971"

    source.publish(ah_open + timedelta(seconds=22), session="AFTER_HOURS")
    source.scan.pop("scan_id", None)
    source.write()
    fresh_rows = source.rows()
    assert fresh_rows[0]["scan_id"] != "stale-rank-id"
    assert fresh_rows[0]["scan_id"] == main.first_hint_unusual_volume()[0]["scan_id"]
    (source.root / movers.RANKING).unlink()

    for bad_observer in ({"stage_status": ["timeout"]}, None, "invalid"):
        source.publish(ah_open + timedelta(seconds=25), session="AFTER_HOURS")
        source.scan["observer"] = bad_observer
        source.write()
        assert source.rows()[0]["drop_reason"].startswith("SCANNER_")


def test_971_history_only_watermark_blocks_older_replay_without_snapshot(source: Source) -> None:
    t_new = RTH + timedelta(seconds=30)
    source.publish(t_new, symbols=("RAYZ",), session="RTH")
    first_hist = main.first_hint_unusual_volume()
    assert len(first_hist) == 1 and first_hist[0]["symbol"] == "RAYZ"

    source.publish(RTH, symbols=("GLIM",), session="RTH")
    second_hist = main.first_hint_unusual_volume()
    assert len(second_hist) == 1
    assert all(row["symbol"] != "GLIM" for row in second_hist)


def ago(source: Source, seconds: float) -> str:
    return (source.clock - timedelta(seconds=seconds)).isoformat()


def test_1634_quiet_name_keeps_its_rank_and_shows_its_age(source: Source) -> None:
    source.publish(RTH, symbols=("RAYZ", "GLIM"), session="RTH")
    source.scan["full_market_top_movers"][0]["last_price"] = 12
    source.feed["symbols"]["RAYZ"]["last_trade_utc"] = ago(source, 120)
    quiet, busy = source.rows()
    assert [quiet[k] for k in ("symbol", "rank", "feed_age_s")] == ["RAYZ", 1, 120]
    assert [busy[k] for k in ("symbol", "rank", "feed_age_s")] == ["GLIM", 2, 0]
    assert quiet["scan_price"] == 12 and quiet["last_feed_trade_utc"] == ago(source, 120)
    for row in (quiet, busy):
        assert row["feed_status"] == row["ranking_status"] == "CURRENT"
        assert row["trading_status"] == "status not observed" and row["drop_reason"] == ""
        counts = [row[k] for k in ("ranked", "eligible", "loaded", "queried")]
        assert counts == [2, 2, 2, 2]


@pytest.mark.parametrize(
    "event_ago,published_ago,status,live",
    [
        pytest.param(5, 0, "SUPERVISING", True, id="event_5s_before_publication"),
        pytest.param(6, 0, "SUPERVISING", False, id="event_6s_before_publication"),
        pytest.param(0.9, 1, "SUPERVISING", False, id="event_after_publication"),
        pytest.param(10, 5, "SUPERVISING", True, id="publication_5s_old"),
        pytest.param(6, 6, "SUPERVISING", False, id="publication_6s_old"),
        pytest.param(0, -1, "SUPERVISING", False, id="publication_in_the_future"),
        pytest.param(0, 0, "FEED_LAGGING", False, id="lagging"),
        pytest.param(0, 0, None, False, id="no_status"),
        pytest.param(None, 0, "SUPERVISING", False, id="no_event"),
        pytest.param(0, None, "SUPERVISING", False, id="no_publication"),
    ],
)
def test_1634_feed_is_judged_as_a_whole(
    source: Source,
    event_ago: float | None,
    published_ago: float | None,
    status: str | None,
    live: bool,
) -> None:
    source.publish(RTH, symbols=("RAYZ", "GLIM", "THUD"), session="RTH")
    source.scan["full_market_top_movers"].pop(1)
    bars = [minute("RAYZ", i, 10 + i, now=RTH) for i in range(2)]
    source.feed["symbols"]["RAYZ"].update(last_trade_utc=ago(source, 120), closed_bars={"1m": bars})
    source.feed.update(
        status=status,
        published_at_utc=None if published_ago is None else ago(source, published_ago),
        feed_last_event_utc={} if event_ago is None else {"sip": ago(source, event_ago)},
    )
    rows = {row["symbol"]: row for row in source.rows()}
    assert set(rows) == {"RAYZ", "GLIM", "THUD"}
    if live:
        assert rows["RAYZ"]["rank"] == rows["RAYZ"]["rank_1m"] == rows["RAYZ"]["ranked"] == 1
        assert rows["GLIM"]["drop_reason"] == "not loaded"
        return
    for row in rows.values():
        assert row["drop_reason"] == "feed not live"
        for key in ("rank", "rank_signed", "rank_1m", "ranked", "eligible", "loaded", "queried"):
            assert row[key] == NA
        assert row["drops"] == row["breadth_pct"] == row["ranking_status"] == NA
    assert main._prepare_movers_partial_valkey_update({"symbol": "RAYZ", "last_price": 9}) is None


def test_1634_missing_feed_clocks_read_not_live(source: Source) -> None:
    for key in ("status", "published_at_utc", "feed_last_event_utc"):
        source.publish(NOW)
        del source.feed[key]
        assert source.rows()[0]["drop_reason"] == "feed not live", key


def test_1634_event_of_another_session_is_not_live(source: Source) -> None:
    at_open = RTH.replace(hour=14, minute=30, second=1)
    source.publish(at_open, session="RTH")
    source.feed["feed_last_event_utc"]["sip"] = ago(source, 2)
    assert source.rows()[0]["drop_reason"] == "feed not live"
    source.feed["feed_last_event_utc"]["sip"] = ago(source, 1)
    assert source.rows()[0]["rank"] == 1


def test_1634_only_trade_in_another_session(source: Source) -> None:
    source.publish(RTH.replace(hour=15, minute=5), session="RTH")  # 10:05 New York
    source.feed["symbols"]["RAYZ"]["last_trade_utc"] = "2026-12-14T13:00:00+00:00"
    row = source.rows()[0]
    assert row["drop_reason"] == "no trade record in this session"
    assert row["rank"] == NA and row["eligible"] == 0 and row["queried"] == 1
    assert row["feed_age_s"] == 7505 and row["feed_status"] == "STALE"


@pytest.mark.parametrize("feed", ["boats", "sip"])
def test_1634_blue_ocean_trade_is_no_record_for_the_tape(source: Source, feed: str) -> None:
    source.publish(datetime(2026, 12, 15, 2, 5, tzinfo=UTC))  # 21:05 New York
    record = source.feed["symbols"]["RAYZ"]
    assert source.rows()[0]["rank"] == 1
    record.update(feed=feed, last_trade_utc="2026-12-15T01:40:00+00:00")
    row = source.rows()[0]
    assert row["drop_reason"] == "no trade record in this session" and row["rank"] == NA
    # A trade of this minute on the other feed is no record either.
    record.update(feed="boats", last_trade_utc=source.clock.isoformat())
    assert source.rows()[0]["drop_reason"] == "no trade record in this session"


def test_1634_scan_of_180_and_181_seconds(source: Source) -> None:
    for age, reason in ((180, ""), (181, "STALE_SCANNER")):
        source.clock = NOW + timedelta(seconds=age)
        source.feed = terminal(["RAYZ"], source.clock.isoformat(), "sip", "OVERNIGHT")
        row = source.rows()[0]
        assert row["source_age_s"] == age and row["drop_reason"] == reason
        assert row["rank"] == row["ranked"] == (NA if reason else 1)


def test_1634_scan_of_the_session_before(source: Source) -> None:
    source.publish(RTH.replace(hour=20, minute=59, second=30), session="RTH")
    assert source.rows()[0]["rank"] == 1
    source.clock += timedelta(minutes=1)
    source.feed = terminal(["RAYZ"], source.clock.isoformat(), "sip", "AFTER_HOURS")
    for row in source.rows():
        assert row["rank"] == row["ranked"] == row["queried"] == NA
        assert row["drop_reason"] == "scan from another session"


def test_1634_signed_and_absolute_rank(source: Source) -> None:
    source.publish(RTH, symbols=("RAYZ", "GLIM"), session="RTH")
    source.scan["full_market_top_movers"][1]["last_price"] = 8
    rows = {row["symbol"]: row for row in source.rows()}
    fields = ("session_move_pct", "rank_signed", "rank")
    assert [rows["RAYZ"][k] for k in fields] == [10, 1, 2]
    assert [rows["GLIM"][k] for k in fields] == [-20, 2, 1]


@pytest.mark.parametrize(
    "symbol,faults,reason",
    [
        pytest.param("THUD", {"halted", "price", "trade"}, "fund", id="type_first"),
        pytest.param("RAYZ", {"halted", "price", "trade"}, "halted", id="halted"),
        pytest.param("RAYZ", {"halted", "trade"}, "halted", id="halted_without_trade_record"),
        pytest.param("RAYZ", {"price", "trade", "prior"}, "no valid price", id="no_price"),
        pytest.param(
            "RAYZ", {"trade", "prior", "floor"}, "no trade record in this session", id="no_trade"
        ),
        pytest.param("RAYZ", {"prior", "floor"}, "missing prior regular close", id="no_prior"),
        pytest.param("RAYZ", {"floor"}, "below the display floor", id="floor"),
    ],
)
def test_1634_one_reason_in_the_order_of_the_terms(
    source: Source, symbol: str, faults: set[str], reason: str
) -> None:
    source.publish(RTH, symbols=(symbol,), session="RTH")
    record = source.feed["symbols"][symbol]
    record["closed_bars"] = {"1m": [minute(symbol, i, 10, now=RTH) for i in range(2)]}
    if "trade" in faults:
        del record["last_trade_utc"]
    for item in (source.scan[pool][0] for pool in ("full_market_top_movers", movers.ALERT_SETS[0])):
        if "halted" in faults:
            item["halt_latched"] = True
        if "floor" in faults:
            item["last_price"] = 0.99
        if "price" in faults:
            item["last_price"] = 0
        if "prior" in faults:
            del item["mtf_bar_slots"]
    row = source.rows()[0]
    assert row["drop_reason"] == reason and row["drops"] == f"{reason} (1)"
    assert row["rank"] == row["rank_1m"] == NA and row["eligible"] == 0


def test_1634_known_halt_and_observed_status(source: Source) -> None:
    item = source.scan["full_market_top_movers"][0]
    item["status_timestamp_utc"] = "2026-12-14T01:00:00+00:00"  # 20:00 New York
    for facts, label in (
        ({"halt_latched": True, "status_observed": True}, "halted"),
        ({"halt_latched": False, "status_observed": False}, "status not observed"),
        ({"halt_latched": False}, "status not observed"),
        ({"halt_latched": False, "status_observed": True}, "status observed"),
    ):
        for key in ("halt_latched", "status_observed"):
            item.pop(key, None)
        item.update(facts)
        row = source.rows()[0]
        assert row["trading_status"] == label
        assert row["rank"] == (NA if label == "halted" else 1)
    for stamp in ("2026-12-14T00:59:59+00:00", "2026-12-14T02:03:06+00:00", None):
        item["status_timestamp_utc"] = stamp  # before the session, in the future, missing
        assert source.rows()[0]["trading_status"] == "status not observed"
    source.feed["subscribed_symbols"].append("GLIM")
    source.feed["symbols"]["GLIM"] = {"symbol": "GLIM", "halted": True}
    gap = source.rows()[1]
    assert gap["drop_reason"] == "not loaded" and gap["trading_status"] == "halted"


def test_1634_time_of_the_scan_price(source: Source) -> None:
    source.publish(RTH.replace(hour=14, minute=31), session="RTH")
    assert source.rows()[0]["scan_price_utc"] == "price time not supplied"
    assert source.rows()[0]["rank"] == 1
    item = source.scan["full_market_top_movers"][0]
    item["latest_trade_timestamp_utc"] = "2026-12-14T14:30:00+00:00"
    row = source.rows()[0]
    assert row["scan_price_utc"] == "2026-12-14T14:30:00+00:00" and row["rank"] == 1
    item["latest_trade_timestamp_utc"] = "2026-12-14T14:29:59+00:00"
    row = source.rows()[0]
    assert row["drop_reason"] == "no valid price"
    assert row["rank"] == row["session_move_pct"] == NA


def test_1634_price_of_the_same_night_before_the_tape(source: Source) -> None:
    source.publish(datetime(2026, 12, 15, 2, 5, tzinfo=UTC))  # 21:05 New York
    item = source.scan["full_market_top_movers"][0]
    for minute_utc, rank in (("01:45", 1), ("01:00", 1), ("00:59", NA)):  # the night opens at 01:00
        item["latest_trade_timestamp_utc"] = f"2026-12-15T{minute_utc}:00+00:00"
        assert source.rows()[0]["rank"] == rank, minute_utc


def test_1634_terminal_publishes_while_the_files_are_read(
    source: Source, monkeypatch: pytest.MonkeyPatch
) -> None:
    read = store.read_bytes

    def slow(path: Path) -> bytes:
        raw = read(path)
        if path.name == movers.MOVERS:
            source.clock += timedelta(milliseconds=60)
            source.feed = terminal(["RAYZ"], ago(source, 0.01), "sip", "OVERNIGHT")
            source.write()
        return raw

    monkeypatch.setattr(store, "read_bytes", slow)
    row = main.finos_live_movers()["rowData"][0]
    assert row["drop_reason"] == "" and row["rank"] == 1
    assert row["terminal_age_s"] == 0.01


def test_1634_file_replaced_while_it_is_opened(
    source: Source, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened, replaced = os.open, []

    def racing(path: Any, *args: Any, **kwargs: Any) -> int:
        fd = opened(path, *args, **kwargs)
        if path == movers.MOVERS and len(replaced) < times:
            replaced.append(path)
            fresh = source.movers_path.with_suffix(".fresh")
            fresh.write_bytes(source.movers_path.read_bytes())
            fresh.replace(source.movers_path)
        return fd

    for times, rank in ((1, 1), (2, NA)):
        replaced.clear()
        with monkeypatch.context() as patch:
            patch.setattr(store.os, "open", racing)
            assert main.finos_live_movers()["rowData"][0]["rank"] == rank
        assert len(replaced) == times


@pytest.mark.parametrize("damaged", [None, [], "text", 7])
def test_1634_damaged_record_costs_one_name(source: Source, damaged: Any) -> None:
    source.publish(NOW, symbols=("RAYZ", "GLIM"))
    source.feed["subscribed_symbols"].append("MISSING")
    source.feed["symbols"].update(GLIM=damaged, MISSING=damaged)
    rows = {row["symbol"]: row for row in source.rows()}
    assert rows["RAYZ"]["rank"] == 1 and rows["RAYZ"]["queried"] == 3
    assert rows["GLIM"]["drop_reason"] == "no trade record in this session"
    assert rows["MISSING"]["drop_reason"] == "type unknown"


def test_1634_gain_is_rounded_as_a_decimal(source: Source) -> None:
    source.publish(NOW, symbols=("RAYZ", "GLIM"))
    pool = source.scan["full_market_top_movers"]
    pool[0] = candidate("RAYZ", NOW.isoformat(), price=19.23, prior=19.20)
    pool[1] = candidate("GLIM", NOW.isoformat(), price=6.41, prior=6.40)
    first, second = source.rows()
    assert first["session_move_pct"] == second["session_move_pct"] == 0.1562  # exactly 0.15625
    assert (first["symbol"], second["symbol"]) == ("GLIM", "RAYZ")
    assert move(1e300, 1e-300) == NA


FRIDAY, MONDAY = "2026-12-11T21:00:00+00:00", "2026-12-14T21:00:00+00:00"
HALF_DAY, DAY_BEFORE = "2026-12-24T18:00:00+00:00", "2026-12-23T21:00:00+00:00"


@pytest.mark.parametrize(
    "clock,session,feed,right,wrong",
    [
        pytest.param("12-14 15:59", "RTH", "sip", FRIDAY, MONDAY, id="1559"),
        pytest.param("12-14 16:01", "AFTER_HOURS", "sip", MONDAY, FRIDAY, id="1601"),
        pytest.param("12-14 20:30", "OVERNIGHT", "boats", MONDAY, FRIDAY, id="2030"),
        pytest.param("12-14 21:05", "OVERNIGHT", "sip", MONDAY, FRIDAY, id="2105"),
        pytest.param("12-15 09:29", "PRE_MARKET", "sip", MONDAY, FRIDAY, id="0929"),
        pytest.param("12-13 20:30", "OVERNIGHT", "boats", FRIDAY, MONDAY, id="sunday_2030"),
        pytest.param("12-24 13:30", "AFTER_HOURS", "sip", HALF_DAY, DAY_BEFORE, id="half_day"),
        pytest.param("12-27 20:30", "OVERNIGHT", "boats", HALF_DAY, DAY_BEFORE, id="after_holiday"),
    ],
)
def test_1634_prior_close_of_the_last_regular_session(
    source: Source, clock: str, session: str, feed: str, right: str, wrong: str
) -> None:
    now = datetime.fromisoformat(f"2026-{clock}").replace(tzinfo=movers.NY).astimezone(UTC)
    type_list(store.DISPLAY_ROOT, TYPES, now)
    source.publish(now, feed, session=session)
    item = source.scan["full_market_top_movers"][0]
    daily = item["mtf_bar_slots"]["1D"]
    for close, dated, ranked in (
        (right, None, True),  # a row as the scanner writes it today
        (right, right[:10], True),  # a row that also dates the close
        (right, wrong[:10], False),
        (wrong, None, False),
        (wrong, right[:10], False),
    ):
        proof = daily["prior_session_evidence"]
        proof.update(prior_close_utc=close, prior_session_date=close[:10])
        daily["producer_finality"]["prior_close_utc"] = close
        item.pop("prior_close_date", None)
        if dated:
            item["prior_close_date"] = dated
        row = source.rows()[0]
        assert row["rank"] == (1 if ranked else NA), (close, dated, row["drop_reason"])
        assert row["prior_close"] == (10 if ranked else NA)
        assert row["drop_reason"] == ("" if ranked else "missing prior regular close")
    # The date beside the close has to name the same session, in both places.
    proof.update(prior_close_utc=right, prior_session_date=right[:10])
    daily["producer_finality"]["prior_close_utc"] = right
    del item["prior_close_date"]
    assert source.rows()[0]["rank"] == 1
    for place in (proof, daily):
        kept = place.get("prior_session_date")
        place["prior_session_date"] = wrong[:10]
        assert source.rows()[0]["drop_reason"] == "missing prior regular close"
        place["prior_session_date"] = kept or right[:10]
    # A close stamped a day after its session. After a Friday that is a Saturday.
    late = (datetime.fromisoformat(right) + timedelta(days=1)).isoformat()
    proof["prior_close_utc"] = daily["producer_finality"]["prior_close_utc"] = late
    assert source.rows()[0]["drop_reason"] == "missing prior regular close"


@pytest.mark.parametrize("clock", ["17:30", "20:30"])
@pytest.mark.parametrize("scanned", ["16:59", "now"])
def test_1634_no_session_after_the_half_day(source: Source, clock: str, scanned: str) -> None:
    def at(hour: str) -> datetime:
        return datetime.fromisoformat(f"2026-12-24 {hour}").replace(tzinfo=movers.NY)

    last = at("16:59").astimezone(UTC)
    type_list(store.DISPLAY_ROOT, TYPES, last)
    source.publish(last, session="AFTER_HOURS")
    for row in source.scan["full_market_top_movers"]:
        daily = row["mtf_bar_slots"]["1D"]
        daily["prior_session_evidence"].update(
            prior_close_utc=HALF_DAY, prior_session_date=HALF_DAY[:10]
        )
        daily["producer_finality"]["prior_close_utc"] = HALF_DAY
    assert source.rows()[0]["rank"] == 1
    source.clock = at(clock).astimezone(UTC)
    if scanned == "now":
        source.publish(source.clock, session="CLOSED")
    for row in source.rows():
        assert row["drop_reason"] == "no session is running"
        assert row["rank"] == row["rank_signed"] == NA and row["ranking_status"] != "CURRENT"
        assert [row[k] for k in ("ranked", "eligible", "loaded", "queried")] == [NA] * 4


def test_1634_reverse_split_without_a_factor(source: Source) -> None:
    item = source.scan["full_market_top_movers"][0]
    item["last_price"] = 100
    del item["mtf_bar_slots"]["1D"]["prior_session_evidence"]["split_factor"]
    row = source.rows()[0]
    assert row["prior_close"] == row["session_move_pct"] == row["rank"] == NA
    assert row["drop_reason"] == "missing prior regular close"


def test_1634_one_name_per_type(source: Source) -> None:
    reads = {
        "Common Stock": "stock",
        "ADR": "stock",
        "NY Reg Shrs": "stock",
        "REIT": "stock",
        "ETP": "fund",
        "Closed-End Fund": "fund",
        **{kind: kind for kind in ("MLP", "Ltd Part", "Royalty Trst", "Unit", "Equity WRT")},
        "type unknown": "type unknown",
    }
    names = {f"N{i}": kind for i, kind in enumerate(reads)}
    type_list(store.DISPLAY_ROOT, names, LISTED)
    source.publish(NOW, symbols=(*names, "NEW"))
    rows = {row["symbol"]: row for row in source.rows()}
    assert rows["NEW"]["instrument"] == rows["NEW"]["drop_reason"] == "type unknown"
    for name, kind in names.items():
        assert rows[name]["instrument"] == reads[kind]
        assert (rows[name]["rank"] != NA) == (reads[kind] == "stock")
        assert rows[name]["drop_reason"] == ("" if reads[kind] == "stock" else reads[kind])


def test_1634_new_fields_reach_the_grid(source: Source) -> None:
    response = main.finos_live_movers()
    fields = {column["field"] for column in response["columnDefs"]}
    assert {"trading_status", "scan_price_utc", "last_price_source"} <= fields & response[
        "rowData"
    ][0].keys()
