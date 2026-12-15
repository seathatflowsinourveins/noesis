"""MASTER 1143. Exercise the production scan, publication, CLI and Tab 6 together."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from fastapi.testclient import TestClient
from tests.test_stage400_ranking_contract_and_scanner_clock import _offline_scanner, _scan_evidence

from tier0_sota.live import all_market_sector_ranker as ranker
from tier0_sota.live import scanner
from tier0_sota.openbb_backend import main as backend
from tier0_sota.terminal.manifest import MAX_ALLOWED_STALENESS_SEC

MOVERS = "live_whole_market_movers_manifest.json"
RANKED = ranker.LIVE_5PILLAR_PARQUET_FILENAME
BOARD = ranker.LIVE_SECTOR_BOARD_PARQUET_FILENAME
GET = "/tier0/finos-all-market-5pillar"
NOW = datetime(2026, 12, 8, 1, 1, tzinfo=UTC)


@pytest.fixture
def directory(tmp_path, monkeypatch):
    path = tmp_path / "manifests"
    path.mkdir()
    monkeypatch.setattr(backend, "MANIFEST_DIR", path)
    monkeypatch.setattr(scanner, "_load_persymbol_mtf_playback_lookup", lambda *a, **kw: {})
    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **kw: ({}, {}))

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW.astimezone(tz)

    monkeypatch.setattr(ranker, "datetime", Clock)
    # Use the stage400 same-boot control, including an independently read observer clock.
    stamp = [NOW]

    def boot_ns():
        return 10**14 + int((stamp[0] - NOW).total_seconds() * 1e9)

    def produced(*, generated_at_utc, scan_code_digest, **kw):
        stamp[0] = datetime.fromisoformat(generated_at_utc)
        return dict(
            _scan_evidence(generated_at_utc, scan_code_digest),
            boottime_ns=boot_ns(),
            monotonic_ns=boot_ns(),
        )

    monkeypatch.setattr(scanner, "capture_scan_clock_evidence", produced)
    observe = ranker.rc.capture_observer_clock_evidence
    monkeypatch.setattr(
        ranker.rc,
        "capture_observer_clock_evidence",
        lambda: observe(
            wall_utc=(stamp[0] + timedelta(milliseconds=102)).isoformat(),
            boot_id="boot-a",
            boottime_ns=boot_ns() + 100_000_000,
            monotonic_ns=boot_ns() + 100_000_000,
            clock_resolution_us=1,
            read_host_clock=False,
        ),
    )
    return path


def _scan(path: Path, now: datetime = NOW):
    cycle = scanner.ObserverCycle(now, time.monotonic(), [])
    scan = replace(_offline_scanner(path, now), observer=cycle)
    scan.scan(now_utc=now, output_path=path / MOVERS)
    return scan, cycle


@pytest.mark.parametrize("hour", [1, 2])
def test_post_visibility_publication(directory, monkeypatch, hour):
    now = NOW.replace(hour=hour)
    writer = ranker.write_all_market_5pillar_parquets
    seen = []

    def blocked(*args: Any, **kwargs: Any):
        seen.append((directory / MOVERS).exists())
        Event().wait(0.25)  # Inject I/O cost. Publication order is checked before blocking.
        return writer(*args, **kwargs)

    monkeypatch.setattr(ranker, "write_all_market_5pillar_parquets", blocked)
    scan, cycle = _scan(directory, now)
    assert seen == [True]
    assert cycle.timings["all_market_parquets"] >= 0.25
    assert "movers" in cycle.visible
    snapshot = ranker.load_live_all_market_5pillar_snapshot(directory.parent, now_utc=now)
    assert snapshot["source_path"] == "PARQUET_LIVE"
    assert snapshot["feed_source"] == ("alpaca_boats" if hour == 1 else "alpaca_sip")
    assert snapshot["as_of_utc"] == now.isoformat()
    before = [(directory / f).read_bytes() for f in (RANKED, BOARD)]
    scan.sweep_fast_snapshot_top_movers(
        now,
        "OVERNIGHT",
        scanner.resolve_session_market_feed("OVERNIGHT", int(now.timestamp() * 1e9)),
    )
    assert seen == [True]
    assert [(directory / f).read_bytes() for f in (RANKED, BOARD)] == before


def test_unavailable_and_cli_preservation(directory, capsys):
    client = TestClient(backend.app)
    assert client.get(GET).json()[0]["source_path"] == "UNAVAILABLE"
    _scan(directory)
    paths = [directory / name for name in (RANKED, BOARD)]
    prior = [p.read_bytes() for p in paths]
    (directory / MOVERS).write_bytes(b"{bad")
    for extra in ([], ["--verify-parity"]):
        capsys.readouterr()
        assert ranker.main(["--data-root", str(directory.parent), "--write-parquets", *extra]) == 1
        assert json.loads(capsys.readouterr().out)["parity_ok"] is None
        assert [p.read_bytes() for p in paths] == prior
    assert client.get(GET).json()[0]["source_path"] == "UNAVAILABLE"


def test_generation_and_boundary_rejection(directory):
    _scan(directory)
    load = ranker.load_live_all_market_5pillar_snapshot
    assert (
        load(directory.parent, now_utc=NOW - timedelta(seconds=1))["source_path"] == "UNAVAILABLE"
    )
    for when in (NOW + timedelta(seconds=905), NOW.replace(hour=2)):
        snap = load(directory.parent, now_utc=when)
        assert snap["source_path"] == "STALE"
        assert snap["as_of_utc"] == NOW.isoformat()
    for name in (RANKED, BOARD, MOVERS, scanner.DEFAULT_GRAND_MARKET_RANKING_FILENAME):
        path = directory / name
        data = path.read_bytes()
        path.write_bytes(data + b" ")
        assert load(directory.parent)["source_path"] == "UNAVAILABLE"
        path.write_bytes(data)
        assert load(directory.parent)["source_path"] == "PARQUET_LIVE"


def test_guard_publication_targets(tmp_path, monkeypatch):
    info = tmp_path / "mountinfo"
    cold = tmp_path / "backup"
    bind = tmp_path / "bind"
    alias = tmp_path / "alias"
    cold.mkdir()
    bind.mkdir()
    alias.symlink_to(cold)
    info.write_text(
        "22 1 8:16 / / rw,relatime - ext4 /dev/sdc rw\n"
        f"45 22 0:39 / {cold} rw,noatime - 9p drvfs rw\n"
        f"46 22 0:39 / {bind} rw,noatime - 9p drvfs rw\n"
    )
    monkeypatch.setenv("TIER0_MOUNTINFO_PATH", str(info))
    resolve = scanner.ExtremeMoverScanner()._resolve_all_market_manifest_dir
    assert resolve(output_path=tmp_path / MOVERS) == tmp_path
    for path in (cold, bind, alias):
        monkeypatch.setenv("TIER0_MANIFEST_DIR", str(path))
        assert resolve() is None
        assert resolve(output_path=path / MOVERS) is None
        assert ranker.main(["--data-root", str(path), "--write-parquets"]) == 1
        assert not list(path.iterdir())
    monkeypatch.delenv("TIER0_MANIFEST_DIR")
    monkeypatch.setenv("TIER0_DATA_ROOT", str(bind))
    assert resolve() is None
    for name in (RANKED, BOARD, MOVERS, ranker._RECEIPT):
        link = tmp_path / name
        link.symlink_to(cold / name)
        with pytest.raises(ValueError, match="Non-native"):
            ranker._guard_paths(tmp_path, tmp_path)
        link.unlink()
    assert not list(cold.iterdir())


@pytest.mark.parametrize("hour", [1, 2])
def test_handoff_does_not_republish_prior_feed(directory, monkeypatch, hour):
    boundary = NOW.replace(hour=hour, minute=0)
    prior = boundary - timedelta(minutes=1)
    _scan(directory, prior)
    files = [directory / n for n in (MOVERS, RANKED, BOARD, ranker._RECEIPT)]
    before = [p.read_bytes() for p in files]
    cycle = scanner.ObserverCycle(boundary, time.monotonic(), [])
    scan = replace(_offline_scanner(directory, boundary), observer=cycle)
    with monkeypatch.context() as mp:
        mp.setattr(scan.data_client, "get_stock_bars", lambda req: SimpleNamespace(data={}))
        result = scan.scan(now_utc=boundary, output_path=directory / MOVERS)
    assert result["reason"] == scanner.FEED_BOUNDARY_FIRST_MINUTE_NO_BARS
    assert before == [p.read_bytes() for p in files]
    snap = ranker.load_live_all_market_5pillar_snapshot(directory.parent, now_utc=boundary)
    assert snap["source_path"] == "STALE"
    assert snap["parquet_age_seconds"] == 60
    assert snap["as_of_utc"] == prior.isoformat()
    monkeypatch.setattr(ranker.datetime, "now", classmethod(lambda cls, tz=None: boundary))
    (status,) = TestClient(backend.app).get(GET).json()
    assert status["source_path"] == "STALE" and "symbol" not in status
    assert status["stale_count"] > 0 and status["parquet_age_seconds"] == 60
    next_minute = boundary + timedelta(minutes=1)
    _scan(directory, next_minute)
    assert all(p.read_bytes() != data for p, data in zip(files, before, strict=True))
    assert (
        ranker.load_live_all_market_5pillar_snapshot(directory.parent, now_utc=next_minute)[
            "source_path"
        ]
        == "PARQUET_LIVE"
    )


def test_replay_count_clock_and_schema_fail_closed(directory, monkeypatch):
    _scan(directory)
    receipt = directory / ranker._RECEIPT
    old = {p: p.read_bytes() for p in (receipt, directory / RANKED, directory / BOARD)}
    now = NOW + timedelta(seconds=20)
    _scan(directory, now)
    load = ranker.load_live_all_market_5pillar_snapshot
    assert load(directory.parent, now_utc=now)["source_path"] == "PARQUET_LIVE"
    good = {p: p.read_bytes() for p in old}
    for path, data in old.items():
        path.write_bytes(data)
    assert load(directory.parent, now_utc=now)["source_path"] == "UNAVAILABLE"
    for path, data in good.items():
        path.write_bytes(data)
    doc = json.loads(good[receipt])
    for field, value in (
        ("writer_id", "radar"),
        ("scan_id", "wrong"),
        ("scan_code_digest", "cd" * 32),
        ("qualifying_count", True),
        ("row_count", 0),
        ("board_count", 1),
        ("feed_source", "alpaca_sip"),
        ("session", "CLOSED"),
        ("empty_sweep_attested", True),
    ):
        receipt.write_text(json.dumps({**doc, field: value}))
        assert load(directory.parent, now_utc=now)["source_path"] == "UNAVAILABLE"
    receipt.unlink()
    assert load(directory.parent, now_utc=now)["source_path"] == "UNAVAILABLE"
    receipt.write_bytes(good[receipt])
    # Even a matching byte digest cannot bless a foreign schema or a different board.
    for name, column in (
        (RANKED, pl.lit("incompatible").alias("schema_version")),
        (BOARD, pl.lit(1e-10).alias("order_eligible")),
        (BOARD, pl.lit("OTHER").alias("top_alpha_symbol")),
    ):
        file = directory / name
        metadata = pl.read_parquet_metadata(file)["generation"]
        pl.read_parquet(file).with_columns(column).write_parquet(
            file, metadata={"generation": metadata}
        )
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        receipt.write_text(json.dumps({**doc, name: digest}))
        assert load(directory.parent, now_utc=now)["source_path"] == "UNAVAILABLE"
        file.write_bytes(good[file])
        receipt.write_bytes(good[receipt])
    assert load(directory.parent, now_utc=now)["source_path"] == "PARQUET_LIVE"
    monkeypatch.setattr(ranker.rc, "capture_observer_clock_evidence", lambda: {})
    assert load(directory.parent, now_utc=now)["source_path"] == "UNAVAILABLE"


def test_full_pre_slice_publication(directory, monkeypatch):
    scan = _offline_scanner(directory, NOW)
    universe = {f"QUAL{i:02d}": "NASDAQ" for i in range(40)}
    monkeypatch.setattr(scanner.ExtremeMoverScanner, "_load_nms_universe", lambda *a: universe)
    assert scan.data_client is not None
    original = scan.data_client.get_stock_snapshot
    # 977/e34124. A current quote must not freshen an old or undated trade.
    stamps = {
        "QUAL00": NOW - timedelta(minutes=20),
        "QUAL01": None,
        "QUAL02": NOW - timedelta(seconds=1),
        "QUAL03": NOW + timedelta(minutes=1),
    }

    def expanded(req):
        snaps = original(req)
        for sym in req.symbol_or_symbols:
            if sym in universe:
                snaps[sym] = SimpleNamespace(
                    latest_trade=SimpleNamespace(price=110.0, timestamp=stamps.get(sym, NOW)),
                    latest_quote=SimpleNamespace(bid_price=109.99, ask_price=110.01, timestamp=NOW),
                    daily_bar=SimpleNamespace(open=100, close=110, vwap=108, volume=2e6),
                    previous_daily_bar=SimpleNamespace(close=100, volume=3e5),
                )
        return snaps

    monkeypatch.setattr(scan.data_client, "get_stock_snapshot", expanded)
    manifest = scan.scan(now_utc=NOW, output_path=directory / MOVERS)
    assert manifest["full_market_sweep_summary"]["qualifying_movers_count"] == 40
    assert len(manifest["full_market_top_movers"]) == 25
    for filename in (MOVERS, scanner.DEFAULT_GRAND_MARKET_RANKING_FILENAME):
        assert b"price_observed_at_utc" not in (directory / filename).read_bytes()
    frame = pl.read_parquet(directory / RANKED)
    assert set(universe) <= set(frame["symbol"])
    assert not frame["order_eligible"].any()
    rows = TestClient(backend.app).get(GET, params={"limit": 0}).json()
    assert {r["symbol"] for r in rows} == set(frame["symbol"])
    assert all(r["feed_source"] == "alpaca_boats" and not r["order_eligible"] for r in rows)
    by_symbol = {r["symbol"]: r for r in rows}
    live = by_symbol["QUAL02"]
    assert live["source_path"] == "PARQUET_LIVE" and live["last_price"] == 110.0
    assert live["daily_chg_pct"] == 10.0
    assert by_symbol["QUAL00"]["source_path"] == "STALE"
    assert by_symbol["QUAL01"]["source_path"] == "UNAVAILABLE"
    assert by_symbol["QUAL03"]["source_path"] == "UNAVAILABLE"
    for symbol, stamp in stamps.items():
        row = by_symbol[symbol]
        assert row["as_of_utc"] == NOW.isoformat()
        assert row["price_observed_at_utc"] == (stamp.isoformat() if stamp else None)
        if symbol != "QUAL02":
            assert row["last_price"] is None and row["daily_chg_pct"] is None
    assert live["stale_count"] == sum(r["source_path"] == "STALE" for r in rows) >= 1
    assert (
        live["unavailable_price_count"] == sum(r["source_path"] == "UNAVAILABLE" for r in rows) >= 2
    )
    load = ranker.load_live_all_market_5pillar_snapshot
    assert load(directory.parent)["price_status"]["QUAL00"] == "STALE"
    assert ranker.main(["--data-root", str(directory.parent), "--write-parquets"]) == 0
    assert TestClient(backend.app).get(GET, params={"limit": 0}).json() == rows
    cutoff = NOW + timedelta(seconds=MAX_ALLOWED_STALENESS_SEC - 1)
    assert load(directory.parent, now_utc=cutoff)["price_status"]["QUAL02"] == "CURRENT"
    expired = cutoff + timedelta(microseconds=1)
    assert load(directory.parent, now_utc=expired)["price_status"]["QUAL02"] == "STALE"
    assert (
        load(directory.parent, now_utc=NOW + timedelta(minutes=1))["price_status"]["QUAL03"]
        == "UNAVAILABLE"
    )


def test_observed_zero_then_expiry(directory, monkeypatch, capsys):
    scan = replace(_offline_scanner(directory, NOW), pin_symbols=())
    monkeypatch.setattr(scanner.ExtremeMoverScanner, "_discover_raw", lambda *a, **kw: {})
    monkeypatch.setattr(
        scanner.ExtremeMoverScanner, "_load_nms_universe", lambda *a: {"FLAT": "NASDAQ"}
    )
    flat = SimpleNamespace(
        latest_trade=SimpleNamespace(price=0.5),
        daily_bar=SimpleNamespace(close=0.5, volume=100.0),
        previous_daily_bar=SimpleNamespace(close=0.5, volume=100.0),
    )
    monkeypatch.setattr(scan.data_client, "get_stock_snapshot", lambda req: {"FLAT": flat})
    doc = scan.scan(now_utc=NOW, output_path=directory / MOVERS)
    assert doc["full_market_sweep_summary"]["universe_scanned"] == 1
    assert doc["full_market_sweep_summary"]["qualifying_movers_count"] == 0
    load = ranker.load_live_all_market_5pillar_snapshot
    assert load(directory.parent)["source_path"] == "PARQUET_LIVE_EMPTY"
    assert pl.read_parquet(directory / RANKED).height == 0
    (status,) = TestClient(backend.app).get(GET).json()
    assert status["below_sweep_floor_count"] == 1
    assert status["missing_snapshot_count"] == 0
    assert status["halted_count"] is status["missing_prior_close_count"] is None
    capsys.readouterr()
    assert (
        ranker.main(["--data-root", str(directory.parent), "--write-parquets", "--verify-parity"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["parity_ok"] is None
    assert load(directory.parent, now_utc=NOW + timedelta(seconds=905))["source_path"] == "STALE"
    (directory / MOVERS).write_text(
        json.dumps({"generated_at_utc": "2020-05-01T14:30:00Z", "entries": [{"symbol": "ZOMBIE"}]})
    )
    assert (
        load(directory.parent, now_utc=NOW + timedelta(seconds=905))["source_path"] == "UNAVAILABLE"
    )
    assert ranker.main(["--data-root", str(directory.parent), "--write-parquets"]) == 1
    assert pl.read_parquet(directory / RANKED).is_empty()


def test_cli_parity_and_failed_commit(directory, monkeypatch, capsys):
    _scan(directory)
    args = ["--data-root", str(directory.parent), "--write-parquets"]
    for extra in ([], ["--engine", "duckdb", "--verify-parity"]):
        capsys.readouterr()
        assert ranker.main([*args, *extra]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["parity_ok"] is (True if extra else None)
        assert out["parity_checked"] == bool(extra)
        assert out["as_of_utc"] == NOW.isoformat()
    files = [directory / n for n in (RANKED, BOARD, ranker._RECEIPT)]
    before = [p.read_bytes() for p in files]
    real = os.replace

    def fail_second(src, dst):
        if Path(dst) == directory / BOARD:
            raise OSError("disk full")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", fail_second)
    assert ranker.main(args) == 1
    assert before == [p.read_bytes() for p in files]
    assert (
        ranker.load_live_all_market_5pillar_snapshot(directory.parent)["source_path"]
        == "PARQUET_LIVE"
    )
    _scan(directory, NOW + timedelta(seconds=5))
    assert before == [p.read_bytes() for p in files]
    assert (
        ranker.load_live_all_market_5pillar_snapshot(
            directory.parent, now_utc=NOW + timedelta(seconds=6)
        )["source_path"]
        == "UNAVAILABLE"
    )
