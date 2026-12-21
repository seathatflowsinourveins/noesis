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
    ranked = snapshot["ranked_df"]
    assert "same_session_minutes" in ranked["tod_rvol_source"].to_list()
    # Create a prior-schema publication with the real writer and receipt.
    commit = ranker._commit

    def legacy(path, raw, identity, frame, board, **kwargs):
        return commit(path, raw, identity, frame.drop("tod_rvol_source"), board, **kwargs)

    monkeypatch.setattr(ranker, "_commit", legacy)
    _scan(directory, now)
    assert "tod_rvol_source" not in pl.read_parquet_schema(directory / RANKED)
    for engine in ("polars", "duckdb"):
        prior = ranker.load_live_all_market_5pillar_snapshot(
            directory.parent, now_utc=now, engine=engine
        )
        assert prior["source_path"] == "PARQUET_LIVE"
        restored = prior["ranked_df"]
        assert set(restored["tod_rvol_source"]) == {"unknown"}
        assert restored.drop("tod_rvol_source").equals(ranked.drop("tod_rvol_source"))


def test_unavailable_and_cli_preservation(directory, capsys):
    client = TestClient(backend.app)
    (missing,) = client.get(GET).json()
    assert missing["source_path"] == "UNAVAILABLE"
    assert missing["observed_symbol_count"] is missing["universe_scanned"] is None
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
    assert status["observed_symbol_count"] == pl.read_parquet(directory / RANKED).height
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


def test_legacy_pair_rejection_and_same_scan_observations(directory, monkeypatch, capsys):
    # #421 and #423 share a schema version. The 51-column file still lacks
    # the row clock and provenance needed for a rewrite. 977/e34124–26.
    # Keep the full synthetic minute history inside this session.
    cutoff = NOW.replace(minute=31)
    instant = cutoff + timedelta(seconds=3)
    observed = instant - timedelta(seconds=1)
    monkeypatch.setattr(ranker.datetime, "now", classmethod(lambda cls, tz=None: instant))
    scan = _offline_scanner(directory, instant)
    assert scan.data_client is not None
    original = scan.data_client.get_stock_snapshot

    def current(req):
        snaps = original(req)
        for snap in snaps.values():
            snap.latest_trade.timestamp = observed
            snap.latest_quote.timestamp = instant
        return snaps

    monkeypatch.setattr(scan.data_client, "get_stock_snapshot", current)
    doc = scan.scan(now_utc=instant, output_path=directory / MOVERS)
    entry = next(row for row in doc["entries"] if row["symbol"] == "CBRS")
    assert entry["bar_close_utc"] == cutoff.isoformat()
    paths = [directory / name for name in (RANKED, BOARD)]
    client = TestClient(backend.app)
    load = ranker.load_live_all_market_5pillar_snapshot
    args = ["--data-root", str(directory.parent), "--write-parquets"]
    modes = ([], ["--engine", "duckdb", "--verify-parity"])
    for mode in modes:
        for path in paths:
            os.utime(path, (1, 1))
        snap = load(directory.parent)
        frame = snap["ranked_df"]
        assert frame.width == 55 and frame.height > 0
        assert snap["as_of_utc"] == instant.isoformat()
        enriched = frame.filter(pl.col("symbol") == "CBRS").row(0, named=True)
        assert enriched["as_of_utc"] == entry["bar_close_utc"]
        assert enriched["avwap_provenance"] == "OBSERVED_ANCHORED_VWAP"
        rows = client.get(GET).json()
        row = next(r for r in rows if r["symbol"] == "CBRS")
        assert row["scan_generated_at_utc"] == instant.isoformat()
        assert row["as_of_utc"] == entry["bar_close_utc"]
        assert row["price_observed_at_utc"] == observed.isoformat()
        assert row["last_price"] == 117 and row["daily_chg_pct"] == 4.46
        assert row["avwap_dist_pct"] == enriched["avwap_dist_pct"] != 0
        assert row["vwap_dist_pct"] is None
        assert row["vol_buildup_ratio"] == entry["vol_buildup_ratio"] == 2
        assert row["natr_pct"] == enriched["natr_pct"]
        assert row["sigma_breakout"] == enriched["sigma_breakout"]
        assert "scenario_cohort" not in row and "avwap_provenance" not in row
        assert ranker.main([*args, *mode]) == 0
        assert client.get(GET).json() == rows

    # SPY is entry-only. Its selected price is from the closed bar, not
    # from a newer quote or trade. The captured CBRS trade is still fresh.
    later = cutoff + timedelta(seconds=MAX_ALLOWED_STALENESS_SEC + 1)
    with monkeypatch.context() as mp:
        mp.setattr(ranker.datetime, "now", classmethod(lambda cls, tz=None: later))
        by_symbol = {r["symbol"]: r for r in client.get(GET).json()}
        assert by_symbol["CBRS"]["last_price"] == 117
        assert by_symbol["SPY"]["source_path"] == "STALE"
        assert by_symbol["SPY"]["price_observed_at_utc"] == cutoff.isoformat()
        assert by_symbol["SPY"]["last_price"] is None

    legacy = frame.drop("as_of_utc", "scenario_cohort", "avwap_provenance", "tod_rvol_source")
    assert legacy.width == 51 and legacy.height > 0
    # A current file timestamp and an updated digest cannot repair an old
    # row clock or make the legacy schema a current publication.
    receipt = directory / ranker._RECEIPT
    record = json.loads(receipt.read_bytes())
    tags = pl.read_parquet_metadata(paths[0])
    metadata = {key: tags[key] for key in ("generation", "measurements", "price_observed_at_utc")}
    for stamp, expected in (
        ("2020-05-01T14:30:00+00:00", "STALE"),
        ("", "UNAVAILABLE"),
        ((instant + timedelta(seconds=1)).isoformat(), "UNAVAILABLE"),
    ):
        frame.with_columns(
            pl.when(pl.col("symbol") == "CBRS")
            .then(pl.lit(stamp))
            .otherwise(pl.col("as_of_utc"))
            .alias("as_of_utc")
        ).write_parquet(paths[0], metadata=metadata)
        record[RANKED] = hashlib.sha256(paths[0].read_bytes()).hexdigest()
        receipt.write_text(json.dumps(record))
        altered = next(row for row in client.get(GET).json() if row["symbol"] == "CBRS")
        assert altered["source_path"] == expected and altered["last_price"] is None
        assert altered["as_of_utc"] == (stamp or None)
        assert altered["price_observed_at_utc"] == observed.isoformat()
    legacy.write_parquet(paths[0], metadata=metadata)
    record[RANKED] = hashlib.sha256(paths[0].read_bytes()).hexdigest()
    receipt.write_text(json.dumps(record))
    assert load(directory.parent)["source_path"] == "UNAVAILABLE"
    legacy.write_parquet(paths[0])
    ranker.build_sector_rotation_board(legacy).write_parquet(paths[1])
    receipt.unlink()
    prior = [path.read_bytes() for path in paths]
    assert load(directory.parent)["source_path"] == "UNAVAILABLE"
    (status,) = client.get(GET).json()
    assert status["source_path"] == "UNAVAILABLE" and "symbol" not in status
    for mode in modes:
        capsys.readouterr()
        assert ranker.main([*args, *mode]) == 1
        rejection = json.loads(capsys.readouterr().out)
        assert rejection["parity_ok"] is rejection["written"] is None
        assert prior == [path.read_bytes() for path in paths]
        assert not (directory / ranker._RECEIPT).exists()


def test_full_pre_slice_publication(directory, monkeypatch):
    scan = _offline_scanner(directory, NOW)
    universe = {f"QUAL{i:02d}": "NASDAQ" for i in range(40)}
    universe["REJECT"] = "NASDAQ"
    universe["CROSSED"] = "NASDAQ"
    monkeypatch.setattr(scanner.ExtremeMoverScanner, "_load_nms_universe", lambda *a: universe)
    assert scan.data_client is not None
    original = scan.data_client.get_stock_snapshot
    # 977/e34124. A current quote must not freshen an old or undated trade.
    stamps = {
        "QUAL00": NOW - timedelta(seconds=MAX_ALLOWED_STALENESS_SEC + 1),
        "QUAL01": None,
        "QUAL02": NOW - timedelta(seconds=1),
        "QUAL03": NOW + timedelta(minutes=1),
    }

    # Keep upstream rejection distinct from a missing or future display price clock.
    invalid_sources = True

    def expanded(req):
        snaps = original(req)
        for sym in req.symbol_or_symbols:
            if sym in universe:
                snaps[sym] = SimpleNamespace(
                    latest_trade=SimpleNamespace(
                        price=110.0,
                        timestamp=NOW - timedelta(minutes=20)
                        if sym == "REJECT"
                        else NOW
                        if not invalid_sources and sym in ("QUAL01", "QUAL03")
                        else stamps.get(sym, NOW),
                    ),
                    latest_quote=SimpleNamespace(bid_price=110, ask_price=110, timestamp=NOW),
                    daily_bar=SimpleNamespace(
                        open=110, close=110, vwap=None if sym == "QUAL04" else 108, volume=2e6
                    ),
                    previous_daily_bar=SimpleNamespace(
                        timestamp="2026-12-07", close=100, volume=3e5
                    ),
                )
                if sym == "CROSSED":
                    snaps[sym].latest_trade.price = 120.0
                    snaps[sym].latest_quote.bid_price = 121.0
                if invalid_sources and sym == "QUAL05":
                    # Daily-bar price fallback with an unsupported observation time.
                    snaps[sym].latest_trade = None
                    snaps[sym].daily_bar.timestamp = "unsupported"
        return snaps

    monkeypatch.setattr(scan.data_client, "get_stock_snapshot", expanded)
    manifest = scan.scan(now_utc=NOW, output_path=directory / MOVERS)
    assert manifest["full_market_sweep_summary"]["qualifying_movers_count"] == 37
    rejected = {"QUAL01", "QUAL03", "QUAL05", "REJECT", "CROSSED"}
    assert set(pl.read_parquet(directory / RANKED)["symbol"]) == set(universe) - rejected
    assert manifest["full_market_sweep_summary"]["quote_exception_counts"] == {
        "UNDATED_TRADE": 1,
        "FUTURE_TRADE": 1,
        "ABSENT_TRADE": 1,
        "STALE_TRADE": 1,
        "CROSSED": 1,
    }

    # Exercise #424's downstream masking independently on an admitted 40-row capture.
    invalid_sources = False
    commit = ranker._commit

    def unavailable_price_times(*args, **kwargs):
        assert stamps["QUAL03"] is not None
        kwargs["price_times"].update(QUAL01=None, QUAL03=stamps["QUAL03"].isoformat(), QUAL05=None)
        return commit(*args, **kwargs)

    monkeypatch.setattr(ranker, "_commit", unavailable_price_times)
    scan = _offline_scanner(directory, NOW)
    monkeypatch.setattr(scan.data_client, "get_stock_snapshot", expanded)
    manifest = scan.scan(now_utc=NOW, output_path=directory / MOVERS)
    assert manifest["full_market_sweep_summary"]["qualifying_movers_count"] == 40
    assert manifest["full_market_sweep_summary"]["quote_exception_counts"]["STALE_TRADE"] == 1
    summary = manifest["full_market_sweep_summary"]
    first = summary["pure_signed_pct_movers"]["top_gainers"][0]
    assert first["symbol"] == "CROSSED" and first["quote_reject_reason"] == "CROSSED"
    assert first["order_eligible"] is False
    assert len(manifest["full_market_top_movers"]) == 25
    for filename in (MOVERS, scanner.DEFAULT_GRAND_MARKET_RANKING_FILENAME):
        assert b"price_observed_at_utc" not in (directory / filename).read_bytes()
    frame = pl.read_parquet(directory / RANKED)
    assert set(universe) - {"REJECT", "CROSSED"} <= set(frame["symbol"])
    assert not frame["order_eligible"].any()
    rows = TestClient(backend.app).get(GET, params={"limit": 0}).json()
    assert {r["symbol"] for r in rows} == set(frame["symbol"])
    assert all(r["feed_source"] == "alpaca_boats" and not r["order_eligible"] for r in rows)
    by_symbol = {r["symbol"]: r for r in rows}
    live = by_symbol["QUAL02"]
    assert live["source_path"] == "PARQUET_LIVE" and live["last_price"] == 110.0
    assert live["daily_chg_pct"] == 10.0
    assert live["vwap_dist_pct"] is None
    assert live["avwap_dist_pct"] is None
    assert live["spread_bps"] == 0
    assert live["intraday_from_open_pct"] is None
    assert live["stale_trade_count"] == 1
    assert live["observed_symbol_count"] == frame.height
    assert live["universe_scanned"] == summary["universe_scanned"] == len(universe)
    assert live["observed_snapshot_count"] == len(universe)
    assert live["price_age_seconds"] == 1 and live["parquet_age_seconds"] == 0
    assert by_symbol["QUAL00"]["price_age_seconds"] == MAX_ALLOWED_STALENESS_SEC + 1
    for sym in ("QUAL01", "QUAL03", "QUAL05"):
        assert by_symbol[sym]["source_path"] == "UNAVAILABLE"
        assert by_symbol[sym]["price_age_seconds"] is by_symbol[sym]["last_price"] is None
        assert by_symbol[sym]["daily_chg_pct"] is None
    assert by_symbol["QUAL05"]["price_observed_at_utc"] is None
    assert by_symbol["QUAL04"]["vwap_dist_pct"] is by_symbol["QUAL04"]["avwap_dist_pct"] is None
    assert "REJECT" not in by_symbol or by_symbol["REJECT"]["last_price"] is None
    for field in (
        "natr_pct",
        "sigma_breakout",
        "vol_buildup_ratio",
        "hidden_volume_ratio",
        "darkpool_trf_ratio",
        "wick_rejection_ratio",
        "mtf_aligned_intervals",
    ):
        assert live[field] is None, field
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


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("a_price", "z_price", "last"),
    [(1040.01, 1040.04, "ZZZZ"), (959.96, 959.99, "ZZZZ"), (1040.01, 1040.01, "AAAA")],
)
def test_signed_change_at_display_limit(directory, monkeypatch, a_price, z_price, last, reverse):
    # Mac 487/e22130, desk 977/e34123–26. Compare before presentation rounding.
    prices = {f"H{i:03d}": 1100.0 for i in range(249)}
    prices.update(AAAA=a_price, ZZZZ=z_price)
    symbols = list(prices)
    if reverse:
        symbols.reverse()
    scan = replace(_offline_scanner(directory, NOW), pin_symbols=())
    monkeypatch.setattr(scanner.ExtremeMoverScanner, "_discover_raw", lambda *a, **kw: {})
    monkeypatch.setattr(
        scanner.ExtremeMoverScanner,
        "_load_nms_universe",
        lambda *a: dict.fromkeys(symbols, "NASDAQ"),
    )

    def snapshots(req):
        return {
            sym: SimpleNamespace(
                latest_trade=SimpleNamespace(price=prices[sym], timestamp=NOW),
                latest_quote=SimpleNamespace(
                    bid_price=prices[sym] - 0.01, ask_price=prices[sym] + 0.01, timestamp=NOW
                ),
                daily_bar=SimpleNamespace(open=1000, close=prices[sym], volume=2e6),
                previous_daily_bar=SimpleNamespace(timestamp="2026-12-07", close=1000, volume=3e5),
            )
            for sym in req.symbol_or_symbols
            if sym in prices
        }

    monkeypatch.setattr(scan.data_client, "get_stock_snapshot", snapshots)
    doc = scan.scan(now_utc=NOW, output_path=directory / MOVERS)
    assert doc["full_market_sweep_summary"]["qualifying_movers_count"] == 251
    assert len(doc["full_market_top_movers"]) == 25
    shared = [directory / MOVERS, directory / scanner.DEFAULT_GRAND_MARKET_RANKING_FILENAME]
    before = [path.read_bytes() for path in shared]
    snap = ranker.load_live_all_market_5pillar_snapshot(directory.parent)
    assert snap["source_path"] == "PARQUET_LIVE" and snap["total_symbols_ranked"] == 251
    for symbol in ("AAAA", "ZZZZ"):
        assert snap["measurements"][symbol]["daily_chg_pct"] == pytest.approx(
            (prices[symbol] - 1000) / 10
        )
    pair = snap["ranked_df"].filter(pl.col("symbol").is_in(["AAAA", "ZZZZ"]))
    rounded = 4.0 if a_price > 1000 else -4.0
    assert pair["daily_chg_pct"].to_list() == [rounded, rounded]
    client = TestClient(backend.app)
    rows = client.get(GET).json()
    assert len(rows) == 250 and rows[-1]["capped_count"] == 1
    assert all(r["observed_symbol_count"] == r["universe_scanned"] == 251 for r in rows)
    assert all(r["order_eligible"] is False for r in rows)
    filtered = client.get(GET, params={"min_price": 1090, "limit": 3}).json()
    assert len(filtered) == 3 and filtered[0]["capped_count"] == 246
    assert filtered[0]["observed_symbol_count"] == filtered[0]["universe_scanned"] == 251
    assert rows[-1]["symbol"] == last
    assert rows[-1]["daily_chg_pct"] == rounded and not rows[-1]["order_eligible"]
    assert ranker.main(["--data-root", str(directory.parent), "--write-parquets"]) == 0
    assert client.get(GET).json() == rows
    assert [path.read_bytes() for path in shared] == before


def test_observed_zero_then_expiry(directory, monkeypatch, capsys):
    scan = replace(_offline_scanner(directory, NOW), pin_symbols=())
    monkeypatch.setattr(scanner.ExtremeMoverScanner, "_discover_raw", lambda *a, **kw: {})
    monkeypatch.setattr(
        scanner.ExtremeMoverScanner, "_load_nms_universe", lambda *a: {"FLAT": "NASDAQ"}
    )
    flat = SimpleNamespace(
        latest_trade=SimpleNamespace(price=0.5),
        daily_bar=SimpleNamespace(close=0.5, volume=100.0),
        previous_daily_bar=SimpleNamespace(timestamp="2026-12-07", close=0.5, volume=100.0),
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
    assert status["observed_symbol_count"] == 0
    assert status["universe_scanned"] == status["observed_snapshot_count"] == 1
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


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "one",
        "mixed",
        "rejected",
        "rejected_pair",
        "partial",
        "missing",
        "conflict",
        "wrong_set",
        "wrong_scan",
        "wrong_raw",
        "wrong_combined",
        "unverified",
        "halt",
        "resume",
    ],
)
def test_scanner_admission_receipt(directory, monkeypatch, capsys, case):
    from tests.test_master1150 import snapshot

    from tier0_sota.live.paper_farm import _paper_scanner_rows

    scan = _offline_scanner(directory, NOW)
    universe = ("CBRS", "SPY", "QQQ", "SOXX", "RSP", "VIXY")
    # The base fixture only provides bars for the first five names.
    assert scan.data_client is not None
    get_bars = scan.data_client.get_stock_bars

    def history(req):
        result = get_bars(req)
        if "VIXY" in req.symbol_or_symbols and result.data:
            result.data["VIXY"] = next(iter(result.data.values()))
        return result

    monkeypatch.setattr(scan.data_client, "get_stock_bars", history)
    monkeypatch.setattr(
        scanner.ExtremeMoverScanner,
        "_load_nms_universe",
        lambda *_: dict.fromkeys(universe, "NASDAQ"),
    )
    bad = {
        "valid": 0,
        "one": 1,
        "rejected": 6,
        "rejected_pair": 6,
        "partial": 6,
        "missing": 6,
        "conflict": 0,
        "unverified": 6,
        "halt": 0,
        "resume": 0,
    }.get(case, 3)
    if case in {"halt", "resume"}:
        for symbol in universe:
            halt = case == "halt" and symbol == "CBRS"
            scan.observe_trading_status(
                scanner.TradingStatus(
                    symbol,
                    {
                        "sc": "H" if halt else "T",
                        "sm": "event",
                        "rc": "T1" if halt else "",
                        "rm": "",
                        "z": "C",
                        "t": NOW - timedelta(seconds=1),
                    },
                ),
                received=NOW,
            )
    if case == "unverified":
        monkeypatch.setattr(ranker.rc, "capture_observer_clock_evidence", lambda: {})
    source = {s: snapshot(NOW, "L" if i < bad else "R", s) for i, s in enumerate(universe)}
    if case == "partial":
        source.pop("VIXY")
    if case == "missing":
        source.clear()
    if case in ("conflict", "rejected_pair"):
        other = snapshot(NOW, "L" if case == "rejected_pair" else "R", symbol="cbrs")
        assert other.latest_trade
        other.latest_trade.price = 152
        source["cbrs"] = other
    if case == "mixed":
        for key, field in (("CBRS", "latest_trade"), ("SPY", "latest_quote")):
            source[key] = snapshot(NOW, symbol=key)
            getattr(source[key], field).timestamp -= timedelta(seconds=61)
    monkeypatch.setattr(
        scan.data_client,
        "get_stock_snapshot",
        lambda req: {k: v for k, v in source.items() if k.upper() in req.symbol_or_symbols},
    )
    writer = ranker.write_all_market_5pillar_parquets
    seen = []
    refused = []

    def capture(*args, **kwargs):
        raw = kwargs["snapshots"]
        admitted = kwargs["admitted_symbols"]
        seen.append(admitted)
        assert set(raw) == {k.upper() for k in source}
        assert admitted == {s for s in raw if not raw[s]["quote_reject_reason"]}
        assert set(kwargs["previous_closes"]) >= set(raw)
        if case == "wrong_combined":
            kwargs["combined_symbols"] = (kwargs["combined_symbols"] - {"SOXX"}) | {"CBRS"}
        if case == "wrong_set":
            kwargs["admitted_symbols"] = (admitted - {"SOXX"}) | {"CBRS"}
        if case == "wrong_scan":
            raw["CBRS"]["scan_id"] = "foreign"
        if case == "wrong_raw":
            raw["OTHER"] = dict(raw.pop("CBRS"), symbol="OTHER")
        try:
            return writer(*args, **kwargs)
        except ValueError as exc:
            refused.append(str(exc))
            raise

    monkeypatch.setattr(ranker, "write_all_market_5pillar_parquets", capture)
    doc = scan.scan(now_utc=NOW, output_path=directory / MOVERS)
    summary = doc["full_market_sweep_summary"]
    admitted = set(universe[bad:]) - ({"CBRS"} if case in {"conflict", "halt"} else set())
    assert seen == ([] if case == "missing" else [admitted])
    assert summary["universe_scanned"] == 6
    assert (
        summary["qualifying_movers_count"]
        == doc["grand_market_ranking"]["summary"]["total_candidates"]
        == len(admitted)
    )
    assert set(_paper_scanner_rows(doc, {})) == admitted
    if case in ("conflict", "rejected_pair"):
        reasons = {"DUPLICATE_CONFLICT": 1}
        if case == "rejected_pair":
            reasons["CLOSED_QUOTE"] = 7
            assert summary["quote_rejected_count"] == 7
            assert len(summary["pure_signed_pct_movers"]["top_gainers"]) == 5
        assert summary["quote_exception_counts"] == reasons
        assert len(summary["duplicate_observations"]["CBRS"]) == 2
        assert all(r["symbol"] != "CBRS" for r in summary["pure_signed_pct_movers"]["top_gainers"])
    if case == "rejected":
        assert summary["quote_exception_counts"] == {"CLOSED_QUOTE": 6}
        assert len(summary["pure_signed_pct_movers"]["top_gainers"]) == 6
    ok = case not in {
        "missing",
        "partial",
        "wrong_set",
        "wrong_scan",
        "wrong_raw",
        "wrong_combined",
        "unverified",
    }
    if case == "partial":
        assert refused == ["Invalid source feed or counts"]
    elif not ok and case != "missing":
        assert refused == ["Incomplete or mixed scan"]
    else:
        assert not refused
    live = ranker.load_live_all_market_5pillar_snapshot(directory.parent)
    rows = TestClient(backend.app).get(GET, params={"limit": 0}).json()
    if ok:
        assert live["source_path"] == ("PARQUET_LIVE" if admitted else "PARQUET_LIVE_EMPTY")
        assert set(live["ranked_df"]["symbol"]) == admitted
        assert rows[0]["observed_snapshot_count"] == 6
        assert rows[0]["halted_count"] == {"halt": 1, "resume": 0}.get(case)
        for key in ("stale_quote_count", "stale_trade_count"):
            assert rows[0][key] == {"valid": 0, "mixed": 1, "halt": 0, "resume": 0}.get(case)
        assert {r["symbol"] for r in rows if "symbol" in r} == admitted
        for sym in admitted:
            assert live["price_observed_at_utc"][sym] == NOW.isoformat()
        receipt = json.loads((directory / ranker._RECEIPT).read_bytes())
        assert receipt["admitted_snapshots"] == len(admitted)
        assert receipt["membership_sha256"] == summary["membership_sha256"]
    else:
        assert live["source_path"] == rows[0]["source_path"] == "UNAVAILABLE"
        assert not any((directory / f).exists() for f in (RANKED, BOARD, ranker._RECEIPT))
    for extra in ([], ["--engine", "duckdb", "--verify-parity"]):
        capsys.readouterr()
        assert ranker.main(["--data-root", str(directory.parent), "--write-parquets", *extra]) == (
            0 if ok else 1
        )
        assert json.loads(capsys.readouterr().out)["parity_ok"] is (
            True if ok and admitted and extra else None
        )


def test_preserve_both_schema_generations(directory, monkeypatch, capsys):
    _scan(directory)
    ranked, board = (directory / RANKED, directory / BOARD)
    current = pl.read_parquet(ranked)
    prior = current.drop("as_of_utc", "scenario_cohort", "avwap_provenance", "tod_rvol_source")
    assert current.height == prior.height > 0
    original = ranked.read_bytes()
    movers = directory / MOVERS
    paired = movers.read_bytes()

    def evidence():
        return [
            (pl.read_parquet(p).shape, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in (ranked, board)
        ]

    for width in (51, 54, 55):
        if width == 51:
            prior.write_parquet(ranked)
        elif width == 54:
            current.drop("tod_rvol_source").write_parquet(ranked)
        else:
            ranked.write_bytes(original)
        before = evidence()
        assert before[0][0][1] == width
        for mode in ("absent", "stale", "mismatch"):
            movers.write_bytes(paired)
            with monkeypatch.context() as mp:
                if mode == "absent":
                    movers.unlink()
                if mode == "stale":
                    mp.setattr(
                        ranker.datetime,
                        "now",
                        classmethod(lambda cls, tz=None: NOW + timedelta(seconds=905)),
                    )
                if mode == "mismatch":
                    movers.write_bytes(paired + b" ")
                for extra in ([], ["--engine", "duckdb", "--verify-parity"]):
                    capsys.readouterr()
                    assert (
                        ranker.main(
                            ["--data-root", str(directory.parent), "--write-parquets", *extra]
                        )
                        == 1
                    )
                    assert json.loads(capsys.readouterr().out)["written"] is None
                    assert evidence() == before
    movers.write_bytes(paired)
    assert (
        ranker.load_live_all_market_5pillar_snapshot(directory.parent)["source_path"]
        == "PARQUET_LIVE"
    )
