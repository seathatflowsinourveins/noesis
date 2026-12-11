from __future__ import annotations

import asyncio
import configparser
import contextlib
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import types
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID

import polars as pl
import pytest
from nautilus_trader import model as nm
from nautilus_trader.adapters.sandbox import (
    SandboxExecutionClientConfig,
    SandboxExecutionClientFactory,
)
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import Environment
from nautilus_trader.live import InstrumentProvider, LiveNodeBuilder, NodeState

from tier0_sota import release_digest, sizing
from tier0_sota.live import node_data, node_pilot, scanner, stage_manifest
from tier0_sota.live.node_data import RecordedBarClient, RecordedFeed
from tier0_sota.live.node_pilot import (
    backtest_reference,
    build_sandbox_pilot_node,
    run_sandbox,
    write_session,
)
from tier0_sota.provenance import compute_canonical_sha256


def test_expected_trace_nonempty_and_equal() -> None:
    feed = RecordedFeed.load()
    expected = backtest_reference(feed)
    actual = asyncio.run(run_sandbox(feed))
    assert (
        expected
        == actual["fills"]
        == [
            {
                "side": "BUY",
                "quantity": "1",
                "order_type": "MARKET",
                "stop_price": None,
                "fill_price": "336.07",
            },
            {
                "side": "SELL",
                "quantity": "1",
                "order_type": "STOP_MARKET",
                "stop_price": "335.28",
                "fill_price": "335.28",
            },
        ]
    )


def test_only_simulated_exec_client() -> None:
    registrations = []
    add = LiveNodeBuilder.add_simulated_exec_client

    def register(builder, name, factory, config):
        registrations.append((name, type(factory), type(config)))
        return add(builder, name, factory, config)

    with (
        patch.object(LiveNodeBuilder, "add_simulated_exec_client", register),
        patch.object(
            LiveNodeBuilder,
            "add_exec_client",
            side_effect=AssertionError("external execution client"),
        ),
    ):
        node = build_sandbox_pilot_node(RecordedFeed.load())
        try:
            assert node.environment == Environment.SANDBOX
            assert registrations == [
                ("XNAS", SandboxExecutionClientFactory, SandboxExecutionClientConfig)
            ]
        finally:
            node.dispose()


def test_venue_settings_match() -> None:
    feed = RecordedFeed.load()
    args_seen = []
    add = BacktestEngine.add_venue

    def register(engine, venue, oms_type, account_type, starting_balances, **kwargs):
        args_seen.append((str(oms_type), str(account_type), kwargs.copy()))
        return add(engine, venue, oms_type, account_type, starting_balances, **kwargs)

    with patch.object(BacktestEngine, "add_venue", register):
        backtest_reference(feed)
    ((oms, account, kwargs),) = args_seen
    actual = asyncio.run(run_sandbox(feed))["client_settings"]
    assert actual["use_reduce_only"] is kwargs["use_reduce_only"] is False
    assert actual["support_contingent_orders"] is kwargs["support_contingent_orders"] is True
    assert actual["oms_type"] == oms == "NETTING"
    assert actual["account_type"] == account == "MARGIN"
    assert actual["fee_model"] == str(kwargs["fee_model"])
    assert "MakerTakerFeeModel" in actual["fee_model"]
    assert "maker: 0.0004, taker: 0.0004" in actual["fee_model"]


def test_deterministic_instrument_and_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    feed = RecordedFeed.load()
    ticks = []
    publish = RecordedBarClient._handle_data

    def record(client, bar):
        provider = client.instrument_provider
        assert isinstance(provider, InstrumentProvider) and provider.count == 1
        instrument = provider.find(feed.instrument.id)
        assert isinstance(instrument, nm.Equity) and instrument == feed.instrument
        ticks.append((client.feed_clock.timestamp_ns(), bar.ts_event))
        publish(client, bar)

    with patch.object(RecordedBarClient, "_handle_data", record):
        asyncio.run(run_sandbox(feed))
    assert ticks == [(t, t) for t in [1791207300000000000, 1791207360000000000]]
    monkeypatch.setattr(
        node_data, "RECORDED_BARS", node_data.RECORDED_BARS.replace(b"335.28", b"334.28")
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        RecordedFeed.load()


def test_terminates_and_disconnects() -> None:
    disconnected = []
    disconnect = RecordedBarClient._disconnect

    async def observe(client):
        await disconnect(client)
        disconnected.append(client)

    async def run():
        node = build_sandbox_pilot_node(RecordedFeed.load())
        handle = node.handle()
        original_tasks = asyncio.all_tasks()
        try:
            async with asyncio.timeout(10):
                await node.run_async()
            assert handle.state == NodeState.STOPPED
            assert asyncio.all_tasks() == original_tasks
        finally:
            node.dispose()

    threads = set(threading.enumerate())
    with patch.object(RecordedBarClient, "_disconnect", observe):
        asyncio.run(run())
    (client,) = disconnected
    assert client.is_connected is False
    assert set(threading.enumerate()) - threads == set()


def test_receipt_schema_v1_fields_present(tmp_path: Path) -> None:
    paths = [write_session(tmp_path) for _ in range(2)]
    assert set(paths) == set(tmp_path.iterdir())
    assert len(set(paths)) == 2
    for path in paths:
        receipt = json.loads(path.read_bytes())
        assert receipt["schema_version"] == "tier0.node-pilot-receipt.v1"
        assert receipt["sandbox_only"] is True and receipt["live_activation_evidence"] is False
        assert str(UUID(receipt["run_id"])) == path.stem
        assert receipt["trading_date"] == "2026-10-05"
        assert (
            receipt["feed_digest"]
            == "ecfeef4208f70e16bd476a073d526c4b705ef3d481553ea4e2189d9254ce09bc"
        )
        chronology = receipt["price_chronology"]
        stamps = [1791207300000000000, 1791207360000000000]
        assert chronology == {
            "timestamps_ns": stamps,
            "first_ts_ns": stamps[0],
            "last_ts_ns": stamps[-1],
            "timestamps_sha256": compute_canonical_sha256(stamps),
            "strictly_increasing": True,
        }
        assert receipt["client_settings_digest"] == compute_canonical_sha256(
            receipt["client_settings"]
        )
        assert receipt["expected_fills"] == receipt["actual_fills"]
        transitions = receipt["actual_protective_transitions"]
        assert [t["event"] for t in transitions] == [
            "OrderInitialized",
            "OrderSubmitted",
            "OrderAccepted",
            "OrderFilled",
        ]
        assert len({t["order_id"] for t in transitions}) == 1
        (interval,) = receipt["measured_position_intervals"]
        assert {t["position_id"] for t in transitions} == {interval["position_id"]}
        assert interval["quantity"] == "1"
        assert (
            interval["opened_ns"] <= interval["stop_accepted_ns"] == transitions[2]["ts_event_ns"]
        )
        assert (
            interval["stop_accepted_ns"] <= interval["closed_ns"] == transitions[-1]["ts_event_ns"]
        )
        assert interval["opened_ns"] < interval["closed_ns"]


def test_schedule_unit_pair_or_scheduler_committed() -> None:
    root = Path(__file__).resolve().parents[1]
    units = root / "docker/systemd"
    service_name = "tier0-node-pilot-sandbox.service"
    service = configparser.ConfigParser(strict=False, interpolation=None)
    service.read_string((units / service_name).read_text())
    timer = configparser.ConfigParser(interpolation=None)
    timer.read_string((units / "tier0-node-pilot-sandbox.timer").read_text())
    assert timer["Timer"]["Unit"] == service_name
    assert timer["Timer"]["OnCalendar"] == "Mon..Fri *-*-* 16:10:00 America/New_York"
    assert timer["Install"]["WantedBy"] == "timers.target"
    assert service["Service"]["Type"] == "oneshot"
    assert service["Service"]["PrivateNetwork"] == "yes"
    shell, flag, command = shlex.split(service["Service"]["ExecStart"])
    assert (shell, flag) == ("/bin/bash", "-c")
    path_export, run = command.split(" && ")
    assert path_export.startswith('export PATH="$HOME/.local/share/mise/shims:')
    assert shlex.split(run) == ["exec", "just", "node-pilot-session"]
    unit_text = (units / service_name).read_text().lower()
    assert not re.search(
        r"environmentfile|loadcredential|alpaca|ibkr|fnox|broker|supervisor|live", unit_text
    )
    just = shutil.which("just")
    assert just
    recipe = subprocess.run(
        [just, "--show", "node-pilot-session"], cwd=root, check=True, capture_output=True, text=True
    ).stdout
    assert "python -m tier0_sota.live.node_pilot" in recipe
    assert not re.search(r"fnox|alpaca|ibkr|runner|supervisor", recipe)


def test_prewall_bars_fail_closed_on_postwall_timestamp_and_cutoff(tmp_path: Path) -> None:
    """Any bar timestamp or cutoff beyond 2026-10-15 must fail closed with ValueError."""
    base_bars = node_pilot.build_deterministic_prewall_fixture_bars(("NVDA",))
    postwall_ts = int(datetime.fromisoformat("2026-10-16T09:30:00-04:00").timestamp()) * 10**9
    postwall_row = pl.DataFrame(
        [
            {
                "symbol": "NVDA",
                "t_ns": postwall_ts,
                "o": 140.0,
                "h": 141.0,
                "l": 139.5,
                "c": 140.5,
                "v": 50_000.0,
            }
        ]
    )
    poisoned = pl.concat([base_bars, postwall_row])
    with pytest.raises(ValueError, match="Post-wall bar timestamp refused"):
        node_pilot.enforce_prewall_bars(poisoned)

    boundary_ts = int(datetime.fromisoformat("2026-10-15T19:59:00-04:00").timestamp()) * 10**9
    boundary_row = pl.DataFrame(
        [
            {
                "symbol": "NVDA",
                "t_ns": boundary_ts,
                "o": 140.0,
                "h": 140.5,
                "l": 139.8,
                "c": 140.2,
                "v": 10_000.0,
            }
        ]
    )
    with pytest.raises(ValueError, match="Post-wall bar timestamp refused"):
        node_pilot.enforce_prewall_bars(boundary_row)

    with pytest.raises(ValueError, match="Post-wall cutoff refused"):
        node_pilot.enforce_prewall_bars(base_bars, prewall_cutoff_iso="2026-10-16")

    with pytest.raises(ValueError, match="Post-wall trading_date refused"):
        node_pilot.load_prewall_lake_bars(
            symbols=("NVDA",), lake_root=tmp_path, trading_date="2026-10-16"
        )


def test_prewall_lake_bar_replay_calls_production_scanner_and_sizer_deterministically(
    tmp_path: Path,
) -> None:
    """Lake-bar replay invokes production scanner + sizing.size_entry with session scale."""
    # 1. Verify parquet partition loading on a synthetic read-only pre-wall SIP partition.
    lake_root = tmp_path / "sip-lake"
    part_dir = lake_root / "2026-10-15"
    part_dir.mkdir(parents=True)
    d2_start_ns = int(datetime.fromisoformat("2026-10-15T00:00:00-04:00").timestamp()) * 10**9
    fixture_df = node_pilot.build_deterministic_prewall_fixture_bars(("NVDA", "AAPL")).filter(
        pl.col("t_ns") >= d2_start_ns
    )
    fixture_df.write_parquet(part_dir / "chunk-000.parquet")

    scanner_calls = 0
    sizer_calls = 0
    orig_scan = scanner.compute_first_hint_unusual_volume_movers
    orig_size = sizing.size_entry

    def spy_scan(*args: Any, **kwargs: Any) -> Any:
        nonlocal scanner_calls
        scanner_calls += 1
        return orig_scan(*args, **kwargs)

    def spy_size(*args: Any, **kwargs: Any) -> Any:
        nonlocal sizer_calls
        sizer_calls += 1
        return orig_size(*args, **kwargs)

    out1 = tmp_path / "run1" / "replay.json"
    out2 = tmp_path / "run2" / "replay.json"
    with (
        patch.object(scanner, "compute_first_hint_unusual_volume_movers", spy_scan),
        patch.object(sizing, "size_entry", spy_size),
    ):
        p1, r1 = node_pilot.write_prewall_replay_receipt(
            out1, symbols=("NVDA", "AAPL"), lake_root=lake_root, trading_date="2026-10-15"
        )
        p2, r2 = node_pilot.write_prewall_replay_receipt(
            out2, symbols=("NVDA", "AAPL"), lake_root=lake_root, trading_date="2026-10-15"
        )

    assert scanner_calls == 2
    assert sizer_calls >= 4  # at least 2 runs x 2 sessions (RTH & PRE_MARKET)
    assert r1["schema_version"] == node_pilot.SIM_E2E_REPLAY_SCHEMA_VERSION
    assert r1["prewall_cutoff_date"] == "2026-10-15"
    assert r1["sandbox_only"] is True
    assert r1["live_execution_enabled"] is False
    assert r1["provenance_tier"] == "REAL_PREWALL_SIP_LAKE"
    assert r1["lake_replay_certified"] is True
    assert r1["bar_provenance"]["source"] == "sip_parquet_lake"
    assert r1["bar_provenance"]["partition_path"] == "sip-lake/2026-10-15"
    assert r1["bar_provenance"]["requested_symbols"] == ["AAPL", "NVDA"]
    assert r1["bar_provenance"]["covered_symbols"] == ["AAPL", "NVDA"]
    assert r1["bar_provenance"]["missing_symbols"] == []
    assert r1["bar_provenance"]["zero_postwall_data"] is True

    # Missing lake falls back as DETERMINISTIC_CI_FIXTURE (not lake_replay_certified),
    # and require_real_lake=True fails closed instead of substituting fixture bars.
    _, fb_meta = node_pilot.load_prewall_lake_bars(
        symbols=("NVDA", "AAPL"), lake_root=tmp_path / "absent-lake"
    )
    assert fb_meta["provenance_tier"] == "DETERMINISTIC_CI_FIXTURE"
    assert fb_meta["lake_replay_certified"] is False
    with pytest.raises(FileNotFoundError, match="Real pre-wall SIP parquet lake required"):
        node_pilot.load_prewall_lake_bars(
            symbols=("NVDA", "AAPL"),
            lake_root=tmp_path / "absent-lake",
            require_real_lake=True,
        )
    assert r1["scanner_candidates_count"] >= 1
    assert r1["session_scale_verified"] is True
    assert r1["scan_release_digest_match"] is True
    lead = r1["sized_candidates"][0]
    assert lead["sessions"]["RTH"]["shadow_qty"] > 1
    assert lead["sessions"]["RTH"]["stage_capped_qty"] == 1
    assert lead["sessions"]["PRE_MARKET"]["session_scale"] == pytest.approx(0.6)
    assert lead["sessions"]["PRE_MARKET"]["qty"] < lead["sessions"]["RTH"]["qty"]
    assert lead["sessions"]["RTH"]["replay_matches"] is True

    # Byte-for-byte determinism and sibling .sha256 check.
    assert r1["replay_sha256"] == r2["replay_sha256"]
    assert r1["file_sha256"] == r2["file_sha256"]
    assert p1.read_bytes() == p2.read_bytes()
    actual_sha = hashlib.sha256(p1.read_bytes()).hexdigest()
    assert actual_sha == r1["file_sha256"]
    sha_sidecar = p1.with_name(f"{p1.name}.sha256").read_text(encoding="utf-8").strip()
    assert sha_sidecar == f"{actual_sha}  {p1.name}"


def test_wave7_p2_1_requested_lake_date_refuses_wrong_day_bars(tmp_path: Path) -> None:
    """Wave-7 P2-1: Partition bars whose ET dates disagree with directory date fail closed."""
    lake = tmp_path / "lake"
    wrong_day = "2026-01-05"
    partition = lake / wrong_day
    partition.mkdir(parents=True)
    node_pilot.build_deterministic_prewall_fixture_bars(("NVDA", "AAPL")).write_parquet(
        partition / "part.parquet"
    )
    with pytest.raises(ValueError, match="SIP partition date mismatch"):
        node_pilot.load_prewall_lake_bars(
            symbols=("NVDA", "AAPL"),
            lake_root=lake,
            trading_date=wrong_day,
            require_real_lake=True,
        )


def test_r4_p1_6_replay_uses_causal_bar_close_clock() -> None:
    """R4 P1 #6: Offline replay decision clocks use bar CLOSE (t_ns + 60s), never bar OPEN."""
    from tier0_sota import discovery as disc

    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    raw_max = bars["t_ns"].max()
    assert isinstance(raw_max, int)
    last_open_ns = raw_max
    expected_close_ns = last_open_ns + disc.BAR_DURATION_NS
    replay = node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")
    cand = replay["sized_candidates"][0]
    assert cand["last_bar_open_ns"] == last_open_ns
    assert cand["as_of_ns"] == expected_close_ns
    assert cand["as_of_ns"] - cand["last_bar_open_ns"] == 60_000_000_000
    assert replay["playback_lookup_provenance"]["as_of_ns"] == expected_close_ns


def test_r4_p1_7_future_playback_profile_in_data_root_cannot_leak_into_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4 P1 #7: Future playback profile in TIER0_DATA_ROOT or manifest never alters replay."""
    import json

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    r1 = node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")

    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    future_manifest = manifests / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME
    future_manifest.write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-10-15T23:50:00Z",
                "symbols": {
                    "AMD": {
                        "symbol": "AMD",
                        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                        "mtf_edge_bonus": 4.0,
                        "ignition_win_rate": 0.85,
                        "profit_factor": 3.2,
                        "sample_size": 40,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    r2 = node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")
    assert r1["sized_candidates"][0]["scanner_score"] == r2["sized_candidates"][0]["scanner_score"]
    assert r1["replay_sha256"] == r2["replay_sha256"]
    assert r2["playback_lookup_provenance"]["mode"] == "POINT_IN_TIME_EMPTY"

    # Passing the future manifest explicitly still excludes future entries past decision clock.
    r3 = node_pilot.replay_production_scan_and_sizer(
        bars, stage="E2E", playback_manifest_path=future_manifest
    )
    assert r3["sized_candidates"][0]["scanner_score"] == r1["sized_candidates"][0]["scanner_score"]
    assert r3["playback_lookup_provenance"]["future_profiles_excluded_count"] == 1
    assert r3["playback_lookup_provenance"]["symbols_loaded"] == []


def test_r4_p1_8_illiquid_bars_fail_closed_without_fabricated_10m_floor() -> None:
    """R4 P1 #8: Illiquid bars supply actual measured dollar turnover, not fabricated $10M."""
    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    illiquid = bars.with_columns((pl.col("v") / 10_000.0).alias("v"))
    rows = node_pilot._derive_scanner_rows_from_prewall_bars(illiquid)
    assert len(rows) == 1
    assert rows[0]["dollar_vol"] < 500_000.0
    with pytest.raises(RuntimeError, match="zero first-hint candidates"):
        node_pilot.replay_production_scan_and_sizer(illiquid, stage="E2E")


def test_r5_f4_and_f8_scanner_pit_checks_and_native_per_symbol_profiles_manifest(
    tmp_path: Path,
) -> None:
    """R5 F4 & F8: Scanner PIT rejects future/undated profiles & loads native schema."""
    import json

    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    baseline = node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")
    base_score = baseline["sized_candidates"][0]["scanner_score"]

    # F4: All four future/undated playback_by_symbol payloads must be excluded.
    bad_profiles: list[dict[str, Any]] = [
        {
            "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
            "mtf_edge_bonus": 4.0,
            "ignition_win_rate": 0.85,
            "profit_factor": 3.2,
            "sample_size": 40,
            "max_observed_bar_close_utc": "2026-10-15T14:55:00Z",
            "manifest_generated_at_utc": "2026-10-15T23:50:00Z",
        },
        {
            "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
            "mtf_edge_bonus": 4.0,
            "ignition_win_rate": 0.85,
            "profit_factor": 3.2,
            "sample_size": 40,
            "max_observed_bar_close_utc": "2026-10-15T14:55:00Z",
            "playback_generated_at_utc": "2026-10-15T23:50:00Z",
        },
        {
            "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
            "mtf_edge_bonus": 4.0,
            "ignition_win_rate": 0.85,
            "profit_factor": 3.2,
            "sample_size": 40,
            "last_included_close_utc": "2026-10-15T23:50:00Z",
        },
        {
            "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
            "mtf_edge_bonus": 4.0,
            "ignition_win_rate": 0.85,
            "profit_factor": 3.2,
            "sample_size": 40,
        },
    ]
    for prof in bad_profiles:
        rep = node_pilot.replay_production_scan_and_sizer(
            bars, stage="E2E", playback_by_symbol={"AMD": prof}
        )
        assert rep["sized_candidates"][0]["scanner_score"] == base_score
        assert rep["playback_lookup_provenance"]["symbols_loaded"] == []
        assert rep["playback_lookup_provenance"]["future_profiles_excluded_count"] == 1

    # F8: Valid pre-decision native `per_symbol_profiles` manifest loads via scanner loader.
    native_manifest = tmp_path / "custom_native_playback.json"
    native_manifest.write_text(
        json.dumps(
            {
                "prewall_cutoff_iso": "2026-10-01",
                "fit_cutoff_iso": "2026-10-01",
                "strict_causal_pit": True,
                "zero_postwall_data": True,
                "generated_at_utc": "2026-10-15T14:56:00Z",
                "max_observed_bar_close_utc": "2026-10-01T14:55:00Z",
                "per_symbol_profiles": {
                    "AMD": {
                        "symbol": "AMD",
                        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                        "mtf_edge_bonus": 4.0,
                        "ignition_1r_hit_rate": 0.85,
                        "reconcile_reversal_hit_rate": 0.80,
                        "n_ignition_events": 25,
                        "n_reconcile_events": 15,
                        "max_observed_bar_close_utc": "2026-10-01T14:55:00Z",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    loaded_rep = node_pilot.replay_production_scan_and_sizer(
        bars, stage="E2E", playback_manifest_path=native_manifest
    )
    assert loaded_rep["playback_lookup_provenance"]["symbols_loaded"] == ["AMD"]
    assert loaded_rep["playback_lookup_provenance"]["future_profiles_excluded_count"] == 0
    assert loaded_rep["sized_candidates"][0]["scanner_score"] >= base_score


def test_r6_codex_r3_finding_5_native_playback_rejects_future_header_and_row_timestamps(
    tmp_path: Path,
) -> None:
    """R6 (Codex R3 #5): Native per_symbol_profiles rejects future header & row timestamps."""
    import json

    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    baseline = node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")
    base_score = baseline["sized_candidates"][0]["scanner_score"]

    base_manifest: dict[str, Any] = {
        "prewall_cutoff_iso": "2026-10-01",
        "fit_cutoff_iso": "2026-10-01",
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "generated_at_utc": "2026-10-15T14:52:00Z",
        "max_observed_bar_close_utc": "2026-10-01T14:52:00Z",
        "per_symbol_profiles": {
            "AMD": {
                "symbol": "AMD",
                "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                "mtf_edge_bonus": 4.0,
                "ignition_1r_hit_rate": 0.85,
                "reconcile_reversal_hit_rate": 0.80,
                "n_ignition_events": 25,
                "n_reconcile_events": 15,
                "max_observed_bar_close_utc": "2026-10-01T14:52:00Z",
            }
        },
    }

    # (a) Future header timestamp fields ignored by scanner's loader must reject the manifest.
    for hdr_key in (
        "playback_generated_at_utc",
        "manifest_generated_at_utc",
        "published_at_utc",
        "end_utc",
    ):
        doc = json.loads(json.dumps(base_manifest))
        doc[hdr_key] = "2026-10-15T23:50:00Z"
        p = tmp_path / f"future_hdr_{hdr_key}.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        rep = node_pilot.replay_production_scan_and_sizer(
            bars, stage="E2E", playback_manifest_path=p
        )
        assert rep["sized_candidates"][0]["scanner_score"] == base_score
        assert rep["playback_lookup_provenance"]["symbols_loaded"] == []
        assert rep["playback_lookup_provenance"]["future_profiles_excluded_count"] == 1

    # (b) Future raw row timestamp fields ignored by scanner's loader must exclude the symbol.
    for row_key in ("published_at_utc", "end_utc"):
        doc = json.loads(json.dumps(base_manifest))
        doc["per_symbol_profiles"]["AMD"][row_key] = "2026-10-15T23:50:00Z"
        p = tmp_path / f"future_row_{row_key}.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        rep = node_pilot.replay_production_scan_and_sizer(
            bars, stage="E2E", playback_manifest_path=p
        )
        assert rep["sized_candidates"][0]["scanner_score"] == base_score
        assert rep["playback_lookup_provenance"]["symbols_loaded"] == []
        assert rep["playback_lookup_provenance"]["future_profiles_excluded_count"] == 1


def test_r7_codex_r4_f2_nanosecond_future_timestamp_rejected_at_decision_boundary(
    tmp_path: Path,
) -> None:
    """R7 (Codex R4 F2): 1ns past decision boundary (15:00:00.000000001Z) is excluded."""
    import json

    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    baseline = node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")
    base_score = baseline["sized_candidates"][0]["scanner_score"]
    as_of_iso = baseline["playback_lookup_provenance"]["as_of_utc"]
    as_of_base = as_of_iso.replace("+00:00", "")
    future_1ns = f"{as_of_base}.000000001Z"
    exact_0ns = f"{as_of_base}.000000000Z"

    def _manifest_doc(pub_ts: str) -> dict[str, Any]:
        return {
            "prewall_cutoff_iso": "2026-10-01",
            "fit_cutoff_iso": "2026-10-01",
            "strict_causal_pit": True,
            "zero_postwall_data": True,
            "generated_at_utc": "2026-10-15T14:52:00Z",
            "max_observed_bar_close_utc": "2026-10-01T14:52:00Z",
            "per_symbol_profiles": {
                "AMD": {
                    "symbol": "AMD",
                    "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                    "mtf_edge_bonus": 4.0,
                    "ignition_1r_hit_rate": 0.85,
                    "reconcile_reversal_hit_rate": 0.80,
                    "n_ignition_events": 25,
                    "n_reconcile_events": 15,
                    "max_observed_bar_close_utc": "2026-10-01T14:52:00Z",
                    "published_at_utc": pub_ts,
                }
            },
        }

    p_future = tmp_path / "future_1ns.json"
    p_future.write_text(json.dumps(_manifest_doc(future_1ns)), encoding="utf-8")
    rep_fut = node_pilot.replay_production_scan_and_sizer(
        bars, stage="E2E", playback_manifest_path=p_future
    )
    assert rep_fut["sized_candidates"][0]["scanner_score"] == base_score
    assert rep_fut["playback_lookup_provenance"]["symbols_loaded"] == []
    assert rep_fut["playback_lookup_provenance"]["future_profiles_excluded_count"] == 1

    p_exact = tmp_path / "exact_0ns.json"
    p_exact.write_text(json.dumps(_manifest_doc(exact_0ns)), encoding="utf-8")
    rep_ok = node_pilot.replay_production_scan_and_sizer(
        bars, stage="E2E", playback_manifest_path=p_exact
    )
    assert rep_ok["playback_lookup_provenance"]["symbols_loaded"] == ["AMD"]
    assert rep_ok["playback_lookup_provenance"]["future_profiles_excluded_count"] == 0
    assert rep_ok["sized_candidates"][0]["scanner_score"] > base_score


def test_r7_codex_r4_f3_manifest_toctou_swap_cannot_bypass_validated_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R7 (Codex R4 F3): Atomic swap after validation cannot leak future manifest into scanner."""
    import json

    from tier0_sota.live import scanner as prod_scanner

    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    baseline = node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")
    base_score = baseline["sized_candidates"][0]["scanner_score"]

    causal_zero_bonus = {
        "prewall_cutoff_iso": "2026-10-01",
        "fit_cutoff_iso": "2026-10-01",
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "generated_at_utc": "2026-10-15T14:52:00Z",
        "max_observed_bar_close_utc": "2026-10-01T14:52:00Z",
        "per_symbol_profiles": {
            "AMD": {
                "symbol": "AMD",
                "historical_edge_tier": "NEUTRAL_EDGE",
                "mtf_edge_bonus": 0.0,
                "ignition_1r_hit_rate": 0.50,
                "reconcile_reversal_hit_rate": 0.50,
                "n_ignition_events": 10,
                "n_reconcile_events": 10,
                "max_observed_bar_close_utc": "2026-10-01T14:52:00Z",
            }
        },
    }
    future_positive = {
        "prewall_cutoff_iso": "2026-10-01",
        "fit_cutoff_iso": "2026-10-01",
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "generated_at_utc": "2026-10-15T14:52:00Z",
        "manifest_generated_at_utc": "2026-10-15T23:50:00Z",
        "max_observed_bar_close_utc": "2026-10-01T14:52:00Z",
        "per_symbol_profiles": {
            "AMD": {
                "symbol": "AMD",
                "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                "mtf_edge_bonus": 4.0,
                "ignition_1r_hit_rate": 0.85,
                "reconcile_reversal_hit_rate": 0.80,
                "n_ignition_events": 25,
                "n_reconcile_events": 15,
                "max_observed_bar_close_utc": "2026-10-01T14:52:00Z",
            }
        },
    }

    manifest_path = tmp_path / "custom_toctou.json"
    manifest_path.write_text(json.dumps(causal_zero_bonus), encoding="utf-8")

    real_loader = prod_scanner._load_persymbol_mtf_playback_lookup

    def _swap_before_load(manifest_dir: Path | None = None, *, as_of_utc: Any = None) -> Any:
        swap_tmp = tmp_path / "swap.tmp"
        swap_tmp.write_text(json.dumps(future_positive), encoding="utf-8")
        swap_tmp.replace(manifest_path)
        return real_loader(manifest_dir, as_of_utc=as_of_utc)

    monkeypatch.setattr(prod_scanner, "_load_persymbol_mtf_playback_lookup", _swap_before_load)
    rep = node_pilot.replay_production_scan_and_sizer(
        bars, stage="E2E", playback_manifest_path=manifest_path
    )
    assert rep["sized_candidates"][0]["scanner_score"] == base_score


# --------------------------------------------------------------------------------------------
# R8 (Codex R5 finding 2): no playback timestamp form may lose precision or be reinterpreted.
# Each form is either parsed at exact integer-nanosecond precision or rejected fail-closed.
# --------------------------------------------------------------------------------------------
_R8_BOUNDARY = "2026-10-15T15:00:00"  # decision ceiling of the deterministic AMD fixture


def _r8_native_manifest_doc(pub_ts: Any, *, key: str = "published_at_utc") -> dict[str, Any]:
    return {
        "prewall_cutoff_iso": "2026-10-01",
        "fit_cutoff_iso": "2026-10-01",
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "generated_at_utc": "2026-10-15T14:52:00Z",
        "max_observed_bar_close_utc": "2026-10-01T14:52:00Z",
        "per_symbol_profiles": {
            "AMD": {
                "symbol": "AMD",
                "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                "mtf_edge_bonus": 4.0,
                "ignition_1r_hit_rate": 0.85,
                "reconcile_reversal_hit_rate": 0.80,
                "n_ignition_events": 25,
                "n_reconcile_events": 15,
                "max_observed_bar_close_utc": "2026-10-01T14:52:00Z",
                key: pub_ts,
            }
        },
    }


# (id, published_at_utc, outcome). "loaded": exactly at/before the ceiling -> profile scores.
# "future": parsed exactly and strictly after the ceiling -> excluded once. "rejected": a form
# the exact parser does not accept -> excluded once fail-closed with a diagnostic.
_R8_TS_FORMS: tuple[tuple[str, str, str], ...] = (
    # Controls the R5 reviewer pinned (both pass at 76df4e0d).
    ("dot_plus_1ns", f"{_R8_BOUNDARY}.000000001Z", "future"),
    ("exact_boundary", f"{_R8_BOUNDARY}Z", "loaded"),
    # Finding 2: comma decimal separator one nanosecond past the boundary.
    ("comma_plus_1ns", f"{_R8_BOUNDARY},000000001Z", "future"),
    # Comma fraction one nanosecond BEFORE the boundary is exactly right, hence loaded.
    ("comma_just_before", "2026-10-15T14:59:59,999999999Z", "loaded"),
    ("dot_just_before", "2026-10-15T14:59:59.999999999Z", "loaded"),
    # More than nine fractional digits: zero sub-nanosecond tail is exact, anything else is
    # beyond integer-nanosecond precision and is rejected (never truncated).
    ("dot_10_digits_zero_tail_boundary", f"{_R8_BOUNDARY}.0000000000Z", "loaded"),
    ("dot_10_digits_zero_tail_plus_1ns", f"{_R8_BOUNDARY}.0000000010Z", "future"),
    ("dot_10_digits_sub_ns", f"{_R8_BOUNDARY}.0000000001Z", "rejected"),
    ("comma_10_digits_sub_ns", f"{_R8_BOUNDARY},0000000001Z", "rejected"),
    ("comma_10_digits_zero_tail_plus_1ns", f"{_R8_BOUNDARY},0000000010Z", "future"),
    ("dot_12_digits_before_boundary", "2026-10-15T14:59:59.999999999999Z", "rejected"),
    # Explicit +00:00 offset carrying a fraction.
    ("offset_dot_plus_1ns", f"{_R8_BOUNDARY}.000000001+00:00", "future"),
    ("offset_comma_plus_1ns", f"{_R8_BOUNDARY},000000001+00:00", "future"),
    ("offset_comma_boundary", f"{_R8_BOUNDARY},000000000+00:00", "loaded"),
    ("offset_no_colon_comma_plus_1ns", f"{_R8_BOUNDARY},000000001+0000", "future"),
    # Non-UTC offset with a comma fraction (11:00 -04:00 == 15:00Z).
    ("edt_comma_plus_1ns", "2026-10-15T11:00:00,000000001-04:00", "future"),
    ("edt_comma_boundary", "2026-10-15T11:00:00,000000000-04:00", "loaded"),
    # Lowercase zulu designator.
    ("lower_z_dot_plus_1ns", f"{_R8_BOUNDARY}.000000001z", "future"),
    ("lower_z_comma_plus_1ns", f"{_R8_BOUNDARY},000000001z", "future"),
    ("lower_z_boundary", f"{_R8_BOUNDARY}z", "loaded"),
    # Microsecond-only comma fraction past the boundary (survives a microsecond truncation).
    ("comma_plus_1us", f"{_R8_BOUNDARY},000001Z", "future"),
    # Minute precision carries no fraction to lose, so it is exactly right on both sides.
    ("no_seconds_boundary", "2026-10-15T15:00Z", "loaded"),
    ("no_seconds_plus_1min", "2026-10-15T15:01Z", "future"),
    # Forms outside the exact grammar are rejected, never routed through a lossy fallback.
    ("no_seconds_with_fraction", "2026-10-15T15:00,5Z", "rejected"),
    ("basic_format", "20261015T150000Z", "rejected"),
    ("basic_format_comma_plus_1ns", "20261015T150000,000000001Z", "rejected"),
    ("hour_only_offset_comma", f"{_R8_BOUNDARY},000000001+00", "rejected"),
    ("naive_no_timezone", f"{_R8_BOUNDARY}", "rejected"),
    ("double_separator", f"{_R8_BOUNDARY}.,000000001Z", "rejected"),
    ("fraction_without_digits", f"{_R8_BOUNDARY},Z", "rejected"),
)


@pytest.mark.parametrize(
    ("pub_ts", "outcome"),
    [pytest.param(ts, outcome, id=case_id) for case_id, ts, outcome in _R8_TS_FORMS],
)
def test_r8_codex_r5_f2_timestamp_forms_are_exact_or_rejected_never_truncated(
    tmp_path: Path,
    pub_ts: str,
    outcome: str,
) -> None:
    """R8 (Codex R5 F2): each timestamp form is exactly right or rejected, never truncated."""
    import json

    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    baseline = node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")
    base_score = baseline["sized_candidates"][0]["scanner_score"]
    # The table's boundary constant is the fixture's own decision ceiling, not an assumption.
    assert baseline["playback_lookup_provenance"]["as_of_utc"] == f"{_R8_BOUNDARY}+00:00"

    manifest_path = tmp_path / "native.json"
    manifest_path.write_text(json.dumps(_r8_native_manifest_doc(pub_ts)), encoding="utf-8")
    rep = node_pilot.replay_production_scan_and_sizer(
        bars, stage="E2E", playback_manifest_path=manifest_path
    )
    prov = rep["playback_lookup_provenance"]
    score = rep["sized_candidates"][0]["scanner_score"]
    if outcome == "loaded":
        assert prov["symbols_loaded"] == ["AMD"]
        assert prov["future_profiles_excluded_count"] == 0
        assert score > base_score
    else:
        assert prov["symbols_loaded"] == []
        assert prov["future_profiles_excluded_count"] == 1
        assert score == base_score

    # The explicit ``playback_by_symbol`` path goes through the same exact gate.
    explicit = dict(_r8_native_manifest_doc(pub_ts)["per_symbol_profiles"]["AMD"])
    rep_x = node_pilot.replay_production_scan_and_sizer(
        bars, stage="E2E", playback_by_symbol={"AMD": explicit}
    )
    prov_x = rep_x["playback_lookup_provenance"]
    if outcome == "loaded":
        assert prov_x["symbols_loaded"] == ["AMD"]
        assert prov_x["future_profiles_excluded_count"] == 0
    else:
        assert prov_x["symbols_loaded"] == []
        assert prov_x["future_profiles_excluded_count"] == 1
        assert rep_x["sized_candidates"][0]["scanner_score"] == base_score


def test_r8_codex_r5_f2_exact_parser_and_rejection_diagnostics(tmp_path: Path) -> None:
    """R8 (Codex R5 F2): the parser is integer-exact and rejected forms leave a diagnostic."""
    import json

    parse = node_pilot._parse_iso_utc_ns
    boundary_ns = 1792076400 * 1_000_000_000
    assert parse(f"{_R8_BOUNDARY}Z") == boundary_ns
    for exact_form, delta in (
        (f"{_R8_BOUNDARY},000000001Z", 1),
        (f"{_R8_BOUNDARY}.000000001Z", 1),
        (f"{_R8_BOUNDARY},000000001+00:00", 1),
        (f"{_R8_BOUNDARY},000000001z", 1),
        ("2026-10-15T11:00:00,000000001-04:00", 1),
        ("2026-10-15T14:59:59,999999999Z", -1),
        (f"{_R8_BOUNDARY},5Z", 500_000_000),
        (f"{_R8_BOUNDARY},0000000010Z", 1),
        (f" {_R8_BOUNDARY},000000001Z ", 1),
        ("2026-10-15T15:00Z", 0),
        ("2026-10-15 15:00:00+0000", 0),
    ):
        assert parse(exact_form) == boundary_ns + delta, exact_form
    for rejected_form in (
        f"{_R8_BOUNDARY},0000000001Z",
        f"{_R8_BOUNDARY}.0000000001Z",
        "2026-10-15T15:00,5Z",
        "20261015T150000Z",
        "20261015T150000,000000001Z",
        f"{_R8_BOUNDARY},000000001+00",
        f"{_R8_BOUNDARY}",
        f"{_R8_BOUNDARY},Z",
        f"{_R8_BOUNDARY}.,1Z",
        "2026-10-15T15:00:60Z",
        "",
        None,
        1792076400,
        1792076400.0,
        datetime.fromisoformat("2026-10-15T15:00:00+00:00"),
    ):
        assert parse(rejected_form) is None, rejected_form

    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    # A rejected row timestamp names the offending field; an exact future one does not.
    for pub_ts, expected_fields in (
        (f"{_R8_BOUNDARY},0000000001Z", ["AMD.published_at_utc"]),
        ("20261015T150000Z", ["AMD.published_at_utc"]),
        (1792076400, ["AMD.published_at_utc"]),
        (f"{_R8_BOUNDARY},000000001Z", []),
        (f"{_R8_BOUNDARY}Z", []),
    ):
        p = tmp_path / f"diag_{abs(hash(str(pub_ts)))}.json"
        p.write_text(json.dumps(_r8_native_manifest_doc(pub_ts)), encoding="utf-8")
        prov = node_pilot.replay_production_scan_and_sizer(
            bars, stage="E2E", playback_manifest_path=p
        )["playback_lookup_provenance"]
        assert prov["unparseable_timestamp_fields"] == expected_fields, pub_ts

    # A rejected MANIFEST-level timestamp excludes every profile and names the header field.
    doc = _r8_native_manifest_doc(f"{_R8_BOUNDARY}Z")
    doc["generated_at_utc"] = "2026-10-15T14:52:00,0000000001Z"
    p_hdr = tmp_path / "diag_header.json"
    p_hdr.write_text(json.dumps(doc), encoding="utf-8")
    prov_hdr = node_pilot.replay_production_scan_and_sizer(
        bars, stage="E2E", playback_manifest_path=p_hdr
    )["playback_lookup_provenance"]
    assert prov_hdr["symbols_loaded"] == []
    assert prov_hdr["future_profiles_excluded_count"] == 1
    assert prov_hdr["unparseable_timestamp_fields"] == ["<manifest>.generated_at_utc"]


@pytest.mark.parametrize(
    "ts_key",
    [
        "generated_at_utc",
        "as_of_utc",
        "manifest_generated_at_utc",
        "playback_generated_at_utc",
        "published_at_utc",
        "end_utc",
        "max_observed_bar_close_utc",
        "max_bar_close_utc",
        "last_included_close_utc",
    ],
)
def test_r8_codex_r5_f2_comma_fraction_future_rejected_on_every_timestamp_key(
    tmp_path: Path,
    ts_key: str,
) -> None:
    """R8 (Codex R5 F2 class): the comma +1ns future stamp is excluded on every PIT key."""
    import json

    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    baseline = node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")
    base_score = baseline["sized_candidates"][0]["scanner_score"]
    assert baseline["playback_lookup_provenance"]["as_of_utc"] == f"{_R8_BOUNDARY}+00:00"
    future = f"{_R8_BOUNDARY},000000001Z"
    # Row-level key.
    p_row = tmp_path / "row.json"
    p_row.write_text(json.dumps(_r8_native_manifest_doc(future, key=ts_key)), encoding="utf-8")
    rep_row = node_pilot.replay_production_scan_and_sizer(
        bars, stage="E2E", playback_manifest_path=p_row
    )
    assert rep_row["playback_lookup_provenance"]["symbols_loaded"] == []
    assert rep_row["sized_candidates"][0]["scanner_score"] == base_score
    # Manifest header key.
    doc = _r8_native_manifest_doc(f"{_R8_BOUNDARY}Z")
    doc[ts_key] = future
    p_hdr = tmp_path / "hdr.json"
    p_hdr.write_text(json.dumps(doc), encoding="utf-8")
    rep_hdr = node_pilot.replay_production_scan_and_sizer(
        bars, stage="E2E", playback_manifest_path=p_hdr
    )
    assert rep_hdr["playback_lookup_provenance"]["symbols_loaded"] == []
    assert rep_hdr["sized_candidates"][0]["scanner_score"] == base_score
    # Legacy flat ``symbols`` map + explicit mapping.
    flat = {
        "generated_at_utc": "2026-10-15T14:52:00Z",
        "max_observed_bar_close_utc": "2026-10-15T14:52:00Z",
        "symbols": {
            "AMD": dict(_r8_native_manifest_doc(future, key=ts_key)["per_symbol_profiles"]["AMD"])
        },
    }
    p_flat = tmp_path / "flat.json"
    p_flat.write_text(json.dumps(flat), encoding="utf-8")
    rep_flat = node_pilot.replay_production_scan_and_sizer(
        bars, stage="E2E", playback_manifest_path=p_flat
    )
    assert rep_flat["playback_lookup_provenance"]["symbols_loaded"] == []
    assert rep_flat["sized_candidates"][0]["scanner_score"] == base_score


def test_r8_codex_r5_f1_replay_refuses_bar_source_contradicting_replayed_bars() -> None:
    """R8 (Codex R5 F1 class): observed endpoints come from the bars, not caller metadata."""
    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    _, source_meta = node_pilot.load_prewall_lake_bars(symbols=("AMD",), fixture_bars=bars)
    # CONTROL: metadata describing the very same bars replays cleanly.
    ok = node_pilot.replay_production_scan_and_sizer(bars, stage="E2E", bar_source=source_meta)
    assert ok["bar_provenance"]["last_bar_open_ns"] == source_meta["last_bar_open_ns"]

    late_ns = int(datetime.fromisoformat("2026-10-15T23:49:00+00:00").timestamp()) * 1_000_000_000
    for key, bad_value in (
        ("last_bar_open_ns", late_ns),
        ("last_bar_open_ns_by_symbol", {"AMD": late_ns}),
        ("max_bar_open_utc", "2026-10-15T23:49:00+00:00"),
        ("first_bar_open_ns", int(source_meta["first_bar_open_ns"]) + 60_000_000_000),
        ("bars_sha256", "0" * 64),
        ("bars_count", int(source_meta["bars_count"]) + 1),
        ("symbols", ["AMD", "NVDA"]),
    ):
        forged_meta = {**source_meta, key: bad_value}
        with pytest.raises(ValueError, match="bar_source disagrees with replayed bars"):
            node_pilot.replay_production_scan_and_sizer(bars, stage="E2E", bar_source=forged_meta)
    # A first_bar_open_utc that contradicts its numeric twin is refused as well.
    with pytest.raises(ValueError, match="bar_source disagrees with replayed bars"):
        node_pilot.replay_production_scan_and_sizer(
            bars,
            stage="E2E",
            bar_source={**source_meta, "first_bar_open_utc": "2026-10-14T13:31:00+00:00"},
        )


# --------------------------------------------------------------------------------------------
# R9 (independent review of bf4b1a9e, P1-A and P1-B): the replay writer derives the tier and
# the certified flag from its evidence, measures its code digest or raises, and derives the
# digest match. New node_pilot names are only touched inside test bodies.
# --------------------------------------------------------------------------------------------
_R9_REAL = "REAL_PREWALL_SIP_LAKE"
_R9_FIXTURE = "DETERMINISTIC_CI_FIXTURE"
_R9_UNAVAILABLE = "replay code digest unavailable"
# What the removed fallback recorded when source hashing failed (evidence/head-followup.log:26).
_R9_LEGACY_PLACEHOLDER = "3b785d23c5f916f21e6b6f5dc6b0dcc76ccf20f20ab524506a56f6aca6427d1a"
_R9_JUNK: tuple[Any, ...] = (None, True, False, 0, 1, 1.5, "", "x", [], {}, [[]], [{}], {"a": []})


def _r9_lake_meta(tmp_path: Path, symbols: tuple[str, ...], requested: tuple[str, ...]) -> Any:
    """Bars and honest loader metadata from a synthetic 2026-10-15 parquet partition."""
    lake_root = tmp_path / "sip-lake"
    part_dir = lake_root / "2026-10-15"
    part_dir.mkdir(parents=True, exist_ok=True)
    day_open_ns = int(datetime.fromisoformat("2026-10-15T00:00:00-04:00").timestamp()) * 10**9
    node_pilot.build_deterministic_prewall_fixture_bars(symbols).filter(
        pl.col("t_ns") >= day_open_ns
    ).write_parquet(part_dir / "chunk-000.parquet")
    return node_pilot.load_prewall_lake_bars(
        symbols=requested, lake_root=lake_root, trading_date="2026-10-15"
    )


def test_r9_control_honest_loader_flags_already_follow_the_evidence(tmp_path: Path) -> None:
    """R9 control: the loader's own tier and flag are what its evidence supports."""
    fx_bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    _, fixture_bars_meta = node_pilot.load_prewall_lake_bars(symbols=("AMD",), fixture_bars=fx_bars)
    _, fallback_meta = node_pilot.load_prewall_lake_bars(
        symbols=("AMD",), lake_root=tmp_path / "absent-lake"
    )
    _, lake_meta = _r9_lake_meta(tmp_path, ("AMD",), ("AMD",))
    _, partial_meta = _r9_lake_meta(tmp_path, ("AMD",), ("AMD", "MSFT"))
    assert (fixture_bars_meta["source"], fixture_bars_meta["lake_replay_certified"]) == (
        "fixture_bars",
        False,
    )
    assert (fallback_meta["source"], fallback_meta["lake_replay_certified"]) == (
        "deterministic_prewall_fixture",
        False,
    )
    assert fixture_bars_meta["provenance_tier"] == fallback_meta["provenance_tier"] == _R9_FIXTURE
    assert (lake_meta["provenance_tier"], lake_meta["lake_replay_certified"]) == (_R9_REAL, True)
    assert (partial_meta["provenance_tier"], partial_meta["lake_replay_certified"]) == (
        _R9_REAL,
        False,
    )
    assert partial_meta["missing_symbols"] == ["MSFT"]
    assert lake_meta["partition_path"] == "sip-lake/2026-10-15"
    assert list(lake_meta["parquet_files_sha256"]) == ["chunk-000.parquet"]


def test_r9_p1a_one_rule_derives_tier_and_flag_from_the_evidence(tmp_path: Path) -> None:
    """R9 P1-A: derive_lake_replay_certification is the single rule, total on arbitrary JSON."""
    derive = node_pilot.derive_lake_replay_certification
    fx_bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    _, fixture_bars_meta = node_pilot.load_prewall_lake_bars(symbols=("AMD",), fixture_bars=fx_bars)
    _, fallback_meta = node_pilot.load_prewall_lake_bars(
        symbols=("AMD",), lake_root=tmp_path / "absent-lake"
    )
    _, lake_meta = _r9_lake_meta(tmp_path, ("AMD",), ("AMD",))
    _, partial_meta = _r9_lake_meta(tmp_path, ("AMD",), ("AMD", "MSFT"))

    # Honest loader output derives exactly the pair the loader recorded.
    for meta in (fixture_bars_meta, fallback_meta, lake_meta, partial_meta):
        assert derive(meta) == (meta["provenance_tier"], meta["lake_replay_certified"])
    assert derive(lake_meta) == (_R9_REAL, True)
    assert derive(partial_meta) == (_R9_REAL, False)

    # Fixtures stay uncertified whatever any other field says; so does a record with no source.
    for source in ("deterministic_prewall_fixture", "fixture_bars", None):
        claimed = {**lake_meta, "source": source, "lake_replay_certified": True}
        assert derive(claimed) == (_R9_FIXTURE, False)
    assert derive({}) == (_R9_FIXTURE, False)

    # Any other source is refused.
    unknown_sources: tuple[Any, ...] = ("sip_parquet_lake_v2", "", 0, ["sip_parquet_lake"], {})
    for source in unknown_sources:
        with pytest.raises(ValueError, match="lake replay certification inconsistent"):
            derive({**lake_meta, "source": source})

    # Each clause of the certified rule, broken one at a time, leaves the real tier uncertified.
    digest = lake_meta["parquet_files_sha256"]["chunk-000.parquet"]
    for key, broken in (
        ("partition_date", None),
        ("partition_date", "not-a-date"),
        ("partition_date", "20261015"),
        ("partition_date", "2026-13-45"),
        ("partition_path", None),
        ("partition_path", "sip-lake/2026-10-14"),
        ("partition_path", "2026-10-15"),
        ("parquet_files_sha256", {}),
        ("parquet_files_sha256", {"chunk-000.parquet": "x"}),
        ("parquet_files_sha256", {"chunk-000.parquet": digest.upper()}),
        ("parquet_files_sha256", {"chunk-000.parquet": digest[:-1]}),
        ("parquet_files_sha256", {"": digest}),
        ("requested_symbols", []),
        ("requested_symbols", ["AMD", "AMD"]),
        ("requested_symbols", ["MSFT", "AMD"]),
        ("requested_symbols", ["AMD", "MSFT"]),
        ("covered_symbols", ["AMD", "MSFT"]),
        ("covered_symbols", []),
        ("symbols", ["MSFT"]),
        ("missing_symbols", ["MSFT"]),
        ("missing_symbols", None),
    ):
        assert derive({**lake_meta, key: broken}) == (_R9_REAL, False), (key, broken)
    for key in (
        "partition_date",
        "partition_path",
        "parquet_files_sha256",
        "requested_symbols",
        "covered_symbols",
        "symbols",
        "missing_symbols",
    ):
        absent = {k: v for k, v in lake_meta.items() if k != key}
        assert derive(absent) == (_R9_REAL, False), key
        # Totality: a mistyped evidence field fails its clause and never raises.
        for junk in _R9_JUNK:
            if key == "missing_symbols" and junk == []:
                continue  # the honest value, not junk
            assert derive({**lake_meta, key: junk}) == (_R9_REAL, False), (key, junk)


def test_r9_p1a_readback_rules_only_ever_raise_value_error() -> None:
    """R9: both read-back rules return or raise ValueError on arbitrary JSON, nothing else."""
    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    honest = node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")
    node_pilot.validate_lake_replay_certification(
        honest, receipt_tier=_R9_FIXTURE, receipt_certified=False
    )
    node_pilot.validate_replay_code_digests(honest, require_match=True)

    def _calls(replay: Any, tier: Any, flag: Any) -> None:
        for call in (
            lambda: node_pilot.validate_lake_replay_certification(
                replay, receipt_tier=tier, receipt_certified=flag
            ),
            lambda: node_pilot.validate_replay_code_digests(replay, require_match=True),
            lambda: node_pilot.validate_replay_code_digests(replay, require_match=False),
        ):
            with contextlib.suppress(ValueError):
                call()

    for junk in _R9_JUNK:
        _calls(honest, junk, junk)
        _calls({**honest, "bar_provenance": junk}, _R9_FIXTURE, False)
        for key in (
            "provenance_tier",
            "lake_replay_certified",
            "scan_code_digest",
            "release_code_digest",
            "scan_release_digest_match",
        ):
            _calls({**honest, key: junk}, _R9_FIXTURE, False)
        for key in (
            "source",
            "provenance_tier",
            "lake_replay_certified",
            "symbols",
            "partition_date",
            "partition_path",
            "parquet_files_sha256",
            "requested_symbols",
            "covered_symbols",
            "missing_symbols",
        ):
            for source in ("sip_parquet_lake", "fixture_bars", junk):
                bp = {**honest["bar_provenance"], "source": source, key: junk}
                _calls({**honest, "bar_provenance": bp}, _R9_FIXTURE, False)
                _calls({**honest, "bar_provenance": bp}, _R9_REAL, True)


@pytest.mark.parametrize(
    "claim",
    [
        "fixture_meta_claims_real_and_certified",
        "fixture_meta_claims_certified",
        "fixture_meta_claims_real_tier",
        "no_source_claims_real_and_certified",
        "lake_meta_without_file_digests_stays_certified",
        "partial_lake_meta_claims_certified",
        "full_lake_meta_claims_fixture_tier",
        "full_lake_meta_disclaims_certification",
    ],
)
def test_r9_p1a_replay_refuses_a_caller_tier_or_flag_that_contradicts_the_evidence(
    tmp_path: Path,
    claim: str,
) -> None:
    """R9 P1-A: the writer cannot be told a tier or a flag its evidence does not derive."""
    fx_bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    _, fixture_meta = node_pilot.load_prewall_lake_bars(symbols=("AMD",), fixture_bars=fx_bars)
    lake_bars, lake_meta = _r9_lake_meta(tmp_path, ("AMD",), ("AMD",))
    _, partial_meta = _r9_lake_meta(tmp_path, ("AMD",), ("AMD", "MSFT"))
    bars = fx_bars
    if claim == "fixture_meta_claims_real_and_certified":
        source = {**fixture_meta, "provenance_tier": _R9_REAL, "lake_replay_certified": True}
    elif claim == "fixture_meta_claims_certified":
        source = {**fixture_meta, "lake_replay_certified": True}
    elif claim == "fixture_meta_claims_real_tier":
        source = {**fixture_meta, "provenance_tier": _R9_REAL}
    elif claim == "no_source_claims_real_and_certified":
        source = {"provenance_tier": _R9_REAL, "lake_replay_certified": True}
    elif claim == "lake_meta_without_file_digests_stays_certified":
        bars = lake_bars
        source = {k: v for k, v in lake_meta.items() if k != "parquet_files_sha256"}
        assert source["lake_replay_certified"] is True
    elif claim == "partial_lake_meta_claims_certified":
        bars = lake_bars
        source = {**partial_meta, "lake_replay_certified": True}
    elif claim == "full_lake_meta_claims_fixture_tier":
        bars = lake_bars
        source = {**lake_meta, "provenance_tier": _R9_FIXTURE}
    else:
        bars = lake_bars
        source = {**lake_meta, "lake_replay_certified": False}
    with pytest.raises(ValueError, match="contradicts its lake evidence") as exc_info:
        node_pilot.replay_production_scan_and_sizer(bars, stage="E2E", bar_source=source)
    assert "bar_source disagrees with replayed bars" not in str(exc_info.value)


def test_r9_p1a_honest_replay_records_the_derived_pair_in_bar_provenance(tmp_path: Path) -> None:
    """R9 P1-A: the replay and bar_provenance always carry the same derived tier and flag."""
    fx_bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    _, fixture_meta = node_pilot.load_prewall_lake_bars(symbols=("AMD",), fixture_bars=fx_bars)
    lake_bars, lake_meta = _r9_lake_meta(tmp_path, ("AMD",), ("AMD",))
    _, partial_meta = _r9_lake_meta(tmp_path, ("AMD",), ("AMD", "MSFT"))
    for bars, source, tier, certified in (
        (fx_bars, None, _R9_FIXTURE, False),
        (fx_bars, fixture_meta, _R9_FIXTURE, False),
        (lake_bars, lake_meta, _R9_REAL, True),
        (lake_bars, partial_meta, _R9_REAL, False),
    ):
        rep = node_pilot.replay_production_scan_and_sizer(bars, stage="E2E", bar_source=source)
        assert rep["bar_provenance"]["provenance_tier"] == rep["provenance_tier"] == tier
        assert rep["bar_provenance"]["lake_replay_certified"] is certified
        assert rep["lake_replay_certified"] is certified


def test_r9_control_honest_replay_records_one_measured_digest_twice() -> None:
    """R9 control: both digests are the running tree's digest and the match is true."""
    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    rep = node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")
    measured = stage_manifest.resolve_running_code_digest()
    assert rep["scan_code_digest"] == rep["release_code_digest"] == measured
    assert stage_manifest.is_valid_sha256_hex(rep["scan_code_digest"])
    assert rep["scan_code_digest"] not in ("0" * 64, _R9_LEGACY_PLACEHOLDER)
    assert rep["scan_release_digest_match"] is True


def test_r9_p1b_digest_match_is_derived_and_known_placeholders_are_refused() -> None:
    """R9 P1-B: the match is 'both valid lowercase hex and equal'; non-measurements are named."""
    assert node_pilot._legacy_placeholder_code_digest() == _R9_LEGACY_PLACEHOLDER
    good = "a" * 64
    match = node_pilot.replay_code_digests_match
    assert match(good, good) is True
    for scan, release in (
        (good, "b" * 64),
        (good, None),
        (None, None),
        ("", ""),
        ("x", "x"),
        (good.upper(), good.upper()),
        (good[:-1], good[:-1]),
        (good + "a", good + "a"),
        (1, 1),
        ([good], [good]),
    ):
        assert match(scan, release) is False, (scan, release)

    def _replay(scan: Any, release: Any, flag: Any) -> dict[str, Any]:
        return {
            "scan_code_digest": scan,
            "release_code_digest": release,
            "scan_release_digest_match": flag,
        }

    check = node_pilot.validate_replay_code_digests
    check(_replay(good, good, True), require_match=True)
    check(_replay(good, "b" * 64, False), require_match=False)
    check({"scan_release_digest_match": False}, require_match=False)
    for replay, required in (
        (_replay(good, "b" * 64, True), False),
        (_replay(good, good, False), False),
        (_replay(good, good, None), False),
        (_replay(good, good, "true"), False),
        (_replay(good, good, 1), False),
        ({"scan_code_digest": good, "release_code_digest": good}, False),
        (_replay(None, None, True), False),
        ({"scan_release_digest_match": False}, True),
        (_replay(good, "b" * 64, False), True),
        (_replay("0" * 64, "0" * 64, True), False),
        (_replay(_R9_LEGACY_PLACEHOLDER, _R9_LEGACY_PLACEHOLDER, True), False),
        (_replay("0" * 64, good, False), False),
        (_replay(good, _R9_LEGACY_PLACEHOLDER, False), False),
    ):
        with pytest.raises(ValueError, match="replay code digest inconsistent"):
            check(replay, require_match=required)


@pytest.mark.parametrize("exc_type", [OSError, ValueError, FileNotFoundError])
def test_r9_p1b_unmeasurable_source_digest_refuses_the_replay(exc_type: type[Exception]) -> None:
    """R9 P1-B: the writer raises instead of recording a digest it did not measure."""
    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    with (
        patch.object(
            release_digest, "_source_files", side_effect=exc_type("r9 synthetic unreadable source")
        ),
        pytest.raises(RuntimeError, match=_R9_UNAVAILABLE) as exc_info,
    ):
        node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")
    assert "source digest measurement failed" in str(exc_info.value)
    assert exc_type.__name__ in str(exc_info.value)


@pytest.mark.parametrize("unusable", ["0" * 64, _R9_LEGACY_PLACEHOLDER, "x", "", None, "A" * 64])
def test_r9_p1b_unusable_measured_digest_refuses_the_replay(unusable: Any) -> None:
    """R9 P1-B: a measurement that returns no usable digest is not recorded either."""
    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    with (
        patch.object(stage_manifest, "release_code_digest", return_value=unusable),
        pytest.raises(RuntimeError, match=_R9_UNAVAILABLE) as exc_info,
    ):
        node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")
    assert "returned no usable digest" in str(exc_info.value)


@pytest.mark.parametrize(
    "origin", ["file_in_another_tree", "namespace_path_in_another_tree", "no_file_and_no_path"]
)
def test_r9_p1b_module_loaded_outside_the_measured_tree_refuses_the_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    origin: str,
) -> None:
    """R9 P1-B: a tier0_sota module from outside the measured tree means no digest."""
    name = "tier0_sota._r9_foreign_probe"
    foreign = types.ModuleType(name)
    other_pkg = tmp_path / "other-checkout" / "src" / "tier0_sota"
    if origin == "file_in_another_tree":
        foreign.__file__ = str(other_pkg / "_r9_foreign_probe.py")
    elif origin == "namespace_path_in_another_tree":
        foreign.__path__ = [str(other_pkg / "_r9_foreign_probe")]
    monkeypatch.setitem(sys.modules, name, foreign)
    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    with pytest.raises(RuntimeError, match=_R9_UNAVAILABLE) as exc_info:
        node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")
    assert "module binding failed" in str(exc_info.value)
    assert name in str(exc_info.value)


def test_r9_control_blocked_import_entry_does_not_refuse_the_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R9 control: a None entry in sys.modules is a blocked import, not code that ran."""
    monkeypatch.setitem(sys.modules, "tier0_sota._r9_blocked_probe", None)
    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    rep = node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")
    assert rep["scan_release_digest_match"] is True


def test_r9_p1b_node_pilot_outside_the_measured_tree_refuses_the_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R9 P1-B: node_pilot's own file must be inside the tree stage_manifest measured."""
    elsewhere = tmp_path / "other-checkout" / "src" / "tier0_sota" / "live" / "node_pilot.py"
    monkeypatch.setattr(node_pilot, "__file__", str(elsewhere))
    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    with pytest.raises(RuntimeError, match=_R9_UNAVAILABLE) as exc_info:
        node_pilot.replay_production_scan_and_sizer(bars, stage="E2E")
    assert "module binding failed" in str(exc_info.value)
    assert "node_pilot" in str(exc_info.value)


@pytest.mark.parametrize("abort", ["unmeasurable_source_digest", "missing_real_lake"])
def test_r9_replay_only_receipt_writer_abort_leaves_no_earlier_receipt(
    tmp_path: Path,
    abort: str,
) -> None:
    """R9: the replay-only writer owns its output path the same way the harness does."""
    out = tmp_path / "replay.json"
    sidecar = tmp_path / "replay.json.sha256"
    _, earlier = node_pilot.write_prewall_replay_receipt(
        out, symbols=("AMD",), lake_root=tmp_path / "absent-lake"
    )
    assert sidecar.read_text().split()[0] == earlier["file_sha256"]
    assert earlier["file_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    if abort == "unmeasurable_source_digest":
        with (
            patch.object(
                release_digest, "_source_files", side_effect=OSError("r9 synthetic unreadable")
            ),
            pytest.raises(RuntimeError, match=_R9_UNAVAILABLE),
        ):
            node_pilot.write_prewall_replay_receipt(
                out, symbols=("AMD",), lake_root=tmp_path / "absent-lake"
            )
    else:
        with pytest.raises(FileNotFoundError, match="Pre-wall SIP partition missing"):
            (tmp_path / "empty-lake").mkdir()
            node_pilot.write_prewall_replay_receipt(
                out, symbols=("AMD",), lake_root=tmp_path / "empty-lake", trading_date="2026-10-15"
            )
    assert not out.exists()
    assert not sidecar.exists()
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == []


def _r9_run_node_pilot_file_child(
    tmp_path: Path, *, pythonpath: Path
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run this worktree's node_pilot.py by file path with tier0_sota importable from one tree."""
    out = tmp_path / "replay.json"
    env = dict(os.environ)
    for key in ("TIER0_MARKET_DATA_ROOT", "SOTA_DATA_ROOT", "TIER0_STATE_ROOT"):
        env.pop(key, None)
    env["PYTHONPATH"] = str(pythonpath)
    env["TIER0_DATA_ROOT"] = str(tmp_path / "data-root")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(node_pilot.__file__).resolve()),
            "--mode",
            "prewall-replay",
            "--lake-root",
            str(tmp_path / "absent-lake"),
            "--output-path",
            str(out),
        ],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    return proc, out


def test_r9_p1b_node_pilot_file_run_against_another_checkout_writes_no_receipt(
    tmp_path: Path,
) -> None:
    """R9 P1-B: node_pilot run by file path with tier0_sota from another tree refuses.

    The reviewer's direct-file case: ``__main__`` is this worktree's file while every
    ``tier0_sota`` module, the measuring one included, comes from the copy.
    """
    this_src = Path(node_pilot.__file__).resolve().parents[2]
    other_root = tmp_path / "other-checkout"
    shutil.copytree(this_src, other_root / "src", ignore=shutil.ignore_patterns("__pycache__"))
    proc, out = _r9_run_node_pilot_file_child(tmp_path, pythonpath=other_root / "src")
    assert proc.returncode != 0, proc.stdout
    assert _R9_UNAVAILABLE in proc.stderr, proc.stderr
    assert "module binding failed: node_pilot ran from" in proc.stderr, proc.stderr
    assert f"outside the measured tree {(other_root / 'src').resolve()}" in proc.stderr, proc.stderr
    assert not out.exists()
    assert not out.with_name(f"{out.name}.sha256").exists()


def test_r9_control_node_pilot_file_run_against_its_own_checkout_writes_a_fixture_receipt(
    tmp_path: Path,
) -> None:
    """R9 control: the same child with tier0_sota from this worktree writes its receipt."""
    this_src = Path(node_pilot.__file__).resolve().parents[2]
    proc, out = _r9_run_node_pilot_file_child(tmp_path, pythonpath=this_src)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == str(out)
    rep = json.loads(out.read_text())
    assert rep["provenance_tier"] == rep["bar_provenance"]["provenance_tier"] == _R9_FIXTURE
    assert rep["lake_replay_certified"] is False
    assert rep["bar_provenance"]["lake_replay_certified"] is False
    assert rep["scan_code_digest"] == rep["release_code_digest"]
    assert rep["scan_code_digest"] == stage_manifest.resolve_running_code_digest()
    assert rep["scan_release_digest_match"] is True
    sidecar = out.with_name(f"{out.name}.sha256")
    assert sidecar.read_text().split()[0] == hashlib.sha256(out.read_bytes()).hexdigest()
