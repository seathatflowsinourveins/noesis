from __future__ import annotations

import asyncio
import contextlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests import movers_support

from tier0_sota.live.compounding_feedback import atomic_write_json
from tier0_sota.live.ranking_contract import (
    GRAND_MARKET_RANKING_SCHEMA,
    RISK_KERNEL_SHA256,
    build_scan_id,
)
from tier0_sota.live.terminal_feed_store import notify_terminal_feed_updated
from tier0_sota.openbb_backend import main

_FORBIDDEN_SUBSTRINGS = (
    "account_id",
    "account_number",
    "broker_order_id",
    "broker_stop_order_id",
    "client_order_id",
    "guard_client_order_id",
    "native_stop_order_ids",
    "stop_order_id",
    "order_id",
    "lifecycle_id",
)


_RTH = datetime(2026, 12, 14, 16, tzinfo=UTC)
_OVERNIGHT = datetime(2026, 12, 14, 1, 30, tzinfo=UTC)


def _set_clock(monkeypatch: pytest.MonkeyPatch, instant: datetime) -> None:
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return instant.astimezone(tz)

    monkeypatch.setattr(main, "datetime", Clock)


def _fresh_ts(offset_secs: float = -3.0) -> str:
    return (main.datetime.now(UTC) + timedelta(seconds=offset_secs)).isoformat()


def _assert_no_forbidden_keys(obj: Any) -> None:
    text = json.dumps(obj)
    for bad in _FORBIDDEN_SUBSTRINGS:
        assert bad not in text, f"Forbidden key/marker {bad!r} found in payload"


def _setup_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    manifest_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live_manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    live_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(main, "MANIFEST_DIR", manifest_dir)
    monkeypatch.setattr(main, "LIVE_MANIFEST_DIR", live_dir)
    # Deliberately place an empty PAPER lossless_coverage_manifest.json in MANIFEST_DIR
    # to prove _build_live_tier1_stream_rows reads LIVE_MANIFEST_DIR, not MANIFEST_DIR.
    (manifest_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "environment": "PAPER",
                "paper_only": True,
                "complete": True,
                "session": "OVERNIGHT",
                "share_protection_table": [],
                "last_feed_trade_utc": {"boats": "2020-01-01T00:00:00+00:00"},
            }
        ),
        encoding="utf-8",
    )
    return manifest_dir, live_dir


def test_offhours_synthetic_tick_supervised_reconciliation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_clock(monkeypatch, _OVERNIGHT)
    manifest_dir, live_dir = _setup_dirs(tmp_path, monkeypatch)
    (manifest_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": _fresh_ts(),
                "active_session": "OVERNIGHT",
                "open_orders": [],
                "open_positions": [
                    {
                        "symbol": "SOXL",
                        "side": "LONG",
                        "qty": 1,
                        "avg_entry_price": 38.4499,
                        "current_price": 38.88,
                        "unrealized_pl": 0.43,
                        "unrealized_plpc": 0.0112,
                        "protected_shares": 1,
                        "unprotected_shares": 0,
                        "extended_hours_protective_stop_shares": 0,
                        "existing_stops_rule_612_compliant": False,
                        "rule_612_recommended_stops": {
                            "from_current_price": {
                                "RTH": {"stop_price": 38.10},
                                "AFTER_HOURS": {"stop_price_profile_150bps": 38.30},
                            }
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": _fresh_ts(),
                "environment": "LIVE",
                "paper_only": False,
                "session": "OVERNIGHT",
                "complete": True,
                "orders_unreadable_accounts": [],
                "accounts_not_read": [],
                "all_shares_protected": True,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": "0",
                "last_feed_trade_utc": {"boats": "2026-11-30T03:24:00+00:00"},
                "share_protection_table": [
                    {
                        "account": "ALPACA_LIVE1",
                        "symbol": "SOXL",
                        "side": "LONG",
                        "fractional_unprotected_qty": "0",
                        "resting_stop_shares": 0,
                        "orders_readable": True,
                        "guard_price_age_secs": 1,
                        "guard_heartbeat_age_secs": 2,
                        "whole_shares": 1,
                        "natively_protected_shares": 0,
                        "synthetically_supervised_shares": 1,
                        "unprotected_shares_count": 0,
                        "mode": "SYNTHETIC_TICK_SUPERVISED",
                        "guard_client_order_id": "guard-secret-1",
                        "native_stop_order_ids": ["11111111-2222-4333-8444-555555555555"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": _fresh_ts(),
                "status": "SUPERVISING",
                "active_session": "OVERNIGHT",
                "paper_only": False,
                "last_trade_utc": {"boats": "2026-11-30T03:24:05+00:00"},
                "rate_budget_live_rpm": {
                    "per_account": {
                        "ALPACA_LIVE1": {
                            "used_rpm_60s": 50,
                            "max_rpm": 1000,
                            "utilization_pct": 5.0,
                        }
                    }
                },
                "active_positions": [
                    {
                        "qty": 1,
                        "symbol": "SOXL",
                        "account": "ALPACA_LIVE1",
                        "side": "LONG",
                        "lock_tier": 1,
                        "active_stop": 38.51,
                        "client_order_id": "cid-secret-2",
                        "broker_order_id": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
                        "broker_stop_order_id": "bbbbbbbb-cccc-4ddd-8eee-ffffffffffff",
                        "lifecycle_id": "lc-secret-3",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    client = TestClient(main.app)
    resp = client.get("/tier0/finos-live-tier1")
    assert resp.status_code == 200
    body = resp.json()
    _assert_no_forbidden_keys(body)

    col_fields = {c["field"] for c in body["columnDefs"]}
    assert {
        "supervision_mode",
        "synthetically_supervised_shares",
        "lock_tier",
        "active_stop",
        "used_rpm_60s",
        "rpm_utilization_pct",
    }.issubset(col_fields)

    row = body["rowData"][0]
    assert row["symbol"] == "SOXL"
    assert row["advisory_status"] == "SYNTHETIC_TICK_SUPERVISED"
    assert row["supervision_mode"] == "SYNTHETIC_TICK_SUPERVISED"
    assert row["unprotected_shares"] == 0.0
    assert row["protected_shares"] == 1.0
    assert row["synthetically_supervised_shares"] == 1.0
    assert row["lock_tier"] == 1
    assert row["active_stop"] == 38.51
    assert row["used_rpm_60s"] == 50
    assert row["rpm_utilization_pct"] == 5.0
    assert row["feed_source"] == "alpaca_boats"
    assert row["last_feed_trade_utc"] == "2026-11-30T03:24:05+00:00"


def test_genuine_protection_fault_preserves_alert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_clock(monkeypatch, _OVERNIGHT)
    manifest_dir, live_dir = _setup_dirs(tmp_path, monkeypatch)
    (manifest_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": _fresh_ts(),
                "active_session": "OVERNIGHT",
                "open_orders": [],
                "open_positions": [
                    {
                        "symbol": "SOXL",
                        "side": "LONG",
                        "qty": 1,
                        "protected_shares": 0,
                        "unprotected_shares": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": _fresh_ts(),
                "environment": "LIVE",
                "paper_only": False,
                "session": "OVERNIGHT",
                "complete": True,
                "orders_unreadable_accounts": [],
                "accounts_not_read": [],
                "all_shares_protected": False,
                "unprotected_shares_count": 1,
                "fractional_unprotected_qty": "0",
                "share_protection_table": [
                    {
                        "account": "ALPACA_LIVE1",
                        "symbol": "SOXL",
                        "side": "LONG",
                        "fractional_unprotected_qty": "0",
                        "resting_stop_shares": 0,
                        "orders_readable": True,
                        "guard_price_age_secs": 1,
                        "guard_heartbeat_age_secs": 2,
                        "whole_shares": 1,
                        "natively_protected_shares": 0,
                        "synthetically_supervised_shares": 0,
                        "unprotected_shares_count": 1,
                        "mode": "UNPROTECTED:EXIT_REFUSED_HTTP_403",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    (live_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": _fresh_ts(),
                "active_session": "OVERNIGHT",
                "paper_only": False,
                "status": "SUPERVISING",
                "active_positions": [
                    {"symbol": "SOXL", "account": "ALPACA_LIVE1", "side": "LONG", "qty": 1}
                ],
            }
        )
    )
    client = TestClient(main.app)
    resp = client.get("/tier0/finos-live-tier1")
    assert resp.status_code == 200
    row = resp.json()["rowData"][0]
    assert row["advisory_status"] == "ALERT_UNPROTECTED_SHARES"
    assert row["unprotected_shares"] == 1.0
    assert row["supervision_mode"] == "UNPROTECTED:EXIT_REFUSED_HTTP_403"


def test_no_credit_from_observer_when_live_cov_missing_or_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_dir, live_dir = _setup_dirs(tmp_path, monkeypatch)
    (manifest_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": _fresh_ts(),
                "active_session": "OVERNIGHT",
                "open_orders": [],
                "open_positions": [
                    {
                        "symbol": "SOXL",
                        "side": "LONG",
                        "qty": 1,
                        "protected_shares": 1,
                        "synthetically_supervised_shares": 1,
                        "unprotected_shares": 0,
                        "supervision_mode": "SYNTHETIC_TICK_SUPERVISED",
                        "existing_stops_rule_612_compliant": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps({"complete": False, "share_protection_table": []}),
        encoding="utf-8",
    )

    client = TestClient(main.app)
    resp = client.get("/tier0/finos-live-tier1")
    assert resp.status_code == 200
    row = resp.json()["rowData"][0]
    _denied(row)
    assert row["protected_shares"] == row["synthetically_supervised_shares"] == 0


def test_rth_native_stop_and_sip_feed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_clock(monkeypatch, _RTH)
    manifest_dir, live_dir = _setup_dirs(tmp_path, monkeypatch)
    (manifest_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": _fresh_ts(),
                "active_session": "RTH",
                "open_orders": [{"symbol": "SOXL", "type": "stop"}],
                "open_positions": [
                    {
                        "symbol": "SOXL",
                        "side": "LONG",
                        "qty": 1,
                        "protected_shares": 1,
                        "unprotected_shares": 0,
                        "extended_hours_protective_stop_shares": 0,
                        "existing_stops_rule_612_compliant": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": _fresh_ts(),
                "environment": "LIVE",
                "paper_only": False,
                "session": "RTH",
                "complete": True,
                "orders_unreadable_accounts": [],
                "accounts_not_read": [],
                "all_shares_protected": True,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": "0",
                "share_protection_table": [
                    {
                        "account": "ALPACA_LIVE1",
                        "symbol": "SOXL",
                        "side": "LONG",
                        "fractional_unprotected_qty": "0",
                        "resting_stop_shares": 1,
                        "orders_readable": True,
                        "guard_price_age_secs": 1,
                        "guard_heartbeat_age_secs": 2,
                        "whole_shares": 1,
                        "natively_protected_shares": 1,
                        "synthetically_supervised_shares": 0,
                        "unprotected_shares_count": 0,
                        "mode": "NATIVE_BROKER_STOP",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": _fresh_ts(),
                "status": "SUPERVISING",
                "active_session": "RTH",
                "paper_only": False,
                "active_positions": [
                    {"symbol": "SOXL", "account": "ALPACA_LIVE1", "side": "LONG", "qty": 1}
                ],
                "last_trade_utc": {"sip": "2026-11-30T15:30:00+00:00"},
            }
        ),
        encoding="utf-8",
    )

    client = TestClient(main.app)
    resp = client.get("/tier0/finos-live-tier1")
    assert resp.status_code == 200
    row = resp.json()["rowData"][0]
    assert row["feed_source"] == "alpaca_sip"
    assert row["advisory_status"] == "OK_24X5_PROTECTED"
    assert row["supervision_mode"] == "NATIVE_BROKER_STOP"


def test_ws_finos_live_tier1_snapshot_and_watch_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_clock(monkeypatch, _OVERNIGHT)
    manifest_dir, live_dir = _setup_dirs(tmp_path, monkeypatch)
    (manifest_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": _fresh_ts(),
                "active_session": "OVERNIGHT",
                "open_orders": [],
                "open_positions": [
                    {
                        "symbol": "SOXL",
                        "side": "LONG",
                        "qty": 1,
                        "avg_entry_price": 38.45,
                        "protected_shares": 1,
                        "unprotected_shares": 0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": _fresh_ts(),
                "environment": "LIVE",
                "paper_only": False,
                "session": "OVERNIGHT",
                "complete": True,
                "orders_unreadable_accounts": [],
                "accounts_not_read": [],
                "all_shares_protected": True,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": "0",
                "share_protection_table": [
                    {
                        "account": "ALPACA_LIVE1",
                        "symbol": "SOXL",
                        "side": "LONG",
                        "fractional_unprotected_qty": "0",
                        "resting_stop_shares": 0,
                        "orders_readable": True,
                        "guard_price_age_secs": 1,
                        "guard_heartbeat_age_secs": 2,
                        "whole_shares": 1,
                        "natively_protected_shares": 0,
                        "synthetically_supervised_shares": 1,
                        "unprotected_shares_count": 0,
                        "mode": "SYNTHETIC_TICK_SUPERVISED",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": _fresh_ts(),
                "status": "SUPERVISING",
                "active_session": "OVERNIGHT",
                "paper_only": False,
                "active_positions": [
                    {
                        "qty": 1,
                        "symbol": "SOXL",
                        "account": "ALPACA_LIVE1",
                        "side": "LONG",
                        "lock_tier": 2,
                        "active_stop": 38.76,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    captured_watch_paths: list[tuple[Path, ...]] = []
    orig_stream = main._stream_finos_aggrid_ws

    async def _spy_stream(websocket: Any, **kwargs: Any) -> None:
        captured_watch_paths.append(tuple(kwargs["watch_paths"]))
        await orig_stream(websocket, **kwargs)

    async def _noop_valkey(*args: Any, **kwargs: Any) -> None:
        await asyncio.sleep(30.0)

    monkeypatch.setattr(main, "_stream_finos_aggrid_ws", _spy_stream)
    monkeypatch.setattr(main, "_valkey_subscribe_loop", _noop_valkey)

    client = TestClient(main.app)
    with client.websocket_connect("/ws/finos_live_tier1") as ws:
        msg = ws.receive_json()
        ws.close()

    assert msg["op"] == "snapshot"
    row = msg["rows"][0]
    assert row["symbol"] == "SOXL"
    assert row["advisory_status"] == "SYNTHETIC_TICK_SUPERVISED"
    assert row["unprotected_shares"] == 0.0
    assert row["lock_tier"] == 2
    assert row["active_stop"] == 38.76
    assert captured_watch_paths == [
        (
            manifest_dir / "live_account_tier1_telemetry_manifest.json",
            live_dir / "lossless_coverage_manifest.json",
            live_dir / "paper_farm_execution_status.json",
        )
    ]


@pytest.mark.parametrize(
    ("cov_overrides", "exe_overrides"),
    [
        ({"generated_at_utc": _fresh_ts(-7200.0)}, {}),  # 2h stale
        (
            {},
            {"status": "STOPPED"},
        ),  # stopped exec status + missing fresh cov -> fail closed
        ({"environment": "PAPER"}, {}),
        ({"paper_only": True}, {}),
        ({"orders_unreadable_accounts": ["ALPACA_LIVE1"]}, {}),
        ({"session": "CLOSED"}, {}),
        ({"session": "RTH"}, {}),  # session mismatch vs observer OVERNIGHT
        ({"schema_version": "wrong.v0"}, {}),
    ],
)
def test_fail_closed_when_live_coverage_stale_wrong_env_unreadable_or_session_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cov_overrides: dict[str, Any],
    exe_overrides: dict[str, Any],
) -> None:
    manifest_dir, live_dir = _setup_dirs(tmp_path, monkeypatch)
    (manifest_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": _fresh_ts(),
                "active_session": "OVERNIGHT",
                "open_orders": [],
                "open_positions": [
                    {
                        "symbol": "SOXL",
                        "side": "LONG",
                        "qty": 5,
                        "avg_entry_price": 38.45,
                        "protected_shares": 0,
                        "unprotected_shares": 5,
                        "supervision_mode": "UNPROTECTED:NO_SUPERVISOR_COVERAGE",
                        "existing_stops_rule_612_compliant": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    if exe_overrides:
        # Stopped exec status must not override active_session or supply active_stop;
        # omit cov to verify exe gate
        exe_doc: dict[str, Any] = {
            "generated_at_utc": _fresh_ts(),
            "status": "SUPERVISING",
            "active_session": "CLOSED",
            "paper_only": False,
            "active_positions": [
                {
                    "symbol": "SOXL",
                    "account": "ALPACA_LIVE1",
                    "side": "LONG",
                    "lock_tier": 2,
                    "active_stop": 38.70,
                }
            ],
        }
        exe_doc.update(exe_overrides)
        (live_dir / "paper_farm_execution_status.json").write_text(
            json.dumps(exe_doc), encoding="utf-8"
        )
    else:
        cov_doc: dict[str, Any] = {
            "schema_version": "tier0.lossless-coverage.v1",
            "generated_at_utc": _fresh_ts(),
            "environment": "LIVE",
            "paper_only": False,
            "session": "OVERNIGHT",
            "complete": True,
            "orders_unreadable_accounts": [],
            "share_protection_table": [
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "SOXL",
                    "side": "LONG",
                    "whole_shares": 5,
                    "natively_protected_shares": 0,
                    "synthetically_supervised_shares": 5,
                    "unprotected_shares_count": 0,
                    "mode": "SYNTHETIC_TICK_SUPERVISED",
                }
            ],
        }
        cov_doc.update(cov_overrides)
        (live_dir / "lossless_coverage_manifest.json").write_text(
            json.dumps(cov_doc), encoding="utf-8"
        )

    client = TestClient(main.app)
    resp = client.get("/tier0/finos-live-tier1")
    assert resp.status_code == 200
    row = resp.json()["rowData"][0]
    assert row["active_session"] == "OVERNIGHT"
    _denied(row)
    assert row["protected_shares"] == 0.0
    assert row["synthetically_supervised_shares"] == 0.0
    if exe_overrides:
        assert row["lock_tier"] == 0
        assert row["active_stop"] is None


@pytest.mark.parametrize(
    "cov_row_overrides",
    [
        {"account": "ALPACA_PA1"},
        {"side": "LONG"},  # position is SHORT
        {"whole_shares": 1},  # position qty is 5
        {"whole_shares": True},  # bool must never match int whole_shares
    ],
)
def test_fail_closed_on_wrong_account_side_or_whole_shares_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cov_row_overrides: dict[str, Any],
) -> None:
    manifest_dir, live_dir = _setup_dirs(tmp_path, monkeypatch)
    (manifest_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": _fresh_ts(),
                "active_session": "OVERNIGHT",
                "open_orders": [],
                "open_positions": [
                    {
                        "symbol": "SOXL",
                        "side": "SHORT",
                        "qty": 5,
                        "avg_entry_price": 38.45,
                        "protected_shares": 0,
                        "unprotected_shares": 5,
                        "supervision_mode": "UNPROTECTED:NO_SUPERVISOR_COVERAGE",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    row_doc: dict[str, Any] = {
        "account": "ALPACA_LIVE1",
        "symbol": "SOXL",
        "side": "SHORT",
        "whole_shares": 5,
        "natively_protected_shares": 0,
        "synthetically_supervised_shares": 5,
        "unprotected_shares_count": 0,
        "mode": "SYNTHETIC_TICK_SUPERVISED",
    }
    row_doc.update(cov_row_overrides)
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": _fresh_ts(),
                "environment": "LIVE",
                "paper_only": False,
                "session": "OVERNIGHT",
                "complete": True,
                "orders_unreadable_accounts": [],
                "share_protection_table": [row_doc],
            }
        ),
        encoding="utf-8",
    )

    client = TestClient(main.app)
    resp = client.get("/tier0/finos-live-tier1")
    assert resp.status_code == 200
    row = resp.json()["rowData"][0]
    _denied(row)
    assert row["protected_shares"] == 0.0


def test_fractional_share_remainder_is_never_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_clock(monkeypatch, _OVERNIGHT)
    manifest_dir, live_dir = _setup_dirs(tmp_path, monkeypatch)
    (manifest_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": _fresh_ts(),
                "active_session": "OVERNIGHT",
                "open_orders": [],
                "open_positions": [
                    {
                        "symbol": "AAPL",
                        "side": "LONG",
                        "qty": 1.35,
                        "avg_entry_price": 220.0,
                        "protected_shares": 1,
                        "unprotected_shares": 0.35,
                        "existing_stops_rule_612_compliant": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": _fresh_ts(),
                "environment": "LIVE",
                "paper_only": False,
                "session": "OVERNIGHT",
                "complete": True,
                "orders_unreadable_accounts": [],
                "accounts_not_read": [],
                "all_shares_protected": False,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": "0.35",
                "share_protection_table": [
                    {
                        "account": "ALPACA_LIVE1",
                        "symbol": "AAPL",
                        "side": "LONG",
                        "fractional_unprotected_qty": "0.35",
                        "resting_stop_shares": 0,
                        "orders_readable": True,
                        "guard_price_age_secs": 1,
                        "guard_heartbeat_age_secs": 2,
                        "whole_shares": 1,
                        "natively_protected_shares": 0,
                        "synthetically_supervised_shares": 1,
                        "unprotected_shares_count": 0,
                        "mode": "SYNTHETIC_TICK_SUPERVISED",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    (live_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": _fresh_ts(),
                "active_session": "OVERNIGHT",
                "paper_only": False,
                "status": "SUPERVISING",
                "active_positions": [
                    {"symbol": "AAPL", "account": "ALPACA_LIVE1", "side": "LONG", "qty": 1.35}
                ],
            }
        )
    )
    client = TestClient(main.app)
    resp = client.get("/tier0/finos-live-tier1")
    assert resp.status_code == 200
    row = resp.json()["rowData"][0]
    assert row["qty"] == 1.35
    assert row["protected_shares"] == 1.0
    assert row["synthetically_supervised_shares"] == 1.0
    assert row["unprotected_shares"] == 0.35
    assert row["fractional_unprotected_qty"] == 0.35
    assert row["advisory_status"] == "ALERT_UNPROTECTED_SHARES"


@pytest.mark.parametrize(
    ("side", "entry_price", "active_stop", "expected_status", "expected_r612"),
    [
        ("LONG", 100.0, None, "ADVISORY_RULE_612", False),
        ("LONG", 100.0, 95.0, "ADVISORY_RULE_612", False),
        ("SHORT", 100.0, 105.0, "ADVISORY_RULE_612", False),
        ("SHORT", 100.0, 101.5, "SYNTHETIC_TICK_SUPERVISED", True),
    ],
)
def test_rule_612_not_masked_by_synthetic_supervision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    entry_price: float,
    active_stop: float | None,
    expected_status: str,
    expected_r612: bool,
) -> None:
    _set_clock(monkeypatch, _OVERNIGHT)
    manifest_dir, live_dir = _setup_dirs(tmp_path, monkeypatch)
    (manifest_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": _fresh_ts(),
                "active_session": "OVERNIGHT",
                "open_orders": [],
                "open_positions": [
                    {
                        "symbol": "SOXL",
                        "side": side,
                        "qty": 2,
                        "avg_entry_price": entry_price,
                        "protected_shares": 2,
                        "unprotected_shares": 0,
                        "existing_stops_rule_612_compliant": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": _fresh_ts(),
                "environment": "LIVE",
                "paper_only": False,
                "session": "OVERNIGHT",
                "complete": True,
                "orders_unreadable_accounts": [],
                "accounts_not_read": [],
                "all_shares_protected": True,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": "0",
                "share_protection_table": [
                    {
                        "account": "ALPACA_LIVE1",
                        "symbol": "SOXL",
                        "side": side,
                        "fractional_unprotected_qty": "0",
                        "resting_stop_shares": 0,
                        "orders_readable": True,
                        "guard_price_age_secs": 1,
                        "guard_heartbeat_age_secs": 2,
                        "whole_shares": 2,
                        "natively_protected_shares": 0,
                        "synthetically_supervised_shares": 2,
                        "unprotected_shares_count": 0,
                        "mode": "SYNTHETIC_TICK_SUPERVISED",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": _fresh_ts(),
                "status": "SUPERVISING",
                "active_session": "OVERNIGHT",
                "paper_only": False,
                "active_positions": [
                    {
                        "qty": 2,
                        "symbol": "SOXL",
                        "account": "ALPACA_LIVE1",
                        "side": side,
                        "lock_tier": 0,
                        "active_stop": active_stop,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    client = TestClient(main.app)
    resp = client.get("/tier0/finos-live-tier1")
    assert resp.status_code == 200
    row = resp.json()["rowData"][0]
    assert row["unprotected_shares"] == 0.0
    assert row["existing_stops_rule_612_compliant"] is expected_r612
    assert row["advisory_status"] == expected_status


def test_valkey_tier1_normalization_strips_all_stop_and_order_ids() -> None:
    payload = json.dumps(
        {
            "open_positions": [
                {
                    "symbol": "SOXL",
                    "side": "LONG",
                    "qty": 1,
                    "broker_stop_order_id": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
                    "native_stop_order_ids": ["11111111-2222-4333-8444-555555555555"],
                    "guard_client_order_id": "guard-secret-99",
                    "client_order_id": "cid-secret-99",
                    "broker_order_id": "22222222-3333-4444-8555-666666666666",
                    "lifecycle_id": "lc-secret-99",
                    "account_id": "999999999",
                }
            ]
        }
    )
    rows = main._normalize_valkey_rows(
        payload,
        channel="tier0:live:tier1",
        row_id_col="symbol",
        sanitize_tier1=True,
    )
    assert len(rows) == 1
    _assert_no_forbidden_keys(rows)
    row_text = json.dumps(rows)
    for leaked in (
        "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
        "11111111-2222-4333-8444-555555555555",
        "22222222-3333-4444-8555-666666666666",
        "guard-secret-99",
        "cid-secret-99",
        "lc-secret-99",
        "999999999",
    ):
        assert leaked not in row_text


@pytest.mark.parametrize("cov_is_fresh", [True, False])
def test_fail_closed_when_live_exec_stopped_with_fresh_cov_or_cached_observer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cov_is_fresh: bool,
) -> None:
    manifest_dir, live_dir = _setup_dirs(tmp_path, monkeypatch)
    (manifest_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": _fresh_ts(),
                "active_session": "OVERNIGHT",
                "open_orders": [],
                "open_positions": [
                    {
                        "symbol": "SOXL",
                        "side": "LONG",
                        "qty": 5,
                        "avg_entry_price": 38.45,
                        "protected_shares": 5,
                        "synthetically_supervised_shares": 5,
                        "unprotected_shares": 0,
                        "supervision_mode": "SYNTHETIC_TICK_SUPERVISED",
                        "existing_stops_rule_612_compliant": True,
                    },
                    {
                        "symbol": "NVDA",
                        "side": "LONG",
                        "qty": 2,
                        "avg_entry_price": 130.0,
                        "native_resting_protected_shares": 2,
                        "protected_shares": 2,
                        "synthetically_supervised_shares": 0,
                        "unprotected_shares": 0,
                        "existing_stops_rule_612_compliant": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    if cov_is_fresh:
        (live_dir / "lossless_coverage_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": "tier0.lossless-coverage.v1",
                    "generated_at_utc": _fresh_ts(-2.0),
                    "environment": "LIVE",
                    "paper_only": False,
                    "session": "OVERNIGHT",
                    "complete": True,
                    "orders_unreadable_accounts": [],
                    "share_protection_table": [
                        {
                            "account": "ALPACA_LIVE1",
                            "symbol": "SOXL",
                            "side": "LONG",
                            "whole_shares": 5,
                            "natively_protected_shares": 0,
                            "synthetically_supervised_shares": 5,
                            "unprotected_shares_count": 0,
                            "mode": "SYNTHETIC_TICK_SUPERVISED",
                        },
                        {
                            "account": "ALPACA_LIVE1",
                            "symbol": "NVDA",
                            "side": "LONG",
                            "whole_shares": 2,
                            "natively_protected_shares": 2,
                            "synthetically_supervised_shares": 0,
                            "unprotected_shares_count": 0,
                            "mode": "NATIVE_BROKER_STOP",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
    else:
        (live_dir / "lossless_coverage_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": "tier0.lossless-coverage.v1",
                    "generated_at_utc": _fresh_ts(-300.0),
                    "environment": "LIVE",
                    "paper_only": False,
                    "session": "OVERNIGHT",
                    "complete": True,
                    "share_protection_table": [],
                }
            ),
            encoding="utf-8",
        )
    (live_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": _fresh_ts(-1.0),
                "status": "STOPPED",
                "active_session": "OVERNIGHT",
                "paper_only": False,
                "active_positions": [
                    {
                        "symbol": "SOXL",
                        "account": "ALPACA_LIVE1",
                        "side": "LONG",
                        "lock_tier": 2,
                        "active_stop": 38.75,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    client = TestClient(main.app)
    resp = client.get("/tier0/finos-live-tier1")
    assert resp.status_code == 200
    by_sym = {row["symbol"]: row for row in resp.json()["rowData"]}

    for sym in ("SOXL", "NVDA"):
        row = by_sym[sym]
        _denied(row)
        assert row["synthetically_supervised_shares"] == row["protected_shares"] == 0
        assert row["supervision_mode"] == "UNAVAILABLE"
        assert row["lock_tier"] == 0
        assert row["active_stop"] is None


def test_malformed_int_fields_do_not_raise_http_500_or_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_dir, live_dir = _setup_dirs(tmp_path, monkeypatch)
    (manifest_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": _fresh_ts(),
                "active_session": "OVERNIGHT",
                "open_orders": [],
                "open_positions": [
                    {
                        "symbol": "SOXL",
                        "side": "LONG",
                        "qty": 1,
                        "avg_entry_price": 38.45,
                        "protected_shares": 0,
                        "unprotected_shares": 1,
                        "lock_tier": "bad-tier",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": _fresh_ts(),
                "environment": "LIVE",
                "paper_only": False,
                "session": "OVERNIGHT",
                "complete": True,
                "orders_unreadable_accounts": [],
                "share_protection_table": [
                    {
                        "account": "ALPACA_LIVE1",
                        "symbol": "SOXL",
                        "side": "LONG",
                        "whole_shares": 1,
                        "natively_protected_shares": 0,
                        "synthetically_supervised_shares": 1,
                        "unprotected_shares_count": 0,
                        "mode": "SYNTHETIC_TICK_SUPERVISED",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    bad_exe = {
        "generated_at_utc": _fresh_ts(),
        "status": "SUPERVISING",
        "active_session": "OVERNIGHT",
        "paper_only": False,
        "pending_reverse_count": "not-an-int",
        "rate_budget_live_rpm": {
            "per_account": {
                "ALPACA_LIVE1": {
                    "used_rpm_60s": "bad",
                    "max_rpm": "bad",
                    "entry_modify_rpm_budget": "bad",
                    "exit_reserve_rpm": "bad",
                    "remaining_entry_rpm": "bad",
                    "remaining_total_rpm": "bad",
                }
            }
        },
        "active_positions": [
            {
                "symbol": "SOXL",
                "account": "ALPACA_LIVE1",
                "side": "LONG",
                "lock_tier": "invalid",
                "active_stop": 38.50,
            }
        ],
    }
    (live_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(bad_exe), encoding="utf-8"
    )

    client = TestClient(main.app)
    resp = client.get("/tier0/finos-live-tier1")
    assert resp.status_code == 200
    row = resp.json()["rowData"][0]
    assert row["used_rpm_60s"] == 0
    assert row["lock_tier"] == 0

    valkey_rows = main._expand_execution_status_valkey_rows(bad_exe)
    assert len(valkey_rows) == 1
    assert valkey_rows[0]["lock_tier"] == 0
    assert valkey_rows[0]["used_rpm_60s"] == 0
    assert valkey_rows[0]["max_rpm"] == 1000
    assert valkey_rows[0]["exit_reserve_rpm"] == 100
    assert valkey_rows[0]["remaining_entry_rpm"] == 900


def test_sanitize_tier1_obj_strips_stop_order_id_order_id_and_embedded_uuids() -> None:
    payload = {
        "symbol": "SOXL",
        "stop_order_id": "secret-stop-id",
        "order_id": "secret-order-id",
        "note": (
            "stop placed on 11111111-2222-4333-8444-555555555555 "
            "and AAAAAAAA-BBBB-4CCC-8DDD-EEEEEEEEEEEE"
        ),
        "nested": [
            {
                "status_detail": "order 99999999-aaaa-4bbb-8ccc-dddddddddddd active",
                "my_order_id": "should-drop",
            }
        ],
    }
    cleaned = main._sanitize_tier1_obj(payload)
    _assert_no_forbidden_keys(cleaned)
    dumped = json.dumps(cleaned)
    for uuid_str in (
        "11111111-2222-4333-8444-555555555555",
        "AAAAAAAA-BBBB-4CCC-8DDD-EEEEEEEEEEEE",
        "99999999-aaaa-4bbb-8ccc-dddddddddddd",
    ):
        assert uuid_str not in dumped
    assert main._UUID_RE.search(dumped) is None
    assert "secret-stop-id" not in dumped
    assert "secret-order-id" not in dumped
    assert "should-drop" not in dumped
    assert "[REDACTED_UUID]" in cleaned["note"]


def test_mixed_rth_partial_preserves_advisory_rule_612_when_native_stop_violates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_clock(monkeypatch, _RTH)
    manifest_dir, live_dir = _setup_dirs(tmp_path, monkeypatch)
    (manifest_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": _fresh_ts(),
                "active_session": "RTH",
                "open_orders": [{"symbol": "SOXL", "type": "stop"}],
                "open_positions": [
                    {
                        "symbol": "SOXL",
                        "side": "LONG",
                        "qty": 2,
                        "avg_entry_price": 100.0,
                        "native_resting_protected_shares": 1,
                        "protected_shares": 2,
                        "unprotected_shares": 0,
                        "existing_stops_rule_612_compliant": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": _fresh_ts(),
                "environment": "LIVE",
                "paper_only": False,
                "session": "RTH",
                "complete": True,
                "orders_unreadable_accounts": [],
                "accounts_not_read": [],
                "all_shares_protected": True,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": "0",
                "share_protection_table": [
                    {
                        "account": "ALPACA_LIVE1",
                        "symbol": "SOXL",
                        "side": "LONG",
                        "fractional_unprotected_qty": "0",
                        "resting_stop_shares": 1,
                        "orders_readable": True,
                        "guard_price_age_secs": 1,
                        "guard_heartbeat_age_secs": 2,
                        "whole_shares": 2,
                        "natively_protected_shares": 1,
                        "synthetically_supervised_shares": 1,
                        "unprotected_shares_count": 0,
                        "mode": "SYNTHETIC_TICK_SUPERVISED",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": _fresh_ts(),
                "status": "SUPERVISING",
                "active_session": "RTH",
                "paper_only": False,
                "active_positions": [
                    {
                        "qty": 2,
                        "symbol": "SOXL",
                        "account": "ALPACA_LIVE1",
                        "side": "LONG",
                        "lock_tier": 0,
                        "active_stop": 99.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    client = TestClient(main.app)
    resp = client.get("/tier0/finos-live-tier1")
    assert resp.status_code == 200
    row = resp.json()["rowData"][0]
    assert row["unprotected_shares"] == 0.0
    assert row["synthetically_supervised_shares"] == 1.0
    assert row["existing_stops_rule_612_compliant"] is False
    assert row["advisory_status"] == "ADVISORY_RULE_612"


def test_finos_live_positions_and_paper_farm_tolerate_malformed_int_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_dir, _ = _setup_dirs(tmp_path, monkeypatch)
    assert main._safe_int(True, 7) == 7
    assert main._safe_int(False, 7) == 7
    assert main._safe_int(float("nan"), 7) == 7
    assert main._safe_int(float("inf"), 7) == 7
    assert main._safe_int(float("-inf"), 7) == 7
    assert main._safe_int("invalid", 7) == 7

    (manifest_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": _fresh_ts(),
                "status": "SUPERVISING",
                "active_session": "OVERNIGHT",
                "paper_only": True,
                "lossless_coverage": {"unprotected_shares_count": "bad"},
                "rate_budget_live_rpm": {
                    "per_account": {
                        "ALPACA_PA3": {
                            "max_rpm": "nope",
                            "exit_reserve_rpm": "bad",
                            "used_rpm_60s": "bad",
                            "remaining_entry_rpm": "bad",
                            "remaining_total_rpm": "bad",
                            "entry_modify_budget_rpm": "bad",
                            "counters": {"reentries": "bad", "reverses": "bad"},
                        }
                    }
                },
                "venue_order_handles": {
                    "per_account": {
                        "ALPACA_PA3": {
                            "max_rpm": "nope",
                            "lane_id": "PA3",
                        }
                    }
                },
                "active_positions": [
                    {
                        "symbol": "SOXL",
                        "account": "ALPACA_PA3",
                        "side": "LONG",
                        "qty": 2,
                        "lock_tier": "invalid",
                        "active_stop": 38.50,
                    }
                ],
                "reentry_cooldowns": {
                    "AAPL": {"symbol": "AAPL", "account": "ALPACA_PA3", "closed_side": "LONG"}
                },
                "reverse_candidates": [
                    {"symbol": "NVDA", "account": "ALPACA_PA3", "reverse_side": "SHORT", "qty": 1}
                ],
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(
            {
                "paper_only": True,
                "per_lane": {
                    "ALPACA_PA3": {
                        "open_positions_count": "bad",
                        "worker_fills": "bad",
                        "tca_fills_count": "bad",
                        "extended_hours_protected": "bad",
                        "rate_budget_max_rpm": "nope",
                        "exit_reserve_rpm": "bad",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "paper_farm_live_auto_entry_status.json").write_text(
        json.dumps(
            {
                "paper_only": True,
                "session": "OVERNIGHT",
                "accounts": {
                    "ALPACA_PA3": {
                        "ready": True,
                        "rate_limit_rpm": "nope",
                        "exit_reserve_rpm": "bad",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    client = TestClient(main.app)
    pos_resp = client.get("/tier0/finos-live-positions")
    assert pos_resp.status_code == 200
    pos_rows = pos_resp.json()["rowData"]
    assert len(pos_rows) >= 4
    active_row = next(r for r in pos_rows if r["row_kind"] == "ACTIVE_POSITION")
    assert active_row["lock_tier"] == 0
    assert active_row["max_rpm"] == 1000
    assert active_row["used_rpm_60s"] == 0
    assert active_row["worker_fills"] == 0

    acct_row = next(r for r in pos_rows if r["row_kind"] == "ACCOUNT_SUMMARY")
    assert acct_row["lock_tier"] == 0
    assert acct_row["max_rpm"] == 1000
    assert acct_row["used_rpm_60s"] == 0

    pf_resp = client.get("/tier0/paper-farm")
    assert pf_resp.status_code == 200
    pf_rows = pf_resp.json()
    assert len(pf_rows) >= 1
    _denied(pf_rows[0])
    assert pf_rows[0]["max_rpm"] == 1000
    assert pf_rows[0]["used_rpm_60s"] == 0


def test_sanitize_tier1_obj_and_endpoint_redact_underscore_prefixed_uuid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_uuid = "12345678-1234-5678-1234-567812345678"
    cleaned = main._sanitize_tier1_obj(
        {
            "status_note": f"order_{sample_uuid}",
            "wrapped": f"prefix_{sample_uuid}_suffix",
            "long_hex_value": f"a{sample_uuid}",
        }
    )
    assert cleaned["status_note"] == "order_[REDACTED_UUID]"
    assert cleaned["wrapped"] == "prefix_[REDACTED_UUID]_suffix"
    assert sample_uuid not in json.dumps(
        {"status_note": cleaned["status_note"], "wrapped": cleaned["wrapped"]}
    )
    assert cleaned["long_hex_value"] == f"a{sample_uuid}"

    manifest_dir, live_dir = _setup_dirs(tmp_path, monkeypatch)
    (manifest_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": _fresh_ts(),
                "active_session": "OVERNIGHT",
                "open_orders": [],
                "open_positions": [
                    {
                        "symbol": "SOXL",
                        "side": "LONG",
                        "qty": 1,
                        "avg_entry_price": 38.45,
                        "protected_shares": 0,
                        "unprotected_shares": 1,
                        "supervision_mode": f"order_{sample_uuid}",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": _fresh_ts(),
                "environment": "LIVE",
                "paper_only": False,
                "session": "OVERNIGHT",
                "complete": True,
                "orders_unreadable_accounts": [],
                "share_protection_table": [],
            }
        ),
        encoding="utf-8",
    )
    client = TestClient(main.app)
    resp = client.get("/tier0/finos-live-tier1")
    assert resp.status_code == 200
    body_text = json.dumps(resp.json())
    assert sample_uuid not in body_text
    _denied(resp.json()["rowData"][0])
    assert "order_[REDACTED_UUID]" in json.dumps(main.live_account_tier1_telemetry())


def test_rpm_and_multifeed_conviction_widget_and_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_dir, live_dir = _setup_dirs(tmp_path, monkeypatch)
    (manifest_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": _fresh_ts(),
                "active_session": "PRE_MARKET",
                "paper_only": True,
                "live_execution_enabled": False,
                "rate_budget_live_rpm": {
                    "per_account": {
                        "ALPACA_PA1": {
                            "lane_id": "L1_ORB_BURST",
                            "used_rpm_60s": 55,
                            "max_rpm": 1000,
                            "utilization_pct": 5.5,
                            "dynamic_ratchet_cadence_secs": 0.35,
                            "counters": {
                                "gain_protect_exits": 4,
                                "fast_sell_reentries": 2,
                            },
                        },
                        "ALPACA_PA2": {
                            "lane_id": "L2_STRUCTURAL_TREND",
                            "used_rpm_60s": 44,
                            "max_rpm": 1000,
                            "utilization_pct": 4.4,
                        },
                        "ALPACA_PA3": {
                            "lane_id": "L3_AVWAP_TIGHT_LOCK",
                            "used_rpm_60s": 57,
                            "max_rpm": 1000,
                            "utilization_pct": 5.7,
                        },
                    }
                },
                "data_plane": {"rest_polls": 174},
                "entry_hold": {
                    "held": True,
                    "cause": "PROTECTION_GAP",
                    "positions": ["ALPACA_PA1:ANT"],
                    "holds_total": 42,
                },
                "paper_lane_assignments": {"candidates": {"AEHL": {"account": "ALPACA_PA1"}}},
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": _fresh_ts(),
                "active_session": "PRE_MARKET",
                "paper_only": True,
                "live_execution_enabled": False,
                "rate_budget_live_rpm": {
                    "per_account": {
                        "ALPACA_LIVE1": {
                            "lane_id": "LV1_LOSSLESS_TRAIL",
                            "used_rpm_60s": 51,
                            "max_rpm": 1000,
                            "utilization_pct": 5.1,
                            "counters": {
                                "gain_protect_exits": 1,
                                "fast_sell_reentries": 1,
                            },
                        },
                    }
                },
                "dynamic_ratchet_cadence_secs": {"ALPACA_LIVE1": 0.4},
                "data_plane": {"rest_polls": 209},
                "entry_hold": {"held": False, "cause": "CLEAR", "holds_total": 49},
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "paper_farm_live_auto_entry_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": _fresh_ts(),
                "status": "OK",
                "session": "PRE_MARKET",
                "scan_rows": 15,
                "unusual_vol_count": 15,
                "darkpool_hits_count": 4,
                "macro_regime": {"regime_label": "BULL", "regime_substate": "RISK_ON_EXPANSION"},
                "accounts": {
                    "ALPACA_PA1": {"venue_profile": "L1_ORB_BURST", "rate_limit_rpm": 1000},
                    "ALPACA_PA2": {"venue_profile": "L2_STRUCTURAL_TREND", "rate_limit_rpm": 1000},
                    "ALPACA_PA3": {"venue_profile": "L3_AVWAP_TIGHT_LOCK", "rate_limit_rpm": 1000},
                },
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "1000rpm_lossless_workflow_manifest.json").write_text(
        json.dumps(
            {
                "feeds": {
                    "delta_status": "CONVERGED",
                    "delta_bps": 1.25,
                    "sip": {"active_in_session": True},
                    "boats": {"active_in_session": False},
                }
            }
        ),
        encoding="utf-8",
    )

    assert "tier0_rpm_and_multifeed_conviction" in main.WIDGETS
    client = TestClient(main.app)
    resp = client.get("/tier0/rpm-and-multifeed-conviction")
    assert resp.status_code == 200
    rows = {row["account"]: row for row in resp.json()}
    assert set(rows) == {"ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3", "IBKR_DU_4002", "ALPACA_LIVE1"}
    assert rows["ALPACA_PA1"]["used_rpm_60s"] == 55
    assert rows["ALPACA_PA1"]["utilization_pct"] == 5.5
    assert rows["ALPACA_PA1"]["rest_polls"] == 174
    assert rows["ALPACA_PA1"]["entry_hold"] is True
    assert "PA1" in rows["ALPACA_PA1"]["handbook_variant"]
    assert rows["ALPACA_PA2"]["entry_hold"] is False
    assert "PA2" in rows["ALPACA_PA2"]["handbook_variant"]
    assert "PA3" in rows["ALPACA_PA3"]["handbook_variant"]
    assert rows["ALPACA_PA1"]["observer_status"] == "OK"
    assert rows["ALPACA_PA1"]["observer_age_secs"] <= 180
    assert rows["ALPACA_PA1"]["conviction_regime"] == "BULL / RISK_ON_EXPANSION"
    assert rows["ALPACA_PA1"]["multi_feed_delta_status"] == "CONVERGED"
    assert rows["ALPACA_LIVE1"]["rest_polls"] == 209
    assert rows["ALPACA_LIVE1"]["used_rpm_60s"] == 51
    assert rows["ALPACA_LIVE1"]["live_execution_enabled"] is False
    assert rows["ALPACA_LIVE1"]["gain_protect_exits_total"] == 1
    assert rows["ALPACA_LIVE1"]["fast_sell_reentries_total"] == 1
    assert rows["ALPACA_LIVE1"]["dynamic_ratchet_cadence_secs"] == 0.4
    assert rows["ALPACA_PA1"]["gain_protect_exits_total"] == 4
    assert rows["ALPACA_PA1"]["fast_sell_reentries_total"] == 2
    assert rows["ALPACA_PA1"]["dynamic_ratchet_cadence_secs"] == 0.35
    assert rows["ALPACA_PA1"]["exit_reserve_rpm_remaining"] == 100
    assert rows["ALPACA_PA1"]["mtf_sync_state"] == "UNAVAILABLE"

    # Graceful empty-state fallback when MTF & performance manifests are absent
    mtf_empty = client.get("/tier0/multi-interval-sota-decisions")
    assert mtf_empty.status_code == 200
    assert mtf_empty.json() == []

    # Populate MTF decision manifest + FIFO performance + 60s RPM breakdown
    (manifest_dir / "multi_interval_sota_decision_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.multi-interval-sota-decision.v1",
                "market_indicator_mtf_sync": {
                    "mtf_sync_state": "PULLBACK_LONG_DIP",
                    "long_bias_score": 0.78,
                    "short_bias_score": 0.14,
                },
                "symbol_mtf_decisions": {
                    "NVDA": {
                        "symbol": "NVDA",
                        "mtf_alignment_score": 0.85,
                        "recommended_side": "LONG",
                        "decisive_confidence_score": 91.5,
                        "confidence_tier": "DECISIVE_TIER_S",
                        "decisive_setup_mode": "MTF_CONFIDENT_MOVER_LONG",
                        "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
                        "recommended_cash_alloc_pct": 0.2,
                        "disarm_reasons": [],
                        "historical_context": {
                            "historical_sharpe": 2.4,
                            "historical_win_rate": 0.62,
                            "calibrated_min_trailing_pct": 0.0085,
                        },
                    },
                    "THIN": {
                        "symbol": "THIN",
                        "mtf_alignment_score": 0.42,
                        "recommended_side": "NONE",
                        "decisive_confidence_score": 48.0,
                        "confidence_tier": "DISARMED_FALSE_ALARM",
                        "decisive_setup_mode": "DISARMED_FALSE_ALARM",
                        "symbol_quality_tier": "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
                        "recommended_cash_alloc_pct": 0.0,
                        "disarm_reasons": ["WIDE_SPREAD_THIN", "MTF_LOW_CONFIDENCE_DISARMED"],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(
            {
                "rpm_activity_breakdown_60s": {
                    "entries_60s": 4,
                    "exits_60s": 2,
                    "stop_ratchets_60s": 18,
                    "entry_repegs_60s": 3,
                    "nbbo_keepalive_polls_60s": 11,
                },
                "per_lane": {
                    "ALPACA_PA1": {
                        "roundtrips": 3,
                        "realized_pnl_usd": 240.5,
                        "win_rate": 0.6667,
                        "profit_factor": 2.5,
                    }
                },
                "per_symbol_roundtrip_pnl": {
                    "NVDA": {
                        "symbol": "NVDA",
                        "roundtrips": 3,
                        "win_count": 2,
                        "loss_count": 1,
                        "win_rate": 0.6667,
                        "realized_pnl_usd": 240.5,
                    }
                },
                "live_1share_performance": {
                    "roundtrips": 1,
                    "win_count": 1,
                    "loss_count": 0,
                    "win_rate": 1.0,
                    "realized_pnl_usd": 1.25,
                },
            }
        ),
        encoding="utf-8",
    )
    assert "tier0_multi_interval_sota_decisions" in main.WIDGETS
    r2 = client.get("/tier0/rpm-and-multifeed-conviction")
    assert r2.status_code == 200
    rows2 = {row["account"]: row for row in r2.json()}
    assert rows2["ALPACA_PA1"]["stop_ratchets_60s"] == 18
    assert rows2["ALPACA_PA1"]["roundtrips"] == 3
    assert rows2["ALPACA_PA1"]["realized_pnl_usd"] == 240.5
    assert rows2["ALPACA_PA1"]["mtf_sync_state"] == "PULLBACK_LONG_DIP"
    assert rows2["ALPACA_LIVE1"]["realized_pnl_usd"] == 1.25

    auto_path = manifest_dir / "paper_farm_live_auto_entry_status.json"
    valid = json.loads(auto_path.read_text())
    for field, value in (
        ("status", None),
        ("unusual_vol_count", -9),
        ("darkpool_hits_count", True),
    ):
        partial = valid | {field: value}
        if value is None:
            del partial[field]
        auto_path.write_text(json.dumps(partial))
        row = main.rpm_and_multifeed_conviction()[0]
        assert row["observer_status"] == "UNKNOWN"
        assert all(
            row[k] is None for k in ("scan_rows", "unusual_vol_count", "darkpool_hits_count")
        )

    mtf_resp = client.get("/tier0/multi-interval-sota-decisions")
    assert mtf_resp.status_code == 200
    mtf_rows = {row["symbol"]: row for row in mtf_resp.json()}
    assert mtf_rows["NVDA"]["row_kind"] == "MTF_AND_FIFO"
    assert mtf_rows["NVDA"]["realized_pnl_usd"] == 240.5
    assert mtf_rows["NVDA"]["mtf_alignment_score"] == 0.85
    assert mtf_rows["NVDA"]["decisive_confidence_score"] == 91.5
    assert mtf_rows["NVDA"]["decisive_setup_mode"] == "MTF_CONFIDENT_MOVER_LONG"
    assert mtf_rows["NVDA"]["symbol_quality_tier"] == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    assert mtf_rows["NVDA"]["recommended_cash_alloc_pct"] == 0.2
    assert mtf_rows["NVDA"]["disarmed_false_alarms_count"] == 1
    assert mtf_rows["THIN"]["decisive_setup_mode"] == "DISARMED_FALSE_ALARM"
    assert "WIDE_SPREAD_THIN" in mtf_rows["THIN"]["disarm_reasons"]
    assert mtf_rows["ALPACA_LIVE1"]["row_kind"] == "LIVE_1SHARE_ATTRIBUTION"
    assert mtf_rows["ALPACA_LIVE1"]["realized_pnl_usd"] == 1.25


def test_tv_ecosystem_convergence_widget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    manifest_dir, _ = _setup_dirs(tmp_path, monkeypatch)
    tv_pack = manifest_dir / "tv_sota_pack"
    tv_pack.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(main, "TV_PACK_DIR", tv_pack)

    assert "tier0_first_hint_unusual_volume" in main.WIDGETS
    assert "tier0_tv_ecosystem_convergence" in main.WIDGETS
    client = TestClient(main.app)

    (tv_pack / "tv_upstream_sota_convergence_manifest.json").write_text(
        json.dumps(
            {
                "official_tradingview_upstreams": {
                    "tradingview_official_mcp": {
                        "status": "OAUTH_HOSTED_ZERO_CDP",
                        "tools_count": 38,
                    }
                },
                "mcp_parity": {
                    "local_mcp_parity": {
                        "nautilus_engine": {"tools_count": 11},
                        "pinescript_mcp": {"valid_functions": 48},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tv_pack / "tv_alert_and_screener_blueprints.json").write_text(
        json.dumps(
            {
                "disarmed_false_alarms_count": 3,
                "tv_alert_v1_templates": [{"id": "t1"}, {"id": "t2"}],
                "pine_screener_plot_flags": [{"id": "s1"}],
                "tradingview_layouts": [{"id": "l1"}],
                "native_tv_order_panel_presets": [{"id": "p1"}],
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "multi_interval_sota_decision_manifest.json").write_text(
        json.dumps(
            {
                "market_indicator_mtf_sync": {"mtf_sync_state": "PULLBACK_LONG_DIP"},
                "disarmed_false_alarms_count": 3,
                "symbol_mtf_decisions": {
                    "NVDA": {
                        "symbol": "NVDA",
                        "decisive_confidence_score": 89.5,
                        "confidence_tier": "DECISIVE_TIER_S",
                        "decisive_setup_mode": "MTF_CONFIDENT_MOVER_LONG",
                        "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
                        "recommended_cash_alloc_pct": 0.2,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tv_pack / "staged_tv_presets.json").write_text(
        json.dumps({"presets": [{"symbol": "SOXL", "semi_auto_confirmed": False}]}),
        encoding="utf-8",
    )

    from tests.tv_pack_fixtures import complete_pack

    assert main.tv_staged_presets()[0]["status"] == "UNAVAILABLE"
    assert main.tv_ecosystem_convergence()[0]["status"] == "UNAVAILABLE"
    complete_pack(tv_pack)
    conv_resp = client.get("/tier0/tv-ecosystem-convergence")
    assert conv_resp.status_code == 200
    conv_rows = {r["component"]: r for r in conv_resp.json()}
    assert conv_rows["NAUTILUS_ENGINE_MCP"]["count"] == 11
    assert conv_rows["OPENBB_COCKPIT"]["count"] == 32
    assert conv_rows["TV_ALERT_AND_SCREENER_BLUEPRINTS"]["count"] == 2
    assert conv_rows["STAGED_TV_PRESETS"]["count"] == 1
    assert conv_rows["DECISIVE_MTF_DISARMER"]["count"] == 1
    assert conv_rows["DECISIVE_MTF_DISARMER"]["decisive_confidence_score"] == 89.5
    assert conv_rows["DECISIVE_MTF_DISARMER"]["decisive_setup_mode"] == "MTF_CONFIDENT_MOVER_LONG"
    assert (
        conv_rows["DECISIVE_MTF_DISARMER"]["symbol_quality_tier"] == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    )
    assert conv_rows["DECISIVE_MTF_DISARMER"]["recommended_cash_alloc_pct"] == 0.2
    assert conv_rows["DECISIVE_MTF_DISARMER"]["disarmed_false_alarms_count"] == 3
    assert all(r["firewall_verified"] is True for r in conv_rows.values())
    assert all(r["live_execution_enabled"] is False for r in conv_rows.values())

    # Only the list requires a healthy pack to include staged_scan_presets.json.
    # Preview and submit verify each preset's proof independently of the pack.
    from functools import partial
    from types import SimpleNamespace
    from unittest.mock import Mock

    from tests import test_live_tiers as tiers
    from tests.test_tv_automation import _valid_alert

    from tier0_sota.live import execution, paper_farm
    from tier0_sota.tv import bridge

    now = datetime(2026, 12, 9, 15, 1, tzinfo=UTC)
    listing = "/tier0/629b-paper-order/staged"
    for kind, reason in (
        ("good", None),
        ("bad", "PINE_PACK_MISMATCH"),
        ("stale", "STALE_PACK"),
        ("damaged", "JSONDecodeError"),
        ("failed", "REFRESH_FAILED"),
        ("missing", "PACK_MISSING"),
    ):
        with subtests.test(pack=kind), monkeypatch.context() as local:
            root = tmp_path / kind
            folder = root / "tv_sota_pack"
            folder.mkdir(parents=True)
            local.setattr(main, "MANIFEST_DIR", root)
            local.setattr(main, "TV_PACK_DIR", folder)
            local.setattr(main, "_FINOS_629B_PREVIEW_CACHE", {})
            local.setattr(main, "_FINOS_629B_LATEST_PREVIEW_BY_ALERT", {})
            local.setattr(main, "_FINOS_629B_SUBMIT_RECEIPTS", {})
            if kind != "missing":
                complete_pack(folder)
                (folder / "tv_compounding_manifest.json").write_text(
                    json.dumps({"active_session": "RTH"})
                )
                if kind == "bad":
                    (folder / "foreign.pine").write_text("retired")
                elif kind == "stale":
                    complete_pack(folder, datetime.now(UTC) - timedelta(minutes=10))
                elif kind == "damaged":
                    (folder / "finos_tv_cockpit.json").write_text("{")
                elif kind == "failed":
                    (folder / "tv_mcp_sync_receipt.json").write_text('{"error":"REFRESH_FAILED"}')
            (placeholder,) = client.get(listing).json()
            assert placeholder["alert_id"] == "MARKET_CLOSED_STANDBY"
            assert placeholder["session"] == ("RTH" if kind == "good" else "UNKNOWN")
            assert placeholder["session"] in placeholder["data_source"]
            with subtests.test(empty=kind):
                assert placeholder["qty"] is None and placeholder["trigger_price"] is None
                assert placeholder["stop_price"] is None
                assert placeholder["reason"] == reason
                assert "0 active" not in placeholder["data_source"]

            local.setattr(main, "datetime", Mock(wraps=datetime, now=Mock(return_value=now)))
            manual_path = folder / "staged_tv_presets.json"
            scan_path = folder / "staged_scan_presets.json"
            staged = []
            for symbol, path, origin, minutes in (
                ("NVDA", manual_path, bridge.PresetOrigin.MANUAL_SCAN, 2),
                ("MSFT", manual_path, bridge.PresetOrigin.SCAN, 1),
                ("AMD", scan_path, bridge.PresetOrigin.SCAN, 0),
            ):
                staged_at = now - timedelta(minutes=minutes)
                preset = bridge.stage_tv_alert_preset(
                    _valid_alert(
                        symbol=symbol,
                        venue="ALPACA",
                        session="RTH",
                        order_type="STOP_MARKET",
                        limit_collar_bps=0.0,
                        data_source="alpaca_sip",
                        ts_utc_ms=int(staged_at.timestamp() * 1000),
                    ),
                    venue="ALPACA",
                    origin=origin,
                    scan_snapshot={},
                    staged_path=path,
                    now_utc=staged_at,
                )
                proof = json.loads(path.read_text())["preset_contracts_by_alert_id"][
                    preset["alert_id"]
                ]
                assert proof["origin"] == origin.value
                staged.append(preset)
            manual, colocated, scan = staged
            scan_doc = json.loads(scan_path.read_text())
            scan_doc["presets"].append(dict(manual, symbol="DUP"))
            scan_path.write_text(json.dumps(scan_doc))
            rows = client.get(listing).json()
            expected = [
                (colocated["alert_id"], "MSFT", colocated["staged_at_utc"]),
                (manual["alert_id"], "NVDA", manual["staged_at_utc"]),
            ]
            if reason is None:
                expected.insert(0, (scan["alert_id"], "AMD", scan["staged_at_utc"]))
            assert [
                (row["alert_id"], row["symbol"], row["staged_at_utc"]) for row in rows
            ] == expected
            for row in rows:
                assert row["available"] is (reason is None) and row["reason"] == reason
                assert (row["age_secs"] is None) is (kind in {"missing", "failed"})
                assert row["submit_status"] == "STAGED_AWAITING_PREVIEW"
                preview = client.post(
                    "/tier0/629b-paper-order/preview",
                    json={"alert_id": row["alert_id"], "qty": 1, "dry_run": True},
                )
                assert preview.status_code == 200 and preview.json()["broker_calls"] == 0
            main._FINOS_629B_SUBMIT_RECEIPTS[manual["alert_id"]] = {"status": "SUBMITTED"}
            reviewed = client.get(listing).json()
            assert [row["submit_status"] for row in reviewed] == (
                ["PREVIEWED", "SUBMITTED"] if reason else ["PREVIEWED", "PREVIEWED", "SUBMITTED"]
            )
            assert all(row["preview_active"] and "preview_token" not in row for row in reviewed)
            if kind == "bad":
                sims = tiers._paper_sims()
                farm = paper_farm.PaperFarmCoordinator(root, alpaca_clients=sims)
                local.setattr(execution, "verify_paper_environment", lambda: None)
                local.setattr(execution, "PaperFarmCoordinator", Mock(return_value=farm))
                local.setattr(
                    execution.ExtremeMoverScanner,
                    "from_env",
                    lambda: SimpleNamespace(data_client=tiers._FreshQuotes(now)),
                )
                local.setattr(
                    execution,
                    "submit_confirmed_tv_preset_paper",
                    partial(execution.submit_confirmed_tv_preset_paper, now_utc=now),
                )
                local.setattr(main, "_FINOS_629B_CONSUMED_EXPIRY", {})
                for preset in staged:
                    order = {"alert_id": preset["alert_id"], "qty": 1, "dry_run": True}
                    preview = client.post("/tier0/629b-paper-order/preview", json=order)
                    assert (
                        preview.status_code == 200 and preview.json()["symbol"] == preset["symbol"]
                    )
                    confirmation = {
                        **order,
                        "confirm_paper_only": True,
                        "human_confirm_phrase": "CONFIRM PAPER ORDER",
                        "preview_token": preview.json()["preview_token"],
                    }
                    # Revoking just this row's proof invalidates both steps.
                    source = scan_path if preset is scan else manual_path
                    original = source.read_bytes()
                    invalid = json.loads(original)
                    del invalid["preset_contracts_by_alert_id"][preset["alert_id"]]
                    source.write_text(json.dumps(invalid))
                    for step, payload in (("preview", order), ("submit", confirmation)):
                        refused = client.post(f"/tier0/629b-paper-order/{step}", json=payload)
                        assert (
                            refused.status_code == 403
                            and "display only" in refused.json()["detail"]
                        )
                    source.write_bytes(original)
                    submit = client.post("/tier0/629b-paper-order/submit", json=confirmation)
                    assert submit.status_code == 200, submit.text
                    assert submit.json()["receipt"] == {
                        "status": "DRY_RUN_VERIFIED",
                        "preset_sha256": preview.json()["preset_sha256"],
                    }
                assert not any(sim.mutating_call_count for sim in sims.values())
            if reason:
                assert (
                    client.get("/tier0/tv-half-auto-tickets").json()[0]["status"] == "UNAVAILABLE"
                )


def test_adr0043_catalyst_schedule_widgets_and_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    manifest_dir, _live_dir = _setup_dirs(tmp_path, monkeypatch)
    (manifest_dir / "finos_catalyst_schedule.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.finos-catalyst-schedule.v1",
                "as_of_ns": 1790899199999999999,
                "metadata": {
                    "unreadable_time_count": 0,
                    "unreadable_items_count": 0,
                    "fda_catalysts_unavailable": 0,
                    "fda_catalysts_unreadable_count": 0,
                },
                "prewall_enforced": True,
                "category_counts": {"FDA_CATALYST": 1},
                "openbb_rows": [
                    {
                        "event_id": "EVT_FDA_BIOT",
                        "symbol": "BIOT",
                        "sector": "2834",
                        "category": "FDA_CATALYST",
                        "sub_type": "PDUFA_ADCOM",
                        "title": "BIOT AdCom 11-2",
                        "scheduled_date_utc": "2026-11-02T14:00:00+00:00",
                        "known_at_ns": 1790800000000000000,
                        "direction": "LONG",
                        "impact_score": 94.0,
                        "binary_risk_flag": True,
                        "citation_id": "cit_openfda",
                    }
                ],
                "lwc_markers": [
                    {"event_id": "EVT_FDA_BIOT", "time": 1793628000, "text": "BIOT: PDUFA_ADCOM"}
                ],
                "incentive_factors": [
                    {
                        "symbol": "BIOT",
                        "long_incentive_score": "94.00",
                        "short_incentive_score": "0.00",
                        "net_directional_bias": "0.9400",
                        "auto_leverage_multiplier_cap": "1.25",
                        "binary_event_haircut": "0.2000",
                        "event_blackout_active": True,
                        "trailing_tightness_mult": "1.25",
                        "archetype_hint": "EARLY_EP_MOMENTUM_BURST",
                        "active_event_ids": ["EVT_FDA_BIOT"],
                        "citation_ids": ["cit_openfda"],
                    }
                ],
                "research_insights": [
                    {
                        "insight_id": "ins_1",
                        "rag_index_name": "tier0-catalyst-intelligence",
                        "models_used": ["deterministic-pit-baseline"],
                        "confidence": 0.9,
                        "synthesized_brief": "BIOT AdCom 11-2 EP catalyst.",
                        "cited_event_ids": ["EVT_FDA_BIOT"],
                        "citation_ids": ["cit_openfda"],
                    }
                ],
                "upstream_citations": [
                    {
                        "citation_id": "cit_openfda",
                        "source_repo_or_api": "FDA/openFDA",
                        "spdx_license": "CC0-1.0",
                        "retrieved_at_utc": "2026-10-10T00:00:00Z",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    client = TestClient(main.app)
    widgets_resp = client.get("/widgets.json")
    assert widgets_resp.status_code == 200
    widgets = widgets_resp.json()
    assert len(widgets) == 32
    for wid in (
        "tier0_catalyst_timeline_lwc",
        "tier0_catalyst_schedule",
        "tier0_catalyst_incentive_factors",
        "tier0_catalyst_research_insights",
        "tier0_catalyst_grafana_iframe",
    ):
        assert wid in widgets
        assert widgets[wid]["type"] in {"aggrid-table", "iframe", "catalyst-timeline"}
    assert widgets["tier0_catalyst_timeline_lwc"]["type"] == "catalyst-timeline"
    assert widgets["tier0_catalyst_timeline_lwc"]["endpoint"] == "tier0/catalyst-schedule/full"

    full_resp = client.get("/tier0/catalyst-schedule/full")
    assert full_resp.status_code == 200
    assert full_resp.json()["schema_version"] == "tier0.finos-catalyst-schedule.v1"
    assert full_resp.json()["lwc_markers"][0]["time"] == 1793628000

    sched_resp = client.get("/tier0/catalyst-schedule", params={"category": "FDA_CATALYST"})
    assert sched_resp.status_code == 200
    assert len(sched_resp.json()) == 1
    assert sched_resp.json()[0]["source_repo_or_api"] == "FDA/openFDA"

    fac_resp = client.get("/tier0/catalyst-incentive-factors")
    assert fac_resp.status_code == 200
    assert fac_resp.json()[0]["symbol"] == "BIOT"

    ins_resp = client.get("/tier0/catalyst-research-insights")
    assert ins_resp.status_code == 200
    assert ins_resp.json()[0]["osi_licenses"] == "CC0-1.0"
    path = manifest_dir / "finos_catalyst_schedule.json"
    original = path.read_text()
    with subtests.test("filtered"):
        response = client.get("/tier0/catalyst-schedule?category=SEC_FILING")
        assert response.json() == []
        assert response.headers["X-Catalyst-Status"] == "empty"
        assert "category" in response.headers["X-Catalyst-Reason"]
    with subtests.test("symbol-less"):
        doc = json.loads(original)
        doc["openbb_rows"][0]["symbol"] = None
        doc["research_insights"] = doc["incentive_factors"] = []
        path.write_text(json.dumps(doc))
        for table in ("incentive-factors", "research-insights"):
            response = client.get(f"/tier0/catalyst-{table}")
            assert response.json() == []
            assert response.headers["X-Catalyst-Status"] == "empty"
            assert response.headers["X-Catalyst-Reason"]
    with subtests.test("full headers"):
        assert full_resp.headers["X-Catalyst-Status"] == full_resp.json()["summary"]["status"]
        assert full_resp.headers["X-Catalyst-Reason"] == full_resp.json()["summary"]["reason"]

    from tier0_sota.catalyst_research import CatalystResearchSynthesisV1
    from tier0_sota.live import performance

    sealed = 1790899200000000000
    with subtests.test("ISO timestamp in research synthesis"):
        doc = json.loads(original)
        synthesis = CatalystResearchSynthesisV1(
            as_of_ns=doc["as_of_ns"],
            query="BIOT",
            models_used=("offline",),
            synthesized_brief="Filed 2026-10-05T14:00:00+00:00",
            confidence=None,
        )
        doc["research_insights"] = [synthesis.model_dump(mode="json")]
        path.write_text(json.dumps(doc))
        assert main.get_catalyst_schedule_full()["summary"]["status"] == "unavailable"
    with subtests.test("ISO timestamp in matching event IDs"):
        path.write_text(original.replace("EVT_FDA_BIOT", "EVT_BIOT_2026-10-05T14:00:00Z"))
        assert main.get_catalyst_schedule_full()["summary"]["status"] == "unavailable"
    with subtests.test("letter suffix"):
        path.write_text(original.replace("BIOT AdCom 11-2", "BIOT 2026-10-05B"))
        assert main.get_catalyst_schedule_full()["openbb_rows"][0]["title"] == "BIOT 2026-10-05B"
    with subtests.test("sealed date in matching event IDs"):
        path.write_text(original.replace("EVT_FDA_BIOT", "EVT_SEC_TEST_8-K_2026-10-10"))
        assert main.get_catalyst_schedule_full()["summary"]["status"] == "unavailable"
    for table, key, value in [
        ("research_insights", "observed_at_utc", "2026-10-05T14:00:00+00:00"),
        ("research_insights", "synthesized_brief", "Filed 2026-10-05T14:00:00Z"),
        ("openbb_rows", "title", "Filed 2026-10-05T14:00:00Z"),
        ("lwc_markers", "text", "BIOT: 2026-10-05T14:00:00Z"),
        ("openbb_rows", "title", "Filed 2026-10-05T14"),
        ("openbb_rows", "title", "Oct filing (2026-10-02)"),
        ("openbb_rows", "title", "ACME NDA 2026/10/05 approval"),
        ("openbb_rows", "title", "ACME NDA 2026_10_05 approval"),
        ("openbb_rows", "event_id", "EVT_2026-10-15"),
        ("lwc_markers", "event_id", "EVT_UNKNOWN"),
        ("lwc_markers", "event_id", None),
        ("openbb_rows", "metadata", {"links": ["SEC_2026_10_03"]}),
        ("openbb_rows", "category", None),
        ("openbb_rows", "direction", []),
        ("lwc_markers", "text", "BIOT: 2026-10-10"),
        ("research_insights", "synthesized_brief", "2026-10-14"),
        ("research_insights", "cited_event_ids", ["unknown"]),
        ("incentive_factors", "active_event_ids", ["unknown"]),
        ("incentive_factors", "symbol", None),
        ("incentive_factors", "archetype_hint", ["bad"]),
        ("incentive_factors", "auto_leverage_multiplier_cap", None),
        ("incentive_factors", "auto_leverage_multiplier_cap", "NaN"),
        ("incentive_factors", "auto_leverage_multiplier_cap", True),
        *(
            (table, key, sealed)
            for table in ("incentive_factors", "research_insights")
            for key in ("known_at_ns", "as_of_ns")
        ),
    ]:
        with subtests.test(table, field=key, value=value):
            doc = json.loads(original)
            if value is None:
                del doc[table][0][key]
            else:
                doc[table][0][key] = value
            path.write_text(json.dumps(doc))
            full = main.get_catalyst_schedule_full()
            assert full["summary"]["status"] == "unavailable" and "BIOT" not in json.dumps(full)
            _, prom = performance.export_prometheus_metrics({"catalyst_schedule": doc})
            assert not any(line.startswith("tier0_catalyst_") for line in prom.splitlines())

    for case in (
        "missing",
        "old",
        "as_of",
        "scheduled",
        "known",
        "marker",
        "empty",
        "counts",
        "orphan",
        "marker only",
    ):
        with subtests.test(case):
            doc = json.loads(original)
            if case == "old":
                del doc["metadata"]
            elif case == "as_of":
                doc["as_of_ns"] = sealed
            elif case == "counts":
                doc["category_counts"]["FDA_CATALYST"] = -1
            elif case == "orphan":
                doc["openbb_rows"] = []
            elif case == "marker only":
                doc["openbb_rows"] = doc["incentive_factors"] = doc["research_insights"] = []
                doc["category_counts"] = {}
            elif case == "scheduled":
                doc["openbb_rows"][0]["scheduled_date_utc"] = "2026-10-02T00:00:00Z"
            elif case == "known":
                doc["openbb_rows"][0]["known_at_ns"] = 1790899200000000000
            elif case == "marker":
                doc["lwc_markers"][0]["time"] = 1792072800
            elif case == "empty":
                for key, value in doc.items():
                    if isinstance(value, list):
                        doc[key] = []
                doc["category_counts"] = {}
                for name in (
                    "ipo_events",
                    "sec_symbols",
                    "sec_filings",
                    "incentive_calendar",
                    "alfred_macro_vintages",
                ):
                    doc["metadata"][f"{name}_unavailable"] = 0
                    doc["metadata"][f"{name}_unreadable_count"] = 0
            if case == "missing":
                path.unlink()
            else:
                path.write_text(json.dumps(doc))
            refused = main.get_catalyst_schedule_full()
            assert "BIOT" not in json.dumps(refused)
            expected = {"missing": "No catalyst export file", "empty": "No events"}.get(
                case, "Refused"
            )
            assert refused["summary"]["reason"].startswith(expected)
            assert refused["as_of_ns"] == (doc["as_of_ns"] if case == "empty" else None)
            full_response = client.get("/tier0/catalyst-schedule/full")
            assert full_response.headers["X-Catalyst-Reason"].startswith(expected)
            assert full_response.headers["X-Catalyst-Status"] == refused["summary"]["status"]
            if case == "empty":
                assert refused["summary"]["status"] == "empty"
                assert refused["prewall_enforced"] is True
            else:
                assert refused["summary"]["status"] == "unavailable"
                assert refused["prewall_enforced"] is None
            for endpoint in ("schedule", "incentive-factors", "research-insights"):
                response = client.get(f"/tier0/catalyst-{endpoint}")
                assert response.json() == []
                assert response.headers["X-Catalyst-Reason"].startswith(expected)
            assert main.get_catalyst_schedule() == []
            assert main.get_catalyst_incentive_factors() == []
            assert main.get_catalyst_research_insights() == []
    _assert_no_forbidden_keys(
        [sched_resp.json(), fac_resp.json(), ins_resp.json(), client.get("/apps.json").json()]
    )


def _apply_finos_livegrid_frame(
    state: dict[str, dict[str, Any]], frame: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Stock FINOS ag-grid@2.3.0 aggrid-livegrid reducer (snapshot/upsert/remove)."""
    op = frame.get("op")
    if op == "snapshot":
        return {str(r["id"]): dict(r) for r in frame.get("rows", []) if r.get("id")}
    if op == "upsert":
        nxt = dict(state)
        for r in frame.get("rows", []):
            if r.get("id"):
                nxt[str(r["id"])] = dict(r)
        return nxt
    if op == "remove":
        nxt = dict(state)
        for rid in frame.get("ids", []):
            nxt.pop(str(rid), None)
        return nxt
    raise AssertionError(f"Unexpected FINOS livegrid frame op: {frame!r}")


class _LoopbackResp2PubSubServer:
    """Minimal in-process RESP2 pub/sub server on 127.0.0.1:0 for deterministic Valkey tests."""

    def __init__(self) -> None:
        import queue
        import socket
        import threading

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self._sock.settimeout(0.05)
        self.port: int = int(self._sock.getsockname()[1])
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._subs: dict[str, list[socket.socket]] = {}
        self._subscribed_event = threading.Event()
        self._clients: list[socket.socket] = []
        self._errors: queue.Queue[Exception] = queue.Queue()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    @staticmethod
    def _encode_array(parts: list[str | int]) -> bytes:
        chunks = [f"*{len(parts)}\r\n".encode()]
        for part in parts:
            if isinstance(part, int):
                chunks.append(f":{part}\r\n".encode())
            else:
                raw = part.encode("utf-8")
                chunks.append(f"${len(raw)}\r\n".encode() + raw + b"\r\n")
        return b"".join(chunks)

    def _serve(self) -> None:
        import threading

        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            conn.settimeout(0.2)
            with self._lock:
                self._clients.append(conn)
            threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

    def _handle_client(self, conn: Any) -> None:
        buf = b""
        try:
            while not self._stop.is_set():
                try:
                    chunk = conn.recv(4096)
                except TimeoutError:
                    continue
                if not chunk:
                    break
                buf += chunk
                while buf.startswith(b"*"):
                    lines = buf.split(b"\r\n")
                    try:
                        count = int(lines[0][1:])
                    except ValueError:
                        buf = b""
                        break
                    needed_lines = 1 + count * 2
                    if len(lines) < needed_lines + 1:
                        break
                    args = [lines[2 + i * 2].decode("utf-8") for i in range(count)]
                    buf = b"\r\n".join(lines[needed_lines:])
                    if args and args[0].upper() == "SUBSCRIBE" and len(args) >= 2:
                        channel = args[1]
                        with self._lock:
                            self._subs.setdefault(channel, []).append(conn)
                        conn.sendall(self._encode_array(["subscribe", channel, 1]))
                        self._subscribed_event.set()
        except OSError:
            pass
        finally:
            with self._lock:
                for conns in self._subs.values():
                    if conn in conns:
                        conns.remove(conn)
            with contextlib.suppress(OSError):
                conn.close()

    def wait_subscribed(self, timeout: float = 3.0) -> bool:
        return self._subscribed_event.wait(timeout=timeout)

    def publish(self, channel: str, payload: Any) -> int:
        raw = payload if isinstance(payload, str) else json.dumps(payload)
        wire = self._encode_array(["message", channel, raw])
        delivered = 0
        with self._lock:
            targets = list(self._subs.get(channel, []))
        for conn in targets:
            try:
                conn.sendall(wire)
                delivered += 1
            except OSError:
                pass
        return delivered

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            clients = list(self._clients)
        for conn in clients:
            with contextlib.suppress(OSError):
                conn.close()
        with contextlib.suppress(OSError):
            self._sock.close()
        self._thread.join(timeout=1.0)


def test_ws_finos_live_movers_rejects_delayed_reordered_valkey_scans_and_preserves_partials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 631 (0f09bc30): Delayed Valkey scans never corrupt membership or stamp old rows."""
    movers_support.isolate(monkeypatch, tmp_path)
    manifest_dir, _live_dir = _setup_dirs(tmp_path, monkeypatch)
    monkeypatch.setenv("TIER0_VALKEY_ENABLED", "1")
    broker = _LoopbackResp2PubSubServer()
    monkeypatch.setattr(main, "VALKEY_HOST", "127.0.0.1")
    monkeypatch.setattr(main, "VALKEY_PORT", broker.port)

    t1 = _fresh_ts(-3.0)
    t2 = _fresh_ts(-1.5)
    t3 = _fresh_ts(-0.5)

    def _write_movers_and_ranking(
        rows: list[dict[str, Any]], *, scan_ts: str, scan_id: str
    ) -> None:
        atomic_write_json(
            manifest_dir / "live_whole_market_movers_manifest.json",
            movers_support.scanner(rows, scan_ts),
            allow_nan=False,
        )
        atomic_write_json(
            manifest_dir / "grand_market_ranking_manifest.json",
            {
                "schema_version": "tier0.grand-market-ranking.v1",
                "scan_id": scan_id,
                "as_of_utc": scan_ts,
                "ranked_symbols": rows,
            },
            allow_nan=False,
        )
        atomic_write_json(
            manifest_dir / main.TERMINAL_FEED_MANIFEST_FILENAME,
            movers_support.terminal([row["symbol"] for row in rows], scan_ts),
            allow_nan=False,
        )

    row_nvda_t1 = {
        "symbol": "NVDA",
        "session": "RTH",
        "last_price": 140.0,
        "prior_close": 135.0,
        "session_move_pct": 3.7,
        "score": 88.0,
    }
    row_tsla_t1 = {
        "symbol": "TSLA",
        "session": "RTH",
        "last_price": 250.0,
        "prior_close": 240.0,
        "session_move_pct": 4.17,
        "score": 85.0,
    }
    row_nvda_t2 = {
        "symbol": "NVDA",
        "session": "RTH",
        "last_price": 142.5,
        "prior_close": 135.0,
        "session_move_pct": 5.56,
        "score": 91.0,
    }
    row_aapl_t2 = {
        "symbol": "AAPL",
        "session": "RTH",
        "last_price": 228.0,
        "prior_close": 220.0,
        "session_move_pct": 3.64,
        "score": 87.0,
    }

    _write_movers_and_ranking([row_nvda_t1, row_tsla_t1], scan_ts=t1, scan_id="scan-631-t1")

    client = TestClient(main.app)

    def _http_state() -> tuple[dict[str, dict[str, Any]], set[str]]:
        resp = client.get("/tier0/finos-live-movers")
        assert resp.status_code == 200
        body = resp.json()
        col_fields = {c["field"] for c in body["columnDefs"]}
        assert {"generation_hash", "ranking_status", "feed_status"}.issubset(col_fields)
        return {str(r["id"]): r for r in body["rowData"]}, col_fields

    try:
        http_t1, _ = _http_state()
        assert set(http_t1) == {"NVDA", "TSLA"}
        gen_t1 = http_t1["NVDA"]["generation_hash"]
        assert gen_t1

        with client.websocket_connect("/ws/finos_live_movers") as ws:
            # 1. Initial snapshot matches HTTP identically
            snap = ws.receive_json()
            assert snap["op"] == "snapshot"
            stock_state = _apply_finos_livegrid_frame({}, snap)
            assert set(stock_state) == set(http_t1) == {"NVDA", "TSLA"}
            assert all(r["generation_hash"] == gen_t1 for r in stock_state.values())
            assert all(
                r["ranking_status"] == http_t1[k]["ranking_status"] for k, r in stock_state.items()
            )
            assert all(
                r["feed_status"] == http_t1[k]["feed_status"] for k, r in stock_state.items()
            )

            assert broker.wait_subscribed(timeout=3.0), "Valkey loop failed to subscribe"

            # 2. File membership swap: {NVDA, TSLA} -> {NVDA, AAPL}
            _write_movers_and_ranking([row_nvda_t2, row_aapl_t2], scan_ts=t2, scan_id="scan-631-t2")
            http_t2, _ = _http_state()
            gen_t2 = http_t2["NVDA"]["generation_hash"]
            assert gen_t2 != gen_t1
            assert set(http_t2) == {"NVDA", "AAPL"}

            assert broker.publish("tier0:live:movers", {"event": "manifest_updated"}) == 1
            f_rem = ws.receive_json()
            f_ups = ws.receive_json()
            assert f_rem == {"op": "remove", "ids": ["TSLA"]}
            assert f_ups["op"] == "upsert"
            stock_state = _apply_finos_livegrid_frame(stock_state, f_rem)
            stock_state = _apply_finos_livegrid_frame(stock_state, f_ups)
            assert set(stock_state) == set(http_t2) == {"NVDA", "AAPL"}
            assert all(r["generation_hash"] == gen_t2 for r in stock_state.values())

            # 3. Event wakeup for unchanged current file + delayed/reordered original full scans
            #    (tagged old timestamp, tagged old generation_hash, tagged old scan_id,
            #     untagged dict, untagged raw list, and delayed remove of current member)
            broker.publish("tier0:live:movers", {"event": "manifest_updated"})
            broker.publish(
                "tier0:live:movers",
                {
                    "generated_at_utc": t1,
                    "full_market_top_movers": [row_nvda_t1, row_tsla_t1],
                },
            )
            broker.publish(
                "tier0:live:movers",
                {
                    "generation_hash": gen_t1,
                    "rows": [row_nvda_t1, row_tsla_t1],
                },
            )
            broker.publish(
                "tier0:live:movers",
                {
                    "scan_id": "scan-631-t1",
                    "entries": [row_nvda_t1, row_tsla_t1],
                },
            )
            broker.publish(
                "tier0:live:movers",
                {"full_market_top_movers": [row_nvda_t1, row_tsla_t1]},
            )
            broker.publish("tier0:live:movers", [row_nvda_t1, row_tsla_t1])
            broker.publish("tier0:live:movers", {"op": "remove", "ids": ["AAPL"]})

            # 4. Legitimate partial quote/price update for current-generation member NVDA
            #    Acts as FIFO TCP barrier proving ZERO delayed frames corrupted the stream!
            broker.publish(
                "tier0:live:movers",
                {"symbol": "NVDA", "last_price": 151.25, "session_move_pct": 12.04},
            )
            f_partial = ws.receive_json()
            assert f_partial["op"] == "upsert"
            assert [r["id"] for r in f_partial["rows"]] == ["NVDA"]
            stock_state = _apply_finos_livegrid_frame(stock_state, f_partial)
            assert set(stock_state) == set(http_t2) == {"NVDA", "AAPL"}
            assert "TSLA" not in stock_state
            assert stock_state["NVDA"]["last_price"] == 151.25
            # A partial quote cannot supply an unattested prior close or session move.
            assert stock_state["NVDA"]["session_move_pct"] == "UNAVAILABLE"
            assert stock_state["NVDA"]["prior_close"] == "UNAVAILABLE"
            assert stock_state["NVDA"]["generation_hash"] == gen_t2
            assert stock_state["NVDA"]["ranking_status"] == http_t2["NVDA"]["ranking_status"]
            assert stock_state["NVDA"]["feed_status"] == http_t2["NVDA"]["feed_status"]

            # 5. Stale/departed partial updates + delayed tagged full scan after partial must NOT
            #    reintroduce TSLA or overwrite NVDA's live partial price
            broker.publish("tier0:live:movers", {"symbol": "TSLA", "last_price": 265.0})
            broker.publish(
                "tier0:live:movers",
                {"symbol": "NVDA", "last_price": 99.0, "generation_hash": gen_t1},
            )
            broker.publish(
                "tier0:live:movers",
                {"symbol": "NVDA", "last_price": 98.0, "generated_at_utc": t1},
            )
            broker.publish(
                "tier0:live:movers",
                {"generated_at_utc": t1, "full_market_top_movers": [row_nvda_t1, row_tsla_t1]},
            )
            # FIFO barrier: legitimate partial update for AAPL
            broker.publish("tier0:live:movers", {"symbol": "AAPL", "last_price": 231.5})
            f_partial2 = ws.receive_json()
            assert f_partial2["op"] == "upsert"
            assert [r["id"] for r in f_partial2["rows"]] == ["AAPL"]
            stock_state = _apply_finos_livegrid_frame(stock_state, f_partial2)
            assert set(stock_state) == set(http_t2) == {"NVDA", "AAPL"}
            assert stock_state["NVDA"]["last_price"] == 151.25
            assert stock_state["AAPL"]["last_price"] == 231.5
            assert stock_state["AAPL"]["generation_hash"] == gen_t2

            # 6. An unusable generation retires all current prices, preserving stale evidence.
            _write_movers_and_ranking([], scan_ts=t3, scan_id="scan-631-empty")
            http_empty, _ = _http_state()
            assert set(http_empty) == {"UNAVAILABLE", "AAPL", "NVDA"}
            broker.publish("tier0:live:movers", {"event": "manifest_updated"})
            stock_state = _apply_finos_livegrid_frame(stock_state, ws.receive_json())
            assert stock_state.keys() == http_empty.keys()
            assert stock_state["NVDA"]["feed_status"] == "STALE"
            assert stock_state["NVDA"]["last_price"] == "UNAVAILABLE"
            assert stock_state["NVDA"]["generation_hash"] == gen_t2
            assert stock_state["NVDA"]["source_status"] == "UNKNOWN"

            # Delayed scans and partials cannot restore current membership.
            broker.publish(
                "tier0:live:movers",
                {"full_market_top_movers": [row_nvda_t1, row_tsla_t1]},
            )
            broker.publish("tier0:live:movers", {"symbol": "NVDA", "last_price": 160.0})

        # 7. Reconnect retains identities but cannot revive a current price.
        with client.websocket_connect("/ws/finos_live_movers") as ws_re:
            snap_empty = ws_re.receive_json()
            assert snap_empty["op"] == "snapshot"
            stock_re = _apply_finos_livegrid_frame({}, snap_empty)
            assert stock_re.keys() == http_empty.keys()
            assert stock_re["UNAVAILABLE"]["feed_status"] == "UNAVAILABLE"
            assert stock_re["NVDA"]["feed_status"] == "STALE"
            assert stock_re["NVDA"]["last_price"] == "UNAVAILABLE"

        # 8. Direct _normalize_valkey_rows defense-in-depth check on movers channel
        _write_movers_and_ranking([row_nvda_t2, row_aapl_t2], scan_ts=t2, scan_id="scan-631-t2")
        assert (
            main._normalize_valkey_rows(
                json.dumps(
                    {"generated_at_utc": t1, "full_market_top_movers": [row_nvda_t1, row_tsla_t1]}
                ),
                channel="tier0:live:movers",
                row_id_col="symbol",
                sanitize_tier1=False,
            )
            == []
        )
        assert (
            main._normalize_valkey_rows(
                json.dumps({"symbol": "TSLA", "last_price": 265.0}),
                channel="tier0:live:movers",
                row_id_col="symbol",
                sanitize_tier1=False,
            )
            == []
        )
        partial_norm = main._normalize_valkey_rows(
            json.dumps({"symbol": "NVDA", "last_price": 152.0}),
            channel="tier0:live:movers",
            row_id_col="symbol",
            sanitize_tier1=False,
        )
        assert len(partial_norm) == 1
        assert partial_norm[0]["symbol"] == "NVDA"
        assert partial_norm[0]["last_price"] == 152.0
        assert partial_norm[0]["generation_hash"] == gen_t2
    finally:
        broker.close()


def test_p1_3_ws_movers_retains_partial_quote_across_idle_watcher_ticks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sentinel 638 P1-3: Idle watcher ticks retain accepted partial quotes until replaced."""
    import time

    movers_support.isolate(monkeypatch, tmp_path)
    manifest_dir, _live_dir = _setup_dirs(tmp_path, monkeypatch)
    monkeypatch.setenv("TIER0_VALKEY_ENABLED", "1")
    broker = _LoopbackResp2PubSubServer()
    monkeypatch.setattr(main, "VALKEY_HOST", "127.0.0.1")
    monkeypatch.setattr(main, "VALKEY_PORT", broker.port)

    # Speed up idle watcher cadence strictly for this test so multiple idle re-evaluations run fast
    orig_stream = main._stream_finos_aggrid_ws

    async def _fast_idle_stream(*args: Any, **kwargs: Any) -> None:
        kwargs["poll_seconds"] = 0.02
        kwargs["idle_reval_seconds"] = 0.06
        await orig_stream(*args, **kwargs)

    monkeypatch.setattr(main, "_stream_finos_aggrid_ws", _fast_idle_stream)

    t1 = _fresh_ts(-0.2)
    t2 = _fresh_ts(-0.05)

    def _write_disk(nvda_price: float, aapl_price: float, *, scan_ts: str, scan_id: str) -> None:
        rows = [
            {
                "symbol": "NVDA",
                "session": "RTH",
                "last_price": nvda_price,
                "prior_close": 95.0,
                "session_move_pct": round((nvda_price - 95.0) / 95.0 * 100.0, 2),
                "score": 90.0,
            },
            {
                "symbol": "AAPL",
                "session": "RTH",
                "last_price": aapl_price,
                "prior_close": 200.0,
                "session_move_pct": round((aapl_price - 200.0) / 200.0 * 100.0, 2),
                "score": 85.0,
            },
        ]
        atomic_write_json(
            manifest_dir / "live_whole_market_movers_manifest.json",
            movers_support.scanner(rows, scan_ts),
            allow_nan=False,
        )
        atomic_write_json(
            manifest_dir / "grand_market_ranking_manifest.json",
            {
                "schema_version": "tier0.grand-market-ranking.v1",
                "scan_id": scan_id,
                "as_of_utc": scan_ts,
                "ranked_symbols": rows,
            },
            allow_nan=False,
        )
        atomic_write_json(
            manifest_dir / main.TERMINAL_FEED_MANIFEST_FILENAME,
            movers_support.terminal(["NVDA", "AAPL"], scan_ts),
            allow_nan=False,
        )

    _write_disk(100.0, 200.0, scan_ts=t1, scan_id="scan-p1-3-t1")
    client = TestClient(main.app)

    try:
        with client.websocket_connect("/ws/finos_live_movers") as ws:
            snap = ws.receive_json()
            assert snap["op"] == "snapshot"
            state = _apply_finos_livegrid_frame({}, snap)
            assert state["NVDA"]["last_price"] == 100.0
            gen_t1 = state["NVDA"]["generation_hash"]

            assert broker.wait_subscribed(timeout=3.0)

            # 1. Accept current-generation partial quote update: NVDA 100.0 -> 110.0
            assert (
                broker.publish(
                    "tier0:live:movers",
                    {"symbol": "NVDA", "last_price": 110.0, "session_move_pct": 15.79},
                )
                == 1
            )
            f_up = ws.receive_json()
            assert f_up["op"] == "upsert"
            state = _apply_finos_livegrid_frame(state, f_up)
            assert state["NVDA"]["last_price"] == 110.0
            assert state["NVDA"]["generation_hash"] == gen_t1

            # 2. Wait across >= 4 idle watcher re-evaluation intervals (~0.30s >> 0.06s)
            #    while neither manifest nor generation changed.
            time.sleep(0.30)

            # 3. Publish FIFO barrier partial for AAPL; if any idle tick had emitted a revert
            #    of NVDA 110 -> 100, it would arrive BEFORE this AAPL frame!
            assert broker.publish("tier0:live:movers", {"symbol": "AAPL", "last_price": 205.5}) == 1
            f_barrier = ws.receive_json()
            assert f_barrier["op"] == "upsert"
            assert [r["id"] for r in f_barrier["rows"]] == ["AAPL"]
            state = _apply_finos_livegrid_frame(state, f_barrier)
            assert state["NVDA"]["last_price"] == 110.0
            assert state["AAPL"]["last_price"] == 205.5

            # 4. Authoritative disk manifest replacement supersedes retained partial overlay
            _write_disk(125.0, 210.0, scan_ts=t2, scan_id="scan-p1-3-t2")
            f_auth = ws.receive_json()
            assert f_auth["op"] == "upsert"
            state = _apply_finos_livegrid_frame(state, f_auth)
            assert state["NVDA"]["last_price"] == 125.0
            assert state["AAPL"]["last_price"] == 210.0
            assert state["NVDA"]["generation_hash"] != gen_t1
    finally:
        broker.close()


# Item 629. Each scenario starts with a coherent observer, supervisor and broker view.
_PAPER_VIEWS = ("paper-farm", "paper-farm-status", "finos-live-positions")
_IB = "IBKR_DU_4002"
_PA = "ALPACA_PA1"
_LIVE = "ALPACA_LIVE1"


@pytest.fixture
def evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    _set_clock(monkeypatch, _RTH)
    movers_support.isolate(monkeypatch, tmp_path)
    paper, live = _setup_dirs(tmp_path, monkeypatch)
    monkeypatch.setattr(main, "TV_PACK_DIR", tmp_path / "tv")
    monkeypatch.setenv("TIER0_VALKEY_ENABLED", "0")
    stamp = _fresh_ts()
    paths: dict[str, Path] = {}

    def put(name: str, root: Path, filename: str, **data: Any) -> None:
        paths[name] = root / (filename + ".json")
        data.setdefault("generated_at_utc", stamp)
        paths[name].write_text(json.dumps(data))

    pos = dict(symbol="TEST", side="LONG", qty=3)
    put(
        "observer",
        paper,
        "live_account_tier1_telemetry_manifest",
        schema_version="tier0.live-account-tier1-telemetry.v1",
        active_session="RTH",
        open_orders=[],
        open_positions=[
            dict(
                **pos,
                protected_shares=3,
                unprotected_shares=0,
                existing_stops_rule_612_compliant=True,
            )
        ],
    )
    lanes = [_PA, "ALPACA_PA2", "ALPACA_PA3", _IB]
    put(
        "auto",
        paper,
        "paper_farm_live_auto_entry_status",
        session="RTH",
        accounts={acct: {"ready": True} for acct in lanes},
    )
    put(
        "perf",
        paper,
        "paper_farm_live_performance_manifest",
        per_lane={
            acct: dict(
                open_positions_count=int(acct == _PA),
                open_positions=["TEST"] if acct == _PA else [],
            )
            for acct in lanes
        },
    )
    put(
        "ibkr",
        paper,
        "ibkr_du_4002_live_automation_status",
        account_alias=_IB,
        account_id="DU4002",
        ready=True,
        tcp_reachable=True,
        native_covered_shares=0,
        enforceable_managed_covered_shares=0,
        unprotected_shares_count=0,
    )
    scan = movers_support.scanner([{"symbol": "TEST", "last_price": 11}], stamp)
    put("movers", paper, "live_whole_market_movers_manifest", **scan)
    put(
        "feed",
        paper,
        Path(main.TERMINAL_FEED_MANIFEST_FILENAME).stem,
        **movers_support.terminal(["TEST"], stamp),
    )
    put(
        "ranking",
        paper,
        "grand_market_ranking_manifest",
        schema_version=GRAND_MARKET_RANKING_SCHEMA,
        scan_code_digest=movers_support.DIGEST,
        scan_id=build_scan_id(stamp, movers_support.DIGEST),
        as_of_utc=stamp,
        paper_only=True,
        live_execution_enabled=False,
        risk_kernel_sha256=RISK_KERNEL_SHA256,
        universe_scanned=11,
        top_candidates=scan["full_market_top_movers"],
        disarmed_symbols=[],
        disarmed_candidates=[],
    )
    put("live_feed", live, Path(main.TERMINAL_FEED_MANIFEST_FILENAME).stem, symbols={})
    for plane, root, acct in (("paper", paper, _PA), ("live", live, _LIVE)):
        row = dict(
            **pos,
            account=acct,
            whole_shares=3,
            resting_stop_shares=3,
            natively_protected_shares=3,
            synthetically_supervised_shares=0,
            unprotected_shares_count=0,
            fractional_unprotected_qty="0",
            orders_readable=True,
            mode="NATIVE_BROKER_STOP",
        )
        put(
            plane,
            root,
            "lossless_coverage_manifest",
            schema_version="tier0.lossless-coverage.v1",
            environment=plane.upper(),
            paper_only=plane == "paper",
            session="RTH",
            complete=True,
            orders_unreadable_accounts=[],
            accounts_not_read=[],
            inputs_hash="current",
            all_shares_protected=True,
            unprotected_shares_count=0,
            fractional_unprotected_qty="0",
            share_protection_table=[row],
        )
        put(
            plane + "_exec",
            root,
            "paper_farm_execution_status",
            paper_only=plane == "paper",
            status="SUPERVISING",
            active_session="RTH",
            active_positions=[dict(**pos, account=acct)],
        )
    return paths


def _change(path: Path, **values: Any) -> None:
    # Keep atomic_write_json's allow_nan=True default: test_629_observer_gap_invalid writes
    # float("inf") through _change to exercise the fail-closed TELEMETRY_INVALID_JSON path.
    atomic_write_json(path, {**json.loads(path.read_text(encoding="utf-8")), **values})


def _display(route: str, account: str = _PA) -> dict[str, Any]:
    body = TestClient(main.app).get("/tier0/" + route).json()
    rows = body["rowData"] if isinstance(body, dict) else body
    if route not in _PAPER_VIEWS:
        return rows[0]
    return next(
        row
        for row in rows
        if row["account"] == account and row.get("row_kind", "ACCOUNT_SUMMARY") == "ACCOUNT_SUMMARY"
    )


def _denied(row: dict[str, Any]) -> None:
    assert row.get("advisory_status", row.get("status")) == "UNAVAILABLE"
    assert row["protection_reason"]
    assert row.get("lossless_unprotected_shares") is None
    assert row.get("unprotected_shares") is None
    assert row.get("existing_stops_rule_612_compliant") is None
    assert row.get("side") != "FLAT" and "FLAT" not in row.get("symbol", "")
    assert not row.get("ready")


@pytest.mark.parametrize("route", ["finos-live-tier1", *_PAPER_VIEWS])
def test_629_control(evidence, route):
    row = _display(route)
    if route == "finos-live-tier1":
        assert row["advisory_status"] == "OK_24X5_PROTECTED"
        assert row["unprotected_shares"] == 0
    else:
        assert row["open_positions"] == 1 and row["ready"]
        assert _display(route, _IB)["ready"]


@pytest.mark.parametrize(
    "source", ["observer", "live", "live_exec", "paper", "paper_exec", "perf", "auto", "ibkr"]
)
@pytest.mark.parametrize(
    "damage", ["missing", "permission", "syntax", "shape", "stale", "encoding"]
)
def test_629_inputs(evidence, source, damage):
    path = evidence[source]
    if damage == "missing":
        path.unlink()
    elif damage == "permission":
        path.chmod(0)
    elif damage == "stale":
        _change(path, generated_at_utc=_fresh_ts(-500))
    else:
        path.write_bytes({"syntax": b"{", "shape": b"[]", "encoding": bytes([255])}[damage])
    if source in ("observer", "live", "live_exec"):
        _denied(_display("finos-live-tier1"))
    else:
        for route in _PAPER_VIEWS:
            _denied(_display(route, _IB if source == "ibkr" else _PA))


@pytest.mark.parametrize("plane", ["live", "paper"])
@pytest.mark.parametrize(
    "fault",
    [
        "nested_type",
        "nested_id",
        "nested_hash",
        "nested_count",
        "nested_gap",
        "session",
        "closed",
        "guard",
        "heartbeat",
        "price",
        "read",
        "unread",
        "orders",
        "accounts",
        "mode",
        "reason",
        "duplicate",
        "opposite",
        "resting",
        "zero",
        "huge",
        "nan",
        "exec_side",
        "exec_zero",
        "aggregate",
        "fraction",
        "rows",
        "fraction_rows",
        "flag",
    ],
)
def test_629_reconcile(evidence, plane, fault):
    path = evidence[plane]
    exe = evidence[plane + "_exec"]
    data = json.loads(path.read_text())
    row = data["share_protection_table"][0]
    if fault.startswith("nested"):
        nested = dict(
            complete=True,
            all_shares_protected=True,
            unprotected_shares_count=0,
            generated_at_utc=data["generated_at_utc"],
            inputs_hash="current",
            manifest=path.name,
        )
        nested.update(
            {
                "nested_id": {"manifest": "foreign"},
                "nested_hash": {"inputs_hash": "other"},
                "nested_count": {"unprotected_shares_count": False},
                "nested_gap": {"unprotected_shares_count": 1},
            }.get(fault, {})
        )
        _change(exe, lossless_coverage=None if fault == "nested_type" else nested)
    elif fault.startswith("exec"):
        pos = json.loads(exe.read_text())["active_positions"][0]
        pos.update({"side": "SHORT"} if fault == "exec_side" else {"qty": 0})
        _change(exe, active_positions=[pos])
    elif fault in ("duplicate", "opposite"):
        data["share_protection_table"].append(
            {**row, "side": "SHORT" if fault == "opposite" else "LONG"}
        )
    else:
        data.update(
            {
                "session": {"session": "OVERNIGHT"},
                "closed": {"session": "CLOSED"},
                "unread": {"orders_unreadable_accounts": [row["account"]]},
                "orders": {"orders_unreadable_accounts": None},
                "accounts": {"accounts_not_read": None},
                "aggregate": {"unprotected_shares_count": 1, "all_shares_protected": False},
                "fraction": {"fractional_unprotected_qty": "0.25", "all_shares_protected": False},
                "flag": {"all_shares_protected": False},
            }.get(fault, {})
        )
        row.update(
            {
                "guard": {"protection_fault_code": "STALE"},
                "heartbeat": {"guard_heartbeat_age_secs": 61},
                "price": {"guard_price_age_secs": -1},
                "read": {"orders_readable": False},
                "mode": {"mode": "UNPROTECTED:READ"},
                "reason": {"unprotected_reason": "FAULT"},
                "resting": {"resting_stop_shares": 4},
                "zero": {"whole_shares": 0},
                "huge": {"qty": "1e5000"},
                "nan": {"qty": float("nan")},
                "rows": {
                    "natively_protected_shares": 2,
                    "unprotected_shares_count": 1,
                    "mode": "NATIVE_PARTIAL",
                },
                "fraction_rows": {"fractional_unprotected_qty": "0.25", "qty": 3.25},
            }.get(fault, {})
        )
    path.write_text(json.dumps(data))
    for route in ("finos-live-tier1",) if plane == "live" else _PAPER_VIEWS:
        view = _display(route)
        _denied(view)
        if fault in ("rows", "fraction_rows", "aggregate", "fraction"):
            assert view["adverse_unprotected_shares"] == (0.25 if "fraction" in fault else 1)


@pytest.mark.parametrize(
    "fields",
    [
        {"ready": 1},
        {"tcp_reachable": False},
        {"account_alias": "OTHER"},
        {"account_id": "OTHER"},
        {"native_covered_shares": 1},
        {"enforceable_managed_covered_shares": 1},
        {"unprotected_shares_count": 1},
    ],
)
def test_629_ibkr(evidence, fields):
    _change(evidence["ibkr"], **fields)
    for route in _PAPER_VIEWS:
        _denied(_display(route, _IB))
        assert _display(route, _PA)["ready"]


@pytest.mark.parametrize(
    "count,names", [(0, []), ("1.0", ["TEST"]), (1, ["OTHER"]), (1, None), (2, ["TEST", "TEST"])]
)
def test_629_disagreement(evidence, count, names):
    path = evidence["perf"]
    data = json.loads(path.read_text())
    data["per_lane"][_PA].update(open_positions_count=count, open_positions=names)
    path.write_text(json.dumps(data))
    for route in _PAPER_VIEWS:
        _denied(_display(route))


@pytest.mark.parametrize("key", ["alpaca_pa1", " ALPACA_PA1 ", _LIVE, "UNKNOWN", "IBKR_DU_9999"])
def test_629_foreign(evidence, key):
    path = evidence["auto"]
    data = json.loads(path.read_text())
    data["accounts"][key] = {"ready": True}
    path.write_text(json.dumps(data))
    for route in _PAPER_VIEWS:
        body = TestClient(main.app).get("/tier0/" + route).json()
        assert key not in {
            r["account"] for r in (body["rowData"] if isinstance(body, dict) else body)
        }
        if key.strip().upper() == _PA:
            _denied(_display(route))


@pytest.mark.parametrize("mode", ["json", "parquet", "trailing"])
def test_629_raw(evidence, mode):
    evidence["observer"].unlink()
    if mode == "parquet":
        import duckdb

        with duckdb.connect(config={"threads": 1}) as db:
            db.execute(
                "COPY (SELECT 'TEST' AS symbol, 0 AS live_tier1_unprotected_shares) "
                "TO ? (FORMAT parquet)",
                [str(main.MANIFEST_DIR / "persymbol_unified_summary.parquet")],
            )
    route = (
        "persymbol-trailing-live-protection"
        if mode == "trailing"
        else "persymbol-unified-scorecard"
    )
    row = _display(route + "?symbol=TEST")
    assert (
        row[
            {
                "json": "live_unprot_shares",
                "parquet": "live_tier1_unprotected_shares",
                "trailing": "live_unprotected",
            }[mode]
        ]
        is None
    )
    assert row["telemetry_protection_certified"] is False and row["protection_reason"]


async def _assert_no_movers_frame(
    paths: tuple[Path, ...], initial: dict[str, Any], signature: tuple[str, ...]
) -> None:
    """Drive one real watcher evaluation at the frozen clock, then inspect its output queue."""
    stop = asyncio.Event()
    wake = asyncio.Event()
    wake.set()
    loop = asyncio.get_running_loop()
    frames: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def snapshot() -> list[dict[str, Any]]:
        rows = main.finos_live_movers()["rowData"]
        loop.call_soon_threadsafe(stop.set)
        return rows

    async with asyncio.timeout(5):
        await main._manifest_mtime_watcher(
            paths,
            snapshot,
            "symbol",
            {initial["id"]: main._row_diff_fingerprint(initial)},
            frames,
            initial_sig=signature,
            authoritative_watch_paths=paths[:2],
            wake_event=wake,
            stop_event=stop,
        )
    assert stop.is_set()
    with pytest.raises(asyncio.QueueEmpty):
        frames.get_nowait()


def _watch_movers(evidence: dict[str, Path], source: str) -> None:
    """A watched symbol carries market evidence only, never account protection."""
    paths = tuple(evidence[name] for name in ("movers", "ranking", "feed"))
    path = evidence[source]
    with TestClient(main.app).websocket_connect("/ws/finos_live_movers") as ws:
        frame = ws.receive_json()
        assert frame["op"] == "snapshot"
        (initial,) = frame["rows"]
        assert initial["id"] == initial["symbol"] == "TEST"
        assert initial["source_age_s"] == initial["feed_age_s"] == 3
        assert initial["feed_status"] == "CURRENT" and initial["last_price"] == 11
        assert "protection_reason" not in initial
        signature = main._stat_signature(paths)
        path.chmod(0)
        if path not in paths:
            # An unreadable trading file cannot invalidate the public market projection.
            assert main._stat_signature(paths) == signature
            asyncio.run(_assert_no_movers_frame(paths, initial, signature))
            row = main.finos_live_movers()["rowData"][0]
            assert row["id"] == "TEST" and row["feed_status"] == "CURRENT"
            assert row["last_price"] == 11 and "protection_reason" not in row
            path.chmod(0o600)
            return
        assert main._stat_signature(paths) != signature
        notify_terminal_feed_updated(path)
        change = ws.receive_json()
        assert change["op"] == "upsert"
        rows = {row["id"]: row for row in change["rows"]}
        assert set(rows) == {"UNAVAILABLE", "TEST"}
        assert rows["UNAVAILABLE"]["feed_status"] == "UNAVAILABLE"
        assert not any(row["feed_status"] == "CURRENT" for row in rows.values())
        assert rows["TEST"]["generation_hash"] == initial["generation_hash"]
        assert rows["TEST"]["source_age_s"] == 3 and rows["TEST"]["feed_status"] == "STALE"
        for row in rows.values():
            assert row["source_status"] == "UNKNOWN" and "PermissionError" in row["drop_reason"]
            assert row["rank"] == row["last_price"] == "UNAVAILABLE"
            assert "protection_reason" not in row and "account" not in row
            assert row["display_only"] and not row["order_eligible"]
        path.chmod(0o600)
        notify_terminal_feed_updated(path)
        restored = ws.receive_json()
        assert restored["op"] == "snapshot"
        (current,) = restored["rows"]
        assert current["id"] == "TEST" and current["feed_status"] == "CURRENT"
        assert current["source_status"] == "AVAILABLE" and current["last_price"] == 11
        assert "protection_reason" not in current


@pytest.mark.parametrize(
    "stream,source",
    [
        ("tier1", "observer"),
        ("tier1", "live"),
        ("tier1", "live_exec"),
        ("positions", "auto"),
        ("positions", "ibkr"),
        ("positions", "perf"),
        ("positions", "paper"),
        ("positions", "paper_exec"),
        ("movers", "movers"),
        ("movers", "paper_exec"),
        ("movers", "paper"),
        ("movers", "ranking"),
        ("movers", "feed"),
        ("movers", "live_feed"),
    ],
)
def test_629_watch(evidence, stream, source, monkeypatch):
    serve = main._stream_finos_aggrid_ws

    async def bounded_stream(websocket: Any, **kwargs: Any) -> None:
        if stream == "movers":
            assert kwargs["watch_paths"] == tuple(
                evidence[k] for k in ("movers", "ranking", "feed")
            )
        async with asyncio.timeout(5) as deadline:
            await serve(websocket, **kwargs)
        # The stream handles cancellation during disconnect, so force the test channel closed.
        if deadline.expired():
            raise TimeoutError(f"Timed out watching {stream}/{source}")

    monkeypatch.setattr(main, "_stream_finos_aggrid_ws", bounded_stream)
    if stream == "movers":
        _watch_movers(evidence, source)
        return
    path = evidence[source]
    key = _IB if source == "ibkr" else _PA
    with TestClient(main.app).websocket_connect("/ws/finos_live_" + stream) as ws:
        initial = ws.receive_json()
        assert initial["op"] == "snapshot"
        assert all(not r.get("protection_reason") for r in initial["rows"])
        before = main._stat_signature((path,))
        path.chmod(0)
        assert main._stat_signature((path,)) != before
        change = ws.receive_json()
        target = next(r for r in change["rows"] if r.get("account", key) == key)
        assert target["protection_reason"]
        assert "UNAVAILABLE" in target.values()
        path.chmod(0o600)
        restored = ws.receive_json()
        assert any(
            not r.get("protection_reason") for r in restored["rows"] if r.get("account", key) == key
        )


@pytest.mark.parametrize(
    "fault",
    [
        "guard",
        "heartbeat",
        "price",
        "observer_session",
        "execution_session",
        "execution_row",
        "missing_age",
        "stopped",
    ],
)
def test_629_synthetic(evidence, fault, monkeypatch):
    _set_clock(monkeypatch, _OVERNIGHT)
    for source in ("live", "live_exec", "observer"):
        _change(evidence[source], generated_at_utc=_fresh_ts())
    path = evidence["live"]
    row = json.loads(path.read_text())["share_protection_table"][0]
    row.update(
        natively_protected_shares=0,
        resting_stop_shares=0,
        synthetically_supervised_shares=3,
        mode="SYNTHETIC_TICK_SUPERVISED",
        guard_price_age_secs=1,
        guard_heartbeat_age_secs=1,
    )
    _change(evidence["live_exec"], active_session="OVERNIGHT")
    _change(evidence["observer"], active_session="OVERNIGHT")
    _change(path, session="OVERNIGHT", share_protection_table=[row])
    assert _display("finos-live-tier1")["advisory_status"] == "SYNTHETIC_TICK_SUPERVISED"
    if fault == "observer_session":
        _change(evidence["observer"], active_session="RTH")
    elif fault == "execution_session":
        _change(evidence["live_exec"], active_session="RTH")
    elif fault == "execution_row":
        active = json.loads(evidence["live_exec"].read_text())["active_positions"]
        active[0]["active_session"] = "RTH"
        _change(evidence["live_exec"], active_positions=active)
    elif fault == "stopped":
        _change(evidence["live_exec"], status="STOPPED")
    else:
        row.update(
            {
                "guard": {"protection_fault_code": "STALE"},
                "heartbeat": {"guard_heartbeat_age_secs": 61},
                "price": {"guard_price_age_secs": False},
                "missing_age": {"guard_price_age_secs": None},
            }[fault]
        )
        _change(path, share_protection_table=[row])
    _denied(_display("finos-live-tier1"))


@pytest.mark.parametrize("fault", ["observer", "execution", "coverage", "count", "orders"])
def test_629_flat(evidence, fault):
    _change(evidence["observer"], open_positions=[])
    _change(evidence["live_exec"], active_positions=[])
    _change(evidence["live"], share_protection_table=[])
    assert _display("finos-live-tier1")["advisory_status"] == "FLAT_READ_ONLY"
    if fault == "observer":
        _change(evidence["observer"], live_open_positions_count=1)
    elif fault == "execution":
        evidence["live_exec"].unlink()
    elif fault == "count":
        _change(evidence["live_exec"], active_positions_count=1)
    elif fault == "orders":
        _change(evidence["live"], orders_unreadable_accounts=None)
    else:
        _change(evidence["live"], unprotected_shares_count=1)
    _denied(_display("finos-live-tier1"))


@pytest.mark.parametrize("source", ["live", "live_exec", "observer"])
@pytest.mark.parametrize("qty", [0, False, "-1", "1e-400", "Infinity", "3.01", 10**12 + 1])
def test_629_quantities(evidence, source, qty):
    path = evidence[source]
    data = json.loads(path.read_text())
    field = {
        "live": "share_protection_table",
        "live_exec": "active_positions",
        "observer": "open_positions",
    }[source]
    data[field][0]["qty"] = qty
    path.write_text(json.dumps(data))
    _denied(_display("finos-live-tier1"))


@pytest.mark.parametrize("source", ["observer", "live_exec", "paper_exec"])
def test_629_opposite_side(evidence, source):
    path = evidence[source]
    data = json.loads(path.read_text())
    rows = data["open_positions" if source == "observer" else "active_positions"]
    rows.append({**rows[0], "symbol": " test ", "side": "SHORT"})
    path.write_text(json.dumps(data))
    _denied(_display("paper-farm" if source == "paper_exec" else "finos-live-tier1"))


@pytest.mark.parametrize("plane", ["paper", "live"])
def test_629_adverse_recovery(evidence, plane):
    if plane == "live":
        positions = json.loads(evidence["observer"].read_text())["open_positions"]
        positions[0].update(protected_shares=1, unprotected_shares=2)
        _change(evidence["observer"], open_positions=positions)
    path = evidence[plane]
    row = json.loads(path.read_text())["share_protection_table"][0]
    row.update(natively_protected_shares=1, unprotected_shares_count=2, mode="NATIVE_PARTIAL")
    _change(
        path, share_protection_table=[row], all_shares_protected=False, unprotected_shares_count=2
    )
    route = "paper-farm" if plane == "paper" else "finos-live-tier1"
    field = "lossless_unprotected_shares" if plane == "paper" else "unprotected_shares"
    assert _display(route)[field] == 2
    evidence[plane + "_exec"].chmod(0)
    error = _display(route)
    _denied(error)
    assert error["adverse_unprotected_shares"] == 2
    evidence[plane + "_exec"].chmod(0o600)
    assert _display(route)[field] == 2


@pytest.mark.parametrize("stream", [False, True], ids=["rest", "ws"])
@pytest.mark.parametrize(
    "scenario,expected,reason",
    [
        ("missing_coverage", 3, "COVERAGE_MISSING"),
        ("missing_execution", 3, "EXECUTION_MISSING"),
        ("positions_only", 2.75, "COVERAGE_MISSING"),
        ("audit_only", 1.5, "COVERAGE_MISSING"),
        ("observer_larger", 3, "OBSERVER_COVERAGE_CONFLICT"),
        ("coverage_larger", 2, "OBSERVER_COVERAGE_CONFLICT"),
        ("protected", None, None),
    ],
)
def test_629_observer_gap(evidence, stream, scenario, expected, reason):
    observer = json.loads(evidence["observer"].read_text())
    position = observer["open_positions"][0]
    if scenario in ("observer_larger", "coverage_larger"):
        row = json.loads(evidence["live"].read_text())["share_protection_table"][0]
        row.update(natively_protected_shares=1, unprotected_shares_count=2, mode="NATIVE_PARTIAL")
        _change(
            evidence["live"],
            share_protection_table=[row],
            all_shares_protected=False,
            unprotected_shares_count=2,
        )
    elif scenario != "protected":
        evidence["live_exec" if scenario == "missing_execution" else "live"].unlink()

    if scenario == "positions_only":
        position.update(protected_shares=1, unprotected_shares=2)
        observer["open_positions"].append(
            dict(position, symbol="SECOND", protected_shares=2.25, unprotected_shares=0.75)
        )
    elif scenario == "audit_only":
        observer["lossless_coverage_audit"] = {"live_unprotected_shares_count": 1.5}
    else:
        gap = {"protected": 0, "coverage_larger": 1}.get(scenario, 3)
        observer.update(live_unprotected_shares_count=gap, all_live_shares_protected=gap == 0)
        position.update(protected_shares=3 - gap, unprotected_shares=gap)
        if scenario == "missing_execution":
            del position["unprotected_shares"]
    evidence["observer"].write_text(json.dumps(observer))

    if stream:
        with TestClient(main.app).websocket_connect("/ws/finos_live_tier1") as ws:
            rows = ws.receive_json()["rows"]
    else:
        rows = TestClient(main.app).get("/tier0/finos-live-tier1").json()["rowData"]
    assert rows
    for result in rows:
        assert result["protection_reason"] == reason
        if reason:
            _denied(result)
            assert result["protected_shares"] == 0
        else:
            assert result["advisory_status"] == "OK_24X5_PROTECTED"
        assert result["adverse_unprotected_shares"] == expected


@pytest.mark.parametrize(
    "value,reason",
    [
        (-1, "INVALID_QUANTITY"),
        (True, "INVALID_QUANTITY"),
        ("3", "OBSERVER_COVERAGE_CONFLICT"),
        (float("inf"), "TELEMETRY_INVALID_JSON"),
    ],
)
def test_629_observer_gap_invalid(evidence, value, reason):
    _change(evidence["observer"], live_unprotected_shares_count=value)
    result = _display("finos-live-tier1")
    _denied(result)
    assert result["protection_reason"] == reason
    assert result["adverse_unprotected_shares"] is None


def test_629_observer_gap_stream_update(evidence):
    evidence["live"].unlink()
    _change(evidence["observer"], live_unprotected_shares_count=1)
    with TestClient(main.app).websocket_connect("/ws/finos_live_tier1") as ws:
        initial = ws.receive_json()["rows"][0]
        _denied(initial)
        assert initial["adverse_unprotected_shares"] == 1
        _change(evidence["observer"], live_unprotected_shares_count=3)
        updated = ws.receive_json()["rows"][0]
        _denied(updated)
        assert updated["adverse_unprotected_shares"] == 3
        assert updated["protection_reason"] == initial["protection_reason"] == "COVERAGE_MISSING"


@pytest.mark.parametrize(
    "row_gap,total_gap",
    [(2, None), (2, 0), (0.25, 0), (0, 2), (0, 0.25), (0, 0)],
)
def test_629_observer_reconciliation(evidence, row_gap, total_gap):
    if total_gap == 2:
        # Coverage agrees with the adverse aggregate. Only the observer row disagrees.
        _publish_session(evidence, _RTH, "RTH", gap=2)
    path = evidence["observer"]
    doc = json.loads(path.read_text())
    doc["open_positions"][0].update(protected_shares=3 - row_gap, unprotected_shares=row_gap)
    if total_gap is not None:
        doc.update(live_unprotected_shares_count=total_gap, all_live_shares_protected=not total_gap)
    path.write_text(json.dumps(doc))
    with TestClient(main.app).websocket_connect("/ws/finos_live_tier1") as ws:
        for row in (_display("finos-live-tier1"), ws.receive_json()["rows"][0]):
            if row_gap or total_gap:
                _denied(row)
                assert row["protection_reason"] == "OBSERVER_SHARE_CONFLICT"
                assert row["adverse_unprotected_shares"] == max(row_gap, total_gap or 0)
            else:
                assert row["advisory_status"] == "OK_24X5_PROTECTED"
                assert row["adverse_unprotected_shares"] is None
                assert row.get("past_observer_gap") is None


def _publish_session(evidence, instant, session, gap=0):
    for name, path in evidence.items():
        doc = json.loads(path.read_text())
        doc["generated_at_utc"] = instant.isoformat()
        for key in ("session", "active_session"):
            if key in doc:
                doc[key] = session
        if name == "observer":
            doc.update(live_unprotected_shares_count=gap, all_live_shares_protected=not gap)
            doc["open_positions"][0].update(
                protected_shares=3 - gap,
                unprotected_shares=gap,
                extended_hours_protective_stop_shares=3 - gap,
            )
        if name in ("paper", "live"):
            doc.update(unprotected_shares_count=gap, all_shares_protected=not gap)
            doc["share_protection_table"][0].update(
                natively_protected_shares=3 - gap,
                unprotected_shares_count=gap,
                mode="NATIVE_PARTIAL" if gap else "NATIVE_BROKER_STOP",
            )
        # Match the observer publisher's replace semantics. Truncating a watched file can
        # enqueue TELEMETRY_INVALID_JSON before the completed session becomes visible.
        atomic_write_json(path, doc)


def test_629_session_rollover_atomic_publication(evidence):
    """A reader already holding the observer file must finish the prior generation."""
    path = evidence["observer"]
    before = path.read_bytes()
    with path.open("rb") as reader:
        _publish_session(evidence, _OVERNIGHT, "OVERNIGHT")
        assert reader.read() == before
    assert json.loads(path.read_bytes())["active_session"] == "OVERNIGHT"


@pytest.mark.parametrize("day,previous", [(14, "CLOSED"), (15, "AFTER_HOURS")])
@pytest.mark.parametrize("gap", [0, 2])
def test_629_session_rollover(evidence, monkeypatch, day, previous, gap):
    # Sunday and Monday at 20:00 ET. The SIP feed handoff is a separate transition.
    before = datetime(2026, 12, day, 0, 59, 59, tzinfo=UTC)
    after = before + timedelta(seconds=2)
    _set_clock(monkeypatch, before)
    _publish_session(evidence, before, previous, gap)
    with TestClient(main.app).websocket_connect("/ws/finos_live_tier1") as ws:
        initial = ws.receive_json()["rows"][0]
        if previous == "CLOSED":
            _denied(initial)
        else:
            assert initial["advisory_status"] == (
                "ALERT_UNPROTECTED_SHARES" if gap else "OK_24X5_PROTECTED"
            )
            assert _display("paper-farm")["lossless_unprotected_shares"] == gap

        # No writes or feed events. The connected client must receive an idle revalidation.
        _set_clock(monkeypatch, after)
        for row in (_display("finos-live-tier1"), _display("paper-farm")):
            _denied(row)
            assert row["protection_reason"] == "SESSION_CLOCK_MISMATCH"
            assert row["adverse_unprotected_shares"] == (gap or None)
            assert row["adverse_observed_at_utc"] == (before.isoformat() if gap else None)
        expired = ws.receive_json()["rows"][0]
        _denied(expired)
        assert expired["protection_reason"] == "SESSION_CLOCK_MISMATCH"
        assert expired["adverse_unprotected_shares"] == (gap or None)
        assert expired["adverse_observed_at_utc"] == (before.isoformat() if gap else None)

        # Publish this coherent fixture in a single watcher turn. The idle expiry above
        # still has no writes or notifications, and the next frame must be the recovery.
        ws.portal.call(_publish_session, evidence, after, "OVERNIGHT")
        notify_terminal_feed_updated(evidence["observer"])
        assert _display("paper-farm")["ready"]
        for row in (_display("finos-live-tier1"), ws.receive_json()["rows"][0]):
            assert row["active_session"] == "OVERNIGHT"
            assert row["advisory_status"] == "OK_24X5_PROTECTED"
            assert row["adverse_unprotected_shares"] is None
            assert row["adverse_observed_at_utc"] is None


@pytest.mark.parametrize("offset", ["5", "invalid"])
def test_629_supervisor_clock(evidence, monkeypatch, offset):
    before = datetime(2026, 12, 15, 0, 59, 59, tzinfo=UTC)
    _set_clock(monkeypatch, before)
    _publish_session(evidence, before, "AFTER_HOURS")
    skew = dict(status="SKEWED", entries_blocked=True, skew_secs=offset)
    for name in ("live_exec", "paper_exec"):
        _change(evidence[name], clock_skew=skew)
    for route in ("finos-live-tier1", "paper-farm"):
        row = _display(route)
        _denied(row)
        assert row["protection_reason"] == (
            "SESSION_CLOCK_MISMATCH" if offset == "5" else "INVALID_SUPERVISOR_CLOCK"
        )


def test_629_sip_handoff(evidence, monkeypatch):
    before = datetime(2026, 12, 14, 1, 59, 59, tzinfo=UTC)
    _publish_session(evidence, before, "OVERNIGHT")
    _set_clock(monkeypatch, before + timedelta(seconds=2))
    assert _display("finos-live-tier1")["advisory_status"] == "OK_24X5_PROTECTED"
    assert _display("paper-farm")["ready"]


@pytest.mark.parametrize("missing", [True, False], ids=["missing", "zero"])
@pytest.mark.parametrize("fault", ["STALE_TELEMETRY", "GUARD_FAULT"])
@pytest.mark.parametrize("totals", [True, False], ids=["aggregate", "rows"])
def test_629_observer_history(evidence, monkeypatch, missing, fault, totals):
    if missing:
        evidence["live"].unlink()
        evidence["live_exec"].unlink()
    else:
        for name in ("live", "live_exec"):
            _change(evidence[name], generated_at_utc=_RTH.isoformat())
    path = evidence["observer"]
    observer = json.loads(path.read_text())
    stamp = observer["generated_at_utc"]
    pos = observer["open_positions"][0]
    pos.update(protected_shares=0, broker_order_id="must-not-escape")
    if totals:
        del pos["unprotected_shares"]
        observer.update(live_unprotected_shares_count=3, all_live_shares_protected=False)
    else:
        pos["unprotected_shares"] = 3
    path.write_text(json.dumps(observer))
    with TestClient(main.app).websocket_connect("/ws/finos_live_tier1") as ws:
        assert ws.receive_json()["rows"][0]["adverse_unprotected_shares"] == 3
        if fault == "STALE_TELEMETRY":
            # The observer is now 61 s old. The zero peers are still fresh.
            _set_clock(monkeypatch, _RTH + timedelta(seconds=58))
        else:
            _change(path, protection_fault_code="FAULT")
        change = ws.receive_json()
        if change["op"] == "remove":
            change = ws.receive_json()
        for row in (_display("finos-live-tier1"), change["rows"][0]):
            _denied(row)
            assert row["protection_status"] == "UNAVAILABLE"
            assert row["protection_reason"] == "TELEMETRY_" + fault
            assert row["adverse_unprotected_shares"] == 3
            assert row["adverse_observed_at_utc"] == stamp
            assert row["past_observer_gap"] == {
                "generated_at_utc": stamp,
                "unprotected_shares": 3,
                "positions": [] if totals else [{"symbol": "TEST", "unprotected_shares": 3}],
            }
            assert row["qty"] is None
            assert "must-not-escape" not in json.dumps(row)
            _assert_no_forbidden_keys(row)
        assert main.live_account_tier1_telemetry()["open_positions"] is None


def test_629_gap_source_time(evidence):
    _publish_session(evidence, _RTH, "RTH", gap=1)
    stamp = _fresh_ts(-4)
    _change(
        evidence["observer"],
        generated_at_utc=stamp,
        lossless_coverage_audit={
            "live_unprotected_shares_count": 2.5,
        },
    )
    row = _display("finos-live-tier1")
    _denied(row)
    assert row["adverse_unprotected_shares"] == 2.5
    assert row["adverse_observed_at_utc"] == stamp


def _observer_update(path: Path, observer: dict[str, Any]) -> dict[str, Any]:
    """Compare REST with the next update on a stream opened before publication."""
    path.unlink()
    with TestClient(main.app).websocket_connect("/ws/finos_live_tier1") as ws:
        assert ws.receive_json()["rows"][0]["protection_reason"] == "TELEMETRY_MISSING"
        incoming = path.with_suffix(".tmp")
        incoming.write_text(json.dumps(observer))
        incoming.replace(path)
        frame = ws.receive_json()
        if frame["op"] == "remove":
            frame = ws.receive_json()
        streamed = frame["rows"][0]
    row = _display("finos-live-tier1")
    for key in (
        "advisory_status",
        "protection_status",
        "protection_reason",
        "qty",
        "unprotected_shares",
        "adverse_unprotected_shares",
        "adverse_observed_at_utc",
        "past_observer_gap",
    ):
        assert row[key] == streamed[key]
    return row


@pytest.mark.parametrize("fault", ["STALE_TELEMETRY", "GUARD_FAULT"])
@pytest.mark.parametrize("damage", ["duplicate", "foreign", "over_qty", "mixed"])
def test_629_projection_rows(evidence, fault, damage):
    path = evidence["observer"]
    observer = json.loads(path.read_text())
    if fault == "STALE_TELEMETRY":
        observer["generated_at_utc"] = _fresh_ts(-61)
    else:
        observer["protection_fault_code"] = "FAULT"
    row = observer["open_positions"][0]
    row.update(protected_shares=0, unprotected_shares=3)
    if damage == "foreign":
        row.update(account=_PA, symbol="OTHER", qty=5, unprotected_shares=5)
    elif damage == "over_qty":
        row.pop("protected_shares")
        row["unprotected_shares"] = 10
    else:
        observer["open_positions"].append(dict(row, symbol=" test "))
        if damage == "mixed":
            valid = dict(row, symbol="VALID", protected_shares=2.75, unprotected_shares=0.25)
            if fault == "GUARD_FAULT":
                valid["protection_fault_code"] = "FAULT"
            observer["open_positions"].append(valid)
    result = _observer_update(path, observer)
    _denied(result)
    assert result["protection_reason"] == "TELEMETRY_" + fault
    assert result["qty"] is None
    if damage == "mixed":
        assert result["adverse_unprotected_shares"] == 0.25
        assert result["past_observer_gap"] == {
            "generated_at_utc": observer["generated_at_utc"],
            "unprotected_shares": 0.25,
            "positions": [{"symbol": "VALID", "unprotected_shares": 0.25}],
        }
    else:
        assert result["adverse_unprotected_shares"] is None
        assert result["adverse_observed_at_utc"] is None
        assert result["past_observer_gap"] is None


@pytest.mark.parametrize("protected", [1, 2.75, 3, None])
def test_629_missing_observer_gap(evidence, protected):
    path = evidence["observer"]
    observer = json.loads(path.read_text())
    pos = observer["open_positions"][0]
    del pos["unprotected_shares"]
    if protected is None:
        del pos["protected_shares"]
    else:
        pos["protected_shares"] = protected
    row = _observer_update(path, observer)
    _denied(row)
    assert row["protection_reason"] == "OBSERVER_GAP_MISSING"
    assert row["adverse_unprotected_shares"] is None


@pytest.mark.parametrize("peer_gap", [0, 2])
@pytest.mark.parametrize("seconds", [5.001, 120])
def test_629_future_observer_gap(evidence, peer_gap, seconds):
    _publish_session(evidence, _RTH, "RTH", gap=peer_gap)
    path = evidence["observer"]
    observer = json.loads(path.read_text())
    observer.update(generated_at_utc=_fresh_ts(seconds), live_unprotected_shares_count=2)
    observer["open_positions"][0].update(protected_shares=1, unprotected_shares=2)
    result = _observer_update(path, observer)
    _denied(result)
    assert result["protection_reason"] == "TELEMETRY_STALE_TELEMETRY"
    assert result["adverse_unprotected_shares"] == (peer_gap or None)
    assert result["adverse_observed_at_utc"] == (_RTH.isoformat() if peer_gap else None)
    assert result["past_observer_gap"] is None


_PROTECTED_TOTAL = "live_protected_shares_count"
_OBSERVER_AUDIT = "lossless_coverage_audit"


def _protected_document(evidence, gap=0):
    if gap:
        _publish_session(evidence, _RTH, "RTH", gap)
    p = evidence["observer"]
    doc = json.loads(p.read_text())
    assert doc["generated_at_utc"].startswith("2024-02-13")
    totals = {
        "live_open_positions_count": 1,
        "live_total_open_shares": 3,
        _PROTECTED_TOTAL: 3 - gap,
        "live_unprotected_shares_count": gap,
        "all_live_shares_protected": not gap,
    }
    doc.update(totals)
    doc[_OBSERVER_AUDIT] = totals.copy()
    pos = doc["open_positions"][0]
    assert pos["protected_shares"] == 3 - gap and pos["unprotected_shares"] == gap
    return doc


def _protected_view(evidence, doc):
    # The native fixture opens an in-process stream before synthetic publication,
    # then compares the REST result with the update on advisory and protection fields.
    row = _observer_update(evidence["observer"], doc)
    _assert_no_forbidden_keys(row)
    with TestClient(main.app).websocket_connect("/ws/finos_live_tier1") as ws:
        first = ws.receive_json()["rows"][0]
    again = _display("finos-live-tier1")
    for other in (first, again):
        for key in (
            "advisory_status",
            "protection_status",
            "protection_reason",
            "unprotected_shares",
            "adverse_unprotected_shares",
            "adverse_observed_at_utc",
        ):
            assert row[key] == other[key]
    return row


def _refuse_protection(row):
    assert row["advisory_status"] == "UNAVAILABLE", (
        row["advisory_status"],
        row["protection_status"],
        row["protection_reason"],
    )
    _denied(row)


class TestObserverProtectedTotal:
    @pytest.fixture(autouse=True)
    def invented_day(self, monkeypatch):
        monkeypatch.setattr(f"{__name__}._RTH", datetime(2024, 2, 13, 16, tzinfo=UTC))

    @pytest.mark.parametrize("place", ["outer", "audit"])
    @pytest.mark.parametrize(
        "value",
        [0, 2.75, 4, None, True, False, -1, "invalid", "NaN", "Infinity", 10**12 + 1, [], {}],
    )
    def test_629_one_present_total(self, evidence, place, value):
        doc = _protected_document(evidence)
        dest = doc if place == "outer" else doc[_OBSERVER_AUDIT]
        dest[_PROTECTED_TOTAL] = value
        row = _protected_view(evidence, doc)
        assert row["adverse_unprotected_shares"] is None
        _refuse_protection(row)
        assert row["protection_reason"] == (
            "INVALID_OBSERVER_PROTECTED_TOTAL"
            if type(value) not in (int, float) or not 0 <= value <= 10**12
            else "OBSERVER_PROTECTED_TOTAL_CONFLICT"
        )

    @pytest.mark.parametrize("rev", [False, True])
    def test_629_both_totals_agree_with_each_other_but_not_the_row(self, evidence, rev):
        doc = _protected_document(evidence)
        doc[_PROTECTED_TOTAL] = doc[_OBSERVER_AUDIT][_PROTECTED_TOTAL] = 0
        if rev:
            doc[_OBSERVER_AUDIT] = dict(reversed(tuple(doc[_OBSERVER_AUDIT].items())))
            doc = dict(reversed(tuple(doc.items())))
        row = _protected_view(evidence, doc)
        _refuse_protection(row)
        assert row["protection_reason"] == "OBSERVER_PROTECTED_TOTAL_CONFLICT"

    @pytest.mark.parametrize("place", ["outer", "audit"])
    def test_629_protected_conflict_beside_real_reported_gap(self, evidence, place):
        doc = _protected_document(evidence, gap=1)
        dest = doc if place == "outer" else doc[_OBSERVER_AUDIT]
        dest[_PROTECTED_TOTAL] = 3
        row = _protected_view(evidence, doc)
        assert row["adverse_unprotected_shares"] == 1
        _refuse_protection(row)
        assert row["protection_reason"] == "OBSERVER_PROTECTED_TOTAL_CONFLICT"

    @pytest.mark.parametrize("gap", [0, 1, 2])
    def test_629_consistent_controls(self, evidence, gap):
        row = _protected_view(evidence, _protected_document(evidence, gap))
        assert row["protection_status"] == "CURRENT" and not row["protection_reason"]
        assert row["unprotected_shares"] == gap
        assert row["advisory_status"] == (
            "ALERT_UNPROTECTED_SHARES" if gap else "OK_24X5_PROTECTED"
        )
        assert row["adverse_unprotected_shares"] == (gap or None)

    def test_629_legacy_shape_control(self, evidence):
        doc = _protected_document(evidence)
        del doc[_PROTECTED_TOTAL], doc[_OBSERVER_AUDIT]
        row = _protected_view(evidence, doc)
        assert (
            row["protection_status"] == "CURRENT" and row["advisory_status"] == "OK_24X5_PROTECTED"
        )

    @pytest.mark.parametrize(
        ("field", "value", "reason"),
        [
            ("live_total_open_shares", 4, "TELEMETRY_OBSERVER_POSITION_CONFLICT"),
            ("live_unprotected_shares_count", 1, "OBSERVER_SHARE_CONFLICT"),
            ("all_live_shares_protected", False, "OBSERVER_SHARE_CONFLICT"),
        ],
    )
    def test_629_other_present_totals(self, evidence, field, value, reason):
        doc = _protected_document(evidence)
        doc[_OBSERVER_AUDIT][field] = value
        row = _protected_view(evidence, doc)
        _refuse_protection(row)
        assert row["protection_reason"] == reason

    def test_629_missing_row_coverage_kept(self, evidence):
        doc = _protected_document(evidence)
        del doc["open_positions"][0]["unprotected_shares"]
        row = _protected_view(evidence, doc)
        _refuse_protection(row)
        assert row["protection_reason"] == "OBSERVER_GAP_MISSING"

    @pytest.mark.parametrize("place", ["outer", "audit"])
    @pytest.mark.parametrize("total", [6, 3, 6.01, None])
    def test_629_fractional_book(self, evidence, place, total):
        # Two fractional remainders and only one summary field. The newer observer
        # and the coverage book report the same gap, so its timestamp must win.
        doc = _protected_document(evidence)
        doc["generated_at_utc"] = _fresh_ts(-1)
        cov = json.loads(evidence["live"].read_text())
        exe = json.loads(evidence["live_exec"].read_text())
        rows = cov["share_protection_table"]
        active = exe["active_positions"]
        positions = doc["open_positions"]
        for group in (rows, active, positions):
            group.append(dict(group[0], symbol="SECOND"))
            group[0]["qty"], group[1]["qty"] = 3.1, 3.2
        for pos, row, gap in zip(positions, rows, (0.1, 0.2), strict=True):
            pos["unprotected_shares"] = gap
            row["fractional_unprotected_qty"] = str(gap)
        # Legacy rows may report only qty and their explicit gap.
        del positions[1]["protected_shares"]
        for summary in (doc, doc[_OBSERVER_AUDIT]):
            summary.update(
                live_open_positions_count=2,
                live_total_open_shares=6.3,
                live_unprotected_shares_count=0.3,
                all_live_shares_protected=False,
            )
            del summary[_PROTECTED_TOTAL]
        (doc if place == "outer" else doc[_OBSERVER_AUDIT])[_PROTECTED_TOTAL] = total
        cov.update(fractional_unprotected_qty="0.3", all_shares_protected=False)
        evidence["live"].write_text(json.dumps(cov))
        evidence["live_exec"].write_text(json.dumps(exe))

        client = TestClient(main.app)
        path = evidence["observer"]
        path.unlink()
        with client.websocket_connect("/ws/finos_live_tier1") as ws:
            assert ws.receive_json()["rows"][0]["protection_reason"] == "TELEMETRY_MISSING"
            incoming = path.with_suffix(".tmp")
            incoming.write_text(json.dumps(doc))
            incoming.replace(path)
            frame = ws.receive_json()
            if frame["op"] == "remove":
                frame = ws.receive_json()
        rest = client.get("/tier0/finos-live-tier1").json()["rowData"]
        with client.websocket_connect("/ws/finos_live_tier1") as ws:
            fresh = ws.receive_json()["rows"]
        repeat = client.get("/tier0/finos-live-tier1").json()["rowData"]
        for snapshot in (frame["rows"], rest, fresh, repeat):
            assert sorted(row["symbol"] for row in snapshot) == ["SECOND", "TEST"]
            for row in snapshot:
                assert row["adverse_unprotected_shares"] == 0.3
                assert row["adverse_observed_at_utc"] == doc["generated_at_utc"]
                assert row["reported_protection_failure"] is True
                assert row["past_observer_gap"] is None
                if total == 6:
                    assert row["protection_status"] == "CURRENT"
                    assert row["advisory_status"] == "ALERT_UNPROTECTED_SHARES"
                    assert row["unprotected_shares"] == {"TEST": 0.1, "SECOND": 0.2}[row["symbol"]]
                else:
                    _refuse_protection(row)
                    assert row["protection_status"] == "UNAVAILABLE"
                    assert row["fractional_unprotected_qty"] is None
                    assert row["protection_reason"] == (
                        "INVALID_OBSERVER_PROTECTED_TOTAL"
                        if total is None
                        else "OBSERVER_PROTECTED_TOTAL_CONFLICT"
                    )

    def test_629_protected_total_flat(self, evidence):
        doc = _protected_document(evidence)
        doc["open_positions"] = []
        for summary in (doc, doc[_OBSERVER_AUDIT]):
            summary.update(
                live_open_positions_count=0, live_total_open_shares=0, live_protected_shares_count=0
            )
        _change(evidence["live_exec"], active_positions=[])
        _change(evidence["live"], share_protection_table=[])
        assert _protected_view(evidence, doc)["advisory_status"] == "FLAT_READ_ONLY"
        doc[_OBSERVER_AUDIT][_PROTECTED_TOTAL] = 1
        row = _protected_view(evidence, doc)
        _refuse_protection(row)
        assert row["protection_reason"] == "TELEMETRY_OBSERVER_FLAT_CONFLICT"

    @pytest.mark.parametrize("stale", [False, True])
    def test_629_protected_total_raw_and_history(self, evidence, stale):
        doc = _protected_document(evidence, gap=1)
        doc[_PROTECTED_TOTAL] = 0
        if stale:
            doc["generated_at_utc"] = _fresh_ts(-61)
        row = _protected_view(evidence, doc)
        _refuse_protection(row)
        reason = "TELEMETRY_STALE_TELEMETRY" if stale else "OBSERVER_PROTECTED_TOTAL_CONFLICT"
        assert row["protection_reason"] == reason
        assert row["adverse_unprotected_shares"] == 1
        if stale:
            assert row["past_observer_gap"]["generated_at_utc"] == doc["generated_at_utc"]
            assert row["past_observer_gap"]["unprotected_shares"] == 1
        else:
            assert row["past_observer_gap"] is None
        for route, field in (
            ("persymbol-unified-scorecard", "live_unprot_shares"),
            ("persymbol-trailing-live-protection", "live_unprotected"),
        ):
            raw = _display(route + "?symbol=TEST")
            assert raw["protection_status"] == "UNVERIFIED"
            assert raw["telemetry_protection_certified"] is False
            assert raw["protection_reason"] == reason
            assert raw[field] is None


def _book_verdicts(evidence, plane, doc, account=_PA):
    path = evidence[plane]
    paper = plane == "paper"
    route = "finos_live_positions" if paper else "finos_live_tier1"
    endpoints = _PAPER_VIEWS if paper else ("finos-live-tier1",)

    def pick(rows):
        if not paper:
            return rows[0]
        return next(
            r for r in rows if r["account"] == account and r["row_kind"] == "ACCOUNT_SUMMARY"
        )

    reports = []

    def pair(row):
        reports.append(
            (
                row["adverse_report_status"],
                row["adverse_source"],
                row["adverse_unverified_count"],
                row["adverse_unverified_reasons"],
            )
        )
        _denied(row)
        return (
            row["adverse_unprotected_shares"],
            row["adverse_observed_at_utc"],
            row["protection_reason"],
        )

    assert doc["generated_at_utc"].startswith("2024-02-13")
    path.unlink()
    with TestClient(main.app).websocket_connect("/ws/" + route) as ws:
        assert pick(ws.receive_json()["rows"])["protection_reason"] == "COVERAGE_MISSING"
        incoming = path.with_suffix(".tmp")
        incoming.write_text(json.dumps(doc))
        incoming.replace(path)
        frame = ws.receive_json()
        if frame["op"] == "remove":
            frame = ws.receive_json()
        received = pair(pick(frame["rows"]))
    with TestClient(main.app).websocket_connect("/ws/" + route) as ws:
        first = pair(pick(ws.receive_json()["rows"]))
    assert received == first
    for endpoint in endpoints:
        for _ in range(2):
            assert pair(_display(endpoint, account)) == first
    assert all(report == reports[0] for report in reports)
    return first


def _book_case(evidence, plane, kind, rev):
    doc = json.loads(evidence[plane].read_text())
    doc["generated_at_utc"] = _fresh_ts(-650)
    base = doc["share_protection_table"][0]
    row: dict[str, object] = dict(
        base,
        natively_protected_shares=1,
        unprotected_shares_count=2,
        mode="NATIVE_PARTIAL",
    )
    rows = [row]
    expected = None
    if kind in ("duplicate", "mixed", "same_symbol", "duplicate_with_total"):
        rows.append(dict(row, symbol=" test "))
        if kind == "duplicate_with_total":
            doc.update(unprotected_shares_count=2, all_shares_protected=False)
            expected = 2
        if kind == "same_symbol":
            assert plane == "paper"
            rows[-1]["account"] = "ALPACA_PA2"
            expected = 4
        if kind == "mixed":
            rows.append(dict(base, symbol="VALID", qty=3.25, fractional_unprotected_qty="0.25"))
            expected = 0.25
    elif kind == "foreign":
        row.update(account=_LIVE if plane == "paper" else _PA)
    elif kind == "over":
        row["unprotected_shares_count"] = 10
    elif kind == "fraction":
        row.update(fractional_unprotected_qty="0.25", qty=3.25)
        expected = 2.25
    elif kind == "distinct":
        rows.append(dict(row, symbol="VALID"))
        expected = 4
    elif kind == "aggregate_only":
        rows = []
        doc.update(unprotected_shares_count=2, all_shares_protected=False)
        expected = 2
    elif kind == "with_aggregate":
        doc.update(unprotected_shares_count=2, all_shares_protected=False)
        expected = 2
    elif kind == "guard":
        row.update(protection_fault_code="FAULT")
        expected = 2
    else:
        raise AssertionError(kind)
    doc["share_protection_table"] = rows[::-1] if rev else rows
    got = _book_verdicts(evidence, plane, doc)
    assert got[2] == "STALE_COVERAGE_OR_EXECUTION"
    assert got[:2] == (expected, doc["generated_at_utc"] if expected else None), got


class TestAdverseBookIdentity:
    @pytest.fixture(autouse=True)
    def invented_day(self, monkeypatch):
        monkeypatch.setattr(f"{__name__}._RTH", datetime(2024, 2, 13, 16, tzinfo=UTC))

    @pytest.mark.parametrize("plane", ["paper", "live"])
    @pytest.mark.parametrize("rev", [False, True])
    @pytest.mark.parametrize(
        "kind",
        [
            "duplicate",
            "duplicate_with_total",
            "mixed",
            "foreign",
            "over",
            "fraction",
            "distinct",
            "aggregate_only",
            "with_aggregate",
            "guard",
        ],
    )
    def test_629_book(self, evidence, plane, kind, rev):
        _book_case(evidence, plane, kind, rev)

    @pytest.mark.parametrize("rev", [False, True])
    def test_629_same_symbol_in_different_accounts_is_not_a_duplicate(self, evidence, rev):
        _book_case(evidence, "paper", "same_symbol", rev)

    @pytest.mark.parametrize("future", [5, 5.001, 120])
    @pytest.mark.parametrize("peer", [0, 1])
    def test_629_source_date(self, evidence, future, peer):
        # Observe the existing live allowance, not a new tolerance.
        _publish_session(evidence, _RTH, "RTH", gap=peer)
        doc = json.loads(evidence["live"].read_text())
        doc.update(
            generated_at_utc=_fresh_ts(future),
            unprotected_shares_count=2,
            all_shares_protected=False,
        )
        doc["share_protection_table"][0].update(
            natively_protected_shares=1, unprotected_shares_count=2, mode="NATIVE_PARTIAL"
        )
        got = _book_verdicts(evidence, "live", doc)
        if future == 5:
            assert got[:2] == (2, doc["generated_at_utc"])
        else:
            assert got[2] == "STALE_COVERAGE_OR_EXECUTION"
            assert got[:2] == (peer or None, _RTH.isoformat() if peer else None), got

    @pytest.mark.parametrize("rev", [False, True])
    def test_629_bad_sum_cannot_displace_independent_report(self, evidence, rev):
        _publish_session(evidence, _RTH, "RTH", gap=1)
        doc = json.loads(evidence["live"].read_text())
        doc.update(generated_at_utc=_fresh_ts(-650), unprotected_shares_count=0)
        row = doc["share_protection_table"][0]
        rows = [row, dict(row, symbol=" test ")]
        doc["share_protection_table"] = rows[::-1] if rev else rows
        got = _book_verdicts(evidence, "live", doc)
        assert got[2] == "STALE_COVERAGE_OR_EXECUTION"
        assert got[:2] == (1, _RTH.isoformat()), got

    @pytest.mark.parametrize("offset", [60, 60.001, 120])
    def test_629_paper_source_date(self, evidence, offset):
        # Keep the validly dated contradictory aggregate as an adverse report.
        doc = json.loads(evidence["paper"].read_text())
        doc.update(
            generated_at_utc=_fresh_ts(offset),
            unprotected_shares_count=2,
            all_shares_protected=False,
        )
        got = _book_verdicts(evidence, "paper", doc)
        if offset == 60:
            assert got == (2, doc["generated_at_utc"], "AGGREGATE_COUNT_CONFLICT")
        else:
            assert got[2] == "STALE_COVERAGE_OR_EXECUTION"
            assert got[:2] == (None, None), got

    @pytest.mark.parametrize("rev", [False, True])
    @pytest.mark.parametrize(
        "change,count,reason",
        [
            ({}, 0, None),
            ({"symbol": " test "}, 2, "IDENTITY_CONFLICT"),
            ({"unprotected_shares_count": 1}, 2, "IDENTITY_CONFLICT"),
            ({"symbol": "BAD", "unprotected_shares_count": True}, 1, "INVALID_AMOUNT"),
            ({"symbol": "BAD", "fractional_unprotected_qty": "NaN"}, 1, "INVALID_AMOUNT"),
            ({"symbol": "BAD", "position_qty": None}, 1, "INVALID_QUANTITY"),
            ({"symbol": "BAD", "unprotected_shares_count": 4}, 1, "GAP_EXCEEDS_QUANTITY"),
            ({"account": _PA}, 1, "WRONG_ACCOUNT"),
            ({"environment": "PAPER"}, 1, "PLANE_MISMATCH"),
        ],
    )
    def test_629_book_exclusions(self, evidence, change, count, reason, rev):
        doc = json.loads(evidence["live"].read_text())
        doc["generated_at_utc"] = _fresh_ts(-650)
        row = dict(doc["share_protection_table"][0], unprotected_shares_count=2)
        rows = [
            row,
            dict(row, **change),
            dict(row, symbol="OTHER", unprotected_shares_count=1),
            dict(
                row,
                symbol="PART",
                qty=3.25,
                unprotected_shares_count=0,
                fractional_unprotected_qty="0.25",
            ),
        ]
        doc["share_protection_table"] = rows[::-1] if rev else rows
        got = _book_verdicts(evidence, "live", doc)
        assert got[:2] == (1.25 if count == 2 else 3.25, doc["generated_at_utc"])
        view = _display("finos-live-tier1")
        assert view["adverse_source"] == "COVERAGE_ROWS"
        assert view["adverse_report_status"] == "REPORTED"
        assert view["adverse_unverified_count"] == count
        assert view["adverse_unverified_reasons"] == (["COVERAGE_ROW_" + reason] if reason else [])

    @pytest.mark.parametrize(
        "whole,fraction,expected,invalid",
        [(1, "0.25", 1.25, None), (None, "0.25", 0.25, "WHOLE"), (2, False, 2, "FRACTION")],
    )
    def test_629_independent_components(self, evidence, whole, fraction, expected, invalid):
        _change(
            evidence["paper"], unprotected_shares_count=whole, fractional_unprotected_qty=fraction
        )
        view = _display("paper-farm")
        assert view["adverse_source"] == "COVERAGE_TOTAL"
        assert view["adverse_unprotected_shares"] == expected
        assert view["adverse_unverified_reasons"] == (
            ["COVERAGE_TOTAL_INVALID_" + invalid] if invalid else []
        )

    @pytest.mark.parametrize(
        "fields,status,reason",
        [
            (None, "UNAVAILABLE", None),
            ({"generated_at_utc": "invalid"}, "UNVERIFIED", "TIME_INVALID"),
            ({"environment": "LIVE"}, "UNVERIFIED", "PLANE_MISMATCH"),
            ({}, "UNVERIFIED", "TIME_MISSING"),
            ({"unprotected_shares_count": 0}, "ZERO", None),
            ({"unprotected_shares_count": -1}, "UNVERIFIED", "TOTAL_INVALID_WHOLE"),
        ],
    )
    def test_629_no_positive_report(self, evidence, fields, status, reason):
        path = evidence["paper"]
        if fields is None:
            path.unlink()
        else:
            doc: dict[str, Any] = dict(unprotected_shares_count=2)
            if fields:
                doc.update(generated_at_utc=_fresh_ts())
            doc.update(fields)
            path.write_text(json.dumps(doc))
        view = _display("paper-farm")
        assert view["adverse_report_status"] == status
        assert view["adverse_source"] == ("COVERAGE_TOTAL" if status == "ZERO" else None)
        assert view["adverse_unprotected_shares"] is view["adverse_observed_at_utc"] is None
        assert view["adverse_unverified_count"] == int(bool(reason))
        assert view["adverse_unverified_reasons"] == (["COVERAGE_" + reason] if reason else [])

    @pytest.mark.parametrize(
        "offset,change,reason",
        [
            (-650, {}, None),
            (5, {}, None),
            (5.001, {}, "TIME_FUTURE"),
            (0, {"manifest": "other"}, "INVALID_MANIFEST"),
            (0, {"inputs_hash": "other"}, "INVALID_HASH"),
            (0, {"environment": "PAPER"}, "PLANE_MISMATCH"),
            (0, {"generated_at_utc": None}, "TIME_INVALID"),
            (0, {"parent_paper": True}, "PLANE_MISMATCH"),
        ],
    )
    def test_629_nested_source(self, evidence, offset, change, reason):
        _change(evidence["observer"], live_unprotected_shares_count=1)
        nested = dict(
            manifest=main._COVERAGE,
            generated_at_utc=_fresh_ts(offset),
            inputs_hash="current",
            unprotected_shares_count=2,
        )
        nested.update(change)
        _change(
            evidence["live_exec"],
            generated_at_utc=_fresh_ts(120),
            paper_only=nested.pop("parent_paper", False),
            lossless_coverage=nested,
        )
        doc = json.loads(evidence["live"].read_text())
        doc["generated_at_utc"] = _fresh_ts(0)
        got = _book_verdicts(evidence, "live", doc)
        assert got[:2] == ((1, _fresh_ts()) if reason else (2, nested["generated_at_utc"]))
        view = _display("finos-live-tier1")
        assert view["adverse_source"] == ("OBSERVER" if reason else "NESTED_EXECUTION")
        assert view["adverse_unverified_reasons"] == (
            ["NESTED_EXECUTION_" + reason] if reason else []
        )

    @pytest.mark.parametrize(
        "observed,original,change,reason",
        [
            (False, None, {}, None),
            (True, None, {}, "ORIGINAL_TIME_UNKNOWN"),
            (True, 0, {}, "ORIGINAL_TIME_UNKNOWN"),
            (True, -650, {}, None),
            (True, 60, {}, None),
            (True, 60.001, {}, "TIME_FUTURE"),
            (False, None, {"account_alias": _PA}, "WRONG_ACCOUNT"),
            (False, None, {"account_id": "OTHER"}, "INVALID_IDENTITY"),
            (False, None, {"paper_only": False}, "PLANE_MISMATCH"),
        ],
    )
    def test_629_broker_source(self, evidence, observed, original, change, reason):
        broker: dict[str, Any] = dict(
            paper_only=True, unprotected_shares_count=2, generated_at_utc=_fresh_ts(0)
        )
        if observed:
            broker["last_observer_utc"] = _fresh_ts(0)
        if original is not None:
            broker["unprotected_shares_count_at_utc"] = _fresh_ts(original)
        broker.update(change)
        _change(evidence["ibkr"], **broker)
        doc = json.loads(evidence["paper"].read_text())
        doc.update(generated_at_utc=_fresh_ts(-700), unprotected_shares_count=1)
        got = _book_verdicts(evidence, "paper", doc, account=_IB)
        assert got[:2] == ((1, _fresh_ts(-700)) if reason else (2, _fresh_ts(original or 0)))
        view = _display("paper-farm", _IB)
        assert view["adverse_source"] == ("COVERAGE_TOTAL" if reason else "BROKER")
        assert view["adverse_unverified_reasons"] == (["BROKER_" + reason] if reason else [])
        assert _display("paper-farm", _PA)["adverse_source"] == "COVERAGE_TOTAL"

    def test_629_adverse_gap_plane_provenance_and_fail_closed(self) -> None:
        now = _RTH
        stamp = (now - timedelta(seconds=3)).isoformat()
        paper_cov = {
            "environment": "PAPER",
            "paper_only": True,
            "generated_at_utc": stamp,
            "unprotected_shares_count": 2,
        }
        live_cov = {
            "environment": "LIVE",
            "paper_only": False,
            "generated_at_utc": stamp,
            "unprotected_shares_count": 3,
        }

        paper_ok = main._adverse_gap(paper_cov, {}, {}, plane="PAPER", now=now, issues=[])
        assert paper_ok["adverse_report_status"] == "REPORTED"
        assert paper_ok["adverse_unprotected_shares"] == 2.0
        assert paper_ok["adverse_source"] == "COVERAGE_TOTAL"
        assert paper_ok["adverse_unverified_reasons"] == []

        paper_reject = main._adverse_gap(live_cov, {}, {}, plane="PAPER", now=now, issues=[])
        assert paper_reject["adverse_report_status"] == "UNVERIFIED"
        assert paper_reject["adverse_unprotected_shares"] is None
        assert paper_reject["adverse_unverified_reasons"] == ["COVERAGE_PLANE_MISMATCH"]

        live_ok = main._adverse_gap(live_cov, {}, {}, plane="LIVE", now=now, issues=[])
        assert live_ok["adverse_report_status"] == "REPORTED"
        assert live_ok["adverse_unprotected_shares"] == 3.0
        assert live_ok["adverse_source"] == "COVERAGE_TOTAL"
        assert live_ok["adverse_unverified_reasons"] == []

        live_reject = main._adverse_gap(paper_cov, {}, {}, plane="LIVE", now=now, issues=[])
        assert live_reject["adverse_report_status"] == "UNVERIFIED"
        assert live_reject["adverse_unprotected_shares"] is None
        assert live_reject["adverse_unverified_reasons"] == ["COVERAGE_PLANE_MISMATCH"]

        for raw_plane in ("paper", "live", "", "UNKNOWN"):
            invalid_plane: Any = raw_plane
            with pytest.raises(ValueError, match="Unsupported adverse-gap plane"):
                main._adverse_gap(paper_cov, {}, {}, plane=invalid_plane, now=now, issues=[])

    def test_629_fresh_ibkr_reconciliation_and_wrong_plane_nested_hash(
        self, tmp_path: Path
    ) -> None:
        from decimal import Decimal

        from tier0_sota.live.paper_farm import IbkrPaperAdapter

        t1 = _RTH
        t2 = t1 + timedelta(seconds=45)
        lane = IbkrPaperAdapter(manifest_dir=tmp_path)

        class _FakeSubmitter:
            counters: dict[str, int] = {}

            def telemetry_snapshot(self, *, now_utc: datetime | None = None) -> dict[str, Any]:
                return {
                    "worker_active": True,
                    "worker_client_id": 11,
                    "worker_heartbeat_utc": (now_utc or t1).isoformat(),
                    "reconnecting": False,
                    "entitlement_fault": False,
                    "entitlement_fault_reason": None,
                    "last_read_fault": None,
                    "early_permission_verified": True,
                    "overnight_permission_verified": True,
                    "native_covered_shares": 0,
                    "enforceable_managed_covered_shares": 0,
                    "unprotected_shares_count": 2,
                    "synthetic_supervisor_armed": False,
                    "synthetic_exit_route_verified": False,
                    "synthetic_exit_demonstrated": False,
                    "synthetic_supervisor_heartbeat_utc": None,
                    "first_broker_exercise_qualified": False,
                    "adapter_capabilities": {},
                    "account_id": "DU123456",
                }

        fake_submitter: Any = _FakeSubmitter()
        lane.submitter = fake_submitter
        fresh_doc = lane.write_status(
            gateway_ready=True,
            equity=None,
            observation=True,
            now_utc=t1,
            count_read_available=True,
        )
        assert fresh_doc["generated_at_utc"] == t1.isoformat()
        assert fresh_doc["last_observer_utc"] == t1.isoformat()
        assert fresh_doc["unprotected_shares_count_at_utc"] == t1.isoformat()
        assert fresh_doc["submitter_telemetry_copied"] is False

        paper_cov = {
            "environment": "PAPER",
            "paper_only": True,
            "generated_at_utc": t1.isoformat(),
            "unprotected_shares_count": 0,
            "inputs_hash": "paper-book",
        }
        got_fresh = main._adverse_gap(paper_cov, {}, fresh_doc, plane="PAPER", now=t1, issues=[])
        assert got_fresh["adverse_source"] == "BROKER"
        assert got_fresh["adverse_unprotected_shares"] == 2.0
        assert got_fresh["adverse_observed_at_utc"] == t1.isoformat()
        assert got_fresh["adverse_unverified_reasons"] == []

        # Submitter-less observer tick later preserves original t1 count timestamp.
        observer_lane = IbkrPaperAdapter(manifest_dir=tmp_path)
        copied_doc = observer_lane.write_status(
            gateway_ready=True, equity=None, observation=True, now_utc=t2
        )
        assert copied_doc["generated_at_utc"] == t2.isoformat()
        assert copied_doc["last_observer_utc"] == t2.isoformat()
        assert copied_doc["unprotected_shares_count_at_utc"] == t1.isoformat()
        assert copied_doc["submitter_telemetry_copied"] is True

        got_copied = main._adverse_gap(paper_cov, {}, copied_doc, plane="PAPER", now=t2, issues=[])
        assert got_copied["adverse_source"] == "BROKER"
        assert got_copied["adverse_unprotected_shares"] == 2.0
        assert got_copied["adverse_observed_at_utc"] == t1.isoformat()
        assert got_copied["adverse_unverified_reasons"] == []

        # Wrong-plane PAPER coverage at the same timestamp must not reject valid LIVE nested hash.
        live_exe = {
            "paper_only": False,
            "environment": "LIVE",
            "lossless_coverage": {
                "manifest": main._COVERAGE,
                "inputs_hash": "live-book",
                "generated_at_utc": t1.isoformat(),
                "unprotected_shares_count": 3,
            },
        }
        got_live = main._adverse_gap(paper_cov, live_exe, {}, plane="LIVE", now=t1, issues=[])
        assert got_live["adverse_report_status"] == "REPORTED"
        assert got_live["adverse_source"] == "NESTED_EXECUTION"
        assert got_live["adverse_unprotected_shares"] == 3.0
        assert got_live["adverse_observed_at_utc"] == t1.isoformat()
        assert got_live["adverse_unverified_reasons"] == ["COVERAGE_PLANE_MISMATCH"]

        # Failed broker read must not re-stamp cached unprotected count as fresh at t2.
        class _FailTransport:
            def fetch_open_orders(self) -> Any:
                return None

            def fetch_executions(self) -> Any:
                return None

            def fetch_positions(self) -> Any:
                return None

        class _FailingSubmitter(_FakeSubmitter):
            unprotected_shares_count = 2
            last_read_fault: str | None = None
            transport = _FailTransport()

            def telemetry_snapshot(self, *, now_utc: datetime | None = None) -> dict[str, Any]:
                snap = super().telemetry_snapshot(now_utc=now_utc)
                snap["last_read_fault"] = self.last_read_fault
                return snap

        failing_sub: Any = _FailingSubmitter()
        lane.submitter = failing_sub
        rec = lane.reconcile_broker_state(now_utc=t2)
        assert rec["read_available"] is False
        failed_doc = json.loads(lane.status_path.read_text(encoding="utf-8"))
        assert failed_doc["generated_at_utc"] == t2.isoformat()
        assert failed_doc["unprotected_shares_count_at_utc"] == t1.isoformat()
        assert failed_doc["submitter_telemetry_copied"] is True
        got_failed = main._adverse_gap({}, {}, failed_doc, plane="PAPER", now=t2, issues=[])
        assert got_failed["adverse_source"] == "BROKER"
        assert got_failed["adverse_observed_at_utc"] == t1.isoformat()

        # Cold submitter-less observation must not fabricate a timestamped zero.
        cold_lane = IbkrPaperAdapter(manifest_dir=tmp_path / "cold")
        cold_lane.manifest_dir.mkdir(parents=True, exist_ok=True)
        cold_doc = cold_lane.write_status(
            gateway_ready=False, equity=None, observation=True, now_utc=t1
        )
        assert cold_doc["unprotected_shares_count_at_utc"] is None
        got_cold = main._adverse_gap({}, {}, cold_doc, plane="PAPER", now=t1, issues=[])
        assert got_cold["adverse_report_status"] == "UNVERIFIED"
        assert got_cold["adverse_unverified_reasons"] == ["BROKER_ORIGINAL_TIME_UNKNOWN"]

        # Wrong-plane / wrong-account prior status must never be copied into IBKR PAPER telemetry.
        poison_dir = tmp_path / "poison"
        poison_dir.mkdir(parents=True, exist_ok=True)
        poison_lane = IbkrPaperAdapter(manifest_dir=poison_dir)
        poison_lane.status_path.write_text(
            json.dumps(
                {
                    "paper_only": False,
                    "account_alias": "ALPACA_PA1",
                    "generated_at_utc": t1.isoformat(),
                    "unprotected_shares_count": 9,
                }
            ),
            encoding="utf-8",
        )
        scrubbed_doc = poison_lane.write_status(
            gateway_ready=False, equity=None, observation=True, now_utc=t2
        )
        assert scrubbed_doc["unprotected_shares_count"] == 0
        assert scrubbed_doc["unprotected_shares_count_at_utc"] is None
        got_scrubbed = main._adverse_gap({}, {}, scrubbed_doc, plane="PAPER", now=t2, issues=[])
        assert got_scrubbed["adverse_report_status"] == "UNVERIFIED"
        assert got_scrubbed["adverse_unverified_reasons"] == ["BROKER_ORIGINAL_TIME_UNKNOWN"]

        # Legacy prior with native_submitter_wired=False must never fabricate BROKER/ZERO
        # either directly or after an observer tick.
        unwired_dir = tmp_path / "unwired"
        unwired_dir.mkdir(parents=True, exist_ok=True)
        unwired_lane = IbkrPaperAdapter(manifest_dir=unwired_dir)
        legacy_unwired = {
            "paper_only": True,
            "live_execution_enabled": False,
            "account_alias": "IBKR_DU_4002",
            "generated_at_utc": t1.isoformat(),
            "native_submitter_wired": False,
            "unprotected_shares_count": 0,
        }
        got_legacy_unwired = main._adverse_gap(
            {}, {}, legacy_unwired, plane="PAPER", now=t1, issues=[]
        )
        assert got_legacy_unwired["adverse_report_status"] == "UNVERIFIED"
        assert got_legacy_unwired["adverse_unverified_reasons"] == ["BROKER_ORIGINAL_TIME_UNKNOWN"]
        unwired_lane.status_path.write_text(json.dumps(legacy_unwired), encoding="utf-8")
        unwired_doc = unwired_lane.write_status(
            gateway_ready=False, equity=None, observation=True, now_utc=t2
        )
        assert unwired_doc["unprotected_shares_count_at_utc"] is None
        got_unwired = main._adverse_gap({}, {}, unwired_doc, plane="PAPER", now=t2, issues=[])
        assert got_unwired["adverse_report_status"] == "UNVERIFIED"
        assert got_unwired["adverse_unverified_reasons"] == ["BROKER_ORIGINAL_TIME_UNKNOWN"]

        # Failed reconciliation on a different broker account must not reuse DU123456's timestamp.
        class _OtherAccountFailingSubmitter(_FailingSubmitter):
            def telemetry_snapshot(self, *, now_utc: datetime | None = None) -> dict[str, Any]:
                snap = super().telemetry_snapshot(now_utc=now_utc)
                snap["account_id"] = "DU999999"
                return snap

        other_sub: Any = _OtherAccountFailingSubmitter()
        lane.submitter = other_sub
        lane.reconcile_broker_state(now_utc=t2)
        other_doc = json.loads(lane.status_path.read_text(encoding="utf-8"))
        assert other_doc["account_id"] == "DU999999"
        assert other_doc["unprotected_shares_count_at_utc"] is None
        got_other = main._adverse_gap(
            {},
            {},
            other_doc,
            plane="PAPER",
            now=t2,
            issues=[],
            broker_metrics={"account_id": "DU999999"},
        )
        assert got_other["adverse_report_status"] == "UNVERIFIED"
        assert got_other["adverse_unverified_reasons"] == ["BROKER_ORIGINAL_TIME_UNKNOWN"]

        # Refused synthetic protective exit must not re-stamp cached count at t2.
        class _RefusedSyntheticSubmitter(_FakeSubmitter):
            def trigger_synthetic_protective_exit(self, **_: Any) -> dict[str, Any]:
                return {"triggered": False, "reason": "NO_POSITION"}

        lane.submitter = fake_submitter
        lane.write_status(
            gateway_ready=True,
            equity=None,
            observation=True,
            now_utc=t1,
            count_read_available=True,
        )
        refused_sub: Any = _RefusedSyntheticSubmitter()
        lane.submitter = refused_sub
        lane.trigger_synthetic_protective_exit(symbol="AAPL", mark_price=Decimal("100"), now_utc=t2)
        refused_doc = json.loads(lane.status_path.read_text(encoding="utf-8"))
        assert refused_doc["generated_at_utc"] == t2.isoformat()
        assert refused_doc["unprotected_shares_count_at_utc"] == t1.isoformat()
        assert refused_doc["submitter_telemetry_copied"] is True
