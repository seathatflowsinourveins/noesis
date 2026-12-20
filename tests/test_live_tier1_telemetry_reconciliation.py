from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import nautilus_mcp_server as mcp_srv  # noqa: E402
from scripts import refresh_live_tier1_telemetry as telemetry_refresher  # noqa: E402

from tier0_sota.live.performance import _collect_live_tier1_telemetry  # noqa: E402

_NOW = datetime(2026, 11, 30, 3, 25, 0, tzinfo=UTC)


def _fake_account() -> SimpleNamespace:
    return SimpleNamespace(
        status="ACTIVE",
        currency="USD",
        equity="10000.00",
        last_equity="9950.00",
        buying_power="10000.00",
        cash="9961.55",
        long_market_value="38.76",
        short_market_value="0",
        shorting_enabled=False,
        pattern_day_trader=False,
        daytrade_count=0,
        trading_blocked=False,
        account_blocked=False,
        multiplier="1",
    )


def _fake_position(
    symbol: str,
    *,
    qty: str,
    avg_entry_price: str,
    current_price: str,
    side: str = "long",
    unrealized_pl: str = "0.31",
    unrealized_plpc: str = "0.008",
) -> SimpleNamespace:
    return SimpleNamespace(
        symbol=symbol,
        side=side,
        qty=qty,
        avg_entry_price=avg_entry_price,
        current_price=current_price,
        market_value=str(float(qty) * float(current_price)),
        cost_basis=str(float(qty) * float(avg_entry_price)),
        unrealized_pl=unrealized_pl,
        unrealized_plpc=unrealized_plpc,
    )


def _fake_stop_order(
    symbol: str,
    *,
    qty: str,
    stop_price: str,
    side: str = "sell",
    order_type: str = "stop",
    extended_hours: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        symbol=symbol,
        side=side,
        type=order_type,
        order_class="simple",
        status="accepted",
        qty=qty,
        filled_qty="0",
        stop_price=stop_price,
        limit_price=None,
        trail_price=None,
        trail_percent=None,
        extended_hours=extended_hours,
        time_in_force="gtc",
    )


def _write_live_manifests(
    tmp_path: Path,
    *,
    coverage: dict[str, Any] | None = None,
    exec_status: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    manifest_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    live_dir.mkdir(parents=True, exist_ok=True)
    if coverage is not None:
        (live_dir / "lossless_coverage_manifest.json").write_text(
            json.dumps(coverage), encoding="utf-8"
        )
    if exec_status is not None:
        (live_dir / "paper_farm_execution_status.json").write_text(
            json.dumps(exec_status), encoding="utf-8"
        )
    return manifest_dir, live_dir


def _base_coverage(
    *,
    generated_at_utc: str | None = None,
    session: str = "OVERNIGHT",
    complete: bool = True,
    environment: str = "LIVE",
    paper_only: bool = False,
    orders_unreadable_accounts: list[str] | None = None,
    rows: list[dict[str, Any]] | None = None,
    entry_hold: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "tier0.lossless-coverage.v1",
        "generated_at_utc": generated_at_utc or (_NOW - timedelta(seconds=3)).isoformat(),
        "environment": environment,
        "paper_only": paper_only,
        "live_execution_enabled": False,
        "session": session,
        "complete": complete,
        "orders_unreadable_accounts": orders_unreadable_accounts or [],
        "unprotected_shares_count": sum(
            int(r.get("unprotected_shares_count", 0)) for r in (rows or [])
        ),
        "all_shares_protected": all(
            int(r.get("unprotected_shares_count", 0)) == 0 for r in (rows or [])
        ),
        "share_protection_table": rows or [],
        "entry_hold": entry_hold or {"held": False, "cause": None, "positions": []},
    }


def _base_exec_status(
    *,
    generated_at_utc: str | None = None,
    status: str = "SUPERVISING",
    paper_only: bool = False,
    active_session: str = "OVERNIGHT",
    active_positions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "generated_at_utc": generated_at_utc or (_NOW - timedelta(seconds=2)).isoformat(),
        "status": status,
        "active_session": active_session,
        "paper_only": paper_only,
        "live_execution_enabled": False,
        "active_positions": active_positions or [],
    }


@pytest.mark.parametrize("session_name", ["OVERNIGHT", "PRE_MARKET", "AFTER_HOURS"])
def test_reconciles_synthetic_tick_supervised_and_gain_lock_across_offhours(
    tmp_path: Path, session_name: str
) -> None:
    manifest_dir, _ = _write_live_manifests(
        tmp_path,
        coverage=_base_coverage(
            session=session_name,
            rows=[
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "SOXL",
                    "side": "LONG",
                    "whole_shares": 1,
                    "resting_stop_shares": 0,
                    "natively_protected_shares": 0,
                    "synthetically_supervised_shares": 1,
                    "unprotected_shares_count": 0,
                    "mode": "SYNTHETIC_TICK_SUPERVISED",
                    "unprotected_reason": None,
                    "native_stop_order_ids": ["aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"],
                    "guard_client_order_id": "guard-123456789-secret",
                    "protection_fault_code": None,
                    "protection_fault_count": 0,
                }
            ],
        ),
        exec_status=_base_exec_status(
            active_session=session_name,
            active_positions=[
                {
                    "symbol": "SOXL",
                    "account": "ALPACA_LIVE1",
                    "side": "LONG",
                    "qty": 1.0,
                    "entry_price": 38.4499,
                    "initial_stop": 38.05,
                    "active_stop": 38.76,
                    "lock_tier": 2,
                    "peak_favorable_px": 38.90,
                    "fast_sell_armed": True,
                    "exit_triggered": False,
                    "execution_mechanism": "SYNTHETIC_BOATS_COLLARED_LIMIT",
                    "trailing_schedule": "tight_near_lossless",
                    "client_order_id": "cid-should-never-leak",
                    "broker_order_id": "11111111-2222-4333-8444-555555555555",
                    "broker_stop_order_id": "66666666-7777-4888-8999-000000000000",
                    "lifecycle_id": "lc-987654321",
                }
            ],
        ),
    )

    manifest = telemetry_refresher.build_tier1_telemetry_manifest_from_snapshot(
        account=_fake_account(),
        raw_positions=[
            _fake_position("SOXL", qty="1", avg_entry_price="38.4499", current_price="38.88")
        ],
        raw_orders=[],
        manifest_dir=manifest_dir,
        now_utc=_NOW,
        active_session=session_name,
        risk_sha="0" * 64,
    )
    payload_text = json.dumps(manifest, indent=2)
    telemetry_refresher._assert_sanitized(payload_text)

    assert manifest["live_protected_shares_count"] == 1
    assert manifest["live_unprotected_shares_count"] == 0
    assert manifest["all_live_shares_protected"] is True
    assert manifest["native_resting_protected_shares"] == 0
    assert manifest["native_resting_unprotected_shares"] == 1
    assert manifest["natively_protected_shares"] == 0
    assert manifest["synthetically_supervised_shares"] == 1
    assert manifest["supervisor_reconciliation"]["reconciled_with_synthetic_coverage"] is True

    pos = manifest["open_positions"][0]
    assert pos["protected_shares"] == 1
    assert pos["unprotected_shares"] == 0
    assert pos["native_resting_protected_shares"] == 0
    assert pos["native_resting_unprotected_shares"] == 1
    assert pos["synthetically_supervised_shares"] == 1
    assert pos["extended_hours_protective_stop_shares"] == 1
    assert pos["native_extended_hours_protective_stop_shares"] == 0
    assert pos["existing_stops_rule_612_compliant"] is True
    assert pos["supervision_mode"] == "SYNTHETIC_TICK_SUPERVISED"
    assert pos["lock_tier"] == 2
    assert pos["active_stop"] == pytest.approx(38.76)
    assert pos["peak_favorable_px"] == pytest.approx(38.90)
    assert pos["fast_sell_armed"] is True

    (manifest_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        payload_text, encoding="utf-8"
    )
    # Keep the producer and consumer on the same synthetic clock across session cases.
    with patch("tier0_sota.live.performance.datetime", wraps=datetime) as clock:
        for age in (61, 65, 180):
            clock.now.return_value = _NOW + timedelta(seconds=age)
            perf_t1 = _collect_live_tier1_telemetry(manifest_dir)
            assert perf_t1["present"] and perf_t1["all_shares_protected"] is True
        clock.now.return_value = _NOW + timedelta(seconds=181)
        expired = _collect_live_tier1_telemetry(manifest_dir)
    assert expired["unprotected_shares_count"] is None
    assert expired["all_shares_protected"] is None
    assert expired["extended_hours_protected_ratio"] is None
    assert perf_t1["unprotected_shares_count"] == 0.0
    assert perf_t1["extended_hours_protected_ratio"] == 1.0
    assert perf_t1["all_shares_protected"] is True
    assert perf_t1["open_positions"][0]["rule612_compliant"] == 1.0


def test_rule_612_fails_when_synthetic_active_stop_exceeds_two_percent(tmp_path: Path) -> None:
    manifest_dir, _ = _write_live_manifests(
        tmp_path,
        coverage=_base_coverage(
            session="OVERNIGHT",
            rows=[
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "SOXL",
                    "side": "LONG",
                    "whole_shares": 2,
                    "natively_protected_shares": 0,
                    "synthetically_supervised_shares": 2,
                    "unprotected_shares_count": 0,
                    "mode": "SYNTHETIC_TICK_SUPERVISED",
                }
            ],
        ),
        exec_status=_base_exec_status(
            active_positions=[
                {
                    "symbol": "SOXL",
                    "account": "ALPACA_LIVE1",
                    "side": "LONG",
                    "active_stop": 95.0,  # 5% below 100.0 -> violates Rule-612 (<= 2%)
                    "lock_tier": 0,
                }
            ]
        ),
    )

    manifest = telemetry_refresher.build_tier1_telemetry_manifest_from_snapshot(
        account=_fake_account(),
        raw_positions=[
            _fake_position("SOXL", qty="2", avg_entry_price="100.00", current_price="99.00")
        ],
        raw_orders=[],
        manifest_dir=manifest_dir,
        now_utc=_NOW,
        active_session="OVERNIGHT",
        risk_sha="0" * 64,
    )
    assert manifest["live_unprotected_shares_count"] == 0
    assert manifest["open_positions"][0]["existing_stops_rule_612_compliant"] is False


@pytest.mark.parametrize(
    ("cov_kwargs", "active_session"),
    [
        ({"generated_at_utc": (_NOW - timedelta(seconds=65)).isoformat()}, "OVERNIGHT"),
        ({"complete": False}, "OVERNIGHT"),
        ({"orders_unreadable_accounts": ["ALPACA_LIVE1"]}, "OVERNIGHT"),
        ({"environment": "PAPER"}, "OVERNIGHT"),
        ({"paper_only": True}, "OVERNIGHT"),
        ({"session": "RTH"}, "OVERNIGHT"),
        ({"session": "CLOSED"}, "CLOSED"),
    ],
)
def test_fail_closed_when_coverage_stale_incomplete_wrong_env_or_session(
    tmp_path: Path, cov_kwargs: dict[str, Any], active_session: str
) -> None:
    rows = [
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
    ]
    manifest_dir, _ = _write_live_manifests(
        tmp_path,
        coverage=_base_coverage(rows=rows, **cov_kwargs),
        exec_status=_base_exec_status(active_session=active_session),
    )

    manifest = telemetry_refresher.build_tier1_telemetry_manifest_from_snapshot(
        account=_fake_account(),
        raw_positions=[
            _fake_position("SOXL", qty="1", avg_entry_price="38.45", current_price="38.88")
        ],
        raw_orders=[],
        manifest_dir=manifest_dir,
        now_utc=_NOW,
        active_session=active_session,
        risk_sha="0" * 64,
    )
    assert manifest["live_protected_shares_count"] == 0
    assert manifest["live_unprotected_shares_count"] == 1
    assert manifest["all_live_shares_protected"] is False
    assert manifest["synthetically_supervised_shares"] == 0
    assert manifest["supervisor_reconciliation"]["reconciled_with_synthetic_coverage"] is False
    assert manifest["open_positions"][0]["supervision_mode"] == "UNPROTECTED:NO_SUPERVISOR_COVERAGE"


def test_missing_manifests_and_coverage_without_exec_status(tmp_path: Path) -> None:
    # 1. Both missing -> fail-closed to native resting stops
    manifest_dir = tmp_path / "case1" / "manifests"
    manifest_dir.mkdir(parents=True)
    m_missing = telemetry_refresher.build_tier1_telemetry_manifest_from_snapshot(
        account=_fake_account(),
        raw_positions=[
            _fake_position("SOXL", qty="2", avg_entry_price="38.45", current_price="38.88")
        ],
        raw_orders=[],
        manifest_dir=manifest_dir,
        now_utc=_NOW,
        active_session="OVERNIGHT",
        risk_sha="0" * 64,
    )
    assert m_missing["live_unprotected_shares_count"] == 2
    assert m_missing["all_live_shares_protected"] is False

    # 2. Fresh coverage present, exec_status missing -> shares reconciled, Rule-612 stays False
    manifest_dir2, _ = _write_live_manifests(
        tmp_path / "case2",
        coverage=_base_coverage(
            session="OVERNIGHT",
            rows=[
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "SOXL",
                    "side": "LONG",
                    "whole_shares": 2,
                    "natively_protected_shares": 0,
                    "synthetically_supervised_shares": 2,
                    "unprotected_shares_count": 0,
                    "mode": "SYNTHETIC_TICK_SUPERVISED",
                }
            ],
        ),
        exec_status=None,
    )
    m_cov_only = telemetry_refresher.build_tier1_telemetry_manifest_from_snapshot(
        account=_fake_account(),
        raw_positions=[
            _fake_position("SOXL", qty="2", avg_entry_price="38.45", current_price="38.88")
        ],
        raw_orders=[],
        manifest_dir=manifest_dir2,
        now_utc=_NOW,
        active_session="OVERNIGHT",
        risk_sha="0" * 64,
    )
    assert m_cov_only["live_protected_shares_count"] == 2
    assert m_cov_only["live_unprotected_shares_count"] == 0
    assert m_cov_only["all_live_shares_protected"] is True
    assert m_cov_only["open_positions"][0]["extended_hours_protective_stop_shares"] == 2
    assert m_cov_only["open_positions"][0]["existing_stops_rule_612_compliant"] is False


def test_symbol_and_whole_shares_mismatch_fails_closed_per_symbol(tmp_path: Path) -> None:
    manifest_dir, _ = _write_live_manifests(
        tmp_path,
        coverage=_base_coverage(
            session="OVERNIGHT",
            rows=[
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "SOXL",
                    "side": "LONG",
                    "whole_shares": 1,
                    "natively_protected_shares": 0,
                    "synthetically_supervised_shares": 1,
                    "unprotected_shares_count": 0,
                    "mode": "SYNTHETIC_TICK_SUPERVISED",
                },
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "TSLA",
                    "side": "LONG",
                    "whole_shares": 1,  # broker actually holds 3 -> mismatch!
                    "natively_protected_shares": 0,
                    "synthetically_supervised_shares": 1,
                    "unprotected_shares_count": 0,
                    "mode": "SYNTHETIC_TICK_SUPERVISED",
                },
            ],
        ),
        exec_status=_base_exec_status(
            active_positions=[
                {"symbol": "SOXL", "account": "ALPACA_LIVE1", "side": "LONG", "active_stop": 38.51}
            ]
        ),
    )

    manifest = telemetry_refresher.build_tier1_telemetry_manifest_from_snapshot(
        account=_fake_account(),
        raw_positions=[
            _fake_position("NVDA", qty="5", avg_entry_price="140.0", current_price="141.0"),
            _fake_position("SOXL", qty="1", avg_entry_price="38.45", current_price="38.88"),
            _fake_position("TSLA", qty="3", avg_entry_price="350.0", current_price="352.0"),
        ],
        raw_orders=[],
        manifest_dir=manifest_dir,
        now_utc=_NOW,
        active_session="OVERNIGHT",
        risk_sha="0" * 64,
    )
    by_sym = {p["symbol"]: p for p in manifest["open_positions"]}
    assert by_sym["SOXL"]["protected_shares"] == 1
    assert by_sym["SOXL"]["unprotected_shares"] == 0
    assert by_sym["NVDA"]["protected_shares"] == 0
    assert by_sym["NVDA"]["unprotected_shares"] == 5
    assert by_sym["TSLA"]["protected_shares"] == 0
    assert by_sym["TSLA"]["unprotected_shares"] == 3
    assert manifest["live_protected_shares_count"] == 1
    assert manifest["live_unprotected_shares_count"] == 8
    assert manifest["all_live_shares_protected"] is False


def test_fractional_shares_preserve_fractional_unprotected_remainder(tmp_path: Path) -> None:
    manifest_dir, _ = _write_live_manifests(
        tmp_path,
        coverage=_base_coverage(
            session="OVERNIGHT",
            rows=[
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "SOXL",
                    "side": "LONG",
                    "whole_shares": 2,
                    "natively_protected_shares": 0,
                    "synthetically_supervised_shares": 2,
                    "unprotected_shares_count": 0,
                    "mode": "SYNTHETIC_TICK_SUPERVISED",
                }
            ],
        ),
        exec_status=_base_exec_status(
            active_positions=[
                {"symbol": "SOXL", "account": "ALPACA_LIVE1", "side": "LONG", "active_stop": 38.51}
            ]
        ),
    )

    manifest = telemetry_refresher.build_tier1_telemetry_manifest_from_snapshot(
        account=_fake_account(),
        raw_positions=[
            _fake_position("SOXL", qty="2.5", avg_entry_price="38.45", current_price="38.88")
        ],
        raw_orders=[],
        manifest_dir=manifest_dir,
        now_utc=_NOW,
        active_session="OVERNIGHT",
        risk_sha="0" * 64,
    )
    pos = manifest["open_positions"][0]
    assert pos["protected_shares"] == 2
    assert pos["unprotected_shares"] == pytest.approx(0.5)
    assert pos["existing_stops_rule_612_compliant"] is False
    assert manifest["live_unprotected_shares_count"] == pytest.approx(0.5)
    assert manifest["all_live_shares_protected"] is False


def test_rth_partial_native_plus_synthetic_reconciliation(tmp_path: Path) -> None:
    manifest_dir, _ = _write_live_manifests(
        tmp_path,
        coverage=_base_coverage(
            session="RTH",
            rows=[
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "SOXL",
                    "side": "LONG",
                    "whole_shares": 10,
                    "resting_stop_shares": 4,
                    "natively_protected_shares": 4,
                    "synthetically_supervised_shares": 6,
                    "unprotected_shares_count": 0,
                    "mode": "NATIVE_PARTIAL",
                }
            ],
        ),
        exec_status=_base_exec_status(
            active_session="RTH",
            active_positions=[
                {
                    "symbol": "SOXL",
                    "account": "ALPACA_LIVE1",
                    "side": "LONG",
                    "active_stop": 38.51,
                    "lock_tier": 1,
                }
            ],
        ),
    )

    manifest = telemetry_refresher.build_tier1_telemetry_manifest_from_snapshot(
        account=_fake_account(),
        raw_positions=[
            _fake_position("SOXL", qty="10", avg_entry_price="38.45", current_price="38.88")
        ],
        raw_orders=[
            _fake_stop_order("SOXL", qty="4", stop_price="38.20", extended_hours=False),
        ],
        manifest_dir=manifest_dir,
        now_utc=_NOW,
        active_session="RTH",
        risk_sha="0" * 64,
    )
    pos = manifest["open_positions"][0]
    assert pos["native_resting_protected_shares"] == 4
    assert pos["native_resting_unprotected_shares"] == 6
    assert pos["natively_protected_shares"] == 4
    assert pos["synthetically_supervised_shares"] == 6
    assert pos["protected_shares"] == 10
    assert pos["unprotected_shares"] == 0
    assert pos["existing_stops_rule_612_compliant"] is True
    assert manifest["all_live_shares_protected"] is True


def test_exit_refused_http_403_fault_preserved(tmp_path: Path) -> None:
    manifest_dir, _ = _write_live_manifests(
        tmp_path,
        coverage=_base_coverage(
            session="OVERNIGHT",
            rows=[
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "SOXL",
                    "side": "LONG",
                    "whole_shares": 1,
                    "resting_stop_shares": 0,
                    "natively_protected_shares": 0,
                    "synthetically_supervised_shares": 0,
                    "unprotected_shares_count": 1,
                    "mode": "UNPROTECTED:EXIT_REFUSED_HTTP_403",
                    "unprotected_reason": "EXIT_REFUSED_HTTP_403",
                    "protection_fault_code": "EXIT_REFUSED_HTTP_403",
                    "protection_fault_count": 15,
                    "exit_in_flight": True,
                }
            ],
            entry_hold={
                "held": True,
                "cause": "PROTECTION_GAP",
                "since_utc": (_NOW - timedelta(seconds=30)).isoformat(),
                "positions": ["ALPACA_LIVE1:SOXL"],
                "holds_total": 3,
                "last_cleared_utc": None,
                "client_order_id": "must-not-copy",
            },
        ),
        exec_status=_base_exec_status(
            status="ENTRY_HELD",
            active_positions=[
                {
                    "symbol": "SOXL",
                    "account": "ALPACA_LIVE1",
                    "side": "LONG",
                    "active_stop": 38.76,
                    "lock_tier": 2,
                    "exit_triggered": True,
                    "protection_fault_code": "EXIT_REFUSED_HTTP_403",
                    "protection_fault_count": 15,
                }
            ],
        ),
    )

    manifest = telemetry_refresher.build_tier1_telemetry_manifest_from_snapshot(
        account=_fake_account(),
        raw_positions=[
            _fake_position("SOXL", qty="1", avg_entry_price="38.45", current_price="38.70")
        ],
        raw_orders=[],
        manifest_dir=manifest_dir,
        now_utc=_NOW,
        active_session="OVERNIGHT",
        risk_sha="0" * 64,
    )
    telemetry_refresher._assert_sanitized(json.dumps(manifest))

    pos = manifest["open_positions"][0]
    assert manifest["live_unprotected_shares_count"] == 1
    assert manifest["all_live_shares_protected"] is False
    assert pos["synthetically_supervised_shares"] == 0
    assert pos["supervision_mode"] == "UNPROTECTED:EXIT_REFUSED_HTTP_403"
    assert pos["protection_fault_code"] == "EXIT_REFUSED_HTTP_403"
    assert pos["protection_fault_count"] == 15
    assert manifest["entry_hold"]["held"] is True
    assert manifest["entry_hold"]["cause"] == "PROTECTION_GAP"
    assert "client_order_id" not in manifest["entry_hold"]


def test_mcp_get_live_tier_status_manifest_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    obs_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live" / "manifests"
    obs_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)

    obs_path = obs_dir / "live_account_tier1_telemetry_manifest.json"
    cov_path = live_dir / "lossless_coverage_manifest.json"
    promo_path = live_dir / "live_promotion_state.json"

    promo_path.write_text(
        json.dumps(
            {
                "schema": "tier0.live-promotion-state.v1",
                "legs": {
                    "LONG": {"status": "PAPER", "live_entry_eligible": False, "latched": False}
                },
            }
        ),
        encoding="utf-8",
    )
    obs_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "live_execution_enabled": False,
                "live_unprotected_shares_count": 1,
                "native_resting_unprotected_shares": 1,
            }
        ),
        encoding="utf-8",
    )

    now = datetime.now(UTC)
    # 1. Fresh & complete lossless_coverage overrides stale/native-only observer
    cov_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": (now - timedelta(seconds=4)).isoformat(),
                "environment": "LIVE",
                "paper_only": False,
                "complete": True,
                "orders_unreadable_accounts": [],
                "unprotected_shares_count": 0,
            }
        ),
        encoding="utf-8",
    )
    res_fresh = mcp_srv.get_live_tier_status_manifest()
    assert res_fresh["unprotected_shares_count"] == 0
    assert res_fresh["native_resting_unprotected_shares"] == 1
    assert res_fresh["unprotected_shares_source"] == "lossless_coverage"
    assert res_fresh["lossless_coverage_fresh"] is True
    assert res_fresh["lossless_coverage_complete"] is True

    # 2. Stale lossless_coverage -> falls back to observer
    cov_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": (now - timedelta(seconds=120)).isoformat(),
                "environment": "LIVE",
                "paper_only": False,
                "complete": True,
                "unprotected_shares_count": 0,
            }
        ),
        encoding="utf-8",
    )
    res_stale = mcp_srv.get_live_tier_status_manifest()
    assert res_stale["unprotected_shares_count"] == 1
    assert res_stale["unprotected_shares_source"] == "observer"
    assert res_stale["lossless_coverage_fresh"] is False

    # 3. Incomplete lossless_coverage -> falls back to observer
    cov_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": (now - timedelta(seconds=2)).isoformat(),
                "environment": "LIVE",
                "paper_only": False,
                "complete": False,
                "unprotected_shares_count": 0,
            }
        ),
        encoding="utf-8",
    )
    res_incomplete = mcp_srv.get_live_tier_status_manifest()
    assert res_incomplete["unprotected_shares_count"] == 1
    assert res_incomplete["unprotected_shares_source"] == "observer"
    assert res_incomplete["lossless_coverage_complete"] is False

    # 4. Missing observer with fresh complete lossless_coverage -> uses lossless_coverage
    obs_path.unlink()
    cov_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": (now - timedelta(seconds=2)).isoformat(),
                "environment": "LIVE",
                "paper_only": False,
                "complete": True,
                "unprotected_shares_count": 0,
            }
        ),
        encoding="utf-8",
    )
    res_no_obs = mcp_srv.get_live_tier_status_manifest()
    assert res_no_obs["unprotected_shares_count"] == 0
    assert res_no_obs["native_resting_unprotected_shares"] is None
    assert res_no_obs["unprotected_shares_source"] == "lossless_coverage"


@pytest.mark.parametrize(
    ("active_stop", "expected_r612"),
    [
        (98.50, True),  # SHORT gain-locked below 100.00 entry
        (101.50, True),  # SHORT within 2% loss cap
        (102.50, False),  # SHORT exceeds 2% loss cap
    ],
)
def test_short_position_synthetic_coverage_and_rule_612(
    tmp_path: Path, active_stop: float, expected_r612: bool
) -> None:
    manifest_dir, _ = _write_live_manifests(
        tmp_path,
        coverage=_base_coverage(
            session="OVERNIGHT",
            rows=[
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "TSLA",
                    "side": "SHORT",
                    "whole_shares": 3,
                    "natively_protected_shares": 0,
                    "synthetically_supervised_shares": 3,
                    "unprotected_shares_count": 0,
                    "mode": "SYNTHETIC_TICK_SUPERVISED",
                }
            ],
        ),
        exec_status=_base_exec_status(
            active_session="OVERNIGHT",
            active_positions=[
                {
                    "symbol": "TSLA",
                    "account": "ALPACA_LIVE1",
                    "side": "SHORT",
                    "active_stop": active_stop,
                    "lock_tier": 1 if active_stop < 100.0 else 0,
                }
            ],
        ),
    )

    manifest = telemetry_refresher.build_tier1_telemetry_manifest_from_snapshot(
        account=_fake_account(),
        raw_positions=[
            _fake_position(
                "TSLA",
                qty="-3",
                side="short",
                avg_entry_price="100.00",
                current_price="99.00",
            )
        ],
        raw_orders=[],
        manifest_dir=manifest_dir,
        now_utc=_NOW,
        active_session="OVERNIGHT",
        risk_sha="0" * 64,
    )
    pos = manifest["open_positions"][0]
    assert pos["side"] == "SHORT"
    assert pos["qty"] == 3
    assert pos["protected_shares"] == 3
    assert pos["unprotected_shares"] == 0
    assert pos["synthetically_supervised_shares"] == 3
    assert pos["existing_stops_rule_612_compliant"] is expected_r612


def test_zero_effective_shares_rejects_protected_mode_and_handles_non_numeric_ints(
    tmp_path: Path,
) -> None:
    manifest_dir, _ = _write_live_manifests(
        tmp_path,
        coverage=_base_coverage(
            session="OVERNIGHT",
            rows=[
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "SOXL",
                    "side": "LONG",
                    "whole_shares": 2,
                    "natively_protected_shares": 0,
                    "synthetically_supervised_shares": 0,
                    "unprotected_shares_count": 2,
                    "mode": "SYNTHETIC_TICK_SUPERVISED",
                    "unprotected_reason": None,
                    "protection_fault_count": "invalid",
                }
            ],
        ),
        exec_status=_base_exec_status(
            active_positions=[
                {
                    "symbol": "SOXL",
                    "account": "ALPACA_LIVE1",
                    "side": "LONG",
                    "lock_tier": "not-an-int",
                    "protection_fault_count": True,
                }
            ]
        ),
    )

    manifest = telemetry_refresher.build_tier1_telemetry_manifest_from_snapshot(
        account=_fake_account(),
        raw_positions=[
            _fake_position("SOXL", qty="2", avg_entry_price="38.45", current_price="38.20")
        ],
        raw_orders=[],
        manifest_dir=manifest_dir,
        now_utc=_NOW,
        active_session="OVERNIGHT",
        risk_sha="0" * 64,
    )
    pos = manifest["open_positions"][0]
    assert manifest["all_live_shares_protected"] is False
    assert manifest["live_unprotected_shares_count"] == 2
    assert pos["supervision_mode"] == "UNPROTECTED:NO_COVERAGE_SHARES"
    assert pos["unprotected_reason"] == "NO_SUPERVISOR_COVERAGE"
    assert pos["lock_tier"] == 0
    assert pos["protection_fault_count"] == 0

    for forbidden in (
        "broker_stop_order_id",
        "guard_client_order_id",
        "native_stop_order_ids",
        "lifecycle_id",
    ):
        with pytest.raises(ValueError, match="Sanitization failure"):
            telemetry_refresher._assert_sanitized(json.dumps({forbidden: "safe-str"}))


def test_mcp_strictness_missing_env_bool_count_and_fresher_observer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime.now(UTC)
    assert mcp_srv._is_fresh_complete_coverage(
        {
            "complete": True,
            "unprotected_shares_count": 0,
            "generated_at_utc": (now - timedelta(seconds=2)).isoformat(),
        },
        now_utc=now,
    ) == (False, None)
    assert mcp_srv._is_fresh_complete_coverage(
        {
            "environment": "LIVE",
            "paper_only": False,
            "complete": True,
            "unprotected_shares_count": False,
            "generated_at_utc": (now - timedelta(seconds=2)).isoformat(),
        },
        now_utc=now,
    ) == (False, None)

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    obs_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live" / "manifests"
    obs_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)
    (live_dir / "live_promotion_state.json").write_text(
        json.dumps({"schema": "tier0.live-promotion-state.v1", "legs": {}}),
        encoding="utf-8",
    )
    (obs_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": (now - timedelta(seconds=2)).isoformat(),
                "live_execution_enabled": False,
                "live_unprotected_shares_count": 10,
                "native_resting_unprotected_shares": 10,
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": (now - timedelta(seconds=55)).isoformat(),
                "environment": "LIVE",
                "paper_only": False,
                "complete": True,
                "orders_unreadable_accounts": [],
                "unprotected_shares_count": 0,
            }
        ),
        encoding="utf-8",
    )

    res = mcp_srv.get_live_tier_status_manifest()
    assert res["lossless_coverage_fresh"] is True
    assert res["unprotected_shares_count"] == 10
    assert res["unprotected_shares_source"] == "observer_fresher"
    assert res["observer_age_secs"] is not None


@pytest.mark.parametrize("bad_unprot", ["bad", -1, -0.5, float("nan"), float("inf"), True])
def test_mcp_coverage_rejects_non_finite_negative_string_or_bool_unprotected_count(
    bad_unprot: object,
) -> None:
    now = datetime.now(UTC)
    assert mcp_srv._is_fresh_complete_coverage(
        {
            "environment": "LIVE",
            "paper_only": False,
            "complete": True,
            "unprotected_shares_count": bad_unprot,
            "generated_at_utc": (now - timedelta(seconds=2)).isoformat(),
        },
        now_utc=now,
    ) == (False, None)


def test_explicit_alpaca_live1_row_not_overwritten_by_later_blank_account_row(
    tmp_path: Path,
) -> None:
    manifest_dir, _ = _write_live_manifests(
        tmp_path,
        coverage=_base_coverage(
            session="OVERNIGHT",
            rows=[
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "SOXL",
                    "side": "LONG",
                    "whole_shares": 2,
                    "natively_protected_shares": 0,
                    "synthetically_supervised_shares": 2,
                    "unprotected_shares_count": 0,
                    "mode": "SYNTHETIC_TICK_SUPERVISED",
                },
                {
                    "account": "",
                    "symbol": "SOXL",
                    "side": "LONG",
                    "whole_shares": 2,
                    "natively_protected_shares": 0,
                    "synthetically_supervised_shares": 0,
                    "unprotected_shares_count": 2,
                    "mode": "UNPROTECTED:NO_SUPERVISOR_COVERAGE",
                },
            ],
        ),
        exec_status=_base_exec_status(
            active_session="OVERNIGHT",
            active_positions=[
                {
                    "symbol": "SOXL",
                    "account": "ALPACA_LIVE1",
                    "side": "LONG",
                    "active_stop": 38.75,
                    "lock_tier": 2,
                },
                {
                    "symbol": "SOXL",
                    "account": "",
                    "side": "LONG",
                    "active_stop": 30.00,
                    "lock_tier": 0,
                },
            ],
        ),
    )

    manifest = telemetry_refresher.build_tier1_telemetry_manifest_from_snapshot(
        account=_fake_account(),
        raw_positions=[
            _fake_position("SOXL", qty="2", avg_entry_price="38.45", current_price="38.90")
        ],
        raw_orders=[],
        manifest_dir=manifest_dir,
        now_utc=_NOW,
        active_session="OVERNIGHT",
        risk_sha="0" * 64,
    )
    assert manifest["all_live_shares_protected"] is True
    assert manifest["live_unprotected_shares_count"] == 0
    pos = manifest["open_positions"][0]
    assert pos["supervision_mode"] == "SYNTHETIC_TICK_SUPERVISED"
    assert pos["synthetically_supervised_shares"] == 2
    assert pos["lock_tier"] == 2
    assert pos["active_stop"] == 38.75


def test_safe_int_rejects_non_finite_floats_and_overflow_in_telemetry(
    tmp_path: Path,
) -> None:
    assert telemetry_refresher._safe_int(float("inf")) == 0
    assert telemetry_refresher._safe_int(float("-inf")) == 0
    assert telemetry_refresher._safe_int(float("nan")) == 0
    assert telemetry_refresher._safe_int(True) == 0
    assert telemetry_refresher._safe_int(float("inf"), 9) == 9

    manifest_dir, _ = _write_live_manifests(
        tmp_path,
        coverage=_base_coverage(
            session="OVERNIGHT",
            rows=[
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "SOXL",
                    "side": "LONG",
                    "whole_shares": 2,
                    "natively_protected_shares": 0,
                    "synthetically_supervised_shares": 2,
                    "unprotected_shares_count": 0,
                    "mode": "SYNTHETIC_TICK_SUPERVISED",
                    "protection_fault_count": float("inf"),
                }
            ],
        ),
        exec_status=_base_exec_status(
            active_session="OVERNIGHT",
            active_positions=[
                {
                    "symbol": "SOXL",
                    "account": "ALPACA_LIVE1",
                    "side": "LONG",
                    "active_stop": 38.75,
                    "lock_tier": float("nan"),
                    "protection_fault_count": float("-inf"),
                }
            ],
        ),
    )

    manifest = telemetry_refresher.build_tier1_telemetry_manifest_from_snapshot(
        account=_fake_account(),
        raw_positions=[
            _fake_position("SOXL", qty="2", avg_entry_price="38.45", current_price="38.90")
        ],
        raw_orders=[],
        manifest_dir=manifest_dir,
        now_utc=_NOW,
        active_session="OVERNIGHT",
        risk_sha="0" * 64,
    )
    pos = manifest["open_positions"][0]
    assert pos["lock_tier"] == 0
    assert pos["protection_fault_count"] == 0


def test_wave8_tier1_telemetry_ratelimit_micro_live_adverse_cut_and_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_dir, live_dir = _write_live_manifests(
        tmp_path,
        coverage={
            **_base_coverage(
                session="OVERNIGHT",
                rows=[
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
            ),
            "micro_live_1share_enabled": True,
            "rate_budget": {
                "ALPACA_LIVE1": {
                    "used_rpm_60s": 72,
                    "max_rpm": 1000,
                    "entry_modify_rpm_budget": 900,
                    "exit_reserve_rpm": 100,
                }
            },
        },
        exec_status={
            **_base_exec_status(
                active_session="OVERNIGHT",
                active_positions=[
                    {
                        "symbol": "SOXL",
                        "account": "ALPACA_LIVE1",
                        "side": "LONG",
                        "active_stop": 38.40,
                        "lock_tier": 0,
                        "adverse_below_entry_cut_armed": True,
                        "adverse_below_entry_trigger_px": 38.28,
                        "effective_non_noise_min_trail_pct": 0.0044,
                        "rapid_reentry_ready": True,
                    }
                ],
            ),
            "micro_live_1share_enabled": True,
            "micro_live_max_qty": 1,
            "orders_submitted_total": 3,
            "fills_confirmed_total": 2,
            "auto_reverses_dispatched_total": 1,
            "rapid_reentries_admitted_total": 1,
            "reentry_cooldown_blocks_total": 0,
            "adverse_below_entry_cuts_total": 1,
            "rate_budget_live_rpm": {
                "per_account": {
                    "ALPACA_LIVE1": {
                        "used_rpm_60s": 72,
                        "max_rpm": 1000,
                        "entry_modify_budget_rpm": 900,
                        "exit_reserve_rpm": 100,
                        "utilization_pct": 7.2,
                    }
                }
            },
        },
    )
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": _NOW.isoformat(),
                "ranked_count": 2,
                "macro_regime": {"regime": 1, "regime_label": "BULL"},
                "entries": [
                    {
                        "symbol": "MU",
                        "side": "BUY",
                        "stage": "EARLY_STAGE_IGNITION",
                        "early_ignition_detected": True,
                        "extreme_mover_eligible": True,
                    },
                    {
                        "symbol": "SNDQ",
                        "side": "SELL",
                        "setup_archetype": "PARABOLIC_PEAK_REVERSAL",
                        "extreme_mover_eligible": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    home_probe = "/" + "home" + "/sota/leaked/path"
    (manifest_dir / "nonstop_compounding_loop_status.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.nonstop-compounding-loop.v1",
                "completed_at_utc": _NOW.isoformat(),
                "next_scheduled_utc": (_NOW + timedelta(hours=2)).isoformat(),
                "interval_secs": 7200,
                "iteration": 44,
                "overall_verdict": "PASS",
                "stages": {"hidden": {"command": [home_probe]}},
                "compounding_totals": {"cycles_completed": 44, "optuna_trials_total": 153},
            }
        ),
        encoding="utf-8",
    )

    manifest = telemetry_refresher.build_tier1_telemetry_manifest_from_snapshot(
        account=_fake_account(),
        raw_positions=[
            _fake_position("SOXL", qty="1", avg_entry_price="38.45", current_price="38.42")
        ],
        raw_orders=[],
        manifest_dir=manifest_dir,
        now_utc=_NOW,
        active_session="OVERNIGHT",
        risk_sha="0" * 64,
        broker_ratelimit_headers={
            "X-Ratelimit-Limit": "1000",
            "X-Ratelimit-Remaining": "928",
            "X-Ratelimit-Reset": "1764473125",
        },
    )
    telemetry_refresher._assert_sanitized(json.dumps(manifest))
    assert home_probe not in json.dumps(manifest)
    assert manifest["rate_budget_utilization"]["used_rpm_60s"] == 72
    assert manifest["rate_budget_utilization"]["broker_ratelimit_limit"] == 1000
    assert manifest["rate_budget_utilization"]["broker_ratelimit_remaining"] == 928
    assert manifest["rate_budget_utilization"]["utilization_vs_broker_limit_pct"] == 7.2
    assert manifest["micro_live_1share"]["enabled"] is True
    assert manifest["micro_live_1share"]["max_qty"] == 1
    assert manifest["micro_live_1share"]["entries_submitted"] == 3
    assert manifest["micro_live_1share"]["adverse_below_entry_cuts_total"] == 1
    assert manifest["market_scanner_summary"]["early_long_count"] == 1
    assert manifest["market_scanner_summary"]["early_short_count"] == 1
    assert manifest["compounding_loop_summary"]["cycles_completed"] == 44
    pos = manifest["open_positions"][0]
    assert pos["adverse_below_entry_cut_armed"] is True
    assert pos["adverse_below_entry_trigger_px"] == 38.28
    assert pos["effective_non_noise_min_trail_pct"] == 0.0044

    # Persist observer & promotion state and verify MCP server surfaces Wave 8 fields cleanly.
    (manifest_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    (live_dir / "live_promotion_state.json").write_text(
        json.dumps(
            {
                "schema": "tier0.live-promotion-state.v1",
                "legs": {"LONG": {"status": "PAPER", "live_entry_eligible": False}},
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps({"schema_version": "tier0.paper-farm-live-performance.v1", "per_lane": {}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    mcp_tier = mcp_srv.get_live_tier_status_manifest()
    assert mcp_tier["ok"] is True
    assert mcp_tier["micro_live_1share"]["enabled"] is True
    assert mcp_tier["rate_budget_utilization"]["broker_ratelimit_limit"] == 1000
    assert mcp_tier["adverse_below_entry_cut"]["adverse_below_entry_cuts_total"] == 1
    assert mcp_tier["adverse_below_entry_cut"]["adverse_below_entry_armed_count"] == 1
    assert mcp_tier["early_movers_summary"]["early_long_count"] == 1
    assert mcp_tier["early_movers_summary"]["early_short_count"] == 1
    assert mcp_tier["compounding_status"]["cycles_completed"] == 44

    wl_res = mcp_srv.get_live_watchlist_manifest(
        str(manifest_dir / "live_whole_market_movers_manifest.json")
    )
    assert wl_res["ok"] is True
    assert wl_res["early_movers_by_side"]["early_long_count"] == 1
    assert wl_res["early_movers_by_side"]["early_short_count"] == 1

    pf_res = mcp_srv.get_live_performance_manifest(
        str(manifest_dir / "paper_farm_live_performance_manifest.json")
    )
    assert pf_res["ok"] is True
    assert pf_res["compounding_status"]["cycles_completed"] == 44
