"""Regression tests for Item 736 Urgent-6 / Item 665 Bug #8 / justfile / stale verdict / restic."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import refresh_live_tier1_telemetry as telemetry_refresher  # noqa: E402

from tier0_sota.live import paper_farm, performance, runner  # noqa: E402


def _extract_just_recipe_body(justfile_text: str, recipe_name: str) -> str:
    lines = justfile_text.splitlines()
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if re.match(rf"^{re.escape(recipe_name)}\s*:", line):
            start_idx = idx + 1
            break
    assert start_idx is not None, f"Recipe {recipe_name!r} not found in justfile"
    body: list[str] = []
    for line in lines[start_idx:]:
        if line and not line.startswith((" ", "\t")):
            break
        body.append(line)
    return "\n".join(body)


def test_justfile_premarket_and_eod_audit_wsl_default_uv_project_environment() -> None:
    """Urgent #2: premarket-wsl & eod-audit-wsl never expand bare $UV_PROJECT_ENVIRONMENT."""
    text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    bare_re = re.compile(r"(?<!\{)\$UV_PROJECT_ENVIRONMENT\b|\$\{UV_PROJECT_ENVIRONMENT\}")
    for recipe in ("premarket-wsl", "eod-audit-wsl"):
        body = _extract_just_recipe_body(text, recipe)
        assert "${UV_PROJECT_ENVIRONMENT:-$PWD/.venv}" in body, (
            f"{recipe} must fallback to ${{UV_PROJECT_ENVIRONMENT:-$PWD/.venv}}"
        )
        assert bare_re.search(body) is None, (
            f"{recipe} must not expand bare $UV_PROJECT_ENVIRONMENT under set -u"
        )


def test_item665_bug8a_partial_fills_memoize_exit_context_by_lane_and_order(
    tmp_path: Path,
) -> None:
    """Bug #8A (1): partial fills of one order_id reuse memoized capped outcome with 0 HTTP."""
    now = datetime(2026, 12, 9, 4, 18, 0, tzinfo=UTC)
    decisions: dict[str, tuple[Any, ...]] = {
        f"cid-soxl-decoy-{i:02d}": (
            "SOXL",
            "LONG",
            Decimal("38.00"),
            Decimal("38.00"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("37.50"),
            now - timedelta(minutes=30 - i),
        )
        for i in range(12)
    }
    oid = "30dce71e-soxl-partial"
    exec_ids = [f"2026120904180{i}::exec-soxl-{i}" for i in range(1, 5)]

    class _PartialBurstBroker:
        def __init__(self) -> None:
            self.order_lookups = 0
            self.client_id_lookups = 0
            self.parent_id_lookups = 0

        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if params.get("page_token") == exec_ids[-1]:
                return []
            return [
                {
                    "id": eid,
                    "order_id": oid,
                    "symbol": "SOXL",
                    "side": "sell",
                    "qty": "1",
                    "cum_qty": str(idx + 1),
                    "price": "38.25",
                    "transaction_time": (now + timedelta(seconds=idx)).isoformat(),
                }
                for idx, eid in enumerate(exec_ids)
            ]

        def get_order_by_id(self, order_id: str, req: Any = None) -> Any:
            if order_id == oid and req is None:
                self.order_lookups += 1
                return SimpleNamespace(
                    id=oid,
                    client_order_id="orphan-soxl-exit",
                    symbol="SOXL",
                    side=SimpleNamespace(value="sell"),
                    replaces=None,
                    created_at=now,
                    submitted_at=now,
                )
            self.parent_id_lookups += 1
            return SimpleNamespace(
                id=order_id,
                client_order_id=f"cid-{order_id}",
                symbol="SOXL",
                side=SimpleNamespace(value="buy"),
                legs=[],
            )

        def get_order_by_client_id(self, cid: str) -> Any:
            self.client_id_lookups += 1
            return SimpleNamespace(id=f"parent-{cid}", client_order_id=cid)

    broker = _PartialBurstBroker()
    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        con.execute(
            "CREATE TABLE paper_entry_decisions ("
            "client_order_id VARCHAR, symbol VARCHAR, side VARCHAR, "
            "decision_price DECIMAL(18,6), arrival_price DECIMAL(18,6), "
            "session VARCHAR, origin VARCHAR, annual_rate DECIMAL(18,6), "
            "prior_close DECIMAL(18,6), decided_at TIMESTAMPTZ)"
        )
        for cid, vals in decisions.items():
            con.execute(
                "INSERT INTO paper_entry_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [cid, *vals],
            )
    finally:
        con.close()

    assert runner.reconcile_fills(lane, data=None) == 0
    # Exactly 1 get_order_by_id for the order and <= default per-order candidate lookups total
    # across ALL 4 partial fills (memoized on fills 2, 3, 4!).
    assert broker.order_lookups == 1
    assert broker.client_id_lookups + broker.parent_id_lookups <= (
        runner._DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS_PER_ORDER
    )
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None
    assert outcome["reconcile_exit_context_cache_hits"] == 3
    assert outcome["reconcile_parked_fills_count"] == 4

    con = duckdb.connect(str(lane.duckdb_path), read_only=True)
    try:
        parked_eids = [
            r[0]
            for r in con.execute(
                "SELECT execution_id FROM paper_parked_fills "
                "WHERE lane='ALPACA_PA1' ORDER BY execution_id"
            ).fetchall()
        ]
        cursor = con.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
        ).fetchall()
    finally:
        con.close()
    assert parked_eids == exec_ids
    assert cursor == [(exec_ids[-1],)]


def test_item665_bug8a_active_midpage_cursor_advance_clears_false_stall_while_real_stall_fails(
    tmp_path: Path,
) -> None:
    """Bug #8A (2): fresh updated_at_utc prevents false stall; genuine stall still blocks."""
    now = datetime(2026, 12, 9, 4, 20, 0, tzinfo=UTC)
    stale_ok_ts = (now - timedelta(seconds=13545)).isoformat()
    fresh_advance_ts = (now - timedelta(seconds=12)).isoformat()
    old_tx_ts = (now - timedelta(hours=5)).isoformat()

    db_path = tmp_path / "paper_lane_pa1.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            "CREATE TABLE paper_activity_cursor ("
            "account VARCHAR PRIMARY KEY, page_token VARCHAR NOT NULL, "
            "updated_at_utc VARCHAR, last_tx_utc VARCHAR, last_reconcile_ok_utc VARCHAR)"
        )
        con.execute(
            "INSERT INTO paper_activity_cursor VALUES (?, ?, ?, ?, ?)",
            ["ALPACA_PA1", "20261208230000::tok-adv", fresh_advance_ts, old_tx_ts, stale_ok_ts],
        )
    finally:
        con.close()

    (tmp_path / "alpaca_pa1_live_automation_status.json").write_text(
        json.dumps(
            {
                "equity": 100000.0,
                "reconcile_status": "FAILING",
                "reconcile_faults": 1,
                "reconcile_parked_fills_count": 5,
                "generated_at_utc": now.isoformat(),
            }
        ),
        encoding="utf-8",
    )
    agg = performance.PaperPerformanceAggregator(tmp_path)
    active_doc = agg.aggregate(accounts=("ALPACA_PA1",), now_utc=now)
    lane_active = active_doc["per_lane"]["ALPACA_PA1"]
    assert lane_active["activity_cursor_lag_secs"] == pytest.approx(12.0, abs=0.5)
    assert not any(
        "activity_cursor_stalled_" in b for b in active_doc["paper_live_deployed_blockers"]
    )
    # Parked fills / reconcile faults still fail-closed on deployment.
    assert active_doc["paper_live_deployed"] is False

    # Genuine stall: BOTH updated_at_utc and last_reconcile_ok_utc older than 600s -> MUST block.
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            "UPDATE paper_activity_cursor SET updated_at_utc=? WHERE account='ALPACA_PA1'",
            [stale_ok_ts],
        )
    finally:
        con.close()
    stalled_doc = agg.aggregate(accounts=("ALPACA_PA1",), now_utc=now)
    lane_stalled = stalled_doc["per_lane"]["ALPACA_PA1"]
    assert lane_stalled["activity_cursor_lag_secs"] >= 13500.0
    assert any(
        "ALPACA_PA1:activity_cursor_stalled_" in b
        for b in stalled_doc["paper_live_deployed_blockers"]
    )


def test_item665_bug8b_preflight_paper_reconcile_health_gate_pass_and_degraded(
    tmp_path: Path,
) -> None:
    """Bug #8B: check_paper_farm_reconcile_health passes when healthy and fails DEGRADED."""
    bash = shutil.which("bash")
    assert bash is not None
    preflight = REPO_ROOT / "scripts" / "preflight_resume.sh"

    def _run_check(manifests_dir: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                bash,
                "-euo",
                "pipefail",
                "-c",
                'source "$1"; check_paper_farm_reconcile_health "$2"',
                "_",
                str(preflight),
                str(manifests_dir),
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    # 1. Absent evidence cannot verify a reconcile.
    absent_res = _run_check(tmp_path / "absent")
    assert absent_res.returncode == 1
    assert "reconcile=UNVERIFIED" in absent_res.stdout

    # 2. Healthy deployed manifests -> PASS.
    ok_dir = tmp_path / "ok_manifests"
    ok_dir.mkdir()
    stamp = datetime.now(UTC).isoformat()
    proof = {
        "publication_generation_id": "pub-synthetic",
        "inventory_checked_at_utc": stamp,
        "inventory_parity_ok": True,
        "inventory_parity_reason": "ok",
        "reconcile_faults": 0,
        "reconcile_parked_fills_count": 0,
    }
    (ok_dir / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.paper-farm-live-performance.v1",
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "paper_only": True,
                "live_execution_enabled": False,
                "execution_status": "SUPERVISING",
                "paper_live_deployed": True,
                "paper_live_deployed_blockers": [],
                "publication_generation_id": "pub-synthetic",
                "per_lane": {f"ALPACA_PA{n}": proof for n in (1, 2, 3)},
            }
        ),
        encoding="utf-8",
    )
    for n in (1, 2, 3):
        (ok_dir / f"alpaca_pa{n}_live_automation_status.json").write_text(
            json.dumps(
                {
                    "account_alias": f"ALPACA_PA{n}",
                    **proof,
                    "reconcile_status": "OK",
                    "reconcile_caught_up": True,
                    "reconcile_cycle_backlog_remaining": False,
                }
            ),
            encoding="utf-8",
        )
    ok_res = _run_check(ok_dir)
    assert ok_res.returncode == 0, ok_res.stdout + ok_res.stderr
    assert "reconcile_health=ok" in ok_res.stdout

    # 3. Failing lane + paper_live_deployed=false -> FAIL / DEGRADED with lane & blockers.
    bad_dir = tmp_path / "bad_manifests"
    bad_dir.mkdir()
    (bad_dir / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.paper-farm-live-performance.v1",
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "paper_only": True,
                "live_execution_enabled": False,
                "paper_live_deployed": False,
                "paper_live_deployed_blockers": ["ALPACA_PA1:reconcile_parked_fills=57"],
            }
        ),
        encoding="utf-8",
    )
    (bad_dir / "alpaca_pa1_live_automation_status.json").write_text(
        json.dumps(
            {
                "account_alias": "ALPACA_PA1",
                "reconcile_status": "FAILING",
                "reconcile_parked_fills_count": 57,
            }
        ),
        encoding="utf-8",
    )
    bad_res = _run_check(bad_dir)
    assert bad_res.returncode == 1
    assert "DEGRADED" in bad_res.stdout
    assert "paper_live_deployed=false" in bad_res.stdout
    assert "ALPACA_PA1(reconcile_status=FAILING,reconcile_parked_fills_count=57)" in bad_res.stdout
    assert "ALPACA_PA1:reconcile_parked_fills=57" in bad_res.stdout


def test_urgent4_tier1_compounding_summary_honest_pass_stale_and_held(tmp_path: Path) -> None:
    """Urgent #4: fresh -> PASS; overdue -> STALE (never PASS); unmet condition -> HELD."""
    now = datetime(2026, 12, 9, 4, 25, 0, tzinfo=UTC)
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    clean_systemd_dir = tmp_path / "systemd_clean"
    clean_systemd_dir.mkdir()

    # 1. Fresh and not held -> PASS, stale=False, held=False.
    (manifest_dir / "nonstop_compounding_loop_status.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.nonstop-compounding-loop.v1",
                "completed_at_utc": (now - timedelta(minutes=10)).isoformat(),
                "next_scheduled_utc": (now + timedelta(minutes=110)).isoformat(),
                "interval_secs": 7200,
                "iteration": 102,
                "overall_verdict": "PASS",
                "compounding_totals": {"cycles_completed": 102},
            }
        ),
        encoding="utf-8",
    )
    fresh = telemetry_refresher._summarize_compounding_for_tier1(
        manifest_dir, now_utc=now, systemd_unit_dir=clean_systemd_dir
    )
    assert fresh["overall_verdict"] == "PASS"
    assert fresh["raw_overall_verdict"] == "PASS"
    assert fresh["stale"] is False
    assert fresh["held"] is False
    assert fresh["stale_age_secs"] == 0.0

    # 2. Overdue by 4+ days, not held -> STALE (NEVER PASS), stale=True, stale_age_secs > 0.
    (manifest_dir / "nonstop_compounding_loop_status.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.nonstop-compounding-loop.v1",
                "completed_at_utc": "2026-12-04T15:26:36+00:00",
                "next_scheduled_utc": "2026-12-04T17:26:36+00:00",
                "interval_secs": 7200,
                "iteration": 101,
                "overall_verdict": "PASS",
                "compounding_totals": {"cycles_completed": 101},
            }
        ),
        encoding="utf-8",
    )
    stale = telemetry_refresher._summarize_compounding_for_tier1(
        manifest_dir, now_utc=now, systemd_unit_dir=clean_systemd_dir
    )
    assert stale["overall_verdict"] == "STALE"
    assert stale["raw_overall_verdict"] == "PASS"
    assert stale["stale"] is True
    assert stale["held"] is False
    assert stale["stale_age_secs"] is not None and stale["stale_age_secs"] > 300_000.0

    # 3. Held by ConditionPathExists drop-in -> HELD (NEVER PASS), stale=True, held=True.
    held_systemd_dir = tmp_path / "systemd_held"
    dropin = held_systemd_dir / "tier0-compounding-loop.service.d"
    dropin.mkdir(parents=True)
    missing_sentinel = tmp_path / "nonexistent-auth-flag"
    (dropin / "90-freeze.conf").write_text(
        f"[Unit]\nConditionPathExists={missing_sentinel}\n",
        encoding="utf-8",
    )
    held = telemetry_refresher._summarize_compounding_for_tier1(
        manifest_dir, now_utc=now, systemd_unit_dir=held_systemd_dir
    )
    assert held["overall_verdict"] == "HELD"
    assert held["raw_overall_verdict"] == "PASS"
    assert held["stale"] is True
    assert held["held"] is True
    assert held["held_reason"] == "condition_path_exists_unmet"
    assert held["stale_age_secs"] is not None and held["stale_age_secs"] > 0.0
    telemetry_refresher._assert_sanitized(json.dumps(held))


def test_versioned_restic_backup_script_and_persistent_timer_units() -> None:
    """Task 4: versioned restic backup script + service/timer units with Persistent=true."""
    script_path = REPO_ROOT / "scripts" / "tier0_ext4_restic_backup.sh"
    service_path = REPO_ROOT / "ops" / "systemd" / "tier0-ext4-restic-backup.service"
    timer_path = REPO_ROOT / "ops" / "systemd" / "tier0-ext4-restic-backup.timer"

    assert script_path.is_file()
    assert os.access(script_path, os.X_OK), "tier0_ext4_restic_backup.sh must be executable"
    script_txt = script_path.read_text(encoding="utf-8")
    assert "$HOME/.config/noesis/restic.pass" in script_txt
    assert "restic-backup-latest.json" in script_txt
    assert "os.replace(tmp, out)" in script_txt

    service_txt = service_path.read_text(encoding="utf-8")
    assert "ExecStart=%h/.local/bin/tier0-ext4-restic-backup.sh" in service_txt
    assert "RESTIC_PASSWORD_FILE=%h/.config/noesis/restic.pass" in service_txt

    timer_txt = timer_path.read_text(encoding="utf-8")
    assert "[Timer]" in timer_txt
    assert "Persistent=true" in timer_txt
