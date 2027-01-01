"""Fast unit tests for `scripts/run_nonstop_compounding_loop.py`, systemd units & Dagster job."""

from __future__ import annotations

import ast
import configparser
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_nonstop_compounding_loop.py"
SERVICE_PATH = REPO_ROOT / "docker" / "systemd" / "tier0-compounding-loop.service"
TIMER_PATH = REPO_ROOT / "docker" / "systemd" / "tier0-compounding-loop.timer"


def _load_loop_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_nonstop_compounding_loop", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _seed_paper_manifests(
    manifest_dir: Path,
    *,
    live_execution_enabled: bool = False,
    paper_only: bool = True,
    include_historical_calibration: bool = True,
) -> None:
    now_iso = datetime.now(UTC).isoformat()
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": now_iso,
                "ranked_count": 15,
                "entries": [
                    {"symbol": "NVDA", "mover_category": "PREMARKET_CATALYST_LEADER"},
                    {"symbol": "TQQQ", "mover_category": "EXTREME_MOVER_CONTINUATION"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "live_lane_order_preset_bundle.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "paper_only": paper_only,
                "live_execution_enabled": live_execution_enabled,
                "venue_profile": "ALPACA_PAPER_1000",
                "alpaca_per_lane_max_rpm": 1000,
                "top_potential_symbols": [{"symbol": "NVDA"}, {"symbol": "TQQQ"}],
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "status": "SUPERVISING",
                "active_session": "RTH",
                "paper_only": paper_only,
                "live_execution_enabled": live_execution_enabled,
                "managed_symbols": ["TQQQ"],
                "active_positions_count": 1,
                "streams": ["sip", "boats"],
                "entry_fault": False,
                "venue_order_handles": {
                    "alpaca_venue_profile": "ALPACA_PAPER_1000",
                    "combined_max_rpm": 6000,
                    "combined_exit_reserve_rpm": 600,
                },
            }
        ),
        encoding="utf-8",
    )
    (pack_dir / "tv_engine_coordination_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tv-engine-coordination.v1",
                "generated_at_utc": now_iso,
                "active_session": "RTH",
                "paper_only": paper_only,
                "semi_auto_confirmed": False,
                "live_execution_enabled": live_execution_enabled,
                "auto_submit_enabled": False,
                "tca_calibration_ok": True,
                "staged_alerts_evaluated": 2,
                "ready_for_operator_confirm_count": 2,
                "venue_order_handles": {
                    "alpaca_venue_profile": "ALPACA_PAPER_1000",
                    "combined_max_rpm": 6000,
                    "combined_exit_reserve_rpm": 600,
                },
            }
        ),
        encoding="utf-8",
    )
    from tests.tv_pack_fixtures import complete_pack

    complete_pack(pack_dir)
    (manifest_dir / "paper_farm_live_auto_entry_status.json").write_text(
        '{"ticket_refresh":{"ok":true,"pack_id":"fixture"}}'
    )
    (manifest_dir / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "paper_only": paper_only,
                "live_execution_enabled": live_execution_enabled,
                "summary": {"tca_fills_count": 149},
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "tca_calibration_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "paper_only": paper_only,
                "live_execution_enabled": live_execution_enabled,
                "duckdb_tca_rows": 149,
                "liquid_ge10_within_2x_envelope": True,
                "realized_mean_is_bps": 9.34,
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "optuna": {"trials_total": 21},
                "mlflow": {"logged": True, "run_id": "abc123"},
                "xerj": {"pushed": True, "id": "reflection-test"},
            }
        ),
        encoding="utf-8",
    )
    if include_historical_calibration:
        (manifest_dir / "historical_extreme_mover_calibration_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": "tier0.historical-extreme-mover-calibration.v1",
                    "generated_at_utc": now_iso,
                    "prewall_cutoff_iso": "2026-10-15",
                    "prewall_wall_date": "2026-10-15",
                    "paper_only": paper_only,
                    "live_execution_enabled": live_execution_enabled,
                    "categorized_mover_taxonomy": [
                        {"category": "PREMARKET_CATALYST_LEADER"},
                        {"category": "SUDDEN_VOLUME_IGNITION"},
                        {"category": "EXTREME_MOVER_CONTINUATION"},
                        {"category": "PARABOLIC_CLIMAX_SHORT_REVERSAL"},
                        {"category": "DARKPOOL_ACCUMULATION_BREAKOUT"},
                    ],
                    "per_symbol_min_trailing_pct": {"NVDA": 0.00175, "TQQQ": 0.0021},
                    "nvda_monday_premarket_e2e_replay": {"symbol": "NVDA"},
                    "optuna": {"n_trials": 12},
                    "mlflow": {"run_id": "cal-run-01"},
                }
            ),
            encoding="utf-8",
        )


def test_zero_self_invention_ast_no_while_sleep_or_active_connect() -> None:
    tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.While), "No ad-hoc Python while polling loops permitted"
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"sleep", "connect", "connect_ex"}, (
                f"Prohibited active probe/sleep attribute in compounding loop: {node.attr}"
            )
    mod = _load_loop_module()
    parser = mod.build_arg_parser()
    assert "--loop" not in parser._option_string_actions
    assert "--once" in parser._option_string_actions


def test_risk_kernel_sha256_gate_passes_and_refuses_tampering(tmp_path: Path) -> None:
    mod = _load_loop_module()
    digest = mod.verify_risk_kernel_sha256(REPO_ROOT / "src" / "tier0_sota" / "risk.py")
    assert digest == mod.EXPECTED_RISK_KERNEL_SHA256

    tampered = tmp_path / "risk.py"
    tampered.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        mod.verify_risk_kernel_sha256(tampered)


def test_paper_only_env_refuses_live_keys_and_live_flag() -> None:
    mod = _load_loop_module()
    mod.verify_paper_only_env(
        {
            "LIVE_EXECUTION_ENABLED": "false",
            "ALPACA_PA1_API_KEY": "PK_PAPER",
            "APCA_API_BASE_URL": "https://paper-api.alpaca.markets",
        }
    )
    with pytest.raises(PermissionError, match="LIVE_EXECUTION_ENABLED"):
        mod.verify_paper_only_env({"LIVE_EXECUTION_ENABLED": "true"})
    with pytest.raises(PermissionError, match="live secret env"):
        mod.verify_paper_only_env({"ALPACA_LIVE_API_KEY": "PK_DUMMY"})
    with pytest.raises(PermissionError, match="AK\\*"):
        mod.verify_paper_only_env({"APCA_API_KEY_ID": "AK" + "_DUMMY"})
    with pytest.raises(PermissionError, match="non-paper"):
        mod.verify_paper_only_env({"APCA_API_BASE_URL": "https://live.example.invalid"})


def test_zero_live_ports_guard_passively_detects_listening_and_ignores_time_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subtests: pytest.Subtests,
) -> None:
    mod = _load_loop_module()
    # 1. Real bound loopback socket detected passively via /proc/net/tcp (zero connect_ex)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        bound_port = srv.getsockname()[1]
        expected = (
            f"forbidden live broker port.*{bound_port}"
            if sys.platform == "linux"
            else "socket inspection unavailable"
        )
        with pytest.raises(PermissionError, match=expected):
            mod.verify_zero_live_broker_ports((bound_port,))

    # 2. Deterministic /proc/net/tcp fixture: TIME_WAIT (06) passes; LISTEN (0A) & ESTAB (01) fail
    proc_fixture = tmp_path / "tcp"
    proc_fixture.write_text(
        "  sl  local_address rem_address   st tx_queue rx_queue\n"
        "   0: 0100007F:0FA1 0100007F:C350 06 00000000:00000000\n",
        encoding="utf-8",
    )
    assert mod.verify_zero_live_broker_ports((4001,), proc_net_paths=(proc_fixture,)) == []

    proc_fixture.write_text(
        "  sl  local_address rem_address   st tx_queue rx_queue\n"
        "   0: 0100007F:0FA1 00000000:0000 0A 00000000:00000000\n",
        encoding="utf-8",
    )
    with pytest.raises(PermissionError, match="4001"):
        mod.verify_zero_live_broker_ports((4001,), proc_net_paths=(proc_fixture,))

    proc_fixture.write_text(
        "  sl  local_address rem_address   st tx_queue rx_queue\n"
        "   0: 0100007F:C350 0100007F:1D48 01 00000000:00000000\n",
        encoding="utf-8",
    )
    with pytest.raises(PermissionError, match="7496"):
        mod.verify_zero_live_broker_ports((7496,), proc_net_paths=(proc_fixture,))

    proc_fixture.write_text(
        "sl local_address rem_address st\n0: 0100007F:C350 0A000002:1D48 02\n", encoding="utf-8"
    )
    with pytest.raises(PermissionError, match="7496"):
        mod.verify_zero_live_broker_ports((7496,), proc_net_paths=(proc_fixture,))
    from unittest.mock import patch

    missing = tmp_path / "missing"
    for paths in ((), (missing,), (proc_fixture, missing)):
        with subtests.test(paths=paths), pytest.raises(PermissionError):
            mod.verify_zero_live_broker_ports((4001,), proc_net_paths=paths)
    for content in ("", "incomplete", "sl local_address rem_address st\nmalformed\n"):
        with subtests.test(content=content), pytest.raises(PermissionError):
            proc_fixture.write_text(content)
            mod.verify_zero_live_broker_ports((4001,), proc_net_paths=(proc_fixture,))

    from tier0_sota.live import paper_farm as pf

    # One-shot iterables must not skip every check.
    proc_fixture.write_text("sl local_address rem_address st\n0: 0100007F:0FA1 00000000:0000 0A\n")
    with subtests.test("one shot"):
        assert pf._scan_forbidden_live_ports(iter((4001,)), proc_net_paths=(proc_fixture,)) == [
            4001
        ]

    # No usable kernel views. Only Linux can use iproute2 as a fallback.
    monkeypatch.setattr("tier0_sota.live.paper_farm.DEFAULT_PROC_NET_PATHS", (missing,))
    with (
        subtests.test("unsupported"),
        patch.object(sys, "platform", "darwin"),
        patch.object(mod.subprocess, "run") as non_linux,
    ):
        non_linux.return_value = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with pytest.raises(PermissionError, match="socket inspection unavailable"):
            mod.verify_zero_live_broker_ports((4001,))
        non_linux.assert_not_called()
    with patch.object(sys, "platform", "linux"), patch.object(mod.subprocess, "run") as run:
        run.return_value = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        assert mod.verify_zero_live_broker_ports((4001,)) == []
        command = run.call_args.args[0]
        assert "listening" in command and "established" in command
        assert "syn-sent" in command
        assert run.call_args.kwargs["env"] == {"LC_ALL": "C"}
        assert "sport = :4001" in command[-1] and "dport = :4001" in command[-1]
        for code, out, err in (
            (0, "ESTAB 0 0 127.0.0.1:50874 127.0.0.1:4001", ""),
            (1, "", ""),
            (0, "", "permission denied"),
        ):
            with subtests.test(code=code, out=out, err=err), pytest.raises(PermissionError):
                run.return_value = subprocess.CompletedProcess([], code, stdout=out, stderr=err)
                mod.verify_zero_live_broker_ports((4001,))
        for failure in (FileNotFoundError(), subprocess.TimeoutExpired(command, 3)):
            with subtests.test(error=failure), pytest.raises(PermissionError):
                run.side_effect = failure
                mod.verify_zero_live_broker_ports((4001,))


def test_lockfile_exclusivity_and_stale_pid_recovery(tmp_path: Path) -> None:
    mod = _load_loop_module()
    lock_path = tmp_path / "state" / "nonstop_compounding_loop.lock"

    with mod.CompoundingLoopLock(lock_path):
        assert lock_path.is_file()
        with pytest.raises(BlockingIOError, match="already held"):
            mod.CompoundingLoopLock(lock_path).acquire()
    assert not lock_path.exists()

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps({"pid": 999_999_999}), encoding="utf-8")
    with mod.CompoundingLoopLock(lock_path):
        data = json.loads(lock_path.read_text(encoding="utf-8"))
        assert data["pid"] == os.getpid()
    assert not lock_path.exists()


def test_dry_run_once_emits_atomic_heartbeat_and_increments_iteration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    from tier0_sota.tv.tickets import _pack_lock

    mod = _load_loop_module()
    tcp = tmp_path / "tcp"
    tcp.write_text("  sl  local_address rem_address   st tx_queue rx_queue\n", encoding="utf-8")
    monkeypatch.setattr("tier0_sota.live.paper_farm.DEFAULT_PROC_NET_PATHS", (tcp,))
    monkeypatch.setattr(mod, "_check_systemd_timer_active", lambda _: "fixture")
    _seed_paper_manifests(tmp_path)
    pack = tmp_path / "tv_sota_pack"
    receipt = pack / "tv_mcp_sync_receipt.json"
    original = receipt.read_text()

    def check_failed_pack(reason: str) -> None:
        stage = mod._run_stage_3_paper_tv_heartbeat(manifest_dir=tmp_path, now=datetime.now(UTC))
        assert stage["status"] != "ok"
        assert stage["ticket_pack"]["reason"] == reason
        assert stage["tv_mcp_sync_receipt_present"] is None
        assert stage["paper_only_verified"] is None
        assert stage["live_execution_disabled_verified"] is None
        assert stage["alpaca_venue_profile"] is None
        assert stage["combined_paper_max_rpm"] is None
        assert stage["combined_exit_reserve_rpm"] is None
        assert stage["alpaca_paper_1000_6000rpm_verified"] is None
        coord = stage["manifests"]["tv_engine_coordination"]
        assert coord["present"] is False and coord["ready_for_operator_confirm_count"] is None

    with subtests.test(pack="locked"), _pack_lock(pack) as acquired:
        assert acquired
        check_failed_pack("PACK_LOCKED")
    with subtests.test(pack="mismatch"):
        receipt.write_text(json.dumps({**json.loads(original), "pack_id": "elsewhere"}))
        check_failed_pack("PACK_GENERATION_MISMATCH")
    with subtests.test(pack="failed"):
        receipt.write_text('{"error":"REFRESH_FAILED"}')
        check_failed_pack("REFRESH_FAILED")
    receipt.write_text(original)

    for label, path in (
        ("paper_farm_performance", tmp_path / "paper_farm_live_performance_manifest.json"),
        ("tca_calibration", tmp_path / "tca_calibration_manifest.json"),
        ("tv_engine_coordination", pack / "tv_engine_coordination_manifest.json"),
    ):
        saved = path.read_text()
        for missing in (None, "paper_only", "live_execution_enabled"):
            with subtests.test(label=label, missing=missing):
                if missing:
                    payload = json.loads(saved)
                    del payload[missing]
                    path.write_text(json.dumps(payload))
                else:
                    path.unlink()
                stage = mod._run_stage_3_paper_tv_heartbeat(
                    manifest_dir=tmp_path, now=datetime.now(UTC)
                )
                assert stage["paper_only_verified"] is (
                    True if missing == "live_execution_enabled" else None
                )
                assert stage["live_execution_disabled_verified"] is (
                    True if missing == "paper_only" else None
                )
                assert any(
                    label in warning and (not missing or missing in warning)
                    for warning in stage["warnings"]
                )
            path.write_text(saved)
    stage = mod._run_stage_3_paper_tv_heartbeat(manifest_dir=tmp_path, now=datetime.now(UTC))
    assert stage["paper_only_verified"] is stage["live_execution_disabled_verified"] is True

    rc1 = mod.main(
        [
            "--once",
            "--skip-reflection",
            "--dry-run",
            "--no-probe-services",
            "--manifest-dir",
            str(tmp_path),
        ]
    )
    assert rc1 == 0
    status_path = tmp_path / "nonstop_compounding_loop_status.json"
    assert status_path.is_file()
    doc1 = json.loads(status_path.read_text(encoding="utf-8"))
    assert doc1["schema_version"] == "tier0.nonstop-compounding-loop.v1"
    assert doc1["scheduler_authority"] == "systemd_timer_and_dagster"
    assert doc1["iteration"] == 1
    assert doc1["overall_verdict"] == "PASS"
    assert doc1["risk_kernel_sha256_ok"] is True
    assert doc1["paper_only"] is True
    assert doc1["live_execution_enabled"] is False
    assert doc1["venue_posture"]["alpaca_venue_profile"] == "ALPACA_PAPER_1000"
    assert doc1["venue_posture"]["combined_paper_max_rpm"] == 6000
    assert doc1["venue_posture"]["combined_exit_reserve_rpm"] == 600
    assert doc1["venue_posture"]["alpaca_paper_1000_6000rpm_verified"] is True
    assert doc1["compounding_totals"]["optuna_trials_total"] == 33
    assert doc1["compounding_totals"]["tca_rows_calibrated"] == 149
    s1 = doc1["stages"]["stage_1_early_mover_pit_calibration"]
    assert s1["upstream_module"] == "tier0_sota.research"
    assert "--calibrate-extreme-movers" in s1["planned_command"]
    assert s1["historical_calibration"]["present"] is True
    assert s1["historical_calibration"]["categories_count"] == 5
    assert s1["historical_calibration"]["calibrated_symbols_count"] == 2
    assert s1["historical_calibration"]["nvda_premarket_present"] is True
    s3 = doc1["stages"]["stage_3_live_paper_tv_heartbeat"]
    assert s3["manifests"]["paper_farm_execution"]["status"] == "SUPERVISING"
    assert s3["status"] == "ok" and s3["ticket_pack"]["available"] is True
    assert s3["manifests"]["tv_engine_coordination"]["ready_for_operator_confirm_count"] == 2
    assert s3["manifests"]["live_lane_order_preset_bundle"]["preset_count"] == 2
    assert s3["manifests"]["live_whole_market_movers"]["category_counts"] == {
        "EXTREME_MOVER_CONTINUATION": 1,
        "PREMARKET_CATALYST_LEADER": 1,
    }

    rc2 = mod.main(
        [
            "--once",
            "--skip-reflection",
            "--dry-run",
            "--no-probe-services",
            "--manifest-dir",
            str(tmp_path),
        ]
    )
    assert rc2 == 0
    doc2 = json.loads(status_path.read_text(encoding="utf-8"))
    assert doc2["iteration"] == 2
    assert doc2["compounding_totals"]["cycles_completed"] == 2


def test_heartbeat_fails_closed_if_manifest_enables_live_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_loop_module()
    tcp = tmp_path / "tcp"
    tcp.write_text("  sl  local_address rem_address   st tx_queue rx_queue\n", encoding="utf-8")
    monkeypatch.setattr("tier0_sota.live.paper_farm.DEFAULT_PROC_NET_PATHS", (tcp,))
    monkeypatch.setattr(mod, "_check_systemd_timer_active", lambda _: "fixture")
    _seed_paper_manifests(tmp_path, live_execution_enabled=True, paper_only=False)

    rc = mod.main(
        [
            "--once",
            "--skip-reflection",
            "--dry-run",
            "--no-probe-services",
            "--manifest-dir",
            str(tmp_path),
        ]
    )
    assert rc == 1
    doc = json.loads(
        (tmp_path / "nonstop_compounding_loop_status.json").read_text(encoding="utf-8")
    )
    assert doc["overall_verdict"] == "FAIL"
    assert doc["stages"]["stage_1_early_mover_pit_calibration"]["status"] == "failed"
    heartbeat = doc["stages"]["stage_3_live_paper_tv_heartbeat"]
    assert heartbeat["status"] == "failed"
    assert (
        heartbeat["paper_only_verified"] is heartbeat["live_execution_disabled_verified"] is False
    )


def test_systemd_units_syntax_and_paper_only_guardrails() -> None:
    assert SERVICE_PATH.is_file() and TIMER_PATH.is_file()
    svc_bytes = SERVICE_PATH.read_bytes()
    tmr_bytes = TIMER_PATH.read_bytes()
    assert b"\r\n" not in svc_bytes and b"\r\n" not in tmr_bytes

    svc_text = svc_bytes.decode("utf-8")
    tmr_text = tmr_bytes.decode("utf-8")
    for forbidden in ("--profile live", "api.alpaca.markets", "live-age.txt", "9223", "%h/"):
        assert forbidden not in svc_text and forbidden not in tmr_text

    svc = configparser.ConfigParser(strict=False, interpolation=None)
    svc.optionxform = lambda optionstr: optionstr
    svc.read_string(svc_text)
    assert svc["Service"]["Type"] == "oneshot"
    assert svc["Service"]["User"] == "sota"
    assert svc["Service"]["WorkingDirectory"] == "~"
    assert "Environment=PYTHONDONTWRITEBYTECODE=1" in svc_text
    assert 'TIER0_DATA_ROOT="$${TIER0_DATA_ROOT:-$$HOME/sota-data}"' in svc_text
    mod = _load_loop_module()
    assert (
        'sha256sum "$${TIER0_REPO_ROOT:-$$HOME/noesis}/src/tier0_sota/risk.py"' in svc_text
        and mod.EXPECTED_RISK_KERNEL_SHA256 in svc_text
    )
    assert svc["Service"]["MemoryMax"] == "6G"
    assert svc["Service"]["Nice"] == "10"
    assert 'UV_PROJECT_ENVIRONMENT="$HOME/noesis/.venv"' in svc_text
    assert 'FNOX_AGE_KEY_FILE="$HOME/.config/fnox/age.txt"' in svc_text
    assert "TIER0_ALPACA_RPM=1000" in svc_text
    assert "fnox exec --profile paper -- uv run --no-sync python" in svc_text
    assert "scripts/run_nonstop_compounding_loop.py --once" in svc_text
    assert ":(4001|7496|8798|8796)" in svc_text

    tmr = configparser.ConfigParser(strict=False, interpolation=None)
    tmr.optionxform = lambda optionstr: optionstr
    tmr.read_string(tmr_text)
    assert tmr["Timer"]["OnBootSec"] == "5min"
    assert tmr["Timer"]["OnUnitActiveSec"] == "2h"
    assert tmr["Timer"]["Persistent"] == "true"
    assert tmr["Install"]["WantedBy"] == "timers.target"


def test_dagster_nonstop_compounding_loop_job_and_manifest_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tier0_sota.definitions import (
        NONSTOP_COMPOUNDING_TIMER_SPEC,
        compounding_self_reflection_snapshot,
        defs,
        nonstop_compounding_loop_job,
    )

    assert nonstop_compounding_loop_job.name == "nonstop_compounding_loop_job"
    job_names = {j.name for j in defs.resolve_all_job_defs()}
    assert {"compounding_reflection_job", "nonstop_compounding_loop_job"} <= job_names
    assert NONSTOP_COMPOUNDING_TIMER_SPEC["systemd_timer"] == "tier0-compounding-loop.timer"
    assert NONSTOP_COMPOUNDING_TIMER_SPEC["paper_only"] is True
    assert NONSTOP_COMPOUNDING_TIMER_SPEC["live_execution_enabled"] is False

    monkeypatch.setattr(
        "scripts.run_nonstop_compounding_loop._check_systemd_timer_active", lambda _: "fixture"
    )
    manifests_dir = tmp_path / "reflection" / "offline"
    _seed_paper_manifests(manifests_dir)
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TIER0_DAGSTER_ACTIVE_REFLECT", "0")
    monkeypatch.setenv("TIER0_DAGSTER_OFFLINE", "1")
    monkeypatch.setenv("TIER0_DAGSTER_NONSTOP_LOOP", "1")
    tcp = tmp_path / "tcp"
    tcp.write_text("  sl  local_address rem_address   st tx_queue rx_queue\n", encoding="utf-8")
    monkeypatch.setattr("tier0_sota.live.paper_farm.DEFAULT_PROC_NET_PATHS", (tcp,))

    rep = compounding_self_reflection_snapshot()
    assert isinstance(rep, dict)
    assert not (tmp_path / "manifests").exists()
    loop_summary = rep["nonstop_compounding_loop"]
    assert isinstance(loop_summary, dict)
    assert loop_summary["loop_present"] is True
    assert loop_summary["loop_iteration"] == 1
    assert loop_summary["loop_verdict"] == "PASS"
    assert loop_summary["alpaca_venue_profile"] == "ALPACA_PAPER_1000"
    assert loop_summary["combined_paper_max_rpm"] == 6000
    assert loop_summary["historical_calibration_present"] is True
    assert loop_summary["historical_calibration_categories"] == 5
    assert loop_summary["paper_only"] is True
    assert loop_summary["live_execution_enabled"] is False


def test_workstation_wsl_config_round_trip(tmp_path: Path) -> None:
    """Exercise setup with an isolated drive/profile, then check the verifier rejects drift."""
    pwsh = shutil.which("pwsh")
    if not pwsh:
        pytest.skip("PowerShell 7 unavailable")
    continued = "kernelCommandLine=quiet \\\nmemory=reserve\nvmIdleTimeout=5000\n"
    (tmp_path / ".wslconfig").write_text(
        "[Experimental]\ndnsTunneling=false # migrated\n"
        '[wsl2]\nkernel=custom\nswap="1GB" # sizing\n' + continued,
        "utf-8",
    )
    script = r"""
$ErrorActionPreference = 'Stop'
$env:USERPROFILE = (Get-Location).Path
if (-not (Get-PSDrive Z -ErrorAction SilentlyContinue)) {
    New-PSDrive -Name Z -PSProvider FileSystem -Root $env:USERPROFILE | Out-Null
}
function New-Item { } # Do not create setup directories, even on a real Disk Z.
function Get-NetTCPConnection { & $probe }
function Get-CimInstance { @{ NumberOfLogicalProcessors=64; TotalPhysicalMemory=128GB } }
function wsl { $global:LASTEXITCODE=0 }
$setup = Join-Path $env:TEST_REPO 'scripts/grand_reset/01_disk_z_and_wsl_setup.ps1'
$verify = Join-Path $env:TEST_REPO 'scripts/grand_reset/verify_grand_reset.ps1'
$before = Get-Content .wslconfig -Raw
foreach ($probe in @(
    { @() }
    { throw 'probe failed' }
    { [pscustomobject]@{LocalPort=0; RemotePort=0} }
    { [pscustomobject]@{LocalPort='00'; RemotePort=0} }
    {
        [pscustomobject]@{LocalPort=443; RemotePort=0}
        [pscustomobject]@{LocalPort='oops'; RemotePort=0}
    }
    { [pscustomobject]@{LocalPort=4001; RemotePort=0} }
    { [pscustomobject]@{LocalPort=443; RemotePort=8796} }
)) {
    try { & $setup -DryRun }
    catch {
        if ($_.Exception.Message -notmatch '^(Fail-closed:|probe failed)') { throw }
        continue
    }
    throw "Setup accepted invalid TCP evidence: $probe"
}
$probe = { [pscustomobject]@{LocalPort=443; RemotePort=0} }
& $setup -DryRun
if ((Get-Content .wslconfig -Raw) -cne $before) { throw 'dry run changed the profile' }
& $setup
$first = Get-Content .wslconfig -Raw
& $setup
if ((Get-Content .wslconfig -Raw) -cne $first) { throw 'not idempotent' }
$tokens=$errors=$null
$ast = [Management.Automation.Language.Parser]::ParseFile($verify, [ref]$tokens, [ref]$errors)
. $setup # import only the shared logical-record reader
foreach ($name in 'Test-DiskZWslConfig', 'Get-DiskZPosture') {
    $fn = $ast.Find({param($node)
        $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name
    }, $true)
    . ([scriptblock]::Create($fn.Extent.Text))
}
if (-not (Test-DiskZWslConfig .wslconfig)) { throw 'generated configuration rejected' }
foreach ($mode in $true, $false) {
    $PSNativeCommandUseErrorActionPreference = $mode
    function wsl.exe { throw 'Unexpected guest probe' }
    $receipt = Get-DiskZPosture 'Test-Distro' 'tester' 'Z:\missing\custom.vhdx' |
        ConvertTo-Json | ConvertFrom-Json
    if ($receipt.posture_status -ne 'distro_not_running_or_unprobed' -or
        $null -ne $receipt.hot_ext4 -or $receipt.distro -ne 'Test-Distro' -or
        $receipt.user -ne 'tester' -or $receipt.disk_z_vhdx -or
        $receipt.vhdx_path -ne 'Z:\missing\custom.vhdx') { throw 'Unexpected host-only receipt' }
}
Set-Content .wslconfig ($first.Replace('swap=32GB', 'swap="32GB" # sizing'))
if (-not (Test-DiskZWslConfig .wslconfig)) { throw 'quoted size rejected' }
Set-Content .wslconfig ($first.Replace('memory=108GB', 'memory=24"GB"'))
if (-not (Test-DiskZWslConfig .wslconfig)) { throw 'mixed quotes rejected' }
Set-Content .wslconfig ($first.Replace('memory=108GB', "kernelCommandLine=quiet \`nmemory=24GB"))
if (Test-DiskZWslConfig .wslconfig) { throw 'key inside continuation accepted' }
foreach ($bad in @(($first -replace '(?i)\[experimental\]', "[Experimental]`ndnsTunneling=false"),
    $first.Replace('swap=32GB', "swap=1GB`nswap=32GB"),
    $first.Replace('swap=32GB', 'swap=32GB ; sizing'))) {
    Set-Content .wslconfig $bad
    if (Test-DiskZWslConfig .wslconfig) { throw 'conflict or semicolon comment accepted' }
}
Set-Content .wslconfig ($first.Replace('[Experimental]', '[other]'))
if (Test-DiskZWslConfig .wslconfig) { throw 'settings in wrong section accepted' }
& $setup -Processors 12 -MemoryGB 24
$overrides = Get-Content .wslconfig
if ('processors=12' -notin $overrides -or 'memory=24GB' -notin $overrides) {
    throw 'explicit overrides ignored'
}
Set-Content first.ini $first
"""
    subprocess.run(
        [pwsh, "-NoProfile", "-Command", script],
        cwd=tmp_path,
        env={
            **os.environ,
            "TEST_REPO": str(REPO_ROOT),
            "TIER0_REPO_ROOT": "",
            "TIER0_DATA_ROOT": "",
        },
        text=True,
        capture_output=True,
        check=True,
    )
    config = configparser.ConfigParser(interpolation=None)
    first = (tmp_path / "first.ini").read_text("utf-8")
    assert "# sizing" in first and "# migrated" in first
    assert continued in first
    config.read_string(first.replace(continued, ""))
    assert dict(config["wsl2"]) == {
        "kernel": "custom",
        "processors": "60",
        "memory": "108GB",
        "swap": "32GB",
        "swapfile": r"Z:\\WSL\\swap\\swap.vhdx",
        "dnstunneling": "true",
        "localhostforwarding": "true",
    }
    assert dict(config["Experimental"]) == {"automemoryreclaim": "gradual", "sparsevhd": "true"}


@pytest.mark.skipif(sys.platform != "linux", reason="portable PowerShell probe fixtures")
@pytest.mark.parametrize("native_errors", ["false", "true"])
@pytest.mark.parametrize(
    ("original", "replacement", "valid"),
    [
        pytest.param(b"24GB", b"24GB", True, id="canonical-sizes"),
        pytest.param(b"24GB", b'24"GB"', True, id="mixed-quotes"),
        pytest.param(b"24GB", b"2\\\n4GB", True, id="continued-size"),
        pytest.param(
            b"memory=24GB",
            b"kernelCommandLine=quiet \\\nmemory=24GB\nvmIdleTimeout=5000",
            False,
            id="shadowed-memory",
        ),
        pytest.param(b"24GB", b"24GB \\\n# operator comment", False, id="continued-space"),
        pytest.param(b"24GB", b"24gb", False, id="lowercase-memory"),
        pytest.param(b"32GB", b"32gb", False, id="lowercase-swap"),
        pytest.param(b"quiet", b"quiet\\\n", True, id="lf-eof"),
        pytest.param(b"quiet", b"quiet\\\r\n", True, id="crlf-eof"),
        pytest.param(b"quiet", b"quiet\\", None, id="bare-backslash-eof"),
        pytest.param(b"[wsl2]", "\u00a0[wsl2]".encode(), None, id="nbsp-header"),
        pytest.param(b"[wsl2]", b"\f[wsl2]", None, id="form-feed-header"),
        pytest.param(b"[wsl2]", b"[wsl2]\v", None, id="vertical-tab-after-header"),
        pytest.param(b"[wsl2]", b" \t[WSL2]\t # header", True, id="ascii-header"),
        pytest.param(b"memory=", b" MeMoRy\t=\t", True, id="ascii-key"),
        pytest.param(b"32GB", "32G\u00adB".encode(), False, id="soft-hyphen-swap"),
        pytest.param(b"24GB", "24G\u00adB".encode(), False, id="soft-hyphen-memory"),
        pytest.param(b"gradual", "grad\u200bual".encode(), False, id="zwsp-reclaim"),
        pytest.param(b"sparseVhd=true", "sparseVhd=tr\ufeffue".encode(), False, id="bom-bool"),
        pytest.param(b"swap.vhdx", "swap.vh\u00addx".encode(), False, id="soft-hyphen-path"),
        pytest.param(b"swap=", b"vmIdleTimeout=5000\rswap=0GB\nswap=", None, id="bare-cr"),
        pytest.param(b"kernelCommandLine=quiet", b"# end\r", None, id="bare-cr-eof"),
        pytest.param(b"kernelCommandLine=quiet", b"# end\x00", None, id="nul-in-comment"),
        pytest.param(b"[wsl2]", b"[wsl2]\n[Wsl2]", None, id="duplicate-wsl2"),
        pytest.param(
            b"[experimental]", b"[experimental]\n[EXPERIMENTAL]", None, id="duplicate-exp"
        ),
        pytest.param(b"24GB", b"17179869184GB", False, id="memory-wrap"),
        pytest.param(b"24GB", b"0GB", False, id="memory-zero"),
        pytest.param(b"24GB", b"65536GB", False, id="memory-over-limit"),
        pytest.param(b"24GB", b"65535GB", True, id="memory-max"),
        pytest.param(b"24GB", b"1GB", True, id="memory-min"),
        pytest.param(b"24GB", b"24gB", False, id="mixed-case-memory"),
        pytest.param(b"32GB", b"32Gb", False, id="mixed-case-swap"),
        pytest.param(b"12", b"0", False, id="processors-zero"),
        pytest.param(b"12", b"1025", False, id="processors-over-limit"),
        pytest.param(b"12", b"4294967296", False, id="processors-overflow"),
        pytest.param(b"12", "1\uff12".encode(), False, id="processors-fullwidth-digit"),
        pytest.param(b"12", b"1024", True, id="processors-max"),
        pytest.param(b"12", b"1", True, id="processors-min"),
    ],
)
def test_wslconfig_parser_parity(
    tmp_path: Path, native_errors: str, original: bytes, replacement: bytes, valid: bool | None
) -> None:
    pwsh = shutil.which("pwsh")
    if not pwsh:
        pytest.skip("PowerShell 7 unavailable")
    canonical = (
        b"[experimental]\nautoMemoryReclaim=gradual\nsparseVhd=true\n"
        b"[wsl2]\nprocessors=12\nmemory=24GB\nswap=32GB\n"
        rb"swapFile=Z:\\WSL\\swap\\swap.vhdx"
        b"\ndnsTunneling=true\nlocalhostForwarding=true\n"
        b"kernelCommandLine=quiet"
    )
    config = tmp_path / ".wslconfig"
    before = canonical.replace(original, replacement)
    config.write_bytes(before)
    (tmp_path / "pyproject.toml").touch()  # The public verifier needs a repository scan target.
    env = {
        **os.environ,
        "USERPROFILE": str(tmp_path),
        "TEST_SCRIPTS": str(REPO_ROOT / "scripts/grand_reset"),
        "TIER0_DATA_ROOT": str(tmp_path),
        "TIER0_REPO_ROOT": "",
    }
    caller = (
        f"$PSNativeCommandUseErrorActionPreference=${native_errors}; "
        "function Get-NetTCPConnection { [pscustomobject]@{LocalPort=443; RemotePort=0} }; "
        "function Invoke-WebRequest { throw 'offline' }; "
        "function gitleaks { $global:LASTEXITCODE=0 }; "
    )
    verify = '& "$env:TEST_SCRIPTS/verify_grand_reset.ps1" -RepoRoot $PWD -ManifestDir $PWD -Json'
    result = subprocess.run(
        [pwsh, "-NoProfile", "-Command", caller + verify],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    # The fixture repo fails other gates; the public posture field is the config verdict.
    assert result.returncode != 0 and result.stdout.strip(), result.stderr
    # True: accepted; False: managed drift which setup repairs; None: unsafe to merge.
    assert json.loads(result.stdout)["disk_z_posture"]["wslconfig"] is (valid is True)
    if original == b"quiet":
        setup = (
            "New-PSDrive -Name Z -PSProvider FileSystem -Root $PWD | Out-Null; "
            '& "$env:TEST_SCRIPTS/01_disk_z_and_wsl_setup.ps1" -DryRun -Processors 12 -MemoryGB 24'
        )
        result = subprocess.run(
            [pwsh, "-NoProfile", "-Command", caller + setup],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        if valid:
            assert result.returncode == 0 and "DRY-RUN-OK" in result.stdout, result.stderr
        else:
            assert result.returncode != 0 and "Unterminated continuation" in result.stderr
    if valid is not True:
        apply = (
            "New-PSDrive -Name Z -PSProvider FileSystem -Root $PWD | Out-Null; "
            "function New-Item { }; function wsl { $global:LASTEXITCODE=0 }; "
            '& "$env:TEST_SCRIPTS/01_disk_z_and_wsl_setup.ps1" -Processors 12 -MemoryGB 24'
        )
        result = subprocess.run(
            [pwsh, "-NoProfile", "-Command", caller + apply],
            cwd=tmp_path,
            env=env,
            capture_output=True,
        )
        if valid is None:
            reasons = (b"Invalid .wslconfig", b"Bare CR or NUL", b"Duplicate [", b"Unterminated")
            assert any(reason in result.stderr for reason in reasons), result.stderr
            assert result.returncode != 0 and config.read_bytes() == before, result.stderr
        else:
            assert result.returncode == 0, result.stderr
            repaired = config.read_bytes()
            if original == b"memory=24GB" or replacement.endswith(b"# operator comment"):
                # Preserve the unrelated logical record or trailing comment.
                assert b"\nmemory=24GB\n" in repaired and repaired != before
            else:
                assert repaired == canonical + b"\n"


@pytest.mark.skipif(sys.platform != "linux", reason="portable PowerShell probe fixtures")
@pytest.mark.parametrize("native_errors", ["false", "true"])
def test_verifier_host_only_receipt(tmp_path: Path, native_errors: str) -> None:
    pwsh = shutil.which("pwsh")
    if not pwsh:
        pytest.skip("PowerShell 7 unavailable")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    farm = scripts / "run_live_paper_farm.ps1"
    shutil.copyfile(REPO_ROOT / "scripts" / farm.name, farm)
    (tmp_path / "zensical.toml").touch()
    tools = tmp_path / ".venv/Scripts"
    tools.mkdir(parents=True)
    for tool, body in {
        "zensical.exe": "exit 17",
        "gitleaks": "exit 0",
        "wsl.exe": 'echo "$1 $2" >> "$SENTINEL"; exit 23',
    }.items():
        exe = tools / tool
        exe.write_text(f"#!/bin/sh\n{body}\n", "utf-8")
        exe.chmod(0o700)
    sentinel = tmp_path / "guest-calls"
    env = {
        **os.environ,
        "PATH": f"{tools}:{os.environ['PATH']}",
        "USERPROFILE": str(tmp_path),
        "SENTINEL": str(sentinel),
        "VERIFY": str(REPO_ROOT / "scripts/grand_reset/verify_grand_reset.ps1"),
    }
    cmd = (
        f"$PSNativeCommandUseErrorActionPreference=${native_errors}; "
        "function Get-NetTCPConnection { @() }; function Invoke-WebRequest { throw 'offline' }; "
        "& $env:VERIFY -RepoRoot $PWD -ManifestDir $PWD -WslDistro Test-Guest -Json"
    )
    result = subprocess.run(
        [pwsh, "-NoProfile", "-Command", cmd], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert result.returncode != 0 and not sentinel.exists()
    assert result.stdout.strip(), result.stderr
    receipt = json.loads(result.stdout)
    assert not receipt["passed"] and len(receipt["gates"]) == 12
    assert "exit=17" in receipt["gates"]["adrs_and_zensical"]["detail"]
    assert "exit=2 " in receipt["gates"]["paper_farm_readiness"]["detail"]
    # Positive control: the same real child script reaches our recording guest only
    # without -HostOnly, with the caller-selected distro (never the real binary).
    guest = subprocess.run(
        [pwsh, "-NoProfile", "-File", str(farm), "-ManifestDir", ".", "-WslDistro", "Alt"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
    )
    assert guest.returncode == 23 and sentinel.read_text("utf-8").strip() == "-d Alt"


@pytest.mark.skipif(sys.platform != "linux", reason="WSL2/Linux filesystem contract")
def test_preflight_storage_hygiene(tmp_path: Path) -> None:
    bash = shutil.which("bash")
    assert bash
    preflight = REPO_ROOT / "scripts/preflight_resume.sh"
    script = r"""
set -euo pipefail
source "$1"
RECONCILE=false
src=$PWD/archive; dst=$PWD/cache/baseline
findmnt() { echo ext4; }
echo first > "$src"
[[ $(sync_hot_mirror "$src" "$dst") == needs_sync && ! -d cache ]]
RECONCILE=true
[[ $(sync_hot_mirror "$src" "$dst") == synced && $(cat "$dst") == first ]]
[[ $(sync_hot_mirror "$src" "$dst") == current ]]
stat() { return 1; }; [[ $(sync_hot_mirror "$src" "$dst") == stat_error ]]; unset -f stat
echo later > "$src"; touch -d yesterday "$src"
[[ $(sync_hot_mirror "$src" "$dst") == synced && $(cat "$dst") == later ]]
echo changed > "$src"
rsync() { return 1; }
[[ $(sync_hot_mirror "$src" "$dst") == sync_failed && $(cat "$dst") == later ]]
findmnt() { return 1; }; [[ $(sync_hot_mirror "$src" "$dst") == probe_error ]]
findmnt() { echo 9p; }
[[ $(sync_hot_mirror "$src" "$dst") == not_ext4 ]]
ln -s "$src" link; [[ $(sync_hot_mirror "$src" "$PWD/link") == unsafe_destination ]]
HOME=$PWD/home; legacy=$PWD/legacy; mkdir -p "$HOME/workspaces" "$legacy"
findmnt() { if [[ ${!#} == "$legacy" ]]; then echo 9p; else echo ext4; fi; }
unset NOESIS_WORKSPACES_ROOT TIER0_WORKSPACES_DIR
workspace_posture '' "$PWD/absent"; [[ $WORKSPACE_STATUS == unconfigured ]]
workspace_posture '' "$legacy"; [[ $WORKSPACE_STATUS == legacy_9p_migration_pending ]]
TIER0_WORKSPACES_DIR=$HOME/workspaces
workspace_posture "$legacy" "$legacy"; [[ $WORKSPACE_STATUS == legacy_9p_migration_pending ]]
workspace_posture '' "$legacy"; [[ $WORKSPACE_STATUS == native_ext4 ]]
mkdir -p "$WORKSPACE_BASE"/noesis/{one,two}; ln -s "$WORKSPACE_BASE/noesis/one" "$legacy/noesis-one"
[[ $(count_peer_worktrees "$WORKSPACE_BASE" "$legacy") == 2 ]]
findmnt() { return 1; }; workspace_posture "$legacy" "$legacy"
[[ $WORKSPACE_STATUS == probe_error ]]
log_line() { printf '%s\n' "$*" > note; }
report_tmpfs_usage "$PWD"; [[ $TMP_BYTES == null && $(<note) == *'findmnt probe_error'* ]]
findmnt() { echo tmpfs; }; df() { return 1; }
report_tmpfs_usage "$PWD"; [[ $TMP_BYTES == null && $(<note) == *'df probe_error'* ]]
[[ $TMP_PCT_STATUS == df_probe_error && $TMP_BYTES_STATUS == df_probe_error ]]
df() { echo invalid; }; report_tmpfs_usage "$PWD"; [[ $TMP_BYTES == null ]]
df() { printf ' Used\n 2147483649\n'; }
root=$PWD/pytest-of-$(id -un); mkdir -p "$root"/pytest-{1,2}; ln -s pytest-2 "$root/pytest-current"
echo active > "$root/pytest-1/fixture"; touch -d '31 minutes ago' "$root/pytest-1"
RECONCILE=true; report_tmpfs_usage "$PWD"
[[ $TMP_BYTES == 2147483649 && $(<note) == *"$root"* && $(<"$root/pytest-1/fixture") == active ]]
echo 'TIER0_DUCKDB_THREADS="$(_tier0_clamp_int "${TIER0_DUCKDB_THREADS:-}" 4 8 16)"' > profile
echo '# export UV_CACHE_DIR=/mnt/z/sota-cache/uv' >> profile
[[ $(runtime_profile_health profile) == ok ]]
echo 'TIER0_DUCKDB_THREADS="$(_tier0_clamp_int "${TIER0_DUCKDB_THREADS:-}" 8 8 4)"' >> profile
echo 'export UV_CACHE_DIR=${UV_CACHE_DIR:-/mnt/z/sota-cache/uv}' >> profile
[[ $(runtime_profile_health profile) == $'duckdb_4_to_8\n9p_cache_default' ]]
"""
    subprocess.run(
        [bash, "-c", script, "preflight-test", str(preflight)],
        cwd=tmp_path,
        env={**os.environ, "BASH_ENV": "/dev/null"},
        check=True,
    )


def test_stage_subprocess_reports_partial_only_for_declared_returncodes() -> None:
    mod = _load_loop_module()

    def _run(code: int, partial: frozenset[int] = frozenset()) -> dict[str, Any]:
        return mod._run_stage_subprocess(
            [sys.executable, "-c", f"raise SystemExit({code})"],
            cwd=REPO_ROOT,
            timeout_secs=60,
            partial_returncodes=partial,
        )

    declared = frozenset({mod.PLAYBACK_PARTIAL_RETURNCODE})
    assert _run(0, declared)["status"] == "ok"
    assert _run(mod.PLAYBACK_PARTIAL_RETURNCODE, declared)["status"] == "partial"
    assert _run(1, declared)["status"] == "failed"
    # The same exit code from a stage that never declared it is an ordinary failure.
    plain = _run(mod.PLAYBACK_PARTIAL_RETURNCODE)
    assert plain["status"] == "failed"
    assert plain["returncode"] == mod.PLAYBACK_PARTIAL_RETURNCODE


@pytest.mark.parametrize(
    ("playback_outcome", "stage_status", "warning", "violation"),
    [
        ("ok", "ok", None, None),
        ("partial", "warn", "persymbol_mtf_playback_partial", None),
        ("failed", "failed", None, "persymbol_mtf_playback_failed"),
        ("timeout", "failed", None, "persymbol_mtf_playback_timeout"),
    ],
)
def test_playback_refresh_runs_on_its_own_budget_and_partial_progress_is_not_a_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    playback_outcome: str,
    stage_status: str,
    warning: str | None,
    violation: str | None,
) -> None:
    mod = _load_loop_module()
    import tier0_sota.live.compounding_feedback as cf_mod
    import tier0_sota.live.performance as perf_mod
    import tier0_sota.live.tca_parity as tca_mod
    import tier0_sota.live.workflow_manifest as wf_mod

    monkeypatch.setattr(
        tca_mod, "run_tca_parity_reconciliation", lambda **_kw: {"parity_within_2x_envelope": True}
    )
    monkeypatch.setattr(cf_mod, "build_compounding_feedback_policy", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        perf_mod,
        "write_live_lane_performance_manifest",
        lambda mdir: (mdir / "live_lane_performance_manifest.json", {}),
    )
    monkeypatch.setattr(
        wf_mod,
        "write_1000rpm_lossless_workflow_manifest",
        lambda **_kw: (tmp_path / mod.WORKFLOW_1000RPM_FILENAME, {"manifest_health": "OK"}),
    )
    (tmp_path / "prewall-lake" / "alpaca-sip" / "raw" / "bars-1min").mkdir(parents=True)
    playback_calls: list[dict[str, Any]] = []

    def _fake_subprocess(
        cmd: list[str],
        *,
        cwd: Path,
        timeout_secs: int,
        extra_env: Any = None,
        partial_returncodes: frozenset[int] = frozenset(),
    ) -> dict[str, Any]:
        if cmd[1].endswith("build_persymbol_mtf_playback_manifest.py"):
            playback_calls.append(
                {"cmd": cmd, "timeout_secs": timeout_secs, "partial": partial_returncodes}
            )
            return {"status": playback_outcome, "returncode": -1, "duration_secs": 0.01}
        return {"status": "ok", "returncode": 0, "duration_secs": 0.01}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _fake_subprocess)

    def _stage4(timeout_secs: int) -> dict[str, Any]:
        return mod._run_stage_4_parity_and_workflow_refresh(
            repo_root=REPO_ROOT,
            manifest_dir=tmp_path,
            data_root=tmp_path,
            skip_manifest_refresh=False,
            refresh_persymbol=True,
            dry_run=False,
            timeout_secs=timeout_secs,
        )

    s4 = _stage4(mod.DEFAULT_SUBPROCESS_TIMEOUT_SECS)
    (call,) = playback_calls
    # The builder stops itself well inside the subprocess timeout that would kill it.
    budget = int(call["cmd"][call["cmd"].index("--time-budget-secs") + 1])
    assert budget == mod.DEFAULT_PLAYBACK_TIME_BUDGET_SECS == 1200
    assert budget < call["timeout_secs"] == mod.DEFAULT_SUBPROCESS_TIMEOUT_SECS
    assert call["partial"] == frozenset({mod.PLAYBACK_PARTIAL_RETURNCODE})

    assert s4["steps"]["persymbol_mtf_playback"]["status"] == playback_outcome
    assert s4["status"] == stage_status
    assert [w for w in s4["warnings"] if "playback" in w] == ([warning] if warning else [])
    assert [v for v in s4["violations"] if "playback" in v] == ([violation] if violation else [])

    # A shorter subprocess timeout shrinks the budget with it: never the whole timeout.
    _stage4(300)
    short = playback_calls[-1]
    assert int(short["cmd"][short["cmd"].index("--time-budget-secs") + 1]) == 200
    assert 0 < mod._playback_time_budget_secs(1) < 1

    _seed_paper_manifests(tmp_path)
    monkeypatch.setattr(mod, "_check_systemd_timer_active", lambda _: "fixture")
    monkeypatch.setattr(mod, "_run_stage_4_parity_and_workflow_refresh", lambda **_kw: s4)
    tcp = tmp_path / "tcp"
    tcp.write_text("  sl  local_address rem_address   st tx_queue rx_queue\n", encoding="utf-8")
    mod.run_compounding_iteration(
        manifest_dir=tmp_path, dry_run=True, proc_net_paths=(tcp,), env={}
    )
    heartbeat = json.loads((tmp_path / mod.STATUS_FILENAME).read_text(encoding="utf-8"))
    assert (
        heartbeat["overall_verdict"]
        == {"ok": "PASS", "warn": "WARN", "failed": "FAIL"}[stage_status]
    )
    assert heartbeat["stages"]["stage_4_parity_and_workflow_refresh"] == s4


def test_tier0_data_root_ext4_defaults_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Allowed runtime modules default to ext4 ~/sota-data on POSIX and obey TIER0_DATA_ROOT."""
    from tier0_sota import definitions as defs_mod
    from tier0_sota import discovery as disc_mod
    from tier0_sota.live import paper_farm as pf_mod
    from tier0_sota.live import scanner as sc_mod
    from tier0_sota.live import workflow_manifest as wf_mod

    expected_default = Path("Z:/sota-data") if os.name == "nt" else Path.home() / "sota-data"
    monkeypatch.delenv("TIER0_DATA_ROOT", raising=False)
    assert wf_mod.default_native_data_root() == expected_default
    assert wf_mod.resolve_data_root() == expected_default
    assert defs_mod._resolve_data_root() == expected_default
    assert pf_mod._default_stage4_receipt_path() == (
        expected_default / "manifests" / "stage4_drills_receipt.json"
    )
    assert sc_mod._resolve_scanner_data_root() == expected_default
    assert disc_mod._default_native_data_root() == expected_default

    override = tmp_path / "custom-ext4-data"
    monkeypatch.setenv("TIER0_DATA_ROOT", str(override))
    assert wf_mod.resolve_data_root() == override
    assert defs_mod._resolve_data_root() == override
    assert pf_mod._default_stage4_receipt_path() == (
        override / "manifests" / "stage4_drills_receipt.json"
    )
    assert sc_mod._resolve_scanner_data_root() == override


def test_risk_kernel_sha256_immutable_positive_and_negative_control(tmp_path: Path) -> None:
    """Immutable risk.py SHA-256 check passes on canonical file and fails closed on tampering."""
    from tier0_sota.live import workflow_manifest as wf_mod

    digest = wf_mod.verify_risk_kernel_sha256(REPO_ROOT / "src" / "tier0_sota" / "risk.py")
    assert digest == wf_mod.EXPECTED_RISK_SHA256

    tampered = tmp_path / "risk.py"
    tampered.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        wf_mod.verify_risk_kernel_sha256(tampered)

    with pytest.raises(RuntimeError, match="Missing immutable risk kernel"):
        wf_mod.verify_risk_kernel_sha256(tmp_path / "nonexistent_risk.py")


def test_narrow_mise_trust_positive_and_negative_controls(tmp_path: Path) -> None:
    """Positive/negative narrow mise trust guard accepts checkouts and rejects broad roots."""
    from tier0_sota.live import workflow_manifest as wf_mod

    fake_home = tmp_path / "home" / "sota"
    wt_dir = fake_home / "orca" / "workspaces" / "ci-525" / "feat-branch"
    wt_dir.mkdir(parents=True)
    wt_mise = wt_dir / "mise.toml"
    wt_mise.write_text('[env]\nPYTHONDONTWRITEBYTECODE = "1"\n', encoding="utf-8")

    # Positive controls: concrete checkout directory and concrete mise.toml file.
    for allowed in (wt_dir, wt_mise, fake_home / "noesis", fake_home / "noesis" / "mise.toml"):
        ok, reason = wf_mod.validate_narrow_mise_trust_path(allowed, home_dir=fake_home)
        assert ok is True, f"expected narrow target allowed: {allowed} ({reason})"
    built_cmd = wf_mod.build_narrow_mise_trust_command(
        wt_mise, home_dir=fake_home, require_exists=True
    )
    assert built_cmd == ["mise", "trust", str(wt_mise)]

    # Negative controls: broad roots, ancestor groups, globs, traversal, flags, and symlink escapes.
    bad_targets: tuple[str, ...] = (
        "",
        "/",
        "/home",
        "/mnt",
        "/mnt/z",
        "/mnt/z/workspaces",
        str(fake_home),
        str(fake_home / "workspaces"),
        str(fake_home / "orca"),
        str(fake_home / "orca" / "workspaces"),
        str(fake_home / "orca" / "workspaces" / "ci-525"),
        str(fake_home / ".config" / "mise"),
        "--all",
        "mise.toml",
        str(fake_home / "workspaces" / "*"),
        str(wt_dir / ".." / "mise.toml"),
        "~/noesis/mise.toml",
    )
    for bad in bad_targets:
        ok, _reason = wf_mod.validate_narrow_mise_trust_path(bad, home_dir=fake_home)
        assert ok is False, f"expected broad/unsafe mise trust target rejected: {bad!r}"
        with pytest.raises(ValueError, match="Refusing non-narrow mise trust target"):
            wf_mod.build_narrow_mise_trust_command(bad, home_dir=fake_home)

    # Symlink escaping into a broad root must fail closed when require_exists=True.
    escape_link = wt_dir / "mise.local.toml"
    escape_link.symlink_to(fake_home)
    ok_esc, reason_esc = wf_mod.validate_narrow_mise_trust_path(
        escape_link, home_dir=fake_home, require_exists=True
    )
    assert ok_esc is False and "symlink" in reason_esc

    # Isolated live mise CLI smoke (strict allowlist env excluding CI/GITHUB_ACTIONS).
    mise_exe = shutil.which("mise")
    if mise_exe is not None and os.name != "nt":
        sibling_dir = fake_home / "orca" / "workspaces" / "ci-525" / "sibling-branch"
        sibling_dir.mkdir(parents=True)
        sibling_mise = sibling_dir / "mise.toml"
        sibling_mise.write_text('[env]\nPYTHONDONTWRITEBYTECODE = "1"\n', encoding="utf-8")

        iso_env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": str(fake_home),
            "USER": "sota",
            "LANG": "C.UTF-8",
            "MISE_CONFIG_DIR": str(tmp_path / "mise-cfg"),
            "MISE_DATA_DIR": str(tmp_path / "mise-data"),
            "MISE_STATE_DIR": str(tmp_path / "mise-state"),
            "MISE_CACHE_DIR": str(tmp_path / "mise-cache"),
        }
        before = subprocess.run(  # noqa: S603
            [mise_exe, "trust", "--show", str(wt_mise)],
            cwd=str(wt_dir),
            env=iso_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert before.returncode == 0
        assert "untrusted" in (before.stdout + before.stderr).lower()

        sib_before = subprocess.run(  # noqa: S603
            [mise_exe, "trust", "--show", str(sibling_mise)],
            cwd=str(sibling_dir),
            env=iso_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert sib_before.returncode == 0
        assert "untrusted" in (sib_before.stdout + sib_before.stderr).lower()

        cmd = wf_mod.build_narrow_mise_trust_command(
            wt_mise, home_dir=fake_home, require_exists=True
        )
        cmd[0] = mise_exe
        trust_proc = subprocess.run(  # noqa: S603
            cmd,
            cwd=str(wt_dir),
            env=iso_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert trust_proc.returncode == 0, trust_proc.stdout + trust_proc.stderr

        after = subprocess.run(  # noqa: S603
            [mise_exe, "trust", "--show", str(wt_mise)],
            cwd=str(wt_dir),
            env=iso_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert after.returncode == 0
        assert "trusted" in (after.stdout + after.stderr).lower()
        assert "untrusted" not in (after.stdout + after.stderr).lower()

        # Unrelated sibling config must remain untrusted after trusting wt_mise.
        sib_after = subprocess.run(  # noqa: S603
            [mise_exe, "trust", "--show", str(sibling_mise)],
            cwd=str(sibling_dir),
            env=iso_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert sib_after.returncode == 0
        assert "untrusted" in (sib_after.stdout + sib_after.stderr).lower()

        # Paired negative control: inheriting CI=true/GITHUB_ACTIONS=true auto-trusts untrusted cfg.
        ci_env = {**iso_env, "CI": "true", "GITHUB_ACTIONS": "true"}
        ci_before = subprocess.run(  # noqa: S603
            [mise_exe, "trust", "--show", str(sibling_mise)],
            cwd=str(sibling_dir),
            env=ci_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ci_before.returncode == 0
        assert "trusted" in (ci_before.stdout + ci_before.stderr).lower()
        assert "untrusted" not in (ci_before.stdout + ci_before.stderr).lower()


def test_sealed_495_r4_ext4_to_9p_rsync_flags_positive_and_negative(tmp_path: Path) -> None:
    """Verify exact Item 495 R4 sealed rsync flag profiles and destination scoping."""
    from tier0_sota.live import workflow_manifest as wf_mod

    expected_root = (
        "-rl",
        "--no-perms",
        "--no-owner",
        "--no-group",
        "--no-times",
        "--omit-dir-times",
        "--delete",
        "--checksum",
    )
    expected_pub = (
        "-rl",
        "--no-perms",
        "--no-owner",
        "--no-group",
        "--no-times",
        "--omit-dir-times",
        "--checksum",
    )
    assert expected_root == wf_mod.RSYNC_EXT4_TO_9P_ROOT_FLAGS
    assert expected_pub == wf_mod.RSYNC_EXT4_TO_9P_PUBLIC_FLAGS
    assert wf_mod.RSYNC_EXT4_TO_EXT4_ROOT_FLAGS == ("-aH", "--delete", "--checksum")
    assert wf_mod.RSYNC_EXT4_TO_EXT4_PUBLIC_FLAGS == ("-a", "--checksum")

    assert wf_mod.validate_ext4_to_9p_rsync_flags(expected_root, mirrored=True) == (True, [])
    assert wf_mod.validate_ext4_to_9p_rsync_flags(expected_pub, mirrored=False) == (True, [])
    # Default verify_filesystems=True: mountinfo-backed positive & negative controls.
    bind_9p_src = tmp_path / "bind-9p-src"
    bind_9p_src.mkdir()
    fake_mountinfo = tmp_path / "mountinfo"
    fake_mountinfo.write_text(
        "22 1 8:16 / / rw,relatime - ext4 /dev/sdc rw\n"
        "45 22 0:39 / /mnt/z rw,noatime - 9p drvfs rw\n"
        f"46 22 0:39 / {bind_9p_src} rw,noatime - 9p drvfs rw\n",
        encoding="utf-8",
    )
    ext4_src = str(tmp_path / "ext4-sota-data") + "/"
    ext4_pub = str(tmp_path / "ext4-sota-data" / "pub") + "/"
    # Default call (without passing verify_filesystems) enforces ext4->9p mount check.
    root_args = wf_mod.build_ext4_to_9p_rsync_args(
        ext4_src, "/mnt/z/sota-data/", mirrored=True, mountinfo_path=fake_mountinfo
    )
    assert root_args == [
        "rsync",
        *expected_root,
        "--",
        ext4_src,
        "/mnt/z/sota-data/",
    ]
    pub_args = wf_mod.build_ext4_to_9p_rsync_args(
        ext4_pub, "/mnt/z/sota-data/pub/", mirrored=False, mountinfo_path=fake_mountinfo
    )
    assert pub_args == [
        "rsync",
        *expected_pub,
        "--",
        ext4_pub,
        "/mnt/z/sota-data/pub/",
    ]
    # Negative control under DEFAULT verify_filesystems=True: 9p source bind alias is refused!
    with pytest.raises(ValueError, match="not native ext4"):
        wf_mod.build_ext4_to_9p_rsync_args(
            str(bind_9p_src) + "/", "/mnt/z/sota-data/", mountinfo_path=fake_mountinfo
        )

    # Negative controls: metadata-preserving flags that trigger 9p/drvfs EPERM exit 23 fail closed.
    for bad_flags in (
        ("-aH", "--delete", "--checksum"),
        ("-a", "--checksum"),
        ("-rlptgoD", "--delete", "--checksum"),
        ("-rl", "--perms", "--checksum"),
        ("-rl", "--times", "--checksum"),
    ):
        ok, errs = wf_mod.validate_ext4_to_9p_rsync_flags(bad_flags, mirrored=True)
        assert ok is False and errs

    # Destination scoping, trailing-slash, and filesystem negative controls.
    with pytest.raises(ValueError, match="Unsafe rsync src path"):
        wf_mod.build_ext4_to_9p_rsync_args("--delete", "/mnt/z/sota-data/")
    with pytest.raises(ValueError, match="trailing '/'"):
        wf_mod.build_ext4_to_9p_rsync_args(ext4_src.rstrip("/"), "/mnt/z/sota-data/")
    with pytest.raises(ValueError, match="outside authorized cold-backup scope"):
        wf_mod.build_ext4_to_9p_rsync_args(
            ext4_src, str(tmp_path / "other-ext4") + "/", mountinfo_path=fake_mountinfo
        )
    with pytest.raises(ValueError, match="outside authorized cold-backup scope"):
        wf_mod.build_ext4_to_9p_rsync_args(
            ext4_src, "/mnt/z/unauthorized/", mountinfo_path=fake_mountinfo
        )
    with pytest.raises(ValueError, match="cold/9p source path"):
        wf_mod.build_ext4_to_9p_rsync_args(
            "/mnt/z/other/", "/mnt/z/sota-data/", mountinfo_path=fake_mountinfo
        )
    with pytest.raises(ValueError, match="not mounted on 9p/drvfs"):
        wf_mod.build_ext4_to_9p_rsync_args(
            ext4_src,
            str(tmp_path / "ext4-dst") + "/",
            allowed_dst_roots=(tmp_path / "ext4-dst",),
            mountinfo_path=fake_mountinfo,
        )

    # Read-only CLI mirror entry (--prepare-r4-mirror-rsync) positive & negative controls.
    conv_script = REPO_ROOT / "scripts" / "run_multi_runtime_convergence.py"
    cli_mirror_ok = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-B",
            str(conv_script),
            "--prepare-r4-mirror-rsync",
            ext4_src,
            "/mnt/z/sota-data/",
            "--mountinfo-path",
            str(fake_mountinfo),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_mirror_ok.returncode == 0, cli_mirror_ok.stderr
    mirror_doc = json.loads(cli_mirror_ok.stdout)
    assert mirror_doc["ok"] is True
    assert mirror_doc["executed"] is False
    assert mirror_doc["argv"] == root_args

    cli_mirror_alias_bad = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-B",
            str(conv_script),
            "--prepare-r4-mirror-rsync",
            str(bind_9p_src) + "/",
            "/mnt/z/sota-data/",
            "--mountinfo-path",
            str(fake_mountinfo),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_mirror_alias_bad.returncode == 1
    assert json.loads(cli_mirror_alias_bad.stdout)["ok"] is False


def test_ro_git_open_handle_drain_preflight_positive_and_negative(tmp_path: Path) -> None:
    """RO Git drain uses git rev-parse and fails closed on empty .git, missing commondir, locks."""
    from tier0_sota.live import workflow_manifest as wf_mod

    git_exe = shutil.which("git")
    assert git_exe is not None
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Tier0 Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Tier0 Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }

    repo_dir = tmp_path / "legacy-repo"
    repo_dir.mkdir()
    subprocess.run([git_exe, "-C", str(repo_dir), "init", "-q"], env=git_env, check=True)  # noqa: S603
    subprocess.run(  # noqa: S603
        [git_exe, "-C", str(repo_dir), "commit", "--allow-empty", "-q", "-m", "init"],
        env=git_env,
        check=True,
    )
    git_dir = repo_dir / ".git"
    conv_script = REPO_ROOT / "scripts" / "run_multi_runtime_convergence.py"

    # 1. Clean real Git repo -> drain_safe=True, complete=True.
    fake_proc = tmp_path / "proc"
    fake_proc.mkdir()
    clean = wf_mod.inspect_git_open_handles_readonly(repo_dir, proc_root=fake_proc, self_pid=-1)
    assert clean["read_only"] is True
    assert clean["valid_git_repo"] is True
    assert clean["proc_scan_ok"] is True
    assert clean["lockfile_scan_ok"] is True
    assert clean["complete"] is True
    assert clean["inspection_complete"] is True
    assert clean["drain_safe"] is True
    assert clean["open_handle_count"] == 0
    assert clean["git_lockfile_count"] == 0
    assert clean["risk_kernel_sha256"] == wf_mod.EXPECTED_RISK_SHA256

    # 2. Negative controls: missing target, non-git dir, empty .git dir -> blocked (exit 1).
    missing_res = wf_mod.inspect_git_open_handles_readonly(
        tmp_path / "does-not-exist", proc_root=fake_proc, self_pid=-1
    )
    assert missing_res["valid_git_repo"] is False
    assert missing_res["complete"] is False
    assert missing_res["drain_safe"] is False

    plain_dir = tmp_path / "plain-non-git"
    plain_dir.mkdir()
    nongit_res = wf_mod.inspect_git_open_handles_readonly(
        plain_dir, proc_root=fake_proc, self_pid=-1
    )
    assert nongit_res["valid_git_repo"] is False
    assert nongit_res["drain_safe"] is False

    empty_git_repo = tmp_path / "empty-dot-git"
    (empty_git_repo / ".git").mkdir(parents=True)
    empty_git_res = wf_mod.inspect_git_open_handles_readonly(
        empty_git_repo, proc_root=fake_proc, self_pid=-1
    )
    assert empty_git_res["valid_git_repo"] is False
    assert empty_git_res["complete"] is False
    assert empty_git_res["drain_safe"] is False
    cli_empty_git = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-B",
            str(conv_script),
            "--drain-preflight",
            str(empty_git_repo),
            "--drain-proc-root",
            str(fake_proc),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_empty_git.returncode == 1
    assert json.loads(cli_empty_git.stdout)["drain_safe"] is False

    # 3. Synthetic /proc negative control: git cwd + open fd + index.lock -> drain_safe=False.
    pid_dir = fake_proc / "4242"
    fd_dir = pid_dir / "fd"
    fd_dir.mkdir(parents=True)
    (pid_dir / "comm").write_text("git\n", encoding="utf-8")
    (pid_dir / "cmdline").write_bytes(b"/usr/bin/git\x00status\x00")
    (pid_dir / "cwd").symlink_to(repo_dir)
    (fd_dir / "3").symlink_to(git_dir / "objects" / "pack" / "pack-test.pack")
    lock_file = git_dir / "index.lock"
    lock_file.write_text("locked\n", encoding="utf-8")

    blocked = wf_mod.inspect_git_open_handles_readonly(repo_dir, proc_root=fake_proc, self_pid=-1)
    assert blocked["read_only"] is True
    assert blocked["drain_safe"] is False
    assert blocked["blocking_pids"] == [4242]
    assert blocked["open_handle_count"] == 2
    assert blocked["git_lockfile_count"] == 1
    assert any(h["kind"] == "cwd" and h["is_git_process"] is True for h in blocked["open_handles"])
    assert any(h["kind"] == "fd" and h["fd"] == "3" for h in blocked["open_handles"])
    assert lock_file.is_file()
    lock_file.unlink()
    shutil.rmtree(pid_dir)

    # 4. Real linked worktree paired controls:
    #    (a) clean linked worktree -> exit 0
    #    (b) held common refs/heads/held.lock -> exit 1
    #    (c) incomplete linked worktree with missing commondir while common lock exists -> exit 1!
    wt_dir = tmp_path / "linked-wt"
    subprocess.run(  # noqa: S603
        [git_exe, "-C", str(repo_dir), "worktree", "add", "-q", "-b", "wt-branch", str(wt_dir)],
        env=git_env,
        check=True,
    )
    cli_wt_clean = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-B",
            str(conv_script),
            "--drain-preflight",
            str(wt_dir),
            "--drain-proc-root",
            str(fake_proc),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_wt_clean.returncode == 0, cli_wt_clean.stdout + cli_wt_clean.stderr
    assert json.loads(cli_wt_clean.stdout)["drain_safe"] is True

    held_ref_lock = git_dir / "refs" / "heads" / "held.lock"
    held_ref_lock.write_text("reflock\n", encoding="utf-8")
    cli_wt_held = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-B",
            str(conv_script),
            "--drain-preflight",
            str(wt_dir),
            "--drain-proc-root",
            str(fake_proc),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_wt_held.returncode == 1
    held_doc = json.loads(cli_wt_held.stdout)
    assert held_doc["drain_safe"] is False
    assert str(held_ref_lock) in held_doc["git_lockfiles"]

    # Remove commondir from the linked worktree while held_ref_lock still exists -> MUST fail!
    wt_gitdir_line = (wt_dir / ".git").read_text(encoding="utf-8").splitlines()[0]
    wt_meta = Path(wt_gitdir_line.split(":", 1)[1].strip())
    (wt_meta / "commondir").unlink()
    cli_wt_missing_common = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-B",
            str(conv_script),
            "--drain-preflight",
            str(wt_dir),
            "--drain-proc-root",
            str(fake_proc),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_wt_missing_common.returncode == 1
    missing_common_doc = json.loads(cli_wt_missing_common.stdout)
    assert missing_common_doc["valid_git_repo"] is False
    assert missing_common_doc["complete"] is False
    assert missing_common_doc["drain_safe"] is False
    held_ref_lock.unlink()

    # 5. Incomplete /proc negative control: unreadable live PID fd directory fails closed.
    unreadable_pid = fake_proc / "9999"
    unreadable_fd = unreadable_pid / "fd"
    unreadable_fd.mkdir(parents=True)
    (unreadable_pid / "comm").write_text("other\n", encoding="utf-8")
    (unreadable_pid / "cwd").symlink_to(tmp_path)
    if os.name != "nt" and os.geteuid() != 0:
        unreadable_fd.chmod(0o000)
        try:
            inc = wf_mod.inspect_git_open_handles_readonly(
                repo_dir, proc_root=fake_proc, self_pid=-1
            )
            assert inc["inspection_complete"] is False
            assert inc["drain_safe"] is False
            assert any(p["pid"] == 9999 for p in inc["incomplete_proc_pids"])
        finally:
            unreadable_fd.chmod(0o700)
    shutil.rmtree(unreadable_pid)

    # 6. Live Linux /proc verification via symlinked live child PID dir (deterministic non-root).
    if os.name != "nt" and Path("/proc").is_dir():
        probe_file = repo_dir / "open_probe.txt"
        probe_file.write_text("probe\n", encoding="utf-8")
        holder_script = (
            "import sys; f = open(sys.argv[1]); "
            "print('READY', flush=True); sys.stdin.readline(); f.close()"
        )
        holder = subprocess.Popen(  # noqa: S603
            [sys.executable, "-c", holder_script, str(probe_file)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        live_proc = tmp_path / "live-proc"
        live_proc.mkdir()
        (live_proc / str(holder.pid)).symlink_to(Path("/proc") / str(holder.pid))
        try:
            assert holder.stdout is not None and holder.stdout.readline().strip() == "READY"
            live_blocked = wf_mod.inspect_git_open_handles_readonly(
                repo_dir, proc_root=live_proc, self_pid=-1
            )
            assert live_blocked["inspection_complete"] is True
            assert live_blocked["drain_safe"] is False
            assert holder.pid in live_blocked["blocking_pids"]
        finally:
            if holder.stdin is not None:
                holder.stdin.write("\n")
                holder.stdin.flush()
            holder.wait(timeout=10)

        live_clean = wf_mod.inspect_git_open_handles_readonly(
            repo_dir, proc_root=live_proc, self_pid=-1
        )
        assert live_clean["inspection_complete"] is True
        assert live_clean["drain_safe"] is True
        assert live_clean["open_handle_count"] == 0


def test_nautilus_mcp_stdio_tier0_data_root_positive_and_negative_control(tmp_path: Path) -> None:
    """FastMCP stdio positive/negative TIER0_DATA_ROOT control on unmodified MCP server."""
    now_iso = datetime.now(UTC).isoformat()
    seeded_root = tmp_path / "ext4-sota-data"
    obs_dir = seeded_root / "manifests"
    live_dir = seeded_root / "live" / "manifests"
    obs_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)
    (obs_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": now_iso,
                "live_execution_enabled": False,
                "live_unprotected_shares_count": 0,
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "environment": "LIVE",
                "paper_only": False,
                "generated_at_utc": now_iso,
                "live_execution_enabled": False,
                "complete": True,
                "all_shares_protected": True,
                "unprotected_shares_count": 0,
                "orders_unreadable_accounts": [],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "live_promotion_state.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-promotion-state.v1",
                "updated_at": now_iso,
                "legs": {
                    "LONG": {
                        "status": "HOLD",
                        "live_entry_eligible": False,
                        "latched": False,
                        "hold_reasons": ["TIER3_REQUIRES_LIVE_EVIDENCE"],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    empty_root = tmp_path / "empty-stale-root"
    empty_root.mkdir(parents=True)

    def _call_stdio_tier_status(data_root: Path) -> dict[str, Any]:
        import asyncio

        from mcp.client.session import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        env = {
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(REPO_ROOT / "src"),
            "TIER0_DATA_ROOT": str(data_root),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "POLARS_MAX_THREADS": "1",
            "RAYON_NUM_THREADS": "1",
        }
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-B", str(REPO_ROOT / "scripts" / "nautilus_mcp_server.py")],
            env=env,
            cwd=str(REPO_ROOT),
        )

        async def _invoke() -> dict[str, Any]:
            async with (
                stdio_client(server_params) as (read_stream, write_stream),
                ClientSession(read_stream, write_stream) as session,
            ):
                await session.initialize()
                res = await session.call_tool("get_live_tier_status_manifest", {})
                if isinstance(res.structuredContent, dict):
                    return dict(res.structuredContent)
                return json.loads(getattr(res.content[0], "text", "{}"))

        return asyncio.run(_invoke())

    # Positive control: scoped ext4 TIER0_DATA_ROOT resolves all 3 manifests with 0 broker calls.
    pos = _call_stdio_tier_status(seeded_root)
    assert pos["ok"] is True
    assert pos["read_only"] is True
    assert pos["broker_calls"] == 0
    assert pos["missing"] == []
    assert pos["lossless_coverage_complete"] is True
    assert pos["lossless_coverage_fresh"] is True
    assert pos["unprotected_shares_count"] == 0
    for key in ("observer", "lossless_coverage", "live_promotion_state"):
        assert str(seeded_root.resolve()) in pos["paths"][key]

    # Negative control: unseeded/stale root fails closed with all 3 required manifests missing.
    neg = _call_stdio_tier_status(empty_root)
    assert neg["ok"] is False
    assert neg["broker_calls"] == 0
    assert neg["missing"] == ["observer", "lossless_coverage", "live_promotion_state"]
    for key in ("observer", "lossless_coverage", "live_promotion_state"):
        assert str(empty_root.resolve()) in neg["paths"][key]


def _systemd_replace_env_arg(arg: str, env: dict[str, str]) -> str:
    """Faithful systemd replace_env_arg implementation ($$ -> $, ${VAR}/$VAR expanded)."""
    out: list[str] = []
    idx = 0
    n = len(arg)
    while idx < n:
        ch = arg[idx]
        if ch != "$":
            out.append(ch)
            idx += 1
            continue
        if idx + 1 < n and arg[idx + 1] == "$":
            out.append("$")
            idx += 2
            continue
        if idx + 1 < n and arg[idx + 1] == "{":
            close = arg.find("}", idx + 2)
            if close != -1:
                var = arg[idx + 2 : close]
                out.append(env.get(var, ""))
                idx = close + 1
                continue
        if idx + 1 < n and (arg[idx + 1].isalpha() or arg[idx + 1] == "_"):
            end = idx + 2
            while end < n and (arg[end].isalnum() or arg[end] == "_"):
                end += 1
            var = arg[idx + 1 : end]
            out.append(env.get(var, ""))
            idx = end
            continue
        out.append("$")
        idx += 1
    return "".join(out)


def test_migrated_ext4_systemd_units_guardrails_and_analyze(tmp_path: Path) -> None:
    """All 8 migrated ext4 systemd units survive systemd replace_env_arg without path collapse."""
    import shlex

    from tier0_sota.live.workflow_manifest import EXPECTED_RISK_SHA256

    systemd_dir = REPO_ROOT / "docker" / "systemd"
    system_units = (
        "tier0-compounding-loop.service",
        "tier0-early-mover-compound.service",
        "tier0-live-tier1-telemetry.service",
        "tier0-node-pilot-sandbox.service",
        "tier0-paper-farm-execution.service",
        "tier0-paper-farm-observe.service",
        "tier0-multi-runtime-convergence.service",
    )
    user_units = ("tier0-marimo-workbench.service",)
    all_units = (*system_units, *user_units)
    risk_guarded_units = set(system_units) - {"tier0-node-pilot-sandbox.service"}

    fake_home = str(tmp_path / "userhome")
    custom_repo = str(tmp_path / "custom-repo")
    custom_data = str(tmp_path / "custom-data")

    for name in all_units:
        raw = (systemd_dir / name).read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {name}"
        text = raw.decode("utf-8")
        cfg = configparser.ConfigParser(strict=False, interpolation=None)
        cfg.optionxform = lambda optionstr: optionstr
        cfg.read_string(text)
        assert "/mnt/z/" not in text, f"unexpected legacy /mnt/z/ reference in {name}"
        if name in system_units:
            assert cfg["Service"]["WorkingDirectory"] == "~", name
            assert 'TIER0_DATA_ROOT="$${TIER0_DATA_ROOT:-$$HOME/sota-data}"' in text, name
        else:
            assert cfg["Service"]["WorkingDirectory"] == "%h/noesis/docker/marimo", name
            assert "Environment=TIER0_DATA_ROOT=%h/sota-data" in text, name
        if name in risk_guarded_units:
            assert EXPECTED_RISK_SHA256 in text, name
            expected_sha_cmd = (
                'sha256sum "$${TIER0_REPO_ROOT:-$$HOME/noesis}/src/tier0_sota/risk.py"'
            )
            assert expected_sha_cmd in text

        # Render every ExecStartPre / ExecStart / ExecStartPost via systemd replace_env_arg
        # under absent, empty, and explicit TIER0_DATA_ROOT / TIER0_REPO_ROOT.
        exec_lines = [
            line.split("=", 1)[1].lstrip("-:@+")
            for line in text.splitlines()
            if line.startswith(("ExecStartPre=", "ExecStart=", "ExecStartPost="))
        ]
        assert exec_lines, name
        for mode, extra_env in (
            ("absent", {}),
            ("empty", {"TIER0_DATA_ROOT": "", "TIER0_REPO_ROOT": ""}),
            ("explicit", {"TIER0_DATA_ROOT": custom_data, "TIER0_REPO_ROOT": custom_repo}),
        ):
            systemd_env = {"HOME": fake_home, **extra_env}
            for raw_cmd in exec_lines:
                rendered_argv = [
                    _systemd_replace_env_arg(a, systemd_env) for a in shlex.split(raw_cmd)
                ]
                shell_script = rendered_argv[-1]
                # Never collapsed by systemd prior to shell execution.
                for collapsed in (
                    '"/manifests"',
                    '"/scripts/',
                    '"/src/tier0_sota/risk.py"',
                    '"/docker/marimo/scratchpad.py"',
                    'cd ""',
                    'mkdir -p ""',
                    '=""',
                ):
                    assert collapsed not in shell_script, (
                        f"{name} ({mode}) collapsed path token {collapsed}: {shell_script}"
                    )
                bash_exe = shutil.which("bash")
                if os.name != "nt" and bash_exe:
                    # Verify resolved bash evaluation produces expected ext4 paths.
                    exp_repo = custom_repo if mode == "explicit" else f"{fake_home}/noesis"
                    exp_data = custom_data if mode == "explicit" else f"{fake_home}/sota-data"
                    probe = (
                        'TIER0_REPO_ROOT="${TIER0_REPO_ROOT:-$HOME/noesis}"; '
                        'TIER0_DATA_ROOT="${TIER0_DATA_ROOT:-$HOME/sota-data}"; '
                        'printf "%s|%s|%s\\n" "$TIER0_REPO_ROOT/src/tier0_sota/risk.py" '
                        '"$TIER0_DATA_ROOT/manifests" "$TIER0_REPO_ROOT/scripts/x.py"'
                    )
                    pr = subprocess.run(  # noqa: S603
                        [bash_exe, "-c", probe],
                        env={"PATH": "/usr/bin:/bin", **systemd_env},
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    assert pr.stdout.strip() == (
                        f"{exp_repo}/src/tier0_sota/risk.py|{exp_data}/manifests|{exp_repo}/scripts/x.py"
                    )

    sa_exe = shutil.which("systemd-analyze")
    if os.name != "nt" and sa_exe is not None and Path("/run/systemd").is_dir():
        sa = subprocess.run(  # noqa: S603
            [sa_exe, "verify", "--man=no", *(str(systemd_dir / u) for u in system_units)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert sa.returncode == 0, sa.stdout + sa.stderr


def test_dagster_compose_env_matches_container_mount_and_definitions_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compose Dagster services export TIER0_DATA_ROOT matching container mount and definitions."""
    import yaml

    from tier0_sota import definitions as defs_mod

    compose = yaml.safe_load(
        (REPO_ROOT / "docker" / "compose.sota.yml").read_text(encoding="utf-8")
    )
    for svc_name in ("dagster-code-server", "dagster-webserver", "dagster-daemon"):
        svc = compose["services"][svc_name]
        env_map = svc["environment"]
        assert env_map["TIER0_DATA_ROOT"] == "/sota-data", svc_name
        assert env_map["TIER0_MARKET_DATA_ROOT"] == "/sota-data/prewall-lake", svc_name
        vols = svc["volumes"]
        assert any(
            str(v).endswith(":/sota-data/manifests") or str(v).endswith(":/sota-data/manifests:ro")
            for v in vols
        ), svc_name

    assert (
        "${TIER0_DATA_ROOT:-${HOME}/sota-data}/reflection:/sota-data/reflection"
        in compose["services"]["dagster-code-server"]["volumes"]
    )

    recipes = (REPO_ROOT / "justfile").read_text().splitlines()
    folders = [
        line.split(" in ", 1)[1].split(";")[0].split()
        for line in recipes
        if line.strip().startswith(("for data_sub in ", "for prod_data_sub in "))
    ]
    assert len(folders) == 3 and all("reflection" in paths for paths in folders)
    assert recipes.count('    mkdir -p -- "${data_root}/reflection"') == 2
    assert '      mkdir -p -- "${prod_data_root}/reflection"' in recipes

    # Writer/reader round-trip via definitions._resolve_data_root() + performance snapshot.
    import hashlib

    from tier0_sota.live.performance import compute_paper_farm_performance_payload_sha256

    container_root = tmp_path / "mounted-sota-data"
    manifests_dir = container_root / "manifests"
    manifests_dir.mkdir(parents=True)
    perf_doc: dict[str, object] = {
        "schema_version": "tier0.paper-farm-live-performance.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "paper_only": True,
        "live_execution_enabled": False,
        "summary": {"combined_equity_usd": 312500.0},
        "per_lane": {"ALPACA_PA1": {"equity": 100000.0}},
    }
    perf_doc["payload_sha256"] = compute_paper_farm_performance_payload_sha256(perf_doc)
    perf_path = manifests_dir / "paper_farm_live_performance_manifest.json"
    perf_path.write_text(json.dumps(perf_doc), encoding="utf-8")
    perf_sha = hashlib.sha256(perf_path.read_bytes()).hexdigest()
    (manifests_dir / "paper_farm_live_performance_manifest.json.sha256").write_text(
        f"{perf_sha}  {perf_path.name}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TIER0_DATA_ROOT", str(container_root))
    assert defs_mod._resolve_data_root() == container_root
    snap = defs_mod.paper_farm_performance_snapshot()
    assert isinstance(snap, dict)
    assert snap["present"] is True
    assert snap["valid"] is True
    assert snap["status"] == "valid"
    assert snap["canonical_payload_integrity_verified"] is True
    assert snap["raw_producer_witness_verified"] is True
    assert snap["witness_status"] == "matched"
    assert snap["combined_equity_usd"] == 312500.0
    assert snap["accounts_count"] == 1


def test_operational_data_root_filesystem_guard_and_no_drvfs_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Active operational paths reject 9p/drvfs (incl. symlinks) and drop legacy fallbacks."""
    from tier0_sota.live import paper_farm as pf_mod
    from tier0_sota.live import scanner as sc_mod
    from tier0_sota.live import workflow_manifest as wf_mod

    # 1. paper_farm.default_manifest_dir uses ~/sota-data on POSIX (never Windows Z:\sota-data).
    monkeypatch.delenv("TIER0_DATA_ROOT", raising=False)
    expected_default = (
        Path(r"Z:\sota-data") / "manifests"
        if os.name == "nt"
        else Path.home() / "sota-data" / "manifests"
    )
    assert pf_mod.default_manifest_dir() == expected_default

    # 2. scanner._resolve_df10_baselines_path no longer falls back to /mnt/z/sota-data.
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path / "empty-data"))
    monkeypatch.setenv("TIER0_MARKET_DATA_ROOT", str(tmp_path / "empty-market"))
    monkeypatch.setattr(sc_mod, "_default_native_data_root", lambda: tmp_path / "empty-native")
    monkeypatch.setattr(sc_mod.disc, "DEFAULT_MARKET_DATA_ROOT", tmp_path / "empty-disc")
    assert sc_mod._resolve_df10_baselines_path() is None

    # 3. Operational filesystem guard: native ext4 passes; direct, symlink, bind, & default-alias
    #    9p/drvfs fail closed.
    bind_9p = tmp_path / "bind-9p-alias"
    bind_9p.mkdir()
    fake_home_alias = tmp_path / "home-with-9p-default"
    fake_home_alias.mkdir()
    default_alias = fake_home_alias / "sota-data"
    default_alias.symlink_to("/mnt/z/sota-data")
    fake_mountinfo = tmp_path / "mountinfo"
    fake_mountinfo.write_text(
        "22 1 8:16 / / rw,relatime - ext4 /dev/sdc rw\n"
        "45 22 0:39 / /mnt/z rw,noatime - 9p drvfs rw\n"
        f"46 22 0:39 / {bind_9p} rw,noatime - 9p drvfs rw\n",
        encoding="utf-8",
    )
    ext4_root = tmp_path / "native-sota-data"
    ext4_root.mkdir()
    ok_res = wf_mod.validate_operational_data_root_filesystem(
        ext4_root, mountinfo_path=fake_mountinfo
    )
    assert ok_res["ok"] is True and ok_res["fstype"] == "ext4"

    direct_9p = wf_mod.validate_operational_data_root_filesystem(
        "/mnt/z/sota-data", mountinfo_path=fake_mountinfo
    )
    assert direct_9p["ok"] is False and direct_9p["fstype"] == "9p"

    symlink_to_9p = tmp_path / "alias-to-9p"
    symlink_to_9p.symlink_to("/mnt/z/sota-data")
    sym_res = wf_mod.validate_operational_data_root_filesystem(
        symlink_to_9p, mountinfo_path=fake_mountinfo
    )
    assert sym_res["ok"] is False and sym_res["fstype"] == "9p"
    assert sym_res["resolved_path"].startswith("/mnt/z")

    bind_res = wf_mod.validate_operational_data_root_filesystem(
        bind_9p, mountinfo_path=fake_mountinfo
    )
    assert bind_res["ok"] is False and bind_res["fstype"] == "9p"

    # 4. Operational CLI wiring: require_exists=True on narrow mise trust (existing 0, missing 1,
    #    fixture HOME 1) + --verify-operational-data-root.
    conv_script = REPO_ROOT / "scripts" / "run_multi_runtime_convergence.py"
    fixture_home = tmp_path / "fixture-home"
    wt_cfg_dir = fixture_home / "orca" / "workspaces" / "ci-525" / "wt-ok"
    wt_cfg_dir.mkdir(parents=True)
    existing_mise = wt_cfg_dir / "mise.toml"
    existing_mise.write_text('[env]\nPYTHONDONTWRITEBYTECODE = "1"\n', encoding="utf-8")
    trust_env = {**os.environ, "HOME": str(fixture_home)}

    cli_ok = subprocess.run(  # noqa: S603
        [sys.executable, "-B", str(conv_script), "--verify-narrow-mise-trust", str(existing_mise)],
        cwd=str(REPO_ROOT),
        env=trust_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_ok.returncode == 0, cli_ok.stdout + cli_ok.stderr
    assert json.loads(cli_ok.stdout)["ok"] is True

    cli_missing = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-B",
            str(conv_script),
            "--verify-narrow-mise-trust",
            str(wt_cfg_dir / "missing.toml"),
        ],
        cwd=str(REPO_ROOT),
        env=trust_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_missing.returncode == 1
    assert json.loads(cli_missing.stdout)["ok"] is False

    cli_home_bad = subprocess.run(  # noqa: S603
        [sys.executable, "-B", str(conv_script), "--verify-narrow-mise-trust", str(fixture_home)],
        cwd=str(REPO_ROOT),
        env=trust_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_home_bad.returncode == 1
    assert json.loads(cli_home_bad.stdout)["ok"] is False

    cli_drain_bad = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-B",
            str(conv_script),
            "--drain-preflight",
            str(tmp_path / "missing-repo"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_drain_bad.returncode == 1
    assert json.loads(cli_drain_bad.stdout)["drain_safe"] is False

    # 5. Normal Compose launch (just docker-up, just ibkr-up) & release (just prod-sync) mount
    #    guards: native ext4 accepted; direct, symlink, bind, & absent-override default-alias
    #    DrvFs rejected before docker runs.
    just_exe = shutil.which("just")
    mise_bin = shutil.which("mise")
    if just_exe and "mise/shims" in just_exe and mise_bin:
        which_proc = subprocess.run(  # noqa: S603
            [mise_bin, "which", "just"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if which_proc.returncode == 0 and which_proc.stdout.strip():
            just_exe = which_proc.stdout.strip()
    bash_exe = shutil.which("bash")
    if os.name != "nt" and just_exe and bash_exe:
        shim_bin = tmp_path / "shim-bin"
        shim_bin.mkdir()
        docker_log = tmp_path / "docker.log"
        docker_shim = shim_bin / "docker"
        docker_shim.write_text(
            f'#!/usr/bin/env bash\nprintf "DOCKER_OK:%s\\n" "$TIER0_DATA_ROOT" >> "{docker_log}"\n',
            encoding="utf-8",
        )
        docker_shim.chmod(0o755)
        ss_shim = shim_bin / "ss"
        ss_shim.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        ss_shim.chmod(0o755)

        ext4_home = tmp_path / "home-ext4"
        (ext4_home / "sota-data").mkdir(parents=True)
        base_launch_env = {
            "PATH": f"{shim_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "HOME": str(ext4_home),
            "TIER0_MOUNTINFO_PATH": str(fake_mountinfo),
        }

        # Positive controls: native ext4 accepted by docker-up, docker-restart & ibkr-up.
        ext4_state = tmp_path / "state-ext4"
        ext4_state.mkdir()
        ext4_repo = tmp_path / "repo-ext4"
        ext4_repo.mkdir()
        base_launch_env = {
            "PATH": f"{shim_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "HOME": str(ext4_home),
            "TIER0_REPO_ROOT": str(ext4_repo),
            "TIER0_STATE_ROOT": str(ext4_state),
            "TIER0_MOUNTINFO_PATH": str(fake_mountinfo),
        }
        for recipe_args in (["docker-up"], ["docker-restart", "dagster-webserver"], ["ibkr-up"]):
            docker_log.unlink(missing_ok=True)
            proc = subprocess.run(  # noqa: S603
                [just_exe, "--no-dotenv", *recipe_args],
                cwd=str(REPO_ROOT),
                env=base_launch_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"{recipe_args}: {proc.stderr}"
            assert docker_log.is_file() and f"DOCKER_OK:{ext4_home / 'sota-data'}" in (
                docker_log.read_text(encoding="utf-8")
            )

        # Negative controls for docker-up & docker-restart: direct 9p-data, alias-data,
        # bind-data, default $HOME/sota-data->9p, 9p-repository, alias-state, & nested-manifests.
        nested_manifests_root = tmp_path / "nested-manifests-data"
        nested_manifests_root.mkdir()
        (nested_manifests_root / "manifests").symlink_to("/mnt/z/sota-data/manifests")
        nested_ibkr_root = tmp_path / "nested-ibkr-data"
        nested_ibkr_root.mkdir()
        (nested_ibkr_root / "ib-gateway-paper").symlink_to("/mnt/z/sota-data/ib-gateway-paper")
        alias_state = tmp_path / "alias-state-9p"
        alias_state.symlink_to("/mnt/z/tier0-sota-state")
        bad_data_cases: tuple[tuple[str, dict[str, str]], ...] = (
            ("9p-data", {**base_launch_env, "TIER0_DATA_ROOT": "/mnt/z/sota-data"}),
            ("alias-data", {**base_launch_env, "TIER0_DATA_ROOT": str(symlink_to_9p)}),
            ("bind-data", {**base_launch_env, "TIER0_DATA_ROOT": str(bind_9p)}),
            ("default-home-alias-9p", {**base_launch_env, "HOME": str(fake_home_alias)}),
        )
        compose_bad_cases: tuple[tuple[str, dict[str, str]], ...] = (
            *bad_data_cases,
            ("9p-repository", {**base_launch_env, "TIER0_REPO_ROOT": "/mnt/z/noesis"}),
            ("alias-state", {**base_launch_env, "TIER0_STATE_ROOT": str(alias_state)}),
            (
                "nested-manifests",
                {**base_launch_env, "TIER0_DATA_ROOT": str(nested_manifests_root)},
            ),
        )
        for recipe_args in (["docker-up"], ["docker-restart", "dagster-webserver"]):
            for label, bad_env in compose_bad_cases:
                docker_log.unlink(missing_ok=True)
                proc = subprocess.run(  # noqa: S603
                    [just_exe, "--no-dotenv", *recipe_args],
                    cwd=str(REPO_ROOT),
                    env=bad_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert proc.returncode != 0, f"{recipe_args} accepted {label}"
                assert not docker_log.exists(), f"{recipe_args} invoked docker for {label}"

        ibkr_bad_cases: tuple[tuple[str, dict[str, str]], ...] = (
            *bad_data_cases,
            ("nested-ibkr", {**base_launch_env, "TIER0_DATA_ROOT": str(nested_ibkr_root)}),
        )
        for label, bad_env in ibkr_bad_cases:
            docker_log.unlink(missing_ok=True)
            proc = subprocess.run(  # noqa: S603
                [just_exe, "--no-dotenv", "ibkr-up"],
                cwd=str(REPO_ROOT),
                env=bad_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode != 0, f"ibkr-up accepted {label}"
            assert not docker_log.exists(), f"ibkr-up invoked docker for {label}"

        # Release recipe (prod-sync): native ext4 default (zero /mnt/z/noesis default) and
        # top-of-recipe mount guard before fetch, dry-run success, checkpoint, or HEAD advance.
        prod_sync_body = subprocess.run(  # noqa: S603
            [just_exe, "--no-dotenv", "--show", "prod-sync"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        first_header = next(ln for ln in prod_sync_body.splitlines() if ln.startswith("prod-sync "))
        assert "/mnt/z/noesis" not in first_header
        assert "validate_prod_sync_data_root" in prod_sync_body
        assert 'prod_data_root="${TIER0_DATA_ROOT:-$HOME/sota-data}"' in prod_sync_body
        assert "/mnt/z/sota-data" not in prod_sync_body

        git_exe = shutil.which("git")
        assert git_exe is not None
        ps_origin = tmp_path / "ps-origin.git"
        ps_seed = tmp_path / "ps-seed"
        ps_native_clone = tmp_path / "ps-native-clone"
        ps_9p_clone = tmp_path / "ps-9p-clone"

        def _git(cwd: Path, *args: str) -> str:
            res = subprocess.run(  # noqa: S603
                [git_exe, *args],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"git {args}: {res.stdout}\n{res.stderr}"
            return res.stdout.strip()

        _git(tmp_path, "init", "--bare", "-b", "main", str(ps_origin))
        _git(tmp_path, "clone", str(ps_origin), str(ps_seed))
        _git(ps_seed, "config", "user.email", "test@example.com")
        _git(ps_seed, "config", "user.name", "Test")
        (ps_seed / "src" / "tier0_sota").mkdir(parents=True)
        shutil.copyfile(
            REPO_ROOT / "src" / "tier0_sota" / "risk.py",
            ps_seed / "src" / "tier0_sota" / "risk.py",
        )
        (ps_seed / "marker.txt").write_text("commit-A\n", encoding="utf-8")
        _git(ps_seed, "add", ".")
        _git(ps_seed, "commit", "-m", "commit A")
        _git(ps_seed, "push", "-u", "origin", "main")
        sha_a = _git(ps_seed, "rev-parse", "HEAD")

        _git(tmp_path, "clone", "-b", "main", str(ps_origin), str(ps_native_clone))
        _git(tmp_path, "clone", "-b", "main", str(ps_origin), str(ps_9p_clone))

        # Advance origin main to commit B so apply would advance HEAD if mount guard ran late.
        (ps_seed / "marker.txt").write_text("commit-B\n", encoding="utf-8")
        _git(ps_seed, "add", "marker.txt")
        _git(ps_seed, "commit", "-m", "commit B")
        _git(ps_seed, "push", "origin", "main")
        sha_b = _git(ps_seed, "rev-parse", "HEAD")
        assert sha_b != sha_a

        ps_mountinfo = tmp_path / "ps-mountinfo"
        ps_mountinfo.write_text(
            "22 1 8:16 / / rw,relatime - ext4 /dev/sdc rw\n"
            "45 22 0:39 / /mnt/z rw,noatime - 9p drvfs rw\n"
            f"46 22 0:39 / {bind_9p} rw,noatime - 9p drvfs rw\n"
            f"47 22 0:39 / {ps_9p_clone} rw,noatime - 9p drvfs rw\n",
            encoding="utf-8",
        )
        ps_state_root = tmp_path / "ps-state"
        ps_base_env = {
            **base_launch_env,
            "TIER0_MOUNTINFO_PATH": str(ps_mountinfo),
            "TIER0_STATE_ROOT": str(ps_state_root),
        }

        # 1. native_dry: exit 0, dry-run success marker, HEAD stays at A.
        native_dry = subprocess.run(  # noqa: S603
            [just_exe, "--no-dotenv", "prod-sync", str(ps_native_clone), "dry-run"],
            cwd=str(REPO_ROOT),
            env=ps_base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert native_dry.returncode == 0, native_dry.stdout + native_dry.stderr
        assert "PROD_SYNC_DRY_RUN_OK=1" in native_dry.stdout
        assert _git(ps_native_clone, "rev-parse", "HEAD") == sha_a
        assert not (ps_state_root / "prod_sync_last_applied_sha").exists()

        # 2. 9p_checkout_dry: exit non-zero, NO dry-run success, NO fetch/checkpoint/advance.
        bad_9p_checkout = subprocess.run(  # noqa: S603
            [just_exe, "--no-dotenv", "prod-sync", str(ps_9p_clone), "dry-run"],
            cwd=str(REPO_ROOT),
            env=ps_base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_9p_checkout.returncode != 0
        assert "PROD_SYNC_DRY_RUN_OK=1" not in bad_9p_checkout.stdout
        assert "FAIL-CLOSED" in bad_9p_checkout.stderr
        assert _git(ps_9p_clone, "rev-parse", "HEAD") == sha_a
        assert _git(ps_9p_clone, "rev-parse", "origin/main") == sha_a
        assert not (ps_state_root / "prod_sync_last_applied_sha").exists()

        # 3. 9p_data_dry: exit non-zero, NO dry-run success, NO checkpoint/advance.
        bad_9p_data_dry = subprocess.run(  # noqa: S603
            [just_exe, "--no-dotenv", "prod-sync", str(ps_native_clone), "dry-run"],
            cwd=str(REPO_ROOT),
            env={**ps_base_env, "TIER0_DATA_ROOT": str(bind_9p)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_9p_data_dry.returncode != 0
        assert "PROD_SYNC_DRY_RUN_OK=1" not in bad_9p_data_dry.stdout
        assert "FAIL-CLOSED" in bad_9p_data_dry.stderr
        assert _git(ps_native_clone, "rev-parse", "HEAD") == sha_a
        assert not (ps_state_root / "prod_sync_last_applied_sha").exists()

        # 4. 9p_data_apply: exit non-zero, NO state checkpoint created, HEAD stays at A (NOT B).
        bad_9p_data_apply = subprocess.run(  # noqa: S603
            [just_exe, "--no-dotenv", "prod-sync", str(ps_native_clone), "apply"],
            cwd=str(REPO_ROOT),
            env={**ps_base_env, "TIER0_DATA_ROOT": str(bind_9p)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_9p_data_apply.returncode != 0
        assert "FAIL-CLOSED" in bad_9p_data_apply.stderr
        assert _git(ps_native_clone, "rev-parse", "HEAD") == sha_a
        assert not (ps_state_root / "prod_sync_last_applied_sha").exists()

        # configure_paper_farm_ui.sh fails closed on all 4 DrvFs cases too.
        ui_script = REPO_ROOT / "scripts" / "configure_paper_farm_ui.sh"
        for label, bad_env in bad_data_cases:
            bad_ui = subprocess.run(  # noqa: S603
                [bash_exe, str(ui_script)],
                cwd=str(REPO_ROOT),
                env=bad_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert bad_ui.returncode != 0, f"configure_paper_farm_ui.sh accepted {label}"
            assert "FAIL-CLOSED" in bad_ui.stderr


def test_scanner_df10_baselines_rejects_9p_aliases_and_preserves_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scanner DF10 baseline loader rejects 9p/drvfs fail-closed while preserving native ext4."""
    from datetime import date

    import polars as pl

    from tier0_sota.live import scanner as sc_mod

    def _write_df10(path: Path, vol: float) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(
            {
                "symbol": ["SPY"],
                "trade_date": ["2026-10-15"],
                "mean_20d_vol": [vol],
                "mean_20d_dvol": [vol * 500.0],
            }
        ).write_parquet(path)
        return path

    ext4_data = tmp_path / "ext4-data"
    ext4_mkt = tmp_path / "ext4-mkt"
    ext4_fallback = tmp_path / "ext4-fallback"
    bind_9p = tmp_path / "bind-9p-data"
    bind_9p_mkt = tmp_path / "bind-9p-mkt"
    for d in (ext4_data, ext4_mkt, ext4_fallback, bind_9p, bind_9p_mkt):
        d.mkdir(parents=True, exist_ok=True)

    ext4_data_pq = _write_df10(
        ext4_data / "prewall-lake" / "derived" / "df10_daily_20d_baselines.parquet", 41_000_000.0
    )
    ext4_mkt_pq = _write_df10(
        ext4_mkt / "derived" / "df10_daily_20d_baselines.parquet", 52_000_000.0
    )
    ext4_fb_pq = _write_df10(
        ext4_fallback / "prewall-lake" / "derived" / "df10_daily_20d_baselines.parquet",
        63_000_000.0,
    )
    p9_data_pq = _write_df10(
        bind_9p / "prewall-lake" / "derived" / "df10_daily_20d_baselines.parquet", 99_000_000.0
    )
    _write_df10(bind_9p_mkt / "derived" / "df10_daily_20d_baselines.parquet", 88_000_000.0)

    mi_path = tmp_path / "mountinfo"
    mi_path.write_text(
        "22 1 8:16 / / rw,relatime - ext4 /dev/sdc rw\n"
        f"46 22 0:39 / {bind_9p} rw,noatime - 9p drvfs rw\n"
        f"47 22 0:39 / {bind_9p_mkt} rw,noatime - 9p drvfs rw\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TIER0_MOUNTINFO_PATH", str(mi_path))
    monkeypatch.setattr(sc_mod, "_default_native_data_root", lambda: ext4_fallback)
    monkeypatch.setattr(sc_mod.disc, "DEFAULT_MARKET_DATA_ROOT", tmp_path / "empty-disc")

    # 1. Native ext4 via TIER0_DATA_ROOT succeeds.
    monkeypatch.delenv("TIER0_MARKET_DATA_ROOT", raising=False)
    monkeypatch.setenv("TIER0_DATA_ROOT", str(ext4_data))
    assert sc_mod._resolve_df10_baselines_path() == ext4_data_pq
    assert sc_mod.reconcile_adv20_with_df10({}, ["SPY"], as_of_date=date(2026, 10, 15)) == {
        "SPY": 41_000_000.0
    }

    # 2. Ordered priority: TIER0_MARKET_DATA_ROOT beats TIER0_DATA_ROOT; empty ext4 market root
    #    falls back cleanly to ext4 TIER0_DATA_ROOT.
    monkeypatch.setenv("TIER0_MARKET_DATA_ROOT", str(ext4_mkt))
    assert sc_mod._resolve_df10_baselines_path() == ext4_mkt_pq
    assert sc_mod.reconcile_adv20_with_df10({}, ["SPY"], as_of_date=date(2026, 10, 15)) == {
        "SPY": 52_000_000.0
    }
    empty_ext4_mkt = tmp_path / "empty-ext4-mkt"
    empty_ext4_mkt.mkdir()
    monkeypatch.setenv("TIER0_MARKET_DATA_ROOT", str(empty_ext4_mkt))
    assert sc_mod._resolve_df10_baselines_path() == ext4_data_pq

    # 3. Empty env falls back to native ext4 default root.
    monkeypatch.delenv("TIER0_MARKET_DATA_ROOT", raising=False)
    monkeypatch.delenv("TIER0_DATA_ROOT", raising=False)
    assert sc_mod._resolve_df10_baselines_path() == ext4_fb_pq

    # 4. 9p-aliased TIER0_DATA_ROOT fails closed (never reads 9p OR silently falls back).
    monkeypatch.setenv("TIER0_DATA_ROOT", str(bind_9p))
    assert sc_mod._resolve_df10_baselines_path() is None
    assert sc_mod.reconcile_adv20_with_df10({}, ["SPY"], as_of_date=date(2026, 10, 15)) == {}

    # 5. 9p-aliased TIER0_MARKET_DATA_ROOT fails closed.
    monkeypatch.setenv("TIER0_DATA_ROOT", str(ext4_data))
    monkeypatch.setenv("TIER0_MARKET_DATA_ROOT", str(bind_9p_mkt))
    assert sc_mod._resolve_df10_baselines_path() is None
    assert sc_mod.reconcile_adv20_with_df10({}, ["SPY"], as_of_date=date(2026, 10, 15)) == {}

    # 6. Explicit 9p file fails closed; explicit native ext4 file succeeds.
    monkeypatch.delenv("TIER0_MARKET_DATA_ROOT", raising=False)
    monkeypatch.delenv("TIER0_DATA_ROOT", raising=False)
    assert sc_mod._resolve_df10_baselines_path(p9_data_pq) is None
    assert (
        sc_mod.reconcile_adv20_with_df10(
            {}, ["SPY"], as_of_date=date(2026, 10, 15), parquet_path=p9_data_pq
        )
        == {}
    )
    assert sc_mod._resolve_df10_baselines_path(ext4_data_pq) == ext4_data_pq
    assert sc_mod.reconcile_adv20_with_df10(
        {}, ["SPY"], as_of_date=date(2026, 10, 15), parquet_path=ext4_data_pq
    ) == {"SPY": 41_000_000.0}


def test_dagster_paper_farm_performance_snapshot_materialize_six_fixtures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Actual Dagster materialize([paper_farm_performance_snapshot]) across all 6 controls."""
    import hashlib

    from dagster import materialize

    from tier0_sota.definitions import paper_farm_performance_snapshot
    from tier0_sota.live.performance import (
        PaperPerformanceAggregator,
        compute_paper_farm_performance_payload_sha256,
    )

    def _run_materialize(data_root: Path) -> dict[str, object]:
        monkeypatch.setenv("TIER0_DATA_ROOT", str(data_root))
        res = materialize([paper_farm_performance_snapshot])
        assert res.success is True
        out = res.output_for_node("paper_farm_performance_snapshot")
        assert isinstance(out, dict)
        return out

    # 1. fresh_producer_zero_trades: real PaperPerformanceAggregator.aggregate single zero-trade
    #    paper lane with independent SHA-256 witness match -> present=True, valid=True.
    fresh_root = tmp_path / "fresh"
    fresh_manifests = fresh_root / "manifests"
    fresh_manifests.mkdir(parents=True)
    agg = PaperPerformanceAggregator(manifest_dir=fresh_manifests)
    produced = agg.aggregate(accounts=("ALPACA_PA1",))
    perf_file = fresh_manifests / "paper_farm_live_performance_manifest.json"
    witness_file = fresh_manifests / "paper_farm_live_performance_manifest.json.sha256"
    assert perf_file.is_file() and witness_file.is_file()
    independent_sha = hashlib.sha256(perf_file.read_bytes()).hexdigest()
    fresh_out = _run_materialize(fresh_root)
    assert fresh_out["present"] is True
    assert fresh_out["valid"] is True
    assert fresh_out["status"] == "valid"
    assert fresh_out["canonical_payload_integrity_verified"] is True
    assert fresh_out["raw_producer_witness_verified"] is True
    assert fresh_out["witness_status"] == "matched"
    assert fresh_out["generated_at_utc"] == produced["generated_at_utc"]
    assert fresh_out["content_sha256"] == independent_sha
    assert fresh_out["payload_sha256"] == produced["payload_sha256"]
    assert fresh_out["accounts_count"] == 1
    assert fresh_out["combined_equity_usd"] == 0.0
    assert fresh_out["paper_only"] is True
    assert fresh_out["live_execution_enabled"] is False

    # 2. missing -> present=False, valid=False, status="missing", no timestamp/digest.
    missing_root = tmp_path / "missing"
    (missing_root / "manifests").mkdir(parents=True)
    missing_out = _run_materialize(missing_root)
    assert missing_out["present"] is False
    assert missing_out["valid"] is False
    assert missing_out["status"] == "missing"
    assert missing_out["generated_at_utc"] is None
    assert missing_out["content_sha256"] is None

    # 3. empty_mapping ({}) -> present=False, valid=False, status="empty".
    empty_root = tmp_path / "empty"
    (empty_root / "manifests").mkdir(parents=True)
    (empty_root / "manifests" / "paper_farm_live_performance_manifest.json").write_text(
        "{}\n", encoding="utf-8"
    )
    empty_out = _run_materialize(empty_root)
    assert empty_out["present"] is False
    assert empty_out["valid"] is False
    assert empty_out["status"] == "empty"

    # 4. legacy_mapping -> present=False, valid=False, status="legacy".
    legacy_root = tmp_path / "legacy"
    (legacy_root / "manifests").mkdir(parents=True)
    (legacy_root / "manifests" / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(
            {
                "paper_only": True,
                "live_execution_enabled": False,
                "combined_equity_usd": 100000.0,
                "accounts": {"PA1": {}},
            }
        ),
        encoding="utf-8",
    )
    legacy_out = _run_materialize(legacy_root)
    assert legacy_out["present"] is False
    assert legacy_out["valid"] is False
    assert legacy_out["status"] == "legacy"

    # 5. stale_producer_copy -> present=False, valid=False, status="stale".
    stale_root = tmp_path / "stale"
    (stale_root / "manifests").mkdir(parents=True)
    stale_doc = json.loads(perf_file.read_text(encoding="utf-8"))
    stale_doc["generated_at_utc"] = "2020-01-01T00:00:00+00:00"
    stale_doc["payload_sha256"] = compute_paper_farm_performance_payload_sha256(stale_doc)
    (stale_root / "manifests" / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(stale_doc), encoding="utf-8"
    )
    stale_out = _run_materialize(stale_root)
    assert stale_out["present"] is False
    assert stale_out["valid"] is False
    assert stale_out["status"] == "stale"

    # 6. modified_after_witness -> present=False, valid=False, status="digest_mismatch".
    altered_root = tmp_path / "altered"
    (altered_root / "manifests").mkdir(parents=True)
    altered_doc = json.loads(perf_file.read_text(encoding="utf-8"))
    altered_doc["summary"]["combined_equity_usd"] = 999_999.0
    (altered_root / "manifests" / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(altered_doc), encoding="utf-8"
    )
    altered_out = _run_materialize(altered_root)
    assert altered_out["present"] is False
    assert altered_out["valid"] is False
    assert altered_out["status"] == "digest_mismatch"

    # Also verify tampering raw file bytes while companion .sha256 witness stays pinned fails.
    rehashed_doc = dict(altered_doc)
    rehashed_doc["payload_sha256"] = compute_paper_farm_performance_payload_sha256(rehashed_doc)
    (fresh_manifests / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(rehashed_doc), encoding="utf-8"
    )
    witness_mismatch_out = _run_materialize(fresh_root)
    assert witness_mismatch_out["present"] is False
    assert witness_mismatch_out["valid"] is False
    assert witness_mismatch_out["status"] == "digest_mismatch"


def test_nonstop_loop_stage4_refresh_and_optuna_env_no_home_leak(tmp_path: Path) -> None:
    import duckdb
    from scripts import run_nonstop_compounding_loop as loop

    state_db = tmp_path / "tier0-sota-state" / "mlflow" / "optuna.db"
    state_db.parent.mkdir(parents=True, exist_ok=True)
    state_db.touch()
    extra_env, meta = loop._resolve_optuna_mlflow_env({}, home_dir=tmp_path)
    assert extra_env["TIER0_OPTUNA_STORAGE"] == f"sqlite:///{state_db}"
    assert extra_env["MLFLOW_TRACKING_URI"] == "http://127.0.0.1:15000"
    assert extra_env["MLFLOW_TRACKING_URI"] == loop.DEFAULT_MLFLOW_TRACKING_URI
    assert meta["optuna_storage_configured"] is True
    assert meta["mlflow_tracking_uri_configured"] is True
    assert str(tmp_path) not in json.dumps(meta)

    override_env, override_meta = loop._resolve_optuna_mlflow_env(
        {"MLFLOW_TRACKING_URI": "http://127.0.0.1:5000"},
        home_dir=tmp_path,
    )
    assert override_env["MLFLOW_TRACKING_URI"] == "http://127.0.0.1:5000"
    assert override_meta["mlflow_tracking_uri_configured"] is True
    assert str(tmp_path) not in json.dumps(override_meta)

    manifests_dir = tmp_path / "manifests"
    _seed_paper_manifests(manifests_dir)
    with duckdb.connect(str(manifests_dir / "paper_lane_pa1.duckdb")) as db:
        db.execute(
            "CREATE TABLE paper_tca_fills("
            "ts_utc TEXT, account TEXT, lane_id TEXT, broker_order_id TEXT, "
            "symbol TEXT, side TEXT, session TEXT, route TEXT, protective_stop_mode TEXT, "
            "order_qty DOUBLE, filled_qty DOUBLE, decision_price DOUBLE, arrival_price DOUBLE, "
            "fill_price DOUBLE, horizon_price DOUBLE, delay_bps DOUBLE, execution_bps DOUBLE, "
            "implementation_shortfall_bps DOUBLE, commission_usd DOUBLE, commission_bps DOUBLE, "
            "borrow_fee_usd DOUBLE, borrow_bps DOUBLE, opportunity_bps DOUBLE, "
            "total_net_cost_bps DOUBLE, total_is_usd DOUBLE, borrow_tier TEXT, "
            "borrow_days INTEGER, markout_60s_bps DOUBLE, execution_id TEXT)"
        )
    tcp = tmp_path / "tcp"
    tcp.write_text("  sl  local_address rem_address   st tx_queue rx_queue\n", encoding="utf-8")
    res = loop.run_compounding_iteration(
        proc_net_paths=(tcp,),
        manifest_dir=manifests_dir,
        data_root=tmp_path,
        skip_calibration=True,
        skip_reflection=True,
        skip_manifest_refresh=False,
        refresh_persymbol=True,
        dry_run=False,
        probe_services=False,
        home_dir=tmp_path,
    )
    s4 = res["stages"]["stage_4_parity_and_workflow_refresh"]
    if sys.platform == "darwin":
        # The child must inspect the real host independently of the parent fixture.
        assert res["overall_verdict"] == "FAIL"
        assert s4["status"] == "failed"
        assert s4["violations"] == ["adr0040_sim_e2e_failed"]
        assert s4["steps"]["adr0040_sim_e2e"]["stderr_tail"].endswith(
            "socket inspection unavailable"
        )
        assert s4["manifests"]["adr0040_sim_e2e"]["present"] is False
        assert not (manifests_dir / loop.ADR0040_SIM_E2E_FILENAME).exists()
    else:
        assert res["overall_verdict"] in {"PASS", "WARN"}
        assert s4["status"] in {"ok", "warn"}
    assert s4["manifests"]["tca_parity"]["present"] is True
    assert s4["manifests"]["persymbol_e2e"]["present"] is True
    assert s4["manifests"]["workflow_1000rpm"]["present"] is True
    assert (manifests_dir / "tca_parity_reconciliation_manifest.json").is_file()
    assert (manifests_dir / "persymbol_e2e_2020_2026_manifest.json").is_file()
    assert (manifests_dir / "1000rpm_lossless_workflow_manifest.json").is_file()
    assert res["compounding_totals"]["workflow_1000rpm_health"] is not None
