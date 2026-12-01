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
) -> None:
    mod = _load_loop_module()
    # 1. Real bound loopback socket detected passively via /proc/net/tcp (zero connect_ex)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        bound_port = srv.getsockname()[1]
        with pytest.raises(PermissionError, match="forbidden live broker port"):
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


def test_dry_run_once_emits_atomic_heartbeat_and_increments_iteration(tmp_path: Path) -> None:
    mod = _load_loop_module()
    _seed_paper_manifests(tmp_path)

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


def test_heartbeat_fails_closed_if_manifest_enables_live_execution(tmp_path: Path) -> None:
    mod = _load_loop_module()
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
    assert doc["stages"]["stage_3_live_paper_tv_heartbeat"]["status"] == "failed"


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
    assert svc["Service"]["WorkingDirectory"] == "/mnt/z/noesis"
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

    manifests_dir = tmp_path / "manifests"
    _seed_paper_manifests(manifests_dir)
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TIER0_DAGSTER_ACTIVE_REFLECT", "0")
    monkeypatch.setenv("TIER0_DAGSTER_OFFLINE", "1")
    monkeypatch.setenv("TIER0_DAGSTER_NONSTOP_LOOP", "1")

    rep = compounding_self_reflection_snapshot()
    assert isinstance(rep, dict)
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
function Get-NetTCPConnection { @() }
function Get-CimInstance { @{ NumberOfLogicalProcessors=64; TotalPhysicalMemory=128GB } }
function wsl { $global:LASTEXITCODE=0 }
$setup = Join-Path $env:TEST_REPO 'scripts/grand_reset/01_disk_z_and_wsl_setup.ps1'
$verify = Join-Path $env:TEST_REPO 'scripts/grand_reset/verify_grand_reset.ps1'
$before = Get-Content .wslconfig -Raw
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
        "function Get-NetTCPConnection { @() }; function Invoke-WebRequest { throw 'offline' }; "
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
    monkeypatch.setattr(mod, "_run_stage_4_parity_and_workflow_refresh", lambda **_kw: s4)
    mod.run_compounding_iteration(manifest_dir=tmp_path, dry_run=True, live_ports=(), env={})
    heartbeat = json.loads((tmp_path / mod.STATUS_FILENAME).read_text(encoding="utf-8"))
    assert (
        heartbeat["overall_verdict"]
        == {"ok": "PASS", "warn": "WARN", "failed": "FAIL"}[stage_status]
    )
    assert heartbeat["stages"]["stage_4_parity_and_workflow_refresh"] == s4
