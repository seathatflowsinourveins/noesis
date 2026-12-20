"""Regression tests for Item 736 / Draft PR #319 residuals (Sweeps #A2, #16, #17, #19, #20, #21)."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import socket
import struct
import subprocess
import sys
import threading
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader, NumberDataPoint

from tier0_sota.live import performance as perf

REPO_ROOT = Path(__file__).resolve().parents[1]


def _collect_otel_points(manifest: dict[str, Any]) -> dict[str, list[tuple[dict[str, Any], float]]]:
    """Run record_otel_metrics into an InMemoryMetricReader and return {name: [(attrs, value)]}."""
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    try:
        perf.record_otel_metrics(manifest, meter_provider=provider, host_telemetry={})
        data = reader.get_metrics_data()
    finally:
        provider.shutdown()
    assert data is not None
    collected: dict[str, list[tuple[dict[str, Any], float]]] = {}
    for rm in data.resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                pts = collected.setdefault(metric.name, [])
                for dp in metric.data.data_points:
                    if isinstance(dp, NumberDataPoint):
                        attrs = dict(dp.attributes or {})
                        pts.append((attrs, float(dp.value)))
    return collected


def _sample_manifest(
    *, pa1_faults: int, pa1_lag: float, include_summary_agg: bool = True
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "combined_equity_usd": 200_000.0,
        "liquid_ge10_fills_count": 42,
        "liquid_ge10_orders_count": 21,
        "profit_factor": 1.45,
    }
    if include_summary_agg:
        summary["reconcile_faults_total"] = pa1_faults
        summary["reconcile_parked_fills_total"] = 4 if pa1_faults else 0
        summary["max_activity_cursor_lag_secs"] = pa1_lag
    return {
        "paper_live_deployed": pa1_faults == 0,
        "per_lane": {
            "ALPACA_PA1": {
                "lane_id": "PA1",
                "equity": 100_000.0,
                "reconcile_faults": pa1_faults,
                "reconcile_parked_fills_count": 4 if pa1_faults else 0,
                "activity_cursor_lag_secs": pa1_lag,
            },
            "ALPACA_PA2": {
                "lane_id": "PA2",
                "equity": 100_000.0,
                "reconcile_faults": 0,
                "reconcile_parked_fills_count": 0,
                "activity_cursor_lag_secs": 8.0,
            },
        },
        "summary": summary,
    }


def test_sweep_a2_prometheus_and_otel_export_reconcile_and_cursor_lag_healthy_and_failing() -> None:
    """Both healthy (0) and failing (faults=1, lag>600s) fixtures export all 4 alert series."""
    rules_doc = yaml.safe_load(
        (REPO_ROOT / "docker" / "prometheus_rules.yml").read_text(encoding="utf-8")
    )
    rules_by_alert = {
        rule["alert"]: rule["expr"]
        for group in rules_doc["groups"]
        for rule in group["rules"]
        if "alert" in rule
    }
    unknown = next(
        rule
        for group in rules_doc["groups"]
        for rule in group["rules"]
        if rule.get("alert") == "Tier0LiveCoverageUnknown"
    )
    assert unknown["expr"] == 'tier0_live_coverage_state{state=~"unknown|source_disagreement"} == 1'
    assert "disagree" in unknown["annotations"]["summary"]
    assert unknown["for"] == "5m" and unknown["labels"]["severity"] == "warning"
    assert "tier0_paper_farm_reconcile_faults" in rules_by_alert["Tier0PaperReconcileFaultsActive"]
    assert (
        "tier0_paper_farm_reconcile_faults_total"
        in rules_by_alert["Tier0PaperReconcileFaultsActive"]
    )
    assert (
        "tier0_paper_farm_activity_cursor_lag_seconds"
        in rules_by_alert["Tier0PaperActivityCursorStalled"]
    )
    assert (
        "tier0_paper_farm_activity_cursor_max_lag_seconds"
        in rules_by_alert["Tier0PaperActivityCursorStalled"]
    )

    # Healthy fixture: reconcile_faults=0, lag=12.5s
    healthy = _sample_manifest(pa1_faults=0, pa1_lag=12.5)
    _, healthy_prom = perf.export_prometheus_metrics(healthy)
    assert (
        'tier0_paper_farm_reconcile_faults{account="ALPACA_PA1",lane_id="PA1"} 0.0' in healthy_prom
    )
    assert "tier0_paper_farm_reconcile_faults_total 0.0" in healthy_prom
    assert (
        'tier0_paper_farm_activity_cursor_lag_seconds{account="ALPACA_PA1",lane_id="PA1"} 12.5'
        in healthy_prom
    )
    assert "tier0_paper_farm_activity_cursor_max_lag_seconds 12.5" in healthy_prom

    healthy_otel = _collect_otel_points(healthy)
    assert healthy_otel["tier0.paper_farm.reconcile_faults_total"] == [({"scope": "combined"}, 0.0)]
    assert healthy_otel["tier0.paper_farm.activity_cursor_max_lag_seconds"] == [
        ({"scope": "combined"}, 12.5)
    ]
    pa1_faults_pts = [
        v
        for attrs, v in healthy_otel["tier0.paper_farm.reconcile_faults"]
        if attrs.get("account") == "ALPACA_PA1"
    ]
    pa1_lag_pts = [
        v
        for attrs, v in healthy_otel["tier0.paper_farm.activity_cursor_lag_seconds"]
        if attrs.get("account") == "ALPACA_PA1"
    ]
    assert pa1_faults_pts == [0.0]
    assert pa1_lag_pts == [12.5]

    # Failing fixture: reconcile_faults=1, lag=725s (triggers alerts) + omitted summary fallback
    failing = _sample_manifest(pa1_faults=1, pa1_lag=725.0, include_summary_agg=False)
    _, failing_prom = perf.export_prometheus_metrics(failing)
    assert (
        'tier0_paper_farm_reconcile_faults{account="ALPACA_PA1",lane_id="PA1"} 1.0' in failing_prom
    )
    assert "tier0_paper_farm_reconcile_faults_total 1.0" in failing_prom
    assert (
        'tier0_paper_farm_activity_cursor_lag_seconds{account="ALPACA_PA1",lane_id="PA1"} 725.0'
        in failing_prom
    )
    assert "tier0_paper_farm_activity_cursor_max_lag_seconds 725.0" in failing_prom

    failing_otel = _collect_otel_points(failing)
    assert failing_otel["tier0.paper_farm.reconcile_faults_total"] == [({"scope": "combined"}, 1.0)]
    assert failing_otel["tier0.paper_farm.activity_cursor_max_lag_seconds"] == [
        ({"scope": "combined"}, 725.0)
    ]
    assert failing_otel["tier0.paper_farm.reconcile_parked_fills_total"] == [
        ({"scope": "combined"}, 4.0)
    ]
    assert failing_otel["tier0.paper_farm.live_deployed"] == [({"scope": "combined"}, 0.0)]
    assert failing_otel["tier0.paper_farm.combined_tca_liquid_ge10_fills_count"] == [
        ({"scope": "combined"}, 42.0)
    ]
    assert failing_otel["tier0.paper_farm.rolling_profit_factor"] == [({"scope": "combined"}, 1.45)]
    fail_pa1_faults = [
        v
        for attrs, v in failing_otel["tier0.paper_farm.reconcile_faults"]
        if attrs.get("account") == "ALPACA_PA1"
    ]
    fail_pa1_lag = [
        v
        for attrs, v in failing_otel["tier0.paper_farm.activity_cursor_lag_seconds"]
        if attrs.get("account") == "ALPACA_PA1"
    ]
    assert fail_pa1_faults == [1.0]
    assert fail_pa1_lag == [725.0]

    # Non-numeric / missing cursor lag must not raise or silently emit fake 0.0.
    bad_lag_manifest: dict[str, Any] = {
        "paper_live_deployed": False,
        "per_lane": {
            "ALPACA_PA1": {
                "lane_id": "PA1",
                "equity": 100_000.0,
                "activity_cursor_lag_secs": "not-a-number",
            },
            "ALPACA_PA2": {
                "lane_id": "PA2",
                "equity": 100_000.0,
                "activity_cursor_lag_secs": None,
            },
        },
        "summary": {
            "combined_equity_usd": 200_000.0,
            "max_activity_cursor_lag_secs": "nan",
        },
    }
    _, bad_prom = perf.export_prometheus_metrics(bad_lag_manifest)
    assert "tier0_paper_farm_activity_cursor_lag_seconds{" not in bad_prom
    assert "tier0_paper_farm_activity_cursor_max_lag_seconds " not in bad_prom
    bad_otel = _collect_otel_points(bad_lag_manifest)
    assert "tier0.paper_farm.activity_cursor_lag_seconds" not in bad_otel
    assert "tier0.paper_farm.activity_cursor_max_lag_seconds" not in bad_otel


def test_sweep_17_peer_worktrees_and_runtime_units_scrub_mnt_z(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """peer_worktrees_count uses native ext4 / env override and runtime units have zero /mnt/z."""
    src_text = inspect.getsource(perf.collect_workstation_resource_telemetry)
    assert "/mnt/z" not in src_text

    ws_root = tmp_path / "orca" / "workspaces"
    (ws_root / "noesis" / "wt-alpha").mkdir(parents=True)
    (ws_root / "noesis" / "wt-beta").mkdir(parents=True)
    monkeypatch.setenv("NOESIS_WORKSPACES_ROOT", str(ws_root))
    stats = perf.collect_workstation_resource_telemetry(probe_gpu=False)
    assert stats["peer_worktrees_count"] == 2.0

    # Note: docker/systemd/tier0-live-supervisor.service is intentionally excluded because
    # policy/live_surface.rego enforces byte-for-byte base parity outside governed live flags.
    for rel_path in (
        "docker/duckdb-ui/paper-farm.conf",
        "docker/systemd/tier0-duckdb-ui.service",
        "docker/systemd/tier0-workstation-sota-guard.service",
        "src/tier0_sota/live/protection_gap_sampler.py",
        "src/tier0_sota/tv/bridge.py",
        "scripts/tv_console.sh",
        "scripts/tv_console.ps1",
        "scripts/grand_reset/01_wsl_bootstrap.sh",
        "scripts/grand_reset/03_hosted_stack_tv_paper.ps1",
    ):
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert "/mnt/z" not in text, f"Stale /mnt/z path remained in {rel_path}"

    # System units/drop-ins must never use %h (expands to /root under systemd PID 1).
    for sys_unit_rel in (
        "docker/duckdb-ui/paper-farm.conf",
        "docker/systemd/tier0-duckdb-ui.service",
    ):
        assert "%h" not in (REPO_ROOT / sys_unit_rel).read_text(encoding="utf-8"), sys_unit_rel

    tv_ps1 = (REPO_ROOT / "scripts/tv_console.ps1").read_text(encoding="utf-8")
    assert "'`$HOME/noesis/scripts/tv_console.sh" in tv_ps1


def test_sweep_16_and_19_security_md_and_locked_openbb_uv_projects() -> None:
    """SECURITY.md and locked ops/openbb-{mcp,odp} uv projects + systemd units are clean."""
    sec_md = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "GitHub Private Vulnerability Reporting" in sec_md
    assert "security/advisories/new" in sec_md
    assert "@" not in sec_md

    for proj in ("ops/openbb-mcp", "ops/openbb-odp"):
        proj_dir = REPO_ROOT / proj
        pyproject = tomllib.loads((proj_dir / "pyproject.toml").read_text(encoding="utf-8"))
        assert pyproject["tool"]["uv"]["exclude-newer"] == "7 days"
        lock_text = (proj_dir / "uv.lock").read_text(encoding="utf-8")
        assert "version = 1" in lock_text

    mcp_toml = tomllib.loads((REPO_ROOT / "ops/openbb-mcp/openbb.toml").read_text(encoding="utf-8"))
    assert mcp_toml["mcp"]["spec"]["path"] == "./openbb-readonly.spec"
    spec_doc = json.loads(
        (REPO_ROOT / "ops/openbb-mcp/openbb-readonly.spec").read_text(encoding="utf-8")
    )
    assert spec_doc["base_url"] == "http://127.0.0.1:16900"
    assert spec_doc["source_url"] == "http://127.0.0.1:16900/openapi.json"
    spec_body = {k: v for k, v in spec_doc.items() if k != "content_sha256"}
    expected_spec_sha = hashlib.sha256(
        json.dumps(spec_body, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert spec_doc["content_sha256"] == expected_spec_sha
    assert mcp_toml["mcp"]["spec"]["content_sha256"] == expected_spec_sha

    mcp_json = json.loads(
        (REPO_ROOT / "ops/openbb-mcp/openbb-mcp.json").read_text(encoding="utf-8")
    )
    assert "./openbb.toml" in mcp_json["mcpServers"]["openbb"]["args"]
    assert "orca-wsl-gui" not in json.dumps(mcp_json)

    for unit_rel in (
        "ops/systemd/tier0-openbb-mcp.service",
        "ops/systemd/tier0-openbb-odp.service",
    ):
        raw = (REPO_ROOT / unit_rel).read_bytes()
        assert b"\r\n" not in raw
        text = raw.decode("utf-8")
        assert "orca-wsl-gui" not in text
        assert "127.0.0.1" in text
        assert "NoNewPrivileges=yes" in text
        assert "WantedBy=default.target" in text
        assert "User=" not in text
        assert "Group=" not in text


def test_sweep_20_finos_digest_pins_and_mysql_84_migration_plan() -> None:
    """FINOS upstream images are digest-pinned and dated MySQL 8.4 migration plan exists."""
    digest_doc = yaml.safe_load(
        (REPO_ROOT / "docker" / "finos" / "compose.digests.yml").read_text(encoding="utf-8")
    )
    digest_re = re.compile(r"^[^@]+@sha256:[0-9a-f]{64}$")
    for svc_name in ("mysql", "valkey", "frontend"):
        image = str(digest_doc["services"][svc_name]["image"])
        assert digest_re.match(image), (svc_name, image)

    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert "docker/finos/compose.digests.yml" in just_text

    plan = (REPO_ROOT / "docs" / "ops" / "MYSQL_84_MIGRATION_PLAN.md").read_text(encoding="utf-8")
    assert "2026-12-08" in plan
    assert "2026-12-12" in plan
    assert "2026-12-15" in plan
    assert "mysqldump" in plan
    assert "Rollback" in plan


def test_sweep_21_ibkr_paper_healthcheck_verifies_api_handshake() -> None:
    """IBKR Paper healthcheck probes API v100+ handshake (pass valid server, reject silent TCP)."""
    compose = yaml.safe_load(
        (REPO_ROOT / "docker" / "compose.ibkr-paper.yml").read_text(encoding="utf-8")
    )
    hc_cmd = str(compose["services"]["ibkr-paper"]["healthcheck"]["test"][1])
    assert "pgrep -f 'ibcalpha\\.ibc\\.IbcGateway'" in hc_cmd
    assert ":0FA2" in hc_cmd
    assert "v100..176" in hc_cmd

    match = re.search(r'python3 -c "(.*)"$', hc_cmd, flags=re.DOTALL)
    assert match is not None, hc_cmd
    py_probe = match.group(1)

    def _run_probe_against(respond_handshake: bool) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(1)

        def _serve() -> None:
            try:
                conn, _ = srv.accept()
                try:
                    conn.settimeout(2.0)
                    data = conn.recv(64)
                    if respond_handshake and data.startswith(b"API\x00"):
                        body = b"176\x0020261208 23:45:00 EST\x00"
                        conn.sendall(struct.pack(">I", len(body)) + body)
                finally:
                    conn.close()
            finally:
                srv.close()

        t = threading.Thread(target=_serve, daemon=True)
        t.start()
        patched = py_probe.replace("4004", str(port))
        proc = subprocess.run(
            [sys.executable, "-c", patched],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        t.join(timeout=2.0)
        return proc.returncode

    assert _run_probe_against(respond_handshake=True) == 0
    assert _run_probe_against(respond_handshake=False) != 0
