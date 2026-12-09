"""Item 736 final residuals: live 24/5 Alpaca SIP bars source, restic backup-age gate, units.

Offline only: the Alpaca SIP fetcher is exercised through an injected `http_get` fake, and the
restic receipt gate is exercised by sourcing `scripts/preflight_resume.sh` (which returns before
`set -euo pipefail` when sourced) and calling `check_restic_backup_receipt` directly.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import requests
from scripts.run_wsl_24x5_daemon import (
    ALPACA_DATA_BARS_URL,
    BARS_SOURCE_ENV,
    AlpacaSipBarsError,
    _parse_args,
    classify_session_bucket_et,
    derive_bar_metrics,
    fetch_alpaca_sip_bars,
    main,
    run_once,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT_SH = REPO_ROOT / "scripts" / "preflight_resume.sh"
DAEMON_UNIT = REPO_ROOT / "ops" / "systemd" / "tier0-wsl-24x5-daemon.service"
GUARD_UNIT = REPO_ROOT / "docker" / "systemd" / "tier0-workstation-sota-guard.service"

SYMBOLS: tuple[str, ...] = ("NVDA", "SMCI", "PLTR", "AMD", "MU", "TSLA")
# Tuesday 2026-12-08 11:30 ET (EST, UTC-5) -> regular-hours core; previous close 2026-12-07 21:00Z.
NOW_UTC = datetime(2026, 12, 8, 16, 30, tzinfo=UTC)
PREV_CLOSE_UTC = datetime(2026, 12, 7, 21, 0, tzinfo=UTC)
_CRED_ENV = (
    "ALPACA_PA1_API_KEY",
    "ALPACA_PA1_SECRET",
    "ALPACA_PA1_SECRET_KEY",
    "APCA_API_KEY_ID",
    "APCA_API_SECRET_KEY",
)


def _iso_z(ts: datetime) -> str:
    return ts.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _fake_bars_payload() -> dict[str, Any]:
    """Deterministic SIP-shaped bars: 10 bars before the previous close, 21 current-session."""
    bars: dict[str, list[dict[str, Any]]] = {}
    for sym_idx, sym in enumerate(SYMBOLS):
        base = 50.0 + 25.0 * sym_idx
        drift = 0.02 * (sym_idx + 1) * (1 if sym_idx % 2 == 0 else -1)
        items: list[dict[str, Any]] = []
        for step in range(10):
            ts = PREV_CLOSE_UTC - timedelta(minutes=10 - step)
            px = base - 1.0 + 0.01 * step
            items.append(
                {
                    "t": _iso_z(ts),
                    "o": px,
                    "h": px + 0.05,
                    "l": px - 0.05,
                    "c": px,
                    "v": 900 + step,
                    "vw": px,
                }
            )
        for step in range(21):
            ts = NOW_UTC - timedelta(minutes=20 - step)
            px = base + drift * step * (1 + sym_idx)
            vol = 1_000 + 50 * step + (4_000 if step == 20 and sym == "SMCI" else 0)
            items.append(
                {
                    "t": _iso_z(ts),
                    "o": px - 0.01,
                    "h": px + 0.10,
                    "l": px - 0.10,
                    "c": px,
                    "v": vol,
                    "vw": px - 0.02,
                }
            )
        bars[sym] = items
    return {"bars": bars, "next_page_token": None}


class _FakeResp:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload


class _FakeGet:
    def __init__(self, status_code: int = 200, payload: Any = None) -> None:
        self.status_code = status_code
        self.payload = _fake_bars_payload() if payload is None else payload
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        url: str,
        *,
        params: Mapping[str, str],
        headers: Mapping[str, str],
        timeout: tuple[float, float],
    ) -> _FakeResp:
        self.calls.append({"url": url, "params": dict(params), "headers": dict(headers)})
        assert timeout[0] > 0 and timeout[1] > 0
        return _FakeResp(self.status_code, self.payload)


@pytest.fixture
def paper_creds(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _CRED_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ALPACA_PA1_API_KEY", "PKFIXTUREKEY")
    monkeypatch.setenv("ALPACA_PA1_SECRET", "fixture-secret")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")


# --- Finding #17: --bars-source selection --------------------------------------------------


def test_bars_source_defaults_offline_synthetic_and_env_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(BARS_SOURCE_ENV, raising=False)
    assert _parse_args(["--once"]).bars_source == "offline_synthetic"
    monkeypatch.setenv(BARS_SOURCE_ENV, "alpaca_sip")
    assert _parse_args(["--once"]).bars_source == "alpaca_sip"
    assert _parse_args(["--once", "--bars-source", "offline_synthetic"]).bars_source == (
        "offline_synthetic"
    )


def test_bars_source_rejects_unknown_env_and_prewall_sip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(BARS_SOURCE_ENV, "polygon")
    with pytest.raises(SystemExit):
        _parse_args(["--once"])
    monkeypatch.delenv(BARS_SOURCE_ENV)
    with pytest.raises(SystemExit):
        _parse_args(["--once", "--bars-source", "alpaca_sip", "--mode", "prewall_pit"])


def test_offline_synthetic_default_never_touches_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")

    def _no_network(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("offline_synthetic must not perform HTTP")

    monkeypatch.setattr(requests.Session, "get", _no_network)
    path = run_once(manifest_dir=tmp_path, mode="prospective_paper", repo_root=REPO_ROOT)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["data_source"] == "offline_synthetic"
    assert data["bars_source"] == "offline_synthetic"
    assert data["is_synthetic"] is True
    assert {a["session_bucket"] for a in data["sample_alerts"]} == {"RTH_CORE"}


# --- Finding #17: mocked Alpaca SIP -> external_bars -----------------------------------------


def test_alpaca_sip_fetch_shapes_bars_and_uses_readonly_sip_request(paper_creds: None) -> None:
    fake = _FakeGet()
    bars_df, sip_bars = fetch_alpaca_sip_bars(SYMBOLS, now_utc=NOW_UTC, http_get=fake)
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["url"] == ALPACA_DATA_BARS_URL
    assert call["params"]["feed"] == "sip"
    assert call["params"]["timeframe"] == "1Min"
    assert call["params"]["symbols"] == ",".join(SYMBOLS)
    assert call["params"]["end"] == _iso_z(NOW_UTC)
    assert call["headers"]["APCA-API-KEY-ID"] == "PKFIXTUREKEY"
    assert set(bars_df["symbol"].unique().to_list()) == set(SYMBOLS)
    assert {"volume", "vwap", "prev_close", "session_open"} <= set(bars_df.columns)
    nvda = bars_df.filter(bars_df["symbol"] == "NVDA").sort("bar_ts_utc")
    # prev_close is the last print before the previous XNYS close; session_open the first
    # print of the current session segment.
    assert nvda["prev_close"][0] == pytest.approx(49.0 + 0.09)
    assert nvda["session_open"][0] == pytest.approx(50.0 - 0.01)
    assert len(sip_bars) == bars_df.height


def test_alpaca_sip_run_once_uses_bar_derived_metrics_and_real_session(
    tmp_path: Path, paper_creds: None
) -> None:
    bars_df, sip_bars = fetch_alpaca_sip_bars(SYMBOLS, now_utc=NOW_UTC, http_get=_FakeGet())
    path = run_once(
        manifest_dir=tmp_path,
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        external_bars_df=bars_df,
        external_sip_bars=sip_bars,
        now_utc=NOW_UTC + timedelta(seconds=30),
        bars_source="alpaca_sip",
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["data_source"] == "external_bars"
    assert data["bars_source"] == "alpaca_sip"
    assert data["is_synthetic"] is False
    alerts = data["sample_alerts"]
    assert alerts, "expected advisory alerts from the mocked SIP cross-section"
    assert {a["session_bucket"] for a in alerts} == {"RTH_CORE"}
    # Bar-derived inputs replace the synthetic constants (0.45/2.10, 2.80/3.80).
    for alert in alerts:
        metrics = derive_bar_metrics(
            bars_df,
            symbol=alert["symbol"],
            asof_utc=datetime.fromisoformat(alert["bar_ts_utc"]),
        )
        assert alert["vwap_dist_atr"] == pytest.approx(metrics.vwap_dist_atr)
        assert alert["rvol_at_time"] == pytest.approx(metrics.rvol_at_time)
        assert alert["vwap_dist_atr"] not in (0.45, 2.10)
        assert alert["rvol_at_time"] not in (2.80, 3.80)
    smci = next(a for a in alerts if a["symbol"] == "SMCI")
    assert smci["rvol_at_time"] > 3.0
    assert data["order_eligible"] is False
    assert all(a.get("order_eligible", False) is False for a in alerts)


def test_classify_session_bucket_et_real_buckets() -> None:
    assert classify_session_bucket_et(datetime(2026, 12, 8, 14, 45, tzinfo=UTC)) == "RTH_OPEN"
    assert classify_session_bucket_et(datetime(2026, 12, 8, 16, 30, tzinfo=UTC)) == "RTH_CORE"
    assert classify_session_bucket_et(datetime(2026, 12, 8, 20, 45, tzinfo=UTC)) == "RTH_CLOSE"
    assert classify_session_bucket_et(datetime(2026, 12, 8, 12, 0, tzinfo=UTC)) == "PRE_MARKET"
    assert classify_session_bucket_et(datetime(2026, 12, 8, 22, 0, tzinfo=UTC)) == "AFTER_HOURS"


def test_derive_bar_metrics_fails_closed_without_volume(paper_creds: None) -> None:
    bars_df, _ = fetch_alpaca_sip_bars(SYMBOLS, now_utc=NOW_UTC, http_get=_FakeGet())
    with pytest.raises(RuntimeError, match="volume"):
        derive_bar_metrics(bars_df.drop("volume"), symbol="NVDA", asof_utc=NOW_UTC)


# --- Finding #17: fail-closed paths ----------------------------------------------------------


def test_alpaca_sip_missing_creds_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _CRED_ENV:
        monkeypatch.delenv(name, raising=False)
    fake = _FakeGet()
    with pytest.raises(AlpacaSipBarsError, match="Missing ALPACA_PA1"):
        fetch_alpaca_sip_bars(SYMBOLS, now_utc=NOW_UTC, http_get=fake)
    assert fake.calls == []


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_alpaca_sip_http_error_fails_closed(paper_creds: None, status: int) -> None:
    with pytest.raises(AlpacaSipBarsError, match=f"HTTP status {status}"):
        fetch_alpaca_sip_bars(SYMBOLS, now_utc=NOW_UTC, http_get=_FakeGet(status_code=status))


def test_alpaca_sip_transport_error_fails_closed(paper_creds: None) -> None:
    def _boom(*_a: Any, **_k: Any) -> Any:
        raise requests.ConnectTimeout("fixture timeout")

    with pytest.raises(AlpacaSipBarsError, match="ConnectTimeout"):
        fetch_alpaca_sip_bars(SYMBOLS, now_utc=NOW_UTC, http_get=_boom)


def test_alpaca_sip_empty_and_thin_cohort_fail_closed(paper_creds: None) -> None:
    with pytest.raises(AlpacaSipBarsError, match="zero bars"):
        fetch_alpaca_sip_bars(SYMBOLS, now_utc=NOW_UTC, http_get=_FakeGet(payload={"bars": {}}))
    thin = _fake_bars_payload()
    for sym in ("AMD", "MU"):
        thin["bars"].pop(sym)
    with pytest.raises(AlpacaSipBarsError, match="need 5"):
        fetch_alpaca_sip_bars(SYMBOLS, now_utc=NOW_UTC, http_get=_FakeGet(payload=thin))


def test_main_alpaca_sip_without_creds_exits_2_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in _CRED_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    rc = main(["--once", "--bars-source", "alpaca_sip", "--manifest-dir", str(tmp_path)])
    assert rc == 2
    assert "FAIL-CLOSED bars_source=alpaca_sip" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


# --- Daemon systemd unit contract ------------------------------------------------------------


def test_daemon_unit_runs_alpaca_sip_under_fnox_paper_with_zero_secrets() -> None:
    text = DAEMON_UNIT.read_text(encoding="utf-8")
    assert "Environment=LIVE_EXECUTION_ENABLED=false" in text
    assert "Environment=TIER0_WSL_24X5_BARS_SOURCE=alpaca_sip" in text
    exec_lines = [ln for ln in text.splitlines() if ln.startswith("ExecStart=")]
    assert exec_lines == [
        "ExecStart=%h/.local/share/mise/shims/fnox exec --profile paper -- "
        "%h/noesis/.venv/bin/python %h/noesis/scripts/run_wsl_24x5_daemon.py --once "
        "--bars-source alpaca_sip"
    ]
    for forbidden in ("APCA_API", "ALPACA_PA1_API_KEY", "ALPACA_PA1_SECRET", "EnvironmentFile="):
        assert forbidden not in text
    assert "--profile live" not in text


def test_guard_unit_has_execstoppost_hygiene() -> None:
    text = GUARD_UNIT.read_text(encoding="utf-8")
    stop_lines = [ln for ln in text.splitlines() if ln.startswith("ExecStopPost=")]
    assert len(stop_lines) == 1
    assert stop_lines[0].startswith("ExecStopPost=-")
    assert "workstation_preflight_resume_manifest.json.tmp.*" in stop_lines[0]
    assert "SERVICE_RESULT" in stop_lines[0]


# --- Owner restic backup-age gate ------------------------------------------------------------


def _check_receipt(receipt: Path, **env: str) -> subprocess.CompletedProcess[str]:
    bash = shutil.which("bash")
    assert bash is not None
    run_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **env}
    return subprocess.run(
        [
            bash,
            "-c",
            'source "$1" && check_restic_backup_receipt "$2"',
            "restic-gate-test",
            str(PREFLIGHT_SH),
            str(receipt),
        ],
        env=run_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _write_receipt(path: Path, **fields: Any) -> Path:
    doc = {
        "exit_code": 0,
        "verified_restore_ok": True,
        "finished_at_utc": _iso_z(datetime.now(tz=UTC) - timedelta(hours=2)),
    }
    doc.update(fields)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_restic_receipt_fresh_verified_passes(tmp_path: Path) -> None:
    proc = _check_receipt(_write_receipt(tmp_path / "r.json"))
    assert proc.returncode == 0, proc.stderr
    assert "verified_restore_ok=true" in proc.stdout


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"finished_at_utc": _iso_z(datetime.now(tz=UTC) - timedelta(hours=37))}, "outside"),
        ({"exit_code": 1}, "exit_code"),
        ({"exit_code": "0"}, "exit_code"),
        ({"verified_restore_ok": False}, "verified_restore_ok"),
        ({"verified_restore_ok": "true"}, "verified_restore_ok"),
        ({"finished_at_utc": "2026-12-08T10:00:00"}, "UTC"),
        ({"finished_at_utc": "yesterday"}, "ISO-8601"),
        ({"finished_at_utc": _iso_z(datetime.now(tz=UTC) + timedelta(hours=1))}, "outside"),
    ],
)
def test_restic_receipt_stale_or_unverified_fails_closed(
    tmp_path: Path, fields: dict[str, Any], reason: str
) -> None:
    proc = _check_receipt(_write_receipt(tmp_path / "r.json", **fields))
    assert proc.returncode != 0
    assert "invalid or stale restic backup receipt" in proc.stderr
    assert reason in proc.stderr


def test_restic_receipt_missing_or_bad_max_age_fails_closed(tmp_path: Path) -> None:
    proc = _check_receipt(tmp_path / "absent.json")
    assert proc.returncode != 0 and "invalid or stale" in proc.stderr
    proc = _check_receipt(
        _write_receipt(tmp_path / "r.json"), TIER0_RESTIC_BACKUP_MAX_AGE_SECS="-5"
    )
    assert proc.returncode != 0 and "positive integer" in proc.stderr


def test_preflight_restic_gate_and_cache_reclaim_retirement_contract() -> None:
    text = PREFLIGHT_SH.read_text(encoding="utf-8")
    assert (
        "${TIER0_RESTIC_BACKUP_RECEIPT:-$HOME/.local/state/noesis/restic-backup-latest.json}"
        in (text)
    )
    assert "${TIER0_RESTIC_BACKUP_MAX_AGE_SECS:-129600}" in text  # 36h
    assert 'case "${TIER0_RESTIC_BACKUP_GATE:-enforced}" in' in text
    required = text.split("SYSTEMD_TIMERS=(", 1)[1].split(")", 1)[0]
    assert "tier0-wsl-cache-reclaim.timer" not in required
    optional = text.split("OPTIONAL_SYSTEMD_TIMERS=(", 1)[1].split(")", 1)[0]
    assert "tier0-wsl-cache-reclaim.timer" in optional
    reconcile_loop = next(
        ln for ln in text.splitlines() if ln.strip().startswith("for tmr in tier0-live-tier1")
    )
    assert "cache-reclaim" not in reconcile_loop
    ps1 = (REPO_ROOT / "scripts" / "preflight_resume.ps1").read_text(encoding="utf-8")
    ps1_required = ps1.split("$SystemdTimers = @(", 1)[1].split(")", 1)[0]
    assert "tier0-wsl-cache-reclaim.timer" not in ps1_required
    assert os.stat(PREFLIGHT_SH).st_mode & 0o111
