"""Item 736 final residuals: live 24/5 Alpaca SIP bars source, restic backup-age gate, units.

Offline only: the Alpaca SIP fetcher is exercised through an injected fake of the official
`StockHistoricalDataClient` (via `bars_client_factory`), and the
restic receipt gate is exercised by sourcing `scripts/preflight_resume.sh` (which returns before
`set -euo pipefail` when sourced) and calling `check_restic_backup_receipt` directly.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.common.exceptions import APIError
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrameUnit
from scripts.run_wsl_24x5_daemon import (
    ALPACA_MAX_BARS,
    BARS_SOURCE_ENV,
    DEFAULT_MAX_BAR_AGE_SEC,
    MANIFEST_FILENAME,
    MAX_BAR_AGE_ENV,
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


class _FakeBarsClient:
    """Offline stand-in for `StockHistoricalDataClient(raw_data=True).get_stock_bars`."""

    def __init__(self, payload: Any = None, exc: BaseException | None = None) -> None:
        self.payload = _fake_bars_payload()["bars"] if payload is None else payload
        self.exc = exc
        self.creds: list[tuple[str, str]] = []
        self.requests: list[StockBarsRequest] = []

    def factory(self, api_key: str, secret_key: str) -> _FakeBarsClient:
        self.creds.append((api_key, secret_key))
        return self

    def get_stock_bars(self, request_params: StockBarsRequest) -> Any:
        self.requests.append(request_params)
        if self.exc is not None:
            raise self.exc
        return self.payload


def _fetch(fake: _FakeBarsClient, **kwargs: Any) -> Any:
    return fetch_alpaca_sip_bars(
        SYMBOLS, now_utc=kwargs.pop("now_utc", NOW_UTC), bars_client_factory=fake.factory, **kwargs
    )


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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv(BARS_SOURCE_ENV, raising=False)

    def _no_network(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("offline_synthetic must not perform HTTP")

    monkeypatch.setattr(StockHistoricalDataClient, "get_stock_bars", _no_network)
    assert main(["--once", "--manifest-dir", str(tmp_path)]) == 0
    path = tmp_path / MANIFEST_FILENAME
    assert capsys.readouterr().out == f"Wrote {path}\n"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["data_source"] == "offline_synthetic"
    assert data["bars_source"] == "offline_synthetic"
    assert data["is_synthetic"] is True
    assert {a["session_bucket"] for a in data["sample_alerts"]} == {"RTH_CORE"}


# --- Finding #17: mocked Alpaca SIP -> external_bars -----------------------------------------


def test_alpaca_sip_fetch_shapes_bars_and_uses_readonly_sip_request(paper_creds: None) -> None:
    fake = _FakeBarsClient()
    bars_df, sip_bars = _fetch(fake)
    assert fake.creds == [("PKFIXTUREKEY", "fixture-secret")]
    assert len(fake.requests) == 1
    req = fake.requests[0]
    assert isinstance(req, StockBarsRequest)
    assert req.feed == DataFeed.SIP
    assert req.adjustment == Adjustment.RAW
    assert req.timeframe.amount_value == 1 and req.timeframe.unit_value == TimeFrameUnit.Minute
    assert req.symbol_or_symbols == list(SYMBOLS)
    # alpaca-py normalizes tz-aware datetimes to naive UTC on the request model.
    assert req.end is not None and req.end.replace(tzinfo=UTC) == NOW_UTC
    assert req.limit == ALPACA_MAX_BARS
    fields = req.to_request_fields()
    assert fields["symbols"] == ",".join(SYMBOLS)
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
    bars_df, sip_bars = _fetch(_FakeBarsClient())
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
    bars_df, _ = _fetch(_FakeBarsClient())
    with pytest.raises(RuntimeError, match="volume"):
        derive_bar_metrics(bars_df.drop("volume"), symbol="NVDA", asof_utc=NOW_UTC)


# --- Finding #17: fail-closed paths ----------------------------------------------------------


def test_alpaca_sip_missing_creds_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _CRED_ENV:
        monkeypatch.delenv(name, raising=False)
    fake = _FakeBarsClient()
    with pytest.raises(AlpacaSipBarsError, match="Missing ALPACA_PA1"):
        _fetch(fake)
    assert fake.creds == [] and fake.requests == []


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_alpaca_sip_sdk_api_error_fails_closed(paper_creds: None, status: int) -> None:
    # APIError only reads `http_error.response.status_code`; a namespace stub keeps tests offline.
    http_error = SimpleNamespace(response=SimpleNamespace(status_code=status), request=None)
    fake = _FakeBarsClient(exc=APIError('{"code": 40010001, "message": "fixture"}', http_error))
    with pytest.raises(AlpacaSipBarsError, match="APIError") as info:
        _fetch(fake)
    assert isinstance(info.value.__cause__, APIError)
    assert info.value.__cause__.status_code == status


@pytest.mark.parametrize(
    "exc",
    [
        ConnectionError("fixture connection reset"),
        TimeoutError("fixture timeout"),
        ValueError("The data in response does not match any known keys."),
    ],
)
def test_alpaca_sip_transport_and_malformed_errors_fail_closed(
    paper_creds: None, exc: BaseException
) -> None:
    with pytest.raises(AlpacaSipBarsError, match=type(exc).__name__):
        _fetch(_FakeBarsClient(exc=exc))


def test_alpaca_sip_non_mapping_and_unrequested_symbol_fail_closed(paper_creds: None) -> None:
    with pytest.raises(AlpacaSipBarsError, match="not a symbol->bars mapping"):
        _fetch(_FakeBarsClient(payload=[]))
    payload = _fake_bars_payload()["bars"]
    payload["GME"] = payload["NVDA"]
    with pytest.raises(AlpacaSipBarsError, match="unrequested symbol"):
        _fetch(_FakeBarsClient(payload=payload))


def test_alpaca_sip_empty_and_thin_cohort_fail_closed(paper_creds: None) -> None:
    with pytest.raises(AlpacaSipBarsError, match="zero bars"):
        _fetch(_FakeBarsClient(payload={}))
    thin = _fake_bars_payload()["bars"]
    for sym in ("AMD", "MU"):
        thin.pop(sym)
    with pytest.raises(AlpacaSipBarsError, match="need 5"):
        _fetch(_FakeBarsClient(payload=thin))


def test_alpaca_sip_bar_cap_reached_fails_closed_as_truncated(paper_creds: None) -> None:
    with pytest.raises(AlpacaSipBarsError, match="truncated"):
        _fetch(_FakeBarsClient(), max_bars=50)


# --- Sentinel R1 P2-1: stale live SIP bars fail closed ----------------------------------------


def test_alpaca_sip_stale_newest_bar_fails_closed(paper_creds: None) -> None:
    # Newest fixture bar is at NOW_UTC; 10 minutes later it is 600s old (> 300s default).
    with pytest.raises(AlpacaSipBarsError, match="refusing stale bars"):
        _fetch(_FakeBarsClient(), now_utc=NOW_UTC + timedelta(minutes=10))
    # Within the configured ceiling the same bars pass.
    bars_df, _ = _fetch(
        _FakeBarsClient(), now_utc=NOW_UTC + timedelta(minutes=10), max_bar_age_sec=900
    )
    assert bars_df.height > 0
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(AlpacaSipBarsError, match="max_bar_age_sec"):
            _fetch(_FakeBarsClient(), max_bar_age_sec=bad)


def test_max_bar_age_cli_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(MAX_BAR_AGE_ENV, raising=False)
    assert _parse_args(["--once"]).max_bar_age_sec == float(DEFAULT_MAX_BAR_AGE_SEC)
    assert _parse_args(["--once", "--max-bar-age-sec", "120"]).max_bar_age_sec == 120.0
    monkeypatch.setenv(MAX_BAR_AGE_ENV, "45")
    assert _parse_args(["--once"]).max_bar_age_sec == 45.0
    for bad in ("0", "-3", "abc", "nan"):
        with pytest.raises(SystemExit):
            _parse_args(["--once", "--max-bar-age-sec", bad])


def test_main_alpaca_sip_without_creds_exits_2_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in _CRED_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    rc = main(["--once", "--bars-source", "alpaca_sip", "--manifest-dir", str(tmp_path)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "FAIL-CLOSED bars_source=alpaca_sip" in err
    record = json.loads(err.strip().splitlines()[-1])
    assert record["status"] == "FAIL-CLOSED" and record["stage"] == "fetch"
    assert record["error_type"] == "AlpacaSipBarsError" and record["exit_code"] == 2
    assert list(tmp_path.iterdir()) == []


# --- Sentinel R1 P2-2: CLOSED session / degenerate cross-section exits 2 cleanly -------------


@pytest.mark.parametrize(
    "message",
    [
        "Bar 2026-12-05T15:00:00+00:00 falls in a CLOSED US equity session; refusing to bucket.",
        "Need at least 5 symbols with a bar at the latest timestamp",
    ],
)
def test_main_run_once_runtime_error_exits_2_with_structured_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    message: str,
) -> None:
    import scripts.run_wsl_24x5_daemon as daemon

    def _raise(**_kwargs: Any) -> Path:
        raise RuntimeError(message)

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setattr(daemon, "run_once", _raise)
    rc = main(["--once", "--manifest-dir", str(tmp_path)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    record = json.loads(err.strip().splitlines()[-1])
    assert record["event"] == "wsl_24x5_daemon_fail_closed"
    assert record["stage"] == "run_once" and record["error_type"] == "RuntimeError"
    assert record["error"] == message and record["manifest_published"] is False
    assert record["bars_source"] == "offline_synthetic"
    assert list(tmp_path.iterdir()) == []


def test_main_closed_session_real_bars_exit_2_without_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    paper_creds: None,
) -> None:
    """A weekend (CLOSED) external cross-section is refused by run_once and main exits 2."""
    import scripts.run_wsl_24x5_daemon as daemon

    weekend = datetime(2026, 12, 5, 16, 30, tzinfo=UTC)  # Saturday
    rows = [
        {
            "symbol": sym,
            "bar_ts_utc": weekend,
            "open": 10.0 + i,
            "high": 10.5 + i,
            "low": 9.5 + i,
            "close": 10.2 + i,
            "volume": 1_000.0,
            "vwap": 10.1 + i,
            "prev_close": 10.0 + i,
            "session_open": 10.0 + i,
        }
        for i, sym in enumerate(SYMBOLS)
    ]
    import polars as pl

    def _fake_fetch(*_a: Any, **_k: Any) -> Any:
        return pl.DataFrame(rows, schema_overrides={"bar_ts_utc": pl.Datetime("us", "UTC")}), []

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    # An open timer tick with invalid weekend data must still fail.
    monkeypatch.setattr(daemon, "_sip_closure", lambda *_: None)
    monkeypatch.setattr(daemon, "fetch_alpaca_sip_bars", _fake_fetch)
    rc = main(["--once", "--bars-source", "alpaca_sip", "--manifest-dir", str(tmp_path / "out")])
    assert rc == 2
    record = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert record["stage"] == "run_once" and record["error_type"] == "RuntimeError"
    assert not (tmp_path / "out" / "wsl_24x5_daemon_manifest.json").exists()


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


# --- PR #317 R1 P1-2: dual-drive receipt + preflight_resume.ps1 fail-closed parity ----------

PREFLIGHT_PS1 = REPO_ROOT / "scripts" / "preflight_resume.ps1"
_RESTIC_ENV = (
    "TIER0_RESTIC_BACKUP_GATE",
    "TIER0_RESTIC_BACKUP_MAX_AGE_SECS",
    "TIER0_RESTIC_BACKUP_RECEIPT",
)
_PS1_MARK = "@@PS1_JSON@@"


def _pwsh_json(
    script: str, scrubbed: tuple[str, ...], **env: str
) -> tuple[subprocess.CompletedProcess[str], Any]:
    """Run `script` under pwsh (TIER0_TEST_PS1 names the script) and parse its marked JSON line."""
    pwsh = shutil.which("pwsh")
    assert pwsh is not None, "installed pwsh is required for the preflight_resume.ps1 parity gate"
    run_env = {k: v for k, v in os.environ.items() if k not in scrubbed}
    run_env.update(env, TIER0_TEST_PS1=str(PREFLIGHT_PS1))
    proc = subprocess.run(
        [pwsh, "-NoProfile", "-NonInteractive", "-Command", script],
        env=run_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith(_PS1_MARK))
    return proc, json.loads(line.removeprefix(_PS1_MARK))


def _run_pwsh(body: str, **env: str) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    """Dot-source preflight_resume.ps1 (helpers only, no probes) and run `body` under pwsh."""
    script = (
        "$ErrorActionPreference='Stop'; . $env:TIER0_TEST_PS1; $Json = $true; "
        f"$out = & {{ {body} }}; '{_PS1_MARK}' + ($out | ConvertTo-Json -Depth 6 -Compress)"
    )
    return _pwsh_json(script, _RESTIC_ENV, **env)


def _ps1_restic_gate(receipt: Path, **env: str) -> tuple[str, dict[str, Any] | None]:
    proc, out = _run_pwsh(
        "Invoke-ResticBackupGate; "
        "@{ gate = $Gates['restic_backup_fresh']; failures = @($Failures) }",
        TIER0_RESTIC_BACKUP_RECEIPT=str(receipt),
        **env,
    )
    return proc.stdout + proc.stderr, out["gate"]


def _fresh(hours: float = 2.0) -> str:
    return _iso_z(datetime.now(tz=UTC) - timedelta(hours=hours))


def _repo(**fields: Any) -> dict[str, Any]:
    return {"status": "OK", "restic_check_ok": True, "finished_at_utc": _fresh(), **fields}


_DUAL_OK: dict[str, Any] = {
    "primary_z": _repo(verified_restore_ok=True),
    "secondary_c": _repo(restic_copy_ok=True),
}

_RECEIPT_REJECTS: list[tuple[dict[str, Any], str]] = [
    ({"finished_at_utc": _fresh(37)}, "outside"),
    ({"exit_code": 1}, "exit_code"),
    ({"exit_code": "0"}, "exit_code"),
    ({"exit_code": 0.0}, "exit_code"),
    ({"verified_restore_ok": False}, "verified_restore_ok"),
    ({"verified_restore_ok": "true"}, "verified_restore_ok"),
    ({"finished_at_utc": "2026-12-08T10:00:00"}, "UTC"),
    ({"finished_at_utc": "2026-12-08T10:00:00+05:00"}, "UTC"),
    ({"finished_at_utc": "yesterday"}, "ISO-8601"),
    ({"finished_at_utc": _fresh(-1)}, "outside"),
    ({**_DUAL_OK, "secondary_c": _repo(restic_copy_ok=False)}, "secondary_c.restic_copy_ok"),
    ({**_DUAL_OK, "secondary_c": _repo()}, "secondary_c.restic_copy_ok"),
    (
        {**_DUAL_OK, "secondary_c": _repo(restic_copy_ok=True, finished_at_utc=_fresh(37))},
        "secondary_c.receipt age",
    ),
    ({**_DUAL_OK, "primary_z": _repo(status="FAILED")}, "primary_z.status must be OK"),
    ({**_DUAL_OK, "primary_z": _repo(verified_restore_ok=False)}, "primary_z.verified_restore_ok"),
    ({**_DUAL_OK, "secondary_repo": None}, "secondary_repo must be a JSON object"),
    ({"repos": []}, "repos must be a non-empty JSON array"),
    ({"repos": [_repo(restic_check_ok=False)]}, "repos[0].restic_check_ok"),
]


def _ids(cases: list[tuple[dict[str, Any], str]]) -> list[str]:
    return [reason.replace(" ", "_") + f"-{i}" for i, (_, reason) in enumerate(cases)]


def test_restic_dual_drive_receipt_passes_both_preflights(tmp_path: Path) -> None:
    receipt = _write_receipt(tmp_path / "r.json", **_DUAL_OK)
    proc = _check_receipt(receipt)
    assert proc.returncode == 0, proc.stderr
    assert "dual_drive=primary_z,secondary_c" in proc.stdout
    _, gate = _ps1_restic_gate(receipt)
    assert gate is not None and gate["ok"] is True, gate
    assert "dual_drive=primary_z,secondary_c" in gate["detail"]
    assert "verified_restore_ok=true" in gate["detail"]


@pytest.mark.parametrize(("fields", "reason"), _RECEIPT_REJECTS, ids=_ids(_RECEIPT_REJECTS))
def test_restic_receipt_rejects_fail_closed_in_sh_and_ps1(
    tmp_path: Path, fields: dict[str, Any], reason: str
) -> None:
    receipt = _write_receipt(tmp_path / "r.json", **fields)
    proc = _check_receipt(receipt)
    assert proc.returncode != 0
    assert "invalid or stale restic backup receipt" in proc.stderr and reason in proc.stderr
    _, gate = _ps1_restic_gate(receipt)
    assert gate is not None and gate["ok"] is False, gate
    assert "invalid or stale restic backup receipt" in gate["detail"] and reason in gate["detail"]


def test_ps1_restic_gate_env_contract_matches_sh(tmp_path: Path) -> None:
    ok = _write_receipt(tmp_path / "r.json")
    _, gate = _ps1_restic_gate(tmp_path / "absent.json")
    assert gate is not None and gate["ok"] is False and "invalid or stale" in gate["detail"]
    _, gate = _ps1_restic_gate(ok, TIER0_RESTIC_BACKUP_MAX_AGE_SECS="-5")
    assert gate is not None and gate["ok"] is False and "positive integer" in gate["detail"]
    _, gate = _ps1_restic_gate(ok, TIER0_RESTIC_BACKUP_MAX_AGE_SECS="3600")
    assert gate is not None and gate["ok"] is False and "outside [-60, 3600]" in gate["detail"]
    _, gate = _ps1_restic_gate(ok, TIER0_RESTIC_BACKUP_GATE="enforced")
    assert gate is not None and gate["ok"] is True
    for bogus in ("Disabled", "off", "skip"):
        _, gate = _ps1_restic_gate(ok, TIER0_RESTIC_BACKUP_GATE=bogus)
        assert gate is not None and gate["ok"] is False, bogus
        assert f"unsupported TIER0_RESTIC_BACKUP_GATE={bogus}" in gate["detail"]
    # Only the exact explicit offline-fixture opt-out skips the gate, and it does so loudly.
    output, gate = _ps1_restic_gate(tmp_path / "absent.json", TIER0_RESTIC_BACKUP_GATE="disabled")
    assert gate is None
    assert "restic_backup_fresh gate disabled by TIER0_RESTIC_BACKUP_GATE=disabled" in output


@pytest.mark.parametrize(
    ("failures", "gates_total", "lanes", "verdict", "ready"),
    [
        (1, 12, ["sim-backtest", "paper", "half-auto-tv", "live"], "FAIL", []),
        (0, 0, ["sim-backtest", "paper", "half-auto-tv", "live"], "FAIL", []),
        (0, 12, [], "FAIL", []),
        (0, 12, ["sim-backtest", "paper", "half-auto-tv", "live"], "PASS", None),
    ],
)
def test_ps1_ready_lanes_fail_closed_parity(
    failures: int, gates_total: int, lanes: list[str], verdict: str, ready: list[str] | None
) -> None:
    lanes_ps = "@(" + ",".join(f"'{lane}'" for lane in lanes) + ")"
    _, out = _run_pwsh(
        f"$v = Resolve-PreflightVerdict -FailureCount {failures} -GatesTotal {gates_total} "
        f"-CandidateLanes {lanes_ps}; "
        "[ordered]@{ verdict = $v.Verdict; passed = $v.Passed; ready_lanes = $v.ReadyLanes; "
        "csv = $v.ReadyLanesCsv; count = $v.ReadyLanes.Count }"
    )
    expected = lanes if ready is None else ready
    assert out["verdict"] == verdict
    assert out["passed"] is (verdict == "PASS")
    # Empty lanes must serialize as a JSON array `[]` (never null) and print `lanes=none`.
    assert out["ready_lanes"] == expected and out["count"] == len(expected)
    assert out["csv"] == (",".join(expected) if expected else "none")


def test_ps1_manifest_wires_verdict_and_restic_gate_source_contract() -> None:
    text = PREFLIGHT_PS1.read_text(encoding="utf-8")
    assert '$ReadyLanes = @("sim-backtest"' not in text
    assert "$ReadyLanes = $VerdictInfo.ReadyLanes" in text
    assert "ready_lanes                   = $ReadyLanes" in text
    tail = text.split("# Build & atomically write workstation_preflight_resume_manifest.json", 1)
    assert "Invoke-ResticBackupGate" in tail[0].rsplit("function Invoke-ResticBackupGate", 1)[1]
    receipt_fn = text.split("function Test-ResticBackupReceipt", 1)[1].split("\nfunction ", 1)[0]
    assert "[System.Text.Json.JsonDocument]::Parse(" in receipt_fn
    assert "ConvertFrom-Json" not in receipt_fn
    assert "switch -CaseSensitive ($mode)" in text


# --- Item 899: preflight_resume.ps1 gate 7 (disk_z_env) after the native ext4 cutover --------
# Gate 7 no longer expects the retired Z:\noesis checkout or Z:\workspaces. It keeps the one
# Windows-side fact left, the Z:\sota-data directory, and says so in its own output.
#
# The harness lifts the script's own code from its AST: Get-PersistedEnvValue, Record-Gate, the
# statement that resolves $DataRoot and the gate statements. They run unmodified against a
# double for the environment scopes (a class that answers [Environment]::GetEnvironmentVariable)
# and a double for the filesystem (Test-Path and Get-Item over a synthetic path map). Nothing
# reads a real variable, drive or WSL distribution, and the script itself is never run.

_GATE7_VAR = "TIER0_DATA_ROOT"
_GATE7_ROOT = "Z:\\sota-data"
_GATE7_STALE_ROOT = "D:\\stale-data"
_GATE7_NOT_CERTIFIED = [
    "wsl_view_of_this_root",
    "paper_farm_wsl_fallback",
    "document_age_or_receipt",
]
# What the gate on main also required. Scenarios that carry it reproduce a defect on main too.
_LEGACY_VARS = {"TIER0_REPO_ROOT": "Z:\\noesis"}
_LEGACY_DIRS = {"Z:\\noesis": "directory", "Z:\\workspaces": "directory"}
_LAYOUT_ENV = ("TIER0_REPO_ROOT", "TIER0_DATA_ROOT")
_GATE7_HARNESS = (
    r"""
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

class Environment {
    static [object] GetEnvironmentVariable([string]$Name, [object]$Scope) {
        $values = $global:Tier0TestScopes[[string]$Scope]
        if ($null -ne $values -and $values.ContainsKey($Name)) { return $values[$Name] }
        return $null
    }
}
function Test-Path {
    [CmdletBinding()]
    param([string]$LiteralPath, [string]$PathType = 'Any')
    $global:Tier0TestProbes.Add($LiteralPath)
    $kind = $global:Tier0TestFs[$LiteralPath]
    if ($null -eq $kind) { return $false }
    if ($PathType -eq 'Container') { return ($kind -ne 'file') }
    if ($PathType -eq 'Leaf') { return ($kind -eq 'file') }
    return $true
}
function Get-Item {
    [CmdletBinding()]
    param([string]$LiteralPath, [switch]$Force)
    $kind = $global:Tier0TestFs[$LiteralPath]
    if ($null -eq $kind) { return $null }
    $attributes = [System.IO.FileAttributes]::Directory
    if ($kind -eq 'file') { $attributes = [System.IO.FileAttributes]::Archive }
    if ($kind -in @('junction', 'symlink')) {
        $attributes = $attributes -bor [System.IO.FileAttributes]::ReparsePoint
    }
    return [pscustomobject]@{ PSIsContainer = ($kind -ne 'file'); Attributes = $attributes }
}

$tokens = $null
$errors = $null
$parser = [System.Management.Automation.Language.Parser]
$ast = $parser::ParseFile($env:TIER0_TEST_PS1, [ref]$tokens, [ref]$errors)
if ($errors.Count -gt 0) { throw ($errors | Out-String) }
$statements = @($ast.EndBlock.Statements)
function Find-Statement {
    param([string]$Prefix)
    for ($i = 0; $i -lt $statements.Count; $i++) {
        if ($statements[$i].Extent.Text.StartsWith($Prefix)) { return $i }
    }
    throw "statement not found: $Prefix"
}
foreach ($name in @('Get-PersistedEnvValue', 'Record-Gate')) {
    . ([scriptblock]::Create($statements[(Find-Statement "function $name ")].Extent.Text))
}
$resolveIndex = Find-Statement 'if ([string]::IsNullOrWhiteSpace($DataRoot))'
$resolveDataRoot = [scriptblock]::Create($statements[$resolveIndex].Extent.Text)
$gateFirst = (Find-Statement 'foreach ($ep in $ExtendedPortalResults)') + 1
$gateLast = Find-Statement 'Record-Gate -Name "disk_z_env"'
if ($gateLast -lt $gateFirst) { throw 'gate 7 statements not found' }
$gateSource = ($statements[$gateFirst..$gateLast] | ForEach-Object { $_.Extent.Text }) -join "`n"
$gate7 = [scriptblock]::Create($gateSource)

$global:Tier0TestScopes = @{ User = @{ TIER0_TEST_PROBE = 'double' } }
$probe = [scriptblock]::Create("[Environment]::GetEnvironmentVariable('TIER0_TEST_PROBE', 'User')")
if ((& $probe) -ne 'double') { throw 'the environment double is not in effect for lifted code' }

function Invoke-Gate7Scenario {
    param($Scenario)
    $global:Tier0TestScopes = $Scenario['scopes']
    $global:Tier0TestFs = $Scenario['fs']
    $global:Tier0TestProbes = [System.Collections.Generic.List[string]]::new()
    $Json = $true
    $Gates = [ordered]@{}
    $Failures = [System.Collections.Generic.List[string]]::new()
    $DataRoot = ''
    . $resolveDataRoot
    . $gate7
    return [ordered]@{
        gate      = $Gates['disk_z_env']
        gates     = @($Gates.Keys)
        failures  = @($Failures)
        data_root = $DataRoot
        probes    = @($global:Tier0TestProbes)
    }
}
$scenarios = @($env:TIER0_TEST_SCENARIOS | ConvertFrom-Json -AsHashtable)
$results = @($scenarios | ForEach-Object { Invoke-Gate7Scenario $_ })
"""
    + f"'{_PS1_MARK}' + (ConvertTo-Json -InputObject $results -Depth 8 -Compress)\n"
)


def _gate7_scenario(
    *,
    user: str | None = None,
    machine: str | None = None,
    process: str | None = None,
    fs: dict[str, str] | None = None,
    legacy: bool = False,
) -> dict[str, Any]:
    """One synthetic Windows host: the data root variable per scope, and what the paths are.

    `legacy` adds what the gate on main also wanted (a TIER0_REPO_ROOT value in every scope that
    holds a data root, plus the two retired directories), so the scenario's result does not turn
    on the retired half.
    """
    scopes: dict[str, dict[str, str]] = {}
    for name, value in (("User", user), ("Machine", machine), ("Process", process)):
        scopes[name] = {} if value is None else {_GATE7_VAR: value}
        if legacy and value is not None:
            scopes[name].update(_LEGACY_VARS)
    paths = {_GATE7_ROOT: "directory"} if fs is None else dict(fs)
    if legacy:
        paths.update(_LEGACY_DIRS)
    return {"scopes": scopes, "fs": paths}


def _gate7(*scenarios: dict[str, Any]) -> list[dict[str, Any]]:
    """Run the script's own lookup and gate 7 statements once per scenario, in one pwsh process."""
    _, out = _pwsh_json(_GATE7_HARNESS, _LAYOUT_ENV, TIER0_TEST_SCENARIOS=json.dumps(scenarios))
    assert len(out) == len(scenarios), out
    return out


# Pass controls: green on main, on the first head of this change and now.
@pytest.mark.parametrize(
    "scenario",
    [
        _gate7_scenario(user=_GATE7_ROOT, process=_GATE7_ROOT, legacy=True),
        _gate7_scenario(machine=_GATE7_ROOT, process=_GATE7_ROOT, legacy=True),
        # A session opened before the variable was persisted is reported, never failed.
        _gate7_scenario(user=_GATE7_ROOT, legacy=True),
    ],
    ids=["user_scope", "machine_scope", "session_not_restarted"],
)
def test_ps1_gate7_pass_controls(scenario: dict[str, Any]) -> None:
    (out,) = _gate7(scenario)
    assert out["gates"] == ["disk_z_env"]
    assert out["gate"]["ok"] is True, out
    assert out["failures"] == []
    assert out["data_root"] == _GATE7_ROOT


# The defect this change is for: main fails these although the host is laid out correctly.
@pytest.mark.parametrize(
    "scenario",
    [
        _gate7_scenario(user=_GATE7_ROOT, process=_GATE7_ROOT),
        # A leftover Windows TIER0_REPO_ROOT is inert once Z:\noesis is gone (its readers test
        # the path before using it), so the gate does not judge it.
        {
            "scopes": {
                "User": {_GATE7_VAR: _GATE7_ROOT, **_LEGACY_VARS},
                "Machine": {},
                "Process": {_GATE7_VAR: _GATE7_ROOT, **_LEGACY_VARS},
            },
            "fs": {_GATE7_ROOT: "directory"},
        },
    ],
    ids=["data_root_only", "leftover_repo_root_variable"],
)
def test_ps1_gate7_passes_on_the_post_cutover_layout(scenario: dict[str, Any]) -> None:
    (out,) = _gate7(scenario)
    assert out["gate"]["ok"] is True, out
    assert out["failures"] == []
    assert out["probes"] == [_GATE7_ROOT]


# Wrong successes closed here: main and the first head of this change report these green.
@pytest.mark.parametrize(
    "scenario",
    [
        # (a) Only this session holds the value; neither persisted scope does.
        _gate7_scenario(process=_GATE7_ROOT, legacy=True),
        # (c) The path exists but is not a directory.
        _gate7_scenario(
            user=_GATE7_ROOT, process=_GATE7_ROOT, fs={_GATE7_ROOT: "file"}, legacy=True
        ),
        # A redirect: the name resolves, but to somewhere else.
        _gate7_scenario(
            user=_GATE7_ROOT, process=_GATE7_ROOT, fs={_GATE7_ROOT: "junction"}, legacy=True
        ),
        _gate7_scenario(
            user=_GATE7_ROOT, process=_GATE7_ROOT, fs={_GATE7_ROOT: "symlink"}, legacy=True
        ),
    ],
    ids=["session_only_value", "path_is_a_file", "path_is_a_junction", "path_is_a_symlink"],
)
def test_ps1_gate7_fails_closed_where_it_used_to_pass(scenario: dict[str, Any]) -> None:
    (out,) = _gate7(scenario)
    assert out["gate"]["ok"] is False, out
    assert [failure.split(":", 1)[0] for failure in out["failures"]] == ["disk_z_env"]


# Negative controls: refused on main, on the first head of this change and now.
@pytest.mark.parametrize(
    "scenario",
    [
        _gate7_scenario(user=_GATE7_ROOT, process=_GATE7_ROOT, fs={}, legacy=True),
        {
            "scopes": {"User": dict(_LEGACY_VARS), "Machine": {}, "Process": {}},
            "fs": dict(_LEGACY_DIRS),
        },
        _gate7_scenario(
            user="C:\\sota-data",
            fs={_GATE7_ROOT: "directory", "C:\\sota-data": "directory"},
            legacy=True,
        ),
        # A mounted root: the WSL share of the same folder, persisted in place of the drive path.
        _gate7_scenario(
            user="\\\\wsl.localhost\\Noesis-SOTA\\mnt\\z\\sota-data",
            fs={
                _GATE7_ROOT: "directory",
                "\\\\wsl.localhost\\Noesis-SOTA\\mnt\\z\\sota-data": "directory",
            },
            legacy=True,
        ),
        # (b) Nothing is persisted and the session carries a stale root.
        _gate7_scenario(
            process=_GATE7_STALE_ROOT,
            fs={_GATE7_ROOT: "directory", _GATE7_STALE_ROOT: "directory"},
            legacy=True,
        ),
    ],
    ids=[
        "data_root_dir_missing",
        "data_root_variable_unset",
        "persisted_elsewhere",
        "mounted_wsl_share_persisted",
        "stale_session_value_only",
    ],
)
def test_ps1_gate7_negative_controls(scenario: dict[str, Any]) -> None:
    (out,) = _gate7(scenario)
    assert out["gate"]["ok"] is False, out
    assert [failure.split(":", 1)[0] for failure in out["failures"]] == ["disk_z_env"]


def _gate7_scope_matrix() -> list[tuple[str | None, str | None, str | None]]:
    persisted = (None, "   ", _GATE7_ROOT, _GATE7_STALE_ROOT)
    session = (None, _GATE7_ROOT, _GATE7_STALE_ROOT)
    return [(u, m, p) for u in persisted for m in persisted for p in session]


def _gate7_run_scope_matrix() -> list[tuple[tuple[str | None, ...], dict[str, Any]]]:
    combos = _gate7_scope_matrix()
    fs = {_GATE7_ROOT: "directory", _GATE7_STALE_ROOT: "directory"}
    scenarios = [_gate7_scenario(user=u, machine=m, process=p, fs=fs) for u, m, p in combos]
    for scenario in scenarios:  # keep the retired half of main's gate satisfied in every combo
        scenario["fs"].update(_LEGACY_DIRS)
        for values in scenario["scopes"].values():
            values.update(_LEGACY_VARS)
    return list(zip(combos, _gate7(*scenarios), strict=True))


def test_ps1_gate7_is_never_green_when_a_session_value_redirects_the_manifest_root() -> None:
    """(b) A control over all 48 scope combinations: green implies the run's own data root.

    The manifest is written under $DataRoot, which falls back to the session value when nothing
    is persisted. That fallback may redirect the manifest, but never together with a green gate.
    """
    redirected = 0
    for combo, out in _gate7_run_scope_matrix():
        user, machine, process = combo
        persisted_blank = all(value is None or not value.strip() for value in (user, machine))
        if persisted_blank and process == _GATE7_STALE_ROOT:
            redirected += 1
            assert out["data_root"] == _GATE7_STALE_ROOT, (combo, out)
            assert out["gate"]["ok"] is False, (combo, out)
        if out["gate"]["ok"]:
            assert out["data_root"] == _GATE7_ROOT, (combo, out)
    assert redirected == 4


def test_ps1_gate7_is_green_exactly_when_a_persisted_scope_holds_the_root() -> None:
    """(a) over all 48 scope combinations: the session value never decides the gate."""
    for combo, out in _gate7_run_scope_matrix():
        user, machine, _process = combo
        persisted = next((v.strip() for v in (user, machine) if v is not None and v.strip()), "")
        assert out["gate"]["ok"] is (persisted == _GATE7_ROOT), (combo, out)
        assert out["gate"]["variables"][_GATE7_VAR]["persisted"] == persisted, (combo, out)


def test_ps1_gate7_green_states_its_scope_and_nothing_more() -> None:
    (out,) = _gate7(_gate7_scenario(user=_GATE7_ROOT, process=_GATE7_ROOT))
    assert out["gate"] == {
        "ok": True,
        "detail": "windows_data_dir_ok=True session_needs_restart_vars=none",
        "variables": {
            _GATE7_VAR: {
                "expected": _GATE7_ROOT,
                "persisted": _GATE7_ROOT,
                "process": _GATE7_ROOT,
                "real_directory": True,
                "redirect": False,
                "persisted_ok": True,
                "session_stale": False,
            }
        },
        "scope": "windows_directory_only",
        "not_certified": _GATE7_NOT_CERTIFIED,
    }


# Item 899 path identity: each compared value is the raw selected one, matched against
# Z:\sota-data with StringComparison.OrdinalIgnoreCase, so only letter case may differ.
# Expected results are literal, never values computed by the gate under test.
_GATE7_IDENTITY_VALUES = [
    _GATE7_ROOT,
    "z:\\SOTA-DATA",
    "Z:\\sota-data ",
    "Z:\\sota-date",
    "Z:\\sota-\N{SOFT HYPHEN}data",
    "Z:\\sota-\N{ZERO WIDTH SPACE}data",
]
_GATE7_IDENTITY_IDS = [
    "identical",
    "case_only",
    "trailing_ascii_space",
    "changed_character",
    "embedded_soft_hyphen",
    "embedded_zero_width_space",
]


# Each persisted input with a correct process value.
@pytest.mark.parametrize(
    ("persisted", "persisted_ok"),
    list(zip(_GATE7_IDENTITY_VALUES, [True, True, False, False, False, False], strict=True)),
    ids=_GATE7_IDENTITY_IDS,
)
def test_ps1_gate7_persisted_ok_compares_the_raw_value_ignoring_case_only(
    persisted: str, persisted_ok: bool
) -> None:
    (out,) = _gate7(_gate7_scenario(user=persisted, process=_GATE7_ROOT))
    report = out["gate"]["variables"][_GATE7_VAR]
    assert report["persisted"] == persisted, out
    assert report["persisted_ok"] is persisted_ok, out
    assert report["session_stale"] is False, out
    assert out["gate"]["ok"] is persisted_ok, out


# Each process input with correct persistence and a real directory: reported, never failed.
@pytest.mark.parametrize(
    ("process", "session_stale"),
    list(zip(_GATE7_IDENTITY_VALUES, [False, False, True, True, True, True], strict=True)),
    ids=_GATE7_IDENTITY_IDS,
)
def test_ps1_gate7_session_stale_compares_the_raw_value_and_cannot_veto(
    process: str, session_stale: bool
) -> None:
    (out,) = _gate7(_gate7_scenario(user=_GATE7_ROOT, process=process))
    report = out["gate"]["variables"][_GATE7_VAR]
    assert report["process"] == process, out
    assert report["session_stale"] is session_stale, out
    assert report["persisted_ok"] is True, out
    assert report["real_directory"] is True, out
    assert out["gate"]["ok"] is True, out
    assert out["failures"] == []
    assert out["probes"] == [_GATE7_ROOT]


# A blank User falls back to Machine, and the selected Machine value is compared raw.
def test_ps1_gate7_blank_user_keeps_the_padded_machine_value_raw() -> None:
    padded = "Z:\\sota-data "
    (out,) = _gate7(_gate7_scenario(user="   ", machine=padded, process=_GATE7_ROOT))
    report = out["gate"]["variables"][_GATE7_VAR]
    assert report["persisted"] == padded, out
    assert report["persisted_ok"] is False, out
    assert report["session_stale"] is False, out
    assert report["real_directory"] is True, out
    assert out["gate"]["ok"] is False, out


def test_ps1_names_no_retired_disk_z_checkout_or_workspaces_gate_path() -> None:
    text = PREFLIGHT_PS1.read_text(encoding="utf-8")
    assert "Z:\\noesis" not in text
    # The opt-in -CleanLegacyLocked switch is the one remaining Z:\workspaces reference.
    workspaces_lines = [ln for ln in text.splitlines() if "Z:\\workspaces" in ln]
    assert all("finish_post_restart_cleanup.ps1" in ln for ln in workspaces_lines), workspaces_lines


# What a green gate 7 does not certify, shown with the checks the repository already has and
# synthetic data. Gate 7 names Z:\sota-data; WSL sees that folder as /mnt/z/sota-data.
_GATE7_ROOT_IN_WSL = "/mnt/z/sota-data"
_SYNTHETIC_MOUNTINFO = (
    "22 1 8:16 / / rw,relatime - ext4 /dev/sdc rw\n45 22 0:39 / /mnt/z rw,noatime - 9p drvfs rw\n"
)


@pytest.mark.parametrize(
    ("kind", "accepted"),
    [("mounted_9p_root", False), ("symlink_into_the_mount", False), ("native_ext4_root", True)],
)
def test_operational_root_check_refuses_the_wsl_view_of_the_gate7_root(
    tmp_path: Path, kind: str, accepted: bool
) -> None:
    from tier0_sota.live.workflow_manifest import validate_operational_data_root_filesystem

    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(_SYNTHETIC_MOUNTINFO, encoding="utf-8")
    target = Path(_GATE7_ROOT_IN_WSL)
    if kind == "symlink_into_the_mount":
        target = tmp_path / "sota-data"
        target.symlink_to(_GATE7_ROOT_IN_WSL)
    elif kind == "native_ext4_root":
        target = tmp_path / "sota-data"
        target.mkdir()
    result = validate_operational_data_root_filesystem(target, mountinfo_path=mountinfo)
    assert result["ok"] is accepted, result
    assert result["fstype"] == ("ext4" if accepted else "9p")
    if not accepted:
        assert result["resolved_path"].startswith("/mnt/z")
        assert result["reason"] == "non_native_operational_filesystem:9p"


@pytest.mark.parametrize(
    ("kind", "status"),
    [
        ("two_flag_legacy_document", "legacy"),
        ("stale_document", "stale"),
        ("missing_receipt", "missing_witness"),
        ("mismatched_receipt", "digest_mismatch"),
        ("receipted_document", "valid"),
    ],
)
def test_performance_snapshot_check_needs_a_current_receipted_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, status: str
) -> None:
    import hashlib

    from tier0_sota.definitions import paper_farm_performance_snapshot
    from tier0_sota.live.performance import (
        PAPER_FARM_PERFORMANCE_SCHEMA_VERSION,
        compute_paper_farm_performance_payload_sha256,
    )

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("TIER0_PAPER_PERF_EXPECTED_SHA256", raising=False)
    monkeypatch.delenv("TIER0_PAPER_PERF_MAX_AGE_SECONDS", raising=False)
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    path = manifests / "paper_farm_live_performance_manifest.json"
    # The two flags are all that gate 12 of the Windows preflight reads from this file.
    document: dict[str, Any] = {"paper_only": True, "live_execution_enabled": False}
    if kind != "two_flag_legacy_document":
        age = timedelta(days=30) if kind == "stale_document" else timedelta(seconds=5)
        document.update(
            schema_version=PAPER_FARM_PERFORMANCE_SCHEMA_VERSION,
            generated_at_utc=(datetime.now(tz=UTC) - age).isoformat(),
            summary={"combined_equity_usd": 400000.0},
            per_lane={"ALPACA_PA1": {}},
        )
        document["payload_sha256"] = compute_paper_farm_performance_payload_sha256(document)
    path.write_text(json.dumps(document), encoding="utf-8")
    receipt = hashlib.sha256(path.read_bytes()).hexdigest()
    if kind == "mismatched_receipt":
        receipt = "0" * 64
    if kind != "missing_receipt":
        path.with_name(f"{path.name}.sha256").write_text(f"{receipt}  {path.name}\n", "utf-8")

    snapshot = paper_farm_performance_snapshot()
    assert isinstance(snapshot, dict)
    assert snapshot["status"] == status, snapshot
    assert snapshot["valid"] is (status == "valid")
    assert snapshot["present"] is (status == "valid")


# --- Item 479: preflight_resume.ps1 gate 13 (omniroute_local_router) and the unread count ----
# Gate 13 passes on a healthy router with at least one active connection. It reads that count
# with the checkout's Windows venv Python from OmniRoute's storage file. A count it cannot read
# (no Python, no storage file, a query that fails) is not a zero: the gate reports UNKNOWN,
# which is never a pass and blocks the preflight like a failure.
#
# The harness lifts the script's own code from its AST: Record-Gate, Resolve-PreflightVerdict,
# the gate 13 statements and the statements that settle the verdict. They run unmodified on a
# fixture host. The health request and Join-Path are doubles, so no request is made and each
# path the gate asks for is a fixture file under tmp_path. The count query itself is real: the
# interpreter running this test reads a fixture SQLite file. Where the interpreter has to
# misbehave, a small PowerShell script stands in for it. Start-Process and Start-Sleep throw, so
# the -Reconcile start path cannot run, and the script itself is never run.

_GATE13 = "omniroute_local_router"
_GATE13_PYTHON = ".venv\\Scripts\\python.exe"
_GATE13_STORAGE = ".omniroute\\storage.sqlite"
_GATE13_AUTOSTART = "Microsoft\\Windows\\Start Menu\\Programs\\Startup\\OmniRoute.vbs"
_GATE13_REPO_ROOT = "fixture-repo-root"
# The fixture host's variables. The harness sets them around the gate statements only.
_GATE13_HOST_ENV = {
    "USERPROFILE": "fixture-userprofile",
    "APPDATA": "fixture-appdata",
    "LOCALAPPDATA": "fixture-localappdata",
}
_GATE13_LANES = ["sim-backtest", "paper", "half-auto-tv", "live"]
_GATE13_HEALTH: dict[str, dict[str, Any] | None] = {
    "ok": {"status_code": 200, "body": '{"status":"ok"}'},
    "down": None,
    "degraded": {"status_code": 200, "body": '{"status":"degraded"}'},
    "http_503": {"status_code": 503, "body": '{"status":"ok"}'},
    "no_status_field": {"status_code": 200, "body": "{}"},
}
# Stand-ins for an interpreter that runs but does not answer with a count.
_GATE13_STAND_INS = {
    "noisy": "'Traceback: not a count'\nexit 0\n",
    "silent": "exit 0\n",
    "exits_3": "'4'\nexit 3\n",
    "throws": "throw 'fixture: this interpreter cannot be run'\n",
    "overflows": "'99999999999999999999'\nexit 0\n",
}
_GATE13_HARNESS = (
    r"""
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Get-FixtureHealth([string]$Uri) {
    $index = $global:Tier0TestRequests.Count
    $global:Tier0TestRequests.Add($Uri)
    $bodies = $global:Tier0TestScenario['bodies']
    if ($Uri -cne 'http://127.0.0.1:20128/api/health' -or $index -ge $bodies.Count) {
        throw 'fixture: unexpected health request'
    }
    if ($null -eq $bodies[$index]) { throw 'fixture: connection refused' }
    return $bodies[$index]
}
function Invoke-WebRequest {
    [CmdletBinding()]
    param([string]$Uri, [int]$TimeoutSec, [switch]$UseBasicParsing)
    $raw = Get-FixtureHealth $Uri
    return [pscustomobject]@{
        StatusCode = $global:Tier0TestScenario['status_code']
        Content = $raw
    }
}
function Invoke-RestMethod {
    [CmdletBinding()]
    param([string]$Uri, [int]$TimeoutSec, [switch]$UseBasicParsing)
    $raw = Get-FixtureHealth $Uri
    $raw | ConvertFrom-Json
}
function Join-Path {
    [CmdletBinding()]
    param(
        [Parameter(Position = 0)][AllowNull()][AllowEmptyString()][string]$Path,
        [Parameter(Position = 1)][string]$ChildPath
    )
    $global:Tier0TestJoins.Add("$Path|$ChildPath")
    $mapped = $global:Tier0TestScenario['paths'][$ChildPath]
    if ($null -eq $mapped) { throw "fixture: gate 13 asked for an unexpected path: $ChildPath" }
    return $mapped
}
function Start-Process { throw 'fixture: gate 13 must not start a process here' }
function Start-Sleep { throw 'fixture: gate 13 must not wait here' }
function Write-Host {
    param([Parameter(Position = 0)][object]$Object, [string]$ForegroundColor)
    $global:Tier0TestConsole.Add("$ForegroundColor $Object")
}
$doubles = @('Invoke-WebRequest', 'Join-Path', 'Start-Process', 'Start-Sleep', 'Write-Host')
$doubles += 'Invoke-RestMethod'
foreach ($name in $doubles) {
    if ((Get-Command $name).CommandType -ne 'Function') { throw "$name is not a double here" }
}

$tokens = $null
$errors = $null
$parser = [System.Management.Automation.Language.Parser]
$ast = $parser::ParseFile($env:TIER0_TEST_PS1, [ref]$tokens, [ref]$errors)
if ($errors.Count -gt 0) { throw ($errors | Out-String) }
$statements = @($ast.EndBlock.Statements)
function Find-Statement {
    param([string]$Prefix)
    for ($i = 0; $i -lt $statements.Count; $i++) {
        if ($statements[$i].Extent.Text.StartsWith($Prefix)) { return $i }
    }
    throw "statement not found: $Prefix"
}
function Get-Statements {
    param([string]$First, [string]$Last)
    $from = Find-Statement $First
    $to = Find-Statement $Last
    if ($to -lt $from) { throw "statements out of order: $First .. $Last" }
    $source = ($statements[$from..$to] | ForEach-Object { $_.Extent.Text }) -join "`n"
    return [scriptblock]::Create($source)
}
foreach ($name in @('Record-Gate', 'Resolve-PreflightVerdict', 'Write-InfoLine')) {
    . ([scriptblock]::Create($statements[(Find-Statement "function $name ")].Extent.Text))
}
# The base predates the helper. Load its definition when present.
foreach ($statement in $statements) {
    if ($statement.Extent.Text.StartsWith('function Test-OmniHealthReply ')) {
        . ([scriptblock]::Create($statement.Extent.Text))
    }
}
$candidateLanes = Get-Statements '$CandidateLanes = ' '$CandidateLanes = '
$gate13 = Get-Statements '$OmniUrl = ' 'Record-Gate -Name "omniroute_local_router"'
$settleVerdict = Get-Statements '$GatesPassed = ' '$ReadyLanes = '
$decision = Get-Statements 'if (-not $AllPassed)' 'exit 0'

function Invoke-Gate13Scenario {
    param($Scenario)
    $global:Tier0TestScenario = $Scenario
    $global:Tier0TestRequests = [System.Collections.Generic.List[string]]::new()
    $global:Tier0TestJoins = [System.Collections.Generic.List[string]]::new()
    $global:Tier0TestConsole = [System.Collections.Generic.List[string]]::new()
    $Json = $false
    $Reconcile = $Scenario['bodies'].Count -gt 1
    if ($Reconcile) {
        function omniroute { throw 'fixture: unexpected direct launch' }
        function Start-Process {
            param($FilePath, $ArgumentList, $WindowStyle)
            if ($FilePath -ne 'omniroute') { throw 'fixture: unexpected process' }
        }
        function Start-Sleep {
            param($Seconds)
            if ($Seconds -ne 1) { throw 'fixture: unexpected delay' }
        }
    }
    $RepoRoot = $Scenario['repo_root']
    $Gates = [ordered]@{}
    $Failures = [System.Collections.Generic.List[string]]::new()
    $ReconcileActions = [System.Collections.Generic.List[object]]::new()
    $hostEnv = $Scenario['env']
    $savedEnv = @{}
    foreach ($name in $hostEnv.Keys) {
        $savedEnv[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
    }
    . $candidateLanes
    try {
        foreach ($name in $hostEnv.Keys) {
            [Environment]::SetEnvironmentVariable($name, $hostEnv[$name], 'Process')
        }
        . $gate13
    } finally {
        foreach ($name in $savedEnv.Keys) {
            [Environment]::SetEnvironmentVariable($name, $savedEnv[$name], 'Process')
        }
    }
    . $settleVerdict
    $exitScript = $Scenario['exit_script']
    Set-Content -LiteralPath $exitScript -Value $decision.ToString()
    & $exitScript
    return [ordered]@{
        exit_code         = $LASTEXITCODE
        gate              = $Gates['omniroute_local_router']
        gates             = @($Gates.Keys)
        failures          = @($Failures)
        console           = @($global:Tier0TestConsole)
        requests          = @($global:Tier0TestRequests)
        joins             = @($global:Tier0TestJoins)
        reconcile_actions = $ReconcileActions.Count
        verdict           = $Verdict
        passed            = $AllPassed
        gates_passed      = $GatesPassed
        ready_lanes       = @($ReadyLanes)
    }
}
$scenarios = @($env:TIER0_TEST_SCENARIOS | ConvertFrom-Json -AsHashtable)
$results = @($scenarios | ForEach-Object { Invoke-Gate13Scenario $_ })
"""
    + f"'{_PS1_MARK}' + (ConvertTo-Json -InputObject $results -Depth 8 -Compress)\n"
)


def _gate13_storage(path: Path, active: int) -> None:
    """A fixture OmniRoute storage file: `active` active connections and one inactive one."""
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE provider_connections (id INTEGER PRIMARY KEY, is_active INTEGER)"
        )
        rows = [(1,)] * active + [(0,)]
        conn.executemany("INSERT INTO provider_connections (is_active) VALUES (?)", rows)
        conn.commit()
    finally:
        conn.close()


def _gate13_scenario(
    tmp_path: Path,
    *,
    health: str = "ok",
    python: str = "real",
    storage: int | str = 2,
) -> dict[str, Any]:
    """One fixture Windows host: the health answer, the venv Python and the storage file.

    `python` is "real" (the interpreter running this test), "missing", or a stand-in from
    _GATE13_STAND_INS. `storage` is a number of active connections, "missing", "not_sqlite"
    or "no_table".
    """
    host = tmp_path / f"host-{len(list(tmp_path.iterdir()))}"
    host.mkdir()
    python_path = host / "absent-venv" / "python.exe"
    if python == "real":
        python_path = Path(sys.executable)
    elif python != "missing":
        python_path = host / f"{python}.ps1"
        python_path.write_text(_GATE13_STAND_INS[python], encoding="utf-8")
    storage_path = host / "storage.sqlite"
    if isinstance(storage, int):
        _gate13_storage(storage_path, storage)
    elif storage == "not_sqlite":
        storage_path.write_bytes(b"this is not an SQLite file\n" * 8)
    elif storage == "no_table":
        storage_path.write_bytes(b"")  # an empty file is an SQLite database with no tables
    else:
        assert storage == "missing", storage
    answer = _GATE13_HEALTH[health]
    return {
        "bodies": [answer["body"] if answer else None],
        "status_code": answer["status_code"] if answer else None,
        "exit_script": str(host / "decision.ps1"),
        "env": _GATE13_HOST_ENV,
        "repo_root": _GATE13_REPO_ROOT,
        "paths": {
            _GATE13_PYTHON: str(python_path),
            _GATE13_STORAGE: str(storage_path),
            _GATE13_AUTOSTART: str(host / "OmniRoute.vbs"),
            r"mise\installs\node": str(host),
            r"mise\installs\node\global\node.exe": str(host / "absent-node.exe"),
        },
    }


def _gate13(*scenarios: dict[str, Any]) -> list[dict[str, Any]]:
    """Run the script's own gate 13 and verdict statements once per scenario, in one pwsh."""
    _, out = _pwsh_json(_GATE13_HARNESS, (), TIER0_TEST_SCENARIOS=json.dumps(scenarios))
    assert len(out) == len(scenarios), out
    for result in out:
        # The gate asked the loopback router once, started nothing, and looked for the Python
        # under the checkout and for the storage file under the user profile.
        assert result["requests"] == ["http://127.0.0.1:20128/api/health"], result
        assert result["reconcile_actions"] == 0, result
        assert sorted(result["joins"]) == sorted(
            [
                f"{_GATE13_HOST_ENV['USERPROFILE']}|{_GATE13_STORAGE}",
                f"{_GATE13_HOST_ENV['APPDATA']}|{_GATE13_AUTOSTART}",
                f"{_GATE13_REPO_ROOT}|{_GATE13_PYTHON}",
            ]
        ), result
        assert result["gates"] == [_GATE13], result
    return out


# Pass control: green on main and now. The pass condition is unchanged.
def test_ps1_gate13_passes_on_a_healthy_router_with_a_measured_positive_count(
    tmp_path: Path,
) -> None:
    counts = (1, 2)
    outs = _gate13(*(_gate13_scenario(tmp_path, storage=active) for active in counts))
    for active, out in zip(counts, outs, strict=True):
        gate = out["gate"]
        assert gate["ok"] is True, out
        assert "status" not in gate
        assert gate["healthy"] is True
        assert gate["active_oauth_connections"] == active
        assert f"health=True active_oauth_connections={active} " in gate["detail"]
        assert out["failures"] == []
        assert out["console"] == [f"Green [OK] {_GATE13}: {gate['detail']}"]
        assert (out["verdict"], out["passed"], out["gates_passed"]) == ("PASS", True, 1)
        assert out["ready_lanes"] == _GATE13_LANES


# Fail control: red on main and now. A measured zero is a failure, not an unknown.
def test_ps1_gate13_fails_on_a_measured_zero(tmp_path: Path) -> None:
    (out,) = _gate13(_gate13_scenario(tmp_path, storage=0))
    gate = out["gate"]
    assert gate["ok"] is False, out
    assert "status" not in gate
    assert gate["healthy"] is True
    assert gate["active_oauth_connections"] == 0
    assert "health=True active_oauth_connections=0 " in gate["detail"]
    assert out["failures"] == [f"{_GATE13}: {gate['detail']}"]
    assert out["console"] == [f"Red [FAIL] {_GATE13}: {gate['detail']}"]
    assert (out["verdict"], out["passed"], out["gates_passed"]) == ("FAIL", False, 0)
    assert out["ready_lanes"] == []


# The defect this change is for: main reports each of these as a count of zero.
@pytest.mark.parametrize(
    ("python", "storage", "reason"),
    [
        ("missing", 2, "venv_python_missing"),
        ("real", "missing", "storage_missing"),
        ("missing", "missing", "venv_python_missing+storage_missing"),
        ("real", "not_sqlite", "count_exit_1"),
        ("real", "no_table", "count_exit_1"),
        ("exits_3", 2, "count_exit_3"),
        ("noisy", 2, "count_unparsable"),
        ("silent", 2, "count_unparsable"),
        ("throws", 2, "count_exception: fixture: this interpreter cannot be run"),
        ("overflows", 2, "count_exception: "),
    ],
    ids=[
        "python_missing",
        "storage_missing",
        "python_and_storage_missing",
        "storage_is_not_sqlite",
        "storage_has_no_connection_table",
        "query_exits_non_zero",
        "query_output_is_not_a_count",
        "query_prints_nothing",
        "interpreter_cannot_be_run",
        "count_does_not_fit_an_integer",
    ],
)
def test_ps1_gate13_reports_a_blocking_unknown_when_the_count_is_not_measured(
    tmp_path: Path, python: str, storage: int | str, reason: str
) -> None:
    scenario = _gate13_scenario(tmp_path, python=python, storage=storage)
    (out,) = _gate13(scenario)
    gate = out["gate"]
    # UNKNOWN is never a pass, and it does not claim a count.
    assert gate["ok"] is False, out
    assert gate["status"] == "UNKNOWN"
    assert gate["healthy"] is True
    assert gate["active_oauth_connections"] is None
    assert gate["count_unknown_reason"].startswith(reason), gate
    assert (
        f"health=True active_oauth_connections=unknown({gate['count_unknown_reason']}) "
        in gate["detail"]
    )
    # It blocks like a failure: it is on the failures list and the verdict is FAIL.
    assert out["failures"] == [f"{_GATE13}: UNKNOWN {gate['detail']}"]
    assert out["console"] == [f"Red [UNKNOWN] {_GATE13}: {gate['detail']}"]
    assert (out["verdict"], out["passed"], out["gates_passed"]) == ("FAIL", False, 0)
    assert out["ready_lanes"] == []
    if storage == "missing":
        # Opening a missing SQLite file would create it, so the query must not have run.
        assert not Path(scenario["paths"][_GATE13_STORAGE]).exists()


# Health that is not ok is a failure whatever the count, as on main. With the count measured
# these are red on main too; with it unread, main reported a zero and now names the reason.
@pytest.mark.parametrize(
    ("python", "count_text"),
    [("real", "2"), ("missing", "unknown(venv_python_missing)")],
    ids=["count_measured", "count_not_measured"],
)
def test_ps1_gate13_fails_when_health_is_not_ok(
    tmp_path: Path, python: str, count_text: str
) -> None:
    answers = [name for name in _GATE13_HEALTH if name != "ok"]
    outs = _gate13(*(_gate13_scenario(tmp_path, health=h, python=python) for h in answers))
    for health, out in zip(answers, outs, strict=True):
        gate = out["gate"]
        assert gate["ok"] is False, (health, out)
        assert "status" not in gate, (health, out)
        assert gate["healthy"] is False, (health, out)
        assert f"health=False active_oauth_connections={count_text} " in gate["detail"], health
        assert out["failures"] == [f"{_GATE13}: {gate['detail']}"], (health, out)
        assert out["console"] == [f"Red [FAIL] {_GATE13}: {gate['detail']}"], (health, out)
        assert (out["verdict"], out["passed"], out["gates_passed"]) == ("FAIL", False, 0)


def _gate13_reply(tmp_path: Path, raw: str, *, retry: bool) -> dict[str, Any]:
    scenario = _gate13_scenario(tmp_path, storage=2)
    if not retry:
        scenario["bodies"] = [raw]
        (out,) = _gate13(scenario)
        return out

    # A degraded first response triggers the simulated start. Supply every possible retry.
    scenario["bodies"] = ['{"status":"degraded"}'] + [raw] * 10
    _, (out,) = _pwsh_json(_GATE13_HARNESS, (), TIER0_TEST_SCENARIOS=json.dumps([scenario]))
    assert out["reconcile_actions"] == 1, out
    assert out["gates"] == [_GATE13], out
    return out


@pytest.mark.parametrize("retry", [False, True], ids=["normal", "retry"])
@pytest.mark.parametrize(
    "raw",
    [
        pytest.param('{"status":"degraded"}', id="unhealthy"),
        pytest.param('{"status":true}', id="shape1"),
        pytest.param('{"status":["ok"]}', id="shape2"),
        pytest.param('{"status":["degraded","ok"]}', id="shape3"),
        pytest.param('{"status":["ok","degraded"]}', id="shape4"),
        pytest.param('[{"status":"ok"}]', id="shape5"),
        pytest.param('[{"status":"degraded"},{"status":"ok"}]', id="shape6"),
        pytest.param('[{"status":"ok"},{"status":"degraded"}]', id="shape7"),
        pytest.param('{"status":', id="invalid-json"),
    ],
)
def test_ps1_gate13_rejects_unhealthy_reply(tmp_path: Path, raw: str, retry: bool) -> None:
    out = _gate13_reply(tmp_path, raw, retry=retry)
    gate = out["gate"]
    assert gate["ok"] is False, out
    assert "status" not in gate
    assert gate["healthy"] is False
    assert gate["active_oauth_connections"] == 2
    assert gate["detail"] == "health=False active_oauth_connections=2 autostart_vbs=False"
    assert out["failures"] == [f"{_GATE13}: {gate['detail']}"]
    assert out["console"][-1] == f"Red [FAIL] {_GATE13}: {gate['detail']}"
    assert (out["verdict"], out["passed"], out["gates_passed"]) == ("FAIL", False, 0)
    assert out["exit_code"] == 1
    assert out["ready_lanes"] == []
    assert out["requests"] == ["http://127.0.0.1:20128/api/health"] * (11 if retry else 1)


@pytest.mark.parametrize(
    ("raw", "retry"),
    [
        pytest.param('{"status":"ok","version":"fixture"}', False, id="extra-property"),
        pytest.param('{"status":"OK"}', False, id="case-variant"),
        pytest.param('{"status":"ok"}', True, id="healthy-retry"),
    ],
)
def test_ps1_gate13_accepts_healthy_object(tmp_path: Path, raw: str, retry: bool) -> None:
    out = _gate13_reply(tmp_path, raw, retry=retry)
    assert out["gate"]["ok"] is True, out
    assert out["gate"]["detail"] == "health=True active_oauth_connections=2 autostart_vbs=False"
    assert (out["verdict"], out["passed"], out["gates_passed"]) == ("PASS", True, 1)
    assert out["exit_code"] == 0
    assert out["requests"] == ["http://127.0.0.1:20128/api/health"] * (2 if retry else 1)


def test_ps1_gate13_entries_state_the_count_or_why_it_is_unknown(tmp_path: Path) -> None:
    measured, unknown = _gate13(
        _gate13_scenario(tmp_path, storage=3),
        _gate13_scenario(tmp_path, python="missing"),
    )
    shared = {"url": "http://127.0.0.1:20128/api/health", "healthy": True}
    assert measured["gate"] == {
        "ok": True,
        "detail": "health=True active_oauth_connections=3 autostart_vbs=False",
        **shared,
        "active_oauth_connections": 3,
        "count_unknown_reason": "",
        "autostart_vbs_present": False,
    }
    assert unknown["gate"] == {
        "ok": False,
        "detail": (
            "health=True active_oauth_connections=unknown(venv_python_missing) autostart_vbs=False"
        ),
        **shared,
        "active_oauth_connections": None,
        "count_unknown_reason": "venv_python_missing",
        "autostart_vbs_present": False,
        "status": "UNKNOWN",
    }


def test_ps1_record_gate_unknown_is_never_ok_and_other_gates_keep_their_shape() -> None:
    _, out = _run_pwsh(
        "Record-Gate -Name 'unknown_even_if_passed' -Passed $true -Unknown -Detail 'd1'; "
        "Record-Gate -Name 'unknown' -Passed $false -Unknown -Detail 'd2' "
        "-Meta @{ status = 'OK' }; "
        "Record-Gate -Name 'pass' -Passed $true -Detail 'd3'; "
        "Record-Gate -Name 'fail' -Passed $false -Detail 'd4'; "
        "$v = Resolve-PreflightVerdict -FailureCount $Failures.Count -GatesTotal $Gates.Count "
        "-CandidateLanes $CandidateLanes; "
        "[ordered]@{ gates = $Gates; failures = @($Failures); verdict = $v.Verdict }"
    )
    assert out["gates"] == {
        "unknown_even_if_passed": {"ok": False, "detail": "d1", "status": "UNKNOWN"},
        "unknown": {"ok": False, "detail": "d2", "status": "UNKNOWN"},
        "pass": {"ok": True, "detail": "d3"},
        "fail": {"ok": False, "detail": "d4"},
    }
    assert out["failures"] == [
        "unknown_even_if_passed: UNKNOWN d1",
        "unknown: UNKNOWN d2",
        "fail: d4",
    ]
    assert out["verdict"] == "FAIL"


def test_ps1_exits_non_zero_whenever_the_verdict_is_not_a_pass() -> None:
    pwsh = shutil.which("pwsh")
    assert pwsh is not None
    text = PREFLIGHT_PS1.read_text(encoding="utf-8").replace("\r\n", "\n")
    settle = text[text.index("$GatesPassed = ") : text.index("$ManifestObj = ")]
    decision = text[text.index("if (-not $AllPassed)") :]
    # A verified closure is neutral. Any failed gate must still override it.
    for closed, passed, other_failure, verdict in (
        (True, True, False, "CLOSED"),
        (True, False, False, "FAIL"),
        (True, True, True, "FAIL"),
        (False, True, False, "PASS"),
    ):
        script = (
            "$ErrorActionPreference='Stop'; . $env:TIER0_TEST_PS1; $Json=$true; "
            f"Record-Gate -Name paper_farm_preflight -Passed ${passed} -Closed:${closed}; "
            f"Record-Gate -Name other -Passed ${not other_failure}; "
            + settle
            + "@{verdict=$Verdict; passed=$AllPassed; lanes=$ReadyLanes; "
            "paper=$Gates.paper_farm_preflight.ok} | ConvertTo-Json -Compress\n" + decision
        )
        proc = subprocess.run(
            [pwsh, "-NoProfile", "-NonInteractive", "-Command", script],
            env={**os.environ, "TIER0_TEST_PS1": str(PREFLIGHT_PS1)},
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == int(verdict == "FAIL"), proc.stderr
        doc = json.loads(proc.stdout)
        assert doc["verdict"] == verdict
        assert doc["passed"] is (verdict == "PASS")
        assert bool(doc["lanes"]) == (verdict == "PASS")
        assert doc["paper"] is (None if closed and passed else passed)


# Advisory timer state transitions, with no external transport.
@pytest.fixture
def daemon_cycle(monkeypatch, capsys, tmp_path, paper_creds):
    import scripts.run_wsl_24x5_daemon as daemon

    class ClockType(type):
        def __instancecheck__(cls, obj):
            # Polars returns native datetimes even when the daemon clock is frozen.
            return isinstance(obj, datetime)

    def invoke(now: datetime, client: _FakeBarsClient, *args: str, advance_at: int | None = None):
        class Clock(datetime, metaclass=ClockType):
            reads = 0

            @classmethod
            def now(cls, tz=None):
                cls.reads += 1
                elapsed = 1 if advance_at is not None and cls.reads >= advance_at else 0
                return cls.fromtimestamp(now.timestamp() + elapsed, tz)

        monkeypatch.setattr(daemon, "datetime", Clock)
        monkeypatch.setattr(daemon, "_default_bars_client", client.factory)
        rc = main(
            [
                "--once",
                "--bars-source",
                "alpaca_sip",
                "--manifest-dir",
                str(tmp_path / "out"),
                *args,
            ]
        )
        captured = capsys.readouterr()
        if rc:
            assert not captured.out
            return rc, json.loads(captured.err.strip().splitlines()[-1])
        assert not captured.err
        lines = captured.out.splitlines()
        if client.requests:
            assert Clock.reads == 3  # Session, selected cross-section, final freshness.
            assert lines[:-1] == [f"Wrote {tmp_path / 'out' / MANIFEST_FILENAME}"]
        else:
            assert len(lines) == 1 and Clock.reads == 1
        return rc, json.loads(lines[-1])

    return invoke


def _outside_bars(now: datetime) -> _FakeBarsClient:
    """Move just the current segment. All cases share Monday's 21:00Z XNYS close."""
    client = _FakeBarsClient()
    for rows in client.payload.values():
        for offset, row in enumerate(reversed(rows[-21:])):
            row["t"] = _iso_z(now - timedelta(minutes=offset))
    return client


@pytest.mark.parametrize("cut", [True, False])
def test_timer_cut_page(daemon_cycle, monkeypatch, cut):
    """The SDK follows a token even on a short page, then returns only a mapping."""
    now = NOW_UTC.replace(hour=6)  # 01:30 ET
    client = _outside_bars(now)
    symbols = sorted(SYMBOLS)
    tokens = []

    def page(*, path, data):
        assert path == "/stocks/bars" and data["limit"] == 10_000
        tokens.append(data["page_token"])
        first = len(tokens) == 1
        subset = symbols[:4] if first else symbols[4:]
        return {
            "bars": {sym: client.payload[sym] for sym in subset},
            "next_page_token": "more" if first and not cut else None,
        }

    sdk = StockHistoricalDataClient("fixture", "fixture", raw_data=True)
    monkeypatch.setattr(sdk, "get", page)

    def request(params):
        client.requests.append(params)
        return sdk.get_stock_bars(params)

    monkeypatch.setattr(client, "get_stock_bars", request)
    rc, record = daemon_cycle(now, client)
    assert len(client.requests) == 1
    assert tokens == ([None] if cut else [None, "more"])
    if cut:
        assert rc == 2 and record["state"] == "DATA_ERROR"
        assert record["stage"] == "fetch" and "Only 4 symbols" in record["error"]
        assert record["gate"] == "unknown"
    else:
        assert rc == 0 and record["state"] == "OPEN_PUBLISHED"


@pytest.mark.parametrize("minutes", [31, 30])
def test_timer_previous_close_lookback(daemon_cycle, monkeypatch, minutes):
    now = NOW_UTC.replace(hour=12)  # 07:30 ET
    client = _outside_bars(now)
    for sym in SYMBOLS[:2]:
        rows = client.payload[sym]
        # The only pre-close print for these symbols straddles the request boundary.
        rows[:10] = [{**rows[0], "t": _iso_z(PREV_CLOSE_UTC - timedelta(minutes=minutes))}]

    def request(params):
        client.requests.append(params)
        start = params.start.replace(tzinfo=UTC)
        assert start == PREV_CLOSE_UTC - timedelta(minutes=30)
        return {
            sym: [row for row in rows if datetime.fromisoformat(row["t"]) >= start]
            for sym, rows in client.payload.items()
        }

    monkeypatch.setattr(client, "get_stock_bars", request)
    rc, record = daemon_cycle(now, client)
    assert len(client.requests) == 1
    if minutes == 31:
        assert rc == 2 and record["state"] == "DATA_ERROR"
        assert record["stage"] == "fetch" and "Only 4 symbols" in record["error"]
        assert record["gate"] == "unknown"
    else:
        assert rc == 0 and record["state"] == "OPEN_PUBLISHED"


@pytest.mark.parametrize("members", [4, 5])
def test_timer_latest_eligible_bars(daemon_cycle, members):
    now = PREV_CLOSE_UTC + timedelta(minutes=90)  # 17:30 ET
    client = _outside_bars(now)
    for sym in SYMBOLS[members:]:
        client.payload[sym].pop()
    rc, record = daemon_cycle(now, client)
    assert len(client.requests) == 1
    if members == 4:
        assert rc == 2 and record["state"] == "COHORT_INCOMPLETE"
        assert record["reason"] == "newest_minute_cohort_incomplete"
        assert record["gate"] == "eligible_bars_missing"
    else:
        assert rc == 0 and record["state"] == "OPEN_PUBLISHED"


@pytest.mark.parametrize("thin_history", [True, False])
def test_timer_missing_rank_history(daemon_cycle, thin_history):
    now = NOW_UTC.replace(hour=12)
    client = _outside_bars(now)
    if thin_history:
        # All six trade at now. Each symbol's third prior row has only three peers
        # including itself, so none has a populated rank jump at now.
        for index, sym in enumerate(SYMBOLS):
            client.payload[sym].pop(-4 if index < 3 else -5)
    rc, record = daemon_cycle(now, client)
    assert len(client.requests) == 1
    if thin_history:
        assert rc == 2 and record["state"] == "COHORT_INCOMPLETE"
        assert record["gate"] == "eligible_bars_missing"
    else:
        assert rc == 0 and record["state"] == "OPEN_PUBLISHED"


@pytest.mark.parametrize("staggered", [True, False])
def test_timer_stale_selection_precedes_incomplete(daemon_cycle, staggered):
    now = PREV_CLOSE_UTC + timedelta(minutes=90)
    client = _outside_bars(now)
    if staggered:
        # Each symbol is fresh but the last common minute is six minutes old.
        for index, sym in enumerate(SYMBOLS):
            rows = client.payload[sym]
            rows[-6:] = rows[-6 + index % 2 :: 2]
    rc, record = daemon_cycle(now, client)
    assert len(client.requests) == 1
    if staggered:
        assert rc == 2 and record["state"] == "STALE_OPEN"
        assert record["gate"] == "selected_cohort_stale" and record["bar_age_sec"] == 360
    else:
        assert rc == 0 and record["state"] == "OPEN_PUBLISHED"


@pytest.mark.parametrize(
    ("gate", "stage", "advance_at"),
    [
        ("newest_bar_stale", "fetch", None),
        ("fifth_symbol_stale", "fetch", None),
        ("selected_cohort_stale", "run_once", 2),
        ("publication_stale", "run_once", 3),
    ],
)
@pytest.mark.parametrize("stale", [True, False])
def test_timer_outside_freshness(daemon_cycle, gate, stage, advance_at, stale):
    now = NOW_UTC.replace(hour=6)  # 01:30 ET
    client = _outside_bars(now)
    tick = now + timedelta(seconds=301 if stale and advance_at is None else 300)
    if gate == "fifth_symbol_stale":
        # Leave four or five at age 241s. The rest are at 301s.
        tick = now + timedelta(seconds=241)
        for sym in SYMBOLS[4 if stale else 5 :]:
            client.payload[sym].pop()
    rc, record = daemon_cycle(tick, client, advance_at=advance_at if stale else None)
    assert len(client.requests) == 1
    if stale:
        assert rc == 2 and record["state"] == "STALE_OPEN"
        assert record["stage"] == stage and record["reason"] == "bar_age_exceeded"
        assert record["bar_age_sec"] == 301 and record["gate"] == gate
    else:
        assert rc == 0 and record["state"] == "OPEN_PUBLISHED"


@pytest.mark.parametrize("invocation_id", [None, "0123456789abcdef0123456789abcdef"])
def test_timer_published_exact_fields(daemon_cycle, monkeypatch, tmp_path, invocation_id):
    if invocation_id is None:
        monkeypatch.delenv("INVOCATION_ID", raising=False)
    else:
        monkeypatch.setenv("INVOCATION_ID", invocation_id)
    client = _FakeBarsClient()
    rc, record = daemon_cycle(NOW_UTC, client)
    assert rc == 0 and len(client.requests) == 1
    assert (tmp_path / "out" / MANIFEST_FILENAME).is_file()
    checks = {
        "closure_open",
        "newest_bar_fresh",
        "fifth_newest_symbol_fresh",
        "retained_cohort_sufficient",
        "cross_section_at_newest_minute",
        "run_once_fresh",
        "manifest_published",
    }
    fields = {
        "event": "wsl_24x5_daemon_published",
        "state": "OPEN_PUBLISHED",
        "bars_source": "alpaca_sip",
        "feed_class": "SIP",
        "invocation_id": invocation_id,
        "generated_at_utc": NOW_UTC.isoformat(),
        "order_eligible": False,
    }
    assert record.keys() == checks | fields.keys()
    assert all(record[key] is True for key in checks)
    assert record["order_eligible"] is False
    assert fields.items() <= record.items()


def test_timer_thin_newest_minute(daemon_cycle, tmp_path):
    slot = tmp_path / "out" / MANIFEST_FILENAME
    slot.parent.mkdir()
    slot.touch()
    client = _FakeBarsClient()
    for symbol in SYMBOLS[1:]:
        client.payload[symbol].pop()
    rc, record = daemon_cycle(NOW_UTC, client)
    assert rc == 2 and len(client.requests) == 1
    assert record["stage"] == "run_once"
    assert record["state"] == "COHORT_INCOMPLETE"
    assert record["reason"] == "newest_minute_cohort_incomplete"
    assert record["manifest_published"] is False and not slot.exists()


@pytest.mark.parametrize(
    ("case", "state", "reason"),
    [
        ("malformed", "DATA_ERROR", "invalid_bars"),
        ("stale", "STALE_OPEN", "bar_age_exceeded"),
        ("closed", "CLOSED", "weekend"),
    ],
)
def test_timer_after_publication(daemon_cycle, tmp_path, case, state, reason):
    slot = tmp_path / "out" / MANIFEST_FILENAME
    rc, published = daemon_cycle(NOW_UTC, _FakeBarsClient())
    assert rc == 0 and published["state"] == "OPEN_PUBLISHED" and slot.is_file()
    client = _FakeBarsClient()
    now = NOW_UTC + timedelta(minutes=1)
    if case == "malformed":
        client.payload[SYMBOLS[0]][-1]["c"] = None
    elif case == "stale":
        now = NOW_UTC + timedelta(seconds=301)
    else:
        now = datetime(2026, 12, 12, 16, 30, tzinfo=UTC)
    rc, record = daemon_cycle(now, client)
    assert rc == (0 if case == "closed" else 2)
    assert len(client.requests) == (0 if case == "closed" else 1)
    assert record["state"] == state and record["reason"] == reason
    assert record["manifest_published"] is False and not slot.exists()
    if case == "closed":
        assert record == {
            "event": "wsl_24x5_daemon_closed",
            "state": "CLOSED",
            "reason": "weekend",
            "generated_at_utc": now.isoformat(),
            "manifest_published": False,
            "order_eligible": False,
        }


@pytest.mark.parametrize(
    ("when", "reason"),
    [
        ("2026-12-11T20:03:00-05:00", "weekend"),
        ("2026-12-12T15:00:00-05:00", "weekend"),
        ("2026-12-25T11:00:00-05:00", "holiday"),
        ("2021-12-25T11:00:00-05:00", "weekend"),
        ("2026-11-27T17:01:00-05:00", "early_close"),
        ("2026-12-10T20:15:00-05:00", "sip_nightly_pause"),
    ],
)
def test_timer_closed(daemon_cycle, when, reason, tmp_path):
    client = _FakeBarsClient(exc=TimeoutError())
    rc, record = daemon_cycle(datetime.fromisoformat(when).astimezone(UTC), client)
    assert rc == 0 and record["state"] == "CLOSED" and record["reason"] == reason
    assert not client.requests and not record["manifest_published"]
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "when",
    [
        "2026-12-10T04:01:00-05:00",
        "2026-12-10T09:30:00-05:00",
        "2026-12-10T19:59:00-05:00",
        "2026-12-10T21:00:00-05:00",
        "2026-12-11T03:59:00-05:00",
        "2026-11-27T16:59:00-05:00",
        "2026-12-13T21:00:00-05:00",
    ],
)
def test_timer_eligible_feed_timeout(daemon_cycle, when):
    client = _FakeBarsClient(exc=TimeoutError("private transport error"))
    rc, record = daemon_cycle(datetime.fromisoformat(when).astimezone(UTC), client)
    assert rc == 2 and record["state"] == "DEPENDENCY_TIMEOUT"
    assert record["reason"] == "bars_timeout" and len(client.requests) == 1
    assert "private transport error" not in str(record)


@pytest.mark.parametrize("fault", ["expired", "failure"])
def test_timer_unknown_calendar(daemon_cycle, monkeypatch, fault):
    import scripts.run_wsl_24x5_daemon as daemon

    def broken(_day):
        if fault == "failure":
            raise ValueError("no calendar")
        return {"consistent": False, "reason": "exchange_calendars_out_of_range"}

    monkeypatch.setattr(daemon.eng, "session_calendar_consistency", broken)
    client = _FakeBarsClient(exc=TimeoutError())
    rc, record = daemon_cycle(datetime(2026, 12, 12, 19, 19, tzinfo=UTC), client)
    assert rc == 2 and record["state"] == "UNKNOWN" and record["reason"].startswith("calendar_")
    assert not client.requests


def test_timer_entitlement_unknown(daemon_cycle):
    error = SimpleNamespace(response=SimpleNamespace(status_code=403), request=None)
    client = _FakeBarsClient(exc=APIError('{"message":"fixture"}', error))
    rc, record = daemon_cycle(NOW_UTC, client)
    assert rc == 2 and record["state"] == "ENTITLEMENT_UNKNOWN"
    assert record["reason"] == "sip_access_denied" and not record["manifest_published"]


def test_timer_missing_injection(daemon_cycle, monkeypatch):
    for name in _CRED_ENV:
        monkeypatch.delenv(name, raising=False)
    rc, record = daemon_cycle(NOW_UTC, _FakeBarsClient())
    assert rc == 2 and record["state"] == "SECRET_INJECTOR_FAILURE"
    assert record["reason"] == "missing_credentials"


def test_timer_corrupt_config(daemon_cycle):
    rc, record = daemon_cycle(NOW_UTC, _FakeBarsClient(), "--max-bar-age-sec", "bad")
    assert rc == 2 and record["state"] == "CONFIG_ERROR"
    assert record["reason"] == "invalid_arguments"


@pytest.mark.parametrize("age", [301, 601])
def test_timer_stale_open(daemon_cycle, age, tmp_path):
    client = _FakeBarsClient()
    rc, record = daemon_cycle(NOW_UTC + timedelta(seconds=age), client)
    assert rc == 2 and record["state"] == "STALE_OPEN"
    assert record["reason"] == "bar_age_exceeded" and record["bar_age_sec"] == age
    assert len(client.requests) == 1 and not record["manifest_published"]
    assert "sample_alerts" not in record and not (tmp_path / "out").exists()


@pytest.mark.parametrize("age", [299, 300])
def test_timer_fresh_limit(age, paper_creds):
    client = _FakeBarsClient()
    df, _ = _fetch(client, now_utc=NOW_UTC + timedelta(seconds=age))
    assert df.height and len(client.requests) == 1


def test_timer_no_older_cohort_carry(paper_creds):
    payload = _fake_bars_payload()["bars"]
    for sym in SYMBOLS[1:]:
        payload[sym] = payload[sym][:-6]
    with pytest.raises(AlpacaSipBarsError, match="stale"):
        _fetch(_FakeBarsClient(payload=payload))


def test_timer_clock_cache(daemon_cycle, monkeypatch, tmp_path):
    import scripts.run_wsl_24x5_daemon as daemon

    cal = daemon.get_xnys_calendar()
    calls = []
    original = cal.next_open

    def counted(minute):
        calls.append(minute)
        return original(minute)

    monkeypatch.setattr(cal, "next_open", counted)
    monkeypatch.setenv("CACHE_DIRECTORY", str(tmp_path / "cache"))
    client = _FakeBarsClient(exc=TimeoutError())
    for hour, minute in [(14, 28), (14, 29), (14, 30), (20, 59), (21, 0), (21, 1)]:
        rc, _ = daemon_cycle(NOW_UTC.replace(hour=hour, minute=minute), client)
        assert rc == 2
    assert len(calls) == 3 and len(client.requests) == 6


@pytest.mark.parametrize("minute", ["19:19", "21:26", "22:43"])
def test_timer_maintenance_timeout(minute, paper_creds):
    # During 19:00-22:44Z the stream and paper APIs may also be down. An
    # already attempted REST request still has to report its own timeout.
    from tier0_sota.live.scanner import Timeout as ObserverTimeout

    now = datetime.fromisoformat(f"2026-12-12T{minute}:00+00:00")
    client = _FakeBarsClient(exc=ObserverTimeout())
    with pytest.raises(AlpacaSipBarsError) as failure:
        _fetch(client, now_utc=now)
    assert getattr(failure.value, "state", None) == "DEPENDENCY_TIMEOUT"
    assert len(client.requests) == 1


@pytest.mark.parametrize(
    ("result", "expected"),
    [("exit-code", "SECRET_INJECTOR_FAILURE"), ("timeout", "DEPENDENCY_TIMEOUT")],
)
def test_timer_launcher_failure(result, expected, tmp_path):
    import shlex

    text = DAEMON_UNIT.read_text()
    assert "SuccessExitStatus" not in text
    command = next(
        line.split("=", 1)[1] for line in text.splitlines() if line.startswith("ExecStopPost=")
    )
    proc = subprocess.run(
        shlex.split(command.replace("$$", "$")),
        env={
            "RUNTIME_DIRECTORY": str(tmp_path),
            "SERVICE_RESULT": result,
            "EXIT_STATUS": "2",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert expected in proc.stdout and "reason=" in proc.stdout


def test_timer_sdk_blocked_during_request(daemon_cycle):
    import signal

    class BlockedClient(_FakeBarsClient):
        def get_stock_bars(self, request_params):
            signal.raise_signal(signal.SIGALRM)
            raise AssertionError("deadline did not interrupt transport")

    previous = signal.signal(signal.SIGALRM, signal.SIG_IGN)
    try:
        rc, record = daemon_cycle(NOW_UTC, BlockedClient())
        assert signal.getsignal(signal.SIGALRM) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGALRM, previous)
    assert rc == 2 and record["state"] == "DEPENDENCY_TIMEOUT"


def test_timer_no_stale_previous_manifest(daemon_cycle, tmp_path):
    bars, sip = _fetch(_FakeBarsClient())
    path = run_once(
        manifest_dir=tmp_path / "out",
        external_bars_df=bars,
        external_sip_bars=sip,
        bars_source="alpaca_sip",
        now_utc=NOW_UTC + timedelta(seconds=299),
    )
    assert path.name == MANIFEST_FILENAME and json.loads(path.read_text())["sample_alerts"]
    rc, _ = daemon_cycle(NOW_UTC + timedelta(seconds=301), _FakeBarsClient())
    assert rc == 2 and not path.exists()


def test_timer_valid_clock_cannot_override_failed_authority(daemon_cycle, tmp_path, monkeypatch):
    import scripts.run_wsl_24x5_daemon as daemon

    monkeypatch.setenv("CACHE_DIRECTORY", str(tmp_path / "cache"))
    client = _FakeBarsClient(exc=TimeoutError())
    daemon_cycle(NOW_UTC, client)
    monkeypatch.setattr(
        daemon.eng,
        "session_calendar_consistency",
        lambda _: {"consistent": False, "reason": "inconsistent"},
    )
    rc, report = daemon_cycle(NOW_UTC + timedelta(minutes=1), client)
    assert rc == 2 and report["state"] == "UNKNOWN" and len(client.requests) == 1
