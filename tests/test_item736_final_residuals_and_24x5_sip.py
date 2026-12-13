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
import subprocess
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")

    def _no_network(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("offline_synthetic must not perform HTTP")

    monkeypatch.setattr(StockHistoricalDataClient, "get_stock_bars", _no_network)
    path = run_once(manifest_dir=tmp_path, mode="prospective_paper", repo_root=REPO_ROOT)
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
    monkeypatch.setattr(daemon, "_sip_closure", lambda _: None)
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


# Advisory timer state transitions, with no external transport.
@pytest.fixture
def daemon_cycle(monkeypatch, capsys, tmp_path, paper_creds):
    import scripts.run_wsl_24x5_daemon as daemon

    def invoke(now: datetime, client: _FakeBarsClient, *args: str):
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls.fromtimestamp(now.timestamp(), tz)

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
        raw = captured.err if rc else captured.out
        return rc, json.loads(raw.strip().splitlines()[-1])

    return invoke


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
    from scripts.run_wsl_24x5_daemon import MANIFEST_FILENAME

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
