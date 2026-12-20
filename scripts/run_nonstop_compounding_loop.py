#!/usr/bin/env python3
"""Single-tick non-stop compounding orchestrator & 24/5 paper-only TV/engine heartbeat.

Scheduling is strictly external via native upstream `systemd` (`tier0-compounding-loop.timer`)
and upstream `Dagster` (`tier0_sota.definitions.nonstop_compounding_loop_job`) — zero ad-hoc
Python infinite sleep loops.

Fail-closed invariants enforced before every tick:
- Immutable `src/tier0_sota/risk.py` SHA-256 verification.
- Paper-only environment (`LIVE_EXECUTION_ENABLED != true`, zero `AK*` live keys).
- Passive kernel socket inspection (`/proc/net/tcp`, `/proc/net/tcp6`, fallback `ss -lntH`)
  confirming zero listening/established live broker ports (`4001`, `7496`, `8798`, `8796`)
  without initiating TCP handshakes.
- Atomic exclusive lockfile with stale-PID detection.
- Zero live orders, zero CDP `:9223`, zero custom HTTP servers.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.parse
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

SCHEMA_VERSION = "tier0.nonstop-compounding-loop.v1"
EXPECTED_RISK_KERNEL_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
PREWALL_CUTOFF_MAX_ISO = "2026-10-15"
FORBIDDEN_LIVE_PORTS: tuple[int, ...] = (4001, 7496, 8798, 8796)
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(
    os.environ.get("TIER0_DATA_ROOT", "").strip()
    or (r"Z:\sota-data" if os.name == "nt" else str(Path.home() / "sota-data"))
)
DEFAULT_MANIFEST_DIR = DEFAULT_DATA_ROOT / "manifests"
STATUS_FILENAME = "nonstop_compounding_loop_status.json"
LOCK_REL_PATH = Path("state") / "nonstop_compounding_loop.lock"
HISTORICAL_CALIBRATION_FILENAME = "historical_extreme_mover_calibration_manifest.json"
PREWALL_CALIBRATION_FILENAME = "prewall_early_mover_calibration_manifest.json"
TCA_PARITY_FILENAME = "tca_parity_reconciliation_manifest.json"
COMPOUNDING_FEEDBACK_FILENAME = "compounding_feedback_policy_manifest.json"
PERSYMBOL_MANIFEST_FILENAME = "persymbol_e2e_2020_2026_manifest.json"
WORKFLOW_1000RPM_FILENAME = "1000rpm_lossless_workflow_manifest.json"
ADR0040_REAL_E2E_FILENAME = "adr0040_real_order_placed_e2e_manifest.json"
ADR0040_SIM_E2E_FILENAME = "adr0040_sim_e2e_manifest.json"
ADR0040_SIM_LEDGER_FILENAME = "adr0040_sim_e2e_ledger.duckdb"
PERSYMBOL_MTF_PLAYBACK_FILENAME = "persymbol_mtf_volume_playback_quality_manifest.json"
OPTUNA_DB_REL_PATH = Path("tier0-sota-state") / "mlflow" / "optuna.db"
DEFAULT_MLFLOW_TRACKING_URI = "http://127.0.0.1:15000"
DEFAULT_INTERVAL_SECS = 7200
DEFAULT_CALIBRATION_TRIALS = 24
DEFAULT_SUBPROCESS_TIMEOUT_SECS = 1800
# The per-symbol playback manifest is an incremental build over the whole pre-wall lake: hours
# of work the first time, nothing once it is current. Each cycle gives it this much time; the
# builder saves its progress, exits PLAYBACK_PARTIAL_RETURNCODE and the next cycle continues.
# The rest of the subprocess timeout is its margin to finish the batch in flight.
DEFAULT_PLAYBACK_TIME_BUDGET_SECS = 1200
PLAYBACK_PARTIAL_RETURNCODE = 75
DEFAULT_HEARTBEAT_MAX_AGE_SECS = 600.0
STALE_CORRUPT_LOCK_AGE_SECS = 60.0
DEFAULT_PROC_NET_PATHS: tuple[Path, ...] = (Path("/proc/net/tcp"), Path("/proc/net/tcp6"))
LOCAL_SERVICE_ENDPOINTS: dict[str, str] = {
    "openbb_6900": "http://127.0.0.1:16900/widgets.json",
    "mlflow_5000": "http://127.0.0.1:15000/health",
    "prometheus_9090": "http://127.0.0.1:19090/-/healthy",
    "grafana_3001": "http://127.0.0.1:13001/api/health",
    "otel_13133": "http://127.0.0.1:13133/",
    "dagster_3000": "http://127.0.0.1:13000/server_info",
}


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _read_json_optional(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _as_dict(val: Any) -> dict[str, Any]:
    return dict(val) if isinstance(val, Mapping) else {}


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    try:
        tmp_path.write_text(encoded, encoding="utf-8", newline="\n")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def verify_risk_kernel_sha256(risk_path: Path | None = None) -> str:
    """Verify `src/tier0_sota/risk.py` matches the immutable SHA-256 digest."""
    target = risk_path or (REPO_ROOT / "src" / "tier0_sota" / "risk.py")
    if not target.is_file():
        raise RuntimeError(f"Immutable risk kernel missing: {target}")
    actual = hashlib.sha256(target.read_bytes()).hexdigest()
    if actual != EXPECTED_RISK_KERNEL_SHA256:
        raise RuntimeError(
            f"Immutable risk kernel SHA-256 mismatch: expected {EXPECTED_RISK_KERNEL_SHA256}, "
            f"got {actual}"
        )
    return actual


def verify_paper_only_env(env: Mapping[str, str] | None = None) -> None:
    """Fail closed if live execution flag, `AK*` live key, or non-paper URL is present."""
    source = os.environ if env is None else env
    live_flag = str(source.get("LIVE_EXECUTION_ENABLED", "false")).strip().lower()
    if live_flag in {"1", "true", "yes", "on"}:
        raise PermissionError(
            f"Refused compounding loop: LIVE_EXECUTION_ENABLED={live_flag!r} is prohibited."
        )
    for var_name, raw_val in source.items():
        upper_name = var_name.upper()
        val = str(raw_val).strip()
        if not val:
            continue
        if upper_name in {"ALPACA_LIVE_API_KEY", "ALPACA_LIVE_SECRET_KEY"}:
            raise PermissionError(f"Refused compounding loop: live secret env {var_name} is set.")
        if (
            ("ALPACA" in upper_name or "APCA" in upper_name)
            and "KEY" in upper_name
            and val.upper().startswith("AK")
        ):
            raise PermissionError(
                f"Refused compounding loop: live AK* Alpaca key detected in {var_name}."
            )
        if (
            upper_name in {"APCA_API_BASE_URL", "ALPACA_BASE_URL"}
            and "paper-api" not in val.lower()
        ):
            raise PermissionError(f"Refused compounding loop: non-paper Alpaca URL in {var_name}.")


def _parse_proc_net_tcp_active_ports(text: str, target_ports: set[int]) -> set[int]:
    """Passively parse `/proc/net/tcp*` for LISTEN (0A) or ESTABLISHED (01) target ports."""
    found: set[int] = set()
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 4:
            continue
        local_addr, rem_addr, state_hex = parts[1], parts[2], parts[3].upper()
        if state_hex not in {"0A", "01"}:
            continue
        if ":" in local_addr:
            try:
                local_port = int(local_addr.rsplit(":", 1)[1], 16)
                if local_port in target_ports:
                    found.add(local_port)
            except ValueError:
                pass
        if state_hex == "01" and ":" in rem_addr:
            try:
                rem_port = int(rem_addr.rsplit(":", 1)[1], 16)
                if rem_port in target_ports:
                    found.add(rem_port)
            except ValueError:
                pass
    return found


def _scan_ss_listening_ports(target_ports: set[int]) -> set[int]:
    """Passive fallback via `ss -lntH` if `/proc/net/tcp*` is unavailable."""
    found: set[int] = set()
    try:
        proc = subprocess.run(  # noqa: S603
            ["/usr/bin/ss", "-lntH"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except OSError:
        return found
    for line in (proc.stdout or "").splitlines():
        for match in re.finditer(r":(\d+)\b", line):
            port_val = int(match.group(1))
            if port_val in target_ports:
                found.add(port_val)
    return found


def verify_zero_live_broker_ports(
    ports: Sequence[int] = FORBIDDEN_LIVE_PORTS,
    *,
    proc_net_paths: Sequence[Path] | None = None,
) -> list[int]:
    """Passively verify zero live broker ports are listening or established (no TCP connect)."""
    target_ports = {int(p) for p in ports}
    paths = tuple(DEFAULT_PROC_NET_PATHS if proc_net_paths is None else proc_net_paths)
    found: set[int] = set()
    any_proc_read = False
    for proc_path in paths:
        if proc_path.is_file():
            try:
                found |= _parse_proc_net_tcp_active_ports(
                    proc_path.read_text(encoding="utf-8", errors="ignore"),
                    target_ports,
                )
                any_proc_read = True
            except OSError:
                continue
    if not any_proc_read and proc_net_paths is None:
        found |= _scan_ss_listening_ports(target_ports)
    open_ports = sorted(found)
    if open_ports:
        raise PermissionError(
            f"Refused compounding loop: forbidden live broker port(s) active: {open_ports}"
        )
    return open_ports


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class CompoundingLoopLock:
    """Atomic exclusive lockfile with stale-PID detection and safe release."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self._acquired = False

    def _try_create_exclusive(self) -> bool:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            fd = os.open(str(self.lock_path), flags, 0o600)
        except FileExistsError:
            return False
        payload = json.dumps(
            {
                "pid": os.getpid(),
                "acquired_at_utc": _utc_now().isoformat(),
                "host": socket.gethostname(),
            },
            sort_keys=True,
        )
        try:
            os.write(fd, (payload + "\n").encode("utf-8"))
        finally:
            os.close(fd)
        self._acquired = True
        return True

    def _is_stale_lock(self) -> tuple[bool, int | None]:
        data = _read_json_optional(self.lock_path)
        if data is not None and isinstance(data.get("pid"), int):
            existing_pid = int(data["pid"])
            return (not _pid_is_alive(existing_pid)), existing_pid
        try:
            age_secs = time.time() - self.lock_path.stat().st_mtime
            return age_secs >= STALE_CORRUPT_LOCK_AGE_SECS, None
        except OSError:
            return True, None

    def acquire(self) -> None:
        """Acquire exclusive lockfile or raise BlockingIOError if an active run holds it."""
        if self._try_create_exclusive():
            return
        stale, existing_pid = self._is_stale_lock()
        if not stale:
            raise BlockingIOError(
                f"Compounding loop lock already held by active PID {existing_pid}: {self.lock_path}"
            )
        self.lock_path.unlink(missing_ok=True)
        if not self._try_create_exclusive():
            raise BlockingIOError(f"Compounding loop lock contested concurrently: {self.lock_path}")

    def release(self) -> None:
        """Release lockfile only if still owned by this process PID."""
        if not self._acquired:
            return
        try:
            data = _read_json_optional(self.lock_path)
            if data is None or data.get("pid") == os.getpid():
                self.lock_path.unlink(missing_ok=True)
        finally:
            self._acquired = False

    def __enter__(self) -> CompoundingLoopLock:
        self.acquire()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


def _parse_iso_age_secs(ts_raw: Any, now: datetime) -> float | None:
    if not isinstance(ts_raw, str) or not ts_raw.strip():
        return None
    try:
        parsed = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return round(max(0.0, (now - parsed.astimezone(UTC)).total_seconds()), 2)


def _probe_local_http_service(url: str, timeout_secs: float = 1.5) -> dict[str, Any]:
    """Read-only localhost observability probe (never touches broker endpoints)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise ValueError(f"Refused non-loopback observability probe: {url}")
    if parsed.port in FORBIDDEN_LIVE_PORTS:
        raise PermissionError(f"Refused forbidden live port probe: {parsed.port}")
    conn = http.client.HTTPConnection(parsed.netloc, timeout=timeout_secs)
    try:
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        conn.request("GET", path)
        resp = conn.getresponse()
        resp.read(256)
        status_code = int(resp.status)
        return {"ok": 200 <= status_code < 400, "http_status": status_code, "url": url}
    except (http.client.HTTPException, TimeoutError, OSError) as exc:
        return {"ok": False, "http_status": None, "error": type(exc).__name__, "url": url}
    finally:
        conn.close()


def _resolve_optuna_mlflow_env(
    env: Mapping[str, str] | None = None,
    *,
    home_dir: Path | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Resolve Optuna SQLite & loopback MLflow URI for subprocesses without leaking $HOME paths."""
    source = os.environ if env is None else env
    extra: dict[str, str] = {}
    under_pytest = bool(source.get("PYTEST_CURRENT_TEST"))
    optuna_url = str(source.get("TIER0_OPTUNA_STORAGE") or "").strip()
    if not optuna_url and not under_pytest:
        state_root_raw = str(source.get("TIER0_STATE_ROOT") or "").strip()
        db_path = (
            Path(state_root_raw) / "mlflow" / "optuna.db"
            if state_root_raw
            else ((home_dir or Path.home()) / OPTUNA_DB_REL_PATH)
        )
        if db_path.is_file():
            optuna_url = f"sqlite:///{db_path}"
    if optuna_url:
        extra["TIER0_OPTUNA_STORAGE"] = optuna_url

    mlflow_uri = str(source.get("MLFLOW_TRACKING_URI") or "").strip()
    if not mlflow_uri and not under_pytest:
        mlflow_uri = DEFAULT_MLFLOW_TRACKING_URI
    if mlflow_uri:
        extra["MLFLOW_TRACKING_URI"] = mlflow_uri

    return extra, {
        "optuna_storage_configured": bool(optuna_url),
        "optuna_storage_scheme": "sqlite" if optuna_url.startswith("sqlite:") else None,
        "mlflow_tracking_uri_configured": bool(mlflow_uri),
    }


def _playback_time_budget_secs(timeout_secs: int) -> float:
    """The builder's own time budget: two thirds of its subprocess timeout, capped."""
    if timeout_secs <= 0:
        raise ValueError("Playback subprocess timeout must be positive")
    return min(DEFAULT_PLAYBACK_TIME_BUDGET_SECS, timeout_secs * 2 / 3)


def _run_stage_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    timeout_secs: int,
    extra_env: Mapping[str, str] | None = None,
    partial_returncodes: frozenset[int] = frozenset(),
) -> dict[str, Any]:
    """Run one stage command. ``partial_returncodes`` mean "progress saved, not finished"."""
    t0 = time.monotonic()
    env = dict(os.environ)
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(cwd / "src")
    try:
        proc = subprocess.run(  # noqa: S603
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_secs,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "returncode": -1,
            "duration_secs": round(time.monotonic() - t0, 3),
            "command": cmd,
            "stderr_tail": f"Subprocess timed out after {timeout_secs}s",
        }
    if proc.returncode == 0:
        status = "ok"
    elif proc.returncode in partial_returncodes:
        status = "partial"
    else:
        status = "failed"
    return {
        "status": status,
        "returncode": proc.returncode,
        "duration_secs": round(time.monotonic() - t0, 3),
        "command": cmd,
        "stdout_tail": proc.stdout[-600:].strip() if proc.stdout else "",
        "stderr_tail": proc.stderr[-600:].strip() if proc.stderr else "",
    }


def _extract_calibration_summary(doc: Mapping[str, Any] | None) -> dict[str, Any]:
    if doc is None:
        return {"present": False}
    optuna_doc = _as_dict(doc.get("optuna"))
    mlflow_doc = _as_dict(doc.get("mlflow"))
    taxonomy = (
        doc.get("categorized_mover_taxonomy")
        or doc.get("mover_taxonomy")
        or doc.get("taxonomy")
        or doc.get("categories")
    )
    categories_count = len(taxonomy) if isinstance(taxonomy, (dict, list)) else 0
    nvda_present = any(
        doc.get(k) is not None
        for k in (
            "nvda_monday_premarket_e2e_replay",
            "nvda_monday_premarket_replay",
            "nvda_monday_premarket",
            "nvda_premarket_replay",
            "postwall_observational_case_study",
        )
    )
    per_sym = doc.get("per_symbol_min_trailing_pct")
    calibrated_symbols_count = len(per_sym) if isinstance(per_sym, Mapping) else 0
    trials = _extract_verified_complete_trial_count(optuna_doc)
    return {
        "present": True,
        "schema_version": doc.get("schema_version"),
        "generated_at_utc": doc.get("generated_at_utc"),
        "prewall_cutoff_iso": (
            doc.get("prewall_cutoff_iso")
            or doc.get("prewall_wall_date")
            or doc.get("discovery_wall_iso")
        ),
        "paper_only": doc.get("paper_only", True),
        "live_execution_enabled": doc.get("live_execution_enabled", False),
        "categories_count": categories_count,
        "calibrated_symbols_count": calibrated_symbols_count,
        "nvda_premarket_present": nvda_present,
        "trials_completed": trials,
        "mlflow_run_id": mlflow_doc.get("run_id") or doc.get("mlflow_run_id"),
    }


def _read_bytes_optional(path: Path) -> bytes | None:
    try:
        return path.read_bytes() if path.is_file() else None
    except OSError:
        return None


def _parse_sqlite_url_path_candidate(raw_url: Any) -> Path | None:
    tok = str(raw_url or "").strip()
    if not tok.startswith("sqlite:///"):
        return None
    tail = tok[len("sqlite:///") :]
    if not tail or tail == ":memory:":
        return None
    return Path(tail).resolve(strict=False)


_GENERIC_STORAGE_KINDS: Final[frozenset[str]] = frozenset(
    {"rdb", "sqlite", "postgres", "postgresql", "mysql", "in_memory", "memory"}
)


def _stage1_study_identity(
    optuna_doc: Mapping[str, Any],
    *,
    extra_env: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Return normalized concrete ``(storage_locator, study_name)`` for Stage-1 delta binding.

    Generic storage kinds (e.g. ``"rdb"``, ``"in_memory"``) without a concrete URI/path locator
    normalize to ``""`` so unrelated snapshots never compare equal and get subtracted.
    """
    sqlite_p = _resolve_optuna_sqlite_path(optuna_doc, extra_env=extra_env)
    if sqlite_p is not None:
        storage_loc = str(sqlite_p)
    else:
        raw_loc = optuna_doc.get("storage_path") or optuna_doc.get("storage_url") or ""
        storage_loc = _sanitize_storage_locator(raw_loc)
        if not storage_loc:
            storage_kind = str(optuna_doc.get("storage") or "").strip().lower()
            if (
                storage_kind != "in_memory"
                and extra_env
                and str(extra_env.get("TIER0_OPTUNA_STORAGE") or "").strip()
            ):
                storage_loc = _sanitize_storage_locator(extra_env.get("TIER0_OPTUNA_STORAGE"))
        if storage_loc.lower() in _GENERIC_STORAGE_KINDS:
            storage_loc = ""
    study_name = str(optuna_doc.get("study_name") or "").strip()
    return storage_loc, study_name


def _snapshot_stage1_sqlite_state(
    manifest_dir: Path,
    *,
    pre_docs: Sequence[Mapping[str, Any] | None],
    extra_env: Mapping[str, str] | None = None,
) -> tuple[dict[str, set[int]], set[Path], set[Path]]:
    """Capture pre-run SQLite COMPLETE IDs, confirmed-readable DB paths, and absent targets."""
    existing_dbs: set[Path] = set()
    absent_dbs: set[Path] = set()

    def _register_candidate(cand: Path | None) -> None:
        if cand is None:
            return
        try:
            if cand.is_file():
                existing_dbs.add(cand.resolve())
            elif not cand.exists():
                absent_dbs.add(cand.resolve(strict=False))
        except OSError:
            return

    if extra_env:
        _register_candidate(_parse_sqlite_url_path_candidate(extra_env.get("TIER0_OPTUNA_STORAGE")))
    for doc in pre_docs:
        if not isinstance(doc, Mapping):
            continue
        opt = _as_dict(doc.get("optuna"))
        raw_p = str(opt.get("storage_path") or "").strip()
        if raw_p:
            _register_candidate(Path(raw_p))
        _register_candidate(_parse_sqlite_url_path_candidate(opt.get("storage_url")))
    if manifest_dir.is_dir():
        for pattern in ("*.sqlite3", "*.db"):
            for p in manifest_dir.glob(pattern):
                if p.is_file():
                    existing_dbs.add(p.resolve())

    merged: dict[str, set[int]] = {}
    confirmed_dbs: set[Path] = set()
    for db_p in sorted(existing_dbs):
        queried = _try_query_sqlite_complete_trial_ids(db_p)
        if queried is None:
            # Query failed (e.g. unreadable/locked/corrupt): NEVER mark db_p as snapshotted.
            continue
        confirmed_dbs.add(db_p)
        for skey, ids in queried.items():
            merged.setdefault(_sanitize_study_key(skey), set()).update(ids)
    return merged, confirmed_dbs, absent_dbs


def _compute_stage1_verified_delta(
    *,
    stage_status: str,
    pre_bytes: bytes | None,
    post_bytes: bytes | None,
    pre_doc: Mapping[str, Any] | None,
    post_doc: Mapping[str, Any] | None,
    extra_env: Mapping[str, str] | None = None,
    pre_sqlite_complete_by_study: Mapping[str, set[int]] | None = None,
    pre_snapshotted_sqlite_paths: set[Path] | None = None,
    pre_absent_sqlite_paths: set[Path] | None = None,
) -> int | None:
    """Return verified current-run Stage-1 COMPLETE trial delta (bound to study identity)."""
    if stage_status != "ok":
        return None
    post_optuna = _as_dict(post_doc.get("optuna")) if isinstance(post_doc, Mapping) else {}
    pre_optuna = _as_dict(pre_doc.get("optuna")) if isinstance(pre_doc, Mapping) else {}
    post_sqlite = _resolve_optuna_sqlite_path(post_optuna, extra_env=extra_env)
    post_study_name = str(post_optuna.get("study_name") or "").strip() or None

    sqlite_verified_delta: int | None = None
    if post_sqlite is not None and post_study_name:
        skey = _sanitize_study_key(f"{post_sqlite}::{post_study_name}")
        known_pre_study = (
            pre_sqlite_complete_by_study is not None and skey in pre_sqlite_complete_by_study
        )
        known_pre_db = post_sqlite in (pre_snapshotted_sqlite_paths or set()) or post_sqlite in (
            pre_absent_sqlite_paths or set()
        )
        if known_pre_study or known_pre_db:
            post_map = _try_query_sqlite_complete_trial_ids(post_sqlite, study_name=post_study_name)
            if post_map is not None:
                post_ids = post_map.get(skey, set())
                pre_ids = (pre_sqlite_complete_by_study or {}).get(skey, set())
                sqlite_verified_delta = len(post_ids - pre_ids)

    if post_bytes is None or post_bytes == pre_bytes:
        if sqlite_verified_delta is not None:
            return sqlite_verified_delta
        # Static / unchanged manifest: never credit snapshot trials. When a local SQLite DB is
        # present, leave None so SQLite COMPLETE ID dedup computes the exact DB delta.
        return None if post_sqlite is not None else 0

    explicit_run_delta: int | None = None
    for key in ("complete_trials_this_run", "trials_completed_this_run"):
        if key in post_optuna:
            explicit = _opt_nonneg_int(post_optuna.get(key))
            if explicit is not None:
                explicit_run_delta = explicit
                break

    if sqlite_verified_delta is not None:
        if explicit_run_delta is not None:
            return min(explicit_run_delta, sqlite_verified_delta)
        return sqlite_verified_delta

    if explicit_run_delta is not None:
        return explicit_run_delta

    if post_sqlite is not None:
        # Unseen/external SQLite store without pre-run baseline or explicit current-run delta:
        # defer to SQLite dedup in _compute_compounding_totals (records baseline +0).
        return None

    post_verified = _extract_verified_complete_trial_count(post_optuna)
    if post_verified is None:
        return 0

    prior_complete = _opt_nonneg_int(
        post_optuna.get("prior_complete_trials")
        if "prior_complete_trials" in post_optuna
        else post_optuna.get("baseline_complete_trials")
    )
    if prior_complete is not None:
        return max(0, post_verified - prior_complete)

    pre_id = _stage1_study_identity(pre_optuna, extra_env=extra_env)
    post_id = _stage1_study_identity(post_optuna, extra_env=extra_env)
    pre_concrete = bool(pre_id[0] and pre_id[1])
    post_concrete = bool(post_id[0] and post_id[1])
    pre_verified = _extract_verified_complete_trial_count(pre_optuna)
    if pre_doc is not None and pre_verified is not None:
        if pre_concrete and post_concrete and pre_id == post_id:
            return max(0, post_verified - pre_verified)
        # Never subtract cumulative counts without BOTH concrete storage locator AND study name!
        return 0
    if pre_doc is not None:
        return 0
    return post_verified


def _run_stage_1_calibration(
    *,
    repo_root: Path,
    manifest_dir: Path,
    trials: int,
    skip_calibration: bool,
    dry_run: bool,
    timeout_secs: int,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    hist_path = manifest_dir / HISTORICAL_CALIBRATION_FILENAME
    prewall_path = manifest_dir / PREWALL_CALIBRATION_FILENAME

    violations: list[str] = []
    hist_doc = _read_json_optional(hist_path)
    prewall_doc = _read_json_optional(prewall_path)

    for label, doc in (("historical_calibration", hist_doc), ("prewall_calibration", prewall_doc)):
        if doc is None:
            continue
        if doc.get("paper_only") is False:
            violations.append(f"paper_only_false:{label}")
        if doc.get("live_execution_enabled") is True:
            violations.append(f"live_execution_enabled_true:{label}")
        cutoff = str(
            doc.get("prewall_cutoff_iso")
            or doc.get("prewall_wall_date")
            or doc.get("discovery_wall_iso")
            or ""
        ).strip()
        if cutoff and cutoff[:10] > PREWALL_CUTOFF_MAX_ISO:
            violations.append(f"prewall_cutoff_exceeded:{label}:{cutoff}")

    if violations:
        return {
            "status": "failed",
            "duration_secs": round(time.monotonic() - t0, 3),
            "violations": violations,
            "historical_calibration": _extract_calibration_summary(hist_doc),
            "prewall_calibration": _extract_calibration_summary(prewall_doc),
        }

    cmd = [
        sys.executable,
        "-m",
        "tier0_sota.research",
        "--calibrate-extreme-movers",
        "--trials",
        str(trials),
        "--manifest-dir",
        str(manifest_dir),
    ]
    if skip_calibration:
        return {
            "status": "skipped",
            "reason": "skip_calibration_flag",
            "duration_secs": round(time.monotonic() - t0, 3),
            "historical_calibration": _extract_calibration_summary(hist_doc),
            "prewall_calibration": _extract_calibration_summary(prewall_doc),
        }
    if dry_run:
        return {
            "status": "dry_run",
            "upstream_module": "tier0_sota.research",
            "planned_command": cmd,
            "historical_calibration": _extract_calibration_summary(hist_doc),
            "prewall_calibration": _extract_calibration_summary(prewall_doc),
            "duration_secs": round(time.monotonic() - t0, 3),
        }

    stage_started_utc = _utc_now().isoformat()
    hist_pre_bytes = _read_bytes_optional(hist_path)
    prewall_pre_bytes = _read_bytes_optional(prewall_path)
    hist_pre_doc = hist_doc
    prewall_pre_doc = prewall_doc
    pre_sqlite_map, pre_snapshotted_dbs, pre_absent_dbs = _snapshot_stage1_sqlite_state(
        manifest_dir,
        pre_docs=(hist_pre_doc, prewall_pre_doc),
        extra_env=extra_env,
    )
    res = _run_stage_subprocess(cmd, cwd=repo_root, timeout_secs=timeout_secs, extra_env=extra_env)
    res["started_at_utc"] = stage_started_utc
    hist_post_bytes = _read_bytes_optional(hist_path)
    prewall_post_bytes = _read_bytes_optional(prewall_path)
    hist_doc = _read_json_optional(hist_path)
    prewall_doc = _read_json_optional(prewall_path)
    res["historical_calibration"] = _extract_calibration_summary(hist_doc)
    res["prewall_calibration"] = _extract_calibration_summary(prewall_doc)
    res["manifest_present"] = bool(hist_doc is not None or prewall_doc is not None)
    active_post_doc: Mapping[str, Any] | None = None
    if hist_doc is not None:
        active_post_doc = hist_doc
        res["manifest_updated"] = hist_post_bytes is not None and hist_post_bytes != hist_pre_bytes
        res["trials_completed"] = _compute_stage1_verified_delta(
            stage_status=str(res.get("status") or ""),
            pre_bytes=hist_pre_bytes,
            post_bytes=hist_post_bytes,
            pre_doc=hist_pre_doc,
            post_doc=hist_doc,
            extra_env=extra_env,
            pre_sqlite_complete_by_study=pre_sqlite_map,
            pre_snapshotted_sqlite_paths=pre_snapshotted_dbs,
            pre_absent_sqlite_paths=pre_absent_dbs,
        )
    elif prewall_doc is not None:
        active_post_doc = prewall_doc
        res["manifest_updated"] = (
            prewall_post_bytes is not None and prewall_post_bytes != prewall_pre_bytes
        )
        res["trials_completed"] = _compute_stage1_verified_delta(
            stage_status=str(res.get("status") or ""),
            pre_bytes=prewall_pre_bytes,
            post_bytes=prewall_post_bytes,
            pre_doc=prewall_pre_doc,
            post_doc=prewall_doc,
            extra_env=extra_env,
            pre_sqlite_complete_by_study=pre_sqlite_map,
            pre_snapshotted_sqlite_paths=pre_snapshotted_dbs,
            pre_absent_sqlite_paths=pre_absent_dbs,
        )
    else:
        res["manifest_updated"] = False
        res["trials_completed"] = 0 if str(res.get("status") or "") == "ok" else None
    if active_post_doc is not None:
        post_optuna = _as_dict(active_post_doc.get("optuna"))
        post_sqlite = _resolve_optuna_sqlite_path(post_optuna, extra_env=extra_env)
        post_study_name = str(post_optuna.get("study_name") or "").strip() or None
        if post_sqlite is not None:
            res["optuna_storage_path"] = str(post_sqlite)
            post_s1_map = _try_query_sqlite_complete_trial_ids(
                post_sqlite, study_name=post_study_name
            )
            if post_study_name:
                skey = _sanitize_study_key(f"{post_sqlite}::{post_study_name}")
                if post_s1_map is not None:
                    res["post_run_complete_trials_by_study"] = {
                        skey: sorted(post_s1_map.get(skey, set()))
                    }
                if (
                    skey in pre_sqlite_map
                    or post_sqlite in pre_snapshotted_dbs
                    or post_sqlite in pre_absent_dbs
                ):
                    res["pre_run_complete_trials_by_study"] = {
                        skey: sorted(pre_sqlite_map.get(skey, set()))
                    }
                    res["sqlite_baseline_verified"] = True
                else:
                    res["sqlite_baseline_verified"] = False
                    res["unverified_baseline_studies"] = [skey]
            elif post_sqlite in pre_snapshotted_dbs or post_sqlite in pre_absent_dbs:
                if post_s1_map is not None:
                    res["post_run_complete_trials_by_study"] = {
                        _sanitize_study_key(k): sorted(v) for k, v in post_s1_map.items()
                    }
                res["sqlite_baseline_verified"] = True
                db_prefix = f"{_sanitize_storage_locator(str(post_sqlite))}::"
                matched_pre = {
                    k: sorted(v) for k, v in pre_sqlite_map.items() if k.startswith(db_prefix)
                }
                if matched_pre:
                    res["pre_run_complete_trials_by_study"] = matched_pre
            else:
                if post_s1_map is not None:
                    res["post_run_complete_trials_by_study"] = {
                        _sanitize_study_key(k): sorted(v) for k, v in post_s1_map.items()
                    }
                res["sqlite_baseline_verified"] = False
    return res


def _run_stage_2_reflection(
    *,
    repo_root: Path,
    manifest_dir: Path,
    skip_reflection: bool,
    dry_run: bool,
    timeout_secs: int,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    script = repo_root / "scripts" / "run_compounding_reflection.py"
    refl_path = manifest_dir / "compounding_self_reflection_manifest.json"
    cmd = [
        sys.executable,
        str(script),
        "--manifest-dir",
        str(manifest_dir),
    ]
    if skip_reflection:
        return {
            "status": "skipped",
            "reason": "skip_reflection_flag",
            "existing_manifest_present": refl_path.is_file(),
            "duration_secs": 0.0,
        }
    if not script.is_file():
        return {
            "status": "failed",
            "reason": "reflection_script_missing",
            "script": str(script),
            "duration_secs": 0.0,
        }
    if dry_run:
        return {
            "status": "dry_run",
            "script_present": True,
            "planned_command": cmd,
            "existing_manifest_present": refl_path.is_file(),
            "duration_secs": 0.0,
        }
    stage_started_utc = _utc_now().isoformat()
    pre_refl_bytes = _read_bytes_optional(refl_path)
    pre_refl_doc = _read_json_optional(refl_path)
    pre_hist_doc = _read_json_optional(manifest_dir / HISTORICAL_CALIBRATION_FILENAME)
    pre_prewall_doc = _read_json_optional(manifest_dir / PREWALL_CALIBRATION_FILENAME)
    pre_s2_sqlite_map, pre_s2_snapshotted_dbs, pre_s2_absent_dbs = _snapshot_stage1_sqlite_state(
        manifest_dir,
        pre_docs=(pre_refl_doc, pre_hist_doc, pre_prewall_doc),
        extra_env=extra_env,
    )
    res = _run_stage_subprocess(cmd, cwd=repo_root, timeout_secs=timeout_secs, extra_env=extra_env)
    res["started_at_utc"] = stage_started_utc
    post_refl_bytes = _read_bytes_optional(refl_path)
    res["manifest_updated"] = post_refl_bytes is not None and post_refl_bytes != pre_refl_bytes
    refl_doc = _read_json_optional(refl_path)
    if refl_doc is not None:
        optuna_doc = _as_dict(refl_doc.get("optuna"))
        mlflow_doc = _as_dict(refl_doc.get("mlflow"))
        xerj_doc = _as_dict(refl_doc.get("xerj"))
        inspect_doc = _as_dict(refl_doc.get("inspect"))
        dspy_doc = _as_dict(refl_doc.get("dspy"))
        res["manifest_present"] = True
        res["optuna_trials_total"] = optuna_doc.get("trials_total")
        res["mlflow_logged"] = bool(mlflow_doc.get("logged"))
        res["mlflow_run_id"] = mlflow_doc.get("run_id")
        res["xerj_pushed"] = bool(xerj_doc.get("pushed"))
        res["inspect_accuracy"] = inspect_doc.get("accuracy")
        res["dspy_ok"] = bool(dspy_doc.get("ok"))
        post_s2_sqlite = _resolve_optuna_sqlite_path(optuna_doc, extra_env=extra_env)
        post_s2_study = str(optuna_doc.get("study_name") or "").strip() or None
        if post_s2_sqlite is not None:
            post_s2_map = _try_query_sqlite_complete_trial_ids(
                post_s2_sqlite, study_name=post_s2_study
            )
            if post_s2_study:
                s2_skey = _sanitize_study_key(f"{post_s2_sqlite}::{post_s2_study}")
                if post_s2_map is not None:
                    res["post_run_complete_trials_by_study"] = {
                        s2_skey: sorted(post_s2_map.get(s2_skey, set()))
                    }
                if (
                    s2_skey in pre_s2_sqlite_map
                    or post_s2_sqlite in pre_s2_snapshotted_dbs
                    or post_s2_sqlite in pre_s2_absent_dbs
                ):
                    res["pre_run_complete_trials_by_study"] = {
                        s2_skey: sorted(pre_s2_sqlite_map.get(s2_skey, set()))
                    }
                    res["sqlite_baseline_verified"] = True
                else:
                    res["sqlite_baseline_verified"] = False
                    res["unverified_baseline_studies"] = [s2_skey]
            elif post_s2_sqlite in pre_s2_snapshotted_dbs or post_s2_sqlite in pre_s2_absent_dbs:
                if post_s2_map is not None:
                    res["post_run_complete_trials_by_study"] = {
                        _sanitize_study_key(k): sorted(v) for k, v in post_s2_map.items()
                    }
                res["sqlite_baseline_verified"] = True
                db_prefix = f"{_sanitize_storage_locator(str(post_s2_sqlite))}::"
                matched_pre = {
                    k: sorted(v) for k, v in pre_s2_sqlite_map.items() if k.startswith(db_prefix)
                }
                if matched_pre:
                    res["pre_run_complete_trials_by_study"] = matched_pre
            else:
                if post_s2_map is not None:
                    res["post_run_complete_trials_by_study"] = {
                        _sanitize_study_key(k): sorted(v) for k, v in post_s2_map.items()
                    }
                res["sqlite_baseline_verified"] = False
    else:
        res["manifest_present"] = False
    return res


def _check_systemd_timer_active(unit_name: str) -> str:
    try:
        proc = subprocess.run(  # noqa: S603
            ["/usr/bin/systemctl", "is-active", unit_name],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        return out or f"exit_{proc.returncode}"
    except OSError:
        return "unavailable"


def _summarize_mover_categories(movers: Mapping[str, Any] | None) -> dict[str, int]:
    if not isinstance(movers, Mapping):
        return {}
    entries = movers.get("entries")
    if not isinstance(entries, list):
        return {}
    counts: dict[str, int] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        cat = str(
            entry.get("calibrated_category")
            or entry.get("potential_category")
            or entry.get("mover_category")
            or entry.get("category")
            or entry.get("setup_archetype")
            or "UNCATEGORIZED"
        ).strip()
        counts[cat] = counts.get(cat, 0) + 1
    return dict(sorted(counts.items()))


def _run_stage_3_paper_tv_heartbeat(
    *,
    manifest_dir: Path,
    now: datetime,
    max_age_secs: float = DEFAULT_HEARTBEAT_MAX_AGE_SECS,
    probe_services: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    movers_path = manifest_dir / "live_whole_market_movers_manifest.json"
    bundle_path = manifest_dir / "live_lane_order_preset_bundle.json"
    exec_path = manifest_dir / "paper_farm_execution_status.json"
    observer_path = manifest_dir / "paper_farm_live_auto_entry_status.json"
    perf_path = manifest_dir / "paper_farm_live_performance_manifest.json"
    tca_path = manifest_dir / "tca_calibration_manifest.json"
    pack_dir = manifest_dir / "tv_sota_pack"

    movers = _read_json_optional(movers_path)
    bundle = _read_json_optional(bundle_path)
    exec_doc = _read_json_optional(exec_path)
    from tier0_sota.tv.tickets import pack_error, read_ticket_pack

    observer = _read_json_optional(observer_path)
    refresh = _as_dict((observer or {}).get("ticket_refresh")) if observer_path.exists() else None
    try:
        state, docs = read_ticket_pack(pack_dir, refresh=refresh, now_utc=now)
    except (Exception, SystemExit) as exc:
        state, docs = {"available": False, "reason": pack_error(exc), "age_secs": None}, {}
    coord = docs.get("tv_engine_coordination_manifest")
    perf = _read_json_optional(perf_path)
    tca = _read_json_optional(tca_path)

    violations: list[str] = []
    warnings: list[str] = []

    paper_verified: bool | None = True
    disabled_verified: bool | None = True
    for label, doc, required in (
        ("tv_engine_coordination", coord, True),
        ("paper_farm_performance", perf, True),
        ("tca_calibration", tca, True),
        ("paper_farm_execution", exec_doc, False),
        ("live_lane_order_preset_bundle", bundle, False),
    ):
        if doc is None:
            if required:
                warnings.append(f"missing_manifest:{label}")
                paper_verified = disabled_verified = None
            continue
        if doc.get("paper_only") is False:
            violations.append(f"paper_only_false:{label}")
        elif required and doc.get("paper_only") is not True:
            warnings.append(f"missing_or_invalid_paper_only:{label}")
            paper_verified = None
        if doc.get("live_execution_enabled") is True:
            violations.append(f"live_execution_enabled_true:{label}")
        elif required and doc.get("live_execution_enabled") is not False:
            warnings.append(f"missing_or_invalid_live_execution_enabled:{label}")
            disabled_verified = None

    if coord is not None:
        if coord.get("semi_auto_confirmed") is not False:
            violations.append("tv_coordination_semi_auto_confirmed_not_false")
        if coord.get("auto_submit_enabled") is True:
            violations.append("tv_coordination_auto_submit_enabled_true")

    if exec_doc is not None and exec_doc.get("entry_fault") is True:
        warnings.append("paper_farm_execution_entry_fault_true")

    movers_age = _parse_iso_age_secs(movers.get("generated_at_utc") if movers else None, now)
    coord_age = _parse_iso_age_secs(coord.get("generated_at_utc") if coord else None, now)
    perf_age = _parse_iso_age_secs(perf.get("generated_at_utc") if perf else None, now)
    exec_age = _parse_iso_age_secs(exec_doc.get("generated_at_utc") if exec_doc else None, now)

    for label, age in (
        ("movers", movers_age),
        ("tv_coordination", coord_age),
        ("perf", perf_age),
        ("paper_execution", exec_age),
    ):
        if age is not None and age > max_age_secs:
            warnings.append(f"stale_manifest:{label}:{age}s")

    handles = _as_dict((coord or {}).get("venue_order_handles"))
    alpaca_profile = handles.get("alpaca_venue_profile") or None
    combined_max_rpm = _opt_nonneg_int(handles.get("combined_max_rpm"))
    combined_exit_reserve_rpm = _opt_nonneg_int(handles.get("combined_exit_reserve_rpm"))
    alpaca_1000_active = (
        alpaca_profile == "ALPACA_PAPER_1000" and combined_max_rpm == 6000
        if alpaca_profile is not None and combined_max_rpm is not None
        else None
    )
    if not state["reason"] and (
        alpaca_1000_active is None
        or combined_exit_reserve_rpm is None
        or (coord or {}).get("staged_alerts_evaluated") is None
        or (coord or {}).get("ready_for_operator_confirm_count") is None
    ):
        state = {**state, "reason": "MISSING_TV_FIGURES"}
    if state["reason"]:
        warnings.append(f"tv_sota_pack:{state['reason']}")

    observe_timer_state = _check_systemd_timer_active("tier0-paper-farm-observe.timer")
    compounding_timer_state = _check_systemd_timer_active("tier0-compounding-loop.timer")

    service_probes: dict[str, Any] = {}
    if probe_services:
        for svc_name, svc_url in LOCAL_SERVICE_ENDPOINTS.items():
            service_probes[svc_name] = _probe_local_http_service(svc_url)

    status = "failed" if violations else ("warn" if warnings else "ok")
    return {
        "status": status,
        "duration_secs": round(time.monotonic() - t0, 3),
        "paper_farm_observe_timer": observe_timer_state,
        "compounding_loop_timer": compounding_timer_state,
        "violations": violations,
        "warnings": warnings,
        "paper_only_verified": False
        if any("paper_only" in v for v in violations)
        else paper_verified,
        "live_execution_disabled_verified": False
        if any("live_execution" in v for v in violations)
        else disabled_verified,
        "alpaca_venue_profile": alpaca_profile,
        "combined_paper_max_rpm": combined_max_rpm,
        "combined_exit_reserve_rpm": combined_exit_reserve_rpm,
        "alpaca_paper_1000_6000rpm_verified": alpaca_1000_active,
        "ticket_pack": state,
        "tv_mcp_sync_receipt_present": True if state["available"] else None,
        "service_probes": service_probes,
        "manifests": {
            "live_whole_market_movers": {
                "present": movers is not None,
                "age_secs": movers_age,
                "ranked_count": movers.get("ranked_count") if movers else None,
                "category_counts": _summarize_mover_categories(movers),
            },
            "live_lane_order_preset_bundle": {
                "present": bundle is not None,
                "venue_profile": bundle.get("venue_profile") if bundle else None,
                "alpaca_per_lane_max_rpm": (
                    bundle.get("alpaca_per_lane_max_rpm") if bundle else None
                ),
                "preset_count": (
                    len(bundle.get("top_potential_symbols") or bundle.get("presets") or ())
                    if isinstance(bundle, dict)
                    and isinstance(
                        bundle.get("top_potential_symbols") or bundle.get("presets"), list
                    )
                    else None
                ),
            },
            "paper_farm_execution": {
                "present": exec_doc is not None,
                "age_secs": exec_age,
                "status": exec_doc.get("status") if exec_doc else None,
                "active_session": exec_doc.get("active_session") if exec_doc else None,
                "managed_symbols": exec_doc.get("managed_symbols") if exec_doc else None,
                "active_positions_count": (
                    exec_doc.get("active_positions_count") if exec_doc else None
                ),
                "streams": exec_doc.get("streams") if exec_doc else None,
                "entry_fault": exec_doc.get("entry_fault") if exec_doc else None,
            },
            "tv_engine_coordination": {
                "present": coord is not None,
                "age_secs": coord_age,
                "active_session": coord.get("active_session") if coord else None,
                "tca_calibration_ok": coord.get("tca_calibration_ok") if coord else None,
                "staged_alerts_evaluated": coord.get("staged_alerts_evaluated") if coord else None,
                "ready_for_operator_confirm_count": (
                    coord.get("ready_for_operator_confirm_count") if coord else None
                ),
            },
            "paper_farm_live_performance": {
                "present": perf is not None,
                "age_secs": perf_age,
                "tca_fills_count": (
                    perf.get("summary", {}).get("tca_fills_count")
                    if isinstance(perf, dict) and isinstance(perf.get("summary"), dict)
                    else None
                ),
            },
            "tca_calibration": {
                "present": tca is not None,
                "duckdb_tca_rows": tca.get("duckdb_tca_rows") if tca else None,
                "liquid_ge10_within_2x_envelope": (
                    tca.get("liquid_ge10_within_2x_envelope") if tca else None
                ),
                "realized_mean_is_bps": tca.get("realized_mean_is_bps") if tca else None,
            },
        },
    }


def _summarize_adr0040_manifest(doc: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(doc, Mapping):
        return {
            "present": False,
            "generated_at_utc": None,
            "mode": None,
            "account": None,
            "session": None,
            "target_symbol": None,
            "verdict": None,
            "orders_placed_count": None,
            "unprotected_shares_count": None,
            "all_shares_protected": None,
            "paper_only": True,
            "live_execution_enabled": False,
        }
    return {
        "present": True,
        "schema_version": doc.get("schema_version"),
        "generated_at_utc": doc.get("generated_at_utc"),
        "mode": doc.get("mode"),
        "account": doc.get("account"),
        "session": doc.get("session"),
        "target_symbol": doc.get("target_symbol"),
        "verdict": doc.get("verdict"),
        "orders_placed_count": doc.get("orders_placed_count"),
        "unprotected_shares_count": doc.get("unprotected_shares_count"),
        "all_shares_protected": doc.get("all_shares_protected"),
        "paper_only": doc.get("paper_only", True),
        "live_execution_enabled": doc.get("live_execution_enabled", False),
    }


def _extract_symbol_list(doc: Mapping[str, Any], *keys: str) -> list[str]:
    """Validate and extract a list of non-empty ticker strings, honoring explicit empty [].

    Rejects strings (preventing char-by-char iteration) and non-sequences (preventing TypeError).
    When a higher-precedence key is explicitly present (including ``[]`` or a malformed non-None
    value), never falls back to revive stale legacy keys.
    """
    for key in keys:
        if key not in doc:
            continue
        raw = doc.get(key)
        if raw is None:
            continue
        if isinstance(raw, (list, tuple)):
            return [item.strip() for item in raw if isinstance(item, str) and item.strip()]
        return []
    return []


def _count_feedback_lane_overrides(doc: Mapping[str, Any]) -> int:
    """Count lane overrides, preferring current per-symbol ``symbol_rules`` over legacy keys."""
    if "symbol_rules" in doc and isinstance(doc.get("symbol_rules"), Mapping):
        sym_rules = _as_dict(doc.get("symbol_rules"))
        return sum(
            len(rule["lane_overrides"])
            for rule in sym_rules.values()
            if isinstance(rule, Mapping) and isinstance(rule.get("lane_overrides"), Mapping)
        )
    if "lane_overrides" in doc and isinstance(doc.get("lane_overrides"), Mapping):
        return len(_as_dict(doc.get("lane_overrides")))
    q_pairs = doc.get("quarantined_lane_pairs")
    return len(q_pairs) if isinstance(q_pairs, list) else 0


def _summarize_compounding_feedback_doc(doc: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and summarize a compounding feedback policy document once for all callers."""
    if not isinstance(doc, Mapping):
        return {
            "present": False,
            "schema_version": None,
            "generated_at_utc": None,
            "observational_postwall_only": True,
            "prewall_training_isolated": True,
            "paper_only": True,
            "live_execution_enabled": False,
            "quarantined_symbols": [],
            "stepped_down_symbols": [],
            "promoted_winners": [],
            "lane_overrides_count": 0,
            "paper_counterfactual": {},
            "live_counterfactual": {},
        }
    q_syms = _extract_symbol_list(doc, "quarantined_symbols")
    sd_syms = _extract_symbol_list(doc, "stepped_down_symbols")
    pw_syms = _extract_symbol_list(doc, "promoted_symbols", "promoted_winners")
    lane_ovr_count = _count_feedback_lane_overrides(doc)
    return {
        "present": True,
        "schema_version": doc.get("schema_version"),
        "generated_at_utc": doc.get("generated_at_utc"),
        "observational_postwall_only": bool(doc.get("observational_postwall_only", True)),
        "prewall_training_isolated": bool(doc.get("prewall_training_isolated", True)),
        "paper_only": bool(doc.get("paper_only", True)),
        "live_execution_enabled": bool(doc.get("live_execution_enabled", False)),
        "quarantined_symbols": q_syms,
        "stepped_down_symbols": sd_syms,
        "promoted_winners": pw_syms,
        "lane_overrides_count": lane_ovr_count,
        "paper_counterfactual": _as_dict(doc.get("paper_counterfactual")),
        "live_counterfactual": _as_dict(doc.get("live_counterfactual")),
    }


def _summarize_compounding_feedback(manifest_dir: Path) -> dict[str, Any]:
    doc = _read_json_optional(manifest_dir / COMPOUNDING_FEEDBACK_FILENAME)
    return _summarize_compounding_feedback_doc(doc)


def _summarize_stage4_manifests(manifest_dir: Path) -> dict[str, Any]:
    parity_doc = _read_json_optional(manifest_dir / TCA_PARITY_FILENAME)
    persym_doc = _read_json_optional(manifest_dir / PERSYMBOL_MANIFEST_FILENAME)
    wf_doc = _read_json_optional(manifest_dir / WORKFLOW_1000RPM_FILENAME)
    adr_real_doc = _read_json_optional(manifest_dir / ADR0040_REAL_E2E_FILENAME)
    adr_sim_doc = _read_json_optional(manifest_dir / ADR0040_SIM_E2E_FILENAME)
    playback_doc = _read_json_optional(manifest_dir / PERSYMBOL_MTF_PLAYBACK_FILENAME)
    parity_verdict: str | None = None
    reconciled_fills: int | None = None
    if parity_doc is not None:
        raw_v = parity_doc.get("parity_verdict")
        if isinstance(raw_v, str) and raw_v:
            parity_verdict = raw_v
        elif parity_doc.get("parity_within_2x_envelope") is True:
            parity_verdict = "WITHIN_2X_ENVELOPE"
        elif parity_doc.get("parity_within_2x_envelope") is False:
            parity_verdict = "OUTSIDE_2X_ENVELOPE"
        raw_fills = parity_doc.get("total_paper_fills")
        if isinstance(raw_fills, (int, float)):
            reconciled_fills = int(raw_fills)
    return {
        "tca_parity": {
            "present": parity_doc is not None,
            "generated_at_utc": parity_doc.get("generated_at_utc") if parity_doc else None,
            "parity_verdict": parity_verdict,
            "reconciled_fills": reconciled_fills,
            "total_sim_fills": parity_doc.get("total_sim_fills") if parity_doc else None,
            "realized_notional_weighted_is_bps": (
                parity_doc.get("realized_notional_weighted_is_bps") if parity_doc else None
            ),
            "calibration_manifest_synced": (
                bool(parity_doc.get("calibration_manifest_synced")) if parity_doc else False
            ),
            "paper_only": parity_doc.get("paper_only", True) if parity_doc else True,
            "live_execution_enabled": (
                parity_doc.get("live_execution_enabled", False) if parity_doc else False
            ),
        },
        "compounding_feedback_policy": _summarize_compounding_feedback(manifest_dir),
        "persymbol_e2e": {
            "present": persym_doc is not None,
            "generated_at_utc": persym_doc.get("generated_at_utc") if persym_doc else None,
            "unique_symbols_count": persym_doc.get("unique_symbols_count") if persym_doc else None,
            "unified_summary_rows_count": (
                persym_doc.get("unified_summary_rows_count") if persym_doc else None
            ),
            "prewall_cutoff_iso": persym_doc.get("prewall_cutoff_iso") if persym_doc else None,
        },
        "workflow_1000rpm": {
            "present": wf_doc is not None,
            "generated_at_utc": wf_doc.get("generated_at_utc") if wf_doc else None,
            "manifest_health": wf_doc.get("manifest_health") if wf_doc else None,
            "unprotected_shares_count": (
                _as_dict(wf_doc.get("lossless_trailing")).get("unprotected_shares_count")
                if wf_doc
                else None
            ),
            "paper_only_enforced": wf_doc.get("paper_only_enforced", True) if wf_doc else True,
            "live_execution_enabled": (
                wf_doc.get("live_execution_enabled", False) if wf_doc else False
            ),
        },
        "adr0040_real_order_e2e": _summarize_adr0040_manifest(adr_real_doc),
        "adr0040_sim_e2e": _summarize_adr0040_manifest(adr_sim_doc),
        "persymbol_mtf_playback_quality": {
            "present": playback_doc is not None,
            "schema_version": playback_doc.get("schema_version") if playback_doc else None,
            "generated_at_utc": playback_doc.get("generated_at_utc") if playback_doc else None,
            "prewall_cutoff_iso": playback_doc.get("prewall_cutoff_iso") if playback_doc else None,
            "strict_causal_pit": playback_doc.get("strict_causal_pit") if playback_doc else None,
            "zero_postwall_data": playback_doc.get("zero_postwall_data") if playback_doc else None,
            "symbol_count": playback_doc.get("symbol_count") if playback_doc else None,
            # Absent on a manifest written before the build became incremental: complete.
            "build_complete": playback_doc.get("build_complete", True) if playback_doc else None,
            "symbols_target_count": (
                playback_doc.get("symbols_target_count") if playback_doc else None
            ),
            "symbols_pending_count": (
                playback_doc.get("symbols_pending_count") if playback_doc else None
            ),
            "max_observed_bar_close_utc": (
                playback_doc.get("max_observed_bar_close_utc") if playback_doc else None
            ),
            "paper_only": playback_doc.get("paper_only", True) if playback_doc else True,
            "live_execution_enabled": (
                playback_doc.get("live_execution_enabled", False) if playback_doc else False
            ),
        },
    }


def _run_stage_4_parity_and_workflow_refresh(
    *,
    repo_root: Path,
    manifest_dir: Path,
    data_root: Path,
    skip_manifest_refresh: bool,
    refresh_persymbol: bool,
    dry_run: bool,
    timeout_secs: int,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Refresh TCA parity, per-symbol E2E manifest, and 1000 RPM workflow manifest."""
    t0 = time.monotonic()
    persym_script = repo_root / "scripts" / "build_persymbol_e2e_manifest.py"
    playback_script = repo_root / "scripts" / "build_persymbol_mtf_playback_manifest.py"
    adr0040_script = repo_root / "scripts" / "run_adr0040_real_order_e2e.py"
    planned = [
        "tier0_sota.live.tca_parity.run_tca_parity_reconciliation",
        "tier0_sota.live.compounding_feedback.build_compounding_feedback_policy",
        "tier0_sota.live.workflow_manifest.write_1000rpm_lossless_workflow_manifest",
    ]
    if refresh_persymbol:
        planned.append(str(persym_script.relative_to(repo_root)))
        if playback_script.is_file():
            planned.append(str(playback_script.relative_to(repo_root)))
    if adr0040_script.is_file():
        planned.append(str(adr0040_script.relative_to(repo_root)))

    if skip_manifest_refresh:
        return {
            "status": "skipped",
            "reason": "skip_manifest_refresh_flag",
            "duration_secs": round(time.monotonic() - t0, 3),
            "manifests": _summarize_stage4_manifests(manifest_dir),
        }
    if dry_run:
        return {
            "status": "dry_run",
            "planned_refreshes": planned,
            "duration_secs": round(time.monotonic() - t0, 3),
            "manifests": _summarize_stage4_manifests(manifest_dir),
        }

    violations: list[str] = []
    warnings: list[str] = []
    steps: dict[str, Any] = {}
    stage_env = dict(extra_env) if extra_env else {}
    stage_env.setdefault("TIER0_DATA_ROOT", str(data_root))

    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    try:
        from tier0_sota.live.tca_parity import run_tca_parity_reconciliation

        parity_doc = run_tca_parity_reconciliation(
            manifests_dir=manifest_dir,
            data_root=data_root,
            write_manifest=True,
            sync_calibration_manifest=True,
        )
        steps["tca_parity"] = {
            "status": "ok",
            "parity_within_2x_envelope": parity_doc.get("parity_within_2x_envelope"),
            "total_paper_fills": parity_doc.get("total_paper_fills"),
            "calibration_manifest_synced": bool(parity_doc.get("calibration_manifest_synced")),
        }
    except Exception as exc:  # noqa: BLE001
        steps["tca_parity"] = {"status": "failed", "error": type(exc).__name__}
        violations.append(f"tca_parity_failed:{type(exc).__name__}")

    try:
        from tier0_sota.live.compounding_feedback import build_compounding_feedback_policy

        feedback_doc = build_compounding_feedback_policy(manifest_dir, write_manifest=True)
        fb_sum = _summarize_compounding_feedback_doc(feedback_doc)
        steps["compounding_feedback_policy"] = {
            "status": "ok",
            "observational_postwall_only": bool(fb_sum["observational_postwall_only"]),
            "quarantined_symbols_count": len(fb_sum["quarantined_symbols"]),
            "stepped_down_symbols_count": len(fb_sum["stepped_down_symbols"]),
            "promoted_winners_count": len(fb_sum["promoted_winners"]),
            "lane_overrides_count": int(fb_sum["lane_overrides_count"]),
        }
    except Exception as exc:  # noqa: BLE001
        steps["compounding_feedback_policy"] = {"status": "failed", "error": type(exc).__name__}
        violations.append(f"compounding_feedback_failed:{type(exc).__name__}")

    if refresh_persymbol:
        if not persym_script.is_file():
            steps["persymbol_e2e"] = {"status": "failed", "reason": "script_missing"}
            violations.append("persymbol_script_missing")
        else:
            persym_cmd = [
                sys.executable,
                str(persym_script),
                "--data-root",
                str(data_root),
                "--manifest-path",
                str(manifest_dir / PERSYMBOL_MANIFEST_FILENAME),
                "--parquet-path",
                str(manifest_dir / "persymbol_e2e_2020_2026_rows.parquet"),
                "--summary-parquet-path",
                str(manifest_dir / "persymbol_unified_summary.parquet"),
            ]
            steps["persymbol_e2e"] = _run_stage_subprocess(
                persym_cmd,
                cwd=repo_root,
                timeout_secs=timeout_secs,
                extra_env=stage_env,
            )
            if steps["persymbol_e2e"]["status"] != "ok":
                violations.append(f"persymbol_e2e_{steps['persymbol_e2e']['status']}")

        playback_out = manifest_dir / PERSYMBOL_MTF_PLAYBACK_FILENAME
        bars_1m_dir = data_root / "prewall-lake" / "alpaca-sip" / "raw" / "bars-1min"
        if not playback_script.is_file():
            steps["persymbol_mtf_playback"] = {"status": "skipped", "reason": "script_missing"}
        elif not bars_1m_dir.is_dir() and not playback_out.is_file():
            steps["persymbol_mtf_playback"] = {
                "status": "skipped",
                "reason": "prewall_lake_absent",
            }
            warnings.append("persymbol_mtf_playback_skipped_lake_absent")
        else:
            playback_cmd = [
                sys.executable,
                str(playback_script),
                "--skip-if-fresh-secs",
                "21600",
                "--time-budget-secs",
                f"{_playback_time_budget_secs(timeout_secs):g}",
                "--data-root",
                str(data_root),
                "--output-path",
                str(playback_out),
            ]
            steps["persymbol_mtf_playback"] = _run_stage_subprocess(
                playback_cmd,
                cwd=repo_root,
                timeout_secs=timeout_secs,
                extra_env=stage_env,
                partial_returncodes=frozenset({PLAYBACK_PARTIAL_RETURNCODE}),
            )
            playback_status = steps["persymbol_mtf_playback"]["status"]
            if playback_status == "partial":
                # The build moved forward and saved its progress; the manifest it serves in
                # the meantime is still PIT-valid. Not a failure of this cycle.
                warnings.append("persymbol_mtf_playback_partial")
            elif playback_status != "ok":
                violations.append(f"persymbol_mtf_playback_{playback_status}")
    else:
        steps["persymbol_e2e"] = {"status": "skipped", "reason": "skip_persymbol_refresh_flag"}
        steps["persymbol_mtf_playback"] = {
            "status": "skipped",
            "reason": "skip_persymbol_refresh_flag",
        }

    if adr0040_script.is_file():
        adr0040_cmd = [
            sys.executable,
            str(adr0040_script),
            "--mode",
            "sim",
            "--output-path",
            str(manifest_dir / ADR0040_SIM_E2E_FILENAME),
            "--ledger-path",
            str(manifest_dir / ADR0040_SIM_LEDGER_FILENAME),
        ]
        steps["adr0040_sim_e2e"] = _run_stage_subprocess(
            adr0040_cmd,
            cwd=repo_root,
            timeout_secs=timeout_secs,
            extra_env=stage_env,
        )
        if steps["adr0040_sim_e2e"]["status"] != "ok":
            violations.append(f"adr0040_sim_e2e_{steps['adr0040_sim_e2e']['status']}")

    try:
        from tier0_sota.live.performance import write_live_lane_performance_manifest
        from tier0_sota.live.workflow_manifest import write_1000rpm_lossless_workflow_manifest

        _, live_perf_doc = write_live_lane_performance_manifest(manifest_dir)
        steps["live_lane_performance"] = {
            "status": "ok",
            "tca_fills_count": (live_perf_doc.get("live_summary") or {}).get("tca_fills_count"),
            "cash_utilization_pct": live_perf_doc.get("cash_utilization_pct"),
        }
        _, wf_doc = write_1000rpm_lossless_workflow_manifest(
            data_root=data_root,
            output_path=manifest_dir / WORKFLOW_1000RPM_FILENAME,
        )
        steps["workflow_1000rpm"] = {
            "status": "ok",
            "manifest_health": wf_doc.get("manifest_health"),
        }
        if wf_doc.get("manifest_health") != "OK":
            warnings.append(f"workflow_manifest_health:{wf_doc.get('manifest_health')}")
    except Exception as exc:  # noqa: BLE001
        steps["workflow_1000rpm"] = {"status": "failed", "error": type(exc).__name__}
        violations.append(f"workflow_1000rpm_failed:{type(exc).__name__}")

    summaries = _summarize_stage4_manifests(manifest_dir)
    if summaries["tca_parity"].get("paper_only") is False:
        violations.append("paper_only_false:tca_parity")
    if summaries["tca_parity"].get("live_execution_enabled") is True:
        violations.append("live_execution_enabled_true:tca_parity")
    if summaries["workflow_1000rpm"].get("paper_only_enforced") is False:
        violations.append("paper_only_false:workflow_1000rpm")
    if summaries["workflow_1000rpm"].get("live_execution_enabled") is True:
        violations.append("live_execution_enabled_true:workflow_1000rpm")
    cutoff = str(summaries["persymbol_e2e"].get("prewall_cutoff_iso") or "").strip()
    if cutoff and cutoff[:10] > PREWALL_CUTOFF_MAX_ISO:
        violations.append(f"prewall_cutoff_exceeded:persymbol_e2e:{cutoff}")

    for adr_key in ("adr0040_real_order_e2e", "adr0040_sim_e2e"):
        adr_sum = _as_dict(summaries.get(adr_key))
        if adr_sum.get("present") is True:
            if adr_sum.get("paper_only") is False:
                violations.append(f"paper_only_false:{adr_key}")
            if adr_sum.get("live_execution_enabled") is True:
                violations.append(f"live_execution_enabled_true:{adr_key}")
            unprot = adr_sum.get("unprotected_shares_count")
            if unprot is None or isinstance(unprot, bool) or int(unprot) != 0:
                violations.append(f"unprotected_shares_nonzero:{adr_key}:{unprot}")
            if adr_sum.get("verdict") == "FAIL":
                violations.append(f"verdict_fail:{adr_key}")

    pb_sum = _as_dict(summaries.get("persymbol_mtf_playback_quality"))
    if pb_sum.get("present") is True:
        pb_cutoff = str(pb_sum.get("prewall_cutoff_iso") or "").strip()
        if pb_cutoff and pb_cutoff[:10] > PREWALL_CUTOFF_MAX_ISO:
            violations.append(f"prewall_cutoff_exceeded:persymbol_mtf_playback_quality:{pb_cutoff}")
        if pb_sum.get("strict_causal_pit") is False:
            violations.append("strict_causal_pit_false:persymbol_mtf_playback_quality")
        if pb_sum.get("zero_postwall_data") is False:
            violations.append("zero_postwall_data_false:persymbol_mtf_playback_quality")
        if pb_sum.get("paper_only") is False:
            violations.append("paper_only_false:persymbol_mtf_playback_quality")
        if pb_sum.get("live_execution_enabled") is True:
            violations.append("live_execution_enabled_true:persymbol_mtf_playback_quality")

    status = "failed" if violations else ("warn" if warnings else "ok")
    return {
        "status": status,
        "duration_secs": round(time.monotonic() - t0, 3),
        "violations": violations,
        "warnings": warnings,
        "steps": steps,
        "manifests": summaries,
    }


def _opt_nonneg_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return int(val)
    return None


def _parse_iso_utc_opt(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    return dt.astimezone(UTC)


def _resolve_optuna_sqlite_path(
    optuna_doc: Mapping[str, Any],
    *,
    extra_env: Mapping[str, str] | None = None,
) -> Path | None:
    raw_path = str(optuna_doc.get("storage_path") or "").strip()
    if raw_path:
        cand = Path(raw_path)
        return cand.resolve() if cand.is_file() else None
    raw_url = str(optuna_doc.get("storage_url") or "").strip()
    if raw_url:
        if raw_url.startswith("sqlite:///"):
            tail = raw_url[len("sqlite:///") :]
            if tail and tail != ":memory:":
                cand = Path(tail)
                return cand.resolve() if cand.is_file() else None
        return None
    if (
        extra_env
        and str(optuna_doc.get("storage") or "").strip().lower() != "in_memory"
        and str(optuna_doc.get("study_name") or "").strip()
    ):
        env_url = str(extra_env.get("TIER0_OPTUNA_STORAGE") or "").strip()
        if env_url.startswith("sqlite:///"):
            tail = env_url[len("sqlite:///") :]
            if tail and tail != ":memory:":
                cand = Path(tail)
                if cand.is_file():
                    return cand.resolve()
    return None


def _try_query_sqlite_complete_trial_ids(
    db_path: Path,
    *,
    study_name: str | None = None,
) -> dict[str, set[int]] | None:
    """Read exact COMPLETE trial IDs per (storage, study_name), returning None on query error."""
    out: dict[str, set[int]] = {}
    try:
        resolved = db_path.resolve()
        if not resolved.is_file():
            return None
        file_size = resolved.stat().st_size
    except OSError:
        return None
    try:
        con = sqlite3.Connection(f"file:{resolved}?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    try:
        if study_name:
            rows = con.execute(
                "SELECT s.study_name, t.trial_id "
                "FROM trials t JOIN studies s ON s.study_id = t.study_id "
                "WHERE UPPER(CAST(t.state AS TEXT)) = 'COMPLETE' AND s.study_name = ?",
                (study_name,),
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT s.study_name, t.trial_id "
                "FROM trials t JOIN studies s ON s.study_id = t.study_id "
                "WHERE UPPER(CAST(t.state AS TEXT)) = 'COMPLETE'"
            ).fetchall()
        for sname, tid in rows:
            if isinstance(sname, str) and isinstance(tid, int) and not isinstance(tid, bool):
                key = f"{resolved}::{sname}"
                out.setdefault(key, set()).add(int(tid))
    except sqlite3.Error:
        if file_size == 0:
            return {}
        return None
    finally:
        con.close()
    return out


def _query_sqlite_complete_trial_ids(
    db_path: Path,
    *,
    study_name: str | None = None,
) -> dict[str, set[int]]:
    """Read exact COMPLETE trial IDs per (storage, study_name) from an Optuna SQLite DB."""
    return _try_query_sqlite_complete_trial_ids(db_path, study_name=study_name) or {}


def _sanitize_storage_locator(raw: Any) -> str:
    """Strip any URL credentials/userinfo/query secrets before persisting to status manifests."""
    tok = str(raw or "").strip()
    if not tok or "://" not in tok:
        return tok
    try:
        parts = urllib.parse.urlsplit(tok)
        if (
            parts.username is None
            and parts.password is None
            and "@" not in parts.netloc
            and not parts.query
            and not parts.fragment
        ):
            return tok
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"{host}:{parts.port}" if parts.port is not None else host
        return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except ValueError:
        scheme, rest = tok.split("://", 1)
        rest = rest.split("?", 1)[0].split("#", 1)[0]
        if "/" in rest:
            authority, path_tail = rest.split("/", 1)
            path = f"/{path_tail}"
        else:
            authority, path = rest, ""
        if "@" in authority:
            authority = authority.rsplit("@", 1)[1]
        return f"{scheme}://{authority}{path}"


def _split_study_key(raw_key: str) -> tuple[str, str | None]:
    """Split ``<storage>::<study_name>`` safely without breaking IPv6 ``[::]`` host literals."""
    idx = raw_key.rfind("::")
    if idx < 0:
        return raw_key, None
    storage_part = raw_key[:idx]
    study_part = raw_key[idx + 2 :]
    if "[" in storage_part and "]" not in storage_part and "]" in study_part:
        return raw_key, None
    return storage_part, study_part


def _sanitize_study_key(raw_key: str) -> str:
    storage_part, study_part = _split_study_key(raw_key)
    clean_storage = _sanitize_storage_locator(storage_part)
    if study_part is None:
        return clean_storage
    return f"{clean_storage}::{study_part}"


def _study_identity_key(optuna_doc: Mapping[str, Any], default_key: str) -> str:
    sqlite_p = _resolve_optuna_sqlite_path(optuna_doc)
    storage = (
        str(sqlite_p)
        if sqlite_p is not None
        else _sanitize_storage_locator(
            optuna_doc.get("storage_path") or optuna_doc.get("storage_url") or ""
        )
    )
    sname = str(optuna_doc.get("study_name") or "").strip()
    if storage or sname:
        return f"{storage}::{sname}"
    return default_key


def _extract_manifest_trial_count(optuna_doc: Mapping[str, Any], keys: tuple[str, ...]) -> int:
    for key in keys:
        if key in optuna_doc:
            val = _opt_nonneg_int(optuna_doc.get(key))
            if val is not None:
                return val
    return 0


def _extract_verified_complete_trial_count(optuna_doc: Mapping[str, Any]) -> int | None:
    """Extract ONLY verified COMPLETE trial count from manifest optuna block (no FAIL/PRUNED)."""
    for key in ("complete_trials", "trials_completed"):
        if key in optuna_doc:
            val = _opt_nonneg_int(optuna_doc.get(key))
            if val is not None:
                return val
    for states_key in ("trial_states", "state_counts"):
        states_map = optuna_doc.get(states_key)
        if isinstance(states_map, Mapping):
            for k, v in states_map.items():
                if str(k).strip().upper() == "COMPLETE":
                    val = _opt_nonneg_int(v)
                    if val is not None:
                        return val
            return 0
    raw_trials = optuna_doc.get("trials")
    if isinstance(raw_trials, list):
        return sum(
            1
            for item in raw_trials
            if isinstance(item, Mapping)
            and str(item.get("state") or "").strip().upper() == "COMPLETE"
        )
    total = _opt_nonneg_int(optuna_doc.get("trials_total"))
    if total is not None and any(
        k in optuna_doc for k in ("failed_trials", "pruned_trials", "non_complete_trials")
    ):
        failed = _opt_nonneg_int(optuna_doc.get("failed_trials")) or 0
        pruned = _opt_nonneg_int(optuna_doc.get("pruned_trials")) or 0
        non_comp = _opt_nonneg_int(optuna_doc.get("non_complete_trials")) or 0
        return max(0, total - failed - pruned - non_comp)
    return None


def _extract_verified_run_complete_delta(
    stage_doc: Mapping[str, Any], optuna_doc: Mapping[str, Any]
) -> int | None:
    """Return explicit verified COMPLETE trials completed during the current run, if reported.

    Ignores manifest-level ``complete_trials_this_run`` / ``trials_completed_this_run`` when
    ``stage_doc["manifest_updated"] is False`` so a byte-identical/stale prior manifest never
    caps genuine current-run SQLite completions.
    """
    explicit_stage = _opt_nonneg_int(stage_doc.get("trials_completed"))
    explicit_manifest: int | None = None
    if stage_doc.get("manifest_updated") is not False:
        for key in ("complete_trials_this_run", "trials_completed_this_run"):
            if key in optuna_doc:
                val = _opt_nonneg_int(optuna_doc.get(key))
                if val is not None:
                    explicit_manifest = val
                    break
    if explicit_stage is not None and explicit_manifest is not None:
        return min(explicit_stage, explicit_manifest)
    if explicit_stage is not None:
        return explicit_stage
    return explicit_manifest


def _snapshot_optuna_complete_baselines(
    manifest_dir: Path,
    tracking_env: Mapping[str, str] | None = None,
) -> dict[str, set[int]]:
    """Capture pre-run COMPLETE trial IDs for all discoverable local Optuna SQLite DBs."""
    candidates: set[Path] = set()
    if tracking_env:
        raw_storage = str(tracking_env.get("TIER0_OPTUNA_STORAGE") or "").strip()
        if raw_storage.startswith("sqlite:///"):
            tail = raw_storage[len("sqlite:///") :]
            if tail and tail != ":memory:":
                p = Path(tail)
                if p.is_file():
                    candidates.add(p.resolve())
    for fname in (
        "compounding_self_reflection_manifest.json",
        HISTORICAL_CALIBRATION_FILENAME,
        PREWALL_CALIBRATION_FILENAME,
    ):
        doc = _read_json_optional(manifest_dir / fname)
        if isinstance(doc, Mapping):
            opt_p = _resolve_optuna_sqlite_path(_as_dict(doc.get("optuna")))
            if opt_p is not None:
                candidates.add(opt_p)
    if manifest_dir.is_dir():
        for pattern in ("*.sqlite3", "*.db"):
            for p in manifest_dir.glob(pattern):
                if p.is_file():
                    candidates.add(p.resolve())
    merged: dict[str, set[int]] = {}
    for db_p in sorted(candidates):
        queried = _try_query_sqlite_complete_trial_ids(db_p)
        if queried is None:
            continue
        for skey, ids in queried.items():
            merged.setdefault(_sanitize_study_key(skey), set()).update(ids)
    return merged


def _normalize_ledger_identity(raw_path: Any) -> str:
    tok = str(raw_path or "").strip()
    if not tok:
        return ""
    return os.path.normpath(tok)


def _extract_prewall_ledger_k(
    early_tuning_doc: Mapping[str, Any] | None,
    refl_doc: Mapping[str, Any] | None,
    *,
    prev_ledger_k: int | None = None,
    prev_ledger_path: str | None = None,
) -> tuple[int | None, str | None]:
    """Read committed ``trial_ledger.cumulative_trials_total`` with ledger identity verification.

    Ignores uncommitted/offline projections where ``ledger_appended`` is not literally ``True``,
    never carries forward an unbound prior ``K`` lacking ``ledger_path``, and applies the monotone
    floor strictly when both prior and current non-empty bound ``ledger_path`` identities match.
    """
    expected_path = _normalize_ledger_identity(prev_ledger_path)
    verified_prev_k = prev_ledger_k if expected_path else None
    verified_prev_path = expected_path or None
    observations: list[tuple[datetime | None, int, str]] = []
    any_trial_ledger_block = False
    for doc in (early_tuning_doc, refl_doc):
        if not isinstance(doc, Mapping):
            continue
        if "trial_ledger" not in doc or not isinstance(doc.get("trial_ledger"), Mapping):
            continue
        any_trial_ledger_block = True
        tl_doc = _as_dict(doc.get("trial_ledger"))
        if tl_doc.get("ledger_appended") is not True:
            continue
        val = _opt_nonneg_int(tl_doc.get("cumulative_trials_total"))
        if val is None:
            continue
        lpath = _normalize_ledger_identity(tl_doc.get("ledger_path"))
        if not lpath:
            continue
        if expected_path and lpath != expected_path:
            continue
        ts = _parse_iso_utc_opt(doc.get("generated_at_utc"))
        observations.append((ts, val, lpath))

    if observations:
        if len(observations) == 1:
            chosen_path = observations[0][2]
        else:
            timestamped = [obs for obs in observations if obs[0] is not None]
            if timestamped:
                best = max(
                    timestamped,
                    key=lambda obs: (obs[0] or datetime.min.replace(tzinfo=UTC), obs[1]),
                )
                chosen_path = best[2]
            else:
                # Without timestamps, combine observations only when ledger identity matches.
                distinct_paths = {obs[2] for obs in observations if obs[2]}
                if len(distinct_paths) > 1:
                    return verified_prev_k, verified_prev_path
                chosen_path = next(iter(distinct_paths))
        same_path_max = max(obs[1] for obs in observations if obs[2] == chosen_path)
        if verified_prev_k is not None and verified_prev_path == chosen_path:
            final_k = max(verified_prev_k, same_path_max)
        else:
            final_k = same_path_max
        return final_k, chosen_path

    if any_trial_ledger_block:
        return verified_prev_k, verified_prev_path

    # Legacy fallback only when neither manifest carries a nested trial_ledger block AND a
    # non-empty bound ledger_path identity is verified (never publish an unbound committed K).
    if isinstance(refl_doc, Mapping) and refl_doc.get("offline") is not True:
        lpath = _normalize_ledger_identity(refl_doc.get("ledger_path"))
        if lpath and (not expected_path or lpath == expected_path):
            for key in ("n_trials_cumulative", "cumulative_trials_total"):
                val = _opt_nonneg_int(refl_doc.get(key))
                if val is not None:
                    if verified_prev_k is not None and verified_prev_path == lpath:
                        final_k = max(verified_prev_k, val)
                    else:
                        final_k = val
                    return final_k, lpath
    return verified_prev_k, verified_prev_path


def _parse_seen_trial_id_map(raw_map: Any) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    if not isinstance(raw_map, Mapping):
        return out
    for skey, raw_ids in raw_map.items():
        if isinstance(raw_ids, (list, set, tuple)):
            norm_key = _sanitize_study_key(str(skey))
            out.setdefault(norm_key, set()).update(
                int(tid) for tid in raw_ids if isinstance(tid, int) and not isinstance(tid, bool)
            )
    return out


def _credit_stage_sqlite_trials(
    *,
    stage_live: bool,
    stage_doc: Mapping[str, Any],
    sqlite_path: Path,
    study_name: str | None,
    explicit_delta: int | None,
    prev_seen_by_study: Mapping[str, set[int]],
    cycle_pre_seen: Mapping[str, set[int]],
    prev_optuna_val: int | None,
    next_stage_pre_seen: Mapping[str, set[int]] | None = None,
    prior_stage_post_seen: Mapping[str, set[int]] | None = None,
) -> tuple[int, dict[str, set[int]], dict[str, set[int]]]:
    """Compute per-stage SQLite COMPLETE trial credits over this stage's own observation interval.

    Returns ``(live_complete_count, credited_ids_by_study, observed_ids_by_study)`` without
    mutating any shared watermark so multi-stage runs targeting the same SQLite study each credit
    their own ``(pre_ids -> post_ids)`` interval and deduplicate cleanly by trial ID union.

    ``prior_stage_post_seen`` is strictly separate from a verified pre-run baseline: it is only
    used as a lower bound when allocating a verified ``explicit_delta`` under an unverified
    pre-run read, never to credit unverified cumulative-only observations.
    """
    live_map = {
        _sanitize_study_key(k): v
        for k, v in _query_sqlite_complete_trial_ids(sqlite_path, study_name=study_name).items()
    }
    live_complete_count = sum(len(ids) for ids in live_map.values())
    stage_pre_map = _parse_seen_trial_id_map(stage_doc.get("pre_run_complete_trials_by_study"))
    stage_post_map = _parse_seen_trial_id_map(stage_doc.get("post_run_complete_trials_by_study"))
    unverified_baseline = stage_doc.get("sqlite_baseline_verified") is False
    unverified_studies = {
        _sanitize_study_key(str(k))
        for k in (stage_doc.get("unverified_baseline_studies") or ())
        if isinstance(k, str) and k.strip()
    }

    credited_by_study: dict[str, set[int]] = {}
    observed_by_study: dict[str, set[int]] = {}
    remaining_explicit = explicit_delta
    all_skeys = sorted(set(live_map) | set(stage_post_map))
    for skey in all_skeys:
        live_ids = live_map.get(skey, set())
        had_prev_key = skey in prev_seen_by_study
        had_stage_pre_key = skey in stage_pre_map
        had_pre_run_key = had_stage_pre_key or (skey in cycle_pre_seen)
        had_prior_stage_key = prior_stage_post_seen is not None and skey in prior_stage_post_seen
        pre_ids = (
            prev_seen_by_study.get(skey, set())
            | cycle_pre_seen.get(skey, set())
            | stage_pre_map.get(skey, set())
        )
        prior_post_ids = (
            prior_stage_post_seen.get(skey, set()) if prior_stage_post_seen is not None else set()
        )
        if skey in stage_post_map:
            post_ids = stage_post_map[skey]
        elif (
            next_stage_pre_seen is not None
            and skey in next_stage_pre_seen
            and pre_ids <= next_stage_pre_seen[skey] <= live_ids
        ):
            post_ids = next_stage_pre_seen[skey]
        else:
            post_ids = live_ids
        observed_by_study[skey] = pre_ids | prior_post_ids | post_ids | live_ids
        is_unverified = (
            unverified_baseline
            or (skey in unverified_studies)
            or (had_prior_stage_key and not had_stage_pre_key)
        )
        if stage_live and explicit_delta != 0:
            if is_unverified:
                if remaining_explicit is not None:
                    lower_bound_ids = pre_ids | prior_post_ids
                    ordered_candidates = (
                        sorted(post_ids - lower_bound_ids)
                        if (had_prev_key or had_pre_run_key or had_prior_stage_key)
                        else sorted(post_ids)
                    )
                    credit = min(len(ordered_candidates), remaining_explicit)
                    chosen = set(ordered_candidates[:credit])
                    remaining_explicit -= credit
                    if chosen:
                        credited_by_study.setdefault(skey, set()).update(chosen)
                # Else: stage's own pre-run SQLite read failed/was unverified and it reported no
                # verified current-run explicit delta; record post_ids as watermark (+0 credit) so
                # pre-stage external completions are never misattributed to this stage.
            elif had_prev_key or had_pre_run_key:
                new_ids = sorted(post_ids - pre_ids)
                if remaining_explicit is not None:
                    credit = min(len(new_ids), remaining_explicit)
                    chosen = set(new_ids[:credit])
                    remaining_explicit -= credit
                else:
                    chosen = set(new_ids)
                if chosen:
                    credited_by_study.setdefault(skey, set()).update(chosen)
            elif remaining_explicit is not None:
                ordered_post = sorted(post_ids)
                credit = min(len(ordered_post), remaining_explicit)
                chosen = set(ordered_post[:credit])
                remaining_explicit -= credit
                if chosen:
                    credited_by_study.setdefault(skey, set()).update(chosen)
            elif prev_optuna_val is None:
                new_set = post_ids - pre_ids
                if new_set:
                    credited_by_study.setdefault(skey, set()).update(new_set)
            # Else: newly discovered SQLite store without verified pre-run baseline;
            # initialize as baseline watermark (+0 now) so the next genuine +1 adds +1.
    return live_complete_count, credited_by_study, observed_by_study


def _compute_compounding_totals(
    *,
    manifest_dir: Path,
    prev_status: Mapping[str, Any] | None,
    stage_1: Mapping[str, Any],
    stage_2: Mapping[str, Any],
    stage_3: Mapping[str, Any],
    stage_4: Mapping[str, Any] | None = None,
    tracking_meta: Mapping[str, Any] | None = None,
    pre_run_seen_by_study: Mapping[str, set[int]] | None = None,
) -> dict[str, Any]:
    prev_totals = (
        _as_dict(prev_status.get("compounding_totals")) if isinstance(prev_status, Mapping) else {}
    )
    refl_doc = _read_json_optional(manifest_dir / "compounding_self_reflection_manifest.json")
    hist_doc = _read_json_optional(manifest_dir / HISTORICAL_CALIBRATION_FILENAME)
    prewall_doc = _read_json_optional(manifest_dir / PREWALL_CALIBRATION_FILENAME)
    early_tuning_doc = _read_json_optional(manifest_dir / "early_mover_tuning_manifest.json")

    refl_optuna = _as_dict(refl_doc.get("optuna")) if isinstance(refl_doc, dict) else {}
    primary_cal_doc = hist_doc if hist_doc is not None else prewall_doc
    cal_optuna = (
        _as_dict(primary_cal_doc.get("optuna")) if isinstance(primary_cal_doc, dict) else {}
    )

    prev_seen_by_study = _parse_seen_trial_id_map(
        prev_totals.get("optuna_seen_complete_trials_by_study")
    )
    seen_by_study: dict[str, set[int]] = {k: set(v) for k, v in prev_seen_by_study.items()}
    cycle_pre_seen: dict[str, set[int]] = _parse_seen_trial_id_map(pre_run_seen_by_study)
    stage_2_pre_seen = _parse_seen_trial_id_map(stage_2.get("pre_run_complete_trials_by_study"))

    prev_hw_raw = _as_dict(prev_totals.get("optuna_study_highwater"))
    study_highwater: dict[str, int] = {}
    for skey, raw_n in prev_hw_raw.items():
        parsed_n = _opt_nonneg_int(raw_n)
        if parsed_n is not None:
            norm_k = _sanitize_study_key(str(skey))
            study_highwater[norm_k] = max(study_highwater.get(norm_k, 0), parsed_n)

    prev_optuna_val = _opt_nonneg_int(prev_totals.get("optuna_trials_total"))
    stage_1_live = stage_1.get("status") == "ok" and stage_1.get("mode") != "dry_run"
    stage_2_live = stage_2.get("status") == "ok" and stage_2.get("mode") != "dry_run"

    # Stage 1 trial accounting (strict per-stage SQLite COMPLETE interval dedup when DB exists;
    # preserves explicit 0; honors verified explicit current-run delta on cold heartbeat before
    # uncredited SQLite history; requires per-study pre-run baseline before crediting rotated IDs).
    s1_sqlite = _resolve_optuna_sqlite_path(cal_optuna)
    if (
        s1_sqlite is None
        and str(cal_optuna.get("storage") or "").strip().lower() != "in_memory"
        and stage_1.get("optuna_storage_path")
    ):
        s1_sqlite = _resolve_optuna_sqlite_path(
            {"storage_path": stage_1.get("optuna_storage_path")}
        )
    s1_study_name = str(cal_optuna.get("study_name") or "").strip() or None
    explicit_s1 = _extract_verified_run_complete_delta(stage_1, cal_optuna)
    credited_sqlite_by_study: dict[str, set[int]] = {}
    s1_non_sqlite_trials = 0
    if s1_sqlite is not None:
        cal_trials, s1_credited, s1_observed = _credit_stage_sqlite_trials(
            stage_live=stage_1_live,
            stage_doc=stage_1,
            sqlite_path=s1_sqlite,
            study_name=s1_study_name,
            explicit_delta=explicit_s1,
            prev_seen_by_study=prev_seen_by_study,
            cycle_pre_seen=cycle_pre_seen,
            prev_optuna_val=prev_optuna_val,
            next_stage_pre_seen=stage_2_pre_seen,
        )
        for skey, ids in s1_credited.items():
            credited_sqlite_by_study.setdefault(skey, set()).update(ids)
        for skey, ids in s1_observed.items():
            seen_by_study.setdefault(skey, set()).update(ids)
    else:
        s1_verified = _extract_verified_complete_trial_count(cal_optuna)
        cal_trials = (
            s1_verified
            if s1_verified is not None
            else _extract_manifest_trial_count(cal_optuna, ("n_trials", "trials_total"))
        )
        if stage_1_live:
            if stage_1.get("manifest_updated") is False:
                s1_non_sqlite_trials = 0
            else:
                s1_non_sqlite_trials = explicit_s1 if explicit_s1 is not None else 0

    # Stage 2 trial accounting (strict per-stage SQLite COMPLETE interval dedup when DB exists;
    # honors verified explicit current-run delta on cold heartbeat before uncredited SQLite history;
    # keeps Stage 1's post-run IDs strictly separate from Stage 2's verified pre-run baseline so
    # an unverified Stage-2 pre-read only uses Stage 1's post-IDs to bound a verified explicit
    # delta and credits 0 for cumulative-only manifests; on non-SQLite branches, an unchanged
    # manifest credits strictly 0).
    stage_1_post_seen = (
        _parse_seen_trial_id_map(stage_1.get("post_run_complete_trials_by_study"))
        if stage_1.get("status") not in {"skipped", "dry_run"} and stage_1.get("mode") != "dry_run"
        else {}
    )

    s2_sqlite = _resolve_optuna_sqlite_path(refl_optuna)
    s2_study_name = str(refl_optuna.get("study_name") or "").strip() or None
    s2_study_key = _study_identity_key(refl_optuna, "default_stage2_study")
    prev_s2_study_key = _sanitize_study_key(
        str(prev_totals.get("stage_2_study_key") or "default_stage2_study")
    )
    explicit_s2 = _extract_verified_run_complete_delta(stage_2, refl_optuna)
    s2_non_sqlite_trials = 0

    if s2_sqlite is not None:
        refl_study_trials, s2_credited, s2_observed = _credit_stage_sqlite_trials(
            stage_live=stage_2_live,
            stage_doc=stage_2,
            sqlite_path=s2_sqlite,
            study_name=s2_study_name,
            explicit_delta=explicit_s2,
            prev_seen_by_study=prev_seen_by_study,
            cycle_pre_seen=cycle_pre_seen,
            prev_optuna_val=prev_optuna_val,
            prior_stage_post_seen=stage_1_post_seen,
        )
        for skey, ids in s2_credited.items():
            credited_sqlite_by_study.setdefault(skey, set()).update(ids)
        for skey, ids in s2_observed.items():
            seen_by_study.setdefault(skey, set()).update(ids)
    else:
        s2_verified_complete = _extract_verified_complete_trial_count(refl_optuna)
        refl_snapshot_fallback = _extract_manifest_trial_count(refl_optuna, ("trials_total",))
        refl_study_trials = (
            s2_verified_complete if s2_verified_complete is not None else refl_snapshot_fallback
        )
        prev_s2_study = _opt_nonneg_int(prev_totals.get("stage_2_study_trials_total"))
        if prev_s2_study is not None and prev_s2_study_key not in study_highwater:
            study_highwater[prev_s2_study_key] = prev_s2_study
        pre_run_hw_map = _as_dict(stage_2.get("pre_run_study_highwater"))
        pre_run_s2_hw = _opt_nonneg_int(pre_run_hw_map.get(s2_study_key))
        if pre_run_s2_hw is None:
            pre_run_s2_hw = _opt_nonneg_int(
                refl_optuna.get("prior_complete_trials")
                if "prior_complete_trials" in refl_optuna
                else refl_optuna.get("baseline_complete_trials")
            )
        if stage_2_live:
            if stage_2.get("manifest_updated") is False:
                # Byte-identical / unchanged manifest with no SQLite observation: credit strictly 0.
                s2_non_sqlite_trials = 0
            elif explicit_s2 is not None:
                s2_non_sqlite_trials = explicit_s2
            elif s2_verified_complete is not None:
                if pre_run_s2_hw is not None:
                    baseline_hw = max(study_highwater.get(s2_study_key, 0), pre_run_s2_hw)
                    s2_non_sqlite_trials = max(0, s2_verified_complete - baseline_hw)
                elif s2_study_key in study_highwater:
                    s2_non_sqlite_trials = max(
                        0, s2_verified_complete - study_highwater[s2_study_key]
                    )
                elif prev_optuna_val is None:
                    s2_non_sqlite_trials = s2_verified_complete
                else:
                    # Rotated to an unseen study without pre-run baseline: record baseline now
                    # (+0) so 1 new completion adds +1 instead of crediting historical trials.
                    s2_non_sqlite_trials = 0
            else:
                # Without a usable storage locator AND without verified COMPLETE counts, never
                # credit unverified trials_total (which includes FAIL/PRUNED trials).
                s2_non_sqlite_trials = 0
        if refl_doc is not None and s2_verified_complete is not None:
            study_highwater[s2_study_key] = max(
                study_highwater.get(s2_study_key, 0), s2_verified_complete
            )

    snapshot_trials = refl_study_trials + cal_trials
    sqlite_added_trials = sum(len(ids) for ids in credited_sqlite_by_study.values())
    added_this_cycle = sqlite_added_trials + s1_non_sqlite_trials + s2_non_sqlite_trials
    if prev_optuna_val is not None:
        optuna_trials = prev_optuna_val + added_this_cycle
    elif stage_1_live or stage_2_live:
        optuna_trials = added_this_cycle
    else:
        optuna_trials = snapshot_trials

    early_mover_optuna_trials = (
        _opt_nonneg_int(early_tuning_doc.get("trials_total"))
        if isinstance(early_tuning_doc, dict)
        else None
    )
    prev_ledger_path_raw = prev_totals.get("prewall_ledger_path")
    prev_ledger_path = (
        _normalize_ledger_identity(prev_ledger_path_raw)
        if isinstance(prev_ledger_path_raw, str) and prev_ledger_path_raw.strip()
        else None
    )
    prev_ledger_k = (
        _opt_nonneg_int(prev_totals.get("prewall_ledger_cumulative_k"))
        if prev_ledger_path
        else None
    )
    prewall_ledger_k, prewall_ledger_path = _extract_prewall_ledger_k(
        early_tuning_doc,
        refl_doc,
        prev_ledger_k=prev_ledger_k,
        prev_ledger_path=prev_ledger_path,
    )

    mlflow_logged_now = stage_2.get("status") == "ok" and bool(stage_2.get("mlflow_logged"))
    mlflow_doc = _as_dict(refl_doc.get("mlflow")) if isinstance(refl_doc, dict) else {}
    prev_mlflow_runs = int(prev_totals.get("mlflow_runs_logged") or 0)
    mlflow_runs = (
        prev_mlflow_runs + 1
        if mlflow_logged_now
        else max(prev_mlflow_runs, 1 if mlflow_doc.get("logged") else 0)
    )

    xerj_pushed_now = stage_2.get("status") == "ok" and bool(stage_2.get("xerj_pushed"))
    xerj_doc = _as_dict(refl_doc.get("xerj")) if isinstance(refl_doc, dict) else {}
    prev_xerj = int(prev_totals.get("xerj_lessons_pushed") or 0)
    xerj_pushed = (
        prev_xerj + 1 if xerj_pushed_now else max(prev_xerj, 1 if xerj_doc.get("pushed") else 0)
    )

    prev_cal_runs = int(prev_totals.get("early_mover_calibration_runs") or 0)
    cal_runs = prev_cal_runs + (1 if stage_1.get("status") == "ok" else 0)
    if cal_runs == 0 and (hist_doc is not None or prewall_doc is not None):
        cal_runs = 1

    tca_rows = 0
    tca_info = stage_3.get("manifests", {}).get("tca_calibration", {})
    if isinstance(tca_info, Mapping) and tca_info.get("duckdb_tca_rows") is not None:
        tca_rows = int(tca_info["duckdb_tca_rows"])

    s4_manifests = _as_dict(stage_4.get("manifests")) if isinstance(stage_4, Mapping) else {}
    s4_parity = _as_dict(s4_manifests.get("tca_parity"))
    s4_persym = _as_dict(s4_manifests.get("persymbol_e2e"))
    s4_wf = _as_dict(s4_manifests.get("workflow_1000rpm"))
    track = _as_dict(tracking_meta)

    prev_cycles = int(prev_totals.get("cycles_completed") or 0)
    return {
        "cycles_completed": prev_cycles + 1,
        "optuna_trials_total": optuna_trials,
        "stage_2_study_key": s2_study_key,
        "stage_2_study_trials_total": refl_study_trials,
        "optuna_study_highwater": study_highwater,
        "optuna_seen_complete_trials_by_study": {
            k: sorted(v) for k, v in sorted(seen_by_study.items())
        },
        "early_mover_optuna_trials_total": early_mover_optuna_trials,
        "prewall_ledger_cumulative_k": prewall_ledger_k,
        "prewall_ledger_path": prewall_ledger_path,
        "optuna_storage_configured": bool(track.get("optuna_storage_configured")),
        "mlflow_runs_logged": mlflow_runs,
        "mlflow_tracking_uri_configured": bool(track.get("mlflow_tracking_uri_configured")),
        "mlflow_latest_run_id": mlflow_doc.get("run_id") or prev_totals.get("mlflow_latest_run_id"),
        "xerj_lessons_pushed": xerj_pushed,
        "xerj_latest_id": xerj_doc.get("id") or prev_totals.get("xerj_latest_id"),
        "early_mover_calibration_runs": cal_runs,
        "tca_rows_calibrated": tca_rows,
        "tca_parity_verdict": s4_parity.get("parity_verdict"),
        "tca_parity_reconciled_fills": s4_parity.get("reconciled_fills"),
        "persymbol_unique_symbols": s4_persym.get("unique_symbols_count"),
        "workflow_1000rpm_health": s4_wf.get("manifest_health"),
    }


def run_compounding_iteration(
    *,
    repo_root: Path = REPO_ROOT,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
    data_root: Path | None = None,
    interval_secs: int = DEFAULT_INTERVAL_SECS,
    calibration_trials: int = DEFAULT_CALIBRATION_TRIALS,
    skip_calibration: bool = False,
    skip_reflection: bool = False,
    skip_manifest_refresh: bool = False,
    refresh_persymbol: bool = True,
    dry_run: bool = False,
    probe_services: bool = False,
    subprocess_timeout_secs: int = DEFAULT_SUBPROCESS_TIMEOUT_SECS,
    risk_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
    live_ports: Sequence[int] = FORBIDDEN_LIVE_PORTS,
    proc_net_paths: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Execute one fail-closed compounding cycle and write atomic status manifest."""
    started = _utc_now()
    t0 = time.monotonic()

    risk_sha = verify_risk_kernel_sha256(
        risk_path or (repo_root / "src" / "tier0_sota" / "risk.py")
    )
    verify_paper_only_env(env)
    open_live_ports = verify_zero_live_broker_ports(live_ports, proc_net_paths=proc_net_paths)
    tracking_env, tracking_meta = _resolve_optuna_mlflow_env(env, home_dir=home_dir)
    resolved_data_root = data_root or manifest_dir.parent

    status_path = manifest_dir / STATUS_FILENAME
    lock_path = manifest_dir / LOCK_REL_PATH

    with CompoundingLoopLock(lock_path):
        prev_status = _read_json_optional(status_path)
        iteration = int(prev_status.get("iteration", 0)) + 1 if isinstance(prev_status, dict) else 1
        pre_run_seen_by_study = _snapshot_optuna_complete_baselines(manifest_dir, tracking_env)

        stage_1 = _run_stage_1_calibration(
            repo_root=repo_root,
            manifest_dir=manifest_dir,
            trials=calibration_trials,
            skip_calibration=skip_calibration,
            dry_run=dry_run,
            timeout_secs=subprocess_timeout_secs,
            extra_env=tracking_env,
        )
        stage_2 = _run_stage_2_reflection(
            repo_root=repo_root,
            manifest_dir=manifest_dir,
            skip_reflection=skip_reflection,
            dry_run=dry_run,
            timeout_secs=subprocess_timeout_secs,
            extra_env=tracking_env,
        )
        stage_3 = _run_stage_3_paper_tv_heartbeat(
            manifest_dir=manifest_dir,
            now=_utc_now(),
            probe_services=probe_services,
        )
        stage_4 = _run_stage_4_parity_and_workflow_refresh(
            repo_root=repo_root,
            manifest_dir=manifest_dir,
            data_root=resolved_data_root,
            skip_manifest_refresh=skip_manifest_refresh,
            refresh_persymbol=refresh_persymbol,
            dry_run=dry_run,
            timeout_secs=subprocess_timeout_secs,
            extra_env=tracking_env,
        )

        completed = _utc_now()
        stage_statuses = (
            stage_1["status"],
            stage_2["status"],
            stage_3["status"],
            stage_4["status"],
        )
        if any(s in {"failed", "timeout"} for s in stage_statuses):
            verdict = "FAIL"
        elif any(s == "warn" for s in stage_statuses):
            verdict = "WARN"
        else:
            verdict = "PASS"

        totals = _compute_compounding_totals(
            manifest_dir=manifest_dir,
            prev_status=prev_status,
            stage_1=stage_1,
            stage_2=stage_2,
            stage_3=stage_3,
            stage_4=stage_4,
            tracking_meta=tracking_meta,
            pre_run_seen_by_study=pre_run_seen_by_study,
        )
        next_run = (completed + timedelta(seconds=interval_secs)).isoformat()
        heartbeat: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "iteration": iteration,
            "mode": "once",
            "scheduler_authority": "systemd_timer_and_dagster",
            "dry_run": dry_run,
            "started_at_utc": started.isoformat(),
            "completed_at_utc": completed.isoformat(),
            "duration_secs": round(time.monotonic() - t0, 3),
            "next_scheduled_utc": next_run,
            "interval_secs": interval_secs,
            "overall_verdict": verdict,
            "risk_kernel_sha256": risk_sha,
            "risk_kernel_sha256_ok": risk_sha == EXPECTED_RISK_KERNEL_SHA256,
            "paper_only": True,
            "live_execution_enabled": False,
            "live_ports_open": open_live_ports,
            "upstream_tracking": tracking_meta,
            "venue_posture": {
                "alpaca_venue_profile": stage_3["alpaca_venue_profile"],
                "combined_paper_max_rpm": stage_3["combined_paper_max_rpm"],
                "combined_exit_reserve_rpm": stage_3["combined_exit_reserve_rpm"],
                "alpaca_paper_1000_6000rpm_verified": stage_3["alpaca_paper_1000_6000rpm_verified"],
                "ibkr_venue_profile": "IBKR_PAPER_4002",
                "paper_only": True,
                "live_execution_enabled": False,
            },
            "stages": {
                "stage_1_early_mover_pit_calibration": stage_1,
                "stage_2_dual_flywheel_reflection": stage_2,
                "stage_3_live_paper_tv_heartbeat": stage_3,
                "stage_4_parity_and_workflow_refresh": stage_4,
            },
            "compounding_feedback_summary": _summarize_compounding_feedback(manifest_dir),
            "compounding_totals": totals,
        }
        _atomic_write_json(status_path, heartbeat)
        return heartbeat


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for single-tick upstream-scheduled compounding runs."""
    parser = argparse.ArgumentParser(
        description=(
            "Tier-0 SOTA Single-Tick Compounding Orchestrator (strictly paper-only; "
            "scheduled by native systemd timer + Dagster, zero Python sleep loops)."
        )
    )
    parser.add_argument(
        "--once",
        action="store_true",
        default=True,
        help="Run exactly one fail-closed compounding iteration and exit (only supported mode).",
    )
    parser.add_argument(
        "--interval-secs",
        type=int,
        default=DEFAULT_INTERVAL_SECS,
        help=(
            "Nominal upstream timer cadence in seconds for next_scheduled_utc metadata "
            f"(default: {DEFAULT_INTERVAL_SECS})."
        ),
    )
    parser.add_argument(
        "--calibration-trials",
        type=int,
        default=DEFAULT_CALIBRATION_TRIALS,
        help=(
            "Optuna trial count for Stage 1 PIT calibration "
            f"(default: {DEFAULT_CALIBRATION_TRIALS})."
        ),
    )
    parser.add_argument(
        "--skip-calibration",
        action="store_true",
        help="Skip Stage 1 subprocess execution (still validates existing calibration manifests).",
    )
    parser.add_argument(
        "--skip-reflection",
        action="store_true",
        help="Skip Stage 2 reflection subprocess (still emits Stage 3 heartbeat & status JSON).",
    )
    parser.add_argument(
        "--skip-manifest-refresh",
        action="store_true",
        help="Skip Stage 4 TCA parity, per-symbol, and 1000 RPM workflow manifest refreshes.",
    )
    parser.add_argument(
        "--skip-persymbol-refresh",
        action="store_true",
        help="Skip only the heavy per-symbol E2E manifest build inside Stage 4.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate safety gates & Stage 3/4 summaries without running heavy Stage 1/2/4 jobs.",
    )
    parser.add_argument(
        "--probe-services",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Probe local OpenBB/MLflow/Prometheus/Grafana/OTel/Dagster health endpoints.",
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=DEFAULT_MANIFEST_DIR,
        help=f"Manifest directory (default: {DEFAULT_MANIFEST_DIR}).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help=(
            "Data root for Stage 4 parity/persymbol/workflow refreshes "
            "(defaults to manifest-dir parent)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint executing exactly one fail-closed compounding tick."""
    args = build_arg_parser().parse_args(argv)
    if args.interval_secs < 1:
        raise SystemExit("--interval-secs must be >= 1")
    if args.calibration_trials < 1:
        raise SystemExit("--calibration-trials must be >= 1")

    receipt = run_compounding_iteration(
        manifest_dir=args.manifest_dir,
        data_root=args.data_root,
        interval_secs=args.interval_secs,
        calibration_trials=args.calibration_trials,
        skip_calibration=bool(args.skip_calibration),
        skip_reflection=bool(args.skip_reflection),
        skip_manifest_refresh=bool(args.skip_manifest_refresh),
        refresh_persymbol=not bool(args.skip_persymbol_refresh),
        dry_run=bool(args.dry_run),
        probe_services=bool(args.probe_services) and not bool(args.dry_run),
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if str(receipt["overall_verdict"]) != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
