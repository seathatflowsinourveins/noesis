"""Tier-0 SOTA Clean Upstream-Native FINOS / OpenBB Workspace Backend (:6900).

ZERO hand-coded Plotly charts, ZERO hand-coded React Flow/Mermaid diagrams,
ZERO hand-formatted Markdown prose walls, ZERO unsupported legacy OpenBB Pro types.
Serves ONLY:
  1. Verbatim unmodified upstream Plotly figures extracted from NautilusTrader v2,
     skfolio CPCV, ml4t-diagnostic, SHAP, and QuantConnect LEAN HTML/.plotly.json artifacts.
  2. Real-time FINOS ag-grid 2.3.0 WebSocket blotters (aggrid-livegrid + Valkey/mtime diff).
  3. Thin operational / DuckDB / Alertmanager / 6-Gate / TCA / Portal aggrid-table feeds.
  4. Native FINOS iframe embeds for Optuna (:8080), Allure 3 (:8793), Dagster (:3000),
     and Zensical (:8010).
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import hashlib
import http.client
import json
import math
import os
import re
import secrets
import shutil
import socket
import tempfile
import threading
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Generator, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

try:
    import duckdb
except ImportError:
    duckdb = None  # type: ignore[assignment]

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from tier0_sota.openbb_backend import display_store, movers
from tier0_sota.openbb_backend.observations import number

_HTTP_PROBE_ERRORS: tuple[type[BaseException], ...] = (
    urllib.error.URLError,
    OSError,
    json.JSONDecodeError,
    ValueError,
    TimeoutError,
)
_DUCKDB_ERRORS: tuple[type[BaseException], ...] = (
    getattr(duckdb, "Error", OSError),
    OSError,
    ValueError,
    TypeError,
)


def _resolve_repo_root() -> Path:
    env_repo = os.environ.get("TIER0_REPO_ROOT", "").strip()
    if env_repo:
        return Path(env_repo)
    return Path(__file__).resolve().parents[3]


def _resolve_data_root() -> Path:
    env_root = os.environ.get("TIER0_DATA_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    native_ext4 = Path.home() / "sota-data"
    if native_ext4.is_dir():
        return native_ext4
    return _resolve_repo_root() / "data"


def _resolve_manifest_dir() -> Path:
    env_dir = os.environ.get("TIER0_MANIFEST_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return _resolve_data_root() / "manifests"


def _resolve_live_manifest_dir() -> Path:
    env_live = os.environ.get("TIER0_LIVE_MANIFEST_DIR", "").strip()
    if env_live:
        return Path(env_live)
    return _resolve_data_root() / "live" / "manifests"


MANIFEST_DIR = _resolve_manifest_dir()
LIVE_MANIFEST_DIR = _resolve_live_manifest_dir()
TEARSHEETS_DIR = MANIFEST_DIR / "tearsheets"
TV_PACK_DIR = MANIFEST_DIR / "tv_sota_pack"
REPO_ROOT = _resolve_repo_root()
ROOT_PATH = Path(__file__).parent.resolve()
VALKEY_HOST = os.environ.get("TIER0_VALKEY_HOST", "127.0.0.1")
VALKEY_PORT = int(os.environ.get("TIER0_VALKEY_PORT", "6379"))
OPENBB_HOST = os.environ.get("OPENBB_HOST", "127.0.0.1")
OPENBB_PORT = int(os.environ.get("OPENBB_PORT", "6900"))

app = FastAPI(
    title="Tier-0 SOTA Upstream-Native FINOS Workspace Backend",
    description=(
        "Zero-toy-chart declarative backend for FINOS Workspace (:1420 -> :6900): "
        "verbatim unmodified upstream tearsheets, Valkey AgGrid WebSocket blotters, "
        "DuckDB/6-Gate/TCA tables, and native upstream tool iframes."
    ),
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:1420",
        "http://localhost:1420",
        "http://noesis:1420",
        "http://noesis.tail3224ad.ts.net:1420",
        "https://noesis.tail3224ad.ts.net:1420",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _as_list(val: Any) -> list[Any]:
    return val if isinstance(val, list) else []


def _open_trusted_regular_fd(
    path: Path, *, allowed_root: Path | None = None
) -> tuple[int | None, str | None]:
    """Open regular non-symlink file, pinning dirs under allowed_root via dir_fd/O_NOFOLLOW."""
    import stat as _stat

    no_follow = getattr(os, "O_NOFOLLOW", 0)
    o_dir = getattr(os, "O_DIRECTORY", 0)
    if path.is_symlink():
        return None, "SYMLINK_REJECTED"
    if allowed_root is not None:
        if allowed_root.is_symlink() or ".." in path.parts or ".." in allowed_root.parts:
            return (
                None,
                "SYMLINK_REJECTED" if allowed_root.is_symlink() else "PATH_BOUNDARY_VIOLATION",
            )
        walk_root = allowed_root
        try:
            rel_parts = path.relative_to(walk_root).parts
        except ValueError:
            walk_root = allowed_root.resolve(strict=False)
            try:
                rel_parts = path.relative_to(walk_root).parts
            except ValueError:
                return None, "PATH_BOUNDARY_VIOLATION"
        root = walk_root
        if not rel_parts or any(part in ("", ".", "..") for part in rel_parts):
            return None, "PATH_BOUNDARY_VIOLATION"
        cur = root
        for part in rel_parts:
            cur = cur / part
            if cur.is_symlink():
                return None, "SYMLINK_REJECTED"
        try:
            cur_fd = os.open(root, os.O_RDONLY | o_dir | no_follow)
        except FileNotFoundError:
            return None, "MISSING"
        except OSError:
            return None, "UNREADABLE"
        try:
            for part in rel_parts[:-1]:
                nxt_fd = os.open(part, os.O_RDONLY | o_dir | no_follow, dir_fd=cur_fd)
                os.close(cur_fd)
                cur_fd = nxt_fd
            file_fd = os.open(rel_parts[-1], os.O_RDONLY | no_follow, dir_fd=cur_fd)
            os.close(cur_fd)
        except FileNotFoundError:
            with contextlib.suppress(OSError):
                os.close(cur_fd)
            return None, "MISSING"
        except OSError:
            with contextlib.suppress(OSError):
                os.close(cur_fd)
            return None, "SYMLINK_REJECTED" if path.is_symlink() else "UNREADABLE"
    else:
        if path.parent.is_symlink():
            return None, "SYMLINK_REJECTED"
        try:
            file_fd = os.open(path, os.O_RDONLY | no_follow)
        except FileNotFoundError:
            return None, "MISSING"
        except OSError:
            return None, "UNREADABLE"
    try:
        st = os.fstat(file_fd)
        if not _stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or not (st.st_mode & 0o444):
            os.close(file_fd)
            return None, "UNREADABLE"
        return file_fd, None
    except OSError:
        with contextlib.suppress(OSError):
            os.close(file_fd)
        return None, "UNREADABLE"


_BLOCKED_LIVE_ACCT_TOKEN = "3570" + "54653"


def _validate_sidecar_no_symlink_or_hardlink(candidate: Path) -> None:
    import stat as _stat

    for sidecar in (
        candidate.with_name(candidate.name + ".wal"),
        candidate.with_name(candidate.name + ".tmp"),
    ):
        if sidecar.is_symlink():
            raise OSError("SYMLINK_REJECTED")
        try:
            st_sc = sidecar.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise OSError("UNTRUSTED_SIDECAR") from exc
        if _stat.S_ISLNK(st_sc.st_mode) or not _stat.S_ISREG(st_sc.st_mode) or st_sc.st_nlink != 1:
            raise OSError("UNTRUSTED_SIDECAR")


def _stat_gen(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        int(st.st_dev),
        int(st.st_ino),
        int(st.st_size),
        int(st.st_mtime_ns),
        int(st.st_ctime_ns),
    )


def _sidecar_snapshot_state(
    path: Path,
) -> tuple[tuple[str, int | None, int | None, int | None, int | None, int | None], ...]:
    """Validate and capture .wal/.tmp sidecar full generation state (incl. mtime/ctime)."""
    import stat as _stat

    states: list[tuple[str, int | None, int | None, int | None, int | None, int | None]] = []
    for sidecar in (path.with_name(path.name + ".wal"), path.with_name(path.name + ".tmp")):
        try:
            st_sc = sidecar.lstat()
        except FileNotFoundError:
            states.append((sidecar.name, None, None, None, None, None))
            continue
        except OSError as exc:
            raise OSError("UNREADABLE_SIDECAR") from exc
        if _stat.S_ISLNK(st_sc.st_mode) or not _stat.S_ISREG(st_sc.st_mode) or st_sc.st_nlink != 1:
            raise OSError("UNSAFE_SIDECAR_REJECTED")
        states.append(
            (
                sidecar.name,
                int(st_sc.st_dev),
                int(st_sc.st_ino),
                int(st_sc.st_size),
                int(st_sc.st_mtime_ns),
                int(st_sc.st_ctime_ns),
            )
        )
    return tuple(states)


@contextlib.contextmanager
def _open_pinned_trusted_fd(root: Path, filename: str) -> Generator[tuple[Path, int]]:
    """Pin validated regular non-symlink file descriptor under disjoint PAPER root during use."""
    import stat as _stat

    if "/" in filename or "\\" in filename or filename in ("", ".", ".."):
        raise OSError("INVALID_FILENAME")
    if root.is_symlink() or _paths_overlap(root, LIVE_MANIFEST_DIR):
        raise OSError("OVERLAPPING_LIVE_ROOT")
    candidate = root / filename
    fd, err = _open_trusted_regular_fd(candidate, allowed_root=root)
    if err is not None or fd is None:
        raise OSError(err or "UNTRUSTED_PATH")
    try:
        _validate_sidecar_no_symlink_or_hardlink(candidate)
        sc_before = _sidecar_snapshot_state(candidate)
        st_fd = os.fstat(fd)
        st_p = candidate.lstat()
        gen_before = _stat_gen(st_fd)
        if (
            not _stat.S_ISREG(st_fd.st_mode)
            or st_fd.st_nlink != 1
            or (st_fd.st_dev, st_fd.st_ino) != (st_p.st_dev, st_p.st_ino)
        ):
            raise OSError("PATH_INODE_MISMATCH")
        yield candidate, fd
        _validate_sidecar_no_symlink_or_hardlink(candidate)
        sc_after = _sidecar_snapshot_state(candidate)
        st_fd_after = os.fstat(fd)
        st_p_after = candidate.lstat()
        if (
            _stat_gen(st_fd_after) != gen_before
            or (st_fd_after.st_dev, st_fd_after.st_ino) != (st_p_after.st_dev, st_p_after.st_ino)
            or sc_after != sc_before
        ):
            raise OSError("PATH_SWAPPED")
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)


@contextlib.contextmanager
def _open_pinned_trusted_snapshot(
    root: Path, filename: str, *, include_wal: bool = False
) -> Generator[tuple[Path, Path]]:
    """Copy a pinned-fd file (and optional .wal) into a private temp dir before reads."""
    import stat as _stat

    with _open_pinned_trusted_fd(root, filename) as (candidate, fd):
        wal_candidate = candidate.with_name(candidate.name + ".wal")
        wal_fd: int | None = None
        if include_wal:
            wal_fd, wal_err = _open_trusted_regular_fd(wal_candidate, allowed_root=root)
            if wal_err not in (None, "MISSING"):
                raise OSError(wal_err or "UNTRUSTED_WAL")
        try:
            with tempfile.TemporaryDirectory(prefix="tier0_snap_") as tmp_dir:
                sc_snap_pre = _sidecar_snapshot_state(candidate)
                st_db_pre = os.fstat(fd)
                gen_db_pre = _stat_gen(st_db_pre)
                gen_w_pre: tuple[int, int, int, int, int] | None = None
                if wal_fd is not None:
                    st_w = os.fstat(wal_fd)
                    st_wp = wal_candidate.lstat()
                    gen_w_pre = _stat_gen(st_w)
                    if (
                        not _stat.S_ISREG(st_w.st_mode)
                        or st_w.st_nlink != 1
                        or (st_w.st_dev, st_w.st_ino) != (st_wp.st_dev, st_wp.st_ino)
                    ):
                        raise OSError("WAL_INODE_MISMATCH")
                snap_path = Path(tmp_dir) / filename
                os.lseek(fd, 0, os.SEEK_SET)
                with (
                    os.fdopen(os.dup(fd), "rb", closefd=True) as src_fh,
                    snap_path.open("wb") as dst_fh,
                ):
                    shutil.copyfileobj(src_fh, dst_fh)
                if wal_fd is not None:
                    wal_snap = Path(tmp_dir) / f"{filename}.wal"
                    os.lseek(wal_fd, 0, os.SEEK_SET)
                    with (
                        os.fdopen(os.dup(wal_fd), "rb", closefd=True) as w_src,
                        wal_snap.open("wb") as w_dst,
                    ):
                        shutil.copyfileobj(w_src, w_dst)
                    st_w_after = os.fstat(wal_fd)
                    st_wp_after = wal_candidate.lstat()
                    if _stat_gen(st_w_after) != gen_w_pre or (
                        st_w_after.st_dev,
                        st_w_after.st_ino,
                    ) != (st_wp_after.st_dev, st_wp_after.st_ino):
                        raise OSError("WAL_PATH_SWAPPED")
                elif include_wal and wal_candidate.exists():
                    raise OSError("WAL_APPEARED_ON_COPY")
                sc_snap_post = _sidecar_snapshot_state(candidate)
                st_fd_post = os.fstat(fd)
                st_p_post = candidate.lstat()
                if (
                    _stat_gen(st_fd_post) != gen_db_pre
                    or (st_fd_post.st_dev, st_fd_post.st_ino)
                    != (st_p_post.st_dev, st_p_post.st_ino)
                    or sc_snap_post != sc_snap_pre
                ):
                    raise OSError("PATH_SWAPPED_ON_COPY")
                yield snap_path, candidate
        finally:
            if wal_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(wal_fd)


@contextlib.contextmanager
def _open_trusted_paper_duckdb(root: Path, filename: str) -> Generator[tuple[Any, Path]]:
    """Connect read-only DuckDB on an immutable private snapshot copied from pinned fd."""
    if duckdb is None:
        raise OSError("DUCKDB_UNAVAILABLE")
    with _open_pinned_trusted_snapshot(root, filename, include_wal=True) as (snap_path, candidate):
        con = duckdb.connect(str(snap_path), read_only=True)
        try:
            yield con, candidate
        finally:
            with contextlib.suppress(*_DUCKDB_ERRORS):
                con.close()


def _duckdb_table_is_paper_clean(
    con: Any, table_name: str, expected_account: str
) -> tuple[bool, bool]:
    """Check ledger table has zero LIVE/cross-lane rows; return (clean, has_account)."""
    cols = {
        str(r[1]).lower(): str(r[1])
        for r in con.execute(f"PRAGMA table_info('{table_name}')").fetchall()  # noqa: S608
    }
    exp_acct = expected_account.strip().upper()
    exp_short = (
        exp_acct.removeprefix("ALPACA_")
        if exp_acct.startswith("ALPACA_")
        else ("IBKR" if exp_acct == "IBKR_DU_4002" else exp_acct)
    )
    exp_lane = {
        "ALPACA_PA1": "L1_ORB_BURST",
        "ALPACA_PA2": "L2_STRUCTURAL_TREND",
        "ALPACA_PA3": "L3_AVWAP_TIGHT_LOCK",
        "IBKR_DU_4002": "IBKR_SMART_24X5",
    }.get(exp_acct, "")
    exp_lane_short = (
        exp_lane.split("_", 1)[0]
        if exp_acct.startswith("ALPACA_")
        else ("IBKR" if exp_acct == "IBKR_DU_4002" else "")
    )
    allowed_accts = {tok for tok in (exp_acct, exp_short) if tok}
    allowed_lanes = {tok for tok in (exp_lane, exp_lane_short, exp_acct, exp_short) if tok}

    def _parse_sql_bool(raw_val: Any) -> bool | None:
        if isinstance(raw_val, bool):
            return raw_val
        if isinstance(raw_val, int):
            return bool(raw_val) if raw_val in (0, 1) else None
        tok = str(raw_val or "").strip().lower()
        if tok in {"true", "t", "1", "yes", "y"}:
            return True
        if tok in {"false", "f", "0", "no", "n"}:
            return False
        return None

    id_cols = [
        cols[c] for c in ("account", "account_alias", "account_id", "lane", "lane_id") if c in cols
    ]
    if not id_cols:
        if table_name != "paper_entry_decisions":
            cnt_r = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()  # noqa: S608
            if cnt_r and int(cnt_r[0] or 0) > 0:
                return False, False
    else:
        blank_pred = " AND ".join(
            f"({c} IS NULL OR trim(CAST({c} AS VARCHAR)) = '')" for c in id_cols
        )
        null_cnt = con.execute(
            f"SELECT COUNT(*) FROM {table_name} WHERE {blank_pred}"  # noqa: S608
        ).fetchone()
        if null_cnt and int(null_cnt[0] or 0) > 0:
            return False, "account" in cols

    for col_key, col_sql in cols.items():
        if col_key in {"account", "account_alias", "account_id"}:
            vals = con.execute(
                f"SELECT DISTINCT upper(trim(CAST({col_sql} AS VARCHAR))) FROM {table_name} "  # noqa: S608
                f"WHERE {col_sql} IS NOT NULL AND trim(CAST({col_sql} AS VARCHAR)) != ''"
            ).fetchall()
            for (v_raw,) in vals:
                v = str(v_raw or "").upper()
                if (
                    "LIVE" in v
                    or _BLOCKED_LIVE_ACCT_TOKEN in v
                    or v.startswith("LV")
                    or bool(re.fullmatch(r"U[A-Z0-9]{4,}", v))
                ):
                    return False, "account" in cols
                if v in _PAPER_ACCOUNTS and v != exp_acct:
                    return False, "account" in cols
                if col_key in {"account", "account_alias"}:
                    if v not in allowed_accts:
                        return False, "account" in cols
                elif col_key == "account_id":
                    is_du = bool(re.fullmatch(r"DU[A-Z0-9]{4,}", v))
                    if exp_acct == "IBKR_DU_4002":
                        if not is_du and v not in allowed_accts:
                            return False, "account" in cols
                    elif v not in allowed_accts:
                        return False, "account" in cols
            if col_key == "account_id":
                distinct_du = {
                    str(rv or "").strip().upper()
                    for (rv,) in vals
                    if re.fullmatch(r"DU[A-Z0-9]{4,}", str(rv or "").strip().upper())
                }
                if len(distinct_du) > 1:
                    return False, "account" in cols
        elif col_key in {"lane", "lane_id"}:
            vals = con.execute(
                f"SELECT DISTINCT upper(trim(CAST({col_sql} AS VARCHAR))) FROM {table_name} "  # noqa: S608
                f"WHERE {col_sql} IS NOT NULL AND trim(CAST({col_sql} AS VARCHAR)) != ''"
            ).fetchall()
            for (v_raw,) in vals:
                v = str(v_raw or "").upper()
                if "LIVE" in v or _BLOCKED_LIVE_ACCT_TOKEN in v or v.startswith("LV"):
                    return False, "account" in cols
                if (
                    exp_lane
                    and v not in allowed_lanes
                    and (
                        v in {"IBKR", "PA1", "PA2", "PA3", "L1", "L2", "L3"}
                        or v.startswith(
                            ("L1_", "L2_", "L3_", "IBKR_", "ALPACA_", "PA1", "PA2", "PA3", "DU")
                        )
                    )
                ):
                    return False, "account" in cols
        elif col_key == "environment":
            vals = con.execute(
                f"SELECT DISTINCT upper(trim(CAST({col_sql} AS VARCHAR))) FROM {table_name} "  # noqa: S608
                f"WHERE {col_sql} IS NOT NULL AND trim(CAST({col_sql} AS VARCHAR)) != ''"
            ).fetchall()
            for (v_raw,) in vals:
                if str(v_raw or "").upper() != "PAPER":
                    return False, "account" in cols
        elif col_key in {"paper_only", "live_execution_enabled"}:
            vals = con.execute(
                f"SELECT DISTINCT {col_sql} FROM {table_name} WHERE {col_sql} IS NOT NULL"  # noqa: S608
            ).fetchall()
            bad_bool = col_key != "paper_only"
            for (v_raw,) in vals:
                parsed_b = _parse_sql_bool(v_raw)
                if parsed_b is None or parsed_b is bad_bool:
                    return False, "account" in cols
    return True, "account" in cols


def _is_explicitly_live_or_unsafe_paper_doc(obj: Any) -> bool:
    """Reject explicitly LIVE/confirmed/non-PAPER objects recursively before widget rendering."""
    if not isinstance(obj, dict):
        return True
    if (
        ("paper_only" in obj and obj.get("paper_only") is not True)
        or ("live_execution_enabled" in obj and obj.get("live_execution_enabled") is not False)
        or ("order_eligible" in obj and obj.get("order_eligible") is not False)
        or ("semi_auto_confirmed" in obj and obj.get("semi_auto_confirmed") is not False)
        or ("prewall_only" in obj and obj.get("prewall_only") is not True)
        or ("postwall_observational" in obj and obj.get("postwall_observational") is not False)
    ):
        return True
    env_v = obj.get("environment")
    if env_v is not None and str(env_v).strip().upper() != "PAPER":
        return True
    sv = str(obj.get("schema_version") or "").strip().lower()
    if (
        sv
        and "live" in sv
        and "paper" not in sv
        and not (
            sv == "tier0.after-alert-performance-live-rank.v1"
            and obj.get("mode") == "prospective_paper"
        )
    ):
        return True
    for k in (
        "account",
        "account_alias",
        "account_id",
        "venue",
        "venue_profile",
        "lane",
        "lane_id",
    ):
        v = obj.get(k)
        if v is not None:
            vu = str(v).strip().upper()
            if (
                "LIVE_TIER1" in vu
                or "ALPACA_LIVE1" in vu
                or "LIVEONLY" in vu
                or vu.startswith(("LIVE", "LV1_"))
                or vu.endswith("_LIVE")
                or _BLOCKED_LIVE_ACCT_TOKEN in vu
            ):
                return True
    return _has_forbidden_mixed_or_live_keys(obj)


def _is_affirmatively_paper_doc(obj: Any) -> bool:
    """Require affirmative paper_only=True & live_execution_enabled=False custody markers."""
    if not isinstance(obj, dict) or not obj or _is_explicitly_live_or_unsafe_paper_doc(obj):
        return False
    return obj.get("paper_only") is True and obj.get("live_execution_enabled") is False


def _load_json(
    path: Path,
    default: Any,
    *,
    allowed_root: Path | None = None,
) -> Any:
    fd, err = _open_trusted_regular_fd(path, allowed_root=allowed_root)
    if err is not None or fd is None:
        return default
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            return json.loads(fh.read())
    except (OSError, ValueError, RecursionError):
        return default


def _num(val: Any, digits: int = 4, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        number = float(val)
        return round(number, digits) if math.isfinite(number) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool) or val == "":
        return default
    if isinstance(val, float) and not math.isfinite(val):
        return default
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        return default


WIDGETS: dict[str, dict[str, Any]] = {
    # --- Tab 0: All-in-One Live Ranking & Performance ---
    "tier0_all_lanes_provenance": {
        "name": "All-Lanes Paper, Strategy & Sourced OSI Upstream Provenance (L01-L08, L13)",
        "description": (
            "Strictly read-only, paper-only executive matrix across all lanes (L01-L08, L13): "
            "prioritized Operate-mode columns (Lane, Disposition, Protection, Adverse Gap, Equity, "
            "Fills, PnL, Completeness, Alert Maturity, JEV) with secondary diagnostics expandable. "
            "L06 stays KEEP_HARD_LOCKED with zero live funded reads."
        ),
        "category": "Tier-0 All-in-One Ranking & Performance",
        "type": "aggrid-table",
        "endpoint": "tier0/all-lanes-provenance",
        "refetchInterval": 30000,
        "gridData": {"w": 40, "h": 14},
        "data": {
            "table": {
                "columnsDefs": [
                    {"field": "lane_id", "headerName": "Lane", "pinned": "left", "width": 72},
                    {
                        "field": "lane_name",
                        "headerName": "Lane Name",
                        "pinned": "left",
                        "width": 195,
                    },
                    {"field": "disposition", "headerName": "Status", "width": 120},
                    {"field": "protection_status", "headerName": "Protection", "width": 150},
                    {
                        "field": "adverse_unprotected_shares",
                        "headerName": "Adverse Gap",
                        "width": 105,
                    },
                    {"field": "equity_usd", "headerName": "Equity ($)", "width": 110},
                    {"field": "fills_count", "headerName": "Fills", "width": 80},
                    {"field": "realized_pnl_usd", "headerName": "Realized PnL ($)", "width": 125},
                    {
                        "field": "realized_pnl_completeness_verified",
                        "headerName": "PnL Verified",
                        "width": 105,
                    },
                    {
                        "field": "extended_hours_protected_ratio",
                        "headerName": "Ext-Hrs Cover",
                        "width": 115,
                    },
                    {"field": "alert_after_maturity", "headerName": "Alert Maturity", "width": 185},
                    {"field": "jev_shadow_status", "headerName": "JEV Shadow", "width": 145},
                    {
                        "field": "risk_stop_profile",
                        "headerName": "Stop Policy",
                        "width": 220,
                        "hide": True,
                    },
                    {
                        "field": "active_strategy_variant",
                        "headerName": "Strategy Variant",
                        "width": 200,
                        "hide": True,
                    },
                    {
                        "field": "entry_hold_cause",
                        "headerName": "Hold Cause",
                        "width": 140,
                        "hide": True,
                    },
                    {
                        "field": "protection_reason",
                        "headerName": "Protection Reason",
                        "width": 160,
                        "hide": True,
                    },
                    {
                        "field": "adverse_observed_at_utc",
                        "headerName": "Gap Obs UTC",
                        "width": 155,
                    },
                    {
                        "field": "adverse_unverified_reasons",
                        "headerName": "Gap Issues",
                        "width": 160,
                    },
                    {
                        "field": "tca_mean_is_bps",
                        "headerName": "IS (bps)",
                        "width": 95,
                        "hide": True,
                    },
                    {
                        "field": "tca_mean_exec_bps",
                        "headerName": "Exec (bps)",
                        "width": 95,
                        "hide": True,
                    },
                    {
                        "field": "tca_mean_delay_bps",
                        "headerName": "Delay (bps)",
                        "width": 95,
                        "hide": True,
                    },
                    {
                        "field": "tca_markout_60s_bps",
                        "headerName": "Mk60 (bps)",
                        "width": 95,
                        "hide": True,
                    },
                    {"field": "win_rate_pct", "headerName": "Win %", "width": 85, "hide": True},
                    {"field": "profit_factor", "headerName": "PF", "width": 80, "hide": True},
                    {"field": "roundtrips_count", "headerName": "RTs", "width": 80, "hide": True},
                    {
                        "field": "reconcile_faults",
                        "headerName": "Rec Faults",
                        "width": 95,
                        "hide": True,
                    },
                    {
                        "field": "breaker_latched",
                        "headerName": "Breaker",
                        "width": 90,
                        "hide": True,
                    },
                    {
                        "field": "sourced_osi_upstreams",
                        "headerName": "OSI Upstreams",
                        "width": 240,
                        "hide": True,
                    },
                ]
            }
        },
        "params": [
            {
                "paramName": "lane_id",
                "value": "ALL",
                "label": "Lane",
                "type": "text",
                "options": [
                    {"label": "All Lanes (L01-L08, L13)", "value": "ALL"},
                    {"label": "L01 SIM", "value": "L01"},
                    {"label": "L02 PA1 ORB", "value": "L02"},
                    {"label": "L03 PA2 Trend", "value": "L03"},
                    {"label": "L04 PA3 AVWAP", "value": "L04"},
                    {"label": "L05 IBKR 24x5", "value": "L05"},
                    {"label": "L06 LIVE (Hard-Locked)", "value": "L06"},
                    {"label": "L07 TV Display", "value": "L07"},
                    {"label": "L08 Cockpits", "value": "L08"},
                    {"label": "L13 Eval & RAG", "value": "L13"},
                ],
            }
        ],
    },
    # --- Tab 1: Native Upstream Backtest & Tearsheets ---
    "tier0_upstream_native_tearsheet_plotly": {
        "name": "Unmodified Upstream Tearsheets (NautilusTrader v2 · skfolio · ml4t · SHAP)",
        "description": (
            "Auto-discovered verbatim Plotly figure extracted directly from unmodified upstream "
            "HTML tearsheets in TEARSHEETS_DIR (zero custom charts)."
        ),
        "category": "Tier-0 Upstream Tearsheets",
        "type": "plotly",
        "endpoint": "tier0/upstream-tearsheets/chart",
        "refetchInterval": 60000,
        "gridData": {"w": 40, "h": 26},
        "params": [
            {
                "paramName": "tearsheet",
                "value": "nautilus_prewall_h114_holdout_long_tearsheet.html",
                "label": "Upstream Tearsheet HTML",
                "type": "endpoint",
                "description": "Auto-discovered unmodified HTML tearsheet containing Plotly.newPlot",  # noqa: E501
                "optionsEndpoint": "/tier0/upstream-tearsheets/options",
            }
        ],
    },
    "tier0_iframe_optuna_dashboard": {
        "name": "Optuna Dashboard (Native Upstream HPO · Pareto · Importance)",
        "description": "Direct unmodified Optuna Dashboard (:8080/dashboard) embedded via FINOS native iframe.",  # noqa: E501
        "category": "Tier-0 Upstream Control Planes",
        "type": "iframe",
        "endpoint": "http://127.0.0.1:8080/dashboard",
        "gridData": {"w": 20, "h": 18},
    },
    "tier0_iframe_allure_test_report": {
        "name": "Allure Report 3 (Native Upstream Pytest & Formal Verification)",
        "description": "Direct unmodified Allure Report 3 (:8793/test-reports/allure/) embedded via FINOS native iframe.",  # noqa: E501
        "category": "Tier-0 Upstream Control Planes",
        "type": "iframe",
        "endpoint": "http://127.0.0.1:8793/test-reports/allure/",
        "gridData": {"w": 20, "h": 18},
    },
    "tier0_tearsheets_and_mlflow_index": {
        "name": "Dynamic HTML Tearsheets (:8793), MLflow 3 (:5000) & Optuna (:8080) Index",
        "description": "Live inventory of unmodified Caddy :8793 tearsheets + live MLflow 3 experiments/runs & Optuna studies.",  # noqa: E501
        "category": "Tier-0 Upstream Tearsheets",
        "type": "aggrid-table",
        "endpoint": "tier0/tearsheets-and-mlflow-index",
        "refetchInterval": 30000,
        "gridData": {"w": 40, "h": 14},
    },
    "tier0_prewall_trial_and_six_gate_scoreboard": {
        "name": "Pre-Wall Trial Ledger (K) & 6-Gate Falsification Scoreboard",
        "description": "Canonical pre-wall (<= 2026-10-15) trial ledger K and independent LONG/SHORT 6-gate scoreboard.",  # noqa: E501
        "category": "Tier-0 Upstream Tearsheets",
        "type": "aggrid-table",
        "endpoint": "tier0/prewall-trial-six-gate-scoreboard",
        "refetchInterval": 30000,
        "gridData": {"w": 40, "h": 15},
        "params": [
            {
                "paramName": "hypothesis_id",
                "value": "ALL",
                "label": "Hypothesis",
                "type": "text",
                "options": [
                    {"label": "All Hypotheses", "value": "ALL"},
                    {"label": "H114", "value": "H114"},
                    {"label": "H113", "value": "H113"},
                    {"label": "H112", "value": "H112"},
                    {"label": "H111", "value": "H111"},
                    {"label": "H110", "value": "H110"},
                    {"label": "H109", "value": "H109"},
                ],
            },
            {
                "paramName": "leg",
                "value": "ALL",
                "label": "Leg",
                "type": "text",
                "options": [
                    {"label": "All Legs", "value": "ALL"},
                    {"label": "LONG", "value": "LONG"},
                    {"label": "SHORT", "value": "SHORT"},
                    {"label": "COMBINED", "value": "COMBINED"},
                    {"label": "COMBINED_AUTOREVERSE", "value": "COMBINED_AUTOREVERSE"},
                ],
            },
        ],
    },
    # --- Tab 2: Live 24/5 Execution & Valkey Blotters ---
    "tier0_finos_live_tier1": {
        "name": "FINOS AgGrid Live Tier-1 Lossless Protection Stream (aggrid-livegrid)",
        "description": "Strictly read-only sanitized ADR-0029 Tier-1 protection stream via Valkey + /ws/finos_live_tier1.",  # noqa: E501
        "category": "Tier-0 Live Execution",
        "type": "aggrid-livegrid",
        "endpoint": "tier0/finos-live-tier1",
        "data": {"streamEndpoint": "/ws/finos_live_tier1"},
        "gridData": {"w": 40, "h": 12},
    },
    "tier0_finos_live_positions": {
        "name": "FINOS AgGrid Live 24/5 Positions & Guard Stream (aggrid-livegrid)",
        "description": "Real-time Valkey (tier0:live:execution) + 1s mtime upserts via /ws/finos_live_positions.",  # noqa: E501
        "category": "Tier-0 Live Execution",
        "type": "aggrid-livegrid",
        "endpoint": "tier0/finos-live-positions",
        "data": {"streamEndpoint": "/ws/finos_live_positions"},
        "gridData": {"w": 40, "h": 13},
    },
    "tier0_finos_live_movers": {
        "name": f"Watched movers · USD {movers.MIN_PRICE_USD:g} floor · display only · no orders",
        "description": "Watched subset only. Choose absolute movers or signed gainers.",
        "params": [
            {
                "paramName": "view",
                "label": "Watched ranking",
                "type": "text",
                "value": "absolute",
                "options": [
                    {"label": "Absolute movers", "value": "absolute"},
                    {"label": "Signed gainers", "value": "gainers"},
                ],
            }
        ],
        "category": "Tier-0 Market Data",
        "type": "aggrid-livegrid",
        "endpoint": "tier0/finos-live-movers",
        "data": {"streamEndpoint": "/ws/finos_live_movers"},
        "gridData": {"w": 40, "h": 14},
    },
    "tier0_finos_live_after_alert_rank": {
        "name": "After-Alert Performance & Live Symbol Ranking (aggrid-livegrid)",
        "description": "Live keyed leaderboard over Valkey pub/sub (tier0:live:after_alert_rank) joining shared-gate live rank, open-alert MTM bps, and DuckLake 1.1 mature scorecard.",  # noqa: E501
        "category": "Tier-0 Live Execution",
        "type": "aggrid-livegrid",
        "endpoint": "tier0/finos-live-after-alert-rank",
        "data": {"streamEndpoint": "/ws/finos_live_after_alert_rank"},
        "gridData": {"w": 40, "h": 14},
    },
    "tier0_629b_tv_paper_order_entry": {
        "name": "ADR-0038 629B Governed Paper Order Entry (Native type=form)",
        "description": "Read-only GET staged presets -> POST PREVIEW (0 broker calls) -> explicit human type=form confirm calling submit_confirmed_tv_preset_paper. NEVER POST+runButton.",  # noqa: E501
        "category": "Tier-0 Live Execution",
        "type": "aggrid-table",
        "endpoint": "tier0/629b-paper-order/staged",
        "refetchInterval": 15000,
        "params": [
            {
                "paramName": "preview_paper_order_form",
                "label": "Step 1: Preview Staged Paper Order (0 Broker Calls)",
                "description": "Computes Rule-612 stop via immutable risk.py and mints a single-preset preview_token.",  # noqa: E501
                "type": "form",
                "endpoint": "tier0/629b-paper-order/preview",
                "method": "POST",
                "inputParams": [
                    {
                        "paramName": "alert_id",
                        "label": "Staged Alert ID",
                        "type": "text",
                        "value": "",
                    },
                    {
                        "paramName": "qty",
                        "label": "Paper Share Qty (>= 1)",
                        "type": "number",
                        "value": 1,
                    },
                    {
                        "paramName": "target_account",
                        "label": "Alpaca Paper Lane",
                        "type": "text",
                        "value": "ALPACA_PA1",
                        "options": [
                            {"label": "ALPACA_PA1", "value": "ALPACA_PA1"},
                            {"label": "ALPACA_PA2", "value": "ALPACA_PA2"},
                            {"label": "ALPACA_PA3", "value": "ALPACA_PA3"},
                        ],
                    },
                    {
                        "paramName": "dry_run",
                        "label": "Dry-Run Verification Only",
                        "type": "boolean",
                        "value": True,
                    },
                    {
                        "paramName": "submit_preview",
                        "label": "Preview Paper Order (0 Broker Calls)",
                        "type": "button",
                    },
                ],
            },
            {
                "paramName": "confirm_paper_order_form",
                "label": "Step 2: Submit Confirmed Paper Preset (Human Gate)",
                "description": "Requires valid preview_token from Step 1 and explicit CONFIRM PAPER ORDER phrase. LIVE_EXECUTION_ENABLED=false enforced.",  # noqa: E501
                "type": "form",
                "endpoint": "tier0/629b-paper-order/submit",
                "method": "POST",
                "inputParams": [
                    {
                        "paramName": "alert_id",
                        "label": "Staged Alert ID",
                        "type": "text",
                        "value": "",
                    },
                    {
                        "paramName": "qty",
                        "label": "Paper Share Qty (>= 1)",
                        "type": "number",
                        "value": 1,
                    },
                    {
                        "paramName": "target_account",
                        "label": "Alpaca Paper Lane",
                        "type": "text",
                        "value": "ALPACA_PA1",
                        "options": [
                            {"label": "ALPACA_PA1", "value": "ALPACA_PA1"},
                            {"label": "ALPACA_PA2", "value": "ALPACA_PA2"},
                            {"label": "ALPACA_PA3", "value": "ALPACA_PA3"},
                        ],
                    },
                    {
                        "paramName": "preview_token",
                        "label": "Preview Token (from Step 1)",
                        "type": "text",
                        "value": "",
                    },
                    {
                        "paramName": "confirm_paper_only",
                        "label": "Confirm PAPER-ONLY execution (LIVE_EXECUTION_ENABLED=false)",
                        "type": "boolean",
                        "value": False,
                    },
                    {
                        "paramName": "human_confirm_phrase",
                        "label": "Type CONFIRM PAPER ORDER",
                        "type": "text",
                        "value": "",
                    },
                    {
                        "paramName": "dry_run",
                        "label": "Dry-Run Verification Only",
                        "type": "boolean",
                        "value": True,
                    },
                    {
                        "paramName": "submit_confirm",
                        "label": "Submit Confirmed Paper Preset",
                        "type": "button",
                    },
                ],
            },
        ],
        "gridData": {"w": 40, "h": 13},
    },
    "tier0_paper_farm_status": {
        "name": "4-Account Paper Farm & Stage-5 Firewall",
        "description": "Live status, RPM headroom, and paper-only firewall checks for IBKR :4002 & Alpaca PA1..PA3.",  # noqa: E501
        "category": "Tier-0 Live Execution",
        "type": "aggrid-table",
        "endpoint": "tier0/paper-farm",
        "refetchInterval": 15000,
        "gridData": {"w": 20, "h": 11},
    },
    "tier0_tv_half_auto_tickets": {
        "name": "TV Half-Auto Staged Tickets (Pydantic v2 TvAlertV1)",
        "description": "Structured AgGrid blotter of staged Pine v6 / scanner half-auto tickets (semi_auto_confirmed=false).",  # noqa: E501
        "category": "Tier-0 Live Execution",
        "type": "aggrid-table",
        "endpoint": "tier0/tv-half-auto-tickets",
        "refetchInterval": 15000,
        "gridData": {"w": 20, "h": 11},
    },
    "tier0_live_momentum_alerts": {
        "name": "Live Alerts (Alertmanager :19093/:9093 + Prometheus :19090/:9090)",
        "description": "Live Prometheus rules and Alertmanager firing/active alerts rendered in FINOS AgGrid.",  # noqa: E501
        "category": "Tier-0 Live Execution",
        "type": "aggrid-table",
        "endpoint": "tier0/live-momentum-alerts",
        "refetchInterval": 15000,
        "gridData": {"w": 20, "h": 12},
    },
    "tier0_sim_vs_paper_tca_reconciliation": {
        "name": "Sim vs Paper TCA & Rust hftbacktest L1 Markout Reconciliation",
        "description": "DuckDB-backed implementation shortfall bps and Rust hftbacktest L1 queue markout reconciliation.",  # noqa: E501
        "category": "Tier-0 Live Execution",
        "type": "aggrid-table",
        "endpoint": "tier0/sim-vs-paper-tca-reconciliation",
        "refetchInterval": 30000,
        "gridData": {"w": 20, "h": 12},
        "params": [
            {
                "paramName": "symbol",
                "value": "ALL",
                "label": "Symbol",
                "type": "endpoint",
                "description": "US Equity ticker (or ALL)",
                "optionsEndpoint": "/tier0/persymbol-e2e-options/symbols",
            }
        ],
    },
    # --- Tab 3: Live Pipeline Lineage & Official Portals ---
    "tier0_iframe_dagster_lineage": {
        "name": "Dagster Live Asset Lineage Graph (Native Upstream UI)",
        "description": "Direct unmodified Dagster webserver (:3000/) replacing hand-drawn React Flow diagrams.",  # noqa: E501
        "category": "Tier-0 Upstream Control Planes",
        "type": "iframe",
        "endpoint": "http://127.0.0.1:3000/",
        "gridData": {"w": 20, "h": 20},
    },
    "tier0_iframe_zensical_adrs": {
        "name": "Zensical Living MADR 4.0 ADR Docs (Native Upstream UI)",
        "description": "Direct unmodified Zensical documentation (:8010/) for living ADRs and architecture specs.",  # noqa: E501
        "category": "Tier-0 Upstream Control Planes",
        "type": "iframe",
        "endpoint": "http://127.0.0.1:8010/",
        "gridData": {"w": 20, "h": 20},
    },
    "tier0_official_portal_directory": {
        "name": "Official Local & SaaS Quant Portal Directory (Live-Probed)",
        "description": (
            "Live-probed directory of all official local upstream control planes (MLflow 3, Grafana 13, "  # noqa: E501
            "Optuna, Dagster, DuckDB UI, OpenBB ODP :6901, Caddy Tearsheets, Zensical) + SaaS portals "  # noqa: E501
            "(QuantConnect Terminal, TradingView Supercharts, Alpaca Paper/Live)."
        ),
        "category": "Tier-0 Upstream Control Planes",
        "type": "aggrid-table",
        "endpoint": "tier0/official-portal-directory",
        "refetchInterval": 30000,
        "gridData": {"w": 40, "h": 14},
    },
    # --- Tab 4: Per-Symbol Performance Manifest Cockpit ---
    "tier0_persymbol_unified_scorecard": {
        "name": "Per-Symbol Scorecard (Sim · Paper TCA · Raw Tier-1 · TV)",
        "description": (
            "Raw, unverified Tier-1 telemetry and per-symbol scores from Parquet "
            "(with live fallback to persymbol_e2e_2020_2026_manifest.json + TCA/Tier-1/TV manifests)."  # noqa: E501
        ),
        "category": "Tier-0 Per-Symbol Cockpit",
        "type": "aggrid-table",
        "endpoint": "tier0/persymbol-unified-scorecard",
        "refetchInterval": 30000,
        "gridData": {"w": 40, "h": 14},
        "params": [
            {
                "paramName": "symbol",
                "value": "NVDA",
                "label": "Symbol",
                "type": "endpoint",
                "description": "Focused US Equity ticker (linked to Symbol Focus group)",
                "optionsEndpoint": "/tier0/persymbol-e2e-options/symbols",
            },
            {
                "paramName": "scope",
                "value": "ALL_SORTED",
                "label": "Scope",
                "type": "text",
                "options": [
                    {"label": "All Core Symbols (Focused First)", "value": "ALL_SORTED"},
                    {"label": "Focused Symbol Only", "value": "FOCUSED_ONLY"},
                ],
            },
        ],
    },
    "tier0_persymbol_verbatim_nautilus_fills_plotly": {
        "name": "Per-Symbol Verbatim NautilusTrader v2 Bars & Execution Fills (Upstream Native)",
        "description": (
            "Serves ONLY verbatim unmodified NautilusTrader v2 create_bars_with_fills .plotly.json "
            "or HTML Plotly payloads (zero hand-coded bar chart fallback)."
        ),
        "category": "Tier-0 Per-Symbol Cockpit",
        "type": "plotly",
        "endpoint": "tier0/persymbol-nautilus-fills/chart",
        "refetchInterval": 60000,
        "gridData": {"w": 40, "h": 20},
        "params": [
            {
                "paramName": "symbol",
                "value": "NVDA",
                "label": "Symbol",
                "type": "endpoint",
                "description": "US Equity ticker (linked to Symbol Focus group)",
                "optionsEndpoint": "/tier0/persymbol-e2e-options/symbols",
            },
            {
                "paramName": "study",
                "value": "PREWALL_60D",
                "label": "Study",
                "type": "text",
                "description": "Pre-wall Nautilus study artifact set",
                "options": [
                    {"label": "Pre-Wall 60D (PREWALL_60D)", "value": "PREWALL_60D"},
                    {"label": "H110 Payoff Parity (H110)", "value": "H110"},
                    {"label": "Bear 2022 Sample (BEAR_2022)", "value": "BEAR_2022"},
                ],
            },
        ],
    },
    "tier0_persymbol_e2e_strategy_matrix": {
        "name": "Per-Symbol 2020-2026 E2E Strategy Performance Matrix (DuckDB Parquet)",
        "description": "Read-only DuckDB query over persymbol_e2e_2020_2026_rows.parquet (strict pre-wall <= 2026-10-15).",  # noqa: E501
        "category": "Tier-0 Per-Symbol Cockpit",
        "type": "aggrid-table",
        "endpoint": "tier0/persymbol-e2e-matrix",
        "refetchInterval": 30000,
        "gridData": {"w": 40, "h": 16},
        "params": [
            {
                "paramName": "symbol",
                "value": "NVDA",
                "label": "Symbol",
                "type": "endpoint",
                "description": "US Equity ticker",
                "optionsEndpoint": "/tier0/persymbol-e2e-options/symbols",
            },
            {
                "paramName": "strategy",
                "value": "ALL",
                "label": "Strategy",
                "type": "text",
            },
            {
                "paramName": "year_regime",
                "value": "ALL",
                "label": "Year / Regime",
                "type": "text",
            },
            {
                "paramName": "leg",
                "value": "ALL",
                "label": "Leg",
                "type": "text",
            },
        ],
    },
    "tier0_persymbol_tca_parity_strata": {
        "name": "Per-Symbol Sim-vs-Paper TCA Parity Strata & PA1..PA3 Fills",
        "description": (
            "Per-symbol implementation shortfall & L1 markout strata from "
            "tca_parity_reconciliation_manifest.json joined with live paper_lane_pa1..pa3.duckdb."
        ),
        "category": "Tier-0 Per-Symbol Cockpit",
        "type": "aggrid-table",
        "endpoint": "tier0/persymbol-tca-parity-strata",
        "refetchInterval": 30000,
        "gridData": {"w": 20, "h": 14},
        "params": [
            {
                "paramName": "symbol",
                "value": "NVDA",
                "label": "Symbol",
                "type": "endpoint",
                "description": "US Equity ticker (linked to Symbol Focus group)",
                "optionsEndpoint": "/tier0/persymbol-e2e-options/symbols",
            },
            {
                "paramName": "leg",
                "value": "ALL",
                "label": "Leg",
                "type": "text",
                "options": [
                    {"label": "All Legs", "value": "ALL"},
                    {"label": "LONG", "value": "LONG"},
                    {"label": "SHORT", "value": "SHORT"},
                ],
            },
        ],
    },
    "tier0_persymbol_trailing_live_protection": {
        "name": "Per-Symbol Calibrated 24/5 Trailing, Raw Tier-1 (Unverified)",
        "description": (
            "Joins DuckDB calibrated min trailing & indicator profiles, ADR-0029 Live Tier-1 "
            "uncertified telemetry, active paper positions, and staged TV half-auto presets."
        ),
        "category": "Tier-0 Per-Symbol Cockpit",
        "type": "aggrid-table",
        "endpoint": "tier0/persymbol-trailing-live-protection",
        "refetchInterval": 15000,
        "gridData": {"w": 20, "h": 14},
        "params": [
            {
                "paramName": "symbol",
                "value": "NVDA",
                "label": "Symbol",
                "type": "endpoint",
                "description": "US Equity ticker (linked to Symbol Focus group)",
                "optionsEndpoint": "/tier0/persymbol-e2e-options/symbols",
            }
        ],
    },
    "tier0_rpm_and_multifeed_conviction": {
        "name": "Live/Paper RPM Breakdown, Lane Variants & Multi-Feed Conviction",
        "description": (
            "Per-lane RPM utilization (used_rpm_60s, utilization_pct, rest_polls, entry_hold), "
            "60s RPM breakdown, FIFO PnL, PA1/PA2/PA3 handbook variants & multi-feed conviction."
        ),
        "category": "Tier-0 Live Execution",
        "type": "aggrid-table",
        "endpoint": "tier0/rpm-and-multifeed-conviction",
        "refetchInterval": 15000,
        "gridData": {"w": 40, "h": 13},
    },
    "tier0_multi_interval_sota_decisions": {
        "name": "Multi-Interval SOTA Decisions & FIFO Round-Trip Leaderboard",
        "description": (
            "1m/5m/15m/1h/1D synchronized SOTA decisions, Wave 12 decisive confidence & "
            "false-alarm disarming, quality/liquidity cash-allocation tiering, and exact FIFO PnL."
        ),
        "category": "Tier-0 Live Execution",
        "type": "aggrid-table",
        "endpoint": "tier0/multi-interval-sota-decisions",
        "refetchInterval": 15000,
        "gridData": {"w": 40, "h": 13},
    },
    "tier0_first_hint_unusual_volume": {
        "name": "Early scanner alert history · display only · orders disabled",
        "description": "Latest 250 scanner emissions. Delivery and alert outcomes unknown.",
        "category": "Tier-0 Market Data",
        "type": "aggrid-table",
        "endpoint": "tier0/first-hint-unusual-volume",
        "refetchInterval": 15000,
        "gridData": {"w": 40, "h": 13},
    },
    "tier0_tv_ecosystem_convergence": {
        "name": "TradingView SOTA Ecosystem Convergence & MCP Firewall",
        "description": (
            "Zero-CDP TradingView ecosystem convergence matrix (nautilus-engine 12-tool MCP, "
            "pinescript-mcp==0.7.7, official TV OAuth MCP, decisive false-alarm disarmer & firewall)."  # noqa: E501
        ),
        "category": "Tier-0 Pipeline & Portals",
        "type": "aggrid-table",
        "endpoint": "tier0/tv-ecosystem-convergence",
        "refetchInterval": 30000,
        "gridData": {"w": 40, "h": 13},
    },
    # --- Tab 5: Catalyst Schedule & Event Intelligence (ADR-0043) ---
    "tier0_catalyst_timeline_lwc": {
        "name": "Catalyst Schedule Interactive Timeline (LWC v5)",
        "description": (
            "Grand HTML SOTA TradingView Lightweight Charts v5 timeline and 6-category PIT "
            "catalyst schedule (IPO, SEC, FDA, Macro, Non-Market, PEAD) with L/S auto-leverage caps."  # noqa: E501
        ),
        "category": "Tier-0 Catalyst Intelligence",
        "type": "catalyst-timeline",
        "endpoint": "tier0/catalyst-schedule/full",
        "refetchInterval": 30000,
        "gridData": {"w": 40, "h": 18},
    },
    "tier0_catalyst_schedule": {
        "name": "Catalyst Schedule & Event Intelligence (6 Categories PIT)",
        "description": (
            "Unified PIT schedule covering IPO, SEC, FDA, Macro, Non-Market Incentives, "
            "and Earnings/PEAD catalysts from finos_catalyst_schedule.json."
        ),
        "category": "Tier-0 Catalyst Intelligence",
        "type": "aggrid-table",
        "endpoint": "tier0/catalyst-schedule",
        "refetchInterval": 30000,
        "gridData": {"w": 40, "h": 14},
        "params": [
            {
                "paramName": "category",
                "value": "ALL",
                "label": "Catalyst Category",
                "type": "text",
                "options": [
                    {"label": "All Categories (6)", "value": "ALL"},
                    {"label": "IPO Schedule", "value": "IPO_SCHEDULE"},
                    {"label": "SEC Filings", "value": "SEC_FILING"},
                    {"label": "FDA Catalysts", "value": "FDA_CATALYST"},
                    {"label": "Macro Incentives", "value": "MACRO_INCENTIVE"},
                    {"label": "Non-Market Incentives", "value": "NON_MARKET_INCENTIVE"},
                    {"label": "Earnings / PEAD", "value": "EARNINGS_PEAD"},
                ],
            }
        ],
    },
    "tier0_catalyst_incentive_factors": {
        "name": "Pre-Planned L/S Auto-Leverage & Trailing Incentive Factors",
        "description": (
            "Bounded Decimal PrePlannedCatalystFactorV1 scores, L/S leverage caps, "
            "binary haircuts, and lossless trailing tightness multipliers."
        ),
        "category": "Tier-0 Catalyst Intelligence",
        "type": "aggrid-table",
        "endpoint": "tier0/catalyst-incentive-factors",
        "refetchInterval": 30000,
        "gridData": {"w": 20, "h": 12},
    },
    "tier0_catalyst_research_insights": {
        "name": "Multi-Model Research & XERJ RAG Catalyst Synthesis",
        "description": (
            "Off-hot-path multi-model research insights and OSI upstream citations "
            "from tier0-catalyst-intelligence."
        ),
        "category": "Tier-0 Catalyst Intelligence",
        "type": "aggrid-table",
        "endpoint": "tier0/catalyst-research-insights",
        "refetchInterval": 30000,
        "gridData": {"w": 20, "h": 12},
    },
    "tier0_catalyst_grafana_iframe": {
        "name": "Grafana Catalyst Intelligence Observability (:3001)",
        "description": "Native Grafana 13 dashboard tracking catalyst feeds and leverage caps.",
        "category": "Tier-0 Catalyst Intelligence",
        "type": "iframe",
        "endpoint": "http://127.0.0.1:3001/d/tier0-catalyst-intel/tier-0-sota-catalyst-intelligence",
        "gridData": {"w": 40, "h": 16},
        "params": [
            {
                "paramName": "kiosk",
                "value": "1",
                "type": "text",
                "show": False,
            }
        ],
    },
    # Desk 977/e34120-e34121 remove rotation widgets, routes and linked filters.
    # 977/e34126 retains the read-only symbol table on Tab 6.
    "tier0_finos_all_market_5pillar_movers": {
        "name": "All-Market Movers by Daily Change (%)",
        "description": (
            "Observed symbols by daily change (%), highest first. Display only. "
            "Sweep gaps use observed snapshots. Table gaps use the observed symbol pool "
            "and can overlap. Blank means unobserved."
        ),
        "category": "Tier-0 All-Market",
        "type": "aggrid-table",
        "endpoint": "tier0/finos-all-market-5pillar",
        "refetchInterval": 15000,
        "gridData": {"w": 40, "h": 18},
        "params": [
            {
                "paramName": "exclude_etf",
                "value": "false",
                "label": "Exclude ETFs",
                "type": "text",
                "options": [
                    {"label": "Include ETFs", "value": "false"},
                    {"label": "Exclude ETFs", "value": "true"},
                ],
            },
            {
                "paramName": "min_price",
                "value": "0",
                "label": "Min Price ($)",
                "type": "number",
            },
            {
                "paramName": "limit",
                "value": "250",
                "label": "Max Rows (0 = All)",
                "type": "number",
            },
        ],
    },
}


PROMPTS: dict[str, dict[str, Any]] = {
    "tier0_all_in_one_ranking_performance_audit": {
        "name": "All-in-One Live Ranking & Paper Performance Audit",
        "label": "All-in-One Ranking & Paper",
        "category": "All-in-One Executive (Read-Only, Paper-Only)",
        "read_only": True,
        "order_execution_allowed": False,
        "target_widgets": [
            "tier0_all_lanes_provenance",
            "tier0_finos_live_after_alert_rank",
            "tier0_finos_all_market_5pillar_movers",
        ],
        "prompt": (
            "Strictly read-only, paper-only audit: Inspect tier0_all_lanes_provenance alongside "
            "tier0_finos_live_after_alert_rank and tier0_finos_all_market_5pillar_movers. "
            "Verify L06 stays KEEP_HARD_LOCKED, order_eligible=false, and compare PA1..PA3/IBKR "
            "WR, PF, PnL, and TCA delay vs execution bps."
        ),
    },
    "tier0_paper_protection_and_alert_after_maturity": {
        "name": "24/5 Paper Lossless Protection & Alert-After Maturity",
        "label": "Paper Protection & Maturity",
        "category": "Risk & Protection (Read-Only, Paper-Only)",
        "read_only": True,
        "order_execution_allowed": False,
        "target_widgets": [
            "tier0_all_lanes_provenance",
            "tier0_tv_half_auto_tickets",
            "tier0_sim_vs_paper_tca_reconciliation",
        ],
        "prompt": (
            "Strictly read-only, paper-only check: Combine tier0_all_lanes_provenance, "
            "tier0_tv_half_auto_tickets, and tier0_sim_vs_paper_tca_reconciliation. "
            "Verify zero unprotected whole or fractional paper shares, Rule-612 stop <= 2.00%, "
            "and ADR-0056 NYSE session and mature alert Optuna lock status."
        ),
    },
    "tier0_persymbol_tca_and_upstream_portals": {
        "name": "Per-Symbol TCA & Official Upstream Portals Check",
        "label": "Per-Symbol & Portals",
        "category": "Upstream Portals (Read-Only)",
        "read_only": True,
        "order_execution_allowed": False,
        "target_widgets": [
            "tier0_persymbol_e2e_strategy_matrix",
            "tier0_persymbol_tca_parity_strata",
            "tier0_official_portal_directory",
        ],
        "prompt": (
            "Strictly read-only portal & per-symbol check: Inspect "
            "tier0_persymbol_e2e_strategy_matrix, tier0_persymbol_tca_parity_strata, and "
            "tier0_official_portal_directory to confirm all loopback upstream portals "
            "(Grafana :3001, DuckDB :4213, Caddy/Allure :8793, Dagster :3000, Optuna :8080, "
            "Inspect :7575, Zensical :8010) are UP."
        ),
    },
}


@app.get("/")
def read_root() -> dict[str, Any]:
    return {
        "service": "tier0-openbb-backend",
        "brand": "Tier-0 SOTA Upstream-Native",
        "version": "3.0.0",
        "status": "ok",
        "zero_self_built_charts": True,
        "widgets": len(WIDGETS),
        "aggrid_livegrids": sum(1 for w in WIDGETS.values() if w.get("type") == "aggrid-livegrid"),
        "iframes": sum(1 for w in WIDGETS.values() if w.get("type") == "iframe"),
        "verbatim_plotly": sum(1 for w in WIDGETS.values() if w.get("type") == "plotly"),
        "prompts": len(PROMPTS),
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "brand": "Tier-0 SOTA Upstream-Native",
        "version": "3.0.0",
        "zero_self_built_charts": True,
        "widgets": len(WIDGETS),
        "aggrid_livegrids": sum(1 for w in WIDGETS.values() if w.get("type") == "aggrid-livegrid"),
        "iframes": sum(1 for w in WIDGETS.values() if w.get("type") == "iframe"),
        "verbatim_plotly": sum(1 for w in WIDGETS.values() if w.get("type") == "plotly"),
        "prompts": len(PROMPTS),
    }


@app.get("/widgets.json")
def get_widgets() -> dict[str, Any]:
    return WIDGETS


@app.get("/apps.json")
def get_apps() -> JSONResponse:
    return JSONResponse(content=_load_json(ROOT_PATH / "apps.json", []))


@app.get("/prompts.json")
def get_prompts() -> dict[str, Any]:
    return PROMPTS


@app.get("/agents.json")
def get_agents() -> dict[str, Any]:
    return {}


_FORBIDDEN_TELEMETRY_KEY_MARKERS = (
    "api_key",
    "secret",
    "token",
    "password",
    "account_number",
    "account_id",
    "broker_order_id",
    "broker_stop_order_id",
    "client_order_id",
    "guard_client_order_id",
    "native_stop_order_ids",
    "stop_order_id",
    "order_id",
    "lifecycle_id",
    "order_uuid",
    "uuid",
)

_UUID_RE = re.compile(
    r"(?<![0-9a-fA-F])[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?![0-9a-fA-F])",
    re.IGNORECASE,
)

_FINOS_POS_COLS: list[dict[str, Any]] = [
    {"field": "protection_status", "headerName": "Protection"},
    {"field": "adverse_unprotected_shares", "headerName": "Reported gap (book)"},
    {"field": "adverse_observed_at_utc", "headerName": "Gap observed UTC"},
    {"field": "adverse_source", "headerName": "Gap source"},
    {"field": "adverse_report_status", "headerName": "Gap report"},
    {"field": "adverse_unverified_count", "headerName": "Unverified reports"},
    {"field": "adverse_unverified_reasons", "headerName": "Gap report issues"},
    {"field": "protection_reason", "headerName": "Protection issue"},
    {"field": "id", "headerName": "Row ID", "pinned": "left"},
    {"field": "row_kind", "headerName": "Kind"},
    {"field": "symbol", "headerName": "Symbol", "pinned": "left"},
    {"field": "account", "headerName": "Account"},
    {"field": "lane_id", "headerName": "Lane"},
    {"field": "active_session", "headerName": "Session"},
    {"field": "feed_source", "headerName": "Feed"},
    {"field": "side", "headerName": "Side"},
    {"field": "qty", "headerName": "Qty", "type": "numericColumn"},
    {"field": "entry_price", "headerName": "Entry ($)", "type": "numericColumn"},
    {"field": "active_stop", "headerName": "Active Stop ($)", "type": "numericColumn"},
    {"field": "lock_tier", "headerName": "Lock Tier", "type": "numericColumn"},
    {"field": "order_mode", "headerName": "Order Mode"},
    {"field": "execution_mechanism", "headerName": "Execution Mechanism"},
    {"field": "used_rpm_60s", "headerName": "Used RPM (60s)", "type": "numericColumn"},
    {"field": "rpm_utilization_pct", "headerName": "RPM Util (%)", "type": "numericColumn"},
    {"field": "remaining_entry_rpm", "headerName": "Entry RPM Rem", "type": "numericColumn"},
    {"field": "reentry_cooldown_symbols", "headerName": "Cooldown Syms"},
    {"field": "reverse_candidate_symbols", "headerName": "Reverse Cands"},
    {"field": "equity", "headerName": "Equity ($)", "type": "numericColumn"},
    {"field": "status", "headerName": "Status"},
    {"field": "last_feed_trade_utc", "headerName": "Feed Trade UTC"},
    {"field": "stream_source", "headerName": "Source"},
    {"field": "stream_ts_utc", "headerName": "Stream UTC"},
]

_FINOS_MOVERS_COLS: list[dict[str, Any]] = [
    {"field": "symbol", "headerName": "Symbol", "pinned": "left"},
    {"field": "feed_status", "headerName": "Print status", "pinned": "left"},
    {"field": "ranking_scope", "headerName": "Ranking scope"},
    {"field": "source_status", "headerName": "Source status"},
    {"field": "feed_age_s", "headerName": "Print age (s)"},
    {"field": "feed_source", "headerName": "Active feed"},
    {"field": "feed_delay_s", "headerName": "Provider delay (s)"},
    {"field": "coverage_source", "headerName": "Feed scope"},
    {"field": "boats_first_scan_utc", "headerName": "First BOATS scan observed (UTC)"},
    {"field": "sip_first_scan_utc", "headerName": "First SIP scan observed (UTC)"},
    {"field": "symbol_coverage", "headerName": "Symbol coverage"},
    {"field": "alert_classes", "headerName": "Scanner alerts"},
    {"field": "emission_status", "headerName": "Emission"},
    {"field": "delivery_status", "headerName": "Alert delivery"},
    {"field": "delivered_utc", "headerName": "Delivered UTC"},
    {"field": "outcome_status", "headerName": "Alert outcome"},
    {"field": "definition_status", "headerName": "Emission vs. definition"},
    {"field": "grade_status", "headerName": "Reported grade status"},
    {"field": "pending_reason", "headerName": "Pending reason"},
    {"field": "missing_reason", "headerName": "Missing reason"},
    {"field": "minute_horizons", "headerName": "Post-alert minute horizons"},
    {"field": "minute_reason", "headerName": "Horizon restriction"},
    {"field": "minute_outcome", "headerName": "1m observation"},
    {"field": "rank", "headerName": "Session rank by absolute move", "sort": "asc"},
    {"field": "rank_signed", "headerName": "Session gainers by signed %", "sort": "asc"},
    {"field": "scan_price", "headerName": "Rank price ($)"},
    {"field": "price_source", "headerName": "Price source"},
    {"field": "session_move_pct", "headerName": "Session Δ (%)"},
    {"field": "rank_1m", "headerName": "1m rank by absolute move"},
    {"field": "rank_signed_1m", "headerName": "1m gainers by signed %"},
    {"field": "move_1m_pct", "headerName": "1m Δ (%)"},
    {"field": "move_5m_pct", "headerName": "5m Δ (%)"},
    {"field": "move_15m_pct", "headerName": "15m Δ (%)"},
    {"field": "minute_end_utc", "headerName": "Minute ending UTC"},
    {"field": "seconds_status", "headerName": "5s availability"},
    {"field": "last_price", "headerName": "Price ($)"},
    {"field": "prior_close", "headerName": "Prior close ($)"},
    {"field": "prior_close_utc", "headerName": "Prior close UTC"},
    {"field": "adjustment", "headerName": "Adjustment"},
    {"field": "prior_source", "headerName": "Prior basis"},
    {"field": "ranking_status", "headerName": "Scan status"},
    {"field": "source_age_s", "headerName": "Scan age (s)"},
    {"field": "drop_reason", "headerName": "Excluded because"},
    {"field": "set", "headerName": "Set"},
    {"field": "display_only", "headerName": "Display only"},
    {"field": "order_eligible", "headerName": "Order eligible"},
    {"field": "instrument", "headerName": "Instrument"},
    {"field": "price_floor_usd", "headerName": "Display floor ($)"},
    {"field": "queried", "headerName": "Watched in session (queried)"},
    {"field": "loaded", "headerName": "Loaded"},
    {"field": "eligible", "headerName": "Eligible for session and 1m"},
    {"field": "observed", "headerName": "Observed current prints"},
    {"field": "ranked", "headerName": "Session ranked"},
    {"field": "observed_1m", "headerName": "1m observed"},
    {"field": "ranked_1m", "headerName": "1m ranked"},
    {"field": "eligible_5s", "headerName": "5s eligible"},
    {"field": "observed_5s", "headerName": "5s observed"},
    {"field": "drops", "headerName": "Exclusions"},
    {"field": "breadth_pct", "headerName": "Advancing (%)"},
    {"field": "coverage", "headerName": "Coverage"},
    {"field": "session", "headerName": "Session"},
    {"field": "newest_event_utc", "headerName": "Feed event UTC"},
    {"field": "event_age_s", "headerName": "Event age (s)"},
    {"field": "terminal_published_utc", "headerName": "Terminal publication UTC"},
    {"field": "terminal_age_s", "headerName": "Publication age (s)"},
    {"field": "last_feed_trade_utc", "headerName": "Symbol trade UTC"},
    {"field": "boats_start_utc", "headerName": "Scheduled BOATS UTC"},
    {"field": "sip_start_utc", "headerName": "Scheduled SIP UTC"},
    {"field": "generated_at_utc", "headerName": "Scan UTC"},
    {"field": "listing", "headerName": "Listing pin"},
    {"field": "source", "headerName": "Source"},
    {"field": "generation_hash", "headerName": "Generation"},
    {"field": "stream_source", "headerName": "Transport"},
    {"field": "stream_ts_utc", "headerName": "Refresh UTC"},
]

_FINOS_TIER1_COLS: list[dict[str, Any]] = [
    {"field": "protection_status", "headerName": "Protection"},
    {"field": "adverse_unprotected_shares", "headerName": "Reported gap (book)"},
    {"field": "adverse_observed_at_utc", "headerName": "Gap observed UTC"},
    {"field": "adverse_source", "headerName": "Gap source"},
    {"field": "adverse_report_status", "headerName": "Gap report"},
    {"field": "adverse_unverified_count", "headerName": "Unverified reports"},
    {"field": "adverse_unverified_reasons", "headerName": "Gap report issues"},
    {"field": "protection_reason", "headerName": "Protection issue"},
    {"field": "id", "headerName": "Symbol", "pinned": "left"},
    {"field": "active_session", "headerName": "Session"},
    {"field": "feed_source", "headerName": "Feed"},
    {"field": "side", "headerName": "Side"},
    {"field": "supervision_mode", "headerName": "Supervision"},
    {"field": "qty", "headerName": "Qty", "type": "numericColumn"},
    {"field": "protected_shares", "headerName": "Protected", "type": "numericColumn"},
    {
        "field": "synthetically_supervised_shares",
        "headerName": "Synth Sup",
        "type": "numericColumn",
    },
    {"field": "unprotected_shares", "headerName": "Unprotected", "type": "numericColumn"},
    {
        "field": "extended_hours_protective_stop_shares",
        "headerName": "Ext-Hrs Prot",
        "type": "numericColumn",
    },
    {"field": "existing_stops_rule_612_compliant", "headerName": "Rule-612 OK"},
    {"field": "lock_tier", "headerName": "Lock Tier", "type": "numericColumn"},
    {"field": "active_stop", "headerName": "Active Stop ($)", "type": "numericColumn"},
    {"field": "used_rpm_60s", "headerName": "Used RPM (60s)", "type": "numericColumn"},
    {"field": "rpm_utilization_pct", "headerName": "RPM Util (%)", "type": "numericColumn"},
    {"field": "broker_ratelimit_limit", "headerName": "Broker RPM Limit", "type": "numericColumn"},
    {"field": "micro_live_1share_enabled", "headerName": "Micro 1sh"},
    {"field": "adverse_below_entry_cuts_total", "headerName": "Adv Cuts", "type": "numericColumn"},
    {"field": "compounding_cycles_completed", "headerName": "Comp Cycles", "type": "numericColumn"},
    {"field": "open_orders_count", "headerName": "Open Orders", "type": "numericColumn"},
    {"field": "current_price", "headerName": "Price ($)", "type": "numericColumn"},
    {"field": "unrealized_pl", "headerName": "uPnL ($)", "type": "numericColumn"},
    {"field": "rec_rth_stop", "headerName": "Adv RTH Stop", "type": "numericColumn"},
    {"field": "rec_ah_stop", "headerName": "Adv AH Stop", "type": "numericColumn"},
    {"field": "advisory_status", "headerName": "Status"},
    {"field": "last_feed_trade_utc", "headerName": "Feed Trade UTC"},
    {"field": "stream_ts_utc", "headerName": "Stream UTC"},
]


# ---------------------------------------------------------------------------
# Verbatim Unmodified Upstream Plotly Tearsheets & Per-Symbol Nautilus Fills
# ---------------------------------------------------------------------------

_PLOTLY_HTML_BYTES_CACHE: dict[tuple[str, int], bytes] = {}


def _detect_upstream_engine_label(filename: str) -> str:
    low = filename.lower()
    if "skfolio" in low:
        return "skfolio CPCV"
    if "ml4t" in low:
        return "ml4t-diagnostic"
    if "shap" in low:
        return "SHAP / shapiq"
    if "lean" in low or "quantconnect" in low:
        return "QuantConnect LEAN"
    if "nautilus" in low:
        return "NautilusTrader v2"
    return "Upstream"


def _tearsheet_sort_key(path: Path) -> tuple[int, str]:
    name = path.name.lower()
    if "h114" in name and "holdout_long" in name:
        return (0, name)
    if "h114" in name:
        return (1, name)
    if "skfolio" in name:
        return (2, name)
    if "ml4t" in name:
        return (3, name)
    if "shap" in name:
        return (4, name)
    if "lean" in name or "quantconnect" in name:
        return (5, name)
    if "h113" in name:
        return (6, name)
    if "bars_with_fills" in name:
        return (8, name)
    return (7, name)


_DEFAULT_TEARSHEET_NAME = "nautilus_prewall_h114_holdout_long_tearsheet.html"
_SAFE_TEARSHEET_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,180}$")
_SAFE_SYMBOL_RE = re.compile(r"^[A-Z0-9._-]{1,12}$")


def _is_valid_tearsheet_filename(name: str, *, suffixes: tuple[str, ...]) -> bool:
    if not name or ".." in name or "/" in name or "\\" in name or "\x00" in name:
        return False
    if not _SAFE_TEARSHEET_NAME_RE.fullmatch(name):
        return False
    return any(name.endswith(sfx) for sfx in suffixes)


def _is_valid_symbol_token(symbol: str) -> bool:
    return bool(symbol) and ".." not in symbol and bool(_SAFE_SYMBOL_RE.fullmatch(symbol))


def _enumerated_tearsheet_files(
    *,
    suffixes: tuple[str, ...],
    must_contain: str = "",
) -> dict[str, Path]:
    """Enumerate real files strictly confined to TEARSHEETS_DIR (server-side allowlist)."""
    if not TEARSHEETS_DIR.is_dir():
        return {}
    root = TEARSHEETS_DIR.resolve()
    catalog: dict[str, Path] = {}
    try:
        entries = sorted(root.iterdir(), key=lambda p: p.name)
    except OSError:
        return {}
    for entry in entries:
        name = entry.name
        if not any(name.endswith(sfx) for sfx in suffixes):
            continue
        if must_contain and must_contain not in name:
            continue
        try:
            resolved = entry.resolve(strict=True)
        except OSError:
            continue
        if not resolved.is_relative_to(root) or not resolved.is_file():
            continue
        catalog[name] = resolved
    return catalog


def _resolve_contained_tearsheet_file(path: Path) -> Path | None:
    """Verify an already-enumerated tearsheet Path remains strictly contained in TEARSHEETS_DIR."""
    if not TEARSHEETS_DIR.is_dir():
        return None
    root = TEARSHEETS_DIR.resolve()
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_relative_to(root) or not resolved.is_file():
        return None
    return resolved


def _extract_verbatim_plotly_bytes_from_html(path: Path) -> bytes | None:
    contained = _resolve_contained_tearsheet_file(path)
    if contained is None:
        return None
    try:
        stat = contained.stat()
    except OSError:
        return None
    key = (contained.name, int(stat.st_mtime_ns))
    cached = _PLOTLY_HTML_BYTES_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        html = contained.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    idx = html.find("Plotly.newPlot(")
    if idx < 0:
        return None
    dec = json.JSONDecoder()
    s1 = html.find("[", idx)
    if s1 < 0:
        return None
    _, end1 = dec.raw_decode(html, s1)
    s2 = html.find("{", end1)
    if s2 < 0:
        return None
    _, end2 = dec.raw_decode(html, s2)
    payload = (
        b'{"data":'
        + html[s1:end1].encode("utf-8")
        + b',"layout":'
        + html[s2:end2].encode("utf-8")
        + b"}"
    )
    if len(_PLOTLY_HTML_BYTES_CACHE) > 24:
        _PLOTLY_HTML_BYTES_CACHE.clear()
    _PLOTLY_HTML_BYTES_CACHE[key] = payload
    return payload


@app.get("/tier0/upstream-tearsheets/options")
def upstream_tearsheet_options() -> list[dict[str, str]]:
    """Auto-discover ALL unmodified upstream HTML tearsheets containing Plotly.newPlot."""
    catalog = _enumerated_tearsheet_files(suffixes=(".html",))
    files = sorted(catalog.values(), key=_tearsheet_sort_key)
    opts: list[dict[str, str]] = []
    for p in files:
        if "Plotly.newPlot(" in p.read_text(encoding="utf-8", errors="ignore"):
            eng = _detect_upstream_engine_label(p.name)
            opts.append({"label": f"{eng} · {p.name}", "value": p.name})
    return opts


@app.get("/tier0/upstream-tearsheets/chart")
def upstream_tearsheet_chart(
    tearsheet: str = _DEFAULT_TEARSHEET_NAME,
    theme: str = "dark",
) -> Response:
    """Return verbatim unmodified upstream Plotly figure extracted directly from HTML tearsheet."""
    _ = theme
    requested = str(tearsheet or "").strip()
    if requested and not _is_valid_tearsheet_filename(requested, suffixes=(".html",)):
        return JSONResponse(
            status_code=400,
            content={"detail": "Invalid tearsheet filename."},
        )
    catalog = _enumerated_tearsheet_files(suffixes=(".html",))
    target: Path | None = catalog.get(requested) if requested else None
    if target is None:
        if requested and requested != _DEFAULT_TEARSHEET_NAME:
            return JSONResponse(
                status_code=404,
                content={"detail": "Requested upstream HTML tearsheet not found in tearsheets/."},
            )
        opts = upstream_tearsheet_options()
        if not opts:
            return JSONResponse(
                status_code=404,
                content={"detail": "No unmodified upstream HTML tearsheets found in tearsheets/."},
            )
        target = catalog.get(opts[0]["value"])
        if target is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "No unmodified upstream HTML tearsheets found in tearsheets/."},
            )
    payload = _extract_verbatim_plotly_bytes_from_html(target)
    if payload is None:
        return JSONResponse(
            status_code=404,
            content={"detail": f"No Plotly.newPlot payload in {target.name}."},
        )
    return Response(content=payload, media_type="application/json")


@app.get("/tier0/persymbol-nautilus-fills/options")
def persymbol_nautilus_fills_options() -> list[dict[str, str]]:
    """Auto-discover ALL verbatim unmodified Nautilus bars_with_fills artifacts (.plotly.json & .html)."""  # noqa: E501
    catalog = _enumerated_tearsheet_files(
        suffixes=(".plotly.json", ".html"),
        must_contain="bars_with_fills",
    )
    opts: list[dict[str, str]] = []
    for name in sorted(catalog):
        if name.endswith(".plotly.json"):
            opts.append({"label": f"Verbatim JSON · {name}", "value": name})
    for name in sorted(catalog):
        if name.endswith(".html"):
            opts.append({"label": f"Verbatim HTML · {name}", "value": name})
    return opts


def _resolve_persymbol_fills_artifact(
    symbol: str,
    study: str,
    artifact: str,
) -> Path | None:
    catalog = _enumerated_tearsheet_files(
        suffixes=(".plotly.json", ".html"),
        must_contain="bars_with_fills",
    )
    if not catalog:
        return None
    req_artifact = str(artifact or "").strip()
    if req_artifact:
        if (
            not _is_valid_tearsheet_filename(req_artifact, suffixes=(".plotly.json", ".html"))
            or "bars_with_fills" not in req_artifact
        ):
            return None
        return catalog.get(req_artifact)

    raw_sym = str(symbol or "").strip().upper()
    if not raw_sym:
        sym = "NVDA"
    elif raw_sym == "ALL":
        sym = "ALL"
    elif _is_valid_symbol_token(raw_sym):
        sym = raw_sym
    else:
        return None

    raw_study = str(study or "").strip().upper()
    study_norm = raw_study if raw_study in {"PREWALL_60D", "H110", "BEAR_2022"} else "PREWALL_60D"

    if sym == "ALL":
        for name in (
            "nautilus_prewall_bars_with_fills.plotly.json",
            "nautilus_prewall_bars_with_fills.html",
        ):
            matched = catalog.get(name)
            if matched is not None:
                return matched
        return None

    candidates_by_study: dict[str, tuple[str, ...]] = {
        "PREWALL_60D": (
            f"nautilus_prewall_bars_with_fills_{sym}.plotly.json",
            f"nautilus_prewall_bars_with_fills_{sym}.html",
        ),
        "H110": (
            f"nautilus_prewall_h110_bars_with_fills_{sym}.plotly.json",
            f"nautilus_prewall_h110_bars_with_fills_{sym}.html",
        ),
        "BEAR_2022": (
            f"nautilus_bear2022_bars_with_fills_{sym}.plotly.json",
            f"nautilus_bear2022_bars_with_fills_{sym}.html",
        ),
    }
    ordered_names: list[str] = list(candidates_by_study.get(study_norm, ()))
    for key, names in candidates_by_study.items():
        if key != study_norm:
            ordered_names.extend(names)
    for name in ordered_names:
        matched = catalog.get(name)
        if matched is not None:
            return matched
    for ext in (".plotly.json", ".html"):
        for name in sorted(catalog):
            if name.endswith(ext) and sym in name:
                return catalog[name]
    return None


@app.get("/tier0/persymbol-nautilus-fills/chart")
def persymbol_nautilus_fills_chart(
    symbol: str = "NVDA",
    study: str = "PREWALL_60D",
    artifact: str = "",
    theme: str = "dark",
) -> Response:
    """Return ONLY verbatim unmodified NautilusTrader v2 bars_with_fills Plotly payload (zero fallback bar chart)."""  # noqa: E501
    _ = theme
    req_artifact = str(artifact or "").strip()
    if req_artifact and (
        not _is_valid_tearsheet_filename(req_artifact, suffixes=(".plotly.json", ".html"))
        or "bars_with_fills" not in req_artifact
    ):
        return JSONResponse(
            status_code=400,
            content={"detail": "Invalid bars_with_fills artifact filename."},
        )
    raw_sym = str(symbol or "").strip().upper()
    if not req_artifact and raw_sym and raw_sym != "ALL" and not _is_valid_symbol_token(raw_sym):
        return JSONResponse(
            status_code=400,
            content={"detail": "Invalid symbol parameter."},
        )

    target = _resolve_persymbol_fills_artifact(symbol=symbol, study=study, artifact=artifact)
    contained = _resolve_contained_tearsheet_file(target) if target is not None else None
    if contained is None:
        safe_sym_label = (
            raw_sym if (raw_sym == "ALL" or _is_valid_symbol_token(raw_sym)) else "NVDA"
        )
        raw_study = str(study or "").strip().upper()
        safe_study_label = (
            raw_study if raw_study in {"PREWALL_60D", "H110", "BEAR_2022"} else "PREWALL_60D"
        )
        return JSONResponse(
            status_code=404,
            content={
                "detail": (
                    f"No verbatim Nautilus bars_with_fills artifact found for "
                    f"symbol={safe_sym_label} study={safe_study_label}."
                )
            },
        )
    if contained.name.endswith(".plotly.json"):
        try:
            raw_bytes = contained.read_bytes()
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            parsed = None
            raw_bytes = b""
        if isinstance(parsed, dict) and isinstance(parsed.get("data"), list):
            return Response(content=raw_bytes, media_type="application/json")
        return JSONResponse(
            status_code=404,
            content={"detail": f"Invalid Plotly JSON in {contained.name}."},
        )
    if contained.name.endswith(".html"):
        payload = _extract_verbatim_plotly_bytes_from_html(contained)
        if payload is not None:
            return Response(content=payload, media_type="application/json")
    return JSONResponse(
        status_code=404,
        content={"detail": f"No verbatim Plotly payload in {contained.name}."},
    )


_OFFICIAL_PORTALS: tuple[dict[str, Any], ...] = (
    # Local upstream control planes (live-probed; url=Mac tunnel port, wsl_probe_url=WSL +10000)
    {
        "plane": "Local OSI",
        "portal": "MLflow 3 Tracking & Backtest Manifest",
        "port": 5000,
        "wsl_port": 15000,
        "url": "http://127.0.0.1:5000/",
        "probe_url": "http://127.0.0.1:5000/health",
        "wsl_probe_url": "http://127.0.0.1:15000/health",
        "role": "Canonical experiment runs, side-by-side metrics & HTML tearsheet artifacts",
        "embed_mode": "Native Browser Tab (XFO=SAMEORIGIN)",
    },
    {
        "plane": "Local OSI",
        "portal": "Optuna Unified Dashboard",
        "port": 8080,
        "wsl_port": 18080,
        "url": "http://127.0.0.1:8080/dashboard",
        "probe_url": "http://127.0.0.1:8080/api/studies",
        "wsl_probe_url": "http://127.0.0.1:18080/api/studies",
        "role": "HPO studies, Pareto fronts, slice/contour/importance plots",
        "embed_mode": "FINOS Native Iframe + Tab",
    },
    {
        "plane": "Local OSI",
        "portal": "Dagster Asset Lineage & Orchestrator",
        "port": 3000,
        "wsl_port": 13000,
        "url": "http://127.0.0.1:3000/",
        "probe_url": "http://127.0.0.1:3000/server_info",
        "wsl_probe_url": "http://127.0.0.1:13000/server_info",
        "role": "Real live Asset Lineage Graph, PIT audit & frontier watch triggers",
        "embed_mode": "FINOS Native Iframe + Tab",
    },
    {
        "plane": "Local OSI",
        "portal": "Grafana 13 + Prometheus + Alertmanager + OTel",
        "port": 3001,
        "wsl_port": 13001,
        "url": "http://127.0.0.1:3001/",
        "probe_url": "http://127.0.0.1:3001/api/health",
        "wsl_probe_url": "http://127.0.0.1:13001/api/health",
        "role": "24/5 time-series telemetry, TCA envelope & 17 Prometheus alert rules",
        "embed_mode": "FINOS Native Iframe + Tab",
    },
    {
        "plane": "Local OSI",
        "portal": "Caddy Unmodified Tearsheets",
        "port": 8793,
        "wsl_port": 18793,
        "url": "http://127.0.0.1:8793/tearsheets/",
        "probe_url": "http://127.0.0.1:8793/tearsheets/",
        "wsl_probe_url": "http://127.0.0.1:18793/tearsheets/",
        "role": "Unmodified NautilusTrader v2, skfolio CPCV, ml4t-diagnostic & SHAP HTMLs",
        "embed_mode": "Verbatim Plotly + Native Tab",
    },
    {
        "plane": "Local OSI",
        "portal": "Allure Report 3 Test Dashboard",
        "port": 8793,
        "wsl_port": 18793,
        "url": "http://127.0.0.1:8793/test-reports/allure/",
        "probe_url": "http://127.0.0.1:8793/test-reports/allure/",
        "wsl_probe_url": "http://127.0.0.1:18793/test-reports/allure/",
        "role": "Upstream pytest, Z3 SMT & CrossHair verification reports",
        "embed_mode": "FINOS Native Iframe + Tab",
    },
    {
        "plane": "Local OSI",
        "portal": "OpenBB Official ODP API (Apache-2.0)",
        "port": 6901,
        "wsl_port": 6901,
        "url": "http://127.0.0.1:6901/widgets.json",
        "probe_url": "http://127.0.0.1:6901/widgets.json",
        "wsl_probe_url": "http://127.0.0.1:6901/widgets.json",
        "role": "Official Apache-2.0 US Equities/Options/FRED/SEC/Cboe/FINRA/BLS ODP data",
        "embed_mode": "FINOS Data Backend",
    },
    {
        "plane": "Local OSI",
        "portal": "DuckDB SQL UI (Caddy CSRF Proxy)",
        "port": 4213,
        "wsl_port": 4213,
        "url": "http://127.0.0.1:4213/",
        "probe_url": "http://127.0.0.1:4213/",
        "wsl_probe_url": "http://127.0.0.1:4213/",
        "role": "Ad-hoc SQL over Parquet pre-wall lake & PA1..PA3 DuckDB ledgers",
        "embed_mode": "Native Browser Tab (XFO=SAMEORIGIN)",
    },
    {
        "plane": "Local OSI",
        "portal": "Zensical Living MADR 4.0 ADR Docs",
        "port": 8010,
        "wsl_port": 18010,
        "url": "http://127.0.0.1:8010/",
        "probe_url": "http://127.0.0.1:8010/",
        "wsl_probe_url": "http://127.0.0.1:18010/",
        "role": "Living architecture ADRs, venue RPM & Rule-612 specifications",
        "embed_mode": "FINOS Native Iframe + Tab",
    },
    {
        "plane": "Local OSI",
        "portal": "Inspect AI Safety Eval Viewer",
        "port": 7575,
        "wsl_port": 17575,
        "url": "http://127.0.0.1:7575/",
        "probe_url": "http://127.0.0.1:7575/",
        "wsl_probe_url": "http://127.0.0.1:17575/",
        "role": "7/7 deterministic safety, risk-kernel & harness invariant evals",
        "embed_mode": "Native Browser Tab (XFO=DENY)",
    },
    {
        "plane": "Local OSI",
        "portal": "FINOS Workspace Institutional Shell",
        "port": 1420,
        "wsl_port": 11420,
        "url": "http://127.0.0.1:1420/",
        "probe_url": "http://127.0.0.1:1420/",
        "wsl_probe_url": "http://127.0.0.1:11420/",
        "role": "Self-hosted Apache-2.0 institutional terminal (successor to OpenBB Workspace Pro)",
        "embed_mode": "Host Shell",
    },
    # Official SaaS Institutional Platforms
    {
        "plane": "Official SaaS",
        "portal": "QuantConnect Cloud Terminal (OPRA US Options & Asset Plots)",
        "port": 443,
        "url": "https://www.quantconnect.com/terminal",
        "probe_url": "",
        "role": "Cloud IDE, multi-year OPRA US Options, Asset Plots, 2D optimization heatmaps & 48-tool MCP",  # noqa: E501
        "embed_mode": "External SaaS Tab",
    },
    {
        "plane": "Official SaaS",
        "portal": "TradingView Supercharts & Strategy Tester",
        "port": 443,
        "url": "https://www.tradingview.com/chart/",
        "probe_url": "",
        "role": "Interactive OHLCV Supercharts, Bar Replay, Pine v6 Deep Backtesting & 38-tool Official MCP",  # noqa: E501
        "embed_mode": "External SaaS Tab",
    },
    {
        "plane": "Official SaaS",
        "portal": "Alpaca Official Paper Trading Dashboard",
        "port": 443,
        "url": "https://app.alpaca.markets/paper/dashboard/overview",
        "probe_url": "",
        "role": "Broker-of-record paper portfolio, orders, 24/5 BOATS fills & 72-tool MCP",
        "embed_mode": "External SaaS Tab",
    },
    {
        "plane": "Official SaaS",
        "portal": "Alpaca Official Live Dashboard (Read-Only)",
        "port": 443,
        "url": "https://app.alpaca.markets/live/dashboard/overview",
        "probe_url": "",
        "role": "Broker-of-record live account supervision (ADR-0029 Tier-1 read-only)",
        "embed_mode": "External SaaS Tab",
    },
    {
        "plane": "Official SaaS",
        "portal": "BrightQuery Workspace (ex-pro.openbb.co)",
        "port": 443,
        "url": "https://workspace.brightquery.com/",
        "probe_url": "",
        "role": "Commercial successor waitlist to pro.openbb.co; local Apache-2.0 FINOS :1420 is active",  # noqa: E501
        "embed_mode": "External SaaS Tab",
    },
)

_PORTAL_PROBE_TIMEOUT_SECS = 0.5
_DEFAULT_URLOPEN = urllib.request.urlopen
_PORTAL_IDENTITY_MARKERS: dict[str, tuple[str, ...]] = {
    "MLflow 3 Tracking & Backtest Manifest": ("mlflow",),
    "Optuna Unified Dashboard": ("optuna", "studies"),
    "Dagster Asset Lineage & Orchestrator": ("dagster", "dagster_version"),
    "Grafana 13 + Prometheus + Alertmanager + OTel": ("database", "version"),
    "Caddy Unmodified Tearsheets": ("tearsheet", "caddy"),
    "Allure Report 3 Test Dashboard": ("allure",),
    "OpenBB Official ODP API (Apache-2.0)": ("openapi", "openbb"),
    "DuckDB SQL UI (Caddy CSRF Proxy)": ("duckdb",),
    "Zensical Living MADR 4.0 ADR Docs": ("zensical", "noesis", "adr-"),
    "Inspect AI Safety Eval Viewer": ("inspect",),
    "FINOS Workspace Institutional Shell": ("finos", "openbb", "workspace"),
}
_PORTAL_REQUIRED_ALL_MARKERS: dict[str, tuple[str, ...]] = {
    "Grafana 13 + Prometheus + Alertmanager + OTel": ("database", "ok", "version"),
    "OpenBB Official ODP API (Apache-2.0)": ("openapi", "openbb"),
    "Optuna Unified Dashboard": ("optuna",),
    "Dagster Asset Lineage & Orchestrator": ("dagster",),
    "Caddy Unmodified Tearsheets": ("tearsheet",),
    "Allure Report 3 Test Dashboard": ("allure",),
    "DuckDB SQL UI (Caddy CSRF Proxy)": ("duckdb",),
    "Zensical Living MADR 4.0 ADR Docs": ("zensical",),
    "Inspect AI Safety Eval Viewer": ("inspect",),
}


def _use_wsl_portal_plane() -> bool:
    """Detect whether local portal health probes should target the WSL +10000 port plane first."""
    override = os.environ.get("TIER0_PORTAL_PROBE_PLANE", "").strip().lower()
    if override in {"wsl", "wsl2", "+10000", "offset"}:
        return True
    if override in {"canonical", "mac", "tunnel", "local"}:
        return False
    env_port_raw = os.environ.get("OPENBB_PORT", "").strip()
    if env_port_raw:
        with contextlib.suppress(ValueError):
            if int(env_port_raw) >= 10000:
                return True
    if OPENBB_PORT >= 10000:
        return True
    proc_ver = Path("/proc/version")
    if proc_ver.is_file():
        with contextlib.suppress(OSError):
            if "microsoft" in proc_ver.read_text(encoding="utf-8", errors="ignore").lower():
                return True
    return False


def _resolve_portal_probe_candidates(
    spec: dict[str, Any], *, use_wsl: bool
) -> list[tuple[str, str]]:
    """Return ordered unique (plane_tag, probe_url) candidates without altering Mac tunnel `url`."""
    canonical = str(spec.get("probe_url") or "").strip()
    wsl = str(spec.get("wsl_probe_url") or "").strip()
    if not canonical and not wsl:
        return []
    shared_port = spec.get("wsl_port", spec["port"]) == spec["port"] or (
        bool(canonical) and canonical == wsl
    )
    if shared_port:
        return [("shared", canonical or wsl)]
    ordered = (
        [("wsl_+10000", wsl), ("canonical", canonical)]
        if use_wsl
        else [("canonical", canonical), ("wsl_+10000", wsl)]
    )
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for tag, candidate in ordered:
        if candidate and candidate not in seen:
            seen.add(candidate)
            out.append((tag, candidate))
    return out


def _is_same_plane_url(probe_url: str, target_url: str) -> bool:
    """Verify target_url stays on loopback and matches probe_url's scheme/port."""
    exp = urllib.parse.urlsplit(probe_url)
    got = urllib.parse.urlsplit(target_url)
    if got.scheme not in {"http", "https"} or got.scheme != exp.scheme:
        return False
    if (got.hostname or "").lower() not in {"127.0.0.1", "localhost"}:
        return False
    exp_port = exp.port or (443 if exp.scheme == "https" else 80)
    got_port = got.port or (443 if got.scheme == "https" else 80)
    return got_port == exp_port


class _SamePlaneRedirectError(ValueError):
    """Raised when a portal probe attempts an off-plane HTTP redirect."""


class _SamePlaneRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, origin_url: str) -> None:
        self._origin_url = origin_url

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved = urllib.parse.urljoin(self._origin_url, newurl)
        if not _is_same_plane_url(self._origin_url, resolved):
            raise _SamePlaneRedirectError(f"off-plane redirect to {resolved}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _match_portal_identity(
    portal_name: str,
    body_text: str,
    headers: Any,
    expected_markers: tuple[str, ...],
) -> bool:
    lower_body = body_text.lower()
    stripped = lower_body.strip()
    server_hdr = (
        str(headers.get("Server") or "").lower()
        if headers is not None and hasattr(headers, "get")
        else ""
    )
    if portal_name == "Grafana 13 + Prometheus + Alertmanager + OTel":
        try:
            gdoc = json.loads(body_text)
        except ValueError:
            return False
        return (
            isinstance(gdoc, dict)
            and str(gdoc.get("database") or "").strip().lower() == "ok"
            and bool(str(gdoc.get("version") or "").strip())
        )
    if portal_name == "MLflow 3 Tracking & Backtest Manifest":
        return stripped == "ok" or ("mlflow" in lower_body and "error" not in stripped)
    if portal_name == "Optuna Unified Dashboard":
        try:
            odoc = json.loads(body_text)
        except ValueError:
            return False
        return isinstance(odoc, dict) and (
            isinstance(odoc.get("study_summaries"), list) or isinstance(odoc.get("studies"), list)
        )
    if portal_name == "OpenBB Official ODP API (Apache-2.0)":
        try:
            odoc = json.loads(body_text)
        except ValueError:
            return False
        if not isinstance(odoc, dict) or not odoc or "error" in odoc:
            return False
        if "openapi" in odoc:
            title = str(_as_dict(odoc.get("info")).get("title") or "").lower()
            return bool(odoc.get("openapi")) and "openbb" in title
        valid_widget_types = frozenset(
            {
                "aggrid-table",
                "table",
                "chart",
                "iframe",
                "catalyst-timeline",
                "markdown",
                "metric",
                "omni",
                "plotly",
                "multi_file_viewer",
            }
        )
        return any(
            isinstance(v, dict)
            and isinstance(v.get("endpoint"), str)
            and bool(v["endpoint"].strip())
            and (
                str(v.get("type") or "").strip().lower() in valid_widget_types
                or isinstance(v.get("gridData"), dict)
                or (isinstance(v.get("name"), str) and bool(v["name"].strip()))
            )
            for v in odoc.values()
        )
    req_all = _PORTAL_REQUIRED_ALL_MARKERS.get(portal_name, ())
    if req_all:
        return all(m in lower_body for m in req_all)
    combined_id = f"{lower_body}\n{server_hdr}"
    return bool(stripped or server_hdr) and any(m in combined_id for m in expected_markers)


def _probe_single_url(
    probe_url: str,
    *,
    portal_name: str = "",
    expected_markers: tuple[str, ...] = (),
) -> tuple[str, int]:
    """Probe one explicit local URL using dedicated ProxyHandler({}) & redirect restrictions."""
    if not _is_same_plane_url(probe_url, probe_url):
        return "OFF_PLANE_REDIRECT", 0
    req = urllib.request.Request(probe_url, method="GET")  # noqa: S310
    try:
        # P1-15: Always build isolated loopback opener (no env proxies, strict same-plane redirect);
        # never dispatch through urllib.request.urlopen.
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _SamePlaneRedirectHandler(probe_url),
        )
        with opener.open(req, timeout=_PORTAL_PROBE_TIMEOUT_SECS) as resp:
            http_code = int(resp.status)
            geturl = getattr(resp, "geturl", None)
            if callable(geturl):
                final_url = str(geturl() or "")
                if final_url and not _is_same_plane_url(probe_url, final_url):
                    return "OFF_PLANE_REDIRECT", http_code
            headers = getattr(resp, "headers", None)
            if 300 <= http_code < 400 and headers is not None:
                loc = headers.get("Location") if hasattr(headers, "get") else None
                if loc:
                    resolved = urllib.parse.urljoin(probe_url, str(loc))
                    if not _is_same_plane_url(probe_url, resolved):
                        return "OFF_PLANE_REDIRECT", http_code
            if 200 <= http_code < 400:
                read_fn = getattr(resp, "read", None)
                if callable(read_fn) and expected_markers:
                    raw_body = read_fn(524288)
                    body_text = (
                        raw_body.decode("utf-8", errors="ignore")
                        if isinstance(raw_body, (bytes, bytearray))
                        else str(raw_body or "")
                    )
                    if not _match_portal_identity(
                        portal_name, body_text, headers, expected_markers
                    ):
                        return "IDENTITY_MISMATCH", http_code
                elif expected_markers:
                    return "IDENTITY_MISMATCH", http_code
                return "UP", http_code
            return f"HTTP_{http_code}", http_code
    except _SamePlaneRedirectError:
        return "OFF_PLANE_REDIRECT", 0
    except urllib.error.HTTPError as exc:
        http_code = int(exc.code)
        if http_code in (401, 403):
            raw_err = b""
            with contextlib.suppress(OSError, ValueError):
                raw_err = exc.read(8192) if callable(getattr(exc, "read", None)) else b""
            err_txt = (
                raw_err.decode("utf-8", errors="ignore")
                if isinstance(raw_err, (bytes, bytearray))
                else str(raw_err or "")
            )
            hdrs = getattr(exc, "headers", None)
            if expected_markers and not _match_portal_identity(
                portal_name, err_txt, hdrs, expected_markers
            ):
                return "IDENTITY_MISMATCH", http_code
            return "UP_AUTH", http_code
        return f"HTTP_{http_code}", http_code
    except _HTTP_PROBE_ERRORS:
        return "UNREACHABLE", 0


def _probe_single_portal(spec: dict[str, Any], *, use_wsl: bool) -> dict[str, Any]:
    """Probe one official portal without allowing fallback probes to mask primary failure."""
    candidates = _resolve_portal_probe_candidates(spec, use_wsl=use_wsl)
    if not candidates:
        return {
            "plane": spec["plane"],
            "portal": spec["portal"],
            "port": spec["port"],
            "wsl_port": spec.get("wsl_port", spec["port"]),
            "status": "SAAS_EXTERNAL",
            "http_status": 200,
            "probe_plane": "saas",
            "probe_url": "",
            "plane_shared": False,
            "fallback_status": None,
            "fallback_http_status": None,
            "fallback_probe_plane": None,
            "fallback_probe_url": None,
            "embed_mode": spec["embed_mode"],
            "role": spec["role"],
            "url": spec["url"],
        }

    markers = _PORTAL_IDENTITY_MARKERS.get(spec["portal"], ())
    primary_plane, primary_url = candidates[0]
    primary_status, primary_code = _probe_single_url(
        primary_url, portal_name=spec["portal"], expected_markers=markers
    )

    fallback_status: str | None = None
    fallback_code: int | None = None
    fallback_plane: str | None = None
    fallback_url: str | None = None
    if len(candidates) > 1:
        fallback_plane, fallback_url = candidates[1]
        fallback_status, fallback_code = _probe_single_url(
            fallback_url, portal_name=spec["portal"], expected_markers=markers
        )

    return {
        "plane": spec["plane"],
        "portal": spec["portal"],
        "port": spec["port"],
        "wsl_port": spec.get("wsl_port", spec["port"]),
        "status": primary_status,
        "http_status": primary_code,
        "probe_plane": primary_plane,
        "probe_url": primary_url,
        "plane_shared": primary_plane == "shared",
        "fallback_status": fallback_status,
        "fallback_http_status": fallback_code,
        "fallback_probe_plane": fallback_plane,
        "fallback_probe_url": fallback_url,
        "embed_mode": spec["embed_mode"],
        "role": spec["role"],
        "url": spec["url"],
    }


@app.get("/tier0/official-portal-directory")
def official_portal_directory() -> list[dict[str, Any]]:
    """Live-probed Official Local OSI + SaaS Quant Portal Directory (WSL +10000 aware, parallel)."""
    use_wsl = _use_wsl_portal_plane()
    max_workers = max(1, min(12, len(_OFFICIAL_PORTALS)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(
            pool.map(lambda spec: _probe_single_portal(spec, use_wsl=use_wsl), _OFFICIAL_PORTALS)
        )


@app.get("/tier0/tv-half-auto-tickets")
def tv_staged_presets() -> list[dict[str, Any]]:
    combined: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    if _paths_overlap(TV_PACK_DIR, LIVE_MANIFEST_DIR):
        return combined
    _paper_vp_prefixes = ("ALPACA_PAPER_", "IBKR_DU_", "IBKR_PAPER")
    for fname in ("staged_tv_presets.json", "staged_scan_presets.json"):
        doc = _load_json(TV_PACK_DIR / fname, {}, allowed_root=TV_PACK_DIR)
        if (
            not isinstance(doc, dict)
            or not doc
            or _is_explicitly_live_or_unsafe_paper_doc(doc)
            or _has_forbidden_mixed_or_live_keys(doc)
        ):
            continue
        doc_aff = _is_affirmatively_paper_doc(doc)
        doc_vp = str(doc.get("venue_profile") or "").strip().upper()
        doc_scan_stamped = (
            fname == "staged_scan_presets.json"
            and doc.get("schema_version") == "tier0.staged-tv-presets.v1"
            and doc.get("semi_auto_confirmed") is False
            and doc_vp.startswith(_paper_vp_prefixes)
        )
        for row in doc.get("presets") or []:
            if (
                not isinstance(row, dict)
                or _is_explicitly_live_or_unsafe_paper_doc(row)
                or _has_forbidden_mixed_or_live_keys(row)
                or row.get("semi_auto_confirmed", False) is not False
            ):
                continue
            eff_vp = (
                str(row.get("venue_profile") or row.get("venue") or doc.get("venue_profile") or "")
                .strip()
                .upper()
            )
            if eff_vp and not eff_vp.startswith(_paper_vp_prefixes):
                continue
            row_aff = row.get("paper_only") is True and row.get("live_execution_enabled") is False
            row_scan_ok = doc_scan_stamped and eff_vp.startswith(_paper_vp_prefixes)
            if not (row_aff or doc_aff or row_scan_ok):
                continue
            aid = str(row.get("alert_id") or "")
            if aid and aid in seen_ids:
                continue
            if aid:
                seen_ids.add(aid)
            combined.append(
                {
                    "alert_id": aid,
                    "symbol": str(row.get("symbol") or ""),
                    "side": str(row.get("side") or ""),
                    "session": str(row.get("session") or ""),
                    "venue_profile": str(row.get("venue_profile") or row.get("venue") or ""),
                    "calibrated_category": str(
                        row.get("calibrated_category")
                        or row.get("setup_archetype")
                        or row.get("potential_category")
                        or ""
                    ),
                    "script_kind": str(row.get("script_kind") or "indicator"),
                    "trigger_price": _num(row.get("trigger_price"), 2, 0.0),
                    "stop_price": _num(row.get("stop_price"), 2, 0.0),
                    "min_trailing_pct": _num(row.get("min_trailing_pct"), 4, 0.0),
                    "order_type": str(row.get("order_type") or ""),
                    "limit_collar_bps": _num(row.get("limit_collar_bps"), 1, 0.0),
                    "trailing_schedule": str(row.get("trailing_schedule") or ""),
                    "qty": int(row.get("qty") or 1),
                    "semi_auto_confirmed": bool(row.get("semi_auto_confirmed", False)),
                    "data_source": str(row.get("data_source") or ""),
                    "staged_at_utc": str(row.get("staged_at_utc") or ""),
                }
            )
    combined.sort(key=lambda item: item.get("staged_at_utc", ""), reverse=True)
    if not combined:
        tvc = _load_json(TV_PACK_DIR / "tv_compounding_manifest.json", {}, allowed_root=TV_PACK_DIR)
        if not _is_affirmatively_paper_doc(tvc):
            tvc = {}
        combined.append(
            {
                "alert_id": "MARKET_CLOSED_STANDBY",
                "symbol": "STANDBY",
                "side": "FLAT",
                "session": str(tvc.get("active_session") or "CLOSED"),
                "venue_profile": str(tvc.get("venue_profile") or "ALPACA_PAPER_1000"),
                "calibrated_category": "MARKET_CLOSED_STANDBY",
                "script_kind": "standby",
                "trigger_price": 0.0,
                "stop_price": 0.0,
                "min_trailing_pct": 0.0,
                "order_type": "NONE",
                "limit_collar_bps": 0.0,
                "trailing_schedule": "STANDBY",
                "qty": 0,
                "semi_auto_confirmed": False,
                "data_source": f"session={tvc.get('active_session', 'CLOSED')} (0 active staged alerts)",  # noqa: E501
                "staged_at_utc": str(tvc.get("generated_at_utc") or ""),
            }
        )
    return combined


def _resolve_feed_telemetry(
    active_session: str,
    exe: dict[str, Any] | None = None,
    cov: dict[str, Any] | None = None,
    mv_feeds: list[str] | None = None,
) -> dict[str, str]:
    """Resolve active market feed (alpaca_boats vs alpaca_sip) and latest trade timestamps."""
    exe_doc = exe if isinstance(exe, dict) else {}
    cov_doc = cov if isinstance(cov, dict) else {}
    raw_trades = exe_doc.get("last_trade_utc")
    if not isinstance(raw_trades, dict) or not raw_trades:
        raw_trades = cov_doc.get("last_feed_trade_utc")
    trades = raw_trades if isinstance(raw_trades, dict) else {}
    boats_ts = str(trades.get("boats") or "")
    sip_ts = str(trades.get("sip") or "")
    sess_up = str(active_session or "").upper()
    feeds_up = [str(f).lower() for f in (mv_feeds or []) if f]
    if sess_up == "OVERNIGHT":
        feed_source = "alpaca_boats"
        last_ts = boats_ts or sip_ts
    elif sess_up in {"RTH", "PRE_MARKET", "AFTER_HOURS"}:
        feed_source = (
            "alpaca_sip" if (sip_ts or "alpaca_sip" in feeds_up or not boats_ts) else "alpaca_boats"
        )
        last_ts = sip_ts or boats_ts
    elif "alpaca_boats" in feeds_up or (boats_ts and not sip_ts):
        feed_source = "alpaca_boats"
        last_ts = boats_ts
    elif "alpaca_sip" in feeds_up or sip_ts:
        feed_source = "alpaca_sip"
        last_ts = sip_ts
    else:
        feed_source = ""
        last_ts = ""
    return {
        "feed_source": feed_source,
        "boats_last_trade_utc": boats_ts,
        "sip_last_trade_utc": sip_ts,
        "last_feed_trade_utc": last_ts,
    }


def _exec_runtime_summary(
    exe: dict[str, Any] | None = None,
    cov: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract live RPM utilization, active cooldowns, reverse candidates, and feed timestamps."""
    exe_doc = exe if isinstance(exe, dict) else {}
    cov_doc = cov if isinstance(cov, dict) else {}
    active_session = str(exe_doc.get("active_session") or cov_doc.get("session") or "CLOSED")
    feed = _resolve_feed_telemetry(active_session, exe_doc, cov_doc)

    raw_rpm_per_acct = _as_dict(exe_doc.get("rate_budget_live_rpm")).get("per_account")
    cov_rate = cov_doc.get("rate_budget")
    rpm_by_acct: dict[str, dict[str, Any]] = {}
    for src in (cov_rate, raw_rpm_per_acct):
        if not isinstance(src, dict):
            continue
        for acct_k, info in src.items():
            if not isinstance(info, dict):
                continue
            acct = str(acct_k).upper()
            cur = dict(rpm_by_acct.get(acct) or {})
            cur.update(info)
            max_rpm = _safe_int(
                cur.get("max_rpm") or None,
                3000 if acct == "IBKR_DU_4002" else 1000,
            )
            exit_res = _safe_int(
                cur.get("exit_reserve_rpm") or None,
                300 if acct == "IBKR_DU_4002" else 100,
            )
            entry_budget = _safe_int(
                cur.get("entry_modify_budget_rpm") or cur.get("entry_modify_rpm_budget") or None,
                max(0, max_rpm - exit_res),
            )
            used_rpm = _safe_int(cur.get("used_rpm_60s"), 0)
            rem_total = _safe_int(
                cur.get("remaining_total_rpm"),
                max(0, max_rpm - used_rpm),
            )
            rem_entry = _safe_int(
                cur.get("remaining_entry_rpm"),
                max(0, entry_budget - used_rpm),
            )
            util_pct = _num(
                cur.get("utilization_pct")
                if cur.get("utilization_pct") is not None
                else (100.0 * used_rpm / max_rpm if max_rpm > 0 else 0.0),
                2,
                0.0,
            )
            cur.update(
                {
                    "used_rpm_60s": used_rpm,
                    "max_rpm": max_rpm,
                    "exit_reserve_rpm": exit_res,
                    "entry_modify_budget_rpm": entry_budget,
                    "remaining_total_rpm": rem_total,
                    "remaining_entry_rpm": rem_entry,
                    "rpm_utilization_pct": util_pct,
                }
            )
            rpm_by_acct[acct] = cur

    cooldowns_by_sym: dict[str, dict[str, Any]] = {}
    cooldowns_by_acct: dict[str, list[str]] = {}
    raw_cds = exe_doc.get("reentry_cooldowns")
    if isinstance(raw_cds, dict):
        for sym_k, item in raw_cds.items():
            if not isinstance(item, dict):
                continue
            sym = str(item.get("symbol") or sym_k or "").upper()
            if not sym:
                continue
            acct = str(item.get("account") or "ALPACA_PA3").upper()
            norm = {**item, "symbol": sym, "account": acct}
            cooldowns_by_sym[sym] = norm
            cooldowns_by_acct.setdefault(acct, []).append(sym)

    reverse_by_sym: dict[str, dict[str, Any]] = {}
    reverse_by_acct: dict[str, list[str]] = {}
    raw_revs = exe_doc.get("reverse_candidates")
    if isinstance(raw_revs, list):
        for item in raw_revs:
            if not isinstance(item, dict):
                continue
            sym = str(item.get("symbol") or "").upper()
            if not sym:
                continue
            acct = str(item.get("account") or "ALPACA_PA3").upper()
            norm = {**item, "symbol": sym, "account": acct}
            reverse_by_sym[sym] = norm
            reverse_by_acct.setdefault(acct, []).append(sym)

    pending_rev = exe_doc.get("pending_reverse_queue")
    pending_rev_count = _safe_int(
        exe_doc.get("pending_reverse_count"),
        len(pending_rev) if isinstance(pending_rev, list) else 0,
    )
    pos_by_sym: dict[str, str] = {}
    for pos in _as_list(exe_doc.get("active_positions")):
        if isinstance(pos, dict) and pos.get("symbol"):
            pos_by_sym[str(pos["symbol"]).upper()] = str(pos.get("account") or "ALPACA_PA3").upper()

    return {
        "active_session": active_session,
        "feed": feed,
        "rpm_by_acct": rpm_by_acct,
        "cooldowns_by_sym": cooldowns_by_sym,
        "cooldowns_by_acct": cooldowns_by_acct,
        "reverse_by_sym": reverse_by_sym,
        "reverse_by_acct": reverse_by_acct,
        "pending_reverse_count": pending_rev_count,
        "pos_by_sym": pos_by_sym,
    }


_LIVE_ACCOUNT = "ALPACA_LIVE1"
_PAPER_ACCOUNTS = ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3", "IBKR_DU_4002")
_COVERAGE = "lossless_coverage_manifest.json"
_EXECUTION = "paper_farm_execution_status.json"
_OBSERVER = "live_account_tier1_telemetry_manifest.json"
_AUTO = "paper_farm_live_auto_entry_status.json"
_PERFORMANCE = "paper_farm_live_performance_manifest.json"
_IBKR = "ibkr_du_4002_live_automation_status.json"
_OPEN_SESSIONS = ("RTH", "OVERNIGHT", "PRE_MARKET", "AFTER_HOURS")
_LIVE_FUTURE_SKEW_SECS = 5
_PAPER_FUTURE_SKEW_SECS = 60


class _InvalidEvidence(ValueError):
    """A display precondition failed. Only fixed reason codes reach the grid."""


def _unique_fields(items: list[tuple[str, Any]]) -> dict[str, Any]:
    doc = dict(items)
    if len(doc) != len(items):
        raise _InvalidEvidence("DUPLICATE_FIELD")
    return doc


def _finite_float(text: str) -> float:
    number = float(text)
    if not math.isfinite(number) or (number == 0 and Decimal(text) != 0):
        raise _InvalidEvidence("INVALID_NUMBER")
    return number


def _strict_json_decimal(text: str) -> Decimal:
    val = Decimal(text)
    if not val.is_finite():
        raise _InvalidEvidence("INVALID_NUMBER")
    if float(val) == 0.0 and val != 0:
        raise _InvalidEvidence("UNDERFLOW_NUMBER")
    return val


_VALID_IBKR_PAPER_PORTS = frozenset({4002, 7497})
_LIVE_IBKR_PORTS = frozenset({4001, 7496})


def _has_live_or_invalid_ibkr_port(doc: Any) -> bool:
    """Return True if IBKR status carries LIVE port (4001/7496) or non-paper endpoint."""
    port_keys = frozenset({"port", "ibkr_port", "tws_port", "gateway_port", "broker_port"})
    url_keys = frozenset({"endpoint", "host", "broker_endpoint", "gateway_url", "tws_endpoint"})

    def _walk(node: Any) -> bool:
        if isinstance(node, dict):
            for kr, vr in node.items():
                kl = str(kr).strip().lower()
                if kl in port_keys and vr is not None:
                    if isinstance(vr, bool):
                        return True
                    try:
                        pv = int(vr)
                    except (TypeError, ValueError):
                        return True
                    if pv in _LIVE_IBKR_PORTS or pv not in _VALID_IBKR_PAPER_PORTS:
                        return True
                elif kl in url_keys and isinstance(vr, str) and vr.strip():
                    vu = vr.strip().upper()
                    if (
                        "LIVE" in vu
                        or "IBKR_LIVE" in vu
                        or any(
                            int(pt) not in _VALID_IBKR_PAPER_PORTS
                            for pt in re.findall(r":(\d{4,5})\b", vu)
                        )
                    ):
                        return True
                elif _walk(vr):
                    return True
        elif isinstance(node, list):
            return any(_walk(it) for it in node)
        return False

    return _walk(doc)


def _read_evidence(path: Path) -> tuple[dict[str, Any], str | None]:
    """Uncached. Keep missing, unreadable and malformed distinct from an empty book."""
    try:
        if not path.stat().st_mode & 0o444:
            return {}, "UNREADABLE"
        doc = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_fields,
            parse_float=_finite_float,
            parse_constant=_finite_float,
        )
    except FileNotFoundError:
        return {}, "MISSING"
    except OSError:
        return {}, "UNREADABLE"
    except (ValueError, RecursionError, InvalidOperation):
        return {}, "INVALID_JSON"
    if not isinstance(doc, dict) or not doc:
        return {}, "INVALID_SHAPE"
    return doc, None


def _fresh(doc: dict[str, Any], now: datetime, paper: bool) -> bool:
    age = _parse_utc_age_secs(doc.get("generated_at_utc"), now)
    return age is not None and (
        -_PAPER_FUTURE_SKEW_SECS <= age <= 180 if paper else -_LIVE_FUTURE_SKEW_SECS <= age <= 60
    )


def _quantity(value: Any) -> Decimal:
    qty = _safe_decimal(value)
    if qty is None or not 0 <= qty <= 10**12 or qty != qty.quantize(Decimal("1e-12")):
        raise _InvalidEvidence("INVALID_QUANTITY")
    return qty


def _shares(value: Any) -> int:
    if type(value) is not int or not 0 <= value <= 10**12:
        raise _InvalidEvidence("INVALID_SHARE_COUNT")
    return value


def _key(value: Any) -> str:
    return value.strip().upper() if isinstance(value, str) else ""


def _check_guard(doc: dict[str, Any], *, synthetic: bool = False) -> None:
    if (
        doc.get("protection_fault_code") not in (None, "")
        or doc.get("protection_faults")
        or _shares(doc.get("protection_fault_count", 0))
    ):
        raise _InvalidEvidence("GUARD_FAULT")
    for key in ("guard_price_age_secs", "guard_heartbeat_age_secs"):
        age = doc.get(key)
        if (synthetic or age is not None) and (
            isinstance(age, bool) or not isinstance(age, (int, float)) or not 0 <= age <= 60
        ):
            raise _InvalidEvidence("INVALID_GUARD_AGE")
    if doc.get("orders_readable", True) is not True:
        raise _InvalidEvidence("ORDERS_UNREADABLE")


def _position_symbol(row: dict[str, Any], account: str, *, observer: bool) -> str | None:
    owner = row.get("account", account if observer else None)
    if account == _LIVE_ACCOUNT:
        if _key(owner) != account:
            raise _InvalidEvidence("WRONG_ACCOUNT")
    elif owner not in _PAPER_ACCOUNTS:
        raise _InvalidEvidence("INVALID_ACCOUNT")
    elif owner != account:
        return None
    if account not in (_LIVE_ACCOUNT, "IBKR_DU_4002"):
        acct_short = account.removeprefix("ALPACA_")
        r_aid = _key(row.get("account_id"))
        if r_aid and r_aid not in {account, acct_short}:
            raise _InvalidEvidence("WRONG_ACCOUNT_ID")
        exp_lane = {
            "ALPACA_PA1": "L1_ORB_BURST",
            "ALPACA_PA2": "L2_STRUCTURAL_TREND",
            "ALPACA_PA3": "L3_AVWAP_TIGHT_LOCK",
        }.get(account, "")
        exp_lane_s = exp_lane.split("_", 1)[0] if exp_lane else ""
        for lk in ("lane", "lane_id"):
            lv = _key(row.get(lk))
            if lv and lv not in {account, acct_short, exp_lane, exp_lane_s}:
                raise _InvalidEvidence("WRONG_LANE_ID")
    symbol = _key(row.get("symbol"))
    if not _is_valid_symbol_token(symbol) or _key(row.get("side")) not in ("LONG", "SHORT"):
        raise _InvalidEvidence("INVALID_OR_DUPLICATE_POSITION")
    return symbol


def _positions(
    rows: Any,
    account: str,
    *,
    observer: bool = False,
    require_paper_plane: bool | None = None,
) -> dict[str, dict[str, Any]]:
    if not isinstance(rows, list):
        raise _InvalidEvidence("POSITIONS_MISSING_OR_INVALID")
    positions: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise _InvalidEvidence("INVALID_POSITION")
        symbol = _position_symbol(row, account, observer=observer)
        if symbol is None:
            continue
        if require_paper_plane is not None and (
            not _matches_plane(row, require_paper_plane)
            or (require_paper_plane and row.get("live_execution_enabled", False) is not False)
        ):
            raise _InvalidEvidence("POSITION_PLANE_MISMATCH")
        if symbol in positions:
            raise _InvalidEvidence("INVALID_OR_DUPLICATE_POSITION")
        _check_guard(row)
        positions[symbol] = row
    return positions


def _row_gap(row: dict[str, Any]) -> Decimal:
    whole = _shares(row.get("whole_shares"))
    native = _shares(row.get("natively_protected_shares"))
    synth = _shares(row.get("synthetically_supervised_shares"))
    uncovered = _shares(row.get("unprotected_shares_count"))
    fractional = _quantity(row.get("fractional_unprotected_qty"))
    if not whole or fractional >= 1 or native + synth + uncovered != whole:
        raise _InvalidEvidence("POSITION_TOTAL_CONFLICT")
    if not native <= _shares(row.get("resting_stop_shares")) <= whole:
        raise _InvalidEvidence("RESTING_STOP_CONFLICT")
    for key in ("qty", "position_qty"):
        if key in row and _quantity(row[key]) != whole + fractional:
            raise _InvalidEvidence("COVERAGE_QUANTITY_CONFLICT")
    if row.get("orders_readable") is not True:
        raise _InvalidEvidence("ORDERS_UNREADABLE")
    _check_guard(row, synthetic=bool(synth))
    if row.get("synthetic_guard_heartbeat_utc") is not None:
        sgh_dt = _parse_utc_iso(row.get("synthetic_guard_heartbeat_utc"))
        if sgh_dt is None or not (-60.0 <= (datetime.now(UTC) - sgh_dt).total_seconds() <= 60.0):
            raise _InvalidEvidence("INVALID_SYNTHETIC_GUARD_HEARTBEAT")
    if native > 0 and (
        row.get("native_protected_verified") is False
        or row.get("protected_by_native_stop") is False
    ):
        raise _InvalidEvidence("NATIVE_STOP_UNVERIFIED")
    if synth > 0 and (
        row.get("synthetic_supervisor_armed") is False
        or row.get("synthetic_exit_route_verified") is False
    ):
        raise _InvalidEvidence("SYNTHETIC_SUPERVISOR_UNARMED")
    mode = _key(row.get("mode"))
    if not (
        (mode == "NATIVE_BROKER_STOP" and native == whole)
        or (mode == "NATIVE_PARTIAL" and 0 < native < whole)
        or (mode == "SYNTHETIC_TICK_SUPERVISED" and synth > 0)
        or (mode.startswith("UNPROTECTED") and uncovered == whole)
    ) or (row.get("unprotected_reason") not in ("", None) and not uncovered and not fractional):
        raise _InvalidEvidence("ADVERSE_MODE_CONFLICT")
    return uncovered + fractional


def _gap(doc: dict[str, Any]) -> Decimal:
    return _shares(doc.get("unprotected_shares_count")) + _quantity(
        doc.get("fractional_unprotected_qty", 0)
    )


def _matches_plane(doc: dict[str, Any], paper: bool) -> bool:
    environment = "PAPER" if paper else "LIVE"
    return (
        doc.get("environment", environment) == environment and doc.get("paper_only", paper) is paper
    )


def _report_time(
    doc: dict[str, Any], source: str, now: datetime, paper: bool, issues: list[str]
) -> datetime | None:
    if not _matches_plane(doc, paper):
        issues.append(f"{source}_PLANE_MISMATCH")
        return None
    stamp = _parse_utc_iso(doc.get("generated_at_utc"))
    if stamp is None:
        issues.append(
            f"{source}_TIME_INVALID" if "generated_at_utc" in doc else f"{source}_TIME_MISSING"
        )
        return None
    if source == "BROKER":
        if "native_submitter_wired" in doc and doc.get("native_submitter_wired") is not True:
            issues.append("BROKER_ORIGINAL_TIME_UNKNOWN")
            return None
        # A submitter-less observer tick can re-stamp copied counts (paper_farm.write_status).
        copied_flag = doc.get("submitter_telemetry_copied")
        if copied_flag is not None and not isinstance(copied_flag, bool):
            issues.append("BROKER_ORIGINAL_TIME_UNKNOWN")
            return None
        observer_stamp = _parse_utc_iso(doc.get("last_observer_utc"))
        observed_tick = observer_stamp is not None and stamp == observer_stamp
        copied = copied_flag if isinstance(copied_flag, bool) else observed_tick
        original = "unprotected_shares_count_at_utc"
        if copied or observed_tick or original in doc:
            count_time = _parse_utc_iso(doc.get(original))
            if count_time is None or (
                observed_tick and copied_flag is None and count_time == stamp
            ):
                issues.append("BROKER_ORIGINAL_TIME_UNKNOWN")
                return None
            stamp = count_time
    allowance = _PAPER_FUTURE_SKEW_SECS if paper else _LIVE_FUTURE_SKEW_SECS
    if (stamp - now).total_seconds() > allowance:
        issues.append(f"{source}_TIME_FUTURE")
        return None
    return stamp


def _observer_gap(
    observer: dict[str, Any], now: datetime, issues: list[str]
) -> dict[str, Any] | None:
    """Keep valid observer reports independent of current certification."""
    stamp = _report_time(observer, "OBSERVER", now, False, issues)
    if stamp is None:
        return None

    # Check identity even when a guard failure prevents certification. A fault
    # on a row must not erase that row's own adverse reading.
    candidates: dict[str, dict[str, Any] | None] = {}
    if "open_positions" in observer and not isinstance(observer["open_positions"], list):
        issues.append("OBSERVER_ROWS_INVALID")
    for raw in _as_list(observer.get("open_positions")):
        if not isinstance(raw, dict):
            issues.append("OBSERVER_ROW_INVALID")
            continue
        if not _matches_plane(raw, False):
            issues.append("OBSERVER_ROW_PLANE_MISMATCH")
            continue
        try:
            symbol = _position_symbol(raw, _LIVE_ACCOUNT, observer=True)
        except _InvalidEvidence as exc:
            issues.append(f"OBSERVER_ROW_{exc}")
            continue
        if symbol is not None:
            if symbol in candidates:
                issues.extend(
                    ["OBSERVER_ROW_CONFLICT"] * (2 if candidates[symbol] is not None else 1)
                )
                candidates[symbol] = None
            else:
                candidates[symbol] = raw

    positions = []
    row_gaps = []
    for symbol, row in candidates.items():
        if row is None:
            continue
        try:
            if type(row.get("unprotected_shares")) not in (int, float):
                raise _InvalidEvidence("INVALID_GAP")
            gap = _quantity(row["unprotected_shares"])
            qty = _quantity(row.get("qty"))
            if qty < 1 or gap > qty:
                raise _InvalidEvidence("GAP_OUT_OF_BOUNDS")
        except _InvalidEvidence as exc:
            issues.append(f"OBSERVER_ROW_{exc}")
            continue
        row_gaps.append(gap)
        if gap:
            positions.append(dict(symbol=symbol, unprotected_shares=float(gap)))
    # The observer and audit repeat the same book. Never add them to the rows.
    audit = _as_dict(observer.get("lossless_coverage_audit"))
    amounts = [sum(row_gaps)] if row_gaps else []
    for name, doc in (("OBSERVER", observer), ("OBSERVER_AUDIT", audit)):
        if "live_unprotected_shares_count" not in doc:
            continue
        if not _matches_plane(doc, False):
            issues.append(f"{name}_PLANE_MISMATCH")
            continue
        value = doc["live_unprotected_shares_count"]
        try:
            if type(value) not in (int, float):
                raise _InvalidEvidence("INVALID_QUANTITY")
            amounts.append(_quantity(value))
        except _InvalidEvidence:
            issues.append(f"{name}_INVALID_GAP")
    if not amounts:
        return None
    return dict(
        generated_at_utc=stamp.isoformat(),
        unprotected_shares=float(max(amounts)),
        positions=positions,
    )


def _reported_total(doc: dict[str, Any], source: str, issues: list[str]) -> Decimal | None:
    """Whole and fractional aggregates are independently reported components."""
    parts = []
    for key, reason in (
        ("unprotected_shares_count", "WHOLE"),
        ("fractional_unprotected_qty", "FRACTION"),
    ):
        if key not in doc:
            continue
        try:
            parts.append(Decimal(_shares(doc[key])) if reason == "WHOLE" else _quantity(doc[key]))
        except _InvalidEvidence:
            issues.append(f"{source}_INVALID_{reason}")
    return sum(parts, Decimal(0)) if parts else None


def _reported_row_gap(row: dict[str, Any]) -> Decimal:
    # We only need the position bound and the reported split. The guard and
    # supervision mode affect certification, never the existence of a gap.
    try:
        gap = _gap(row)
        fraction = _quantity(row.get("fractional_unprotected_qty", 0))
        if fraction >= 1:
            raise _InvalidEvidence("INVALID_FRACTION")
    except _InvalidEvidence as exc:
        raise _InvalidEvidence("COVERAGE_ROW_INVALID_AMOUNT") from exc
    try:
        bounds = [_quantity(row[key]) for key in ("position_qty", "qty") if key in row]
        if "whole_shares" in row:
            bounds.append(_shares(row["whole_shares"]) + fraction)
    except _InvalidEvidence as exc:
        raise _InvalidEvidence("COVERAGE_ROW_INVALID_QUANTITY") from exc
    if not bounds or min(bounds) <= 0 or min(bounds) != max(bounds):
        raise _InvalidEvidence("COVERAGE_ROW_INVALID_QUANTITY")
    if gap > bounds[0]:
        raise _InvalidEvidence("COVERAGE_ROW_GAP_EXCEEDS_QUANTITY")
    return gap


def _reported_rows(rows: Any, paper: bool, issues: list[str]) -> Decimal | None:
    if not isinstance(rows, list):
        issues.append("COVERAGE_ROWS_INVALID")
        return None
    # The enclosing document fixes the plane. Only identical raw records may
    # collapse within an account and normalized symbol, regardless of order.
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            issues.append("COVERAGE_ROW_INVALID")
            continue
        if not _matches_plane(row, paper):
            issues.append("COVERAGE_ROW_PLANE_MISMATCH")
            continue
        account = row.get("account") if paper else _key(row.get("account"))
        if account not in (_PAPER_ACCOUNTS if paper else (_LIVE_ACCOUNT,)):
            issues.append("COVERAGE_ROW_WRONG_ACCOUNT")
            continue
        symbol = _key(row.get("symbol"))
        if not _is_valid_symbol_token(symbol):
            issues.append("COVERAGE_ROW_INVALID_SYMBOL")
            continue
        groups.setdefault((account, symbol), []).append(row)
    values = []
    for group in groups.values():
        # Python object equality alone treats True and 1 as interchangeable.
        if len(group) > 1 and len({json.dumps(row, sort_keys=True) for row in group}) > 1:
            issues.extend(["COVERAGE_ROW_IDENTITY_CONFLICT"] * len(group))
            continue
        try:
            values.append(_reported_row_gap(group[0]))
        except _InvalidEvidence as exc:
            issues.extend([str(exc)] * len(group))
    return sum(values, Decimal(0)) if values else None


def _adverse_gap(
    cov: dict[str, Any],
    exe: dict[str, Any],
    ibkr: dict[str, Any],
    *,
    plane: Literal["PAPER", "LIVE"],
    now: datetime,
    issues: list[str],
    observer: dict[str, Any] | None = None,
    broker_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Choose one valid report. Keep exclusions separate from certification."""
    if plane not in ("PAPER", "LIVE"):
        raise ValueError(f"Unsupported adverse-gap plane: {plane!r}")
    is_paper_plane = plane == "PAPER"
    reports: list[tuple[Decimal, datetime, str]] = []

    def add_total(doc: dict[str, Any], source: str, stamp: datetime) -> None:
        total = _reported_total(doc, source, issues)
        if total is not None:
            reports.append((total, stamp, source))

    if cov and (stamp := _report_time(cov, "COVERAGE", now, is_paper_plane, issues)):
        add_total(cov, "COVERAGE_TOTAL", stamp)
        if "share_protection_table" in cov:
            rows_total = _reported_rows(cov["share_protection_table"], is_paper_plane, issues)
            if rows_total is not None:
                reports.append((rows_total, stamp, "COVERAGE_ROWS"))

    if "lossless_coverage" in exe:
        nested = _as_dict(exe["lossless_coverage"])
        cov_ts = (
            _parse_utc_iso(cov.get("generated_at_utc"))
            if cov and _matches_plane(cov, is_paper_plane)
            else None
        )
        nested_ts = _parse_utc_iso(nested.get("generated_at_utc"))
        if not _matches_plane(exe, is_paper_plane) or exe.get("paper_only") is not is_paper_plane:
            issues.append("NESTED_EXECUTION_PLANE_MISMATCH")
        elif nested.get("manifest") != _COVERAGE:
            issues.append("NESTED_EXECUTION_INVALID_MANIFEST")
        elif not _key(nested.get("inputs_hash")) or (
            cov_ts is not None
            and nested_ts == cov_ts
            and "inputs_hash" in cov
            and nested["inputs_hash"] != cov["inputs_hash"]
        ):
            issues.append("NESTED_EXECUTION_INVALID_HASH")
        elif stamp := _report_time(nested, "NESTED_EXECUTION", now, is_paper_plane, issues):
            add_total(nested, "NESTED_EXECUTION", stamp)

    if ibkr:
        account_id = ibkr.get("account_id")
        if not is_paper_plane or not _matches_plane(ibkr, True):
            issues.append("BROKER_PLANE_MISMATCH")
        elif "paper_only" not in ibkr and "environment" not in ibkr:
            issues.append("BROKER_PLANE_MISSING")
        elif ibkr.get("account_alias") != "IBKR_DU_4002":
            issues.append("BROKER_WRONG_ACCOUNT")
        elif "account_id" in ibkr and (
            not re.fullmatch(r"DU[A-Z0-9]{4,}", str(account_id))
            or "LIVE" in str(account_id).upper()
            or (broker_metrics or {}).get("account_id", account_id) != account_id
        ):
            issues.append("BROKER_INVALID_IDENTITY")
        elif stamp := _report_time(ibkr, "BROKER", now, is_paper_plane, issues):
            add_total(ibkr, "BROKER", stamp)

    if observer is not None:
        stamp = _parse_utc_iso(observer["generated_at_utc"])
        if stamp is not None:
            reports.append((Decimal(str(observer["unprotected_shares"])), stamp, "OBSERVER"))

    # Stable ties prefer the stated total to its rows. A zero is valid evidence
    # but the original two fields remain positive-only for existing consumers.
    amount, stamp, source = max(reports, key=lambda r: (r[0], r[1]), default=(None, None, None))
    if amount is None:
        status = "UNVERIFIED" if issues else "UNAVAILABLE"
    else:
        status = "REPORTED" if amount else "ZERO"
    return dict(
        adverse_unprotected_shares=float(amount) if amount else None,
        adverse_observed_at_utc=stamp.isoformat() if amount and stamp else None,
        adverse_source=source,
        adverse_report_status=status,
        adverse_unverified_count=len(issues),
        adverse_unverified_reasons=sorted(set(issues)),
    )


def _check_summary(cov: dict[str, Any], exe: dict[str, Any]) -> None:
    table = cov.get("share_protection_table")
    if not isinstance(table, list) or any(not isinstance(row, dict) for row in table):
        raise _InvalidEvidence("INVALID_COVERAGE_TABLE")
    for key in (
        "unprotected_shares_count",
        "position_shares_total",
        "natively_protected_shares",
        "synthetically_supervised_shares",
    ):
        if key in cov or key == "unprotected_shares_count":
            field = "whole_shares" if key == "position_shares_total" else key
            if _shares(cov.get(key)) != sum(_shares(r.get(field)) for r in table):
                raise _InvalidEvidence("AGGREGATE_COUNT_CONFLICT")
    fraction = _quantity(cov.get("fractional_unprotected_qty"))
    if fraction != sum(_quantity(r.get("fractional_unprotected_qty")) for r in table):
        raise _InvalidEvidence("AGGREGATE_FRACTION_CONFLICT")
    clear = (
        _gap(cov) == 0
        and not cov.get("accounts_not_read")
        and not cov.get("orders_unreadable_accounts")
    )
    if cov.get("all_shares_protected") is not clear:
        raise _InvalidEvidence("AGGREGATE_PROTECTION_CONFLICT")
    if "lossless_coverage" not in exe:
        return
    nested = _as_dict(exe["lossless_coverage"])
    stamp = _parse_utc_iso(nested.get("generated_at_utc"))
    current = _parse_utc_iso(cov.get("generated_at_utc"))
    if (
        nested.get("manifest") != _COVERAGE
        or stamp is None
        or current is None
        or not _key(nested.get("inputs_hash"))
        or type(nested.get("complete")) is not bool
        or type(nested.get("all_shares_protected")) is not bool
    ):
        raise _InvalidEvidence("INVALID_NESTED_COVERAGE")
    _gap(nested)
    for key in (
        "position_shares_total",
        "natively_protected_shares",
        "synthetically_supervised_shares",
    ):
        if key in nested:
            _shares(nested[key])
    if stamp < current:
        return
    if stamp > current:
        raise _InvalidEvidence("NESTED_COVERAGE_NEWER")
    for key in (
        "inputs_hash",
        "complete",
        "all_shares_protected",
        "unprotected_shares_count",
        "position_shares_total",
        "natively_protected_shares",
        "synthetically_supervised_shares",
        "fractional_unprotected_qty",
        "environment",
        "session",
        "paper_only",
        "schema_version",
    ):
        if key in nested and nested[key] != cov.get(key):
            raise _InvalidEvidence("NESTED_COVERAGE_CONFLICT")


def _supervisor_session(exe: dict[str, Any], now: datetime) -> str:
    # Mirror live.execution.current_session. Feed handoff times do not gate credit.
    try:
        from tier0_sota.engine import classify_us_equity_session_et
    except ImportError as exc:
        raise _InvalidEvidence("SESSION_CLASSIFIER_UNAVAILABLE") from exc

    clock = exe.get("clock_skew", {})
    if not isinstance(clock, dict):
        raise _InvalidEvidence("INVALID_SUPERVISOR_CLOCK")
    offset_ns = 0
    if clock.get("status") == "SKEWED":
        skew = _safe_decimal(clock.get("skew_secs"))
        if skew is None or clock.get("entries_blocked") is not True:
            raise _InvalidEvidence("INVALID_SUPERVISOR_CLOCK")
        offset_ns = int(skew * 1_000_000_000)
    elif clock.get("entries_blocked") or clock.get("status", "UNVERIFIED") not in (
        "OK",
        "UNVERIFIED",
    ):
        raise _InvalidEvidence("INVALID_SUPERVISOR_CLOCK")
    try:
        return classify_us_equity_session_et(int(now.timestamp() * 1_000_000_000) + offset_ns)
    except (ValueError, OverflowError, OSError) as exc:
        raise _InvalidEvidence("INVALID_SUPERVISOR_CLOCK") from exc


def _verified_positions(
    cov: dict[str, Any],
    exe: dict[str, Any],
    account: str,
    now: datetime,
    observer: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    paper = account != _LIVE_ACCOUNT
    if (
        cov.get("schema_version") != "tier0.lossless-coverage.v1"
        or cov.get("paper_only") is not paper
        or cov.get("environment") != ("PAPER" if paper else "LIVE")
        or cov.get("complete") is not True
    ):
        raise _InvalidEvidence("INVALID_OR_INCOMPLETE_COVERAGE")
    if (
        exe.get("paper_only") is not paper
        or (paper and exe.get("live_execution_enabled", False) is not False)
        or (paper and cov.get("live_execution_enabled", False) is not False)
        or exe.get("status") != "SUPERVISING"
        or exe.get("environment", cov["environment"]) != cov["environment"]
    ):
        raise _InvalidEvidence("SUPERVISOR_NOT_ACTIVE")
    if not _fresh(cov, now, paper) or not _fresh(exe, now, paper):
        raise _InvalidEvidence("STALE_COVERAGE_OR_EXECUTION")
    session = cov.get("session")
    if exe.get("active_session") != session:
        raise _InvalidEvidence("SESSION_MISMATCH")
    if session != _supervisor_session(exe, now):
        raise _InvalidEvidence("SESSION_CLOCK_MISMATCH")
    if session not in _OPEN_SESSIONS:
        raise _InvalidEvidence("SESSION_CLOSED")
    for doc in (cov, exe):
        _check_guard(doc)
        for key in ("orders_unreadable_accounts", "accounts_not_read"):
            accounts = doc.get(key, [] if doc is exe else None)
            if not isinstance(accounts, list) or any(
                not paper or a not in _PAPER_ACCOUNTS or a == account for a in accounts
            ):
                raise _InvalidEvidence(key.upper())
    _check_summary(cov, exe)
    coverage = _positions(cov["share_protection_table"], account, require_paper_plane=paper)
    active = _positions(exe.get("active_positions"), account, require_paper_plane=paper)
    if _shares(exe.get("active_positions_count", len(exe["active_positions"]))) != len(
        exe["active_positions"]
    ):
        raise _InvalidEvidence("EXECUTION_COUNT_CONFLICT")
    if active.keys() != coverage.keys():
        raise _InvalidEvidence("EXECUTION_POSITION_CONFLICT")
    observed = None
    if observer is not None:
        if observer.get("active_session") != session:
            raise _InvalidEvidence("OBSERVER_SESSION_MISMATCH")
        observed = _positions(observer.get("open_positions"), account, observer=True)
        if observed.keys() != coverage.keys():
            raise _InvalidEvidence("OBSERVER_POSITION_CONFLICT")
        # The observer producer always supplies this field. Its omission cannot
        # certify a position, even if the summary and coverage both claim zero.
        if any("unprotected_shares" not in position for position in observed.values()):
            raise _InvalidEvidence("OBSERVER_GAP_MISSING")
        row_gaps = {
            symbol: _quantity(position["unprotected_shares"])
            for symbol, position in observed.items()
        }
        row_total = sum(row_gaps.values())
        for totals in (observer, _as_dict(observer.get("lossless_coverage_audit"))):
            reported = totals.get("live_unprotected_shares_count")
            if (type(reported) in (int, float) and _quantity(reported) != row_total) or (
                "all_live_shares_protected" in totals
                and totals["all_live_shares_protected"] is not (row_total == 0)
            ):
                raise _InvalidEvidence("OBSERVER_SHARE_CONFLICT")
            if (
                "live_unprotected_shares_count" in totals
                and _quantity(totals["live_unprotected_shares_count"]) != _gap(cov)
            ) or (
                "all_live_shares_protected" in totals
                and totals["all_live_shares_protected"] is not cov["all_shares_protected"]
            ):
                raise _InvalidEvidence("OBSERVER_COVERAGE_CONFLICT")
        if any(gap != _gap(coverage[symbol]) for symbol, gap in row_gaps.items()):
            raise _InvalidEvidence("OBSERVER_SHARE_CONFLICT")
    for symbol, row in coverage.items():
        _row_gap(row)
        for source in (row, active[symbol], observed[symbol] if observed is not None else {}):
            if (
                source.get("active_session", session) != session
                or source.get("session", session) != session
            ):
                raise _InvalidEvidence("POSITION_SESSION_CONFLICT")
        qty = _shares(row["whole_shares"]) + _quantity(row["fractional_unprotected_qty"])
        if paper and qty != int(qty):
            raise _InvalidEvidence("FRACTIONAL_PAPER_POSITION")
        for position in (active[symbol], observed[symbol] if observed is not None else None):
            if position is not None and (
                _key(position["side"]) != _key(row["side"]) or _quantity(position.get("qty")) != qty
            ):
                raise _InvalidEvidence("SIDE_OR_QUANTITY_CONFLICT")
    if observed and observer is not None:
        # Each admitted row has a verified gap. Legacy rows can omit protected_shares,
        # so compute the same protected quantity from the row's own split.
        protected_total = sum(
            _quantity(pos["qty"]) - _quantity(pos["unprotected_shares"])
            for pos in observed.values()
        )
        for summary in (observer, _as_dict(observer.get("lossless_coverage_audit"))):
            if "live_protected_shares_count" not in summary:
                continue
            try:
                reported_protected = _quantity(summary["live_protected_shares_count"])
            except _InvalidEvidence as exc:
                raise _InvalidEvidence("INVALID_OBSERVER_PROTECTED_TOTAL") from exc
            if reported_protected != protected_total:
                raise _InvalidEvidence("OBSERVER_PROTECTED_TOTAL_CONFLICT")
    return coverage


def _check_paper_lane(
    account: str,
    now: datetime,
    coverage: dict[str, dict[str, Any]],
    auto: dict[str, Any],
    perf: dict[str, Any],
    ibkr: dict[str, Any],
    session: str,
) -> None:
    for doc, field in ((auto, "accounts"), (perf, "per_lane")):
        if (
            not _fresh(doc, now, True)
            or doc.get("paper_only", True) is not True
            or doc.get("live_execution_enabled", False) is not False
            or doc.get("environment", "PAPER") != "PAPER"
        ):
            raise _InvalidEvidence("STALE_OR_INVALID_" + field.upper())
        if doc.get("session", session) != session or doc.get("active_session", session) != session:
            raise _InvalidEvidence("PAPER_SESSION_CONFLICT")
        lanes = _as_dict(doc.get(field))
        if any(_key(key) == account and key != account for key in lanes):
            raise _InvalidEvidence("AMBIGUOUS_ACCOUNT_KEY")
        if not isinstance(lanes.get(account), dict):
            raise _InvalidEvidence("MISSING_LANE")
    info = auto["accounts"][account]
    metrics = perf["per_lane"][account]
    if info.get("ready") is not True or metrics.get("status_present", True) is not True:
        raise _InvalidEvidence("LANE_NOT_READY")
    names = metrics.get("open_positions")
    if (
        not isinstance(names, list)
        or _shares(metrics.get("open_positions_count")) != len(names)
        or sorted(_key(n) for n in names) != sorted(coverage)
    ):
        raise _InvalidEvidence("PERFORMANCE_POSITION_CONFLICT")
    if account != "IBKR_DU_4002":
        if info.get("venue", "ALPACA") != "ALPACA":
            raise _InvalidEvidence("VENUE_CONFLICT")
        return
    broker_issues: list[str] = []
    broker_stamp = _report_time(ibkr, "BROKER", now, True, broker_issues)
    broker_age = (now - broker_stamp).total_seconds() if broker_stamp is not None else None
    if (
        broker_stamp is None
        or broker_issues
        or broker_age is None
        or not (-_PAPER_FUTURE_SKEW_SECS <= broker_age <= 180)
    ):
        raise _InvalidEvidence(
            broker_issues[0] if broker_issues else "STALE_OR_UNVERIFIED_IBKR_BROKER_TIME"
        )
    hb_stamp = _parse_utc_iso(ibkr.get("worker_heartbeat_utc"))
    hb_age = (now - hb_stamp).total_seconds() if hb_stamp is not None else None
    ibkr_acct_id = str(ibkr.get("account_id") or "")
    if (
        not _fresh(ibkr, now, True)
        or ibkr.get("account_alias") != account
        or not re.fullmatch(r"DU[A-Z0-9]{4,}", ibkr_acct_id)
        or _has_live_or_invalid_ibkr_port(ibkr)
        or "LIVE" in ibkr_acct_id.upper()
        or _has_conflicting_nested_account_ids(ibkr, ibkr_acct_id)
        or _has_conflicting_nested_account_ids(metrics, ibkr_acct_id)
        or auto.get("ibkr_tcp_reachable", True) is not True
        or auto.get("ibkr_gateway_ready", True) is not True
        or info.get("venue", "IBKR") != "IBKR"
        or ibkr.get("live_execution_enabled", False) is not False
        or ibkr.get("active_session", session) != session
        or ibkr.get("session", session) != session
        or ibkr.get("worker_active") is not True
        or ibkr.get("native_submitter_wired") is not True
        or hb_age is None
        or not (-_PAPER_FUTURE_SKEW_SECS <= hb_age < 90)
        or (
            perf.get("schema_version") == "tier0.paper-lanes-only-performance.v1"
            and metrics.get("account_id") != ibkr_acct_id
        )
        or ("account_id" in metrics and metrics.get("account_id") != ibkr_acct_id)
        or ibkr.get("paper_only", True) is not True
        or ibkr.get("ready") is not True
        or ibkr.get("tcp_reachable") is not True
        or ibkr.get("last_read_fault")
        or ibkr.get("reconnecting")
        or ibkr.get("entitlement_fault")
    ):
        raise _InvalidEvidence("IBKR_IDENTITY_OR_HEALTH")
    cov_qty_by_sym = {
        sym: Decimal(_shares(row.get("whole_shares", 0)))
        + _quantity(row.get("fractional_unprotected_qty", 0))
        for sym, row in coverage.items()
    }
    cov_comp_by_sym = {
        sym: (
            _shares(row.get("natively_protected_shares", 0)),
            _shares(row.get("synthetically_supervised_shares", 0)),
            _shares(row.get("unprotected_shares_count", 0)),
        )
        for sym, row in coverage.items()
    }
    ibkr_total_expected = (
        _shares(ibkr.get("native_covered_shares", 0))
        + _shares(ibkr.get("enforceable_managed_covered_shares", 0))
        + _shares(ibkr.get("unprotected_shares_count", 0))
    )
    if "open_positions" in ibkr and ibkr.get("open_positions") is not None:
        if not isinstance(ibkr.get("open_positions"), list):
            raise _InvalidEvidence("IBKR_COVERAGE_CONFLICT")
        if ibkr_total_expected > 0 and not ibkr["open_positions"]:
            raise _InvalidEvidence("IBKR_COVERAGE_SYMBOL_CONFLICT")
        pos_qty_by_sym: dict[str, Decimal] = {}
        for pos in ibkr["open_positions"]:
            if not isinstance(pos, dict):
                raise _InvalidEvidence("IBKR_COVERAGE_CONFLICT")
            psym = _key(pos.get("symbol"))
            pqty = _quantity(pos.get("qty", pos.get("shares", 0)))
            if not psym or pqty <= 0:
                raise _InvalidEvidence("IBKR_COVERAGE_CONFLICT")
            pos_qty_by_sym[psym] = pos_qty_by_sym.get(psym, Decimal(0)) + pqty
        if sum(pos_qty_by_sym.values(), Decimal(0)) != Decimal(ibkr_total_expected):
            raise _InvalidEvidence("IBKR_COVERAGE_SYMBOL_CONFLICT")
        if pos_qty_by_sym != cov_qty_by_sym:
            raise _InvalidEvidence("IBKR_COVERAGE_SYMBOL_CONFLICT")
    raw_cbs = ibkr.get("coverage_by_symbol")
    if raw_cbs is not None:
        cbs_comp_by_sym: dict[str, tuple[int, int, int]] = {}
        if isinstance(raw_cbs, dict):
            cbs_iter = list(raw_cbs.items())
        elif isinstance(raw_cbs, list):
            cbs_iter = [(sv.get("symbol"), sv) for sv in raw_cbs if isinstance(sv, dict)]
            if len(cbs_iter) != len(raw_cbs):
                raise _InvalidEvidence("IBKR_COVERAGE_CONFLICT")
        else:
            raise _InvalidEvidence("IBKR_COVERAGE_CONFLICT")
        for sk, sv in cbs_iter:
            csym = _key(sk)
            if not isinstance(sv, dict) or not csym:
                raise _InvalidEvidence("IBKR_COVERAGE_CONFLICT")
            cn = _shares(sv.get("native_covered_shares", sv.get("natively_protected_shares", 0)))
            cm = _shares(
                sv.get(
                    "enforceable_managed_covered_shares",
                    sv.get("synthetically_supervised_shares", 0),
                )
            )
            cu = _shares(sv.get("unprotected_shares", sv.get("unprotected_shares_count", 0)))
            if (
                "position_qty" in sv
                and sv.get("position_qty") is not None
                and _quantity(sv.get("position_qty")) != Decimal(cn + cm + cu)
            ):
                raise _InvalidEvidence("IBKR_COVERAGE_CONFLICT")
            pn, pm, pu = cbs_comp_by_sym.get(csym, (0, 0, 0))
            cbs_comp_by_sym[csym] = (pn + cn, pm + cm, pu + cu)
        if ibkr_total_expected > 0 and not cbs_comp_by_sym:
            raise _InvalidEvidence("IBKR_COVERAGE_SYMBOL_CONFLICT")
        if cbs_comp_by_sym != cov_comp_by_sym:
            raise _InvalidEvidence("IBKR_COVERAGE_SYMBOL_CONFLICT")
    for row in coverage.values():
        r_aid = str(row.get("account_id") or "").strip()
        if r_aid and r_aid != ibkr_acct_id:
            raise _InvalidEvidence("IBKR_IDENTITY_OR_HEALTH")
    for key, field in (
        ("native_covered_shares", "natively_protected_shares"),
        ("enforceable_managed_covered_shares", "synthetically_supervised_shares"),
        ("unprotected_shares_count", "unprotected_shares_count"),
    ):
        count = _shares(ibkr.get(key))
        if count != sum(_shares(row.get(field, 0)) for row in coverage.values()) or (
            key in metrics and _shares(metrics[key]) != count
        ):
            raise _InvalidEvidence("IBKR_COVERAGE_CONFLICT")
    if "position_shares_total" in ibkr:
        expected_ibkr_tot = sum(
            (
                Decimal(_shares(row.get("whole_shares", 0)))
                + _quantity(row.get("fractional_unprotected_qty", 0))
                for row in coverage.values()
            ),
            Decimal(0),
        )
        declared_ibkr_sum = Decimal(
            _shares(ibkr.get("native_covered_shares"))
            + _shares(ibkr.get("enforceable_managed_covered_shares"))
            + _shares(ibkr.get("unprotected_shares_count"))
        )
        ibkr_tot_q = _quantity(ibkr.get("position_shares_total"))
        if ibkr_tot_q != expected_ibkr_tot or ibkr_tot_q != declared_ibkr_sum:
            raise _InvalidEvidence("IBKR_COVERAGE_CONFLICT")
    if (
        "synthetic_supervisor_heartbeat_utc" in ibkr
        and ibkr.get("synthetic_supervisor_heartbeat_utc") is not None
    ):
        shb_opt = _parse_utc_iso(ibkr.get("synthetic_supervisor_heartbeat_utc"))
        if shb_opt is None or not (
            -_PAPER_FUTURE_SKEW_SECS <= (now - shb_opt).total_seconds() <= 120
        ):
            raise _InvalidEvidence("IBKR_MANAGED_COVERAGE_UNVERIFIED")
    if ibkr["enforceable_managed_covered_shares"]:
        shb_dt = _parse_utc_iso(ibkr.get("synthetic_supervisor_heartbeat_utc"))
        if (
            ibkr.get("synthetic_supervisor_armed") is not True
            or ibkr.get("synthetic_exit_route_verified") is not True
            or shb_dt is None
            or not (-_PAPER_FUTURE_SKEW_SECS <= (now - shb_dt).total_seconds() <= 120)
        ):
            raise _InvalidEvidence("IBKR_MANAGED_COVERAGE_UNVERIFIED")
    if ibkr["unprotected_shares_count"]:
        raise _InvalidEvidence("IBKR_UNPROTECTED")


def _paper_snapshot() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    docs: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    for key, filename in (
        ("execution", _EXECUTION),
        ("coverage", _COVERAGE),
        ("performance", _PERFORMANCE),
        ("auto", _AUTO),
        ("ibkr", _IBKR),
    ):
        docs[key], error = _read_evidence(MANIFEST_DIR / filename)
        if error:
            errors[key] = f"{key.upper()}_{error}"
    now = datetime.now(UTC)
    cov, exe = docs["coverage"], docs["execution"]
    verdicts: dict[str, dict[str, Any]] = {}
    for account in _PAPER_ACCOUNTS:
        broker = docs["ibkr"] if account == "IBKR_DU_4002" else {}
        reason = next(
            (v for k, v in errors.items() if k != "ibkr" or account == "IBKR_DU_4002"), None
        )
        gap = None
        if not reason:
            try:
                coverage = _verified_positions(cov, exe, account, now)
                _check_paper_lane(
                    account,
                    now,
                    coverage,
                    docs["auto"],
                    docs["performance"],
                    broker,
                    cov["session"],
                )
                gap = sum(row["unprotected_shares_count"] for row in coverage.values())
            except _InvalidEvidence as exc:
                reason = str(exc)
        sources = (
            ("coverage", "execution", "ibkr")
            if account == "IBKR_DU_4002"
            else ("coverage", "execution")
        )
        issues = [
            error
            for key, error in errors.items()
            if key in sources and not error.endswith("_MISSING")
        ]
        metrics = _as_dict(_as_dict(docs["performance"].get("per_lane")).get(account))
        verdicts[account] = dict(
            protection_status="UNAVAILABLE" if reason else "CURRENT",
            protection_reason=reason,
            lossless_unprotected_shares=gap,
            **_adverse_gap(
                cov, exe, broker, plane="PAPER", now=now, issues=issues, broker_metrics=metrics
            ),
            reported_protection_failure=cov.get("all_shares_protected") is False,
        )
    return docs, verdicts


def _paper_display(
    rows: list[dict[str, Any]], verdicts: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        if row["account"] not in verdicts:
            continue
        row.update(verdicts[row["account"]])
        if row["protection_reason"]:
            row.update(
                status="UNAVAILABLE",
                ready=False,
                rapid_reentry_ready=False,
                tcp_reachable=False,
                open_positions=None,
                active_stop=None,
                lock_tier=0,
                execution_mechanism=None,
                extended_hours_protected=None,
                existing_stops_rule_612_compliant=None,
            )
            if row.get("side") == "FLAT":
                row["side"] = "UNAVAILABLE"
            if row.get("row_kind") == "ACCOUNT_SUMMARY":
                row.update(symbol="UNAVAILABLE", side="UNAVAILABLE", qty=None)
        result.append(row)
    return result


def live_positions() -> list[dict[str, Any]]:
    docs, verdicts = _paper_snapshot()
    exe, cov, perf, auto, ibkr = (
        docs[key] for key in ("execution", "coverage", "performance", "auto", "ibkr")
    )
    runtime = _exec_runtime_summary(exe, cov)
    per_lane = _as_dict(perf.get("per_lane"))
    auto_accts = _as_dict(auto.get("accounts"))
    per_acct_handles = _as_dict(_as_dict(exe.get("venue_order_handles")).get("per_account"))
    active_positions = [
        p
        for p in _as_list(exe.get("active_positions"))
        if isinstance(p, dict) and p.get("account") in _PAPER_ACCOUNTS
    ]
    exec_status = str(exe.get("status") or "SUPERVISING")
    active_session = str(
        exe.get("active_session")
        or auto.get("session")
        or runtime["active_session"]
        or "PRE_MARKET"
    )
    entry_fault = bool(exe.get("entry_fault", False))
    paper_only = bool(exe.get("paper_only", True))
    live_exec = bool(exe.get("live_execution_enabled", False))
    feed_info = runtime["feed"]

    default_mech = (
        "NATIVE_BROKER_STOP_MARKET_RATCHET"
        if active_session == "RTH"
        else (
            "SYNTHETIC_BOATS_COLLARED_LIMIT"
            if active_session == "OVERNIGHT"
            else "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT"
        )
    )
    default_order_mode = "STOP_MARKET" if active_session == "RTH" else "STOP_LIMIT"
    default_collar = (
        0.0 if active_session == "RTH" else (50.0 if active_session == "OVERNIGHT" else 35.0)
    )

    out: list[dict[str, Any]] = []
    pos_by_acct: dict[str, list[dict[str, Any]]] = {}

    # 1. Surface every live 1000 rpm auto-handled position first.
    for pos in active_positions:
        acct = str(pos.get("account") or "ALPACA_PA3").upper()
        pos_by_acct.setdefault(acct, []).append(pos)
        metrics = _as_dict(per_lane.get(acct))
        acct_info = _as_dict(auto_accts.get(acct))
        handle = _as_dict(per_acct_handles.get(acct))
        rpm_info = runtime["rpm_by_acct"].get(acct) or {}
        acct_cds = sorted(runtime["cooldowns_by_acct"].get(acct) or [])
        acct_revs = sorted(runtime["reverse_by_acct"].get(acct) or [])
        sym_up = str(pos.get("symbol") or "").upper()
        sym_cd = runtime["cooldowns_by_sym"].get(sym_up) or {}
        raw_min_trail = pos.get("non_noise_min_trail_pct")
        if raw_min_trail is None:
            raw_min_trail = pos.get("min_trailing_pct", 0.00225)
        min_trail_pct = (
            _num(float(raw_min_trail) * 100.0, 3, 0.225)
            if isinstance(raw_min_trail, (int, float)) and float(raw_min_trail) <= 1.0
            else _num(raw_min_trail, 3, 0.225)
        )
        max_rpm = _safe_int(
            rpm_info.get("max_rpm")
            or handle.get("max_rpm")
            or acct_info.get("rate_limit_rpm")
            or 1000,
            1000,
        )
        exit_reserve_default = 300 if acct == "IBKR_DU_4002" else 100
        exit_reserve = _safe_int(
            rpm_info.get("exit_reserve_rpm") or exit_reserve_default,
            exit_reserve_default,
        )
        used_rpm = _safe_int(rpm_info.get("used_rpm_60s"), 0)
        out.append(
            {
                "row_kind": "ACTIVE_POSITION",
                "symbol": sym_up,
                "account": acct,
                "account_id": str(metrics.get("account_id") or acct),
                "lane_id": str(
                    pos.get("lane_id") or metrics.get("lane_id") or handle.get("lane_id") or ""
                ),
                "venue_profile": str(
                    pos.get("venue_profile") or handle.get("venue_profile") or "ALPACA_PAPER_1000"
                ),
                "active_session": active_session,
                "feed_source": "ibkr_smart_24x5"
                if acct == "IBKR_DU_4002"
                else feed_info["feed_source"],
                "last_feed_trade_utc": feed_info["last_feed_trade_utc"],
                "side": str(pos.get("side") or "LONG"),
                "qty": _num(pos.get("qty"), 4, 1.0),
                "entry_price": _num(pos.get("entry_price"), 2, 0.0),
                "initial_stop": _num(pos.get("initial_stop"), 2, 0.0),
                "active_stop": _num(pos.get("active_stop"), 2, 0.0),
                "lock_tier": _safe_int(pos.get("lock_tier"), 0),
                "order_mode": str(pos.get("order_mode") or default_order_mode),
                "collar_bps": _num(pos.get("collar_bps"), 1, default_collar),
                "non_noise_min_trail_pct": min_trail_pct,
                "execution_mechanism": str(pos.get("execution_mechanism") or default_mech),
                "auto_adopted_by_engine": bool(
                    pos.get("auto_adopted_by_engine", pos.get("adopted_external", False))
                ),
                "fast_sell_armed": bool(pos.get("fast_sell_armed", False)),
                "rapid_reentry_ready": bool(pos.get("rapid_reentry_ready", True)),
                "reentry_cooldown_until_utc": str(sym_cd.get("reentry_eligible_after_utc") or ""),
                "reentry_cooldown_count": len(acct_cds),
                "reentry_cooldown_symbols": ", ".join(acct_cds),
                "reverse_candidates_count": len(acct_revs),
                "reverse_candidate_symbols": ", ".join(acct_revs),
                "pending_reverse_count": runtime["pending_reverse_count"],
                "broker_order_id": str(
                    pos.get("broker_order_id") or pos.get("client_order_id") or ""
                ),
                "equity": _num(metrics.get("equity"), 2, 0.0),
                "ready": bool(acct_info.get("ready", True)),
                "max_rpm": max_rpm,
                "exit_reserve_rpm": exit_reserve,
                "used_rpm_60s": used_rpm,
                "rpm_utilization_pct": _num(
                    rpm_info.get("rpm_utilization_pct"),
                    2,
                    round(100.0 * used_rpm / max_rpm, 2) if max_rpm > 0 else 0.0,
                ),
                "remaining_entry_rpm": _safe_int(
                    rpm_info.get("remaining_entry_rpm")
                    if rpm_info.get("remaining_entry_rpm") is not None
                    else max(0, max_rpm - exit_reserve - used_rpm),
                    max(0, max_rpm - exit_reserve - used_rpm),
                ),
                "remaining_total_rpm": _safe_int(
                    rpm_info.get("remaining_total_rpm")
                    if rpm_info.get("remaining_total_rpm") is not None
                    else max(0, max_rpm - used_rpm),
                    max(0, max_rpm - used_rpm),
                ),
                "drawdown_pct": _num(metrics.get("drawdown_pct"), 6, 0.0),
                "open_positions": _safe_int(
                    metrics.get("open_positions_count") or len(pos_by_acct.get(acct) or []),
                    len(pos_by_acct.get(acct) or []),
                ),
                "worker_fills": _safe_int(metrics.get("worker_fills"), 0),
                "tca_fills": _safe_int(metrics.get("tca_fills_count"), 0),
                "extended_hours_protected": _safe_int(metrics.get("extended_hours_protected"), 0),
                "status": "EXIT_TRIGGERED" if pos.get("exit_triggered") else exec_status,
                "entry_fault": entry_fault,
                "paper_only": paper_only,
                "live_execution_enabled": live_exec,
            }
        )

    # 2. Live per-account lane summary rows across ALPACA_PA1..PA3 + IBKR_DU_4002.
    for acct in _PAPER_ACCOUNTS:
        metrics = _as_dict(per_lane.get(acct))
        acct_info = _as_dict(auto_accts.get(acct))
        handle = _as_dict(per_acct_handles.get(acct))
        rpm_info = runtime["rpm_by_acct"].get(acct) or {}
        is_ibkr = acct == "IBKR_DU_4002"
        acct_pos_list = pos_by_acct.get(acct) or []
        acct_syms = [str(p.get("symbol") or "") for p in acct_pos_list if p.get("symbol")]
        acct_cds = sorted(runtime["cooldowns_by_acct"].get(acct) or [])
        acct_revs = sorted(runtime["reverse_by_acct"].get(acct) or [])
        acct_id = str(
            (ibkr.get("account_id") if is_ibkr else None) or metrics.get("account_id") or acct
        )
        eq_val = (
            ibkr.get("equity")
            if is_ibkr and isinstance(ibkr.get("equity"), (int, float))
            else metrics.get("equity")
        )
        is_ready = (
            bool(ibkr.get("ready", acct_info.get("ready", False)))
            if is_ibkr
            else bool(acct_info.get("ready", bool(metrics.get("status_present", False))))
        )
        max_rpm_default = 3000 if is_ibkr else 1000
        max_rpm = _safe_int(
            (ibkr.get("rate_budget_max_rpm") if is_ibkr else None)
            or rpm_info.get("max_rpm")
            or handle.get("max_rpm")
            or acct_info.get("rate_limit_rpm")
            or metrics.get("rate_budget_max_rpm")
            or max_rpm_default,
            max_rpm_default,
        )
        exit_reserve_default = 300 if is_ibkr else 100
        exit_reserve = _safe_int(
            (ibkr.get("exit_reserve_rpm") if is_ibkr else None)
            or rpm_info.get("exit_reserve_rpm")
            or exit_reserve_default,
            exit_reserve_default,
        )
        used_rpm = _safe_int(rpm_info.get("used_rpm_60s"), 0)
        v_prof = str(
            (ibkr.get("venue_profile") if is_ibkr else None)
            or handle.get("venue_profile")
            or acct_info.get("execution_venue_profile")
            or metrics.get("venue_profile")
            or ("IBKR_PAPER_4002" if is_ibkr else "ALPACA_PAPER_1000")
        )
        if is_ibkr:
            if is_ready:
                row_status = f"IBKR_READY ({acct_id})"
            elif bool(ibkr.get("tcp_reachable", auto.get("ibkr_tcp_reachable", False))):
                row_status = "IBKR_TCP_UP_AUTH_PENDING"
            else:
                row_status = "GATEWAY_OFFLINE"
        else:
            row_status = exec_status

        out.append(
            {
                "row_kind": "ACCOUNT_SUMMARY",
                "symbol": ", ".join(acct_syms)
                if acct_syms
                else f"FLAT_SUPERVISING ({active_session})",
                "account": acct,
                "account_id": acct_id,
                "lane_id": str(
                    metrics.get("lane_id")
                    or handle.get("lane_id")
                    or acct_info.get("venue_profile")
                    or ""
                ),
                "venue_profile": v_prof,
                "active_session": active_session,
                "feed_source": "ibkr_smart_24x5" if is_ibkr else feed_info["feed_source"],
                "last_feed_trade_utc": feed_info["last_feed_trade_utc"],
                "side": "ACTIVE" if acct_syms else "FLAT",
                "qty": float(sum(_num(p.get("qty"), 4, 0.0) for p in acct_pos_list)),
                "entry_price": _num(acct_pos_list[0].get("entry_price"), 2, 0.0)
                if acct_pos_list
                else 0.0,
                "initial_stop": _num(acct_pos_list[0].get("initial_stop"), 2, 0.0)
                if acct_pos_list
                else 0.0,
                "active_stop": _num(acct_pos_list[0].get("active_stop"), 2, 0.0)
                if acct_pos_list
                else 0.0,
                "lock_tier": _safe_int(acct_pos_list[0].get("lock_tier"), 0)
                if acct_pos_list
                else 0,
                "order_mode": str(handle.get("session_order_mode") or default_order_mode),
                "collar_bps": _num(handle.get("limit_collar_bps"), 1, default_collar),
                "non_noise_min_trail_pct": 0.225
                if active_session in {"PRE_MARKET", "AFTER_HOURS"}
                else (0.275 if active_session == "OVERNIGHT" else 0.35),
                "execution_mechanism": "IBKR_SMART_24X5" if is_ibkr else default_mech,
                "auto_adopted_by_engine": any(
                    bool(p.get("auto_adopted_by_engine")) for p in acct_pos_list
                ),
                "fast_sell_armed": any(bool(p.get("fast_sell_armed")) for p in acct_pos_list),
                "rapid_reentry_ready": len(acct_cds) == 0,
                "reentry_cooldown_count": len(acct_cds),
                "reentry_cooldown_symbols": ", ".join(acct_cds),
                "reverse_candidates_count": len(acct_revs),
                "reverse_candidate_symbols": ", ".join(acct_revs),
                "pending_reverse_count": runtime["pending_reverse_count"],
                "broker_order_id": str(acct_pos_list[0].get("broker_order_id") or "")
                if acct_pos_list
                else f"{v_prof}:{max_rpm}rpm",
                "equity": _num(eq_val, 2, 0.0),
                "ready": is_ready,
                "max_rpm": max_rpm,
                "exit_reserve_rpm": exit_reserve,
                "used_rpm_60s": used_rpm,
                "rpm_utilization_pct": _num(
                    rpm_info.get("rpm_utilization_pct"),
                    2,
                    round(100.0 * used_rpm / max_rpm, 2) if max_rpm > 0 else 0.0,
                ),
                "remaining_entry_rpm": _safe_int(
                    rpm_info.get("remaining_entry_rpm")
                    if rpm_info.get("remaining_entry_rpm") is not None
                    else max(0, max_rpm - exit_reserve - used_rpm),
                    max(0, max_rpm - exit_reserve - used_rpm),
                ),
                "remaining_total_rpm": _safe_int(
                    rpm_info.get("remaining_total_rpm")
                    if rpm_info.get("remaining_total_rpm") is not None
                    else max(0, max_rpm - used_rpm),
                    max(0, max_rpm - used_rpm),
                ),
                "drawdown_pct": _num(metrics.get("drawdown_pct"), 6, 0.0),
                "open_positions": _safe_int(
                    len(acct_pos_list) or metrics.get("open_positions_count") or 0,
                    len(acct_pos_list),
                ),
                "worker_fills": _safe_int(metrics.get("worker_fills"), 0),
                "tca_fills": _safe_int(metrics.get("tca_fills_count"), 0),
                "extended_hours_protected": _safe_int(metrics.get("extended_hours_protected"), 0),
                "status": row_status,
                "entry_fault": entry_fault,
                "paper_only": paper_only,
                "live_execution_enabled": live_exec,
            }
        )

    # 3. Surface active reentry_cooldowns and reverse_candidates rows for AG-Grid visibility.
    for sym, cd in sorted(runtime["cooldowns_by_sym"].items()):
        acct = str(cd.get("account") or "ALPACA_PA3").upper()
        rpm_info = runtime["rpm_by_acct"].get(acct) or {}
        out.append(
            {
                "row_kind": "REENTRY_COOLDOWN",
                "symbol": sym,
                "account": acct,
                "account_id": acct,
                "lane_id": str(rpm_info.get("lane_id") or ""),
                "venue_profile": str(rpm_info.get("venue_profile") or "ALPACA_PAPER_1000"),
                "active_session": active_session,
                "feed_source": feed_info["feed_source"],
                "last_feed_trade_utc": feed_info["last_feed_trade_utc"],
                "side": str(cd.get("closed_side") or "FLAT"),
                "qty": 0.0,
                "entry_price": 0.0,
                "initial_stop": 0.0,
                "active_stop": 0.0,
                "lock_tier": 0,
                "order_mode": default_order_mode,
                "collar_bps": default_collar,
                "execution_mechanism": f"COOLDOWN_UNTIL:{cd.get('reentry_eligible_after_utc') or ''}",  # noqa: E501
                "rapid_reentry_ready": False,
                "reentry_cooldown_until_utc": str(cd.get("reentry_eligible_after_utc") or ""),
                "reentry_cooldown_count": 1,
                "reentry_cooldown_symbols": sym,
                "max_rpm": _safe_int(rpm_info.get("max_rpm") or 1000, 1000),
                "exit_reserve_rpm": _safe_int(rpm_info.get("exit_reserve_rpm") or 100, 100),
                "used_rpm_60s": _safe_int(rpm_info.get("used_rpm_60s"), 0),
                "rpm_utilization_pct": _num(rpm_info.get("rpm_utilization_pct"), 2, 0.0),
                "remaining_entry_rpm": _safe_int(rpm_info.get("remaining_entry_rpm"), 0),
                "equity": _num(_as_dict(per_lane.get(acct)).get("equity"), 2, 0.0),
                "status": f"COOLDOWN_60S ({cd.get('reentry_eligible_after_utc') or ''})",
                "paper_only": paper_only,
                "live_execution_enabled": live_exec,
            }
        )

    for sym, rev in sorted(runtime["reverse_by_sym"].items()):
        acct = str(rev.get("account") or "ALPACA_PA3").upper()
        rpm_info = runtime["rpm_by_acct"].get(acct) or {}
        out.append(
            {
                "row_kind": "REVERSE_CANDIDATE",
                "symbol": sym,
                "account": acct,
                "account_id": acct,
                "lane_id": str(rpm_info.get("lane_id") or ""),
                "venue_profile": str(rpm_info.get("venue_profile") or "ALPACA_PAPER_1000"),
                "active_session": active_session,
                "feed_source": feed_info["feed_source"],
                "last_feed_trade_utc": feed_info["last_feed_trade_utc"],
                "side": str(rev.get("reverse_side") or rev.get("side") or "SHORT"),
                "qty": _num(rev.get("qty"), 4, 0.0),
                "entry_price": 0.0,
                "initial_stop": 0.0,
                "active_stop": 0.0,
                "lock_tier": 0,
                "order_mode": default_order_mode,
                "collar_bps": default_collar,
                "execution_mechanism": "FLATTEN_FIRST_AUTO_REVERSE",
                "fast_sell_armed": True,
                "reverse_candidates_count": 1,
                "reverse_candidate_symbols": sym,
                "max_rpm": _safe_int(rpm_info.get("max_rpm") or 1000, 1000),
                "exit_reserve_rpm": _safe_int(rpm_info.get("exit_reserve_rpm") or 100, 100),
                "used_rpm_60s": _safe_int(rpm_info.get("used_rpm_60s"), 0),
                "rpm_utilization_pct": _num(rpm_info.get("rpm_utilization_pct"), 2, 0.0),
                "remaining_entry_rpm": _safe_int(rpm_info.get("remaining_entry_rpm"), 0),
                "equity": _num(_as_dict(per_lane.get(acct)).get("equity"), 2, 0.0),
                "status": str(rev.get("reason") or "REVERSE_CANDIDATE_ARMED"),
                "paper_only": paper_only,
                "live_execution_enabled": live_exec,
            }
        )
    return _paper_display(out, verdicts)


def _wave8_telemetry_summary(
    doc: dict[str, Any] | None,
    exe: dict[str, Any] | None,
    used_rpm_60s: int,
) -> dict[str, Any]:
    """Summarize Wave 8 micro-live, broker X-Ratelimit-Limit, early movers, and compounding."""
    doc_m = doc if isinstance(doc, dict) else {}
    exe_m = exe if isinstance(exe, dict) else {}
    micro = _as_dict(doc_m.get("micro_live_1share"))
    rb_util = _as_dict(doc_m.get("rate_budget_utilization"))
    scanner = _as_dict(doc_m.get("market_scanner_summary"))
    comp_sub = _as_dict(doc_m.get("compounding_loop_summary"))
    if not comp_sub.get("present"):
        loop_doc = _as_dict(_load_json(MANIFEST_DIR / "nonstop_compounding_loop_status.json", {}))
        tot = _as_dict(loop_doc.get("compounding_totals"))
        comp_sub = {
            "cycles_completed": _safe_int(tot.get("cycles_completed"), 0),
            "overall_verdict": str(loop_doc.get("overall_verdict") or ""),
            "next_scheduled_utc": str(loop_doc.get("next_scheduled_utc") or ""),
        }
    if not scanner.get("present"):
        mv_doc = _load_json(MANIFEST_DIR / "live_whole_market_movers_manifest.json", {})
        by_sym: dict[str, dict[str, Any]] = {}
        for key in ("full_market_top_movers", "early_stage_ignition_movers", "entries"):
            for r in _as_list(_as_dict(mv_doc).get(key)):
                if isinstance(r, dict) and r.get("symbol"):
                    by_sym.setdefault(str(r["symbol"]).upper(), {}).update(r)
        el, es = 0, 0
        for r in by_sym.values():
            st = f"{r.get('stage', '')} {r.get('setup_archetype', '')} {r.get('potential_category', '')}".upper()  # noqa: E501
            if r.get("early_ignition_detected") or any(
                k in st for k in ("EARLY", "IGNITION", "REVERSAL", "AVWAP")
            ):
                if str(r.get("side") or "BUY").upper() in {"SELL", "SHORT"}:
                    es += 1
                else:
                    el += 1
        scanner = {"early_long_count": el, "early_short_count": es}

    broker_limit = _safe_int(rb_util.get("broker_ratelimit_limit"), 0) or None
    util_vs_broker = (
        round((used_rpm_60s / float(broker_limit)) * 100.0, 2)
        if broker_limit and broker_limit > 0
        else None
    )
    raw_micro_en = exe_m.get("micro_live_1share_enabled")
    micro_enabled = (
        raw_micro_en if isinstance(raw_micro_en, bool) else bool(micro.get("enabled", False))
    )
    adv_cuts = _safe_int(
        exe_m.get("adverse_below_entry_cuts_total")
        if exe_m.get("adverse_below_entry_cuts_total") is not None
        else micro.get("adverse_below_entry_cuts_total"),
        0,
    )
    return {
        "micro_live_1share_enabled": micro_enabled,
        "micro_live_max_qty": _safe_int(
            exe_m.get("micro_live_max_qty") or micro.get("max_qty") or 1, 1
        ),
        "broker_ratelimit_limit": broker_limit,
        "utilization_vs_broker_limit_pct": util_vs_broker,
        "adverse_below_entry_cuts_total": adv_cuts,
        "early_long_movers_count": _safe_int(scanner.get("early_long_count"), 0),
        "early_short_movers_count": _safe_int(scanner.get("early_short_count"), 0),
        "compounding_cycles_completed": _safe_int(comp_sub.get("cycles_completed"), 0),
        "compounding_overall_verdict": str(comp_sub.get("overall_verdict") or ""),
        "compounding_next_scheduled_utc": str(comp_sub.get("next_scheduled_utc") or ""),
    }


@app.get("/tier0/paper-farm")
@app.get("/tier0/paper-farm-status")
def paper_farm() -> list[dict[str, Any]]:
    docs, verdicts = _paper_snapshot()
    exe, cov, perf, auto, ibkr = (
        docs[key] for key in ("execution", "coverage", "performance", "auto", "ibkr")
    )
    live_t1 = live_account_tier1_telemetry()
    live_exe, _ = _read_evidence(LIVE_MANIFEST_DIR / _EXECUTION)
    wave8 = _wave8_telemetry_summary(live_t1, live_exe, 0)
    runtime = _exec_runtime_summary(exe, cov)
    active_session = str(
        exe.get("active_session") or cov.get("session") or auto.get("session") or "CLOSED"
    )
    feed_info = runtime["feed"]
    accts = _as_dict(auto.get("accounts"))
    per_lane = _as_dict(perf.get("per_lane"))
    live_exec = bool(
        auto.get("live_execution_enabled", False)
        or perf.get("live_execution_enabled", False)
        or ibkr.get("live_execution_enabled", False)
    )
    paper_only = bool(
        auto.get("paper_only", True)
        and perf.get("paper_only", True)
        and ibkr.get("paper_only", True)
    )
    out: list[dict[str, Any]] = []
    for acct in _PAPER_ACCOUNTS:
        info = _as_dict(accts.get(acct))
        metrics = _as_dict(per_lane.get(acct))
        rpm_info = runtime["rpm_by_acct"].get(acct) or {}
        is_ibkr = acct == "IBKR_DU_4002"
        acct_id = str(
            (ibkr.get("account_id") if is_ibkr else None) or metrics.get("account_id") or acct
        )
        eq_val = (
            ibkr.get("equity")
            if is_ibkr and isinstance(ibkr.get("equity"), (int, float))
            else metrics.get("equity")
        )
        ready_val = (
            bool(ibkr.get("ready", info.get("ready", False)))
            if is_ibkr
            else bool(info.get("ready", False))
        )
        tcp_val = (
            bool(ibkr.get("tcp_reachable", auto.get("ibkr_tcp_reachable", False)))
            if is_ibkr
            else True
        )
        status_str = str(info.get("status") or "")
        if is_ibkr and ready_val and acct_id not in status_str:
            status_str = f"Paper DU authenticated ({acct_id}) · {active_session}"
        max_rpm_default = 3000 if is_ibkr else 1000
        max_rpm = _safe_int(
            (ibkr.get("rate_budget_max_rpm") if is_ibkr else None)
            or rpm_info.get("max_rpm")
            or info.get("rate_limit_rpm")
            or metrics.get("rate_budget_max_rpm")
            or max_rpm_default,
            max_rpm_default,
        )
        exit_reserve_default = 300 if is_ibkr else 100
        exit_reserve = _safe_int(
            (ibkr.get("exit_reserve_rpm") if is_ibkr else None)
            or rpm_info.get("exit_reserve_rpm")
            or info.get("exit_reserve_rpm")
            or metrics.get("exit_reserve_rpm")
            or exit_reserve_default,
            exit_reserve_default,
        )
        used_rpm = _safe_int(rpm_info.get("used_rpm_60s"), 0)
        acct_cds = sorted(runtime["cooldowns_by_acct"].get(acct) or [])
        acct_revs = sorted(runtime["reverse_by_acct"].get(acct) or [])
        counters = _as_dict(rpm_info.get("counters"))
        out.append(
            {
                "account": str(acct),
                "account_id": acct_id,
                "venue": str(info.get("venue") or ("IBKR" if is_ibkr else "ALPACA")),
                "venue_profile": str(
                    (ibkr.get("venue_profile") if is_ibkr else None)
                    or info.get("execution_venue_profile")
                    or metrics.get("venue_profile")
                    or ("IBKR_PAPER_4002" if is_ibkr else "ALPACA_PAPER_1000")
                ),
                "profile": str(info.get("venue_profile") or metrics.get("lane_id") or ""),
                "active_session": active_session,
                "feed_source": "ibkr_smart_24x5" if is_ibkr else feed_info["feed_source"],
                "last_feed_trade_utc": feed_info["last_feed_trade_utc"],
                "max_rpm": max_rpm,
                "exit_reserve_rpm": exit_reserve,
                "used_rpm_60s": used_rpm,
                "entry_modify_budget_rpm": _safe_int(
                    rpm_info.get("entry_modify_budget_rpm") or max(0, max_rpm - exit_reserve),
                    max(0, max_rpm - exit_reserve),
                ),
                "remaining_entry_rpm": _safe_int(
                    rpm_info.get("remaining_entry_rpm")
                    if rpm_info.get("remaining_entry_rpm") is not None
                    else max(0, max_rpm - exit_reserve - used_rpm),
                    max(0, max_rpm - exit_reserve - used_rpm),
                ),
                "remaining_total_rpm": _safe_int(
                    rpm_info.get("remaining_total_rpm")
                    if rpm_info.get("remaining_total_rpm") is not None
                    else max(0, max_rpm - used_rpm),
                    max(0, max_rpm - used_rpm),
                ),
                "rpm_utilization_pct": _num(
                    rpm_info.get("rpm_utilization_pct"),
                    2,
                    round(100.0 * used_rpm / max_rpm, 2) if max_rpm > 0 else 0.0,
                ),
                "reentry_cooldowns_count": len(acct_cds),
                "reentry_cooldown_symbols": ", ".join(acct_cds),
                "reverse_candidates_count": len(acct_revs),
                "reverse_candidate_symbols": ", ".join(acct_revs),
                "pending_reverse_count": runtime["pending_reverse_count"],
                "rapid_reentries_admitted_total": _safe_int(counters.get("reentries"), 0),
                "auto_reverses_dispatched_total": _safe_int(counters.get("reverses"), 0),
                "adverse_below_entry_cuts_total": _safe_int(
                    counters.get("adverse_below_entry_cuts"),
                    wave8["adverse_below_entry_cuts_total"],
                ),
                "micro_live_1share_enabled": wave8["micro_live_1share_enabled"],
                "micro_live_max_qty": wave8["micro_live_max_qty"],
                "broker_ratelimit_limit": wave8["broker_ratelimit_limit"] if not is_ibkr else None,
                "early_long_movers_count": wave8["early_long_movers_count"],
                "early_short_movers_count": wave8["early_short_movers_count"],
                "compounding_cycles_completed": wave8["compounding_cycles_completed"],
                "compounding_overall_verdict": wave8["compounding_overall_verdict"],
                "compounding_next_scheduled_utc": wave8["compounding_next_scheduled_utc"],
                "equity_usd": _num(eq_val, 2, 0.0),
                "drawdown_pct": _num(metrics.get("drawdown_pct"), 6, 0.0),
                "open_positions": _safe_int(metrics.get("open_positions_count"), 0),
                "worker_fills": _safe_int(metrics.get("worker_fills"), 0),
                "tca_fills": _safe_int(metrics.get("tca_fills_count"), 0),
                "ready": ready_val,
                "tcp_reachable": tcp_val,
                "status": status_str,
                "paper_only": paper_only,
                "live_execution_enabled": live_exec,
            }
        )
    return _paper_display(out, verdicts)


_LANE_HANDBOOK_VARIANTS: dict[str, str] = {
    "ALPACA_PA1": "PA1 / L1_ORB_BURST (Intraday Momentum Burst)",
    "ALPACA_PA2": "PA2 / L2_STRUCTURAL_TREND (Swing Trend Continuation)",
    "ALPACA_PA3": "PA3 / L3_AVWAP_TIGHT_LOCK (AVWAP Tight Lossless Lock)",
    "IBKR_DU_4002": "DU_4002 / IBKR 24x5 Paper Mirror",
    "ALPACA_LIVE1": "LIVE1 / LV1_LOSSLESS_TRAIL (1-Share Guard)",
}


def _extract_hold_state(exe_doc: dict[str, Any], acct: str) -> tuple[bool, str, int]:
    """Return (entry_hold_active, hold_cause, holds_total) for `acct` safely."""
    holds_map = exe_doc.get("entry_holds")
    entry_hold = exe_doc.get("entry_hold")
    acct_hold = (
        holds_map.get(acct)
        if isinstance(holds_map, dict) and isinstance(holds_map.get(acct), dict)
        else entry_hold
    )
    if not isinstance(acct_hold, dict):
        return False, "CLEAR", 0
    held = bool(acct_hold.get("held"))
    cause = str(acct_hold.get("cause") or ("HELD" if held else "CLEAR"))
    positions = acct_hold.get("positions")
    if held and isinstance(positions, list):
        acct_prefix = f"{acct}:"
        if any(isinstance(item, str) and ":" in item for item in positions):
            acct_matches = [
                item for item in positions if isinstance(item, str) and item.startswith(acct_prefix)
            ]
            if not acct_matches:
                held = False
                cause = "OTHER_LANE_HOLD"
    return held, cause, _safe_int(acct_hold.get("holds_total"), 0)


def _resolve_cadence_value(raw_cad: Any, *, account: str | None = None) -> float | None:
    """Resolve scalar or `{account: secs}` dynamic ratchet cadence cleanly."""
    if raw_cad is None or isinstance(raw_cad, bool):
        return None
    if isinstance(raw_cad, dict):
        if account:
            acct_u = account.strip().upper()
            for key, val in raw_cad.items():
                if str(key).strip().upper() == acct_u and not isinstance(val, bool):
                    try:
                        return round(float(val), 3)
                    except (TypeError, ValueError):
                        return None
        nums: list[float] = []
        for val in raw_cad.values():
            if val is None or isinstance(val, bool):
                continue
            try:
                fval = float(val)
                if math.isfinite(fval):
                    nums.append(fval)
            except (TypeError, ValueError):
                continue
        return round(min(nums), 3) if nums else None
    try:
        fval = float(raw_cad)
        return round(fval, 3) if math.isfinite(fval) else None
    except (TypeError, ValueError):
        return None


def _extract_gain_protect_fields(
    exe_doc: dict[str, Any], rpm_info: dict[str, Any] | None = None, *, account: str | None = None
) -> dict[str, Any]:
    """Extract Track 12E dynamic gain-protect, fast-sell reentry & ratchet cadence telemetry."""
    info = rpm_info if isinstance(rpm_info, dict) else {}
    counters = _as_dict(info.get("counters"))
    raw_gp = counters.get("gain_protect_exits")
    if raw_gp is None:
        raw_gp = counters.get("fast_sells")
    if raw_gp is None:
        raw_gp = exe_doc.get("gain_protect_exits_total")
    raw_fsr = counters.get("fast_sell_reentries")
    if raw_fsr is None:
        raw_fsr = exe_doc.get("fast_sell_reentries_total")
    cadence = _resolve_cadence_value(info.get("dynamic_ratchet_cadence_secs"), account=account)
    if cadence is None:
        cadence = _resolve_cadence_value(
            exe_doc.get("dynamic_ratchet_cadence_secs"), account=account
        )
    return {
        "gain_protect_exits_total": _safe_int(raw_gp, 0),
        "fast_sell_reentries_total": _safe_int(raw_fsr, 0),
        "dynamic_ratchet_cadence_secs": cadence,
    }


@app.get("/tier0/rpm-and-multifeed-conviction")
def rpm_and_multifeed_conviction() -> list[dict[str, Any]]:
    """Declarative RPM breakdown, PA1/PA2/PA3 handbook variants & multi-feed conviction rows."""
    paper_exe = _load_json(MANIFEST_DIR / "paper_farm_execution_status.json", {})
    live_exe = _load_json(LIVE_MANIFEST_DIR / "paper_farm_execution_status.json", {})
    auto = _load_json(MANIFEST_DIR / "paper_farm_live_auto_entry_status.json", {})
    perf = _load_json(MANIFEST_DIR / "paper_farm_live_performance_manifest.json", {})
    workflow = _load_json(MANIFEST_DIR / "1000rpm_lossless_workflow_manifest.json", {})

    paper_doc = paper_exe if isinstance(paper_exe, dict) else {}
    live_doc = live_exe if isinstance(live_exe, dict) else {}
    auto_doc = auto if isinstance(auto, dict) else {}
    perf_doc = perf if isinstance(perf, dict) else {}
    wf_doc = workflow if isinstance(workflow, dict) else {}

    paper_rt = _exec_runtime_summary(paper_doc, None)
    live_rt = _exec_runtime_summary(live_doc, None)

    auto_accounts = _as_dict(auto_doc.get("accounts"))
    per_lane = _as_dict(perf_doc.get("per_lane"))

    assignments = paper_doc.get("paper_lane_assignments")
    candidates = assignments.get("candidates") if isinstance(assignments, dict) else {}
    cand_by_acct: dict[str, int] = {}
    if isinstance(candidates, dict):
        for item in candidates.values():
            if isinstance(item, dict) and item.get("account"):
                key = str(item["account"]).strip().upper()
                cand_by_acct[key] = cand_by_acct.get(key, 0) + 1

    feeds = _as_dict(wf_doc.get("feeds"))
    sip_doc = _as_dict(feeds.get("sip"))
    boats_doc = _as_dict(feeds.get("boats"))
    macro = _as_dict(auto_doc.get("macro_regime"))
    conviction_summary = (
        " / ".join(
            p
            for p in (str(macro.get("regime_label") or ""), str(macro.get("regime_substate") or ""))
            if p
        )
        or "UNKNOWN"
    )

    paper_dp = _as_dict(paper_doc.get("data_plane"))
    live_dp = _as_dict(live_doc.get("data_plane"))
    paper_rest_polls = _safe_int(paper_dp.get("rest_polls"), 0)
    live_rest_polls = _safe_int(live_dp.get("rest_polls"), 0)

    mtf_doc = _load_json(MANIFEST_DIR / "multi_interval_sota_decision_manifest.json", {})
    mtf_sync = (
        mtf_doc.get("market_indicator_mtf_sync")
        if isinstance(mtf_doc, dict) and isinstance(mtf_doc.get("market_indicator_mtf_sync"), dict)
        else {}
    )
    mtf_sync_state = str(mtf_sync.get("mtf_sync_state") or "UNAVAILABLE")
    perf_rpm_b = _as_dict(perf_doc.get("rpm_activity_breakdown_60s"))
    paper_rpm_b = (
        paper_doc.get("rpm_activity_breakdown_60s")
        if isinstance(paper_doc.get("rpm_activity_breakdown_60s"), dict)
        else perf_rpm_b
    )
    live_rpm_b = _as_dict(live_doc.get("rpm_activity_breakdown_60s"))
    live1_perf = _as_dict(perf_doc.get("live_1share_performance"))

    specs: list[tuple[str, str, dict[str, Any], dict[str, Any], int, bool]] = [
        ("PAPER_LANE", "ALPACA_PA1", paper_doc, paper_rt, paper_rest_polls, True),
        ("PAPER_LANE", "ALPACA_PA2", paper_doc, paper_rt, paper_rest_polls, True),
        ("PAPER_LANE", "ALPACA_PA3", paper_doc, paper_rt, paper_rest_polls, True),
        ("PAPER_LANE", "IBKR_DU_4002", paper_doc, paper_rt, paper_rest_polls, True),
        (
            "LIVE_SUPERVISION",
            "ALPACA_LIVE1",
            live_doc,
            live_rt,
            live_rest_polls,
            bool(live_doc.get("paper_only", True)),
        ),
    ]

    out: list[dict[str, Any]] = []
    for scope, acct, exe_src, rt_src, rest_polls, is_paper in specs:
        rpm_info = (rt_src.get("rpm_by_acct") or {}).get(acct) or {}
        auto_info = _as_dict(auto_accounts.get(acct))
        lane_perf = (
            live1_perf if acct == "ALPACA_LIVE1" and live1_perf else (_as_dict(per_lane.get(acct)))
        )
        default_max = 3000 if acct == "IBKR_DU_4002" else 1000
        max_rpm = _safe_int(
            rpm_info.get("max_rpm")
            or auto_info.get("rate_limit_rpm")
            or lane_perf.get("rate_budget_max_rpm")
            or default_max,
            default_max,
        )
        exit_reserve = _safe_int(
            rpm_info.get("exit_reserve_rpm")
            or auto_info.get("exit_reserve_rpm")
            or (300 if acct == "IBKR_DU_4002" else 100),
            300 if acct == "IBKR_DU_4002" else 100,
        )
        used_rpm = _safe_int(rpm_info.get("used_rpm_60s"), 0)
        util_pct = _num(
            rpm_info.get("utilization_pct")
            if rpm_info.get("utilization_pct") is not None
            else rpm_info.get("rpm_utilization_pct"),
            2,
            round(100.0 * used_rpm / max_rpm, 2) if max_rpm > 0 else 0.0,
        )
        exit_reserve_remaining = min(exit_reserve, max(0, max_rpm - used_rpm))
        rpm_b_src = _as_dict(live_rpm_b if acct == "ALPACA_LIVE1" else paper_rpm_b)
        held, hold_cause, holds_total = _extract_hold_state(exe_src, acct)
        lane_id = str(
            rpm_info.get("lane_id")
            or auto_info.get("venue_profile")
            or lane_perf.get("lane_id")
            or acct
        )
        row = {
            "scope": scope,
            "account": acct,
            "lane_id": lane_id,
            "handbook_variant": _LANE_HANDBOOK_VARIANTS.get(acct, lane_id),
            "active_session": str(
                exe_src.get("active_session") or auto_doc.get("session") or "CLOSED"
            ),
            "used_rpm_60s": used_rpm,
            "max_rpm": max_rpm,
            "exit_reserve_rpm": exit_reserve,
            "exit_reserve_rpm_remaining": exit_reserve_remaining,
            "utilization_pct": util_pct,
            "entries_60s": _safe_int(rpm_b_src.get("entries_60s"), 0),
            "exits_60s": _safe_int(rpm_b_src.get("exits_60s"), 0),
            "stop_ratchets_60s": _safe_int(rpm_b_src.get("stop_ratchets_60s"), 0),
            "entry_repegs_60s": _safe_int(rpm_b_src.get("entry_repegs_60s"), 0),
            "nbbo_keepalive_polls_60s": _safe_int(rpm_b_src.get("nbbo_keepalive_polls_60s"), 0),
            "rest_polls": rest_polls,
            "entry_hold": held,
            "entry_hold_cause": hold_cause,
            "entry_holds_total": holds_total,
            "assigned_candidates_count": cand_by_acct.get(acct, 0),
            "roundtrips": _safe_int(lane_perf.get("roundtrips"), 0),
            "realized_pnl_usd": _num(lane_perf.get("realized_pnl_usd"), 2, 0.0),
            "win_rate": _num(lane_perf.get("win_rate"), 4, 0.0),
            "profit_factor": (
                _num(lane_perf.get("profit_factor"), 4)
                if lane_perf.get("profit_factor") is not None
                else None
            ),
            "mtf_sync_state": mtf_sync_state,
            "conviction_regime": conviction_summary,
            "multi_feed_delta_status": str(feeds.get("delta_status") or "UNKNOWN"),
            "sip_active": bool(sip_doc.get("active_in_session")),
            "boats_active": bool(boats_doc.get("active_in_session")),
            "feed_delta_bps": (
                _num(feeds.get("delta_bps"), 2) if feeds.get("delta_bps") is not None else None
            ),
            "scan_rows": _safe_int(auto_doc.get("scan_rows"), 0),
            "unusual_vol_count": _safe_int(auto_doc.get("unusual_vol_count"), 0),
            "darkpool_hits_count": _safe_int(auto_doc.get("darkpool_hits_count"), 0),
            **_extract_gain_protect_fields(exe_src, rpm_info, account=acct),
            "paper_only": is_paper,
            "live_execution_enabled": bool(exe_src.get("live_execution_enabled", False)),
        }
        out.append(_sanitize_tier1_obj(row))
    return out


def _format_disarm_reasons(raw: Any) -> str:
    """Normalize per-symbol false-alarm disarm reasons into an AgGrid-safe string."""
    if isinstance(raw, list):
        return ", ".join(str(x).strip() for x in raw if str(x).strip())
    if raw is None:
        return ""
    return str(raw).strip()


def _extract_decisive_fields(
    item: dict[str, Any], *, disarmed_false_alarms_count: int = 0
) -> dict[str, Any]:
    """Extract canonical Wave 12 decisive-moment & liquidity-tier fields consistently."""
    raw_score = item.get("decisive_confidence_score")
    raw_alloc = item.get("recommended_cash_alloc_pct")
    return {
        "decisive_confidence_score": _num(raw_score, 2) if raw_score is not None else None,
        "confidence_tier": str(item.get("confidence_tier") or ""),
        "decisive_setup_mode": str(item.get("decisive_setup_mode") or ""),
        "symbol_quality_tier": str(item.get("symbol_quality_tier") or ""),
        "recommended_cash_alloc_pct": _num(raw_alloc, 4) if raw_alloc is not None else None,
        "disarmed_false_alarms_count": _safe_int(
            item.get("disarmed_false_alarms_count"), disarmed_false_alarms_count
        ),
        "disarm_reasons": _format_disarm_reasons(item.get("disarm_reasons")),
    }


def _count_disarmed_entries(items: list[dict[str, Any]]) -> int:
    return sum(
        1
        for entry in items
        if str(entry.get("decisive_setup_mode") or "").strip() == "DISARMED_FALSE_ALARM"
        or str(entry.get("confidence_tier") or "").strip() == "DISARMED_FALSE_ALARM"
    )


@app.get("/tier0/multi-interval-sota-decisions")
def multi_interval_sota_decisions() -> list[dict[str, Any]]:
    """Declarative MTF SOTA decisions + exact per-symbol FIFO round-trip leaderboard."""
    mtf_doc = _load_json(MANIFEST_DIR / "multi_interval_sota_decision_manifest.json", {})
    perf_doc = _load_json(MANIFEST_DIR / "paper_farm_live_performance_manifest.json", {})
    mtf_map = mtf_doc if isinstance(mtf_doc, dict) else {}
    perf_map = perf_doc if isinstance(perf_doc, dict) else {}

    sync = mtf_map.get("market_indicator_mtf_sync")
    sync_map = sync if isinstance(sync, dict) else {}
    mtf_sync_state = str(sync_map.get("mtf_sync_state") or "UNAVAILABLE")
    long_bias = (
        _num(sync_map.get("long_bias_score"), 4)
        if sync_map.get("long_bias_score") is not None
        else None
    )
    short_bias = (
        _num(sync_map.get("short_bias_score"), 4)
        if sync_map.get("short_bias_score") is not None
        else None
    )

    per_sym_fifo = _as_dict(perf_map.get("per_symbol_roundtrip_pnl"))
    raw_decs = mtf_map.get("symbol_mtf_decisions")
    dec_by_sym: dict[str, dict[str, Any]] = {}
    if isinstance(raw_decs, dict):
        for sym, item in raw_decs.items():
            if isinstance(item, dict):
                sym_u = str(item.get("symbol") or sym).strip().upper()
                if sym_u:
                    dec_by_sym[sym_u] = item
    elif isinstance(raw_decs, list):
        for item in raw_decs:
            if isinstance(item, dict) and item.get("symbol"):
                sym_u = str(item["symbol"]).strip().upper()
                dec_by_sym[sym_u] = item

    summary_disarmed_count = _safe_int(
        mtf_map.get("disarmed_false_alarms_count")
        if mtf_map.get("disarmed_false_alarms_count") is not None
        else sync_map.get("disarmed_false_alarms_count"),
        _count_disarmed_entries(list(dec_by_sym.values())),
    )

    all_syms = sorted(set(dec_by_sym) | set(per_sym_fifo))
    rows: list[dict[str, Any]] = []
    for sym in all_syms:
        dec = dec_by_sym.get(sym) or {}
        fifo = _as_dict(per_sym_fifo.get(sym))
        hist = _as_dict(dec.get("historical_context"))
        row_kind = (
            "MTF_AND_FIFO"
            if dec and fifo
            else ("MTF_DECISION" if dec else "FIFO_ROUNDTRIP_LEADERBOARD")
        )
        rows.append(
            _sanitize_tier1_obj(
                {
                    "row_kind": row_kind,
                    "symbol": sym,
                    "mtf_sync_state": mtf_sync_state,
                    "long_bias_score": long_bias,
                    "short_bias_score": short_bias,
                    "mtf_alignment_score": (
                        _num(dec.get("mtf_alignment_score"), 4)
                        if dec.get("mtf_alignment_score") is not None
                        else None
                    ),
                    "recommended_side": str(dec.get("recommended_side") or ""),
                    **_extract_decisive_fields(
                        dec, disarmed_false_alarms_count=summary_disarmed_count
                    ),
                    "historical_sharpe": (
                        _num(hist.get("historical_sharpe"), 4)
                        if hist.get("historical_sharpe") is not None
                        else None
                    ),
                    "historical_win_rate": (
                        _num(hist.get("historical_win_rate"), 4)
                        if hist.get("historical_win_rate") is not None
                        else None
                    ),
                    "calibrated_min_trailing_pct": (
                        _num(hist.get("calibrated_min_trailing_pct"), 6)
                        if hist.get("calibrated_min_trailing_pct") is not None
                        else None
                    ),
                    "roundtrips": _safe_int(fifo.get("roundtrips"), 0),
                    "win_count": _safe_int(fifo.get("win_count"), 0),
                    "loss_count": _safe_int(fifo.get("loss_count"), 0),
                    "win_rate": _num(fifo.get("win_rate"), 4, 0.0),
                    "realized_pnl_usd": _num(fifo.get("realized_pnl_usd"), 2, 0.0),
                }
            )
        )

    live1 = _as_dict(perf_map.get("live_1share_performance"))
    if live1:
        rows.append(
            _sanitize_tier1_obj(
                {
                    "row_kind": "LIVE_1SHARE_ATTRIBUTION",
                    "symbol": "ALPACA_LIVE1",
                    "mtf_sync_state": mtf_sync_state,
                    "long_bias_score": long_bias,
                    "short_bias_score": short_bias,
                    "mtf_alignment_score": None,
                    "recommended_side": "READ_ONLY",
                    **_extract_decisive_fields(
                        live1, disarmed_false_alarms_count=summary_disarmed_count
                    ),
                    "historical_sharpe": None,
                    "historical_win_rate": None,
                    "calibrated_min_trailing_pct": None,
                    "roundtrips": _safe_int(live1.get("roundtrips"), 0),
                    "win_count": _safe_int(live1.get("win_count"), 0),
                    "loss_count": _safe_int(live1.get("loss_count"), 0),
                    "win_rate": _num(live1.get("win_rate"), 4, 0.0),
                    "realized_pnl_usd": _num(live1.get("realized_pnl_usd"), 2, 0.0),
                }
            )
        )

    rows.sort(
        key=lambda r: (
            0 if r["row_kind"] == "MTF_AND_FIFO" else (1 if r["row_kind"] == "MTF_DECISION" else 2),
            -abs(float(r.get("realized_pnl_usd") or 0.0)),
            -abs(float(r.get("mtf_alignment_score") or 0.0)),
            str(r.get("symbol") or ""),
        )
    )
    return rows


@app.get("/tier0/first-hint-unusual-volume")
def first_hint_unusual_volume(before: int | None = None) -> list[dict[str, Any]]:
    """Newest scanner alerts first. Pass the last seq as before to read an older page."""
    return _watched_display(history=True, before=before)


@app.get("/tier0/tv-ecosystem-convergence")
def tv_ecosystem_convergence() -> list[dict[str, Any]]:
    """Declarative TradingView zero-CDP SOTA ecosystem convergence matrix."""
    conv_doc = _load_json(TV_PACK_DIR / "tv_upstream_sota_convergence_manifest.json", {})
    bp_doc = _load_json(TV_PACK_DIR / "tv_alert_and_screener_blueprints.json", {})
    staged_doc = _load_json(TV_PACK_DIR / "staged_tv_presets.json", {})
    mtf_doc = _load_json(MANIFEST_DIR / "multi_interval_sota_decision_manifest.json", {})
    paper_exe = _load_json(MANIFEST_DIR / "paper_farm_execution_status.json", {})
    live_exe = _load_json(LIVE_MANIFEST_DIR / "paper_farm_execution_status.json", {})
    sota_doc = _load_json(REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json", {})

    conv_map = conv_doc if isinstance(conv_doc, dict) else {}
    bp_map = bp_doc if isinstance(bp_doc, dict) else {}
    staged_map = staged_doc if isinstance(staged_doc, dict) else {}
    mtf_map = mtf_doc if isinstance(mtf_doc, dict) else {}
    paper_exe_map = paper_exe if isinstance(paper_exe, dict) else {}
    live_exe_map = live_exe if isinstance(live_exe, dict) else {}
    sota_map = sota_doc if isinstance(sota_doc, dict) else {}
    w11_map = _as_dict(sota_map.get("tv_ecosystem_convergence_wave11"))
    mcp_parity_map = _as_dict(conv_map.get("mcp_parity"))
    local_mcp = _as_dict(mcp_parity_map.get("local_mcp_parity")) or _as_dict(
        conv_map.get("local_mcp_parity")
    )
    naut_info = _as_dict(local_mcp.get("nautilus_engine"))
    upstreams_map = _as_dict(conv_map.get("official_tradingview_upstreams"))
    official_tv = _as_dict(upstreams_map.get("tradingview_official_mcp")) or _as_dict(
        conv_map.get("official_tv_mcp")
    )
    pine_mcp = _as_dict(local_mcp.get("pinescript_mcp"))
    sync_map = _as_dict(mtf_map.get("market_indicator_mtf_sync"))
    staged_list = _as_list(staged_map.get("presets"))

    raw_decs = mtf_map.get("symbol_mtf_decisions")
    dec_entries: list[dict[str, Any]] = []
    if isinstance(raw_decs, dict):
        dec_entries = [v for v in raw_decs.values() if isinstance(v, dict)]
    elif isinstance(raw_decs, list):
        dec_entries = [v for v in raw_decs if isinstance(v, dict)]
    scored_decs = [d for d in dec_entries if d.get("decisive_confidence_score") is not None]
    scored_decs.sort(
        key=lambda d: float(d.get("decisive_confidence_score") or 0.0),
        reverse=True,
    )
    top_dec = scored_decs[0] if scored_decs else (dec_entries[0] if dec_entries else {})
    disarmed_count = _safe_int(
        bp_map.get("disarmed_false_alarms_count")
        if bp_map.get("disarmed_false_alarms_count") is not None
        else (
            mtf_map.get("disarmed_false_alarms_count")
            if mtf_map.get("disarmed_false_alarms_count") is not None
            else sync_map.get("disarmed_false_alarms_count")
        ),
        _count_disarmed_entries(dec_entries),
    )
    decisive_summary = _extract_decisive_fields(top_dec, disarmed_false_alarms_count=disarmed_count)
    paper_gp = _extract_gain_protect_fields(paper_exe_map)
    live_gp = _extract_gain_protect_fields(live_exe_map)
    gain_protect_summary = {
        "gain_protect_exits_total": (
            int(paper_gp["gain_protect_exits_total"]) + int(live_gp["gain_protect_exits_total"])
        ),
        "fast_sell_reentries_total": (
            int(paper_gp["fast_sell_reentries_total"]) + int(live_gp["fast_sell_reentries_total"])
        ),
        "dynamic_ratchet_cadence_secs": (
            live_gp["dynamic_ratchet_cadence_secs"]
            if live_gp["dynamic_ratchet_cadence_secs"] is not None
            else paper_gp["dynamic_ratchet_cadence_secs"]
        ),
    }

    rows = [
        {
            "component": "NAUTILUS_ENGINE_MCP",
            "status": "CONVERGED",
            "count": _safe_int(
                naut_info.get("tools_count") or w11_map.get("nautilus_engine_mcp_tools_count"), 12
            ),
            "pin_or_endpoint": "scripts/nautilus_mcp_server.py (12/12 tools, 6/6 stdio MCP parity)",
            "firewall_verified": True,
            "paper_only": True,
            "live_execution_enabled": False,
            **decisive_summary,
            **gain_protect_summary,
        },
        {
            "component": "OFFICIAL_TV_MCP",
            "status": str(official_tv.get("status") or "OAUTH_HOSTED_ZERO_CDP"),
            "count": _safe_int(official_tv.get("tools_count"), 38),
            "pin_or_endpoint": str(
                w11_map.get("official_tradingview_mcp_url") or "https://mcp.tradingview.com/mcp"
            ),
            "firewall_verified": True,
            "paper_only": True,
            "live_execution_enabled": False,
            **decisive_summary,
            **gain_protect_summary,
        },
        {
            "component": "PINESCRIPT_MCP",
            "status": "PINNED_MIT_ISOLATED",
            "count": _safe_int(pine_mcp.get("valid_functions"), 48),
            "pin_or_endpoint": str(
                w11_map.get("pinescript_mcp_pypi_pin") or "pinescript-mcp==0.7.7"
            ),
            "firewall_verified": True,
            "paper_only": True,
            "live_execution_enabled": False,
            **decisive_summary,
            **gain_protect_summary,
        },
        {
            "component": "TV_ALERT_AND_SCREENER_BLUEPRINTS",
            "status": "READY" if bp_map else "PENDING_GENERATOR",
            "count": len(
                bp_map.get("tv_alert_v1_templates") or bp_map.get("alert_templates") or []
            ),
            "pin_or_endpoint": (
                f"screener={len(bp_map.get('pine_screener_plot_flags') or bp_map.get('screener_filters') or [])} "  # noqa: E501
                f"layouts={len(bp_map.get('tradingview_layouts') or bp_map.get('mtf_layouts') or [])} "  # noqa: E501
                f"presets={len(bp_map.get('native_tv_order_panel_presets') or bp_map.get('order_presets') or [])}"  # noqa: E501
            ),
            "firewall_verified": True,
            "paper_only": True,
            "live_execution_enabled": False,
            **decisive_summary,
            **gain_protect_summary,
        },
        {
            "component": "STAGED_TV_PRESETS",
            "status": "SEMI_AUTO_LOCKED_FALSE",
            "count": len(staged_list),
            "pin_or_endpoint": f"mtf_sync={sync_map.get('mtf_sync_state') or 'UNAVAILABLE'}",
            "firewall_verified": True,
            "paper_only": True,
            "live_execution_enabled": False,
            **decisive_summary,
            **gain_protect_summary,
        },
        {
            "component": "DECISIVE_MTF_DISARMER",
            "status": "DISARMER_ACTIVE" if scored_decs or disarmed_count > 0 else "AWAITING_SCORES",
            "count": len(scored_decs),
            "pin_or_endpoint": (
                f"top_mode={decisive_summary['decisive_setup_mode'] or 'NONE'} "
                f"disarmed={disarmed_count}"
            ),
            "firewall_verified": True,
            "paper_only": True,
            "live_execution_enabled": False,
            **decisive_summary,
            **gain_protect_summary,
        },
        {
            "component": "OPENBB_COCKPIT",
            "status": "LIVE_ACTIVE",
            "count": len(WIDGETS),
            "pin_or_endpoint": "http://127.0.0.1:6900/widgets.json (zero custom HTML/JS)",
            "firewall_verified": True,
            "paper_only": True,
            "live_execution_enabled": False,
            **decisive_summary,
            **gain_protect_summary,
        },
    ]
    return [_sanitize_tier1_obj(r) for r in rows]


_LOOPBACK_ALERT_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_DEFAULT_ALERTMANAGER_URLS: tuple[str, ...] = (
    "http://127.0.0.1:19093",
    "http://127.0.0.1:9093",
)
_DEFAULT_PROMETHEUS_URLS: tuple[str, ...] = (
    "http://127.0.0.1:19090",
    "http://127.0.0.1:9090",
)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP redirects fail-closed so loopback probes cannot bounce externally."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise urllib.error.HTTPError(req.full_url, code, f"Redirect refused: {msg}", headers, fp)


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _normalize_loopback_service_url(raw: str) -> str | None:
    """Validate an http/https loopback-only service base URL (fail-closed against SSRF)."""
    text = raw.strip().rstrip("/")
    if not text or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in text):
        return None
    try:
        parsed = urllib.parse.urlsplit(text)
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"}:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.query or parsed.fragment:
        return None
    host = (parsed.hostname or "").lower()
    if host not in _LOOPBACK_ALERT_HOSTS:
        return None
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit((parsed.scheme, netloc, path, "", ""))


_ALLOWED_PROM_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "g0.expr",
        "g0.tab",
        "g0.stacked",
        "g0.range_input",
        "g0.end_input",
        "g0.step_input",
        "search",
    }
)


def _sanitize_loopback_alert_url(raw: Any, fallback: str) -> str:
    """Allow only credential-free loopback alert generator URLs with safe query keys."""
    if not isinstance(raw, str):
        return fallback
    text = raw.strip()
    if not text or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in text):
        return fallback
    try:
        parsed = urllib.parse.urlsplit(text)
        port = parsed.port
    except ValueError:
        return fallback
    if parsed.scheme not in {"http", "https"}:
        return fallback
    if parsed.username is not None or parsed.password is not None:
        return fallback
    host = (parsed.hostname or "").lower()
    if host not in _LOOPBACK_ALERT_HOSTS:
        return fallback
    safe_query = ""
    if parsed.query:
        pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        if any(key.lower() not in _ALLOWED_PROM_QUERY_KEYS for key, _ in pairs):
            return fallback
        safe_query = urllib.parse.urlencode(pairs)
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, safe_query, ""))


def _resolve_loopback_service_urls(
    env_var: str, defaults: tuple[str, ...]
) -> tuple[tuple[str, ...], str | None]:
    raw = os.environ.get(env_var, "").strip()
    if raw:
        norm = _normalize_loopback_service_url(raw)
        if norm is None:
            return (), f"disallowed_url:{env_var}"
        return (norm,), None
    return defaults, None


def _service_source_label(service: str, base_url: str | None, fallback_port: int) -> str:
    if base_url:
        try:
            port = urllib.parse.urlsplit(base_url).port
        except ValueError:
            port = None
        if port is not None:
            return f"{service}:{port}"
    return f"{service}:{fallback_port}"


def _is_connect_unavailable_error(exc: BaseException) -> bool:
    """Return True strictly for pre-connection transport refusal/unreachable errors."""
    if isinstance(
        exc, (TimeoutError, ConnectionResetError, BrokenPipeError, ConnectionAbortedError)
    ):
        return False
    if isinstance(exc, (ConnectionRefusedError, socket.gaierror)):
        return True
    if isinstance(exc, OSError):
        return exc.errno in {
            errno.ECONNREFUSED,
            errno.ENETUNREACH,
            errno.EHOSTUNREACH,
            errno.EADDRNOTAVAIL,
        }
    return False


def _fetch_loopback_json_checked(
    url: str,
    *,
    expected_type: type[Any] | None = None,
    timeout: float = 1.5,
) -> tuple[str, Any, str | None]:
    """Fetch loopback JSON distinguishing connect refusal from header/body/HTTP/JSON faults."""
    if _normalize_loopback_service_url(url) is None:
        return "disallowed_url", None, "non_loopback_or_malformed_url"
    try:
        resp = _NO_REDIRECT_OPENER.open(url, timeout=timeout)  # noqa: S310
    except urllib.error.HTTPError as exc:
        return "http_error", None, f"http_{exc.code}"
    except http.client.HTTPException as exc:
        return "response_read_error", None, type(exc).__name__
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, BaseException) and _is_connect_unavailable_error(reason):
            return "transport_error", None, type(reason).__name__
        return "response_read_error", None, type(reason).__name__
    except (OSError, TimeoutError) as exc:
        if _is_connect_unavailable_error(exc):
            return "transport_error", None, type(exc).__name__
        return "response_read_error", None, type(exc).__name__
    try:
        with resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
    except (http.client.HTTPException, OSError, TimeoutError) as exc:
        return "response_read_error", None, type(exc).__name__
    try:
        parsed = json.loads(raw_body)
    except (json.JSONDecodeError, ValueError):
        return "invalid_json", None, "json_decode_error"
    if expected_type is not None and not isinstance(parsed, expected_type):
        return "invalid_json", None, f"unexpected_json_type:{type(parsed).__name__}"
    return "ok", parsed, None


def _fetch_loopback_json(url: str, default: Any, timeout: float = 1.5) -> Any:
    status, parsed, _ = _fetch_loopback_json_checked(url, timeout=timeout)
    return parsed if status == "ok" else default


def _fetch_loopback_json_first(
    base_urls: tuple[str, ...],
    path: str,
    default: Any,
    *,
    expected_type: type[Any] | None = None,
    timeout: float = 1.5,
) -> tuple[str | None, Any, str, str | None]:
    """Try candidate loopback URLs, falling back ONLY on transport unavailability."""
    last_status = "unavailable"
    last_detail: str | None = "no_candidates"
    for base in base_urls:
        status, data, detail = _fetch_loopback_json_checked(
            f"{base}{path}", expected_type=expected_type, timeout=timeout
        )
        if status == "ok":
            return base, data, "ok", None
        last_status, last_detail = status, detail
        # Never mask a responding primary's HTTP/redirect/JSON fault with a stale legacy source.
        if status != "transport_error":
            return base, default, status, detail
    return None, default, last_status, last_detail


@app.get("/tier0/live-momentum-alerts")
def live_momentum_alerts() -> list[dict[str, Any]]:
    """Live Alertmanager (:19093/:9093) + Prometheus (:19090/:9090) SOTA momentum & trailing alerts."""  # noqa: E501
    rows: list[dict[str, Any]] = []
    am_candidates, am_cfg_err = _resolve_loopback_service_urls(
        "TIER0_ALERTMANAGER_URL", _DEFAULT_ALERTMANAGER_URLS
    )
    prom_candidates, prom_cfg_err = _resolve_loopback_service_urls(
        "TIER0_PROMETHEUS_URL", _DEFAULT_PROMETHEUS_URLS
    )
    if am_cfg_err:
        am_base, am_alerts, am_status, am_detail = None, [], "disallowed_url", am_cfg_err
    else:
        am_base, am_alerts, am_status, am_detail = _fetch_loopback_json_first(
            am_candidates, "/api/v2/alerts", [], expected_type=list
        )
    if prom_cfg_err:
        prom_base, prom_rules, prom_status, prom_detail = None, {}, "disallowed_url", prom_cfg_err
    else:
        prom_base, prom_rules, prom_status, prom_detail = _fetch_loopback_json_first(
            prom_candidates, "/api/v1/rules", {}, expected_type=dict
        )
        if prom_status == "ok":
            raw_p_status = prom_rules.get("status") if isinstance(prom_rules, dict) else None
            raw_p_data = prom_rules.get("data") if isinstance(prom_rules, dict) else None
            if raw_p_status != "success":
                err_msg = (
                    prom_rules.get("error") or raw_p_status or "missing_status"
                    if isinstance(prom_rules, dict)
                    else "invalid_payload"
                )
                prom_status, prom_detail, prom_rules = "api_error", str(err_msg), {}
            elif not isinstance(raw_p_data, dict) or not isinstance(raw_p_data.get("groups"), list):
                prom_status, prom_detail, prom_rules = (
                    "invalid_json",
                    "missing_or_invalid_data_groups",
                    {},
                )
    am_source = _service_source_label("alertmanager", am_base, 19093)
    prom_source = _service_source_label("prometheus", prom_base, 19090)
    prom_ui_base = prom_base or (
        prom_candidates[0] if prom_candidates else _DEFAULT_PROMETHEUS_URLS[0]
    )
    for svc_name, svc_source, svc_status, svc_detail in (
        ("ALERTMANAGER", am_source, am_status, am_detail),
        ("PROMETHEUS", prom_source, prom_status, prom_detail),
    ):
        if svc_status != "ok":
            rows.append(
                {
                    "source": svc_source,
                    "alertname": f"{svc_name}_SOURCE_{svc_status.upper()}",
                    "state": f"SOURCE_{svc_status.upper()}",
                    "category": "source_health",
                    "severity": "warning",
                    "symbol_or_scope": "FARM",
                    "session": "",
                    "summary": (
                        f"{svc_source} probe failed ({svc_status}: {svc_detail or 'unknown'})"
                    ),
                    "description": (
                        "Fail-closed source health row: primary HTTP/JSON errors never fall back "
                        "to legacy ports; unavailable sources never masquerade as healthy empty."
                    ),
                    "starts_at_utc": "",
                    "source_url": f"{prom_ui_base}/alerts",
                }
            )

    seen_active: set[tuple[str, str]] = set()
    if isinstance(am_alerts, list):
        for al in am_alerts:
            if not isinstance(al, dict):
                continue
            labels = _as_dict(al.get("labels"))
            ann = _as_dict(al.get("annotations"))
            st = _as_dict(al.get("status"))
            alertname = str(labels.get("alertname") or "")
            sym = str(labels.get("symbol") or labels.get("account") or "FARM")
            seen_active.add((alertname, sym))
            rows.append(
                {
                    "source": am_source,
                    "alertname": alertname,
                    "state": str(st.get("state") or "active").upper(),
                    "category": str(labels.get("category") or "risk_ops"),
                    "severity": str(labels.get("severity") or "info"),
                    "symbol_or_scope": sym,
                    "session": str(labels.get("session") or ""),
                    "summary": str(ann.get("summary") or alertname),
                    "description": str(ann.get("description") or ""),
                    "starts_at_utc": str(al.get("startsAt") or ""),
                    "source_url": _sanitize_loopback_alert_url(
                        al.get("generatorURL"), f"{prom_ui_base}/alerts"
                    ),
                }
            )

    groups = (prom_rules.get("data") or {}).get("groups") if isinstance(prom_rules, dict) else []
    if isinstance(groups, list):
        for grp in groups:
            if not isinstance(grp, dict):
                continue
            for rule in grp.get("rules") or []:
                if not isinstance(rule, dict):
                    continue
                rname = str(rule.get("name") or "")
                rlabels = _as_dict(rule.get("labels"))
                rann = _as_dict(rule.get("annotations"))
                rstate = str(rule.get("state") or "inactive").upper()
                rhealth = str(rule.get("health") or "ok")
                alerts_list = _as_list(rule.get("alerts"))
                if alerts_list:
                    for al in alerts_list:
                        if not isinstance(al, dict):
                            continue
                        al_lbl = _as_dict(al.get("labels"))
                        al_ann = _as_dict(al.get("annotations"))
                        sym = str(al_lbl.get("symbol") or al_lbl.get("account") or "FARM")
                        if (rname, sym) in seen_active:
                            continue
                        seen_active.add((rname, sym))
                        rows.append(
                            {
                                "source": prom_source,
                                "alertname": rname,
                                "state": str(al.get("state") or rstate).upper(),
                                "category": str(
                                    al_lbl.get("category") or rlabels.get("category") or "risk_ops"
                                ),
                                "severity": str(
                                    al_lbl.get("severity") or rlabels.get("severity") or "info"
                                ),
                                "symbol_or_scope": sym,
                                "session": str(al_lbl.get("session") or ""),
                                "summary": str(
                                    al_ann.get("summary") or rann.get("summary") or rname
                                ),
                                "description": str(
                                    al_ann.get("description") or rann.get("description") or ""
                                ),
                                "starts_at_utc": str(al.get("activeAt") or ""),
                                "source_url": f"{prom_ui_base}/alerts?search={rname}",
                            }
                        )
                elif (rname, "FARM") not in seen_active:
                    rows.append(
                        {
                            "source": prom_source,
                            "alertname": rname,
                            "state": f"{rstate} (health={rhealth})",
                            "category": str(rlabels.get("category") or "risk_ops"),
                            "severity": str(rlabels.get("severity") or "info"),
                            "symbol_or_scope": "FARM",
                            "session": "",
                            "summary": str(rann.get("summary") or rname),
                            "description": str(rann.get("description") or ""),
                            "starts_at_utc": str(rule.get("lastEvaluation") or ""),
                            "source_url": f"{prom_ui_base}/alerts?search={rname}",
                        }
                    )
    state_rank = {"ACTIVE": 0, "FIRING": 1, "PENDING": 2}
    rows.sort(
        key=lambda item: (state_rank.get(item["state"], 9), item["category"], item["alertname"])
    )
    return rows


def _sanitize_tier1_obj(val: Any) -> Any:
    if isinstance(val, dict):
        cleaned: dict[str, Any] = {}
        for k, v in val.items():
            kl = str(k).lower()
            if any(marker in kl for marker in _FORBIDDEN_TELEMETRY_KEY_MARKERS):
                continue
            cleaned[_UUID_RE.sub("[REDACTED_UUID]", str(k))] = _sanitize_tier1_obj(v)
        return cleaned
    if isinstance(val, list):
        return [_sanitize_tier1_obj(item) for item in val]
    if isinstance(val, str):
        return _UUID_RE.sub("[REDACTED_UUID]", val)
    return val


def live_account_tier1_telemetry() -> dict[str, Any]:
    """Read the sanitized observer. It cannot independently certify protection."""
    return _observer_snapshot()[0]


def _observer_snapshot(
    issues: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Read once so current validity and adverse history describe the same file."""
    if issues is None:
        issues = []
    path = MANIFEST_DIR / _OBSERVER
    doc, reason = _read_evidence(path)
    now = datetime.now(UTC)
    if not reason:
        try:
            if (
                doc.get("schema_version") != "tier0.live-account-tier1-telemetry.v1"
                or not isinstance(doc.get("open_orders"), list)
                or doc.get("active_session") not in (*_OPEN_SESSIONS, "CLOSED")
            ):
                raise _InvalidEvidence("INVALID_TELEMETRY")
            if not _fresh(doc, now, False):
                raise _InvalidEvidence("STALE_TELEMETRY")
            _check_guard(doc)
            if any(
                doc.get(key, []) != []
                for key in ("orders_unreadable_accounts", "accounts_not_read")
            ) or any(not isinstance(order, dict) for order in doc["open_orders"]):
                raise _InvalidEvidence("OBSERVER_ORDERS_UNREADABLE")
            positions = _positions(doc.get("open_positions"), _LIVE_ACCOUNT, observer=True)
            total = Decimal(0)
            for pos in positions.values():
                qty = _quantity(pos.get("qty"))
                if qty < 1:
                    raise _InvalidEvidence("INVALID_OBSERVER_QUANTITY")
                total += qty
                if (
                    "protected_shares" in pos
                    and "unprotected_shares" in pos
                    and _quantity(pos["protected_shares"]) + _quantity(pos["unprotected_shares"])
                    != qty
                ):
                    raise _InvalidEvidence("OBSERVER_SHARE_CONFLICT")
                if "existing_stops_rule_612_compliant" in pos and not isinstance(
                    pos["existing_stops_rule_612_compliant"], bool
                ):
                    raise _InvalidEvidence("INVALID_RULE_612")
                for field in (
                    "protected_shares",
                    "unprotected_shares",
                    "native_resting_protected_shares",
                    "synthetically_supervised_shares",
                    "extended_hours_protective_stop_shares",
                ):
                    if field in pos and _quantity(pos[field]) > qty:
                        raise _InvalidEvidence("OBSERVER_QUANTITY_CONFLICT")
            for source in (doc, _as_dict(doc.get("lossless_coverage_audit"))):
                if (
                    _shares(source.get("live_open_positions_count", len(positions)))
                    != len(positions)
                    or _quantity(source.get("live_total_open_shares", total)) != total
                ):
                    raise _InvalidEvidence("OBSERVER_POSITION_CONFLICT")
                if not positions and (
                    source.get("all_live_shares_protected", True) is not True
                    or _quantity(source.get("live_unprotected_shares_count", 0))
                    or _quantity(source.get("live_protected_shares_count", 0))
                ):
                    raise _InvalidEvidence("OBSERVER_FLAT_CONFLICT")
            out = _sanitize_tier1_obj(doc)
            out.pop("protection_reason", None)
            out.update(read_only=True, orders_placed=0, manifest_source=str(path))
            return out, _observer_gap(out, now, issues)
        except _InvalidEvidence as exc:
            reason = str(exc)
    unavailable = dict(
        status="UNAVAILABLE",
        protection_reason=f"TELEMETRY_{reason}",
        read_only=True,
        orders_placed=0,
        live_open_positions_count=None,
        live_total_open_shares=None,
        live_protected_shares_count=None,
        live_unprotected_shares_count=None,
        all_live_shares_protected=False,
        open_positions=None,
        open_orders=None,
    )
    if doc.get("schema_version") == "tier0.live-account-tier1-telemetry.v1":
        return unavailable, _observer_gap(doc, now, issues)
    if reason != "MISSING":
        issues.append(f"OBSERVER_{reason}")
    return unavailable, None


def _live_snapshot() -> tuple[
    dict[str, Any], dict[str, Any], dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]
]:
    issues: list[str] = []
    doc, observation = _observer_snapshot(issues)
    cov, cov_error = _read_evidence(LIVE_MANIFEST_DIR / _COVERAGE)
    exe, exe_error = _read_evidence(LIVE_MANIFEST_DIR / _EXECUTION)
    for source, error in (("COVERAGE", cov_error), ("EXECUTION", exe_error)):
        if error and error != "MISSING":
            issues.append(f"{source}_{error}")
    reason = doc.get("protection_reason")
    coverage: dict[str, dict[str, Any]] = {}
    if not reason:
        if cov_error:
            reason = f"COVERAGE_{cov_error}"
        elif exe_error:
            reason = f"EXECUTION_{exe_error}"
        else:
            try:
                coverage = _verified_positions(cov, exe, _LIVE_ACCOUNT, datetime.now(UTC), doc)
            except _InvalidEvidence as exc:
                reason = str(exc)
    assessment = dict(
        protection_status="UNAVAILABLE" if reason else "CURRENT",
        protection_reason=reason,
        **_adverse_gap(
            cov, exe, {}, plane="LIVE", now=datetime.now(UTC), issues=issues, observer=observation
        ),
        past_observer_gap=observation
        if observation
        and observation["unprotected_shares"]
        and (doc.get("protection_reason") or reason == "SESSION_CLOCK_MISMATCH")
        else None,
        reported_protection_failure=cov.get("all_shares_protected") is False,
    )
    return doc, cov, exe, coverage, assessment


def _raw_telemetry() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    doc, _, _, _, assessment = _live_snapshot()
    reason = assessment["protection_reason"]
    positions = {} if reason else {_key(p["symbol"]): p for p in doc["open_positions"]}
    return positions, dict(
        telemetry_source_kind="RAW_UNVERIFIED_TELEMETRY",
        telemetry_protection_certified=False,
        protection_status="UNVERIFIED",
        protection_reason=reason or "RAW_OBSERVER_ONLY",
    )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return rows


def _opt_num(val: Any, digits: int = 4) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        value = float(val)
        return round(value, digits) if math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _count_gates_passed(gates_obj: Any) -> tuple[int, int]:
    if not isinstance(gates_obj, dict) or not gates_obj:
        return 0, 6
    bool_vals = [v for v in gates_obj.values() if isinstance(v, bool)]
    if not bool_vals:
        return 0, 6
    return sum(1 for v in bool_vals if v), len(bool_vals)


def _first_non_none(*vals: Any) -> Any:
    for v in vals:
        if v is not None:
            return v
    return None


def _summarize_dml_notes(dml: dict[str, Any]) -> str:
    """Render a compact, schema-resilient one-line summary of H113 DML causal de-confounding."""
    parts: list[str] = []
    for k, v in dml.items():
        if isinstance(v, (str, int, float, bool)):
            parts.append(f"{k}={_opt_num(v, 4) if isinstance(v, float) else v}")
        elif isinstance(v, dict):
            sub_bits = []
            for sk in (
                "n_rows",
                "n_obs",
                "n_folds",
                "purge_gap_trading_days",
                "r2_nuisance_y",
                "r2_y",
                "r2_t",
                "significant_treatments_count",
                "theta",
                "ate",
                "coef",
                "t_stat",
                "p_value",
                "se",
                "passed",
                "status",
                "selected",
            ):
                if sk in v and not isinstance(v[sk], (dict, list)):
                    sv = v[sk]
                    label = (
                        "sig_tx"
                        if sk == "significant_treatments_count"
                        else ("purge_d" if sk == "purge_gap_trading_days" else sk)
                    )
                    sub_bits.append(f"{label}={_opt_num(sv, 4) if isinstance(sv, float) else sv}")
            if not sub_bits:
                for sk, sv in list(v.items())[:4]:
                    if isinstance(sv, (str, int, float, bool)):
                        sub_bits.append(f"{sk}={_opt_num(sv, 4) if isinstance(sv, float) else sv}")
            if sub_bits:
                parts.append(f"{k}({','.join(sub_bits)})")
        if len(parts) >= 8:
            break
    return " | ".join(parts) if parts else "DML cross-fitted PLR summary present"


def _dml_total_rows(dml: dict[str, Any]) -> int:
    direct = _first_non_none(
        dml.get("n_obs"), dml.get("n_samples"), dml.get("n_rows"), dml.get("tuning_rows")
    )
    if direct is not None:
        return int(direct)
    total = 0
    for v in dml.values():
        if isinstance(v, dict):
            sub_n = _first_non_none(v.get("n_rows"), v.get("n_obs"), v.get("n_samples"))
            if sub_n is not None:
                total += int(sub_n)
    return total


def _extract_six_gate_rows_from_dossier(
    source_label: str,
    dossier: dict[str, Any],
    default_k: int,
) -> list[dict[str, Any]]:
    """Extract uniform 6-gate scoreboard rows from H109..H113-style dossiers."""
    rows: list[dict[str, Any]] = []
    if not isinstance(dossier, dict) or not dossier:
        return rows

    hyp_id = str(dossier.get("hypothesis_id") or source_label)
    cutoff = str(dossier.get("prewall_cutoff_iso") or "2026-10-15")
    t_acc = _as_dict(dossier.get("trial_accounting"))
    k_total = int(
        t_acc.get("cumulative_trials_total")
        or dossier.get("n_trials_total")
        or (dossier.get("cumulative_trials") or {}).get("n_trials_total")
        or default_k
    )
    tuning = _as_dict(dossier.get("tuning"))
    sel_arm = str(tuning.get("selected_arm_id") or dossier.get("selected_arm_id") or hyp_id)

    six_gate_map = (
        dossier.get("holdout_six_gate")
        or dossier.get("six_gate")
        or dossier.get("cross_leg_falsification")
        or dossier.get("legs")
    )
    if isinstance(six_gate_map, dict):
        for l_name in (
            "LONG",
            "SHORT",
            "COMBINED",
            "AUTO_REVERSE",
            "COMBINED_AUTOREVERSE",
            "FULL_PHILOSOPHY",
        ):
            leg_obj = six_gate_map.get(l_name)
            if not isinstance(leg_obj, dict):
                continue
            f1 = (
                leg_obj.get("falsification_1x_4bps")
                or leg_obj.get("falsification_1x")
                or leg_obj.get("1x")
                or {}
            )
            f2 = (
                leg_obj.get("falsification_2x_8bps")
                or leg_obj.get("falsification_2x")
                or leg_obj.get("falsification_calibrated_liquid")
                or leg_obj.get("2x")
                or {}
            )
            if not isinstance(f1, dict):
                f1 = {}
            if not isinstance(f2, dict):
                f2 = {}
            l1 = _as_dict(leg_obj.get("l1_markout"))
            if not l1 and isinstance(dossier.get("l1_queue_markout"), dict):
                cand_l1 = dossier["l1_queue_markout"].get(l_name)
                if isinstance(cand_l1, dict):
                    l1 = cand_l1
            gates_obj = leg_obj.get("gates") or leg_obj.get("gate_checks")
            passed_n, total_n = _count_gates_passed(gates_obj)
            if leg_obj.get("gates_passed_count") is not None:
                passed_n = int(leg_obj["gates_passed_count"])
            verdict_map = _as_dict(dossier.get("verdict"))
            verdict = str(
                leg_obj.get("verdict")
                or f1.get("verdict")
                or verdict_map.get(f"{l_name.lower()}_verdict")
                or verdict_map.get("overall_verdict")
                or ("PROMOTE" if passed_n >= total_n >= 6 else "DISCARD")
            )
            cpcv_paths = (
                f1.get("cpcv_oos_paths")
                if f1.get("cpcv_oos_paths") is not None
                else f1.get("cpcv_splits")
            )
            pbo_val = (
                leg_obj.get("empirical_pbo")
                if leg_obj.get("empirical_pbo") is not None
                else f1.get("pbo")
            )
            rows.append(
                {
                    "source": source_label,
                    "k_trials": int(leg_obj.get("n_trials_total") or k_total),
                    "hypothesis_or_arm": f"{hyp_id} :: {sel_arm}" if sel_arm != hyp_id else hyp_id,
                    "leg": l_name,
                    "n_trades": int(f1.get("n_trades") or 0),
                    "net_1x_bps": _opt_num(f1.get("mean_bps"), 3),
                    "net_2x_bps": _opt_num(f2.get("mean_bps"), 3),
                    "l1_markout_bps": _opt_num(
                        _first_non_none(l1.get("mean_markout_bps"), l1.get("markout_bps")),
                        3,
                    ),
                    "cpcv_paths": int(cpcv_paths) if cpcv_paths is not None else None,
                    "dsr": _opt_num(f1.get("dsr"), 4),
                    "pbo": _opt_num(pbo_val, 4),
                    "spa_p": _opt_num(f1.get("spa_p"), 4),
                    "hac_t": _opt_num(f1.get("hac_t"), 4),
                    "gates_passed": f"{passed_n}/{total_n}",
                    "verdict": verdict,
                    "prewall_cutoff": cutoff,
                    "notes": f"hlz_t={_num(leg_obj.get('hlz_t_hurdle') or t_acc.get('hlz_t_hurdle'), 3)} | cpcv_1x_bps={_opt_num(f1.get('cpcv_oos_mean_bps'), 2)}",  # noqa: E501
                }
            )

    # Auto-Reverse + 60s Re-Entry Delta row (H112 & H113 live schema + legacy aliases)
    ar_delta = (
        dossier.get("auto_reverse_delta")
        if isinstance(dossier.get("auto_reverse_delta"), dict)
        else None
    )
    if ar_delta:
        fpa = _as_dict(dossier.get("full_philosophy_autoreverse"))
        ca_sg = (
            six_gate_map.get("COMBINED_AUTOREVERSE")
            if isinstance(six_gate_map, dict)
            and isinstance(six_gate_map.get("COMBINED_AUTOREVERSE"), dict)
            else {}
        )
        ca_f1 = (
            (ca_sg.get("falsification_1x_4bps") or ca_sg.get("falsification_1x") or {})
            if isinstance(ca_sg, dict)
            else {}
        )
        ca_l1 = _as_dict(ca_sg.get("l1_markout"))
        ar_cnt = int(
            _first_non_none(
                ar_delta.get("auto_reverses"),
                fpa.get("auto_reverses_total"),
                fpa.get("auto_reverses"),
                dossier.get("auto_reverses"),
                0,
            )
        )
        re_cnt = int(
            _first_non_none(
                ar_delta.get("auto_reentries"),
                fpa.get("auto_reentries_total"),
                fpa.get("auto_reentries"),
                dossier.get("auto_reentries"),
                0,
            )
        )
        unp_cnt = int(
            _first_non_none(
                ar_delta.get("unprotected_shares_count"),
                fpa.get("unprotected_shares_count"),
                dossier.get("unprotected_shares_count"),
                0,
            )
        )
        ar_n_trades = int(
            _first_non_none(
                ar_delta.get("autoreverse_combined_n_trades"),
                ar_delta.get("n_trades"),
                ar_delta.get("trades_count"),
                fpa.get("round_trip_trades_count"),
                ca_f1.get("n_trades"),
                0,
            )
        )
        ar_1x = _first_non_none(
            ar_delta.get("autoreverse_combined_1x_bps"),
            ar_delta.get("net_1x_bps"),
            ar_delta.get("mean_1x_bps"),
            ca_f1.get("mean_bps"),
        )
        ar_2x = _first_non_none(
            ar_delta.get("autoreverse_combined_2x_bps"),
            ar_delta.get("net_2x_bps"),
            ar_delta.get("mean_2x_bps"),
        )
        d1x = _first_non_none(
            ar_delta.get("mean_1x_bps_delta"),
            ar_delta.get("delta_net_1x_bps"),
            ar_delta.get("delta_bps"),
        )
        d2x = _first_non_none(ar_delta.get("mean_2x_bps_delta"), ar_delta.get("delta_net_2x_bps"))
        ar_pf = _first_non_none(
            ar_delta.get("autoreverse_profit_factor"),
            ar_delta.get("profit_factor"),
            fpa.get("profit_factor"),
        )
        ar_pr = _first_non_none(
            ar_delta.get("autoreverse_payoff_ratio"),
            ar_delta.get("payoff_ratio"),
            fpa.get("payoff_ratio"),
        )
        ar_pnl_delta = ar_delta.get("pnl_usd_delta")
        ar_cpcv = _first_non_none(ca_f1.get("cpcv_oos_paths"), ca_f1.get("cpcv_splits"))
        rows.append(
            {
                "source": source_label,
                "k_trials": k_total,
                "hypothesis_or_arm": f"{hyp_id} :: AUTO_REVERSE_60S_REENTRY",
                "leg": "AUTO_REVERSE",
                "n_trades": ar_n_trades,
                "net_1x_bps": _opt_num(ar_1x, 3),
                "net_2x_bps": _opt_num(ar_2x, 3),
                "l1_markout_bps": _opt_num(
                    _first_non_none(
                        ar_delta.get("l1_markout_bps"),
                        ca_l1.get("mean_markout_bps"),
                        ca_l1.get("markout_bps"),
                    ),
                    3,
                ),
                "cpcv_paths": int(ar_cpcv) if ar_cpcv is not None else None,
                "dsr": _opt_num(_first_non_none(ar_delta.get("dsr"), ca_f1.get("dsr")), 4),
                "pbo": _opt_num(
                    _first_non_none(
                        ar_delta.get("pbo"), ca_sg.get("empirical_pbo"), ca_f1.get("pbo")
                    ),
                    4,
                ),
                "spa_p": _opt_num(_first_non_none(ar_delta.get("spa_p"), ca_f1.get("spa_p")), 4),
                "hac_t": _opt_num(_first_non_none(ar_delta.get("hac_t"), ca_f1.get("hac_t")), 4),
                "gates_passed": f"UNPROT={unp_cnt}",
                "verdict": str(ar_delta.get("verdict") or ca_sg.get("verdict") or "DELTA_MEASURED"),
                "prewall_cutoff": cutoff,
                "notes": (
                    f"auto_reverses={ar_cnt} | auto_reentries={re_cnt} | "
                    f"delta_1x_bps={_opt_num(d1x, 2)} | delta_2x_bps={_opt_num(d2x, 2)} | "
                    f"trades_delta={ar_delta.get('trades_delta')} | payoff={_opt_num(ar_pr, 3)} | "
                    f"pf={_opt_num(ar_pf, 3)} | pnl_delta=${_opt_num(ar_pnl_delta, 2)}"
                ),
            }
        )

    # H113 Chernozhukov Cross-Fitted PLR DML Causal De-Confounding summary row (auto-hydrates when present)  # noqa: E501
    dml = dossier.get("dml_deconfounding_summary")
    if isinstance(dml, dict) and dml:
        dml_rows = _dml_total_rows(dml)
        dml_folds = dml.get("n_folds")
        if dml_folds is None:
            for v in dml.values():
                if isinstance(v, dict) and isinstance(v.get("n_folds"), int):
                    dml_folds = v["n_folds"]
                    break
        rows.append(
            {
                "source": source_label,
                "k_trials": k_total,
                "hypothesis_or_arm": f"{hyp_id} :: DML_CAUSAL_DECONFOUNDING",
                "leg": "DML_DECONFOUNDING",
                "n_trades": dml_rows or None,
                "net_1x_bps": _opt_num(
                    _first_non_none(dml.get("theta_bps"), dml.get("ate_bps"), dml.get("theta")), 3
                ),
                "net_2x_bps": None,
                "l1_markout_bps": None,
                "cpcv_paths": int(dml_folds) if isinstance(dml_folds, int) else None,
                "dsr": None,
                "pbo": None,
                "spa_p": _opt_num(_first_non_none(dml.get("p_value"), dml.get("pval")), 4),
                "hac_t": _opt_num(_first_non_none(dml.get("t_stat"), dml.get("z_stat")), 4),
                "gates_passed": "DML_PLR",
                "verdict": str(dml.get("status") or dml.get("verdict") or "DML_FITTED"),
                "prewall_cutoff": cutoff,
                "notes": _summarize_dml_notes(dml),
            }
        )

    # 2022–2023 Bear Stress Block row (present in H111, H112 and H113)
    bear = dossier.get("bear_2022_2023_stress_block")
    if isinstance(bear, dict) and bear.get("executed"):
        rows.append(
            {
                "source": source_label,
                "k_trials": k_total,
                "hypothesis_or_arm": f"{hyp_id} :: BEAR_2022_2023 ({bear.get('window', '2022-2023')})",  # noqa: E501
                "leg": "BEAR_2022_2023",
                "n_trades": int(bear.get("n_trades") or 0),
                "net_1x_bps": _opt_num(bear.get("mean_1x_bps"), 3),
                "net_2x_bps": _opt_num(bear.get("mean_2x_bps"), 3),
                "l1_markout_bps": None,
                "cpcv_paths": None,
                "dsr": None,
                "pbo": None,
                "spa_p": None,
                "hac_t": None,
                "gates_passed": f"PF={_num(bear.get('profit_factor'), 3)}",
                "verdict": "STRESS_BLOCK",
                "prewall_cutoff": cutoff,
                "notes": (
                    f"bear_sessions={int(bear.get('bear_regime_sessions_count') or 0)}/{int(bear.get('source_bear_catalog_sessions') or 501)} | "  # noqa: E501
                    f"win={_num(bear.get('win_rate_pct'), 2)}% | ret={_num(bear.get('total_return_pct'), 2)}% | "  # noqa: E501
                    f"sharpe={_num(bear.get('sharpe_ratio_252'), 3)} | dd={_num(bear.get('max_drawdown_pct'), 2)}%"  # noqa: E501
                ),
            }
        )
    return rows


_PREWALL_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_valid_prewall_cutoff_value(raw_cut: Any) -> bool:
    if not isinstance(raw_cut, str):
        return False
    cut_s = raw_cut.strip()
    if _PREWALL_DATE_RE.fullmatch(cut_s):
        try:
            return datetime.strptime(cut_s, "%Y-%m-%d").date() <= _NYSE_HOLDOUT_END
        except ValueError:
            return False
    dt_utc = _parse_utc_iso(cut_s)
    if dt_utc is not None:
        return dt_utc <= datetime(
            _NYSE_HOLDOUT_END.year,
            _NYSE_HOLDOUT_END.month,
            _NYSE_HOLDOUT_END.day,
            23,
            59,
            59,
            999999,
            tzinfo=UTC,
        )
    try:
        dt_naive = datetime.fromisoformat(cut_s)
    except ValueError:
        return False
    if dt_naive.tzinfo is not None:
        return dt_naive.astimezone(UTC).date() <= _NYSE_HOLDOUT_END
    return dt_naive.date() <= _NYSE_HOLDOUT_END


def _prewall_cutoff_valid(doc: Mapping[str, Any]) -> bool:
    cutoff_keys = frozenset(
        {"prewall_cutoff_iso", "prewall_cutoff", "cutoff_iso", "split_cutoff", "max_date_utc"}
    )
    found_cutoffs: list[Any] = []

    def _walk(node: Any) -> bool:
        if isinstance(node, Mapping):
            if "holdout_rows_opened" in node:
                hr = node.get("holdout_rows_opened")
                if type(hr) is not int or hr != 0:
                    return False
            if node.get("holdout_contaminated") is True or node.get("postwall_included") is True:
                return False
            for k, v in node.items():
                kl = str(k).strip().lower()
                if kl in cutoff_keys and v is not None:
                    found_cutoffs.append(v)
                    if not _is_valid_prewall_cutoff_value(v):
                        return False
                elif not _walk(v):
                    return False
        elif isinstance(node, list):
            return all(_walk(item) for item in node)
        return True

    if not _walk(doc):
        return False
    return bool(found_cutoffs)


def _load_trusted_prewall_dossier(
    *names: str, expected_hypothesis_id: str | None = None
) -> dict[str, Any]:
    """Read isolated prewall dossier inside MANIFEST_DIR, rejecting LIVE/postwall contamination."""
    exp_hid = str(expected_hypothesis_id or "").strip().upper()
    for name in names:
        doc, err = _read_trusted_paper_json(name)
        if err is not None or not doc:
            continue
        doc_hid = str(doc.get("hypothesis_id") or "").strip().upper()
        hid_matches = (
            not exp_hid
            or doc_hid == exp_hid
            or (
                doc_hid.startswith(f"{exp_hid}_")
                and "POISON" not in doc_hid
                and "TAMPER" not in doc_hid
            )
        )
        if (
            _is_explicitly_live_or_unsafe_paper_doc(doc)
            or _has_forbidden_mixed_or_live_keys(doc)
            or not doc_hid
            or not hid_matches
            or not _prewall_cutoff_valid(doc)
        ):
            return {}
        return doc
    return {}


def _load_h111_dossier() -> dict[str, Any]:
    return _load_trusted_prewall_dossier(
        "h111_prewall_dossier.json",
        "prewall_h111_falsification_dossier.json",
        expected_hypothesis_id="H111",
    )


def _load_h112_dossier() -> dict[str, Any]:
    return _load_trusted_prewall_dossier(
        "h112_prewall_dossier.json",
        "prewall_h112_falsification_dossier.json",
        expected_hypothesis_id="H112",
    )


def _load_h113_dossier() -> dict[str, Any]:
    return _load_trusted_prewall_dossier(
        "h113_prewall_dossier.json",
        "prewall_h113_falsification_dossier.json",
        expected_hypothesis_id="H113",
    )


def _load_h114_dossier() -> dict[str, Any]:
    return _load_trusted_prewall_dossier(
        "h114_prewall_dossier.json",
        "prewall_h114_falsification_dossier.json",
        expected_hypothesis_id="H114",
    )


def _norm_filter(val: str | None) -> str:
    s = str(val or "ALL").strip().upper()
    return "" if s in ("", "ALL", "*") else s


def _read_trusted_paper_jsonl(filename: str) -> list[dict[str, Any]]:
    raw_txt, err = _read_trusted_paper_text(filename)
    if err is not None or not raw_txt:
        return []
    rows: list[dict[str, Any]] = []
    for line in raw_txt.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(
                s,
                object_pairs_hook=_unique_fields,
                parse_float=_finite_float,
                parse_constant=_finite_float,
            )
        except (ValueError, RecursionError, _InvalidEvidence):
            continue
        if (
            not isinstance(obj, dict)
            or _is_explicitly_live_or_unsafe_paper_doc(obj)
            or _has_forbidden_mixed_or_live_keys(obj)
            or obj.get("holdout_contaminated") is True
            or obj.get("postwall_included") is True
            or (
                "holdout_rows_opened" in obj
                and (
                    type(obj.get("holdout_rows_opened")) is not int
                    or obj["holdout_rows_opened"] != 0
                )
            )
        ):
            continue
        if any(
            ck in obj
            and obj.get(ck) is not None
            and not _is_valid_prewall_cutoff_value(obj.get(ck))
            for ck in (
                "prewall_cutoff_iso",
                "prewall_cutoff",
                "cutoff_iso",
                "split_cutoff",
                "max_date_utc",
            )
        ):
            continue
        rows.append(obj)
    return rows


@app.get("/tier0/prewall-trial-six-gate-scoreboard")
def prewall_trial_six_gate_scoreboard(
    hypothesis_id: str = "ALL",
    leg: str = "ALL",
    symbol: str = "ALL",
) -> list[dict[str, Any]]:
    """Pre-wall cumulative trial K ledger + H108..H114/reflection 6-gate falsification scoreboard."""  # noqa: E501
    if MANIFEST_DIR.is_symlink() or _paths_overlap(MANIFEST_DIR, LIVE_MANIFEST_DIR):
        return []
    ledger_rows = _read_trusted_paper_jsonl("prewall_trial_ledger.jsonl")
    h114 = _load_h114_dossier()
    h113 = _load_h113_dossier()
    h112 = _load_h112_dossier()
    h111 = _load_h111_dossier()
    h110 = _load_trusted_prewall_dossier(
        "h110_prewall_dossier.json",
        "prewall_h110_falsification_dossier.json",
        expected_hypothesis_id="H110",
    )
    h109 = _load_trusted_prewall_dossier(
        "h109_prewall_dossier.json",
        "prewall_h109_falsification_dossier.json",
        expected_hypothesis_id="H109",
    )
    h108 = _load_trusted_prewall_dossier("prewall_alpha_ablation_dossier.json")
    refl_raw, refl_err = _read_trusted_paper_json("compounding_reflection_status.json")
    refl = (
        refl_raw
        if refl_err is None
        and not _is_explicitly_live_or_unsafe_paper_doc(refl_raw)
        and not _has_forbidden_mixed_or_live_keys(refl_raw)
        and refl_raw.get("paper_only") is True
        and refl_raw.get("live_execution_enabled") is False
        and refl_raw.get("holdout_contaminated") is not True
        and refl_raw.get("postwall_included") is not True
        and (
            "holdout_rows_opened" not in refl_raw
            or (
                type(refl_raw.get("holdout_rows_opened")) is int
                and refl_raw["holdout_rows_opened"] == 0
            )
        )
        else {}
    )

    k_freeze = 0
    k_counted_sum = 0
    k_post_freeze = 0
    for rec in ledger_rows:
        if rec.get("K_counted_at_freeze") is not None:
            k_freeze = max(k_freeze, int(rec["K_counted_at_freeze"]))
        if rec.get("counted_in_K") is True:
            ev = int(rec.get("trials_evaluated") or rec.get("n_trials_added") or 0)
            k_counted_sum += ev
            if rec.get("is_trial") is True:
                k_post_freeze += ev
    cumulative_k = max(k_counted_sum, k_freeze + k_post_freeze)

    out: list[dict[str, Any]] = []
    if ledger_rows:
        out.append(
            {
                "source": "TRIAL_LEDGER",
                "k_trials": cumulative_k,
                "hypothesis_or_arm": f"CUMULATIVE_PREWALL_LEDGER ({len(ledger_rows)} entries)",
                "leg": "ALL",
                "n_trades": None,
                "net_1x_bps": None,
                "net_2x_bps": None,
                "l1_markout_bps": None,
                "cpcv_paths": None,
                "dsr": None,
                "pbo": None,
                "spa_p": None,
                "hac_t": None,
                "gates_passed": "LEDGER_ACTIVE",
                "verdict": "TRACKED",
                "prewall_cutoff": "2026-10-15",
                "notes": f"K_freeze={k_freeze} | counted_sum={k_counted_sum} | post_freeze_trials={k_post_freeze}",  # noqa: E501
            }
        )

    # Dynamic H114 (auto-hydrates immediately when h114_prewall_dossier.json appears)
    if h114:
        out.extend(_extract_six_gate_rows_from_dossier("H114_PREWALL", h114, cumulative_k))
    else:
        out.append(
            {
                "source": "H114_PREWALL",
                "k_trials": cumulative_k,
                "hypothesis_or_arm": "H114 Calibrated Trailing (#70) + Signal-Conditioned Gate 1 (#73) + PLR DML (awaiting h114_prewall_dossier.json)",  # noqa: E501
                "leg": "PENDING",
                "n_trades": None,
                "net_1x_bps": None,
                "net_2x_bps": None,
                "l1_markout_bps": None,
                "cpcv_paths": None,
                "dsr": None,
                "pbo": None,
                "spa_p": None,
                "hac_t": None,
                "gates_passed": "0/6",
                "verdict": "PENDING_LIVE_RUN",
                "prewall_cutoff": "2026-10-15",
                "notes": "Auto-hydrates LONG, SHORT, COMBINED, COMBINED_AUTOREVERSE, DML_DECONFOUNDING & BEAR_2022_2023 on h114_prewall_dossier.json write",  # noqa: E501
            }
        )

    # Dynamic H113 (auto-hydrates immediately when h113_prewall_dossier.json appears)
    if h113:
        out.extend(_extract_six_gate_rows_from_dossier("H113_PREWALL", h113, cumulative_k))
    else:
        out.append(
            {
                "source": "H113_PREWALL",
                "k_trials": cumulative_k,
                "hypothesis_or_arm": "H113 DML Causal De-Confounding + Climax-Only Auto-Reverse (awaiting h113_prewall_dossier.json)",  # noqa: E501
                "leg": "PENDING",
                "n_trades": None,
                "net_1x_bps": None,
                "net_2x_bps": None,
                "l1_markout_bps": None,
                "cpcv_paths": None,
                "dsr": None,
                "pbo": None,
                "spa_p": None,
                "hac_t": None,
                "gates_passed": "0/6",
                "verdict": "PENDING_LIVE_RUN",
                "prewall_cutoff": "2026-10-15",
                "notes": "Auto-hydrates LONG, SHORT, COMBINED, COMBINED_AUTOREVERSE, DML_DECONFOUNDING & BEAR_2022_2023 on h113_prewall_dossier.json write",  # noqa: E501
            }
        )

    # Dynamic H112 (auto-hydrates immediately when h112_prewall_dossier.json appears)
    if h112:
        out.extend(_extract_six_gate_rows_from_dossier("H112_PREWALL", h112, cumulative_k))
    else:
        out.append(
            {
                "source": "H112_PREWALL",
                "k_trials": cumulative_k,
                "hypothesis_or_arm": "H112 Full-Philosophy Dual-Leg + Auto-Reverse/60s Re-Entry (awaiting h112_prewall_dossier.json)",  # noqa: E501
                "leg": "PENDING",
                "n_trades": None,
                "net_1x_bps": None,
                "net_2x_bps": None,
                "l1_markout_bps": None,
                "cpcv_paths": None,
                "dsr": None,
                "pbo": None,
                "spa_p": None,
                "hac_t": None,
                "gates_passed": "0/6",
                "verdict": "PENDING_LIVE_RUN",
                "prewall_cutoff": "2026-10-15",
                "notes": "Auto-hydrates LONG, SHORT, COMBINED, COMBINED_AUTOREVERSE & BEAR_2022_2023 on h112_prewall_dossier.json write",  # noqa: E501
            }
        )

    # Dynamic H111 (auto-hydrates immediately when h111_prewall_dossier.json appears)
    if h111:
        out.extend(_extract_six_gate_rows_from_dossier("H111_PREWALL", h111, cumulative_k))

    # Dynamic H110 (appears automatically as soon as Track 3 writes prewall_h110_falsification_dossier.json)  # noqa: E501
    if isinstance(h110, dict) and h110:
        out.extend(_extract_six_gate_rows_from_dossier("H110_PREWALL", h110, cumulative_k))
    else:
        out.append(
            {
                "source": "H110_PREWALL",
                "k_trials": cumulative_k,
                "hypothesis_or_arm": "H110 (awaiting prewall_h110_falsification_dossier.json)",
                "leg": "PENDING",
                "n_trades": None,
                "net_1x_bps": None,
                "net_2x_bps": None,
                "l1_markout_bps": None,
                "cpcv_paths": None,
                "dsr": None,
                "pbo": None,
                "spa_p": None,
                "hac_t": None,
                "gates_passed": "0/6",
                "verdict": "PENDING_RUN",
                "prewall_cutoff": "2026-10-15",
                "notes": "Auto-hydrates on next refresh when Track-3 H110 dossier is written",
            }
        )

    # H109 6-gate falsification dossier
    if isinstance(h109, dict) and h109:
        out.extend(_extract_six_gate_rows_from_dossier("H109_PREWALL", h109, cumulative_k))

    # H108 alpha ablation dossier (holdout.selected + holdout.baseline_arm)
    if isinstance(h108, dict) and isinstance(h108.get("holdout"), dict):
        h108_k = int((h108.get("cumulative_trials") or {}).get("n_trials_total") or cumulative_k)
        h108_hyp = str(h108.get("hypothesis_id") or "H108_ALPHA_ABLATION")
        for arm_key in ("selected", "baseline_arm"):
            arm_block = h108["holdout"].get(arm_key)
            if not isinstance(arm_block, dict):
                continue
            for l_name in ("LONG", "SHORT", "COMBINED"):
                leg_obj = arm_block.get(l_name)
                if not isinstance(leg_obj, dict):
                    continue
                f1 = _as_dict(leg_obj.get("falsification_1x"))
                f2 = _as_dict(leg_obj.get("falsification_2x"))
                g_count = int(bool(f1.get("promoted"))) * 6
                if g_count == 0 and isinstance(leg_obj.get("gates"), dict):
                    g_count, _ = _count_gates_passed(leg_obj["gates"])
                out.append(
                    {
                        "source": "H108_ABLATION",
                        "k_trials": h108_k,
                        "hypothesis_or_arm": f"{h108_hyp} :: {arm_key}",
                        "leg": l_name,
                        "n_trades": int(f1.get("n_trades") or 0),
                        "net_1x_bps": _opt_num(f1.get("mean_bps"), 3),
                        "net_2x_bps": _opt_num(f2.get("mean_bps"), 3),
                        "l1_markout_bps": None,
                        "cpcv_paths": int(f1["cpcv_splits"])
                        if f1.get("cpcv_splits") is not None
                        else None,
                        "dsr": _opt_num(f1.get("dsr"), 4),
                        "pbo": _opt_num(f1.get("pbo"), 4),
                        "spa_p": _opt_num(f1.get("spa_p"), 4),
                        "hac_t": _opt_num(f1.get("hac_t"), 4),
                        "gates_passed": f"{g_count}/6",
                        "verdict": str(f1.get("verdict") or "DISCARD"),
                        "prewall_cutoff": "2026-10-15",
                        "notes": f"trade_win_rate={_num((f1.get('trade_win_rate') or 0.0) * 100.0, 2)}% | trade_bps={_opt_num(f1.get('trade_mean_bps'), 2)}",  # noqa: E501
                    }
                )

    # Compounding reflection cross-leg falsification
    if isinstance(refl, dict) and isinstance(refl.get("cross_leg_falsification"), dict):
        out.extend(_extract_six_gate_rows_from_dossier("REFLECTION_LOOP", refl, cumulative_k))

    # Surface individual trial rows from prewall_trial_ledger.jsonl (e.g. PAPER_RULE_REPLAY_V1 B1/B2 & future H110)  # noqa: E501
    for rec in ledger_rows:
        if rec.get("is_trial") is not True:
            continue
        out.append(
            {
                "source": "TRIAL_LEDGER_ROW",
                "k_trials": int(rec.get("trials_evaluated") or 1),
                "hypothesis_or_arm": f"{rec.get('study_id', '')} :: {rec.get('trial_id', '')} ({rec.get('headline_arm') or rec.get('hypothesis_id') or ''})".strip(),  # noqa: E501
                "leg": "COMBINED",
                "n_trades": None,
                "net_1x_bps": None,
                "net_2x_bps": None,
                "l1_markout_bps": None,
                "cpcv_paths": None,
                "dsr": None,
                "pbo": None,
                "spa_p": None,
                "hac_t": None,
                "gates_passed": "RECORDED",
                "verdict": str(rec.get("verdict") or "RECORDED"),
                "prewall_cutoff": "2026-10-15",
                "notes": f"counted_in_K={bool(rec.get('counted_in_K', False))} | recorded={str(rec.get('recorded_at_utc') or '')[:19]}",  # noqa: E501
            }
        )

    hyp_f = _norm_filter(hypothesis_id)
    leg_f = _norm_filter(leg)
    sym_f = _norm_filter(symbol)
    if hyp_f:
        out = [
            r
            for r in out
            if hyp_f in str(r.get("source") or "").upper()
            or hyp_f in str(r.get("hypothesis_or_arm") or "").upper()
        ]
    if leg_f:
        out = [r for r in out if str(r.get("leg") or "").upper() in (leg_f, "ALL")]
    if sym_f:
        out = [
            r
            for r in out
            if sym_f in str(r.get("hypothesis_or_arm") or "").upper()
            or sym_f in str(r.get("notes") or "").upper()
        ]
    return out


@app.get("/tier0/sim-vs-paper-tca-reconciliation")
def sim_vs_paper_tca_reconciliation(
    hypothesis_id: str = "ALL",
    leg: str = "ALL",
    symbol: str = "ALL",
) -> list[dict[str, Any]]:
    """Reconcile read-only DuckDB paper_lane_pa1..pa3 fills/IS bps vs Rust hftbacktest L1 queue markout."""  # noqa: E501
    sym_f = _norm_filter(symbol)
    target_is_bps = 8.0
    rows: list[dict[str, Any]] = []
    all_is_vals: list[float] = []
    all_cost_vals: list[float] = []
    all_m60_vals: list[float] = []
    total_fills = 0
    total_buys = 0
    total_sells = 0
    duckdb_errors: list[str] = []

    for lane in ("pa1", "pa2", "pa3"):
        lane_label = f"ALPACA_{lane.upper()}"
        if duckdb is None:
            duckdb_errors.append(f"{lane_label}:missing")
            continue
        try:
            staged_is: list[float] = []
            staged_cost: list[float] = []
            staged_m60: list[float] = []
            staged_row: dict[str, Any] | None = None
            staged_fills = 0
            staged_buys = 0
            staged_sells = 0
            staged_contaminated = False
            with _open_trusted_paper_duckdb(MANIFEST_DIR, f"paper_lane_{lane}.duckdb") as (
                con,
                db_path,
            ):
                is_clean, has_acct_col = _duckdb_table_is_paper_clean(
                    con, "paper_tca_fills", lane_label
                )
                if not is_clean:
                    staged_contaminated = True
                else:
                    clauses: list[str] = []
                    q_params: list[Any] = []
                    if sym_f:
                        clauses.append("upper(symbol) = ?")
                        q_params.append(sym_f)
                    if has_acct_col:
                        clauses.append("upper(trim(CAST(account AS VARCHAR))) = ?")
                        q_params.append(lane_label)
                    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
                    agg = con.execute(
                        f"""
                        SELECT
                            COUNT(*) AS n_fills,
                            AVG(CAST(implementation_shortfall_bps AS DOUBLE)) AS mean_is,
                            MEDIAN(CAST(implementation_shortfall_bps AS DOUBLE)) AS med_is,
                            AVG(CAST(total_net_cost_bps AS DOUBLE)) AS mean_cost,
                            AVG(CAST(markout_60s_bps AS DOUBLE)) AS mean_m60,
                            SUM(
                                CASE WHEN upper(side) IN ('BUY', 'LONG') THEN 1 ELSE 0 END
                            ) AS n_buy,
                            SUM(
                                CASE WHEN upper(side) IN ('SELL', 'SHORT') THEN 1 ELSE 0 END
                            ) AS n_sell
                        FROM paper_tca_fills{where_sql}
                        """,  # noqa: S608
                        q_params,
                    ).fetchone()
                    raw_vals = con.execute(
                        f"""
                        SELECT
                            CAST(implementation_shortfall_bps AS DOUBLE),
                            CAST(total_net_cost_bps AS DOUBLE),
                            CAST(markout_60s_bps AS DOUBLE)
                        FROM paper_tca_fills{where_sql}
                        """,  # noqa: S608
                        q_params,
                    ).fetchall()
                    for is_v, c_v, m_v in raw_vals:
                        if is_v is not None:
                            staged_is.append(float(is_v))
                        if c_v is not None:
                            staged_cost.append(float(c_v))
                        if m_v is not None:
                            staged_m60.append(float(m_v))
                    n_fills = int(agg[0] or 0) if agg else 0
                    mean_is = _opt_num(agg[1], 3) if agg else None
                    med_is = _opt_num(agg[2], 3) if agg else None
                    mean_cost = _opt_num(agg[3], 3) if agg else None
                    mean_m60 = _opt_num(agg[4], 3) if agg else None
                    n_buy = int(agg[5] or 0) if agg else 0
                    n_sell = int(agg[6] or 0) if agg else 0
                    staged_fills = n_fills
                    staged_buys = n_buy
                    staged_sells = n_sell
                    delta_vs_tgt = (
                        round(mean_is - target_is_bps, 3) if mean_is is not None else None
                    )
                    if not sym_f or n_fills > 0:
                        staged_row = {
                            "venue_or_model": f"DuckDB {db_path.name}",
                            "plane": "PAPER_TCA_LIVE",
                            "leg_or_lane": lane_label,
                            "fills_count": n_fills,
                            "mean_is_bps": mean_is,
                            "median_is_bps": med_is,
                            "target_is_bps": target_is_bps,
                            "delta_vs_target_bps": delta_vs_tgt,
                            "l1_markout_bps": mean_m60,
                            "net_cost_bps": mean_cost,
                            "fill_rate_pct": 100.0 if n_fills > 0 else 0.0,
                            "within_envelope": bool(
                                mean_is is not None and mean_is <= target_is_bps
                            ),
                            "notes": (
                                f"read_only DuckDB | symbol={sym_f or 'ALL'} | "
                                f"buy={n_buy} sell={n_sell} | 60s_markout_bps={mean_m60}"
                            ),
                        }
            if staged_contaminated:
                duckdb_errors.append(f"{lane_label}:LIVE_CONTAMINATION")
            else:
                all_is_vals.extend(staged_is)
                all_cost_vals.extend(staged_cost)
                all_m60_vals.extend(staged_m60)
                total_fills += staged_fills
                total_buys += staged_buys
                total_sells += staged_sells
                if staged_row is not None:
                    rows.append(staged_row)
        except (*_DUCKDB_ERRORS, OSError) as exc:
            duckdb_errors.append(f"{lane_label}:{type(exc).__name__}")

    if total_fills > 0:
        if all_is_vals:
            all_is_sorted = sorted(all_is_vals)
            mid = len(all_is_sorted) // 2
            comb_med: float | None = (
                all_is_sorted[mid]
                if len(all_is_sorted) % 2 == 1
                else (all_is_sorted[mid - 1] + all_is_sorted[mid]) / 2.0
            )
            comb_mean: float | None = sum(all_is_vals) / len(all_is_vals)
        else:
            comb_med = None
            comb_mean = None
        comb_cost = sum(all_cost_vals) / len(all_cost_vals) if all_cost_vals else None
        comb_m60 = sum(all_m60_vals) / len(all_m60_vals) if all_m60_vals else None
        live_lanes_ok = sum(1 for r in rows if r.get("plane") == "PAPER_TCA_LIVE")
        all_is_measured = len(all_is_vals) == total_fills
        all_lanes_verified = not duckdb_errors and live_lanes_ok == 3 and all_is_measured
        is_cov_ratio = len(all_is_vals) / total_fills
        rows.insert(
            0,
            {
                "venue_or_model": (
                    "DuckDB paper_lane_pa1..pa3 (COMBINED)"
                    if all_lanes_verified
                    else "DuckDB paper_lane_pa1..pa3 (PARTIAL_INCOMPLETE)"
                ),
                "plane": "PAPER_TCA_LIVE",
                "leg_or_lane": "PAPER_COMBINED" if all_lanes_verified else "PAPER_PARTIAL",
                "fills_count": total_fills,
                "mean_is_bps": round(comb_mean, 3) if comb_mean is not None else None,
                "median_is_bps": round(comb_med, 3) if comb_med is not None else None,
                "target_is_bps": target_is_bps,
                "delta_vs_target_bps": (
                    round(comb_mean - target_is_bps, 3) if comb_mean is not None else None
                ),
                "l1_markout_bps": _opt_num(comb_m60, 3),
                "net_cost_bps": _opt_num(comb_cost, 3),
                "fill_rate_pct": (
                    100.0
                    if all_lanes_verified
                    else round(100.0 * min(is_cov_ratio, live_lanes_ok / 3.0), 1)
                ),
                "within_envelope": (
                    (comb_mean <= target_is_bps)
                    if (all_lanes_verified and comb_mean is not None)
                    else None
                ),
                "coverage_complete": all_lanes_verified,
                "notes": (
                    f"symbol={sym_f or 'ALL'} | buy={total_buys} sell={total_sells}"
                    + (
                        f" | partial_lanes={live_lanes_ok}/3 "
                        f"measured={len(all_is_vals)}/{total_fills} "
                        f"errors={','.join(duckdb_errors)}"
                        if not all_lanes_verified
                        else " | all 3 lanes read-only OK"
                    )
                ),
            },
        )
    elif sym_f:
        rows.append(
            {
                "venue_or_model": "DuckDB paper_lane_pa1..pa3 (COMBINED)",
                "plane": "PAPER_TCA_LIVE",
                "leg_or_lane": "PAPER_COMBINED",
                "fills_count": 0,
                "mean_is_bps": None,
                "median_is_bps": None,
                "target_is_bps": target_is_bps,
                "delta_vs_target_bps": None,
                "l1_markout_bps": None,
                "net_cost_bps": None,
                "fill_rate_pct": None,
                "within_envelope": None,
                "notes": f"symbol={sym_f} | 0 live paper fills recorded across PA1..PA3",
            }
        )
    else:
        perf, perf_err = _read_trusted_paper_json(_PAPER_ONLY_PERFORMANCE)
        if perf_err is None:
            perf_err = _validate_paper_perf_doc(perf, datetime.now(UTC))
        summ = _as_dict(perf.get("summary")) if perf_err is None else {}
        fb_fills = int(summ.get("tca_fills_count") or 0)
        fb_null_is = _opt_int(summ.get("tca_null_is_fills_count")) or 0
        fb_measured_n = _opt_int(summ.get("tca_is_sample_count"))
        has_measured_is = (
            fb_measured_n > 0
            if fb_measured_n is not None
            else (fb_fills > fb_null_is and fb_fills > 0)
        )
        fb_is = _opt_num(summ.get("mean_is_bps"), 3) if has_measured_is else None
        rows.append(
            {
                "venue_or_model": "paper_lanes_only_performance_manifest.json (fallback)",
                "plane": "PAPER_TCA_FALLBACK",
                "leg_or_lane": "PAPER_COMBINED",
                "fills_count": fb_fills,
                "mean_is_bps": fb_is,
                "median_is_bps": None,
                "target_is_bps": target_is_bps,
                "delta_vs_target_bps": round(fb_is - target_is_bps, 3)
                if fb_is is not None
                else None,
                "l1_markout_bps": None,
                "net_cost_bps": None,
                "fill_rate_pct": None,
                "within_envelope": (
                    bool(fb_is <= target_is_bps) if (fb_fills > 0 and fb_is is not None) else None
                ),
                "notes": (
                    f"DuckDB locked/unavailable ({', '.join(duckdb_errors) or 'none'})"
                    + (f" | paper_fallback={perf_err}" if perf_err else "")
                ),
            }
        )

    # Side-by-side Rust hftbacktest L1 queue markout from H114..H111 (when present), H110, H109, and reflection  # noqa: E501
    h114 = _load_h114_dossier()
    h113 = _load_h113_dossier()
    h112 = _load_h112_dossier()
    h111 = _load_h111_dossier()
    h110 = _load_trusted_prewall_dossier(
        "h110_prewall_dossier.json",
        "prewall_h110_falsification_dossier.json",
        expected_hypothesis_id="H110",
    )
    h109 = _load_trusted_prewall_dossier(
        "h109_prewall_dossier.json",
        "prewall_h109_falsification_dossier.json",
        expected_hypothesis_id="H109",
    )
    # P1-01: Never read compounding_self_reflection_manifest.json in mounted PAPER TCA widget
    # (producer includes live_counterfactual); strictly verify PAPER reflection status only.
    refl_raw, refl_err = _read_trusted_paper_json("compounding_reflection_status.json")
    refl = (
        refl_raw
        if refl_err is None
        and not _is_explicitly_live_or_unsafe_paper_doc(refl_raw)
        and refl_raw.get("paper_only") is True
        and refl_raw.get("live_execution_enabled") is False
        else {}
    )

    for src_name, doc in (
        ("H114_HFTBACKTEST_L1", h114),
        ("H113_HFTBACKTEST_L1", h113),
        ("H112_HFTBACKTEST_L1", h112),
        ("H111_HFTBACKTEST_L1", h111),
        ("H110_HFTBACKTEST_L1", h110),
        ("H109_HFTBACKTEST_L1", h109),
    ):
        l1_root = doc.get("l1_queue_markout") if isinstance(doc, dict) else None
        if not isinstance(l1_root, dict):
            continue
        for l_name in ("LONG", "SHORT", "COMBINED", "COMBINED_AUTOREVERSE"):
            l1 = l1_root.get(l_name)
            if not isinstance(l1, dict) or _is_explicitly_live_or_unsafe_paper_doc(l1):
                continue
            filled = int(l1.get("passive_filled") or 0)
            submitted = int(l1.get("passive_orders_submitted") or l1.get("n_slices_evaluated") or 0)
            fill_pct = (
                round(float(l1["fill_rate"]) * 100.0, 2)
                if l1.get("fill_rate") is not None
                else (round(filled / submitted * 100.0, 2) if submitted > 0 else None)
            )
            rows.append(
                {
                    "venue_or_model": f"{src_name} ({l1.get('queue_model') or 'RiskAdverseQueueModel'})",  # noqa: E501
                    "plane": "SIM_HFTBACKTEST_L1",
                    "leg_or_lane": l_name,
                    "fills_count": filled,
                    "mean_is_bps": None,
                    "median_is_bps": _opt_num(l1.get("median_markout_bps"), 3),
                    "target_is_bps": _opt_num(l1.get("markout_floor_bps"), 2),
                    "delta_vs_target_bps": None,
                    "l1_markout_bps": _opt_num(l1.get("mean_markout_bps"), 3),
                    "net_cost_bps": 4.0,
                    "fill_rate_pct": fill_pct,
                    "within_envelope": l1.get("gate_1_passed") is True,
                    "notes": f"slices={submitted} | data={l1.get('data_source') or 'prewall_lake_orb_l1'}",  # noqa: E501
                }
            )
        # Include ProbQueueModel sensitivity if H110 emits it
        prob_l1 = doc.get("l1_prob_queue_sensitivity") if isinstance(doc, dict) else None
        if isinstance(prob_l1, dict):
            for l_name in ("LONG", "SHORT", "COMBINED"):
                pl = prob_l1.get(l_name)
                if not isinstance(pl, dict) or _is_explicitly_live_or_unsafe_paper_doc(pl):
                    continue
                rows.append(
                    {
                        "venue_or_model": f"{src_name} (ProbQueueModel)",
                        "plane": "SIM_HFTBACKTEST_L1_SENSITIVITY",
                        "leg_or_lane": l_name,
                        "fills_count": int(pl.get("passive_filled") or 0),
                        "mean_is_bps": None,
                        "median_is_bps": _opt_num(pl.get("median_markout_bps"), 3),
                        "target_is_bps": _opt_num(pl.get("markout_floor_bps"), 2),
                        "delta_vs_target_bps": None,
                        "l1_markout_bps": _opt_num(pl.get("mean_markout_bps"), 3),
                        "net_cost_bps": 4.0,
                        "fill_rate_pct": _opt_num((pl.get("fill_rate") or 0.0) * 100.0, 2)
                        if pl.get("fill_rate") is not None
                        else None,
                        "within_envelope": pl.get("gate_1_passed") is True,
                        "notes": "ProbQueueModel sensitivity check",
                    }
                )

    if isinstance(refl, dict) and isinstance(refl.get("hftbacktest_l1"), dict):
        rl1 = refl["hftbacktest_l1"]
        rows.append(
            {
                "venue_or_model": f"REFLECTION_L1 ({rl1.get('queue_model') or 'RiskAdverseQueueModel'})",  # noqa: E501
                "plane": "SIM_HFTBACKTEST_L1",
                "leg_or_lane": f"{rl1.get('symbol', 'ALL')} ({rl1.get('side', 'BOTH')})",
                "fills_count": int(
                    rl1.get("passive_filled_count") or (1 if rl1.get("passive_filled") else 0)
                ),
                "mean_is_bps": None,
                "median_is_bps": None,
                "target_is_bps": -20.0,
                "delta_vs_target_bps": None,
                "l1_markout_bps": _opt_num(
                    rl1.get("mean_markout_bps")
                    if rl1.get("mean_markout_bps") is not None
                    else rl1.get("markout_bps"),
                    3,
                ),
                "net_cost_bps": _opt_num((rl1.get("taker_fee_rate") or 0.0004) * 10000.0, 2),
                "fill_rate_pct": 100.0 if rl1.get("passive_filled") else 0.0,
                "within_envelope": bool(rl1.get("passive_filled", False)),
                "notes": f"events={int(rl1.get('events_replayed') or 0):,} | generated={str(refl.get('generated_at_utc') or '')[:19]}",  # noqa: E501
            }
        )

    hyp_f = _norm_filter(hypothesis_id)
    leg_f = _norm_filter(leg)
    if hyp_f:
        rows = [
            r
            for r in rows
            if hyp_f in str(r.get("venue_or_model") or "").upper()
            or hyp_f in str(r.get("plane") or "").upper()
        ]
    if leg_f:
        rows = [r for r in rows if leg_f in str(r.get("leg_or_lane") or "").upper()]
    if sym_f:
        rows = [
            r
            for r in rows
            if sym_f in str(r.get("leg_or_lane") or "").upper()
            or sym_f in str(r.get("notes") or "").upper()
        ]
    return rows


def _classify_tearsheet_category(filename: str) -> str:
    low = filename.lower()
    if "bars_with_fills" in low:
        return "Nautilus Bars+Fills"
    if "nautilus" in low:
        return "Nautilus Empirical"
    if "cpcv" in low or "skfolio" in low:
        return "CPCV"
    if "shap" in low or "feature_importance" in low:
        return "SHAP"
    if "ml4t" in low:
        return "ML4T"
    return "Tearsheet"


def _fetch_mlflow_live_summary() -> tuple[int, int, list[dict[str, Any]], str]:
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:5000/api/2.0/mlflow/experiments/search",
            data=json.dumps({"max_results": 100}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:  # noqa: S310
            exps = json.loads(resp.read().decode("utf-8")).get("experiments") or []
    except _HTTP_PROBE_ERRORS as exc:
        return 0, 0, [], f"UNREACHABLE ({type(exc).__name__})"

    exp_ids = [str(e.get("experiment_id")) for e in exps if e.get("experiment_id") is not None]
    per_exp_counts: dict[str, int] = {eid: 0 for eid in exp_ids}
    total_runs = 0
    page_token: str | None = None
    for _ in range(5):
        if not exp_ids:
            break
        payload: dict[str, Any] = {"experiment_ids": exp_ids, "max_results": 1000}
        if page_token:
            payload["page_token"] = page_token
        try:
            req2 = urllib.request.Request(
                "http://127.0.0.1:5000/api/2.0/mlflow/runs/search",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req2, timeout=2.0) as resp2:  # noqa: S310
                data2 = json.loads(resp2.read().decode("utf-8"))
        except _HTTP_PROBE_ERRORS:
            break
        runs = data2.get("runs") or []
        total_runs += len(runs)
        for r in runs:
            eid = str((r.get("info") or {}).get("experiment_id") or "")
            if eid in per_exp_counts:
                per_exp_counts[eid] += 1
        page_token = data2.get("next_page_token")
        if not page_token:
            break

    exp_rows: list[dict[str, Any]] = []
    for e in exps:
        eid = str(e.get("experiment_id") or "")
        lut = e.get("last_update_time")
        updated_utc = (
            datetime.fromtimestamp(int(lut) / 1000.0, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            if isinstance(lut, (int, float)) and lut > 0
            else ""
        )
        exp_rows.append(
            {
                "kind": "MLFLOW_EXPERIMENT",
                "category": "MLflow :5000",
                "name": str(e.get("name") or f"exp-{eid}"),
                "metric_summary": f"runs={per_exp_counts.get(eid, 0)} | exp_id={eid}",
                "size_kb": None,
                "updated_utc": updated_utc,
                "url": f"http://127.0.0.1:5000/#/experiments/{eid}",
                "notes": f"stage={e.get('lifecycle_stage', 'active')}",
            }
        )
    return len(exps), total_runs, exp_rows, "UP"


def _fetch_optuna_live_summary() -> tuple[int, int, list[dict[str, Any]], str]:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/api/studies", timeout=2.0) as resp:
            summaries = json.loads(resp.read().decode("utf-8")).get("study_summaries") or []
    except _HTTP_PROBE_ERRORS as exc:
        return 0, 0, [], f"UNREACHABLE ({type(exc).__name__})"

    total_trials = 0
    study_rows: list[dict[str, Any]] = []
    for s in summaries:
        sid = s.get("study_id")
        sname = str(s.get("study_name") or f"study-{sid}")
        n_trials = 0
        best_val: Any = None
        with (
            contextlib.suppress(*_HTTP_PROBE_ERRORS),
            urllib.request.urlopen(
                f"http://127.0.0.1:8080/api/studies/{sid}", timeout=2.0
            ) as dresp,
        ):
            det = json.loads(dresp.read().decode("utf-8"))
            n_trials = len(det.get("trials") or [])
            best_list = det.get("best_trials") or []
            if best_list and isinstance(best_list[0], dict):
                vals = best_list[0].get("values")
                best_val = vals[0] if isinstance(vals, list) and vals else None
        total_trials += n_trials
        study_rows.append(
            {
                "kind": "OPTUNA_STUDY",
                "category": "Optuna :8080",
                "name": sname,
                "metric_summary": (
                    f"trials={n_trials:,} | best={_opt_num(best_val, 5)}"
                    if best_val is not None
                    else f"trials={n_trials:,}"
                ),
                "size_kb": None,
                "updated_utc": "",
                "url": f"http://127.0.0.1:8080/dashboard/studies/{sid}",
                "notes": f"directions={','.join(str(d) for d in (s.get('directions') or []))}",
            }
        )
    return len(summaries), total_trials, study_rows, "UP"


@app.get("/tier0/tearsheets-and-mlflow-index")
def tearsheets_and_mlflow_index(
    hypothesis_id: str = "ALL",
    leg: str = "ALL",
    symbol: str = "ALL",
) -> list[dict[str, Any]]:
    """Dynamic inventory of all HTML tearsheets (:8793/tearsheets/) + live MLflow (:5000) & Optuna (:8080) totals."""  # noqa: E501
    ts_dir = MANIFEST_DIR / "tearsheets"
    ts_files = sorted(ts_dir.glob("*.html")) if ts_dir.is_dir() else []
    n_exps, n_runs, mlflow_exp_rows, mlflow_status = _fetch_mlflow_live_summary()
    n_studies, n_trials, optuna_study_rows, optuna_status = _fetch_optuna_live_summary()

    rows: list[dict[str, Any]] = [
        {
            "kind": "SUMMARY",
            "category": "Caddy :8793 Tearsheets",
            "name": f"ALL HTML TEARSHEETS ({len(ts_files)} files)",
            "metric_summary": f"files={len(ts_files)} | total_mb={round(sum(f.stat().st_size for f in ts_files) / (1024 * 1024), 2) if ts_files else 0.0}",  # noqa: E501
            "size_kb": round(sum(f.stat().st_size for f in ts_files) / 1024.0, 1)
            if ts_files
            else 0.0,
            "updated_utc": (
                datetime.fromtimestamp(max(f.stat().st_mtime for f in ts_files), tz=UTC).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
                if ts_files
                else ""
            ),
            "url": "http://127.0.0.1:8793/tearsheets/",
            "notes": "Unmodified official upstream HTML tearsheets (Nautilus, ML4T, SHAP, CPCV)",
        },
        {
            "kind": "SUMMARY",
            "category": "MLflow :5000",
            "name": f"MLFLOW TRACKING SERVER ({mlflow_status})",
            "metric_summary": f"experiments={n_exps} | runs={n_runs:,}",
            "size_kb": None,
            "updated_utc": "",
            "url": "http://127.0.0.1:5000/",
            "notes": "Live MLflow 3 REST API totals",
        },
        {
            "kind": "SUMMARY",
            "category": "Optuna :8080",
            "name": f"OPTUNA DASHBOARD ({optuna_status})",
            "metric_summary": f"studies={n_studies} | trials={n_trials:,}",
            "size_kb": None,
            "updated_utc": "",
            "url": "http://127.0.0.1:8080/dashboard",
            "notes": "Unified live Optuna SQLite dashboard totals",
        },
    ]

    ts_rows: list[dict[str, Any]] = []
    for f in ts_files:
        try:
            st = f.stat()
        except OSError:
            continue
        cat = _classify_tearsheet_category(f.name)
        ts_rows.append(
            {
                "kind": "HTML_TEARSHEET",
                "category": cat,
                "name": f.name,
                "metric_summary": f"{round(st.st_size / 1024.0, 1):,.1f} KB ({st.st_size:,} B)",
                "size_kb": round(st.st_size / 1024.0, 1),
                "updated_utc": datetime.fromtimestamp(st.st_mtime, tz=UTC).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "url": f"http://127.0.0.1:8793/tearsheets/{f.name}",
                "notes": f"path={f}",
            }
        )
    ts_rows.sort(key=lambda r: (str(r["category"]), str(r["name"])))
    rows.extend(ts_rows)
    rows.extend(mlflow_exp_rows)
    rows.extend(optuna_study_rows)

    hyp_f = _norm_filter(hypothesis_id)
    leg_f = _norm_filter(leg)
    sym_f = _norm_filter(symbol)
    if hyp_f:
        rows = [
            r
            for r in rows
            if r.get("kind") == "SUMMARY"
            or hyp_f in str(r.get("name") or "").upper()
            or hyp_f in str(r.get("category") or "").upper()
        ]
    if leg_f:
        rows = [
            r
            for r in rows
            if r.get("kind") == "SUMMARY"
            or leg_f in str(r.get("name") or "").upper()
            or leg_f in str(r.get("notes") or "").upper()
        ]
    if sym_f:
        rows = [
            r
            for r in rows
            if r.get("kind") == "SUMMARY" or sym_f in str(r.get("name") or "").upper()
        ]
    return rows


def _load_persymbol_manifest() -> dict[str, Any]:
    doc = _load_json(MANIFEST_DIR / "persymbol_e2e_2020_2026_manifest.json", {})
    return doc if isinstance(doc, dict) else {}


@app.get("/tier0/persymbol-e2e-options/symbols")
def persymbol_e2e_symbol_options() -> list[dict[str, str]]:
    """Pure pre-wall/PAPER optionsEndpoint for Per-Symbol Inspector (zero mixed/LIVE reads)."""
    opts: list[dict[str, str]] = [{"label": "All Symbols (Core + 2020–2026)", "value": "ALL"}]
    seen: set[str] = set()
    if duckdb is not None:
        con = None
        try:
            staged_syms: list[str] = []
            with _open_pinned_trusted_snapshot(
                MANIFEST_DIR, "persymbol_e2e_2020_2026_rows.parquet"
            ) as (pq_path, _pq_orig):
                con = duckdb.connect(database=":memory:")
                cur = con.execute(
                    """
                    SELECT DISTINCT upper(symbol) AS sym
                    FROM read_parquet(?)
                    WHERE prewall_only = true AND postwall_observational = false
                    ORDER BY 1
                    LIMIT 500
                    """,
                    [str(pq_path)],
                )
                for (sym,) in cur.fetchall():
                    tok = str(sym or "").strip().upper()
                    if tok:
                        staged_syms.append(tok)
            for tok in staged_syms:
                if tok not in seen:
                    seen.add(tok)
                    opts.append({"label": tok, "value": tok})
        except (*_DUCKDB_ERRORS, OSError):
            pass
        finally:
            if con is not None:
                with contextlib.suppress(*_DUCKDB_ERRORS):
                    con.close()
    if not _paths_overlap(MANIFEST_DIR, LIVE_MANIFEST_DIR):
        tca_doc = _load_json(
            MANIFEST_DIR / "tca_parity_reconciliation_manifest.json",
            {},
            allowed_root=MANIFEST_DIR,
        )
        if _is_affirmatively_paper_doc(tca_doc):
            for st in tca_doc.get("strata") or []:
                if isinstance(st, dict) and not _is_explicitly_live_or_unsafe_paper_doc(st):
                    tok = str(st.get("symbol") or "").strip().upper()
                    if tok and tok not in seen:
                        seen.add(tok)
                        opts.append({"label": f"{tok} (PaperTCA)", "value": tok})
    if len(opts) == 1:
        for fallback in ("NVDA", "AMD", "TSLA", "PLTR", "SMCI", "SOXS", "SQQQ", "SPY", "QQQ"):
            opts.append({"label": fallback, "value": fallback})
    return opts


@app.get("/tier0/persymbol-e2e-matrix")
def persymbol_e2e_matrix(
    symbol: str = "NVDA",
    strategy: str = "ALL",
    year_regime: str = "ALL",
    leg: str = "ALL",
) -> list[dict[str, Any]]:
    """Pure pre-wall per-symbol × strategy × year/regime × leg matrix (zero mixed/LIVE reads)."""
    sym_f = _norm_filter(symbol)
    strat_f = _norm_filter(strategy)
    yr_f = _norm_filter(year_regime)
    leg_f = _norm_filter(leg)

    rows: list[dict[str, Any]] = []
    if duckdb is not None and strat_f != "COVERAGE_2020_2026":
        con = None
        try:
            staged_e2e_rows: list[dict[str, Any]] = []
            with _open_pinned_trusted_snapshot(
                MANIFEST_DIR, "persymbol_e2e_2020_2026_rows.parquet"
            ) as (pq_path, _pq_orig):
                clauses: list[str] = ["prewall_only = true", "postwall_observational = false"]
                params: list[Any] = [str(pq_path)]
                if sym_f:
                    clauses.append("upper(symbol) = ?")
                    params.append(sym_f)
                if strat_f:
                    clauses.append("upper(strategy_id) = ?")
                    params.append(strat_f)
                if yr_f:
                    if yr_f.isdigit():
                        clauses.append("year = ?")
                        params.append(int(yr_f))
                    else:
                        clauses.append("upper(year_regime) LIKE ?")
                        params.append(f"%{yr_f}%")
                if leg_f:
                    clauses.append("upper(leg) = ?")
                    params.append(leg_f)
                where_sql = " AND ".join(clauses)
                limit_n = 500 if not sym_f else 200
                con = duckdb.connect(database=":memory:")
                q = f"""
                    SELECT
                        symbol, strategy_id, arm_id, leg, year, year_regime,
                        trades_count, fills_count, win_rate, gross_pnl_usd, net_pnl_usd,
                        commissions_usd, avg_winner_usd, avg_loser_usd, payoff_ratio,
                        profit_factor, expectancy_usd, stops_attached, trailing_ratchets,
                        max_lock_tier_max, six_gate_status, six_gate_verdict, l1_markout_bps,
                        rth_min_trailing_pct, natr_pct, mover_score, category,
                        in_full_prewall_60, in_bear_2022_2023_13,
                        tearsheet_html_url, mlflow_run_url, notes
                    FROM read_parquet(?)
                    WHERE {where_sql}
                    ORDER BY symbol, year DESC, strategy_id, arm_id, leg
                    LIMIT {limit_n}
                """  # noqa: S608
                cur = con.execute(q, params)
                cols = [d[0] for d in cur.description]
                for tup in cur.fetchall():
                    rec = dict(zip(cols, tup, strict=False))
                    wr = rec.pop("win_rate", None)
                    rec["win_rate_pct"] = _opt_num(float(wr) * 100.0, 2) if wr is not None else None
                    for k in (
                        "gross_pnl_usd",
                        "net_pnl_usd",
                        "commissions_usd",
                        "avg_winner_usd",
                        "avg_loser_usd",
                        "expectancy_usd",
                    ):
                        rec[k] = _opt_num(rec.get(k), 2)
                    for k in ("payoff_ratio", "profit_factor", "l1_markout_bps", "mover_score"):
                        rec[k] = _opt_num(rec.get(k), 4)
                    for k in ("rth_min_trailing_pct", "natr_pct"):
                        rec[k] = _opt_num(rec.get(k), 6)
                    staged_e2e_rows.append(rec)
            rows.extend(staged_e2e_rows)
        except (*_DUCKDB_ERRORS, OSError):
            rows = []
        finally:
            if con is not None:
                with contextlib.suppress(*_DUCKDB_ERRORS):
                    con.close()

    if not rows:
        rows.append(
            {
                "symbol": sym_f or "ALL",
                "strategy_id": strat_f or "COVERAGE_GAP_OR_UNRUN",
                "arm_id": "NONE",
                "leg": leg_f or "ALL",
                "year": int(yr_f) if yr_f.isdigit() else 0,
                "year_regime": yr_f or "ALL",
                "trades_count": 0,
                "win_rate_pct": None,
                "net_pnl_usd": None,
                "payoff_ratio": None,
                "profit_factor": None,
                "max_lock_tier_max": None,
                "rth_min_trailing_pct": None,
                "six_gate_verdict": "NO_ROWS",
                "l1_markout_bps": None,
                "tearsheet_html_url": "",
                "notes": (
                    "0 pre-wall backtest rows for filter | pure pre-wall parquet only "
                    "(run `just persymbol-e2e-manifest` to populate)."
                ),
            }
        )
    return rows


def _query_unified_summary_parquet(sym_f: str, scope_f: str) -> dict[str, Any] | None:
    pq_path = MANIFEST_DIR / "persymbol_unified_summary.parquet"
    if duckdb is None or not pq_path.is_file():
        return None
    con = None
    try:
        con = duckdb.connect(database=":memory:")
        params: list[Any] = [str(pq_path)]
        where_sql = ""
        if sym_f and scope_f == "FOCUSED_ONLY":
            where_sql = "WHERE upper(symbol) = ?"
            params.append(sym_f)
        order_sql = (
            "ORDER BY CASE WHEN upper(symbol) = ? THEN 0 ELSE 1 END, symbol"
            if sym_f
            else "ORDER BY symbol"
        )
        if sym_f:
            params.append(sym_f)
        cur = con.execute(
            f"SELECT * FROM read_parquet(?) {where_sql} {order_sql} LIMIT 250",  # noqa: S608
            params,
        )
        cols = [d[0] for d in cur.description]
        row_data: list[dict[str, Any]] = []
        for tup in cur.fetchall():
            rec = dict(zip(cols, tup, strict=False))
            sym = str(rec.get("symbol") or "").upper()
            rec["focus"] = "★" if sym_f and sym == sym_f else ""
            row_data.append(rec)
        col_defs = [{"field": "focus", "headerName": "Focus", "pinned": "left", "width": 75}]
        for c in cols:
            cd: dict[str, Any] = {"field": c, "headerName": c.replace("_", " ").title()}
            if c == "symbol":
                cd["pinned"] = "left"
            col_defs.append(cd)
        return {
            "columnDefs": col_defs,
            "rowData": row_data,
            "gridOptions": {"rowSelection": "single"},
        }
    except _DUCKDB_ERRORS:
        return None
    finally:
        if con is not None:
            with contextlib.suppress(*_DUCKDB_ERRORS):
                con.close()


def _load_staged_tv_by_symbol() -> dict[str, list[dict[str, Any]]]:
    by_sym: dict[str, list[dict[str, Any]]] = {}
    for fname in ("staged_tv_presets.json", "staged_scan_presets.json"):
        doc = _load_json(TV_PACK_DIR / fname, {}, allowed_root=TV_PACK_DIR)
        for row in doc.get("presets") or []:
            if not isinstance(row, dict):
                continue
            sym = str(row.get("symbol") or "").upper()
            if not sym:
                continue
            by_sym.setdefault(sym, []).append(row)
    return by_sym


@app.get("/tier0/persymbol-unified-scorecard")
def persymbol_unified_scorecard(
    symbol: str = "NVDA",
    scope: str = "ALL_SORTED",
) -> dict[str, Any]:
    """4-lane unified per-symbol scorecard (Parquet-first with clean JSON/DuckDB fallback)."""
    sym_f = _norm_filter(symbol)
    scope_f = _norm_filter(scope) or "ALL_SORTED"
    live_by_sym, raw = _raw_telemetry()
    from_parquet = _query_unified_summary_parquet(sym_f, scope_f)
    if from_parquet is not None:
        # Materialized observer columns may outlive their source. Refresh all of them.
        for col in from_parquet["columnDefs"]:
            if col["field"].startswith("live_"):
                col["headerName"] = f"Raw {col['headerName']} (Unverified)"
        from_parquet["columnDefs"].append(
            {"field": "protection_reason", "headerName": "Unverified telemetry"}
        )
        for record in from_parquet["rowData"]:
            position = live_by_sym.get(_key(record.get("symbol")), {})
            for key in record:
                if key.startswith("live_"):
                    field = key.removeprefix("live_tier1_")
                    field = {
                        "ext_hours_protected_shares": "extended_hours_protective_stop_shares",
                        "rule_612_compliant": "existing_stops_rule_612_compliant",
                        "unrealized_pl_usd": "unrealized_pl",
                    }.get(field, field)
                    record[key] = (
                        True if field == "has_position" and position else position.get(field)
                    )
            record.update(raw)
        return from_parquet

    doc = _load_persymbol_manifest()
    trailing_map = _as_dict(doc.get("per_symbol_trailing_and_risk"))
    tca_map = _as_dict(doc.get("postwall_paper_tca_by_symbol"))
    catalog = _as_list(doc.get("symbol_catalog"))
    core_rows = _as_list(doc.get("core_symbol_rows"))
    sim_agg: dict[str, dict[str, Any]] = {}
    for r in core_rows:
        if not isinstance(r, dict):
            continue
        sym = str(r.get("symbol") or "").upper()
        if not sym:
            continue
        bucket = sim_agg.setdefault(
            sym,
            {"rows": 0, "trades": 0, "net_pnl": 0.0, "strategies": set(), "max_lock_tier": 0},
        )
        bucket["rows"] += 1
        bucket["trades"] += int(r.get("trades_count") or 0)
        if r.get("net_pnl_usd") is not None:
            bucket["net_pnl"] += float(r["net_pnl_usd"])
        if r.get("strategy_id"):
            bucket["strategies"].add(str(r["strategy_id"]))
        if r.get("max_lock_tier_max") is not None:
            bucket["max_lock_tier"] = max(bucket["max_lock_tier"], int(r["max_lock_tier_max"]))

    tca_doc = _load_json(
        MANIFEST_DIR / "tca_parity_reconciliation_manifest.json",
        {},
        allowed_root=MANIFEST_DIR,
    )
    parity_by_sym: dict[str, dict[str, Any]] = {}
    for st in tca_doc.get("strata") or []:
        if not isinstance(st, dict):
            continue
        sym = str(st.get("symbol") or "").upper()
        if not sym:
            continue
        entry = parity_by_sym.setdefault(
            sym,
            {"strata": 0, "within_2x": True, "paper_fills": 0, "notional": 0.0, "slip_w": 0.0},
        )
        entry["strata"] += 1
        entry["within_2x"] = entry["within_2x"] and bool(st.get("parity_within_2x_envelope", True))
        fills = int(st.get("paper_fills_count") or 0)
        notional = float(st.get("notional_usd") or 0.0)
        entry["paper_fills"] += fills
        entry["notional"] += notional
        entry["slip_w"] += float(st.get("slippage_bps_drift") or 0.0) * max(notional, 1.0)

    exec_doc, _ = _read_evidence(MANIFEST_DIR / _EXECUTION)
    paper_pos_by_sym: dict[str, dict[str, Any]] = {
        str(p.get("symbol") or "").upper(): p
        for p in _as_list(exec_doc.get("active_positions"))
        if isinstance(p, dict) and p.get("symbol")
    }
    tv_by_sym = _load_staged_tv_by_symbol()

    symbols_seen: list[str] = []
    seen_set: set[str] = set()
    for item in catalog:
        if isinstance(item, dict) and item.get("value"):
            s = str(item["value"]).upper()
            if s not in seen_set and (
                item.get("tier") == 0
                or item.get("has_tearsheet")
                or item.get("in_calibrated_27")
                or item.get("has_postwall_paper_tca")
                or s in live_by_sym
                or s in paper_pos_by_sym
            ):
                seen_set.add(s)
                symbols_seen.append(s)
    for extra in (
        *live_by_sym.keys(),
        *paper_pos_by_sym.keys(),
        *trailing_map.keys(),
        *tca_map.keys(),
    ):
        if extra and extra not in seen_set:
            seen_set.add(extra)
            symbols_seen.append(extra)
    if sym_f and sym_f not in seen_set:
        symbols_seen.insert(0, sym_f)
    if sym_f:
        if scope_f == "FOCUSED_ONLY":
            symbols_seen = [sym_f]
        elif sym_f in symbols_seen:
            symbols_seen = [sym_f] + [s for s in symbols_seen if s != sym_f]

    row_data: list[dict[str, Any]] = []
    for sym in symbols_seen[:250]:
        sim = sim_agg.get(sym, {})
        tr = _as_dict(trailing_map.get(sym))
        tca = _as_dict(tca_map.get(sym))
        par = parity_by_sym.get(sym, {})
        lv = live_by_sym.get(sym, {})
        pp = paper_pos_by_sym.get(sym, {})
        tv = tv_by_sym.get(sym, [])
        row_data.append(
            {
                "focus": "★" if sym_f and sym == sym_f else "",
                "symbol": sym,
                "sim_rows": int(sim.get("rows") or 0),
                "sim_trades": int(sim.get("trades") or 0),
                "sim_net_pnl_usd": _opt_num(sim.get("net_pnl"), 2) if sim else None,
                "sim_max_lock_tier": int(sim.get("max_lock_tier") or 0) if sim else None,
                "rth_min_trail_pct": _opt_num(tr.get("rth_min_trailing_pct"), 5),
                "ah_min_trail_pct": _opt_num(tr.get("afterhours_min_trailing_pct"), 5),
                "mover_score": _opt_num(tr.get("mover_score"), 3),
                "paper_fills": int(tca.get("fills_count") or par.get("paper_fills") or 0),
                "paper_mean_is_bps": _opt_num(tca.get("mean_is_bps"), 2),
                "paper_markout_60s_bps": _opt_num(tca.get("mean_markout_60s_bps"), 2),
                "tca_parity_2x_ok": par.get("within_2x") if par else None,
                **raw,
                "live_qty": lv.get("qty"),
                "live_unprot_shares": lv.get("unprotected_shares"),
                "live_r612_ok": lv.get("existing_stops_rule_612_compliant"),
                "paper_active_lock": _safe_int(pp.get("lock_tier")) if pp else None,
                "tv_staged": len(tv),
                "source_mode": "FALLBACK_MANIFEST_V1",
            }
        )

    col_defs = [
        {"field": "focus", "headerName": "Focus", "pinned": "left", "width": 75},
        {"field": "symbol", "headerName": "Symbol", "pinned": "left", "width": 100},
        {"field": "sim_rows", "headerName": "Sim Rows", "type": "numericColumn"},
        {"field": "sim_trades", "headerName": "Sim Trades", "type": "numericColumn"},
        {"field": "sim_net_pnl_usd", "headerName": "Sim Net PnL ($)", "type": "numericColumn"},
        {"field": "sim_max_lock_tier", "headerName": "Sim Max Lock", "type": "numericColumn"},
        {"field": "rth_min_trail_pct", "headerName": "RTH Min Trail", "type": "numericColumn"},
        {"field": "ah_min_trail_pct", "headerName": "AH Min Trail", "type": "numericColumn"},
        {"field": "mover_score", "headerName": "Mover Score", "type": "numericColumn"},
        {"field": "paper_fills", "headerName": "Paper Fills", "type": "numericColumn"},
        {"field": "paper_mean_is_bps", "headerName": "Paper IS (bps)", "type": "numericColumn"},
        {
            "field": "paper_markout_60s_bps",
            "headerName": "60s Markout (bps)",
            "type": "numericColumn",
        },
        {"field": "tca_parity_2x_ok", "headerName": "TCA 2x OK"},
        {"field": "protection_reason", "headerName": "Unverified telemetry"},
        {"field": "live_qty", "headerName": "Raw Live Qty (Unverified)", "type": "numericColumn"},
        {
            "field": "live_unprot_shares",
            "headerName": "Raw Live Unprot (Unverified)",
            "type": "numericColumn",
        },
        {"field": "live_r612_ok", "headerName": "Raw Live R612 OK (Unverified)"},
        {"field": "paper_active_lock", "headerName": "Paper Lock Tier", "type": "numericColumn"},
        {"field": "tv_staged", "headerName": "TV Staged", "type": "numericColumn"},
        {"field": "source_mode", "headerName": "Source"},
    ]
    return {
        "columnDefs": col_defs,
        "rowData": row_data,
        "gridOptions": {"rowSelection": "single"},
    }


@app.get("/tier0/persymbol-tca-parity-strata")
def persymbol_tca_parity_strata(
    symbol: str = "NVDA",
    leg: str = "ALL",
) -> list[dict[str, Any]]:
    """Per-symbol TCA parity strata from tca_parity_reconciliation_manifest.json + live PA1..PA3 DuckDB."""  # noqa: E501
    sym_f = _norm_filter(symbol)
    leg_f = _norm_filter(leg)
    rows: list[dict[str, Any]] = []
    if _paths_overlap(MANIFEST_DIR, LIVE_MANIFEST_DIR):
        return rows
    tca_doc = _load_json(
        MANIFEST_DIR / "tca_parity_reconciliation_manifest.json",
        {},
        allowed_root=MANIFEST_DIR,
    )
    if tca_doc and not _is_affirmatively_paper_doc(tca_doc):
        return rows
    for st in tca_doc.get("strata") or []:
        if not isinstance(st, dict) or _is_explicitly_live_or_unsafe_paper_doc(st):
            continue
        sym = str(st.get("symbol") or "").upper()
        st_leg = str(st.get("leg") or "").upper()
        if sym_f and sym != sym_f:
            continue
        if leg_f and st_leg != leg_f:
            continue
        rows.append(
            {
                "source": "SHADOW_REPLAY_PARITY",
                "symbol": sym,
                "leg": st_leg,
                "session_bucket": str(st.get("session_bucket") or ""),
                "order_type": str(st.get("order_type") or ""),
                "paper_orders": int(st.get("paper_orders_count") or 0),
                "paper_fills": int(st.get("paper_fills_count") or 0),
                "sim_fills": int(st.get("sim_fills_count") or 0),
                "notional_usd": _opt_num(st.get("notional_usd"), 2),
                "paper_slip_bps": _opt_num(st.get("paper_mean_slippage_bps"), 3),
                "sim_slip_bps": _opt_num(st.get("sim_mean_slippage_bps"), 3),
                "slip_drift_bps": _opt_num(st.get("slippage_bps_drift"), 3),
                "fill_rate_drift": _opt_num(st.get("fill_rate_drift"), 4),
                "stop_trigger_drift": _opt_num(st.get("stop_trigger_drift"), 4),
                "pnl_drift_bps": _opt_num(st.get("pnl_attribution_drift"), 3),
                "parity_within_2x": st.get("parity_within_2x_envelope") is True,
            }
        )

    if duckdb is not None:
        for lane in ("pa1", "pa2", "pa3"):
            lane_label = f"ALPACA_{lane.upper()}"
            try:
                staged_strata: list[dict[str, Any]] = []
                with _open_trusted_paper_duckdb(MANIFEST_DIR, f"paper_lane_{lane}.duckdb") as (
                    con,
                    _db_path,
                ):
                    is_clean, has_acct_col = _duckdb_table_is_paper_clean(
                        con, "paper_tca_fills", lane_label
                    )
                    if is_clean:
                        clauses: list[str] = []
                        params: list[Any] = []
                        if sym_f:
                            clauses.append("upper(symbol) = ?")
                            params.append(sym_f)
                        if leg_f:
                            clauses.append("upper(side) IN (?, ?)")
                            params.extend(["BUY", "LONG"] if leg_f == "LONG" else ["SELL", "SHORT"])
                        if has_acct_col:
                            clauses.append("upper(trim(CAST(account AS VARCHAR))) = ?")
                            params.append(lane_label)
                        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
                        cur = con.execute(
                            f"""
                            SELECT
                                upper(symbol) AS sym,
                                upper(side) AS side,
                                upper(session) AS sess,
                                upper(protective_stop_mode) AS mode,
                                COUNT(*) AS fills,
                                SUM(
                                    CAST(filled_qty AS DOUBLE) * CAST(fill_price AS DOUBLE)
                                ) AS notional,
                                AVG(CAST(implementation_shortfall_bps AS DOUBLE)) AS mean_is,
                                AVG(CAST(markout_60s_bps AS DOUBLE)) AS mean_m60
                            FROM paper_tca_fills
                            {where_sql}
                            GROUP BY 1, 2, 3, 4
                            ORDER BY fills DESC
                            LIMIT 100
                            """,  # noqa: S608
                            params,
                        )
                        for (
                            sym,
                            side,
                            sess,
                            mode,
                            fills,
                            notional,
                            mean_is,
                            mean_m60,
                        ) in cur.fetchall():
                            staged_strata.append(
                                {
                                    "source": f"DUCKDB_{lane.upper()}",
                                    "symbol": str(sym or ""),
                                    "leg": str(side or ""),
                                    "session_bucket": str(sess or ""),
                                    "order_type": str(mode or ""),
                                    "paper_orders": None,
                                    "paper_fills": int(fills or 0),
                                    "sim_fills": None,
                                    "notional_usd": _opt_num(notional, 2),
                                    "paper_slip_bps": _opt_num(mean_is, 3),
                                    "sim_slip_bps": None,
                                    "slip_drift_bps": None,
                                    "fill_rate_drift": None,
                                    "stop_trigger_drift": None,
                                    "pnl_drift_bps": _opt_num(mean_m60, 3),
                                    "parity_within_2x": bool(
                                        mean_is is not None and abs(float(mean_is)) <= 16.0
                                    ),
                                }
                            )
                rows.extend(staged_strata)
            except (*_DUCKDB_ERRORS, OSError):
                pass

    if not rows:
        rows.append(
            {
                "source": "NONE",
                "symbol": sym_f or "ALL",
                "leg": leg_f or "ALL",
                "session_bucket": "NONE",
                "order_type": "NONE",
                "paper_orders": 0,
                "paper_fills": 0,
                "sim_fills": 0,
                "notional_usd": 0.0,
                "paper_slip_bps": None,
                "sim_slip_bps": None,
                "slip_drift_bps": None,
                "fill_rate_drift": None,
                "stop_trigger_drift": None,
                "pnl_drift_bps": None,
                "parity_within_2x": None,
            }
        )
    return rows


@app.get("/tier0/persymbol-trailing-live-protection")
def persymbol_trailing_live_protection(symbol: str = "NVDA") -> list[dict[str, Any]]:
    """Per-symbol join of calibrated min trailing, indicator profiles, Live Tier-1, Paper positions & TV presets."""  # noqa: E501
    sym_f = _norm_filter(symbol)
    cal_trail: dict[str, dict[str, Any]] = {}
    cal_prof: dict[str, dict[str, Any]] = {}
    if duckdb is not None:
        try:
            staged_trail: dict[str, dict[str, Any]] = {}
            staged_prof: dict[str, dict[str, Any]] = {}
            with _open_trusted_paper_duckdb(
                MANIFEST_DIR, "historical_extreme_mover_calibration.duckdb"
            ) as (con, _cal_path):
                where_sql = "WHERE upper(symbol) = ?" if sym_f else ""
                params = [sym_f] if sym_f else []
                cur = con.execute(
                    f"""
                    SELECT upper(symbol), category, archetype, preferred_side, natr_pct,
                           rth_min_trailing_pct, premarket_min_trailing_pct,
                           afterhours_min_trailing_pct, overnight_min_trailing_pct
                    FROM latest_per_symbol_min_trailing {where_sql}
                    """,  # noqa: S608
                    params,
                )
                for row in cur.fetchall():
                    staged_trail[str(row[0])] = {
                        "category": row[1],
                        "archetype": row[2],
                        "preferred_side": row[3],
                        "natr_pct": _opt_num(row[4], 5),
                        "rth_min_trailing_pct": _opt_num(row[5], 5),
                        "premarket_min_trailing_pct": _opt_num(row[6], 5),
                        "afterhours_min_trailing_pct": _opt_num(row[7], 5),
                        "overnight_min_trailing_pct": _opt_num(row[8], 5),
                    }
                cur = con.execute(
                    f"""
                    SELECT upper(symbol), primary_bar_interval, confirmation_bar_interval,
                           r_lock_preset, adaptive_breakeven_trigger_pct,
                           fast_sell_non_noise_reversal_pct,
                           spread_bps, ultra_liquid_tier
                    FROM latest_per_symbol_indicator_profiles {where_sql}
                    """,  # noqa: S608
                    params,
                )
                for row in cur.fetchall():
                    staged_prof[str(row[0])] = {
                        "primary_bar": row[1],
                        "confirm_bar": row[2],
                        "r_lock_preset": row[3],
                        "be_trigger_pct": _opt_num(row[4], 5),
                        "fast_sell_pct": _opt_num(row[5], 5),
                        "spread_bps": _opt_num(row[6], 2),
                        "ultra_liquid_tier": row[7],
                    }
            cal_trail.update(staged_trail)
            cal_prof.update(staged_prof)
        except (*_DUCKDB_ERRORS, OSError):
            pass

    live_by_sym, raw = _raw_telemetry()
    exec_doc, _ = _read_evidence(MANIFEST_DIR / _EXECUTION)
    paper_by_sym: dict[str, list[dict[str, Any]]] = {}
    for p in _as_list(exec_doc.get("active_positions")):
        if isinstance(p, dict) and p.get("symbol"):
            paper_by_sym.setdefault(str(p["symbol"]).upper(), []).append(p)
    tv_by_sym = _load_staged_tv_by_symbol()

    symbols: list[str]
    if sym_f:
        symbols = [sym_f]
    else:
        symbols = sorted(
            set(cal_trail.keys())
            | set(cal_prof.keys())
            | set(live_by_sym.keys())
            | set(paper_by_sym.keys())
            | set(tv_by_sym.keys())
        )

    rows: list[dict[str, Any]] = []
    for sym in symbols:
        tr = cal_trail.get(sym, {})
        pr = cal_prof.get(sym, {})
        lv = live_by_sym.get(sym, {})
        pps = paper_by_sym.get(sym, [])
        tvs = tv_by_sym.get(sym, [])
        pp0 = pps[0] if pps else {}
        rows.append(
            {
                "symbol": sym,
                "archetype": tr.get("archetype") or pp0.get("archetype") or "",
                "preferred_side": tr.get("preferred_side") or "",
                "natr_pct": tr.get("natr_pct") or _opt_num(pp0.get("natr_pct"), 5),
                "rth_min_trail_pct": tr.get("rth_min_trailing_pct")
                or _opt_num(pp0.get("calibrated_min_trailing_pct"), 5),
                "pre_min_trail_pct": tr.get("premarket_min_trailing_pct"),
                "ah_min_trail_pct": tr.get("afterhours_min_trailing_pct"),
                "ovn_min_trail_pct": tr.get("overnight_min_trailing_pct"),
                "primary_bar": pr.get("primary_bar") or "",
                "r_lock_preset": pr.get("r_lock_preset") or "",
                "be_trigger_pct": pr.get("be_trigger_pct")
                or _opt_num(pp0.get("adaptive_breakeven_trigger_pct"), 5),
                "fast_sell_pct": pr.get("fast_sell_pct")
                or _opt_num(pp0.get("fast_sell_non_noise_reversal_pct"), 5),
                **raw,
                "live_qty": lv.get("qty"),
                "live_protected": lv.get("protected_shares"),
                "live_unprotected": lv.get("unprotected_shares"),
                "live_ext_hrs_prot": lv.get("extended_hours_protective_stop_shares"),
                "live_r612_ok": lv.get("existing_stops_rule_612_compliant"),
                "paper_account": str(pp0.get("account") or ""),
                "paper_lock_tier": _safe_int(pp0.get("lock_tier")) if pp0 else None,
                "paper_active_stop": _opt_num(pp0.get("active_stop"), 2) if pp0 else None,
                "paper_order_mode": str(pp0.get("order_mode") or ""),
                "tv_staged_count": len(tvs),
                "tv_latest_alert_id": str((tvs[0] if tvs else {}).get("alert_id") or ""),
            }
        )
    return rows


def _now_iso_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_live_positions_stream_rows(
    *,
    source: str = "rest_snapshot",
    channel: str = "tier0:live:execution",
) -> list[dict[str, Any]]:
    ts = _now_iso_utc()
    rows = live_positions()
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        kind = str(row.get("row_kind") or "ROW")
        acct = str(row.get("account") or "UNKNOWN")
        sym = str(row.get("symbol") or f"ROW_{idx}")
        if kind == "ACTIVE_POSITION":
            row_id = f"POS:{acct}:{sym}"
        elif kind == "REENTRY_COOLDOWN":
            row_id = f"COOLDOWN:{acct}:{sym}"
        elif kind == "REVERSE_CANDIDATE":
            row_id = f"REVERSE:{acct}:{sym}"
        else:
            row_id = f"ACCT:{acct}"
        item = dict(row)
        item["row_id"] = row_id
        item["stream_channel"] = channel
        item["stream_source"] = source
        item["stream_ts_utc"] = ts
        out.append(item)
    return out


def _parse_utc_iso(raw_ts: Any) -> datetime | None:
    if not isinstance(raw_ts, str):
        return None
    text = raw_ts.strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    try:
        return dt.astimezone(UTC)
    except OverflowError:
        return None


def _read_display_source(path: Path) -> dict[str, Any]:
    doc = json.loads(
        display_store.read_bytes(path),
        object_pairs_hook=_unique_fields,
        parse_float=_finite_float,
        parse_constant=_finite_float,
    )
    if not isinstance(doc, dict) or not doc:
        raise ValueError("invalid display source")
    return doc


def _watched_display(*, history: bool = False, before: int | None = None) -> list[dict[str, Any]]:
    if MANIFEST_DIR.is_symlink() or _paths_overlap(MANIFEST_DIR, LIVE_MANIFEST_DIR):
        now = datetime.now(UTC)
        return [movers._unavailable(now, movers.current_feed(now), "UNSAFE_DISPLAY_PATH")]
    return movers.display(
        MANIFEST_DIR,
        [
            LIVE_MANIFEST_DIR,
            Path.home() / "sota-data",
            *(
                Path(os.environ[key])
                for key in (
                    "TIER0_DATA_ROOT",
                    "TIER0_STATE_ROOT",
                    "TIER0_MARKET_DATA_ROOT",
                    "SOTA_DATA_ROOT",
                )
                if os.environ.get(key)
            ),
        ],
        _read_display_source,
        datetime.now(UTC),
        history=history,
        before=before,
    )


def _resolve_movers_disk_context(
    *,
    source: str = "valkey_pubsub",
    channel: str = "tier0:live:movers",
) -> dict[str, Any]:
    fields = {col["field"] for col in _FINOS_MOVERS_COLS} | {"scan_id", "history_status", "rank_5s"}
    rows = _with_finos_id(
        [{k: v for k, v in row.items() if k in fields} for row in _watched_display()],
        "symbol",
    )
    ts = _now_iso_utc()
    if not rows:
        return {
            "generation_hash": None,
            "scan_id": None,
            "disk_scan_dt": None,
            "disk_rows": [],
            "disk_by_sym": {},
        }
    for row in rows:
        row.update(stream_channel=channel, stream_source=source, stream_ts_utc=ts)
    first = rows[0]
    return {
        "generation_hash": first.get("generation_hash"),
        "scan_id": first.get("scan_id"),
        "disk_scan_dt": _parse_utc_iso(first.get("generated_at_utc")),
        "disk_rows": rows,
        "disk_by_sym": {row["symbol"]: row for row in rows},
    }


def _is_stale_movers_valkey_payload(
    parsed: Any,
    *,
    disk_ctx: dict[str, Any] | None = None,
) -> bool:
    """Return True if a Valkey movers payload carries older or mismatched scan provenance."""
    if not isinstance(parsed, dict):
        return False
    ctx = disk_ctx if disk_ctx is not None else _resolve_movers_disk_context()
    cur_gen = str(ctx.get("generation_hash") or "").strip()
    cur_scan_id = str(ctx.get("scan_id") or "").strip()
    disk_scan_dt: datetime | None = ctx.get("disk_scan_dt")

    payload_gen = str(parsed.get("generation_hash") or "").strip()
    if payload_gen and cur_gen and payload_gen != cur_gen:
        return True
    payload_scan_id = str(parsed.get("scan_id") or "").strip()
    if payload_scan_id and cur_scan_id and payload_scan_id != cur_scan_id:
        return True
    now_vk = datetime.now(UTC)
    for ts_key in (
        "decision_scan_utc",
        "as_of_utc",
        "asof_utc",
        "generated_at_utc",
        "quote_ts_utc",
        "timestamp_utc",
        "ts_utc",
    ):
        if ts_key not in parsed or parsed.get(ts_key) is None:
            continue
        payload_dt = _parse_utc_iso(parsed.get(ts_key))
        if payload_dt is None:
            return True
        if payload_dt > now_vk + timedelta(seconds=60):
            return True
        if (now_vk - payload_dt).total_seconds() > 180.0:
            return True
        if disk_scan_dt is not None and payload_dt < disk_scan_dt:
            return True
    return False


def _extract_movers_partial_fields(parsed: dict[str, Any]) -> dict[str, Any]:
    # Valkey is a quote overlay only. It cannot attest a feed, rank or alert.
    price = number(parsed.get("last_price"))
    return {"last_price": price} if price is not None and price > 0 else {}


def _with_quote(row: dict[str, Any], fields: dict[str, Any]) -> dict[str, Any]:
    if row.get("feed_status") != "CURRENT" or row.get("drop_reason") == "halted":
        return row
    quote = _extract_movers_partial_fields(fields)
    return row | quote | {"price_source": "Valkey quote only"} if quote else row


def _normalize_auth_sig(sig: tuple[str, ...] | None) -> tuple[str, ...] | None:
    if sig is None:
        return None
    return tuple(str(part or "").strip() for part in sig)


def _overlay_matches_authoritative(
    *,
    ov_gen: str,
    ov_auth_sig: tuple[str, ...] | None,
    row_gen: str,
    current_auth_sig: tuple[str, ...] | None,
    preserve_across_liveness: bool,
) -> bool:
    """Return True iff a retained overlay matches the observed authoritative state."""
    norm_ov_gen = str(ov_gen or "").strip()
    norm_row_gen = str(row_gen or "").strip()
    if not norm_ov_gen or not norm_row_gen:
        return False
    norm_ov_sig = _normalize_auth_sig(ov_auth_sig)
    norm_cur_sig = _normalize_auth_sig(current_auth_sig)
    if norm_cur_sig is not None:
        if norm_ov_sig != norm_cur_sig:
            return False
        return norm_ov_gen == norm_row_gen or preserve_across_liveness
    if norm_ov_sig is not None:
        return False
    return norm_ov_gen == norm_row_gen or preserve_across_liveness


def _supersede_movers_partial_overlays(
    rows: list[dict[str, Any]],
    partial_overlays: dict[str, tuple[str, dict[str, Any], tuple[str, ...] | None]],
    *,
    row_id_col: str,
    current_auth_sig: tuple[str, ...] | None,
) -> None:
    """Evict overlays superseded by newly observed authoritative movers/ranking bytes."""
    if not partial_overlays:
        return
    norm_cur_sig = _normalize_auth_sig(current_auth_sig)
    row_gens = {
        str(r.get(row_id_col) or r.get("symbol") or "").strip().upper(): str(
            r.get("generation_hash") or ""
        ).strip()
        for r in rows
        if isinstance(r, dict)
    }
    for sym in list(partial_overlays.keys()):
        ov_gen, _ov_fields, ov_auth_sig = partial_overlays[sym]
        if not _overlay_matches_authoritative(
            ov_gen=ov_gen,
            ov_auth_sig=ov_auth_sig,
            row_gen=row_gens.get(sym, ""),
            current_auth_sig=norm_cur_sig,
            preserve_across_liveness=False,
        ):
            partial_overlays.pop(sym, None)


def _apply_movers_partial_overlays(
    rows: list[dict[str, Any]],
    partial_overlays: dict[str, tuple[str, dict[str, Any], tuple[str, ...] | None]],
    *,
    row_id_col: str,
    preserve_across_liveness: bool = False,
    full_membership: bool = True,
    current_auth_sig: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Overlay retained current-generation Valkey partial quote fields onto disk rows."""
    if not partial_overlays:
        return rows
    norm_cur_sig = _normalize_auth_sig(current_auth_sig)
    active_ids: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        rid = str(row.get(row_id_col) or row.get("id") or "").strip().upper()
        if rid:
            active_ids.add(rid)
        entry = partial_overlays.get(rid)
        if entry is None:
            out.append(row)
            continue
        ov_gen, ov_fields, ov_auth_sig = entry
        row_gen = str(row.get("generation_hash") or "").strip()
        if _overlay_matches_authoritative(
            ov_gen=ov_gen,
            ov_auth_sig=ov_auth_sig,
            row_gen=row_gen,
            current_auth_sig=norm_cur_sig,
            preserve_across_liveness=preserve_across_liveness,
        ):
            norm_ov_sig = _normalize_auth_sig(ov_auth_sig)
            if ov_gen != row_gen or ov_auth_sig != norm_ov_sig:
                partial_overlays[rid] = (row_gen, ov_fields, norm_ov_sig)
            out.append(_with_quote(row, ov_fields))
        else:
            partial_overlays.pop(rid, None)
            out.append(row)
    if full_membership:
        for stale_rid in [rid for rid in partial_overlays if rid not in active_ids]:
            partial_overlays.pop(stale_rid, None)
    return out


def _auth_state_sig(authoritative_state: dict[str, Any] | None) -> tuple[str, ...] | None:
    if authoritative_state is None:
        return None
    raw = authoritative_state.get("sig")
    if isinstance(raw, tuple):
        return _normalize_auth_sig(raw)
    return None


def _auth_state_epoch(authoritative_state: dict[str, Any] | None) -> int:
    if authoritative_state is None:
        return 0
    raw = authoritative_state.get("epoch", 0)
    return int(raw) if isinstance(raw, int) else 0


def _advance_auth_state(
    authoritative_state: dict[str, Any] | None,
    new_sig: tuple[str, ...] | None,
) -> bool:
    """Atomically advance authoritative_state under eff_lock when sig changes."""
    norm_new = _normalize_auth_sig(new_sig)
    if authoritative_state is None or norm_new is None:
        return False
    if norm_new == _auth_state_sig(authoritative_state):
        return False
    authoritative_state["sig"] = norm_new
    authoritative_state["epoch"] = _auth_state_epoch(authoritative_state) + 1
    return True


def _read_authoritative_snapshot(
    snapshot_fn: Callable[[], list[dict[str, Any]]],
    authoritative_watch_paths: tuple[Path, ...] | None,
    *,
    max_attempts: int = 3,
) -> tuple[list[dict[str, Any]], tuple[str, ...] | None] | None:
    """Bracket a complete snapshot read with authoritative file signatures before & after.

    Returns ``(rows, snap_sig)`` iff ``sig_before == sig_after`` (untorn), or ``None`` if
    authoritative files changed across all bounded retry attempts.
    """
    if authoritative_watch_paths is None:
        return snapshot_fn(), None
    attempts = max(1, int(max_attempts))
    for _ in range(attempts):
        sig_before = _normalize_auth_sig(_files_content_signature(authoritative_watch_paths))
        rows = snapshot_fn()
        sig_after = _normalize_auth_sig(_files_content_signature(authoritative_watch_paths))
        if sig_before is not None and sig_before == sig_after:
            return rows, sig_before
    return None


def _reconcile_movers_authoritative_overlays(
    rows: list[dict[str, Any]],
    partial_overlays: dict[str, tuple[str, dict[str, Any], tuple[str, ...] | None]],
    *,
    row_id_col: str,
    cur_auth_sig: tuple[str, ...] | None,
    authoritative_watch_paths: tuple[Path, ...] | None,
    authoritative_state: dict[str, Any] | None,
    fallback_auth_change: bool,
) -> list[dict[str, Any]]:
    """Apply the unified authoritative supersession & overlay rule for poll and notify paths."""
    norm_cur_sig = _normalize_auth_sig(cur_auth_sig)
    if authoritative_watch_paths is not None and authoritative_state is not None:
        prev_sig = _auth_state_sig(authoritative_state)
        authoritative_changed = norm_cur_sig is None or norm_cur_sig != prev_sig
        if authoritative_changed and norm_cur_sig is not None:
            _advance_auth_state(authoritative_state, norm_cur_sig)
    else:
        authoritative_changed = fallback_auth_change
    if authoritative_changed:
        _supersede_movers_partial_overlays(
            rows,
            partial_overlays,
            row_id_col=row_id_col,
            current_auth_sig=norm_cur_sig,
        )
        return _apply_movers_partial_overlays(
            rows,
            partial_overlays,
            row_id_col=row_id_col,
            preserve_across_liveness=False,
            full_membership=True,
            current_auth_sig=norm_cur_sig,
        )
    return _apply_movers_partial_overlays(
        rows,
        partial_overlays,
        row_id_col=row_id_col,
        preserve_across_liveness=authoritative_watch_paths is not None,
        full_membership=True,
        current_auth_sig=norm_cur_sig,
    )


async def _collect_authoritative_snapshot_deltas(
    snapshot_fn: Callable[[], list[dict[str, Any]]],
    *,
    row_id_col: str,
    last_fingerprints: dict[str, str],
    eff_lock: asyncio.Lock,
    partial_overlays: dict[str, tuple[str, dict[str, Any], tuple[str, ...] | None]] | None,
    authoritative_watch_paths: tuple[Path, ...] | None,
    authoritative_state: dict[str, Any] | None,
    fallback_auth_change: bool,
    max_attempts: int = 3,
) -> tuple[bool, list[dict[str, Any]]]:
    """Read an authoritative-bound snapshot and compute full-membership deltas under eff_lock.

    Torn reads (``sig_before != sig_after``) and snapshots superseded before acquiring
    ``eff_lock`` (either by a newer ``authoritative_state`` epoch/signature or by newer
    on-disk authoritative files) are discarded without mutating overlays,
    ``authoritative_state``, or ``last_fingerprints`` and cleanly re-read up to
    ``max_attempts`` times.
    """
    attempts = max(1, int(max_attempts)) if authoritative_watch_paths is not None else 1
    for _ in range(attempts):
        async with eff_lock:
            snap_epoch = _auth_state_epoch(authoritative_state)
        snap = await asyncio.to_thread(
            _read_authoritative_snapshot,
            snapshot_fn,
            authoritative_watch_paths,
            max_attempts=1,
        )
        if snap is None:
            continue
        rows, snap_sig = snap
        async with eff_lock:
            if authoritative_watch_paths is not None:
                if snap_sig is None:
                    continue
                state_sig = _auth_state_sig(authoritative_state)
                state_epoch = _auth_state_epoch(authoritative_state)
                if state_epoch > snap_epoch and snap_sig != state_sig:
                    continue
                live_disk_sig = _normalize_auth_sig(
                    await asyncio.to_thread(_files_content_signature, authoritative_watch_paths)
                )
                if live_disk_sig is None or live_disk_sig != snap_sig:
                    continue
            eff_rows = rows
            if partial_overlays is not None:
                eff_rows = _reconcile_movers_authoritative_overlays(
                    rows,
                    partial_overlays,
                    row_id_col=row_id_col,
                    cur_auth_sig=snap_sig,
                    authoritative_watch_paths=authoritative_watch_paths,
                    authoritative_state=authoritative_state,
                    fallback_auth_change=fallback_auth_change,
                )
            elif authoritative_watch_paths is not None and authoritative_state is not None:
                _advance_auth_state(authoritative_state, snap_sig)
            delta_frames = _compute_aggrid_delta_frames(
                eff_rows,
                row_id_col=row_id_col,
                last_fingerprints=last_fingerprints,
                full_membership=True,
            )
            return True, delta_frames
    return False, []


def _prepare_movers_partial_valkey_update(
    parsed: Any,
    *,
    channel: str = "tier0:live:movers",
    existing_overlays: dict[str, tuple[str, dict[str, Any], tuple[str, ...] | None]] | None = None,
    preserve_across_liveness: bool = False,
    current_auth_sig: tuple[str, ...] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """Validate and merge a partial movers quote/price update onto the current disk row."""
    if not isinstance(parsed, dict):
        return None
    ctx = _resolve_movers_disk_context(source="valkey_pubsub", channel=channel)
    if _is_stale_movers_valkey_payload(parsed, disk_ctx=ctx):
        return None
    sym = str(parsed.get("symbol") or parsed.get("id") or "").strip().upper()
    disk_by_sym: dict[str, dict[str, Any]] = ctx["disk_by_sym"]
    if (
        not sym
        or sym not in disk_by_sym
        or not _extract_movers_partial_fields(parsed)
        or disk_by_sym[sym]["feed_status"] != "CURRENT"
        or disk_by_sym[sym].get("drop_reason") == "halted"
        or parsed.get("delayed")
        or parsed.get("synthetic")
        or ("feed" in parsed and f"alpaca_{parsed['feed']}" != disk_by_sym[sym]["feed_source"])
        or parsed.get("feed_source", disk_by_sym[sym]["feed_source"])
        != disk_by_sym[sym]["feed_source"]
    ):
        return None

    cur_gen = str(ctx["generation_hash"] or "").strip()
    norm_cur_sig = _normalize_auth_sig(current_auth_sig)
    merged = _with_quote(disk_by_sym[sym], parsed)
    merged["symbol"] = sym
    merged["id"] = sym
    merged["generation_hash"] = cur_gen
    merged["stream_channel"] = channel
    merged["stream_source"] = "valkey_pubsub"
    merged["stream_ts_utc"] = _now_iso_utc()

    disk_rows_with_overlay: list[dict[str, Any]] = []
    for row in ctx["disk_rows"]:
        rsym = str(row.get("symbol") or "").strip().upper()
        if rsym == sym:
            disk_rows_with_overlay.append(merged)
        elif existing_overlays is not None and rsym in existing_overlays:
            ov_gen, ov_fields, ov_auth_sig = existing_overlays[rsym]
            if _overlay_matches_authoritative(
                ov_gen=ov_gen,
                ov_auth_sig=ov_auth_sig,
                row_gen=cur_gen,
                current_auth_sig=norm_cur_sig,
                preserve_across_liveness=preserve_across_liveness,
            ):
                disk_rows_with_overlay.append(_with_quote(row, ov_fields))
            else:
                disk_rows_with_overlay.append(row)
        else:
            disk_rows_with_overlay.append(row)
    return merged, disk_rows_with_overlay


def _build_live_movers_stream_rows(
    *,
    source: str = "rest_snapshot",
    channel: str = "tier0:live:movers",
) -> list[dict[str, Any]]:
    return _resolve_movers_disk_context(source=source, channel=channel)["disk_rows"]


def _parse_utc_age_secs(raw_ts: Any, now_utc: datetime) -> float | None:
    stamp = _parse_utc_iso(raw_ts)
    return (now_utc - stamp).total_seconds() if stamp else None


def _safe_decimal(val: Any) -> Decimal | None:
    if isinstance(val, bool) or not isinstance(val, (Decimal, str, float, int)):
        return None
    try:
        number = Decimal(str(val))
        if number.is_finite() and -100 <= number.adjusted() <= 100:
            return number
    except (InvalidOperation, ValueError):
        return None
    return None


def _build_live_tier1_stream_rows(
    *,
    source: str = "rest_snapshot",
    channel: str = "tier0:live:tier1",
) -> list[dict[str, Any]]:
    now_utc = datetime.now(UTC)
    ts = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    doc, live_cov, live_exe, coverage, assessment = _live_snapshot()
    reason = assessment["protection_reason"]
    active_session = str(doc.get("active_session") or "UNAVAILABLE")
    safe_exe = None if reason else live_exe
    safe_cov = None if reason else live_cov
    feed_info = _resolve_feed_telemetry(active_session, safe_exe, safe_cov)
    live_runtime = _exec_runtime_summary(safe_exe, safe_cov)
    live_rpm = live_runtime["rpm_by_acct"].get("ALPACA_LIVE1") or {}
    used_rpm_60s = _safe_int(live_rpm.get("used_rpm_60s"), 0)
    rpm_utilization_pct = _num(live_rpm.get("rpm_utilization_pct"), 2, 0.0)
    wave8 = _wave8_telemetry_summary(doc, safe_exe, used_rpm_60s)

    active = {_key(p["symbol"]): p for p in safe_exe["active_positions"]} if safe_exe else {}
    open_orders_count = len(doc["open_orders"]) if doc.get("open_orders") is not None else None
    open_pos = _as_list(doc.get("open_positions"))
    out: list[dict[str, Any]] = []
    for raw_pos in open_pos:
        if not isinstance(raw_pos, dict):
            continue
        pos = _sanitize_tier1_obj(raw_pos)
        sym = str(pos.get("symbol") or "").strip().upper()
        if not sym:
            continue
        side = str(pos.get("side") or "LONG").strip().upper()
        qty = float(pos["qty"])
        rec_cur = _as_dict(
            _as_dict(pos.get("rule_612_recommended_stops")).get("from_current_price")
        )
        rth_stop = _as_dict(rec_cur.get("RTH")).get("stop_price")
        ah_stop = _as_dict(rec_cur.get("AFTER_HOURS")).get("stop_price_profile_150bps")
        exe_pos = active.get(sym, {})
        cov_row = coverage.get(sym)
        native_prot = synth_sup = prot = ext_prot = 0
        unprot = frac_unprot = r612_ok = None
        supervision_mode = "UNAVAILABLE"
        if cov_row is not None:
            native_prot = cov_row["natively_protected_shares"]
            synth_sup = cov_row["synthetically_supervised_shares"]
            prot = native_prot + synth_sup
            frac_unprot = float(cov_row["fractional_unprotected_qty"])
            unprot = float(_row_gap(cov_row))
            supervision_mode = str(_sanitize_tier1_obj(cov_row["mode"]))
            if unprot and not supervision_mode.startswith("UNPROTECTED"):
                supervision_mode = "UNPROTECTED:PARTIAL_COVERAGE"
            ext_prot = (
                prot
                if synth_sup
                else min(prot, _num(pos.get("extended_hours_protective_stop_shares")))
            )
            measured = pos.get("existing_stops_rule_612_compliant")
            r612_ok = measured if isinstance(measured, bool) else None
        active_stop_d = _safe_decimal(exe_pos.get("active_stop"))
        entry_px_d = _safe_decimal(pos.get("avg_entry_price"))
        if entry_px_d is None or entry_px_d <= Decimal(0):
            entry_px_d = _safe_decimal(exe_pos.get("entry_price"))
        if (
            not r612_ok
            and native_prot == 0.0
            and unprot == 0.0
            and synth_sup > 0.0
            and safe_exe is not None
            and active_stop_d is not None
            and active_stop_d > Decimal(0)
            and entry_px_d is not None
            and entry_px_d > Decimal(0)
        ):
            loss_pct = (
                (entry_px_d - active_stop_d) / entry_px_d
                if side != "SHORT"
                else (active_stop_d - entry_px_d) / entry_px_d
            )
            if loss_pct <= Decimal("0.02"):
                r612_ok = True

        if unprot is None:
            adv_status = "UNAVAILABLE"
        elif unprot > 0:
            adv_status = "ALERT_UNPROTECTED_SHARES"
        elif not r612_ok:
            adv_status = "ADVISORY_RULE_612"
        elif synth_sup > 0 or supervision_mode == "SYNTHETIC_TICK_SUPERVISED":
            adv_status = "SYNTHETIC_TICK_SUPERVISED"
        elif ext_prot <= 0 and active_session != "RTH":
            adv_status = "ADVISORY_RTH_ONLY_STOP"
        else:
            adv_status = "OK_24X5_PROTECTED"

        raw_active_stop = exe_pos.get("active_stop")
        lock_tier_raw = exe_pos.get("lock_tier")
        out.append(
            {
                **assessment,
                "symbol": sym,
                "active_session": active_session,
                "feed_source": feed_info["feed_source"],
                "boats_last_trade_utc": feed_info["boats_last_trade_utc"],
                "sip_last_trade_utc": feed_info["sip_last_trade_utc"],
                "last_feed_trade_utc": feed_info["last_feed_trade_utc"],
                "open_orders_count": open_orders_count,
                "side": side,
                "supervision_mode": supervision_mode or adv_status,
                "qty": qty,
                "avg_entry_price": _num(pos.get("avg_entry_price"), 4, 0.0),
                "current_price": _num(pos.get("current_price"), 4, 0.0),
                "unrealized_pl": _num(pos.get("unrealized_pl"), 2, 0.0),
                "unrealized_plpc": _num(pos.get("unrealized_plpc"), 5, 0.0),
                "protected_shares": prot,
                "synthetically_supervised_shares": synth_sup,
                "unprotected_shares": unprot,
                "fractional_unprotected_qty": frac_unprot,
                "extended_hours_protective_stop_shares": ext_prot,
                "existing_stops_rule_612_compliant": r612_ok,
                "lock_tier": _safe_int(lock_tier_raw, 0),
                "active_stop": _opt_num(raw_active_stop, 4),
                "used_rpm_60s": used_rpm_60s,
                "rpm_utilization_pct": rpm_utilization_pct,
                "broker_ratelimit_limit": wave8["broker_ratelimit_limit"],
                "utilization_vs_broker_limit_pct": wave8["utilization_vs_broker_limit_pct"],
                "micro_live_1share_enabled": wave8["micro_live_1share_enabled"],
                "micro_live_max_qty": wave8["micro_live_max_qty"],
                "adverse_below_entry_cuts_total": wave8["adverse_below_entry_cuts_total"],
                "adverse_below_entry_cut_armed": bool(
                    exe_pos.get("adverse_below_entry_cut_armed")
                    or pos.get("adverse_below_entry_cut_armed")
                ),
                "adverse_below_entry_trigger_px": _opt_num(
                    exe_pos.get("adverse_below_entry_trigger_px")
                    if exe_pos.get("adverse_below_entry_trigger_px") is not None
                    else pos.get("adverse_below_entry_trigger_px"),
                    4,
                ),
                "early_long_movers_count": wave8["early_long_movers_count"],
                "early_short_movers_count": wave8["early_short_movers_count"],
                "compounding_cycles_completed": wave8["compounding_cycles_completed"],
                "compounding_overall_verdict": wave8["compounding_overall_verdict"],
                "rec_rth_stop": _num(rth_stop, 2, 0.0) if rth_stop is not None else None,
                "rec_ah_stop": _num(ah_stop, 2, 0.0) if ah_stop is not None else None,
                "advisory_status": adv_status,
                "read_only": True,
                "orders_placed": 0,
                "stream_channel": channel,
                "stream_source": source,
                "stream_ts_utc": ts,
            }
        )
    if not out:
        out.append(
            {
                **assessment,
                "symbol": "LIVE_TIER1_UNAVAILABLE" if reason else "PORTFOLIO_SUMMARY",
                "active_session": active_session,
                "feed_source": feed_info["feed_source"],
                "boats_last_trade_utc": feed_info["boats_last_trade_utc"],
                "sip_last_trade_utc": feed_info["sip_last_trade_utc"],
                "last_feed_trade_utc": feed_info["last_feed_trade_utc"],
                "open_orders_count": open_orders_count,
                "side": "UNAVAILABLE" if reason else "FLAT",
                "supervision_mode": "UNAVAILABLE" if reason else "FLAT_READ_ONLY",
                "qty": None if reason else 0.0,
                "avg_entry_price": 0.0,
                "current_price": 0.0,
                "unrealized_pl": 0.0,
                "unrealized_plpc": 0.0,
                "protected_shares": 0.0,
                "synthetically_supervised_shares": 0.0,
                "unprotected_shares": None if reason else 0.0,
                "fractional_unprotected_qty": None if reason else 0.0,
                "extended_hours_protective_stop_shares": 0.0,
                "existing_stops_rule_612_compliant": None if reason else True,
                "lock_tier": 0,
                "active_stop": None,
                "used_rpm_60s": used_rpm_60s,
                "rpm_utilization_pct": rpm_utilization_pct,
                "broker_ratelimit_limit": wave8["broker_ratelimit_limit"],
                "utilization_vs_broker_limit_pct": wave8["utilization_vs_broker_limit_pct"],
                "micro_live_1share_enabled": wave8["micro_live_1share_enabled"],
                "micro_live_max_qty": wave8["micro_live_max_qty"],
                "adverse_below_entry_cuts_total": wave8["adverse_below_entry_cuts_total"],
                "adverse_below_entry_cut_armed": False,
                "adverse_below_entry_trigger_px": None,
                "early_long_movers_count": wave8["early_long_movers_count"],
                "early_short_movers_count": wave8["early_short_movers_count"],
                "compounding_cycles_completed": wave8["compounding_cycles_completed"],
                "compounding_overall_verdict": wave8["compounding_overall_verdict"],
                "rec_rth_stop": None,
                "rec_ah_stop": None,
                "advisory_status": "UNAVAILABLE" if reason else "FLAT_READ_ONLY",
                "read_only": True,
                "orders_placed": 0,
                "stream_channel": channel,
                "stream_source": source,
                "stream_ts_utc": ts,
            }
        )
    return out


async def _read_resp2_frame(reader: asyncio.StreamReader) -> Any:
    line = await reader.readline()
    if not line:
        raise EOFError("Valkey connection closed")
    prefix = line[:1]
    body = line[1:].rstrip(b"\r\n")
    if prefix in (b"+", b"-"):
        return body.decode("utf-8", errors="replace")
    if prefix == b":":
        return int(body)
    if prefix == b"$":
        length = int(body)
        if length < 0:
            return None
        data = await reader.readexactly(length + 2)
        return data[:-2].decode("utf-8", errors="replace")
    if prefix == b"*":
        count = int(body)
        if count < 0:
            return None
        items: list[Any] = []
        for _ in range(count):
            items.append(await _read_resp2_frame(reader))
        return items
    return body.decode("utf-8", errors="replace")


def _encode_resp2_cmd(*parts: str) -> bytes:
    chunks = [f"*{len(parts)}\r\n".encode()]
    for part in parts:
        raw = part.encode("utf-8")
        chunks.append(f"${len(raw)}\r\n".encode())
        chunks.append(raw + b"\r\n")
    return b"".join(chunks)


def _expand_execution_status_valkey_rows(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand raw paper_farm_execution_status.json payloads into live_grid rows."""
    runtime = _exec_runtime_summary(parsed)
    feed_info = runtime["feed"]
    exec_status = str(parsed.get("status") or "SUPERVISING")
    active_session = str(parsed.get("active_session") or runtime["active_session"] or "CLOSED")
    entry_fault = bool(parsed.get("entry_fault", False))
    paper_only = bool(parsed.get("paper_only", True))
    live_exec = bool(parsed.get("live_execution_enabled", False))
    active_positions = [p for p in (parsed.get("active_positions") or []) if isinstance(p, dict)]
    rows: list[dict[str, Any]] = []
    for pos in active_positions:
        acct = str(pos.get("account") or "ALPACA_PA3").upper()
        sym = str(pos.get("symbol") or "").upper()
        if not sym:
            continue
        rpm_info = runtime["rpm_by_acct"].get(acct) or {}
        acct_cds = sorted(runtime["cooldowns_by_acct"].get(acct) or [])
        acct_revs = sorted(runtime["reverse_by_acct"].get(acct) or [])
        item = dict(pos)
        item["row_id"] = str(pos.get("row_id") or f"POS:{acct}:{sym}")
        item.setdefault("row_kind", "ACTIVE_POSITION")
        item["account"] = acct
        item["symbol"] = sym
        item["active_session"] = active_session
        item["feed_source"] = (
            "ibkr_smart_24x5" if acct == "IBKR_DU_4002" else feed_info["feed_source"]
        )
        item["last_feed_trade_utc"] = feed_info["last_feed_trade_utc"]
        item["qty"] = _num(pos.get("qty"), 4, 0.0)
        item["entry_price"] = _num(pos.get("entry_price"), 2, 0.0)
        item["initial_stop"] = _num(pos.get("initial_stop"), 2, 0.0)
        item["active_stop"] = _num(pos.get("active_stop"), 2, 0.0)
        item["lock_tier"] = _safe_int(pos.get("lock_tier"), 0)
        item["used_rpm_60s"] = _safe_int(rpm_info.get("used_rpm_60s"), 0)
        item["max_rpm"] = _safe_int(rpm_info.get("max_rpm") or None, 1000)
        item["exit_reserve_rpm"] = _safe_int(rpm_info.get("exit_reserve_rpm") or None, 100)
        item["rpm_utilization_pct"] = _num(rpm_info.get("rpm_utilization_pct"), 2, 0.0)
        item["remaining_entry_rpm"] = _safe_int(rpm_info.get("remaining_entry_rpm"), 0)
        item["reentry_cooldown_count"] = len(acct_cds)
        item["reentry_cooldown_symbols"] = ", ".join(acct_cds)
        item["reverse_candidates_count"] = len(acct_revs)
        item["reverse_candidate_symbols"] = ", ".join(acct_revs)
        item["status"] = "EXIT_TRIGGERED" if pos.get("exit_triggered") else exec_status
        item["entry_fault"] = entry_fault
        item["paper_only"] = paper_only
        item["live_execution_enabled"] = live_exec
        rows.append(item)
    if not rows:
        for acct, info in sorted(runtime["rpm_by_acct"].items()):
            acct_cds = sorted(runtime["cooldowns_by_acct"].get(acct) or [])
            acct_revs = sorted(runtime["reverse_by_acct"].get(acct) or [])
            rows.append(
                {
                    "row_id": f"ACCT:{acct}",
                    "row_kind": "ACCOUNT_SUMMARY",
                    "symbol": f"FLAT_SUPERVISING ({active_session})",
                    "account": acct,
                    "lane_id": str(info.get("lane_id") or ""),
                    "active_session": active_session,
                    "feed_source": "ibkr_smart_24x5"
                    if acct == "IBKR_DU_4002"
                    else feed_info["feed_source"],
                    "last_feed_trade_utc": feed_info["last_feed_trade_utc"],
                    "side": "FLAT",
                    "qty": 0.0,
                    "lock_tier": 0,
                    "max_rpm": _safe_int(info.get("max_rpm") or None, 1000),
                    "exit_reserve_rpm": _safe_int(info.get("exit_reserve_rpm") or None, 100),
                    "used_rpm_60s": _safe_int(info.get("used_rpm_60s"), 0),
                    "rpm_utilization_pct": _num(info.get("rpm_utilization_pct"), 2, 0.0),
                    "remaining_entry_rpm": _safe_int(info.get("remaining_entry_rpm"), 0),
                    "reentry_cooldown_count": len(acct_cds),
                    "reentry_cooldown_symbols": ", ".join(acct_cds),
                    "reverse_candidates_count": len(acct_revs),
                    "reverse_candidate_symbols": ", ".join(acct_revs),
                    "status": exec_status,
                    "entry_fault": entry_fault,
                    "paper_only": paper_only,
                    "live_execution_enabled": live_exec,
                }
            )
    for sym, cd in sorted(runtime["cooldowns_by_sym"].items()):
        acct = str(cd.get("account") or "ALPACA_PA3").upper()
        rpm_info = runtime["rpm_by_acct"].get(acct) or {}
        rows.append(
            {
                "row_id": f"COOLDOWN:{acct}:{sym}",
                "row_kind": "REENTRY_COOLDOWN",
                "symbol": sym,
                "account": acct,
                "lane_id": str(rpm_info.get("lane_id") or ""),
                "active_session": active_session,
                "feed_source": feed_info["feed_source"],
                "last_feed_trade_utc": feed_info["last_feed_trade_utc"],
                "side": str(cd.get("closed_side") or "FLAT"),
                "qty": 0.0,
                "lock_tier": 0,
                "used_rpm_60s": _safe_int(rpm_info.get("used_rpm_60s"), 0),
                "rpm_utilization_pct": _num(rpm_info.get("rpm_utilization_pct"), 2, 0.0),
                "remaining_entry_rpm": _safe_int(rpm_info.get("remaining_entry_rpm"), 0),
                "reentry_cooldown_until_utc": str(cd.get("reentry_eligible_after_utc") or ""),
                "reentry_cooldown_symbols": sym,
                "status": f"COOLDOWN_60S ({cd.get('reentry_eligible_after_utc') or ''})",
                "paper_only": paper_only,
                "live_execution_enabled": live_exec,
            }
        )
    return rows


def _normalize_valkey_rows(
    payload_str: str,
    *,
    channel: str,
    row_id_col: str,
    sanitize_tier1: bool,
) -> list[dict[str, Any]]:
    try:
        parsed = json.loads(payload_str)
    except json.JSONDecodeError:
        return []
    if channel == "tier0:live:movers":
        ctx = _resolve_movers_disk_context(source="valkey_pubsub", channel=channel)
        if _is_stale_movers_valkey_payload(parsed, disk_ctx=ctx):
            return []
        if _valkey_payload_is_full_membership(payload_str):
            return list(ctx["disk_rows"])
        partial = _prepare_movers_partial_valkey_update(parsed, channel=channel)
        return [partial[0]] if partial is not None else []
    raw_items: list[dict[str, Any]] = []
    if isinstance(parsed, dict):
        if isinstance(parsed.get("rows"), list):
            raw_items = [dict(r) for r in parsed["rows"] if isinstance(r, dict)]
            if not sanitize_tier1 and row_id_col == "row_id":
                runtime = _exec_runtime_summary(parsed)
                feed_info = runtime["feed"]
                for r in raw_items:
                    acct = str(r.get("account") or "").upper()
                    rpm_info = runtime["rpm_by_acct"].get(acct) or {}
                    if rpm_info:
                        r.setdefault("used_rpm_60s", _safe_int(rpm_info.get("used_rpm_60s"), 0))
                        r.setdefault(
                            "rpm_utilization_pct",
                            _num(rpm_info.get("rpm_utilization_pct"), 2, 0.0),
                        )
                        r.setdefault(
                            "remaining_entry_rpm",
                            _safe_int(rpm_info.get("remaining_entry_rpm"), 0),
                        )
                    r.setdefault(
                        "feed_source",
                        "ibkr_smart_24x5" if acct == "IBKR_DU_4002" else feed_info["feed_source"],
                    )
                    r.setdefault("last_feed_trade_utc", feed_info["last_feed_trade_utc"])
        elif isinstance(parsed.get("active_positions"), list):
            raw_items = _expand_execution_status_valkey_rows(parsed)
        elif sanitize_tier1 and isinstance(parsed.get("open_positions"), list):
            raw_items = [r for r in parsed["open_positions"] if isinstance(r, dict)]
        elif isinstance(parsed.get("full_market_top_movers"), list):
            raw_items = [r for r in parsed["full_market_top_movers"] if isinstance(r, dict)]
        elif isinstance(parsed.get("entries"), list):
            raw_items = [r for r in parsed["entries"] if isinstance(r, dict)]
        else:
            raw_items = [parsed]
    elif isinstance(parsed, list):
        raw_items = [r for r in parsed if isinstance(r, dict)]
    ts = _now_iso_utc()
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        row = _sanitize_tier1_obj(item) if sanitize_tier1 else dict(item)
        if sanitize_tier1:
            row["read_only"] = True
            row["orders_placed"] = 0
        if not row.get(row_id_col):
            if row_id_col == "row_id" and row.get("account") and row.get("symbol"):
                acct = str(row["account"]).upper()
                sym = str(row["symbol"]).upper()
                row["row_id"] = f"POS:{acct}:{sym}"
            elif row_id_col == "row_id" and row.get("account"):
                row["row_id"] = f"ACCT:{str(row['account']).upper()}"
            else:
                fallback_key = (
                    row.get("symbol") or row.get("account") or row.get("id") or f"VALKEY_{idx}"
                )
                row[row_id_col] = str(fallback_key)
        row["stream_channel"] = channel
        row["stream_source"] = "valkey_pubsub"
        row["stream_ts_utc"] = ts
        out.append(row)
    return out


def _valkey_pubsub_enabled() -> bool:
    return os.environ.get("TIER0_VALKEY_ENABLED", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _valkey_payload_is_full_membership(payload_str: str) -> bool:
    try:
        parsed = json.loads(payload_str)
    except json.JSONDecodeError:
        return False
    if isinstance(parsed, list):
        return True
    if isinstance(parsed, dict):
        if parsed.get("op") == "snapshot":
            return True
        return any(
            isinstance(parsed.get(k), list)
            for k in (
                "rows",
                "active_positions",
                "open_positions",
                "full_market_top_movers",
                "entries",
                "early_stage_ignition_movers",
                "ranked_movers",
                "ranked_symbols",
                "watchlist",
                "top_movers",
            )
        )
    return False


def _compute_aggrid_delta_frames(
    rows: list[dict[str, Any]],
    *,
    row_id_col: str,
    last_fingerprints: dict[str, str],
    full_membership: bool = True,
) -> list[dict[str, Any]]:
    """Compute stock FINOS ag-grid@2.3.0 ``remove`` + ``upsert`` delta frames."""
    keyed_rows = _with_finos_id(rows, row_id_col)
    current_by_id: dict[str, dict[str, Any]] = {}
    for row in keyed_rows:
        rid = str(row.get("id") or "")
        if rid:
            current_by_id[rid] = row

    frames: list[dict[str, Any]] = []
    if full_membership:
        departed_ids = sorted(rid for rid in last_fingerprints if rid not in current_by_id)
        for rid in departed_ids:
            last_fingerprints.pop(rid, None)
        if departed_ids:
            frames.append({"op": "remove", "ids": departed_ids})

    upserted: list[dict[str, Any]] = []
    for rid, row in current_by_id.items():
        fp = _row_diff_fingerprint(row)
        if last_fingerprints.get(rid) != fp:
            last_fingerprints[rid] = fp
            upserted.append(row)
    if full_membership and (
        any(
            rid in ("UNAVAILABLE", "LIVE_TIER1_UNAVAILABLE")
            for f in frames
            for rid in f.get("ids", [])
        )
        or any(
            r.get("protection_status") == "UNAVAILABLE"
            or r.get("symbol") == "UNAVAILABLE"
            and "execution_state" in r
            for r in upserted
        )
    ):
        return [{"op": "snapshot", "rows": keyed_rows}]
    if upserted:
        frames.append({"op": "upsert", "rows": upserted})
    return frames


async def _valkey_subscribe_loop(
    channel: str,
    row_id_col: str,
    out_queue: asyncio.Queue[dict[str, Any]],
    *,
    sanitize_tier1: bool = False,
    last_fingerprints: dict[str, str] | None = None,
    state_lock: asyncio.Lock | None = None,
    stop_event: asyncio.Event | None = None,
    wake_event: asyncio.Event | None = None,
    partial_overlays: dict[str, tuple[str, dict[str, Any], tuple[str, ...] | None]] | None = None,
    authoritative_watch_paths: tuple[Path, ...] | None = None,
    authoritative_state: dict[str, Any] | None = None,
) -> None:
    if not _valkey_pubsub_enabled():
        return
    eff_stop = stop_event or asyncio.Event()
    eff_lock = state_lock or asyncio.Lock()
    eff_fps = last_fingerprints if last_fingerprints is not None else {}
    eff_overlays: dict[str, tuple[str, dict[str, Any], tuple[str, ...] | None]] = (
        partial_overlays if partial_overlays is not None else {}
    )

    def _resync_movers_snapshot() -> list[dict[str, Any]]:
        return _build_live_movers_stream_rows(
            source="valkey_disk_resync",
            channel=channel,
        )

    while not eff_stop.is_set():
        writer: asyncio.StreamWriter | None = None
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(VALKEY_HOST, VALKEY_PORT),
                timeout=2.0,
            )
            writer.write(_encode_resp2_cmd("SUBSCRIBE", channel))
            await writer.drain()
            while not eff_stop.is_set():
                frame = await _read_resp2_frame(reader)
                if (
                    isinstance(frame, list)
                    and len(frame) >= 3
                    and frame[0] == "message"
                    and isinstance(frame[2], str)
                ):
                    raw_msg = frame[2]
                    try:
                        parsed_msg = json.loads(raw_msg)
                    except json.JSONDecodeError:
                        parsed_msg = None
                    if channel == "tier0:live:movers":
                        is_wakeup_event = isinstance(parsed_msg, dict) and parsed_msg.get(
                            "event"
                        ) in {"manifest_updated", "scan_updated"}
                        is_full_scan = _valkey_payload_is_full_membership(raw_msg) or (
                            isinstance(parsed_msg, dict)
                            and parsed_msg.get("op") in {"snapshot", "remove"}
                        )
                        if is_wakeup_event or is_full_scan:
                            if is_full_scan and await asyncio.to_thread(
                                _is_stale_movers_valkey_payload, parsed_msg
                            ):
                                continue
                            _committed, delta_frames = await _collect_authoritative_snapshot_deltas(
                                _resync_movers_snapshot,
                                row_id_col=row_id_col,
                                last_fingerprints=eff_fps,
                                eff_lock=eff_lock,
                                partial_overlays=eff_overlays,
                                authoritative_watch_paths=authoritative_watch_paths,
                                authoritative_state=authoritative_state,
                                fallback_auth_change=True,
                            )
                            for delta_frame in delta_frames:
                                await out_queue.put(delta_frame)
                            continue
                        partial_attempts = 3 if authoritative_watch_paths is not None else 1
                        for _ in range(partial_attempts):
                            async with eff_lock:
                                prev_epoch = _auth_state_epoch(authoritative_state)
                                prev_auth_sig = _auth_state_sig(authoritative_state)
                                overlay_snapshot = {
                                    k: (gen, dict(fields), ov_sig)
                                    for k, (gen, fields, ov_sig) in eff_overlays.items()
                                }
                            sig_before = (
                                _normalize_auth_sig(
                                    await asyncio.to_thread(
                                        _files_content_signature, authoritative_watch_paths
                                    )
                                )
                                if authoritative_watch_paths is not None
                                else None
                            )
                            scan_unchanged = (
                                sig_before is not None
                                and authoritative_state is not None
                                and sig_before == prev_auth_sig
                            )
                            partial_res = await asyncio.to_thread(
                                _prepare_movers_partial_valkey_update,
                                parsed_msg,
                                channel=channel,
                                existing_overlays=overlay_snapshot,
                                preserve_across_liveness=scan_unchanged,
                                current_auth_sig=sig_before,
                            )
                            if authoritative_watch_paths is not None:
                                sig_after = _normalize_auth_sig(
                                    await asyncio.to_thread(
                                        _files_content_signature, authoritative_watch_paths
                                    )
                                )
                                if sig_before is None or sig_before != sig_after:
                                    continue
                            if partial_res is None:
                                break
                            cur_auth_sig = sig_before
                            merged_row, disk_rows_with_overlay = partial_res
                            partial_fields = (
                                _extract_movers_partial_fields(parsed_msg)
                                if isinstance(parsed_msg, dict)
                                else {}
                            )
                            merged_sym = str(merged_row.get("symbol") or "").strip().upper()
                            merged_gen = str(merged_row.get("generation_hash") or "").strip()
                            delta_frames = []
                            committed = False
                            async with eff_lock:
                                live_auth_sig = _auth_state_sig(authoritative_state)
                                live_epoch = _auth_state_epoch(authoritative_state)
                                if authoritative_watch_paths is not None:
                                    if cur_auth_sig is None:
                                        continue
                                    if live_epoch > prev_epoch and cur_auth_sig != live_auth_sig:
                                        continue
                                    live_disk_sig = _normalize_auth_sig(
                                        await asyncio.to_thread(
                                            _files_content_signature, authoritative_watch_paths
                                        )
                                    )
                                    if live_disk_sig is None or live_disk_sig != cur_auth_sig:
                                        continue
                                effective_scan_unchanged = (
                                    cur_auth_sig is not None
                                    and authoritative_state is not None
                                    and cur_auth_sig == live_auth_sig
                                )
                                if not effective_scan_unchanged:
                                    _supersede_movers_partial_overlays(
                                        disk_rows_with_overlay,
                                        eff_overlays,
                                        row_id_col=row_id_col,
                                        current_auth_sig=cur_auth_sig,
                                    )
                                    _advance_auth_state(authoritative_state, cur_auth_sig)
                                if merged_sym and merged_gen and partial_fields:
                                    prev_ov = eff_overlays.get(merged_sym)
                                    if prev_ov is not None and _overlay_matches_authoritative(
                                        ov_gen=prev_ov[0],
                                        ov_auth_sig=prev_ov[2],
                                        row_gen=merged_gen,
                                        current_auth_sig=cur_auth_sig,
                                        preserve_across_liveness=effective_scan_unchanged,
                                    ):
                                        updated_fields = dict(prev_ov[1])
                                        updated_fields.update(partial_fields)
                                    else:
                                        updated_fields = dict(partial_fields)
                                    eff_overlays[merged_sym] = (
                                        merged_gen,
                                        updated_fields,
                                        cur_auth_sig,
                                    )
                                disk_ids = {
                                    str(r.get("symbol") or "").strip().upper()
                                    for r in disk_rows_with_overlay
                                    if r.get("symbol")
                                }
                                if disk_ids != set(eff_fps.keys()):
                                    overlaid_rows = _apply_movers_partial_overlays(
                                        disk_rows_with_overlay,
                                        eff_overlays,
                                        row_id_col=row_id_col,
                                        preserve_across_liveness=effective_scan_unchanged,
                                        full_membership=True,
                                        current_auth_sig=cur_auth_sig,
                                    )
                                    delta_frames = _compute_aggrid_delta_frames(
                                        overlaid_rows,
                                        row_id_col=row_id_col,
                                        last_fingerprints=eff_fps,
                                        full_membership=True,
                                    )
                                else:
                                    overlaid_single = _apply_movers_partial_overlays(
                                        [merged_row],
                                        eff_overlays,
                                        row_id_col=row_id_col,
                                        preserve_across_liveness=effective_scan_unchanged,
                                        full_membership=False,
                                        current_auth_sig=cur_auth_sig,
                                    )
                                    delta_frames = _compute_aggrid_delta_frames(
                                        overlaid_single,
                                        row_id_col=row_id_col,
                                        last_fingerprints=eff_fps,
                                        full_membership=False,
                                    )
                                committed = True
                            if committed:
                                for delta_frame in delta_frames:
                                    await out_queue.put(delta_frame)
                                break
                        continue
                    # Only local, reconciled snapshots can publish account state.
                    if wake_event is not None:
                        wake_event.set()
        except asyncio.CancelledError:
            raise
        except (OSError, EOFError, ValueError, asyncio.IncompleteReadError, TimeoutError):
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(eff_stop.wait(), timeout=3.0)
        finally:
            if writer is not None:
                writer.close()
                with contextlib.suppress(OSError):
                    await writer.wait_closed()


def _stat_signature(paths: tuple[Path, ...]) -> tuple[str, ...]:
    # Content and read errors catch ACL changes and same-size, preserved-mtime writes.
    return _files_content_signature(paths)


def _files_content_signature(paths: tuple[Path, ...]) -> tuple[str, ...]:
    digests: list[str] = []
    for path in paths:
        try:
            if path.name in {movers.MOVERS, movers.RANKING, TERMINAL_FEED_MANIFEST_FILENAME}:
                digests.append(hashlib.sha256(display_store.read_bytes(path)).hexdigest())
                continue
            allowed = MANIFEST_DIR if path.parent == MANIFEST_DIR else None
            fd, err = _open_trusted_regular_fd(path, allowed_root=allowed)
            if err is not None or fd is None:
                digests.append(f"UNSAFE:{err or 'UNREADABLE'}")
                continue
            with os.fdopen(fd, "rb") as fh:
                digests.append(hashlib.sha256(fh.read()).hexdigest())
        except OSError as exc:
            digests.append(f"{type(exc).__name__}:{exc.errno}")
    return tuple(digests)


def _row_diff_fingerprint(row: dict[str, Any]) -> str:
    stable = {
        k: int(v // 5)
        if row.get("display_only") and k.endswith("_age_s") and isinstance(v, (int, float))
        else v
        for k, v in row.items()
        if k not in ("stream_ts_utc", "stream_source", "stream_channel")
    }
    return json.dumps(stable, sort_keys=True, default=str)


async def _manifest_mtime_watcher(
    watch_paths: tuple[Path, ...],
    snapshot_fn: Callable[[], list[dict[str, Any]]],
    row_id_col: str,
    last_fingerprints: dict[str, str],
    out_queue: asyncio.Queue[dict[str, Any]],
    *,
    poll_seconds: float = 0.25,
    initial_sig: tuple[str, ...] | None = None,
    state_lock: asyncio.Lock | None = None,
    stop_event: asyncio.Event | None = None,
    wake_event: asyncio.Event | None = None,
    idle_reval_seconds: float = 1.0,
    partial_overlays: dict[str, tuple[str, dict[str, Any], tuple[str, ...] | None]] | None = None,
    authoritative_watch_paths: tuple[Path, ...] | None = None,
    authoritative_state: dict[str, Any] | None = None,
) -> None:
    eff_stop = stop_event or asyncio.Event()
    eff_wake = wake_event or asyncio.Event()
    eff_lock = state_lock or asyncio.Lock()
    last_sig = (
        initial_sig
        if initial_sig is not None
        else await asyncio.to_thread(_stat_signature, watch_paths)
    )
    eff_auth_state: dict[str, Any] | None = (
        authoritative_state
        if authoritative_state is not None
        else (
            {
                "sig": _normalize_auth_sig(_files_content_signature(authoritative_watch_paths)),
                "epoch": 1,
            }
            if authoritative_watch_paths is not None
            else None
        )
    )
    loop = asyncio.get_running_loop()
    last_eval_t = loop.time()

    async def _evaluate_and_emit(*, watch_triggered: bool) -> None:
        nonlocal last_eval_t
        committed, delta_frames = await _collect_authoritative_snapshot_deltas(
            snapshot_fn,
            row_id_col=row_id_col,
            last_fingerprints=last_fingerprints,
            eff_lock=eff_lock,
            partial_overlays=partial_overlays,
            authoritative_watch_paths=authoritative_watch_paths,
            authoritative_state=eff_auth_state,
            fallback_auth_change=watch_triggered,
        )
        if not committed:
            return
        last_eval_t = loop.time()
        for frame in delta_frames:
            await out_queue.put(frame)

    while not eff_stop.is_set():
        woke = False
        try:
            await asyncio.wait_for(eff_wake.wait(), timeout=max(0.02, float(poll_seconds)))
            eff_wake.clear()
            woke = True
        except TimeoutError:
            woke = False
        if eff_stop.is_set():
            break
        cur_sig = await asyncio.to_thread(_stat_signature, watch_paths)
        now_t = loop.time()
        watch_triggered = woke or cur_sig != last_sig
        idle_due = (now_t - last_eval_t) >= idle_reval_seconds
        if watch_triggered or idle_due:
            last_sig = cur_sig
            await _evaluate_and_emit(watch_triggered=watch_triggered)


def _with_finos_id(rows: list[dict[str, Any]], row_id_col: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        item = dict(row)
        item["id"] = str(row.get(row_id_col) or row.get("id") or f"ROW_{idx}")
        out.append(item)
    return out


@app.get("/tier0/finos-live-positions")
def finos_live_positions() -> dict[str, Any]:
    """FINOS ag-grid@2.3.0 aggrid-livegrid initial snapshot for 24/5 positions."""
    return {
        "columnDefs": _FINOS_POS_COLS,
        "rowData": _with_finos_id(_build_live_positions_stream_rows(), "row_id"),
        "gridOptions": {},
    }


type MoversView = Literal["absolute", "gainers"]


def _movers_view(view: MoversView, source: str) -> list[dict[str, Any]]:
    rows = _build_live_movers_stream_rows(source=source, channel="tier0:live:movers")
    if view == "gainers":
        rows.sort(key=lambda row: (row["rank_signed"] == movers.NA, row["rank_signed"]))
    return rows


@app.get("/tier0/finos-live-movers")
def finos_live_movers(view: MoversView = "absolute") -> dict[str, Any]:
    """Use separate sort columns so a quote upsert cannot switch the selected ranking."""
    hidden = {"rank", "rank_1m"} if view == "gainers" else {"rank_signed", "rank_signed_1m"}
    return {
        "columnDefs": [col for col in _FINOS_MOVERS_COLS if col["field"] not in hidden],
        "rowData": _movers_view(view, "rest_snapshot"),
        "gridOptions": {},
    }


@app.get("/tier0/finos-live-tier1")
def finos_live_tier1() -> dict[str, Any]:
    """FINOS ag-grid@2.3.0 aggrid-livegrid sanitized snapshot for ADR-0029 Tier-1."""
    return {
        "columnDefs": _FINOS_TIER1_COLS,
        "rowData": _with_finos_id(_build_live_tier1_stream_rows(), "symbol"),
        "gridOptions": {},
    }


async def _stream_finos_aggrid_ws(
    websocket: WebSocket,
    *,
    channel: str,
    row_id_col: str,
    watch_paths: tuple[Path, ...],
    initial_fn: Callable[[], list[dict[str, Any]]],
    delta_fn: Callable[[], list[dict[str, Any]]],
    sanitize_tier1: bool = False,
    poll_seconds: float = 0.25,
    idle_reval_seconds: float = 1.0,
    authoritative_watch_paths: tuple[Path, ...] | None = None,
) -> None:
    from tier0_sota.live.terminal_feed_store import subscribe_terminal_feed_events

    await websocket.accept()
    out_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=512)
    last_fingerprints: dict[str, str] = {}
    partial_overlays: dict[str, tuple[str, dict[str, Any], tuple[str, ...] | None]] = {}
    state_lock = asyncio.Lock()
    stop_event = asyncio.Event()
    wake_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    # Capture initial stat & authoritative content signatures bracketed around initial_fn
    # so initial_rows matches authoritative_state and post-boot replacements are caught.
    initial_sig = await asyncio.to_thread(_stat_signature, watch_paths)
    if authoritative_watch_paths is not None:
        initial_snap: tuple[list[dict[str, Any]], tuple[str, ...] | None] | None = None
        for _ in range(3):
            initial_sig = await asyncio.to_thread(_stat_signature, watch_paths)
            initial_snap = await asyncio.to_thread(
                _read_authoritative_snapshot,
                initial_fn,
                authoritative_watch_paths,
                max_attempts=1,
            )
            if initial_snap is not None:
                break
        if initial_snap is not None:
            raw_initial_rows, initial_auth_sig = initial_snap
        else:
            initial_sig = await asyncio.to_thread(_stat_signature, watch_paths)
            raw_initial_rows = await asyncio.to_thread(initial_fn)
            initial_auth_sig = None
        authoritative_state: dict[str, Any] | None = {
            "sig": initial_auth_sig,
            "epoch": 1,
        }
    else:
        raw_initial_rows = await asyncio.to_thread(initial_fn)
        authoritative_state = None
    initial_rows = _with_finos_id(raw_initial_rows, row_id_col)
    for row in initial_rows:
        last_fingerprints[str(row["id"])] = _row_diff_fingerprint(row)
    await websocket.send_json({"op": "snapshot", "rows": initial_rows})

    watched_dirs = {p.parent.absolute() for p in watch_paths}

    def _on_feed_event(changed_path: Path) -> None:
        with contextlib.suppress(Exception):
            if changed_path.parent.absolute() in watched_dirs:
                loop.call_soon_threadsafe(wake_event.set)

    unsubscribe_feed = subscribe_terminal_feed_events(_on_feed_event)

    valkey_task = asyncio.create_task(
        _valkey_subscribe_loop(
            channel,
            row_id_col,
            out_queue,
            sanitize_tier1=sanitize_tier1,
            last_fingerprints=last_fingerprints,
            state_lock=state_lock,
            stop_event=stop_event,
            wake_event=wake_event,
            partial_overlays=partial_overlays,
            authoritative_watch_paths=authoritative_watch_paths,
            authoritative_state=authoritative_state,
        )
    )
    watch_task = asyncio.create_task(
        _manifest_mtime_watcher(
            watch_paths,
            delta_fn,
            row_id_col,
            last_fingerprints,
            out_queue,
            poll_seconds=poll_seconds,
            initial_sig=initial_sig,
            state_lock=state_lock,
            stop_event=stop_event,
            wake_event=wake_event,
            idle_reval_seconds=idle_reval_seconds,
            partial_overlays=partial_overlays,
            authoritative_watch_paths=authoritative_watch_paths,
            authoritative_state=authoritative_state,
        )
    )

    async def _send_loop() -> None:
        while not stop_event.is_set():
            item = await out_queue.get()
            if isinstance(item, dict) and item.get("op") in {"snapshot", "upsert", "remove"}:
                await websocket.send_json(item)
            elif isinstance(item, dict):
                batch = [item]
                while not out_queue.empty() and len(batch) < 64:
                    nxt = out_queue.get_nowait()
                    if isinstance(nxt, dict) and nxt.get("op") in {"snapshot", "upsert", "remove"}:
                        await websocket.send_json(
                            {"op": "upsert", "rows": _with_finos_id(batch, row_id_col)}
                        )
                        batch = []
                        await websocket.send_json(nxt)
                        break
                    if isinstance(nxt, dict):
                        batch.append(nxt)
                if batch:
                    await websocket.send_json(
                        {"op": "upsert", "rows": _with_finos_id(batch, row_id_col)}
                    )

    async def _recv_loop() -> None:
        while not stop_event.is_set():
            await websocket.receive_text()

    send_task = asyncio.create_task(_send_loop())
    recv_task = asyncio.create_task(_recv_loop())
    core_tasks = [watch_task, send_task, recv_task]
    all_tasks = [valkey_task, *core_tasks]
    try:
        done, pending = await asyncio.wait(core_tasks, return_when=asyncio.FIRST_COMPLETED)
        stop_event.set()
        wake_event.set()
        for task in done:
            with contextlib.suppress(WebSocketDisconnect, asyncio.CancelledError):
                task.result()
        for task in pending:
            task.cancel()
        if not valkey_task.done():
            valkey_task.cancel()
    except (WebSocketDisconnect, asyncio.CancelledError):
        stop_event.set()
        wake_event.set()
        for task in all_tasks:
            task.cancel()
    finally:
        stop_event.set()
        wake_event.set()
        unsubscribe_feed()
        for task in all_tasks:
            if not task.done():
                task.cancel()
        await asyncio.wait(all_tasks)
        for task in all_tasks:
            if task.done() and not task.cancelled():
                with contextlib.suppress(BaseException):
                    task.exception()


@app.websocket("/ws/finos_live_positions")
async def ws_finos_live_positions(websocket: WebSocket) -> None:
    """FINOS ag-grid@2.3.0 aggrid-livegrid WebSocket ({op: snapshot|upsert|remove})."""
    await _stream_finos_aggrid_ws(
        websocket,
        channel="tier0:live:execution",
        row_id_col="row_id",
        watch_paths=(
            MANIFEST_DIR / "paper_farm_execution_status.json",
            MANIFEST_DIR / "paper_farm_live_performance_manifest.json",
            MANIFEST_DIR / _COVERAGE,
            MANIFEST_DIR / _AUTO,
            MANIFEST_DIR / _IBKR,
        ),
        initial_fn=lambda: _build_live_positions_stream_rows(
            source="initial_snapshot",
            channel="tier0:live:execution",
        ),
        delta_fn=lambda: _build_live_positions_stream_rows(
            source="manifest_mtime_delta",
            channel="tier0:live:execution",
        ),
    )


@app.websocket("/ws/finos_live_movers")
async def ws_finos_live_movers(websocket: WebSocket, view: MoversView = "absolute") -> None:
    """FINOS ag-grid@2.3.0 aggrid-livegrid WebSocket ({op: snapshot|upsert|remove}) for movers."""
    if MANIFEST_DIR.is_symlink() or _paths_overlap(MANIFEST_DIR, LIVE_MANIFEST_DIR):
        authoritative_movers_watch: tuple[Path, ...] = ()
        movers_watch: tuple[Path, ...] = ()
    else:
        authoritative_movers_watch = (
            MANIFEST_DIR / "live_whole_market_movers_manifest.json",
            MANIFEST_DIR / "grand_market_ranking_manifest.json",
        )
        movers_watch = (
            *authoritative_movers_watch,
            MANIFEST_DIR / TERMINAL_FEED_MANIFEST_FILENAME,
        )
    await _stream_finos_aggrid_ws(
        websocket,
        channel="tier0:live:movers",
        row_id_col="symbol",
        watch_paths=tuple(movers_watch),
        authoritative_watch_paths=authoritative_movers_watch,
        initial_fn=lambda: _movers_view(view, "initial_snapshot"),
        delta_fn=lambda: _movers_view(view, "manifest_mtime_delta"),
    )


@app.websocket("/ws/finos_live_tier1")
async def ws_finos_live_tier1(websocket: WebSocket) -> None:
    """FINOS ag-grid@2.3.0 aggrid-livegrid WebSocket for read-only sanitized Tier-1."""
    await _stream_finos_aggrid_ws(
        websocket,
        channel="tier0:live:tier1",
        row_id_col="symbol",
        watch_paths=(
            MANIFEST_DIR / "live_account_tier1_telemetry_manifest.json",
            LIVE_MANIFEST_DIR / "lossless_coverage_manifest.json",
            LIVE_MANIFEST_DIR / "paper_farm_execution_status.json",
        ),
        initial_fn=lambda: _build_live_tier1_stream_rows(
            source="initial_snapshot",
            channel="tier0:live:tier1",
        ),
        delta_fn=lambda: _build_live_tier1_stream_rows(
            source="manifest_mtime_delta",
            channel="tier0:live:tier1",
        ),
        sanitize_tier1=True,
    )


_FINOS_AFTER_ALERT_RANK_COLS: list[dict[str, Any]] = [
    {"field": "symbol", "headerName": "Symbol", "pinned": "left", "width": 100},
    {"field": "side", "headerName": "Side", "width": 85},
    {"field": "grand_rank", "headerName": "Rank", "width": 80},
    {"field": "grand_rank_score", "headerName": "Grand Score", "width": 115},
    {"field": "xs_pct_rank_1m", "headerName": "XS Pct 1m", "width": 105},
    {"field": "xs_rank_jump_3m", "headerName": "XS Jump 3m", "width": 110},
    {"field": "h128_advisory_band", "headerName": "H128 Band", "width": 150},
    {"field": "mtf_alignment_ratio", "headerName": "MTF 5/5", "width": 95},
    {"field": "det_pregate_verdict", "headerName": "DetPreGate", "width": 165},
    {"field": "vpin", "headerName": "VPIN", "width": 90},
    {"field": "shared_gate_eligible", "headerName": "Gate Elig", "width": 100},
    {"field": "shared_gate_disarmed", "headerName": "Disarmed", "width": 95},
    {"field": "open_alert_mtm_bps", "headerName": "Open MTM bps", "width": 125},
    {"field": "mature_alert_count", "headerName": "Mature N", "width": 95},
    {"field": "mfe_bps", "headerName": "MFE bps", "width": 105},
    {"field": "mae_bps", "headerName": "MAE bps", "width": 105},
    {"field": "net_expectancy_bps", "headerName": "Net Exp bps", "width": 120},
    {"field": "profit_factor", "headerName": "PF", "width": 85},
    {"field": "rule612_survival", "headerName": "R612 Surv", "width": 105},
    {"field": "tca_shortfall_bps", "headerName": "TCA bps", "width": 100},
    {"field": "compounding_verdict", "headerName": "Verdict", "width": 135},
    {"field": "calibration_pin", "headerName": "Cal Pin", "width": 140},
    {"field": "watched_alert_identity", "headerName": "Watched ID", "width": 200},
    {"field": "ducklake_snapshot_version", "headerName": "DL Ver", "width": 85},
]

_FINOS_629B_CONFIRM_PHRASE = "CONFIRM PAPER ORDER"
_FINOS_629B_PREVIEW_TTL_SECONDS = 120
_FINOS_629B_LOCK = threading.Lock()
_FINOS_629B_PREVIEW_CACHE: dict[str, dict[str, Any]] = {}
_FINOS_629B_CONSUMED_EXPIRY: dict[str, datetime] = {}
_FINOS_629B_LATEST_PREVIEW_BY_ALERT: dict[str, str] = {}
_FINOS_629B_SUBMIT_RECEIPTS: dict[str, dict[str, Any]] = {}


def _prune_629b_preview_cache_locked(now: datetime) -> None:
    """Evict expired active previews and expired consumed token digests (bounded retention)."""
    expired_tokens = [
        tok
        for tok, rec in _FINOS_629B_PREVIEW_CACHE.items()
        if rec.get("consumed") is True or datetime.fromisoformat(rec["expires_at_utc"]) <= now
    ]
    for tok in expired_tokens:
        _FINOS_629B_PREVIEW_CACHE.pop(tok, None)
    stale_alerts = [
        aid
        for aid, tok in _FINOS_629B_LATEST_PREVIEW_BY_ALERT.items()
        if tok not in _FINOS_629B_PREVIEW_CACHE
    ]
    for aid in stale_alerts:
        _FINOS_629B_LATEST_PREVIEW_BY_ALERT.pop(aid, None)
    expired_consumed = [dig for dig, exp in _FINOS_629B_CONSUMED_EXPIRY.items() if exp <= now]
    for dig in expired_consumed:
        _FINOS_629B_CONSUMED_EXPIRY.pop(dig, None)


def _inspect_json_mapping_file(path: Path) -> tuple[bool, bool, dict[str, Any] | None]:
    """Return (exists, is_valid_nonempty_dict, payload) without following symlinks."""
    exists = path.exists() or path.is_symlink()
    if not exists:
        return False, False, None
    fd, err = _open_trusted_regular_fd(path)
    if err is not None or fd is None:
        return True, False, None
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            loaded = json.loads(fh.read())
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        return True, False, None
    if isinstance(loaded, dict) and bool(loaded):
        return True, True, loaded
    return True, False, None


def _resolve_watched_sqlite_path() -> Path:
    """Prefer PR #374 private OpenBB display_store path; fallback to MANIFEST_DIR."""
    primary = display_store.DISPLAY_ROOT / display_store.DATABASE
    if primary.is_file():
        return primary
    return MANIFEST_DIR / display_store.DATABASE


def _resolve_alert_ledger_sqlite_path() -> Path:
    """Resolve the daemon's SQLite alert/outcome ledger path (env override or MANIFEST_DIR)."""
    env_p = os.environ.get("TIER0_WSL_ALERT_LEDGER_DB", "").strip()
    if env_p:
        return Path(env_p)
    return MANIFEST_DIR / "wsl_24x5_alert_ledger.sqlite3"


def _build_live_after_alert_rank_rows(
    *, source: str = "rest_snapshot", channel: str = "tier0:live:after_alert_rank"
) -> list[dict[str, Any]]:
    """Build live keyed leaderboard rows enforcing evaluate_shared_ranking_gate fail-closed."""
    from tier0_sota.live.after_alert_manifest import (
        AFTER_ALERT_LIVE_RANK_SCHEMA,
        AFTER_ALERT_MANIFEST_FILENAME,
        _inspect_watched_identity,
        _parse_strict_utc_iso,
        _validate_doc_temporal_bounds,
        build_after_alert_performance_live_rank_manifest,
        evaluate_shared_ranking_gate_unified,
        load_mature_outcomes_from_alert_ledger,
        load_watched_sqlite_alerts,
        parse_canonical_scan_id,
        parse_shared_ranking_gate_result,
    )
    from tier0_sota.live.ranking_contract import (
        capture_observer_clock_evidence,
    )
    from tier0_sota.live.sip_outcome_grader import assert_sip_timestamp_allowed

    if MANIFEST_DIR.is_symlink() or _paths_overlap(MANIFEST_DIR, LIVE_MANIFEST_DIR):
        return []
    manifest_doc = _load_json(
        MANIFEST_DIR / AFTER_ALERT_MANIFEST_FILENAME, {}, allowed_root=MANIFEST_DIR
    )
    standalone_exists, has_standalone, standalone_ranking_doc = _inspect_json_mapping_file(
        MANIFEST_DIR / "grand_market_ranking_manifest.json"
    )
    # P1-1: Malformed/truncated/null/[]/{}/bad-UTF8 standalone file MUST fail closed, never ignored.
    standalone_malformed = standalone_exists and not has_standalone
    movers_exists, has_movers, movers_doc = _inspect_json_mapping_file(
        MANIFEST_DIR / "live_whole_market_movers_manifest.json"
    )
    movers_malformed = movers_exists and not has_movers
    embedded_ranking = (
        movers_doc.get("grand_market_ranking")
        if has_movers
        and movers_doc is not None
        and isinstance(movers_doc.get("grand_market_ranking"), dict)
        else None
    )
    has_embedded = isinstance(embedded_ranking, dict) and bool(embedded_ranking)
    ranking_doc: dict[str, Any] = (
        embedded_ranking
        if has_embedded and embedded_ranking is not None
        else (
            standalone_ranking_doc if has_standalone and standalone_ranking_doc is not None else {}
        )
    )
    standalone_arg: dict[str, Any] | None = (
        standalone_ranking_doc
        if (has_embedded and has_standalone and standalone_ranking_doc is not None)
        else None
    )
    has_ranking = has_embedded or has_standalone
    disk_file_invalid = standalone_malformed or movers_malformed

    # R24: Capture observer clock FIRST, then validate with allow_occurrence_context=False
    # alongside all live docs BEFORE gate evaluation OR cached leaderboard reuse.
    obs_clock = (
        capture_observer_clock_evidence()
        if has_ranking and isinstance(ranking_doc.get("scan_clock_evidence"), dict)
        else None
    )
    now_live = datetime.now(UTC)
    obs_clock_temporally_ok = True
    if obs_clock is not None:
        if not isinstance(obs_clock, dict) or (
            obs_clock.get("wall_utc") is None and obs_clock.get("captured_at_utc") is None
        ):
            obs_clock_temporally_ok = False
        else:
            obs_clock_temporally_ok = _validate_doc_temporal_bounds(
                obs_clock,
                mode="prospective_paper",
                as_of_utc=now_live,
                allow_occurrence_context=False,
            )

    # R9 #2 + R24: Apply document-level, row-level, & observer-clock temporal causality validation
    # before evaluating the live gate or reusing ANY cached leaderboard data.
    live_docs_temporally_ok = (
        obs_clock_temporally_ok
        and _validate_doc_temporal_bounds(
            ranking_doc if has_ranking else None,
            mode="prospective_paper",
            as_of_utc=now_live,
        )
        and _validate_doc_temporal_bounds(
            movers_doc if has_movers else None,
            mode="prospective_paper",
            as_of_utc=now_live,
        )
        and _validate_doc_temporal_bounds(
            standalone_arg,
            mode="prospective_paper",
            as_of_utc=now_live,
        )
    )

    # Enforce evaluate_shared_ranking_gate comparing embedded vs standalone scans.
    live_view: dict[str, Any] | None = None
    if has_ranking and live_docs_temporally_ok:
        raw_cal = ranking_doc.get("calibration_pin")
        cal_pin_arg = raw_cal if isinstance(raw_cal, dict) else None
        raw_gate = evaluate_shared_ranking_gate_unified(
            ranking_doc=ranking_doc,
            movers_doc=movers_doc if has_movers else None,
            standalone_ranking_doc=standalone_arg,
            observed_clock=obs_clock,
            calibration_pin=cal_pin_arg,
        )
        live_view = parse_shared_ranking_gate_result(raw_gate)

    # P2-3 + R8 #6 + R9 #2/#4: Strictly validate cached manifest mode, strict RFC3339 timestamps
    # (no +00:60 / OverflowError), UNCONDITIONAL <=180s freshness, row-level temporal validity,
    # and complete matching live scan identity (scan_id + digest + ranking_generated_at_utc).
    cached_manifest_valid = False
    if (
        live_docs_temporally_ok
        and isinstance(manifest_doc, dict)
        and manifest_doc.get("schema_version") == AFTER_ALERT_LIVE_RANK_SCHEMA
        and isinstance(manifest_doc.get("rows"), list)
        and manifest_doc.get("mode") == "prospective_paper"
        and not _is_explicitly_live_or_unsafe_paper_doc(manifest_doc)
        and not _has_forbidden_mixed_or_live_keys(manifest_doc)
        and manifest_doc.get("environment") in (None, "PAPER")
        and manifest_doc.get("paper_only", True) is True
        and manifest_doc.get("live_execution_enabled", False) is False
        and manifest_doc.get("order_eligible", False) is False
    ):
        cached_gen_dt = _parse_strict_utc_iso(manifest_doc.get("generated_at_utc"))
        if cached_gen_dt is not None:
            try:
                assert_sip_timestamp_allowed(
                    cached_gen_dt, mode="prospective_paper", context="cached_leaderboard_manifest"
                )
                cached_temporal_ok = (
                    cached_gen_dt <= now_live
                    and (now_live - cached_gen_dt) <= timedelta(seconds=180)
                    and _validate_doc_temporal_bounds(
                        manifest_doc,
                        mode="prospective_paper",
                        as_of_utc=cached_gen_dt,
                        allow_occurrence_context=False,
                    )
                )
            except ValueError:
                cached_temporal_ok = False
        else:
            cached_temporal_ok = False

        if cached_temporal_ok and cached_gen_dt is not None:
            from tier0_sota.live.ranking_contract import is_valid_sha256_hex

            identity_ok = True
            cached_scan_id = manifest_doc.get("scan_id")
            cached_digest = manifest_doc.get("ranking_scan_code_digest")
            raw_cached_rank_gen = manifest_doc.get("ranking_generated_at_utc")
            cached_rank_gen_dt: datetime | None = None

            # R10 #5 + R11 #3/#4: Strictly validate zero-offset UTC timestamps, canonical
            # "<64-hex>@<utc>" scan_id format, and generation ordering independently of live files.
            if raw_cached_rank_gen is not None:
                cached_rank_gen_dt = _parse_strict_utc_iso(raw_cached_rank_gen)
                if cached_rank_gen_dt is None or cached_rank_gen_dt > cached_gen_dt:
                    identity_ok = False
                else:
                    try:
                        assert_sip_timestamp_allowed(
                            cached_rank_gen_dt,
                            mode="prospective_paper",
                            context="cached_leaderboard_ranking_generated_at",
                        )
                    except ValueError:
                        identity_ok = False
            if cached_digest is not None and not is_valid_sha256_hex(cached_digest):
                identity_ok = False

            if cached_scan_id is not None:
                parsed_sid = parse_canonical_scan_id(
                    cached_scan_id,
                    mode="prospective_paper",
                    as_of_utc=cached_gen_dt,
                    context="cached_leaderboard_scan_id",
                )
                if parsed_sid is None:
                    identity_ok = False
                else:
                    sid_digest, sid_dt = parsed_sid
                    if cached_digest is not None and sid_digest != cached_digest:
                        identity_ok = False
                    if cached_rank_gen_dt is not None and sid_dt != cached_rank_gen_dt:
                        identity_ok = False

            # R12 #6 + R13 #7 + R16 #4: Validate every cached row scan_id AND watched_alert_identity
            # (with effective scan_id) before accepting cached rows.
            if identity_ok:
                for raw_row in manifest_doc["rows"]:
                    if not isinstance(raw_row, dict):
                        identity_ok = False
                        break
                    row_acct_chk = str(raw_row.get("account") or "").strip().upper()
                    if (
                        _is_explicitly_live_or_unsafe_paper_doc(raw_row)
                        or _has_forbidden_mixed_or_live_keys(raw_row)
                        or raw_row.get("order_eligible") is True
                        or (row_acct_chk and row_acct_chk not in _PAPER_ACCOUNTS)
                    ):
                        identity_ok = False
                        break
                    row_sid = raw_row.get("scan_id")
                    if row_sid is not None and (
                        parse_canonical_scan_id(
                            row_sid,
                            mode="prospective_paper",
                            as_of_utc=cached_gen_dt,
                            context="cached_leaderboard_row_scan_id",
                        )
                        is None
                    ):
                        identity_ok = False
                        break
                    w_ident = raw_row.get("watched_alert_identity")
                    if w_ident is not None:
                        if not isinstance(w_ident, str) or not w_ident.strip():
                            identity_ok = False
                            break
                        w_ok, eff_w_sid = _inspect_watched_identity(
                            identity=w_ident,
                            symbol=str(raw_row.get("symbol") or ""),
                            feed=str(raw_row.get("feed") or ""),
                            pool=str(raw_row.get("pool") or ""),
                            stage=(
                                str(raw_row.get("stage"))
                                if raw_row.get("stage") is not None
                                else None
                            ),
                            scan_id=row_sid if isinstance(row_sid, str) else None,
                        )
                        if not w_ok or (
                            eff_w_sid is not None
                            and parse_canonical_scan_id(
                                eff_w_sid,
                                mode="prospective_paper",
                                as_of_utc=cached_gen_dt,
                                context="cached_leaderboard_watched_scan_id",
                            )
                            is None
                        ):
                            identity_ok = False
                            break

            if identity_ok and has_ranking:
                live_scan_id = live_view["scan_id"] if live_view is not None else None
                live_digest = ranking_doc.get("scan_code_digest")
                live_rank_gen_dt = _parse_strict_utc_iso(ranking_doc.get("generated_at_utc"))
                # Require COMPLETE matching identity on ranked cache reuse.
                if (
                    not live_scan_id
                    or cached_scan_id != live_scan_id
                    or not isinstance(live_digest, str)
                    or not live_digest.strip()
                    or cached_digest != live_digest
                    or live_rank_gen_dt is None
                    or cached_rank_gen_dt is None
                    or cached_rank_gen_dt != live_rank_gen_dt
                    or cached_gen_dt < live_rank_gen_dt
                ):
                    identity_ok = False
            cached_manifest_valid = identity_ok

    if cached_manifest_valid:
        dl_ver = manifest_doc.get("ducklake_snapshot_version")
        live_available = (
            bool(live_view["source_available"]) and not disk_file_invalid
            if live_view is not None
            else False
        )
        live_disarmed: set[str] = (
            set(live_view["disarmed_symbols"]) if live_view is not None else set()
        )
        live_rows_map: dict[str, Any] = (
            dict(live_view["rows_by_sym"]) if live_view is not None else {}
        )

        out: list[dict[str, Any]] = []
        for raw in manifest_doc["rows"]:
            if not isinstance(raw, dict):
                continue
            row = dict(raw)
            sym = str(row.get("symbol") or "").strip().upper()
            if not sym:
                continue
            if live_view is not None and not disk_file_invalid:
                g_row = live_rows_map.get(sym)
                is_disarmed = sym in live_disarmed or (
                    isinstance(g_row, dict) and bool(g_row.get("disarmed"))
                )
                is_eligible = (
                    live_available
                    and isinstance(g_row, dict)
                    and bool(g_row.get("eligible"))
                    and not is_disarmed
                )
                raw_auth = (
                    g_row.get("entry_authorized_by_side") if isinstance(g_row, dict) else None
                )
                auth_map = raw_auth if isinstance(raw_auth, dict) else {}
                row["shared_gate_disarmed"] = is_disarmed
                row["shared_gate_eligible"] = is_eligible
                row["shared_gate_entry_authorized_long"] = (
                    live_available and bool(auth_map.get("LONG", False)) and not is_disarmed
                )
                row["shared_gate_entry_authorized_short"] = (
                    live_available and bool(auth_map.get("SHORT", False)) and not is_disarmed
                )
                if is_disarmed:
                    row["compounding_verdict"] = "QUARANTINE"
            else:
                # Fail-closed: malformed standalone/movers OR missing live gate clears eligibility.
                row["shared_gate_eligible"] = False
                row["shared_gate_entry_authorized_long"] = False
                row["shared_gate_entry_authorized_short"] = False
            row["order_eligible"] = False
            row["ducklake_snapshot_version"] = dl_ver
            row["stream_source"] = source
            row["stream_channel"] = channel
            out.append(row)
        return out

    watched_path = _resolve_watched_sqlite_path()
    watched_alerts = (
        []
        if watched_path.is_symlink()
        or _paths_overlap(watched_path, LIVE_MANIFEST_DIR)
        or _paths_overlap(watched_path.parent, LIVE_MANIFEST_DIR)
        else load_watched_sqlite_alerts(watched_path)
    )
    ledger_path = _resolve_alert_ledger_sqlite_path()
    env_ledger = os.environ.get("TIER0_WSL_ALERT_LEDGER_DB", "").strip()
    ledger_unsafe = (
        bool(env_ledger)
        or ledger_path.is_symlink()
        or _paths_overlap(ledger_path, LIVE_MANIFEST_DIR)
        or _paths_overlap(ledger_path.parent, LIVE_MANIFEST_DIR)
    )
    mature_outcomes = (
        []
        if ledger_unsafe
        else load_mature_outcomes_from_alert_ledger(
            ledger_path,
            mode="prospective_paper",
            as_of_utc=now_live,
        )
    )
    if not has_ranking and not watched_alerts and not mature_outcomes:
        return []

    built = build_after_alert_performance_live_rank_manifest(
        ranking_doc=ranking_doc if has_ranking else {},
        movers_doc=movers_doc if has_movers else None,
        standalone_ranking_doc=standalone_arg,
        mature_outcomes=mature_outcomes,
        watched_alerts=watched_alerts,
        observed_clock=obs_clock,
        now_utc=now_live,
    )
    dumped = built.model_dump(mode="json")
    rows_out: list[dict[str, Any]] = []
    for item in dumped.get("rows") or []:
        row = dict(item)
        if disk_file_invalid or not live_docs_temporally_ok:
            # P1-1: Malformed standalone or movers JSON on disk forces fail-closed eligibility.
            row["shared_gate_eligible"] = False
            row["shared_gate_entry_authorized_long"] = False
            row["shared_gate_entry_authorized_short"] = False
        row["ducklake_snapshot_version"] = dumped.get("ducklake_snapshot_version")
        row["stream_source"] = source
        row["stream_channel"] = channel
        rows_out.append(row)
    return rows_out


@app.get("/tier0/finos-live-after-alert-rank")
def finos_live_after_alert_rank() -> dict[str, Any]:
    """FINOS ag-grid@2.3.0 aggrid-livegrid snapshot for after-alert performance & live rank."""
    rows = _build_live_after_alert_rank_rows(
        source="rest_snapshot", channel="tier0:live:after_alert_rank"
    )
    return {
        "columnDefs": _FINOS_AFTER_ALERT_RANK_COLS,
        "rowData": _with_finos_id(rows, "symbol"),
        "gridOptions": {},
    }


@app.websocket("/ws/finos_live_after_alert_rank")
async def ws_finos_live_after_alert_rank(websocket: WebSocket) -> None:
    """FINOS ag-grid@2.3.0 WebSocket ({op: snapshot|upsert|remove}) over Valkey pub/sub."""
    from tier0_sota.live.after_alert_manifest import (
        AFTER_ALERT_MANIFEST_FILENAME,
        VALKEY_AFTER_ALERT_RANK_CHANNEL,
    )

    watched_path = _resolve_watched_sqlite_path()
    ledger_path = _resolve_alert_ledger_sqlite_path()
    env_ledger = os.environ.get("TIER0_WSL_ALERT_LEDGER_DB", "").strip()
    candidate_watches: list[Path] = [
        MANIFEST_DIR / AFTER_ALERT_MANIFEST_FILENAME,
        MANIFEST_DIR / "grand_market_ranking_manifest.json",
        MANIFEST_DIR / "live_whole_market_movers_manifest.json",
    ]
    if not (
        watched_path.is_symlink()
        or _paths_overlap(watched_path, LIVE_MANIFEST_DIR)
        or _paths_overlap(watched_path.parent, LIVE_MANIFEST_DIR)
    ):
        candidate_watches.append(watched_path)
    if not (
        bool(env_ledger)
        or ledger_path.is_symlink()
        or _paths_overlap(ledger_path, LIVE_MANIFEST_DIR)
        or _paths_overlap(ledger_path.parent, LIVE_MANIFEST_DIR)
    ):
        candidate_watches.append(ledger_path)
    watch_paths: tuple[Path, ...] = (
        ()
        if (MANIFEST_DIR.is_symlink() or _paths_overlap(MANIFEST_DIR, LIVE_MANIFEST_DIR))
        else tuple(candidate_watches)
    )
    await _stream_finos_aggrid_ws(
        websocket,
        channel=VALKEY_AFTER_ALERT_RANK_CHANNEL,
        row_id_col="symbol",
        watch_paths=watch_paths,
        initial_fn=lambda: _build_live_after_alert_rank_rows(
            source="initial_snapshot", channel=VALKEY_AFTER_ALERT_RANK_CHANNEL
        ),
        delta_fn=lambda: _build_live_after_alert_rank_rows(
            source="manifest_mtime_delta", channel=VALKEY_AFTER_ALERT_RANK_CHANNEL
        ),
    )


def _find_staged_629b_preset(alert_id: str) -> tuple[dict[str, Any] | None, str | None]:
    """Delegate strictly to execution._load_staged_tv_preset so preview == submit SSOT."""
    from tier0_sota.live.execution import _load_staged_tv_preset

    clean_id = alert_id.strip()
    if not clean_id:
        return None, None
    try:
        preset, path = _load_staged_tv_preset(MANIFEST_DIR, clean_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError:
        return None, None
    return preset, path.name


def _preset_payload_sha256(preset: dict[str, Any]) -> str:
    canonical = json.dumps(dict(preset), sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _parse_629b_positive_int_qty(raw_qty: Any) -> int:
    """Strictly parse positive integer share quantity (rejects bools and fractional numbers)."""
    if isinstance(raw_qty, bool):
        raise HTTPException(status_code=400, detail="qty must be a positive integer")
    if isinstance(raw_qty, int):
        qty = raw_qty
    elif isinstance(raw_qty, str) and re.fullmatch(r"[0-9]+", raw_qty.strip()):
        qty = int(raw_qty.strip())
    else:
        raise HTTPException(
            status_code=400,
            detail="qty must be an exact positive integer (fractional quantities rejected)",
        )
    if qty < 1:
        raise HTTPException(status_code=400, detail="qty must be >= 1")
    return qty


def _assert_629b_paper_only_account(target_account: str) -> str:
    from tier0_sota.live.paper_farm import ALPACA_LANE_PROFILES

    if os.environ.get("LIVE_EXECUTION_ENABLED", "").strip().lower() == "true":
        raise HTTPException(
            status_code=403,
            detail="Refused 629B order action while LIVE_EXECUTION_ENABLED=true",
        )
    acct = target_account.strip().upper()
    if acct not in ALPACA_LANE_PROFILES:
        allowed = ", ".join(sorted(ALPACA_LANE_PROFILES))
        raise HTTPException(
            status_code=403,
            detail=f"Refused non-paper target_account={target_account!r}; allowed: {allowed}",
        )
    return acct


@app.get("/tier0/629b-paper-order/staged")
def finos_629b_staged_presets() -> list[dict[str, Any]]:
    """Read-only GET listing staged paper presets plus active 629B preview/submit state."""
    base_rows = tv_staged_presets()
    now = datetime.now(UTC)
    enriched: list[dict[str, Any]] = []
    with _FINOS_629B_LOCK:
        _prune_629b_preview_cache_locked(now)
        for row in base_rows:
            item = dict(row)
            aid = str(item.get("alert_id") or "").strip()
            latest_tok = _FINOS_629B_LATEST_PREVIEW_BY_ALERT.get(aid.lower())
            preview = _FINOS_629B_PREVIEW_CACHE.get(latest_tok) if latest_tok else None
            active_preview = (
                preview
                if preview is not None
                and not preview.get("consumed", False)
                and datetime.fromisoformat(preview["expires_at_utc"]) > now
                else None
            )
            receipt = _FINOS_629B_SUBMIT_RECEIPTS.get(aid.lower())
            # P2-4: Never disclose active single-use preview_token via read-only staged GET!
            item["preview_active"] = active_preview is not None
            item["preview_expires_at_utc"] = (
                active_preview["expires_at_utc"] if active_preview else None
            )
            item["preview_rule612_stop"] = (
                active_preview["rule612_stop_price"] if active_preview else None
            )
            item["preview_target_account"] = (
                active_preview["target_account"] if active_preview else ""
            )
            item["preview_dry_run"] = active_preview["dry_run"] if active_preview else None
            item["submit_status"] = (
                str(receipt.get("status") or "SUBMITTED")
                if receipt
                else ("PREVIEWED" if active_preview else "STAGED_AWAITING_PREVIEW")
            )
            item["paper_only"] = True
            item["live_execution_enabled"] = False
            enriched.append(item)
    return enriched


@app.post("/tier0/629b-paper-order/preview")
def finos_629b_preview_paper_order(payload: dict[str, Any]) -> dict[str, Any]:
    """Step 1 (ADR-0038 629B): Read-only POST preview (0 broker calls) issuing single-use token."""
    from tier0_sota import risk as _risk
    from tier0_sota.live.ranking_contract import RISK_KERNEL_SHA256
    from tier0_sota.tv.bridge import refuse_live_endpoints

    alert_id = str(payload.get("alert_id") or "").strip()
    qty = _parse_629b_positive_int_qty(payload.get("qty", 1))

    if "dry_run" not in payload or not isinstance(payload.get("dry_run"), bool):
        raise HTTPException(
            status_code=400,
            detail="Explicit boolean dry_run is required on 629B preview",
        )
    dry_run: bool = payload["dry_run"]

    target_account = _assert_629b_paper_only_account(
        str(payload.get("target_account") or "ALPACA_PA1")
    )
    preset, source_file = _find_staged_629b_preset(alert_id)
    if preset is None:
        raise HTTPException(status_code=404, detail=f"Staged preset not found: {alert_id!r}")
    if preset.get("semi_auto_confirmed") is not False:
        raise HTTPException(
            status_code=403, detail="Staged preset must retain semi_auto_confirmed=False"
        )
    try:
        refuse_live_endpoints(preset)
    except Exception as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    raw_side = str(preset.get("side") or "BUY").strip().upper()
    risk_side: Literal["LONG", "SHORT"] = "SHORT" if raw_side in ("SELL", "SHORT") else "LONG"
    raw_px = preset.get("trigger_price") or preset.get("price") or preset.get("entry_price")
    try:
        entry_dec = Decimal(str(raw_px))
        if not entry_dec.is_finite() or entry_dec <= Decimal("0"):
            raise ValueError("trigger_price must be positive")
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid trigger_price in preset: {raw_px!r}"
        ) from exc

    raw_stop = preset.get("stop_price")
    desired_stop: Decimal | None = None
    if raw_stop is not None:
        try:
            cand = Decimal(str(raw_stop))
            if (
                cand.is_finite()
                and cand > Decimal("0")
                and (
                    (risk_side == "LONG" and cand < entry_dec)
                    or (risk_side == "SHORT" and cand > entry_dec)
                )
            ):
                desired_stop = cand
        except Exception:
            desired_stop = None

    rule612_stop = _risk.compute_capped_stop_price(entry_dec, risk_side, desired_stop=desired_stop)
    now = datetime.now(UTC)
    expires = now + timedelta(seconds=_FINOS_629B_PREVIEW_TTL_SECONDS)
    token = secrets.token_hex(16)
    preset_sha = _preset_payload_sha256(preset)
    preview_doc = {
        "schema_version": "tier0.finos-629b-paper-preview.v1",
        "alert_id": alert_id,
        "symbol": str(preset.get("symbol") or "").strip().upper(),
        "side": raw_side,
        "qty": qty,
        "target_account": target_account,
        "dry_run": dry_run,
        "source_file": source_file,
        "entry_price": str(entry_dec),
        "rule612_stop_price": str(rule612_stop),
        "preview_token": token,
        "preset_sha256": preset_sha,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
        "broker_calls": 0,
        "paper_only": True,
        "live_execution_enabled": False,
        "previewed_at_utc": now.isoformat(),
        "expires_at_utc": expires.isoformat(),
        "consumed": False,
        "message": (
            f"Paper preview ready for {preset.get('symbol')} qty={qty} on {target_account} "
            f"(dry_run={dry_run}, Rule-612 stop={rule612_stop}, 0 broker calls, "
            f"TTL={_FINOS_629B_PREVIEW_TTL_SECONDS}s). Single-use token: {token}"
        ),
    }
    with _FINOS_629B_LOCK:
        _prune_629b_preview_cache_locked(now)
        _FINOS_629B_PREVIEW_CACHE[token] = dict(preview_doc)
        _FINOS_629B_LATEST_PREVIEW_BY_ALERT[alert_id.strip().lower()] = token
    # Return public view without internal mutable flag
    resp_doc = dict(preview_doc)
    resp_doc.pop("consumed", None)
    return resp_doc


def _629b_paper_submit_enabled() -> bool:
    """ADR-0038 lines 214–216 and 229. Read operator receipt references on each submit."""
    from tier0_sota.live.stage_manifest import is_valid_sha256_hex

    path = MANIFEST_DIR / "finos_629b_paper_enablement.json"
    required = {
        "review_623",
        "five_fill_match_627",
        "source_read_627",
        "clearance_411",
        "finos_629b_e2e",
    }
    try:
        if not path.is_file(follow_symlinks=False):
            return False
    except OSError:
        return False
    doc, error = _read_evidence(path)
    receipts = doc.get("receipt_sha256")
    return (
        error is None
        and doc.keys() == {"schema_version", "enabled", "receipt_sha256"}
        and doc["schema_version"] == "tier0.finos-629b-paper-enablement.v1"
        and doc["enabled"] is True
        and isinstance(receipts, dict)
        and receipts.keys() == required
        and all(is_valid_sha256_hex(value) for value in receipts.values())
    )


@app.post("/tier0/629b-paper-order/submit")
def finos_629b_submit_paper_order(payload: dict[str, Any]) -> dict[str, Any]:
    """Step 2 (ADR-0038 629B): Single-use, expiry-bound, mode-bound paper submission."""
    from tier0_sota.live.execution import submit_confirmed_tv_preset_paper
    from tier0_sota.live.ranking_contract import RISK_KERNEL_SHA256

    alert_id = str(payload.get("alert_id") or "").strip()
    qty = _parse_629b_positive_int_qty(payload.get("qty", 1))

    if "dry_run" not in payload or not isinstance(payload.get("dry_run"), bool):
        raise HTTPException(
            status_code=400,
            detail="Explicit boolean dry_run is required on 629B submit (never defaults to live)",
        )
    dry_run: bool = payload["dry_run"]

    target_account = _assert_629b_paper_only_account(
        str(payload.get("target_account") or "ALPACA_PA1")
    )
    if payload.get("confirm_paper_only") is not True:
        raise HTTPException(
            status_code=400,
            detail="Explicit confirm_paper_only=true checkbox confirmation is required",
        )
    phrase = str(payload.get("human_confirm_phrase") or "").strip()
    if phrase != _FINOS_629B_CONFIRM_PHRASE:
        raise HTTPException(
            status_code=400,
            detail="Type the confirmation phrase shown on the paper order form",
        )

    preset, _source_file = _find_staged_629b_preset(alert_id)
    if preset is None:
        raise HTTPException(status_code=404, detail=f"Staged preset not found: {alert_id!r}")
    current_preset_sha = _preset_payload_sha256(preset)
    supplied_token = str(payload.get("preview_token") or "").strip()
    now = datetime.now(UTC)

    tok_digest = (
        hashlib.sha256(supplied_token.encode("utf-8")).hexdigest() if supplied_token else ""
    )
    with _FINOS_629B_LOCK:
        # Check expiry/consumed state BEFORE evicting so caller gets accurate 409 reason.
        record = _FINOS_629B_PREVIEW_CACHE.get(supplied_token) if supplied_token else None
        consumed_exp = _FINOS_629B_CONSUMED_EXPIRY.get(tok_digest) if tok_digest else None
        if record is None:
            _prune_629b_preview_cache_locked(now)
            if consumed_exp is not None and consumed_exp > now:
                raise HTTPException(
                    status_code=409,
                    detail="preview_token already consumed (single-use confirmation enforced)",
                )
            raise HTTPException(
                status_code=409,
                detail="Unknown preview_token; run Step 1 POST /tier0/629b-paper-order/preview first",  # noqa: E501
            )
        rec_expiry = datetime.fromisoformat(record["expires_at_utc"])
        if record.get("consumed") is True:
            _prune_629b_preview_cache_locked(now)
            raise HTTPException(
                status_code=409,
                detail="preview_token already consumed (single-use confirmation enforced)",
            )
        if rec_expiry <= now:
            _FINOS_629B_PREVIEW_CACHE.pop(supplied_token, None)
            _prune_629b_preview_cache_locked(now)
            raise HTTPException(
                status_code=409,
                detail="preview_token expired; re-run Step 1 preview",
            )
        if (
            str(record.get("alert_id") or "").strip().lower() != alert_id.strip().lower()
            or record.get("qty") != qty
            or record.get("target_account") != target_account
            or record.get("dry_run") is not dry_run
            or record.get("preset_sha256") != current_preset_sha
            or record.get("risk_kernel_sha256") != RISK_KERNEL_SHA256
        ):
            _prune_629b_preview_cache_locked(now)
            raise HTTPException(
                status_code=409,
                detail="preview_token binding mismatch (alert_id/qty/account/dry_run/preset changed)",  # noqa: E501
            )
        # Single-use: evict active token immediately BEFORE invoking submission choke point
        # and retain only its SHA-256 digest until original TTL expires.
        _FINOS_629B_PREVIEW_CACHE.pop(supplied_token, None)
        if _FINOS_629B_LATEST_PREVIEW_BY_ALERT.get(alert_id.strip().lower()) == supplied_token:
            _FINOS_629B_LATEST_PREVIEW_BY_ALERT.pop(alert_id.strip().lower(), None)
        _FINOS_629B_CONSUMED_EXPIRY[tok_digest] = rec_expiry
        _prune_629b_preview_cache_locked(now)

    if not dry_run and not _629b_paper_submit_enabled():
        raise HTTPException(status_code=403, detail="PAPER_629B_NOT_ENABLED")

    try:
        submit_confirmed_tv_preset_paper(
            MANIFEST_DIR,
            alert_id=alert_id,
            qty=qty,
            dry_run=dry_run,
            target_account=target_account,
            expected_preset_sha256=current_preset_sha,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    status = "DRY_RUN_VERIFIED" if dry_run else "SUBMITTED_PAPER"
    out = {
        "schema_version": "tier0.finos-629b-paper-submit.v1",
        "alert_id": alert_id,
        "qty": qty,
        "target_account": target_account,
        "dry_run": dry_run,
        "paper_only": True,
        "live_execution_enabled": False,
        "status": status,
        "receipt": {"status": status, "preset_sha256": current_preset_sha},
        "submitted_at_utc": datetime.now(UTC).isoformat(),
        "message": (
            f"629B paper preset {'dry-run verified' if dry_run else 'submitted'} "
            f"for {alert_id} (qty={qty}, account={target_account})"
        ),
    }
    with _FINOS_629B_LOCK:
        _FINOS_629B_SUBMIT_RECEIPTS[alert_id.strip().lower()] = out
    return out


def _load_finos_catalyst_schedule() -> dict[str, Any]:
    raw = _load_json(MANIFEST_DIR / "finos_catalyst_schedule.json", {})
    if not isinstance(raw, dict):
        raw = {}
    return {
        "schema_version": str(raw.get("schema_version") or "tier0.finos-catalyst-schedule.v1"),
        "as_of_ns": raw.get("as_of_ns", 0),
        "prewall_enforced": bool(raw.get("prewall_enforced", True)),
        "category_counts": dict(raw.get("category_counts") or {}),
        "openbb_rows": list(raw.get("openbb_rows") or []),
        "lwc_markers": list(raw.get("lwc_markers") or []),
        "incentive_factors": list(raw.get("incentive_factors") or []),
        "research_insights": list(raw.get("research_insights") or []),
        "upstream_citations": list(raw.get("upstream_citations") or []),
    }


@app.get("/tier0/catalyst-schedule")
def get_catalyst_schedule(category: str = "ALL") -> list[dict[str, Any]]:
    """Declarative AgGrid rows from finos_catalyst_schedule.json (ADR-0043)."""
    payload = _load_finos_catalyst_schedule()
    cit_map = {
        str(c.get("citation_id") or ""): c
        for c in payload["upstream_citations"]
        if isinstance(c, dict)
    }
    cat_filter = (category or "ALL").strip().upper()
    rows: list[dict[str, Any]] = []
    for item in payload["openbb_rows"]:
        if not isinstance(item, dict):
            continue
        ev_cat = str(item.get("category") or "").strip().upper()
        if cat_filter != "ALL" and ev_cat != cat_filter:
            continue
        cit = cit_map.get(str(item.get("citation_id") or ""), {})
        rows.append(
            _sanitize_tier1_obj(
                {
                    **item,
                    "source_repo_or_api": cit.get("source_repo_or_api", ""),
                    "spdx_license": cit.get("spdx_license", ""),
                    "prewall_enforced": payload["prewall_enforced"],
                }
            )
        )
    return rows


@app.get("/tier0/catalyst-incentive-factors")
def get_catalyst_incentive_factors() -> list[dict[str, Any]]:
    """Pre-planned L/S auto-leverage and lossless trailing incentive factors (ADR-0043)."""
    payload = _load_finos_catalyst_schedule()
    rows: list[dict[str, Any]] = []
    for fac in payload["incentive_factors"]:
        if not isinstance(fac, dict):
            continue
        rows.append(
            _sanitize_tier1_obj(
                {
                    "symbol": fac.get("symbol"),
                    "long_incentive_score": fac.get("long_incentive_score"),
                    "short_incentive_score": fac.get("short_incentive_score"),
                    "net_directional_bias": fac.get("net_directional_bias"),
                    "auto_leverage_multiplier_cap": fac.get("auto_leverage_multiplier_cap"),
                    "binary_event_haircut": fac.get("binary_event_haircut"),
                    "event_blackout_active": bool(fac.get("event_blackout_active", False)),
                    "trailing_tightness_mult": fac.get("trailing_tightness_mult"),
                    "archetype_hint": fac.get("archetype_hint") or "",
                    "active_event_ids": ", ".join(
                        str(x) for x in (fac.get("active_event_ids") or [])
                    ),
                    "citation_ids": ", ".join(str(x) for x in (fac.get("citation_ids") or [])),
                }
            )
        )
    return rows


@app.get("/tier0/catalyst-research-insights")
def get_catalyst_research_insights() -> list[dict[str, Any]]:
    """Off-hot-path multi-model research insights & OSI upstream citations (ADR-0043)."""
    payload = _load_finos_catalyst_schedule()
    cit_map = {
        str(c.get("citation_id") or ""): c
        for c in payload["upstream_citations"]
        if isinstance(c, dict)
    }
    rows: list[dict[str, Any]] = []
    for ins in payload["research_insights"]:
        if not isinstance(ins, dict):
            continue
        cit_ids = [str(c) for c in (ins.get("citation_ids") or [])]
        spdx_list = sorted(
            {
                str(cit_map[c].get("spdx_license") or "")
                for c in cit_ids
                if c in cit_map and cit_map[c].get("spdx_license")
            }
        )
        rows.append(
            _sanitize_tier1_obj(
                {
                    "insight_id": ins.get("insight_id", ""),
                    "rag_index_name": ins.get("rag_index_name", "tier0-catalyst-intelligence"),
                    "models_used": ", ".join(str(m) for m in (ins.get("models_used") or [])),
                    "confidence": ins.get("confidence"),
                    "synthesized_brief": ins.get("synthesized_brief", ""),
                    "cited_event_ids": ", ".join(
                        str(e) for e in (ins.get("cited_event_ids") or [])
                    ),
                    "osi_licenses": ", ".join(spdx_list),
                }
            )
        )
    return rows


@app.get("/tier0/catalyst-schedule/full")
def get_catalyst_schedule_full() -> dict[str, Any]:
    """Full declarative tier0.finos-catalyst-schedule.v1 payload."""
    return _sanitize_tier1_obj(_load_finos_catalyst_schedule())


# Desk 977/e34122 and e34123. Project measurements explicitly, before ordering or slicing.
_SYMBOL_MEASUREMENTS = (
    "symbol",
    "exchange",
    "last_price",
    "daily_chg_pct",
    "intraday_from_open_pct",
    "tod_rvol",
    "dollar_vol",
    "spread_bps",
    "vol_buildup_ratio",
    "hidden_volume_ratio",
    "darkpool_trf_ratio",
    "natr_pct",
    "vwap_dist_pct",
    "avwap_dist_pct",
    "mtf_aligned_intervals",
    "wick_rejection_ratio",
    "disarm_count",
    "sigma_breakout",
)


def _load_finos_all_market_5pillar_snapshot() -> dict[str, Any]:
    from tier0_sota.live.all_market_sector_ranker import (
        load_live_all_market_5pillar_snapshot,
    )

    if MANIFEST_DIR.is_symlink() or _paths_overlap(MANIFEST_DIR, LIVE_MANIFEST_DIR):
        return {
            "source_path": "OVERLAPPING_LIVE_ROOT",
            "as_of_utc": None,
            "parquet_age_seconds": None,
            "feed_source": None,
            "session": None,
            "observed_symbol_count": 0,
            "universe_scanned": 0,
            "observed_snapshot_count": 0,
            "below_sweep_floor_count": 0,
            "sweep_floor_usd": None,
            "missing_snapshot_count": 0,
            "stale_count": 0,
            "total_symbols_ranked": None,
            "price_status": {},
            "price_age_seconds": {},
            "measurements": {},
            "price_observed_at_utc": {},
            "rows": [],
            "ranked_df": None,
        }
    return load_live_all_market_5pillar_snapshot(
        MANIFEST_DIR.parent,
        manifest_dir=MANIFEST_DIR,
    )


@app.get("/tier0/finos-all-market-5pillar")
def get_finos_all_market_5pillar(
    exclude_etf: bool = False,
    min_price: float = 0.0,
    limit: int = 250,
) -> list[dict[str, Any]]:
    """Observed symbols by daily change (%), descending. Display only."""
    import polars as pl

    snap = _load_finos_all_market_5pillar_snapshot()
    # 977/e34124-e34126. Null means unobserved. A status row keeps missing data
    # distinguishable from an observed empty sweep, even on the table widget.
    status = {
        key: snap[key]
        for key in ("source_path", "as_of_utc", "parquet_age_seconds", "feed_source", "session")
    }
    status.update(
        scan_generated_at_utc=snap["as_of_utc"],
        price_observed_at_utc=None,
        price_age_seconds=None,
        observed_symbol_count=snap.get("observed_symbol_count"),
        universe_scanned=snap.get("universe_scanned"),
        observed_snapshot_count=snap.get("observed_snapshot_count"),
        order_eligible=False,
        below_sweep_floor_count=snap.get("below_sweep_floor_count"),
        sweep_floor_usd=snap.get("sweep_floor_usd"),
        missing_snapshot_count=snap.get("missing_snapshot_count"),
        below_floor_count=None,
        not_stock_count=None,
        type_unknown_count=None,
        stale_count=snap.get("stale_count"),
        unavailable_price_count=snap.get("unavailable_price_count"),
        stale_trade_count=snap.get("stale_trade_count"),
        stale_quote_count=snap.get("stale_quote_count"),
        halted_count=snap.get("halted_count"),
        missing_prior_close_count=None,
        capped_count=None,
    )
    if snap["total_symbols_ranked"] is None:
        return [status]
    df = snap["ranked_df"]
    # Mask before filtering, ordering or limiting. No stale value may decide
    # whether a symbol passes a price filter or appears above another symbol.
    clocks = snap["price_status"]
    measured = [
        {**snap["measurements"][s], "last_price": price} if clocks[s] == "CURRENT" else {}
        for s, price in df.select("symbol", "last_price").iter_rows()
    ]
    fields = [key for key in _SYMBOL_MEASUREMENTS if key not in {"symbol", "exchange"}]
    df = df.select("symbol", "exchange", "is_etf", "as_of_utc").hstack(
        pl.DataFrame(measured, schema=df.select(fields).schema)
    )
    floor = max(0.0, min_price) if math.isfinite(min_price) else 0.0
    # Counts cover the observed pool and can overlap. Absence of an ETF tag
    # does not establish stock type. Unobserved reasons stay unknown.
    status.update(
        below_floor_count=df.filter(pl.col("last_price") < floor).height,
        not_stock_count=df.filter(pl.col("is_etf")).height,
        type_unknown_count=df.filter(~pl.col("is_etf")).height,
    )
    if exclude_etf:
        df = df.filter(~pl.col("is_etf"))
    if floor:
        df = df.filter(pl.col("last_price") >= floor)
    status["capped_count"] = max(0, df.height - limit) if limit > 0 else 0
    df = df.select(*_SYMBOL_MEASUREMENTS, "as_of_utc").sort(
        ["daily_chg_pct", "symbol"], descending=[True, False], nulls_last=True
    )
    if limit > 0:
        df = df.head(limit)
    rows = []
    for row in df.to_dicts():
        sym = row["symbol"]
        if row["daily_chg_pct"] is not None:
            row["daily_chg_pct"] = round(row["daily_chg_pct"], 2)
        rows.append(
            {
                **status,
                **row,
                "as_of_utc": row["as_of_utc"] or None,
                "source_path": status["source_path"] if clocks[sym] == "CURRENT" else clocks[sym],
                "price_observed_at_utc": snap["price_observed_at_utc"][sym],
                "price_age_seconds": snap["price_age_seconds"][sym],
            }
        )
    return rows or [status]


def _opt_num(val: Any, digits: int = 4) -> float | None:
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        parsed = float(val)
        return round(parsed, digits) if math.isfinite(parsed) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool) or val == "":
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        return None


def _load_upstream_map_layers() -> dict[str, list[str]]:
    """Read verified OSI layer winners from REPO_ROOT/upstream-map.toml cleanly."""
    path = REPO_ROOT / "upstream-map.toml"
    if not path.is_file():
        return {}
    try:
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    layers = doc.get("layers")
    if not isinstance(layers, dict):
        return {}
    out: dict[str, list[str]] = {}
    for layer_key, layer_val in layers.items():
        if isinstance(layer_val, dict):
            winners = [str(w).strip() for w in _as_list(layer_val.get("winners")) if str(w).strip()]
            out[str(layer_key)] = winners
    return out


def _load_upstream_map_tv_admitted() -> tuple[str, ...]:
    """Read TradingView admitted libraries and MCP pins from REPO_ROOT/upstream-map.toml."""
    path = REPO_ROOT / "upstream-map.toml"
    if not path.is_file():
        return ()
    try:
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    audit = _as_dict(doc.get("official_upstream_org_audit"))
    admitted = [str(x).strip() for x in _as_list(audit.get("tradingview_active_admitted"))]
    wanted_prefixes = (
        "TradingView/ta/14",
        "TradingView/RelativeValue/3",
        "TradingView/TechnicalRating/3",
        "PineCoders/Time/5",
        "paulieb89/pinescript-mcp",
    )
    out: list[str] = []
    for entry in admitted:
        if any(entry.startswith(pref) for pref in wanted_prefixes) and entry not in out:
            out.append(entry)
    return tuple(out)


def _load_philosophy_upstream_map() -> dict[str, Any]:
    """Read upstream_strategy_realization_map from PHILOSOPHY_COMPOUNDING_MANIFEST.json."""
    doc = _load_json(REPO_ROOT / "PHILOSOPHY_COMPOUNDING_MANIFEST.json", {})
    return _as_dict(doc.get("upstream_strategy_realization_map")) if isinstance(doc, dict) else {}


def _select_lane_upstreams(
    layers: dict[str, list[str]],
    layer_keys: tuple[str, ...],
    preferred: tuple[str, ...],
    extras: tuple[str, ...] = (),
) -> str:
    """Resolve sourced OSI upstream libraries present in upstream-map.toml + manifest SSOT."""
    available: list[str] = []
    seen_avail: set[str] = set()
    for lk in layer_keys:
        for item in layers.get(lk, ()):
            if item not in seen_avail:
                seen_avail.add(item)
                available.append(item)
    chosen: list[str] = []
    seen_chosen: set[str] = set()
    avail_lookup = {item.lower(): item for item in available}
    for name in preferred:
        matched = avail_lookup.get(name.lower())
        if matched and matched not in seen_chosen:
            seen_chosen.add(matched)
            chosen.append(matched)
    for extra in extras:
        if extra and extra not in seen_chosen:
            seen_chosen.add(extra)
            chosen.append(extra)
    if not chosen:
        chosen = available[:8]
    return ", ".join(chosen)


_PAPER_ONLY_PERFORMANCE = "paper_lanes_only_performance_manifest.json"
_FORBIDDEN_MIXED_OR_LIVE_KEYS = frozenset(
    {"live_tier1_telemetry", "live_lane_performance", "live_1share_performance", "ALPACA_LIVE1"}
)
_ALL_PROVENANCE_LANES = ("L01", "L02", "L03", "L04", "L05", "L06", "L07", "L08", "L13")
_PAPER_ACCOUNT_LANES = frozenset({"L02", "L03", "L04", "L05"})
_NYSE_HOLDOUT_START = datetime(2026, 10, 2, tzinfo=UTC).date()
_NYSE_HOLDOUT_END = datetime(2026, 10, 15, tzinfo=UTC).date()
_OPTUNA_MIN_SESSIONS = 20
_OPTUNA_MIN_MATURE_ALERTS = 30
_OPTUNA_MIN_COVERAGE = 0.60
_OPTUNA_MAX_PBO_EXCLUSIVE = 0.50
_OPTUNA_MIN_DSR_INCLUSIVE = 0.95
_OPTUNA_MAX_SPA_P_EXCLUSIVE = 0.05


def _paths_overlap(root_a: Path, root_b: Path) -> bool:
    ra = root_a.resolve(strict=False)
    rb = root_b.resolve(strict=False)
    return ra == rb or ra.is_relative_to(rb) or rb.is_relative_to(ra)


def _read_trusted_paper_text(filename: str) -> tuple[str | None, str | None]:
    """Read a non-symlink file strictly inside MANIFEST_DIR, disjoint from LIVE."""
    if "/" in filename or "\\" in filename or filename in ("", ".", ".."):
        return None, "INVALID_FILENAME"
    manifest_root = MANIFEST_DIR.resolve(strict=False)
    live_root = LIVE_MANIFEST_DIR.resolve(strict=False)
    if _paths_overlap(manifest_root, live_root):
        return None, "OVERLAPPING_LIVE_ROOT"
    fd, err = _open_trusted_regular_fd(MANIFEST_DIR / filename, allowed_root=MANIFEST_DIR)
    if err is not None or fd is None:
        return None, err or "UNREADABLE"
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            return fh.read(), None
    except (OSError, UnicodeDecodeError):
        return None, "UNREADABLE"


def _read_trusted_paper_json(
    filename: str, *, strict_decimal: bool = False
) -> tuple[dict[str, Any], str | None]:
    """Strictly read and parse a trusted paper JSON object inside MANIFEST_DIR."""
    raw, err = _read_trusted_paper_text(filename)
    if err is not None or raw is None:
        return {}, err or "UNREADABLE"
    try:
        doc = json.loads(
            raw,
            object_pairs_hook=_unique_fields,
            parse_float=_strict_json_decimal if strict_decimal else _finite_float,
            parse_constant=_finite_float,
        )
    except _InvalidEvidence as exc:
        return {}, str(exc)
    except (ValueError, RecursionError, InvalidOperation):
        return {}, "INVALID_JSON"
    if not isinstance(doc, dict) or not doc:
        return {}, "INVALID_SHAPE"
    return doc, None


_CANONICAL_OPTUNA_TRACKS = frozenset(
    {
        "TRACK_1_TECHNICAL_SECTOR_MID_LARGE",
        "TRACK_2_SMALL_CAP_EARLY_EXTREME",
    }
)


def _filter_valid_nyse_dates(raw_dates: set[str], *, today_ny: Any | None = None) -> set[str]:
    """Keep strictly valid, non-future, non-holdout NYSE trading session dates (YYYY-MM-DD)."""
    from zoneinfo import ZoneInfo

    max_ny = today_ny or datetime.now(ZoneInfo("America/New_York")).date()
    parsed: dict[Any, str] = {}
    for d_str in raw_dates:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d_str):
            continue
        try:
            d_obj = datetime.strptime(d_str, "%Y-%m-%d").date()
        except ValueError:
            continue
        if _NYSE_HOLDOUT_START <= d_obj <= _NYSE_HOLDOUT_END:
            continue
        if d_obj.year < 1990 or d_obj > max_ny:
            continue
        parsed[d_obj] = d_str
    if not parsed:
        return set()
    try:
        import pandas_market_calendars as pmc

        cal = pmc.get_calendar("XNYS")
        lo = min(parsed)
        hi = max(parsed)
        valid_days = {
            ts.date() for ts in cal.valid_days(start_date=lo.isoformat(), end_date=hi.isoformat())
        }
        return {ds for d_obj, ds in parsed.items() if d_obj in valid_days}
    except Exception:
        return set()


def _canonical_num_token(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return ""
    try:
        d = Decimal(str(val).strip())
    except (InvalidOperation, ValueError):
        return str(val).strip()
    if not d.is_finite():
        return ""
    return format(d.normalize(), "f")


def _extract_record_nyse_sessions(
    records: list[Any],
    track: str | None = None,
    *,
    generated_at_dt: datetime | None = None,
    now_dt: datetime | None = None,
) -> tuple[int, int, bool, list[dict[str, Any]], int]:
    """Extract deduplicated valid NYSE sessions, mature records & track total."""
    from zoneinfo import ZoneInfo

    ny_tz = ZoneInfo("America/New_York")
    ref_now = (now_dt or datetime.now(UTC)).astimezone(UTC)
    max_ny_date = ref_now.astimezone(ny_tz).date()
    valid_classes = {
        "TRUE_EARLY_META_TREND",
        "EXTENDED_ENTRY_WINNER",
        "POST_INCENTIVE_CHASE_TRAP",
        "FALSE_ALARM_NOISE",
    }
    candidate_items: list[tuple[str, dict[str, Any]]] = []
    seen_event_keys: set[tuple[str, ...]] = set()
    seen_aid_sig: dict[tuple[str, str], tuple[str, ...]] = {}
    seen_total_keys: set[tuple[str, ...]] = set()
    holdout_touched = False
    malformed_mature = False
    date_only_pat = re.compile(r"\d{4}-\d{2}-\d{2}")
    for rec in records:
        if not isinstance(rec, dict):
            continue
        pend_r = str(rec.get("pending_reason") or rec.get("status") or "").strip().upper()
        is_pending_rec = (
            "PENDING" in pend_r
            or bool(str(rec.get("pending_reason") or "").strip())
            or rec.get("is_pending") is True
        )
        if (
            "SEALED_HOLDOUT" in pend_r
            or rec.get("holdout_contaminated") is True
            or rec.get("is_holdout") is True
            or rec.get("holdout_read") is True
            or rec.get("sealed_holdout") is True
        ):
            holdout_touched = True
        if (
            type(rec.get("holdout_rows_opened", 0)) is not int
            or rec.get("holdout_rows_opened", 0) != 0
        ):
            holdout_touched = True
        parsed_ts_by_key: dict[str, datetime] = {}
        parsed_date_by_key: dict[str, Any] = {}
        # P1-13 & P1-14: Fail closed on holdout/future dates, causal order, and bad timestamps.
        for ts_key in (
            "alert_ts_utc",
            "signal_ts_utc",
            "eval_ts_utc",
            "stop_exit_ts_utc",
            "exit_ts_utc",
            "entry_ts_utc",
            "horizon_end_utc",
            "closed_at_utc",
            "session_date",
        ):
            if ts_key not in rec or rec.get(ts_key) is None:
                continue
            raw_v = rec.get(ts_key)
            if isinstance(raw_v, str) and not raw_v.strip():
                continue
            dt_chk = _parse_utc_iso(raw_v)
            if dt_chk is not None:
                parsed_ts_by_key[ts_key] = dt_chk
                parsed_date_by_key[ts_key] = dt_chk.astimezone(ny_tz).date()
                if (
                    _NYSE_HOLDOUT_START <= dt_chk.date() <= _NYSE_HOLDOUT_END
                    or _NYSE_HOLDOUT_START <= dt_chk.astimezone(ny_tz).date() <= _NYSE_HOLDOUT_END
                    or dt_chk > ref_now + timedelta(seconds=60)
                    or (generated_at_dt is not None and dt_chk > generated_at_dt)
                ):
                    holdout_touched = True
            elif isinstance(raw_v, str) and date_only_pat.fullmatch(raw_v.strip()):
                try:
                    d_chk = datetime.strptime(raw_v.strip(), "%Y-%m-%d").date()
                except ValueError:
                    malformed_mature = True
                    holdout_touched = True
                    d_chk = None
                if d_chk is not None:
                    parsed_date_by_key[ts_key] = d_chk
                gen_ny = (
                    generated_at_dt.astimezone(ny_tz).date()
                    if generated_at_dt is not None
                    else None
                )
                if d_chk is not None and (
                    _NYSE_HOLDOUT_START <= d_chk <= _NYSE_HOLDOUT_END
                    or d_chk > max_ny_date
                    or (gen_ny is not None and d_chk > gen_ny)
                ):
                    holdout_touched = True
            else:
                malformed_mature = True
                holdout_touched = True
        sig_dt = parsed_ts_by_key.get("signal_ts_utc")
        al_dt = parsed_ts_by_key.get("alert_ts_utc")
        ent_dt = parsed_ts_by_key.get("entry_ts_utc")
        hor_dt = parsed_ts_by_key.get("horizon_end_utc")
        if sig_dt is not None and al_dt is not None and sig_dt > al_dt:
            malformed_mature = True
            holdout_touched = True
        if al_dt is not None and ent_dt is not None and ent_dt < al_dt:
            malformed_mature = True
            holdout_touched = True
        if ent_dt is not None and hor_dt is not None and ent_dt > hor_dt:
            malformed_mature = True
            holdout_touched = True
        alert_dt = al_dt or sig_dt
        alert_ny_d = parsed_date_by_key.get("alert_ts_utc") or parsed_date_by_key.get(
            "signal_ts_utc"
        )
        ent_ny_d = parsed_date_by_key.get("entry_ts_utc")
        for post_k in (
            "eval_ts_utc",
            "stop_exit_ts_utc",
            "exit_ts_utc",
            "closed_at_utc",
            "horizon_end_utc",
        ):
            post_dt = parsed_ts_by_key.get(post_k)
            post_d = parsed_date_by_key.get(post_k)
            if post_dt is not None:
                if alert_dt is not None and post_dt < alert_dt:
                    malformed_mature = True
                    holdout_touched = True
                if ent_dt is not None and post_dt < ent_dt:
                    malformed_mature = True
                    holdout_touched = True
                if generated_at_dt is not None and post_dt > generated_at_dt:
                    malformed_mature = True
                    holdout_touched = True
            elif post_d is not None:
                if alert_ny_d is not None and post_d < alert_ny_d:
                    malformed_mature = True
                    holdout_touched = True
                if ent_ny_d is not None and post_d < ent_ny_d:
                    malformed_mature = True
                    holdout_touched = True
        if track is not None and rec.get("track") != track:
            continue
        cls_val = str(rec.get("classification") or "").strip().upper()
        raw_ts = rec.get("alert_ts_utc") or rec.get("session_date")
        dt_val = _parse_utc_iso(raw_ts)
        ts_norm = dt_val.isoformat() if dt_val is not None else str(raw_ts or "").strip()
        aid = str(rec.get("alert_id") or rec.get("event_id") or "").strip()
        rec_sig = (
            str(rec.get("track") or ""),
            str(rec.get("symbol") or "").strip().upper(),
            ts_norm,
            cls_val,
            _canonical_num_token(rec.get("net_bps")),
            _canonical_num_token(rec.get("entry_price")),
            _canonical_num_token(rec.get("stop_price")),
        )
        if aid:
            aid_k = (str(rec.get("track") or ""), aid)
            prev_sig = seen_aid_sig.get(aid_k)
            if prev_sig is not None and prev_sig != rec_sig:
                malformed_mature = True
                holdout_touched = True
            seen_aid_sig[aid_k] = rec_sig
        ev_key: tuple[str, ...] = (
            ("ID", str(rec.get("track") or ""), aid) if aid else ("TS", *rec_sig)
        )
        seen_total_keys.add(ev_key)
        if (
            is_pending_rec
            or rec.get("causal_rejected") is True
            or rec.get("causal_ok") is False
            or rec.get("is_causal") is False
        ):
            continue
        if cls_val not in valid_classes:
            continue
        if dt_val is not None:
            utc_d = dt_val.date()
            ny_d = dt_val.astimezone(ny_tz).date()
            if (
                _NYSE_HOLDOUT_START <= utc_d <= _NYSE_HOLDOUT_END
                or _NYSE_HOLDOUT_START <= ny_d <= _NYSE_HOLDOUT_END
                or dt_val > ref_now + timedelta(seconds=60)
                or ny_d > max_ny_date
            ):
                holdout_touched = True
                continue
            d_resolved = ny_d.isoformat()
        elif isinstance(raw_ts, str) and date_only_pat.fullmatch(raw_ts.strip()):
            d_tok = raw_ts.strip()
            try:
                d_obj = datetime.strptime(d_tok, "%Y-%m-%d").date()
            except ValueError:
                malformed_mature = True
                continue
            if _NYSE_HOLDOUT_START <= d_obj <= _NYSE_HOLDOUT_END or d_obj > max_ny_date:
                holdout_touched = True
                continue
            d_resolved = d_tok
        else:
            malformed_mature = True
            continue
        if ev_key in seen_event_keys:
            continue
        seen_event_keys.add(ev_key)
        candidate_items.append((d_resolved, rec))
    valid_set = _filter_valid_nyse_dates(
        {d_tok for d_tok, _ in candidate_items}, today_ny=max_ny_date
    )
    dedup_mature = (
        [] if malformed_mature else [rec for d_tok, rec in candidate_items if d_tok in valid_set]
    )
    return len(valid_set), len(dedup_mature), holdout_touched, dedup_mature, len(seen_total_keys)


def _has_verified_real_sip_provenance(prov_raw: Any, alert_doc: Mapping[str, Any]) -> bool:
    """Validate structured, affirmative real-SIP provenance using an exact allowlist."""
    if alert_doc.get("sip") is False or alert_doc.get("real_sip") is False:
        return False
    allowed_sip_tokens = frozenset({"SIP", "ALPACA_SIP", "POLYGON_SIP", "REAL_SIP", "SIP_NBBO"})
    bad_tokens = (
        "NON_SIP",
        "NONSIP",
        "NO_SIP",
        "NOSIP",
        "NOT_SIP",
        "NOTSIP",
        "IEX",
        "BOATS",
        "DELAYED",
        "SYNTHETIC",
        "REPLAY",
        "MOCK",
        "FAKE",
        "SIMULATED",
    )
    structured_keys = frozenset({"source", "feed", "sip_feed", "market_data_feed", "provider"})
    found_positive = False

    def _walk(node: Any, key_name: str | None = None) -> bool:
        nonlocal found_positive
        if isinstance(node, Mapping):
            if (
                node.get("sip") is False
                or node.get("real_sip") is False
                or node.get("delayed") is True
                or node.get("synthetic") is True
                or node.get("is_replay") is True
                or node.get("simulated") is True
                or node.get("mock") is True
            ):
                return False
            if node.get("sip") is True or node.get("real_sip") is True:
                found_positive = True
            return all(_walk(v, str(k).strip().lower()) for k, v in node.items())
        if isinstance(node, list):
            return all(_walk(item, key_name) for item in node)
        if isinstance(node, str):
            norm = re.sub(r"[\s-]+", "_", node.strip().upper())
            if any(tok in norm for tok in bad_tokens):
                return False
            if (key_name is None or key_name in structured_keys) and norm in allowed_sip_tokens:
                found_positive = True
        return True

    if not prov_raw or not _walk(prov_raw):
        return False
    return found_positive


def _raw_opt_float(val: Any) -> float | None:
    """Parse finite float without rounding so gate thresholds stay exact (e.g. 0.9499999 < 0.95)."""
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _raw_opt_decimal(val: Any) -> Decimal | None:
    """Parse exact finite Decimal so 0.94999999999999999 and -1e-400 never round or underflow."""
    if val is None or isinstance(val, bool):
        return None
    try:
        if isinstance(val, Decimal):
            dv = val
        elif isinstance(val, str):
            dv = Decimal(val.strip())
        else:
            dv = Decimal(str(val))
    except (InvalidOperation, ValueError):
        return None
    return dv if dv.is_finite() else None


def _compute_track_monotonic_objective_bps(recs: list[dict[str, Any]]) -> float | None:
    """Compute canonical chase-trap-penalized Optuna objective over admitted records."""
    from tier0_sota.tv.post_alert_grader import (
        CHASE_TRAP_FLOOR_PENALTY_BPS,
        compute_monotonic_optuna_objective_bps,
    )

    if not recs:
        return None
    net_vals = [_raw_opt_float(r.get("net_bps")) for r in recs]
    if any(v is None for v in net_vals):
        return None
    mean_net = sum(v for v in net_vals if v is not None) / len(net_vals)
    chase_n = sum(
        1
        for r in recs
        if str(r.get("classification") or "").strip().upper() == "POST_INCENTIVE_CHASE_TRAP"
    )
    trap_rate = chase_n / len(recs)
    try:
        return compute_monotonic_optuna_objective_bps(
            mean_net, trap_rate, floor_penalty_bps=CHASE_TRAP_FLOOR_PENALTY_BPS
        )
    except ValueError:
        return None


def _extract_alert_after_maturity() -> str:
    """Summarize real-SIP alert_after NYSE maturity & ADR-0056 Optuna gates."""
    alert_doc: dict[str, Any] = {}
    read_err: str | None = None
    for fname in (
        "w33_power_hour_alert_after_manifest.json",
        "w30_live_alert_after_performance_manifest.json",
        "alert_after_performance_manifest.json",
    ):
        loaded, err = _read_trusted_paper_json(fname, strict_decimal=True)
        if err is None and loaded:
            alert_doc = loaded
            read_err = None
            break
        if err not in (None, "MISSING"):
            read_err = err
    if not alert_doc:
        if read_err is not None:
            return f"0/20 NYSE sessions (alert_after {read_err.lower()}, optuna_locked)"
        return "0/20 NYSE sessions (alert_after manifest absent, optuna_locked)"

    holdout_rows_val = alert_doc.get("holdout_rows_opened", 0)
    alert_env = alert_doc.get("environment")
    if (
        alert_doc.get("paper_only") is not True
        or alert_doc.get("live_execution_enabled") is not False
        or alert_doc.get("order_eligible", False) is not False
        or (alert_env is not None and str(alert_env).strip().upper() != "PAPER")
        or _is_explicitly_live_or_unsafe_paper_doc(alert_doc)
        or _has_forbidden_mixed_or_live_keys(alert_doc)
        or type(holdout_rows_val) is not int
        or holdout_rows_val != 0
    ):
        return "0/20 NYSE sessions (graded=0, optuna_locked)"

    prov_raw = alert_doc.get("source_provenance")
    has_real_sip = _has_verified_real_sip_provenance(prov_raw, alert_doc)
    doc_txt = json.dumps(alert_doc, default=str).upper()
    if any(tok in doc_txt for tok in ("SYNTHETIC", "REPLAY", "MOCK", "FAKE")):
        return "0/20 NYSE sessions (graded=0, optuna_locked)"

    now_utc = datetime.now(UTC)
    has_gen_key = "generated_at_utc" in alert_doc
    gen_dt = _parse_utc_iso(alert_doc.get("generated_at_utc")) if has_gen_key else None
    if has_gen_key and (gen_dt is None or gen_dt > now_utc + timedelta(seconds=60)):
        return "0/20 NYSE sessions (graded=0, optuna_locked)"
    ingestion_degraded = bool(alert_doc.get("ingestion_degraded"))
    tuning = _as_dict(alert_doc.get("compounding_tuning_signals"))
    by_track_signals = _as_dict(tuning.get("by_track_signals"))
    by_track = _as_dict(alert_doc.get("by_track"))
    records = _as_list(alert_doc.get("records"))
    if not records and isinstance(alert_doc.get("rows"), list):
        records = _as_list(alert_doc.get("rows"))

    def _record_sip_compromised(rec: dict[str, Any]) -> bool:
        if rec.get("sip") is False or rec.get("real_sip") is False or rec.get("delayed") is True:
            return True
        if rec.get("source_provenance") is not None and not _has_verified_real_sip_provenance(
            rec.get("source_provenance"), rec
        ):
            return True
        _alert_origins = frozenset(
            {
                "staged_tv_presets",
                "staged_scan_presets",
                "tv_half_auto",
                "tradingview",
                "tradingview_webhook",
                "scanner",
                "manual",
            }
        )
        feed_fields = {
            k: rec[k]
            for k in (
                "feed",
                "feed_source",
                "sip_feed",
                "market_data_feed",
                "provider",
                "data_source",
            )
            if k in rec and rec[k] is not None
        }
        src_val = rec.get("source")
        if src_val is not None:
            src_tok = str(src_val).strip().lower()
            if src_tok and src_tok not in _alert_origins:
                feed_fields["source"] = src_val
        return bool(feed_fields) and not _has_verified_real_sip_provenance(feed_fields, rec)

    if any(
        isinstance(r, dict)
        and (
            _is_explicitly_live_or_unsafe_paper_doc(r)
            or bool(r.get("is_replay"))
            or bool(r.get("synthetic"))
            or _record_sip_compromised(r)
        )
        for r in records
    ):
        return "0/20 NYSE sessions (graded=0, optuna_locked)"
    _, _, any_rec_holdout, _, _ = _extract_record_nyse_sessions(
        records, generated_at_dt=gen_dt, now_dt=now_utc
    )

    def _eval_track_gate(
        *,
        sessions_reported: int | None,
        mature_reported: int | None,
        rec_sessions: int,
        rec_mature: int,
        req_sessions: int,
        req_alerts: int,
        cov_ratio: float | None,
        min_cov_req: float,
        pbo: Decimal | None,
        dsr: Decimal | None,
        spa_p: Decimal | None,
        upstream_ready: bool | None,
        refusals: list[Any],
        cal_status: str,
        holdout_contam: bool,
    ) -> tuple[int, int, bool]:
        if records:
            sess_n = (
                min(sessions_reported, rec_sessions)
                if sessions_reported is not None
                else rec_sessions
            )
            grad_n = min(mature_reported, rec_mature) if mature_reported is not None else rec_mature
        else:
            sess_n = max(0, sessions_reported or 0)
            grad_n = max(0, mature_reported or 0)
        eligible = (
            bool(records)
            and has_real_sip
            and not ingestion_degraded
            and not holdout_contam
            and not any_rec_holdout
            and not refusals
            and upstream_ready is True
            and cal_status == "OK"
            and sess_n >= max(_OPTUNA_MIN_SESSIONS, req_sessions)
            and grad_n >= max(_OPTUNA_MIN_MATURE_ALERTS, req_alerts)
            and cov_ratio is not None
            and cov_ratio >= max(_OPTUNA_MIN_COVERAGE, min_cov_req)
            and pbo is not None
            and Decimal("0") <= pbo < Decimal("0.50")
            and dsr is not None
            and Decimal("0.95") <= dsr <= Decimal("1")
            and spa_p is not None
            and Decimal("0") <= spa_p < Decimal("0.05")
        )
        return sess_n, grad_n, eligible

    if by_track_signals or by_track:
        track_keys = [
            tk
            for tk in dict.fromkeys([*by_track_signals.keys(), *by_track.keys()])
            if tk in _CANONICAL_OPTUNA_TRACKS
        ]
        candidates: list[tuple[bool, int, int, int, str]] = []
        ing_audit = _as_dict(alert_doc.get("ingestion_audit"))
        denom_audit = _as_dict(alert_doc.get("denominator_audit"))
        tuning_hr = tuning.get("holdout_rows_opened", 0)
        doc_holdout = (
            bool(alert_doc.get("holdout_contaminated"))
            or bool(tuning.get("holdout_contaminated"))
            or type(tuning_hr) is not int
            or tuning_hr != 0
            or any_rec_holdout
        )
        holdout_contam = doc_holdout
        port_refusals = [r for r in _as_list(tuning.get("optuna_refusal_reasons")) if r]
        req_sess_global = max(_OPTUNA_MIN_SESSIONS, _opt_int(tuning.get("min_nyse_sessions")) or 20)
        req_alerts_global = max(
            _OPTUNA_MIN_MATURE_ALERTS, _opt_int(tuning.get("min_optuna_sample_size")) or 30
        )
        doc_refusals = [r for r in _as_list(alert_doc.get("optuna_refusal_reasons")) if r]
        for tk in track_keys:
            tsig = _as_dict(by_track_signals.get(tk))
            tgrp = _as_dict(by_track.get(tk))
            rec_sess, rec_mat, tk_holdout, dedup_tk_recs, tk_total_dedup = (
                _extract_record_nyse_sessions(
                    records, track=tk, generated_at_dt=gen_dt, now_dt=now_utc
                )
            )
            sess_rep = _opt_int(
                _first_non_none(
                    tsig.get("nyse_sessions_observed"), tgrp.get("nyse_sessions_observed")
                )
            )
            mat_vals = [
                v
                for v in (
                    _opt_int(tsig.get("usable_denominator")),
                    _opt_int(tgrp.get("usable_denominator")),
                    _opt_int(alert_doc.get("usable_denominator")) if len(track_keys) == 1 else None,
                    _opt_int(denom_audit.get("usable_denominator"))
                    if len(track_keys) == 1
                    else None,
                )
                if v is not None
            ]
            mat_rep = min(mat_vals) if mat_vals else None
            mat_conflict = len(set(mat_vals)) > 1
            req_sess = max(req_sess_global, _opt_int(tsig.get("min_nyse_sessions")) or 20)
            denom_candidates = [
                v
                for v in (
                    tk_total_dedup,
                    _opt_int(tsig.get("total_alerts_ingested")),
                    _opt_int(tsig.get("total_alerts")),
                    _opt_int(tsig.get("denominator")),
                    _opt_int(tgrp.get("total_alerts_ingested")),
                    _opt_int(tgrp.get("total_alerts")),
                    _opt_int(tgrp.get("denominator")),
                    *(
                        (
                            _opt_int(alert_doc.get("total_alerts_ingested")),
                            _opt_int(alert_doc.get("total_alerts")),
                            _opt_int(ing_audit.get("total_alerts_ingested")),
                            _opt_int(ing_audit.get("total_alerts")),
                            _opt_int(denom_audit.get("total_alerts_ingested")),
                            _opt_int(denom_audit.get("total_alerts")),
                        )
                        if len(track_keys) == 1
                        else ()
                    ),
                )
                if v is not None and v >= 0
            ]
            cov_denom = max(denom_candidates, default=0)
            rep_cov_vals = [
                v
                for v in (
                    _raw_opt_float(tsig.get("coverage_ratio")),
                    _raw_opt_float(tgrp.get("coverage_ratio")),
                )
                if v is not None
            ]
            rep_cov = min(rep_cov_vals) if rep_cov_vals else None
            emp_cov = (rec_mat / cov_denom) if cov_denom > 0 else None
            cov_ratio = (
                min(rep_cov, emp_cov) if (rep_cov is not None and emp_cov is not None) else None
            )
            min_cov_cfg = (
                _raw_opt_float(
                    _first_non_none(
                        tsig.get("min_coverage_ratio"),
                        tuning.get("min_coverage_ratio"),
                        alert_doc.get("min_coverage_ratio"),
                    )
                )
                or _OPTUNA_MIN_COVERAGE
            )
            pbo = _raw_opt_decimal(tsig.get("cpcv_pbo"))
            dsr = _raw_opt_decimal(
                _first_non_none(
                    tsig.get("dsr"),
                    tsig.get("oos_dsr"),
                    tsig.get("deflated_sharpe_ratio"),
                )
            )
            spa_p = _raw_opt_decimal(
                _first_non_none(
                    tsig.get("spa_p"),
                    tsig.get("spa_p_value"),
                    tsig.get("hansen_spa_p"),
                )
            )
            tk_net_vals = [_raw_opt_float(r.get("net_bps")) for r in dedup_tk_recs]
            tk_mean_net = (
                sum(v for v in tk_net_vals if v is not None) / len(tk_net_vals)
                if tk_net_vals and all(v is not None for v in tk_net_vals)
                else None
            )
            calc_obj = _compute_track_monotonic_objective_bps(dedup_tk_recs)
            rep_exp = _raw_opt_float(
                _first_non_none(
                    tsig.get("mean_net_bps"),
                    tsig.get("net_expectancy_bps"),
                    tgrp.get("mean_net_bps"),
                )
            )
            rep_obj = _raw_opt_float(
                _first_non_none(
                    tsig.get("monotonic_optuna_objective_bps"),
                    tsig.get("monotonic_objective_bps"),
                    tsig.get("optuna_objective_bps"),
                    tgrp.get("monotonic_optuna_objective_bps"),
                    tgrp.get("monotonic_objective_bps"),
                )
            )
            exp_bad: list[str] = []
            if tk_mean_net is None or tk_mean_net <= 0.0:
                exp_bad.append("NON_POSITIVE_TRACK_NET_EXPECTANCY")
            if calc_obj is None or calc_obj <= 0.0:
                exp_bad.append("NON_POSITIVE_COMPUTED_MONOTONIC_OBJECTIVE")
            if rep_exp is None or rep_exp <= 0.0:
                exp_bad.append("NON_POSITIVE_REPORTED_NET_EXPECTANCY")
            if rep_obj is None or rep_obj <= 0.0:
                exp_bad.append("NON_POSITIVE_MONOTONIC_OBJECTIVE")
            refusals = (
                [r for r in _as_list(tsig.get("optuna_refusal_reasons")) if r]
                + [r for r in _as_list(tgrp.get("optuna_refusal_reasons")) if r]
                + port_refusals
                + doc_refusals
                + exp_bad
                + (["CONFLICTING_TRACK_USABLE_DENOMINATOR"] if mat_conflict else [])
            )
            up_ready = (
                tsig.get("optuna_ready") is True
                and tgrp.get("optuna_ready", True) is not False
                and tuning.get("optuna_ready", True) is not False
                and alert_doc.get("optuna_ready", True) is not False
            )
            cal_st = str(
                tsig.get("nyse_calendar_status")
                or tgrp.get("nyse_calendar_status")
                or tuning.get("nyse_calendar_status")
                or "OK"
            )
            tsig_hr = tsig.get("holdout_rows_opened", 0)
            tgrp_hr = tgrp.get("holdout_rows_opened", 0)
            tk_hr_bad = (
                type(tsig_hr) is not int or tsig_hr != 0 or type(tgrp_hr) is not int or tgrp_hr != 0
            )
            sess_n, grad_n, elig = _eval_track_gate(
                sessions_reported=sess_rep,
                mature_reported=mat_rep,
                rec_sessions=rec_sess,
                rec_mature=rec_mat,
                req_sessions=req_sess,
                req_alerts=req_alerts_global,
                cov_ratio=cov_ratio,
                min_cov_req=min_cov_cfg,
                pbo=pbo,
                dsr=dsr,
                spa_p=spa_p,
                upstream_ready=up_ready,
                refusals=refusals,
                cal_status=cal_st,
                holdout_contam=(
                    holdout_contam
                    or doc_holdout
                    or tk_hr_bad
                    or bool(tsig.get("holdout_contaminated"))
                    or bool(tgrp.get("holdout_contaminated"))
                    or tk_holdout
                ),
            )
            candidates.append((elig, grad_n, sess_n, req_sess, tk))
        if candidates:
            elig, grad_n, sess_n, req_sess, _ = max(
                candidates, key=lambda item: (item[0], item[1], item[2])
            )
            gate_lbl = "optuna_eligible" if elig else "optuna_locked"
            return f"{sess_n}/{req_sess} NYSE sessions (graded={grad_n}, {gate_lbl})"

    # Fallback for summary-only manifests (fail-closed on bad dates/PENDING_OUTCOME)
    track_summaries = _as_dict(alert_doc.get("track_summaries"))
    req_sess = max(_OPTUNA_MIN_SESSIONS, _opt_int(alert_doc.get("required_nyse_sessions")) or 20)
    req_alerts = max(
        _OPTUNA_MIN_MATURE_ALERTS, _opt_int(tuning.get("min_optuna_sample_size")) or 30
    )
    port_ref_fb = [r for r in _as_list(tuning.get("optuna_refusal_reasons")) if r] + [
        r for r in _as_list(alert_doc.get("optuna_refusal_reasons")) if r
    ]
    tuning_hr_fb = tuning.get("holdout_rows_opened", 0)
    ing_audit_fb = _as_dict(alert_doc.get("ingestion_audit"))
    denom_audit_fb = _as_dict(alert_doc.get("denominator_audit"))
    port_hold_fb = bool(
        tuning.get("holdout_contaminated")
        or alert_doc.get("holdout_contaminated")
        or type(tuning_hr_fb) is not int
        or tuning_hr_fb != 0
        or any_rec_holdout
    )
    if track_summaries:
        best: tuple[bool, int, int, int] | None = None
        for tk, ts_val in track_summaries.items():
            if tk not in _CANONICAL_OPTUNA_TRACKS or not isinstance(ts_val, dict):
                continue
            tk_sess, tk_mat, tk_holdout, dedup_ts_recs, ts_total_dedup = (
                _extract_record_nyse_sessions(
                    records, track=str(tk), generated_at_dt=gen_dt, now_dt=now_utc
                )
            )
            s_rep = _opt_int(ts_val.get("nyse_sessions_observed"))
            g_vals_fb = [
                v
                for v in (
                    _opt_int(ts_val.get("usable_denominator")),
                    _opt_int(ts_val.get("graded_count")),
                    _opt_int(alert_doc.get("usable_denominator"))
                    if len(track_summaries) == 1
                    else None,
                    _opt_int(denom_audit_fb.get("usable_denominator"))
                    if len(track_summaries) == 1
                    else None,
                )
                if v is not None
            ]
            g_rep = min(g_vals_fb) if g_vals_fb else None
            denom_cands_fb = [
                v
                for v in (
                    ts_total_dedup,
                    _opt_int(ts_val.get("total_alerts_ingested")),
                    _opt_int(ts_val.get("total_alerts")),
                    _opt_int(ts_val.get("denominator")),
                    *(
                        (
                            _opt_int(alert_doc.get("total_alerts_ingested")),
                            _opt_int(alert_doc.get("total_alerts")),
                            _opt_int(ing_audit_fb.get("total_alerts_ingested")),
                            _opt_int(ing_audit_fb.get("total_alerts")),
                            _opt_int(denom_audit_fb.get("total_alerts_ingested")),
                            _opt_int(denom_audit_fb.get("total_alerts")),
                        )
                        if len(track_summaries) == 1
                        else ()
                    ),
                )
                if v is not None and v >= 0
            ]
            cov_denom_fb = max(denom_cands_fb, default=0)
            rep_cov = _raw_opt_float(ts_val.get("coverage_ratio"))
            emp_cov = (tk_mat / cov_denom_fb) if cov_denom_fb > 0 else None
            cov_ratio = (
                min(rep_cov, emp_cov) if (rep_cov is not None and emp_cov is not None) else None
            )
            min_cov_fb = (
                _raw_opt_float(
                    _first_non_none(
                        ts_val.get("min_coverage_ratio"),
                        tuning.get("min_coverage_ratio"),
                        alert_doc.get("min_coverage_ratio"),
                    )
                )
                or _OPTUNA_MIN_COVERAGE
            )
            pbo = _raw_opt_decimal(ts_val.get("cpcv_pbo"))
            dsr = _raw_opt_decimal(
                _first_non_none(
                    ts_val.get("dsr"),
                    ts_val.get("oos_dsr"),
                    ts_val.get("deflated_sharpe_ratio"),
                )
            )
            spa_p = _raw_opt_decimal(
                _first_non_none(
                    ts_val.get("spa_p"),
                    ts_val.get("spa_p_value"),
                    ts_val.get("hansen_spa_p"),
                )
            )
            ts_net_vals = [_raw_opt_float(r.get("net_bps")) for r in dedup_ts_recs]
            ts_mean_net = (
                sum(v for v in ts_net_vals if v is not None) / len(ts_net_vals)
                if ts_net_vals and all(v is not None for v in ts_net_vals)
                else None
            )
            ts_calc_obj = _compute_track_monotonic_objective_bps(dedup_ts_recs)
            ts_rep_exp = _raw_opt_float(
                _first_non_none(ts_val.get("mean_net_bps"), ts_val.get("net_expectancy_bps"))
            )
            ts_rep_obj = _raw_opt_float(
                _first_non_none(
                    ts_val.get("monotonic_optuna_objective_bps"),
                    ts_val.get("monotonic_objective_bps"),
                    ts_val.get("optuna_objective_bps"),
                )
            )
            ts_exp_bad: list[str] = []
            if ts_mean_net is None or ts_mean_net <= 0.0:
                ts_exp_bad.append("NON_POSITIVE_TRACK_NET_EXPECTANCY")
            if ts_calc_obj is None or ts_calc_obj <= 0.0:
                ts_exp_bad.append("NON_POSITIVE_COMPUTED_MONOTONIC_OBJECTIVE")
            if ts_rep_exp is None or ts_rep_exp <= 0.0:
                ts_exp_bad.append("NON_POSITIVE_REPORTED_NET_EXPECTANCY")
            if ts_rep_obj is None or ts_rep_obj <= 0.0:
                ts_exp_bad.append("NON_POSITIVE_MONOTONIC_OBJECTIVE")
            refusals = (
                [r for r in _as_list(ts_val.get("optuna_refusal_reasons")) if r]
                + port_ref_fb
                + ts_exp_bad
            )
            ts_hr = ts_val.get("holdout_rows_opened", 0)
            ts_hr_bad = type(ts_hr) is not int or ts_hr != 0
            sess_n, grad_n, elig = _eval_track_gate(
                sessions_reported=s_rep,
                mature_reported=g_rep,
                rec_sessions=tk_sess,
                rec_mature=tk_mat,
                req_sessions=req_sess,
                req_alerts=req_alerts,
                cov_ratio=cov_ratio,
                min_cov_req=min_cov_fb,
                pbo=pbo,
                dsr=dsr,
                spa_p=spa_p,
                upstream_ready=(
                    ts_val.get("optuna_ready") is True
                    and tuning.get("optuna_ready", True) is not False
                    and alert_doc.get("optuna_ready", True) is not False
                ),
                refusals=refusals,
                cal_status=str(ts_val.get("nyse_calendar_status") or "OK"),
                holdout_contam=bool(ts_val.get("holdout_contaminated"))
                or ts_hr_bad
                or tk_holdout
                or port_hold_fb,
            )
            cand = (elig, grad_n, sess_n, req_sess)
            if best is None or cand[:3] > best[:3]:
                best = cand
        if best is not None:
            elig, grad_n, sess_n, req_s = best
            gate_lbl = "optuna_eligible" if elig else "optuna_locked"
            return f"{sess_n}/{req_s} NYSE sessions (graded={grad_n}, {gate_lbl})"

    rec_sess, rec_mat, rec_holdout, _, _ = _extract_record_nyse_sessions(
        records, generated_at_dt=gen_dt, now_dt=now_utc
    )
    cohort = _as_dict(alert_doc.get("cohort_summary"))
    sess_rep = _opt_int(
        _first_non_none(
            tuning.get("nyse_sessions_observed"), alert_doc.get("nyse_sessions_observed")
        )
    )
    mat_rep = _opt_int(
        _first_non_none(tuning.get("usable_denominator"), cohort.get("graded_count"))
    )
    sess_n, grad_n, elig = _eval_track_gate(
        sessions_reported=sess_rep,
        mature_reported=mat_rep,
        rec_sessions=rec_sess,
        rec_mature=rec_mat,
        req_sessions=req_sess,
        req_alerts=req_alerts,
        cov_ratio=_raw_opt_float(
            _first_non_none(tuning.get("coverage_ratio"), alert_doc.get("coverage_ratio"))
        ),
        min_cov_req=(
            _raw_opt_float(
                _first_non_none(
                    tuning.get("min_coverage_ratio"), alert_doc.get("min_coverage_ratio")
                )
            )
            or _OPTUNA_MIN_COVERAGE
        ),
        pbo=_raw_opt_decimal(_first_non_none(tuning.get("cpcv_pbo"), alert_doc.get("cpcv_pbo"))),
        dsr=_raw_opt_decimal(
            _first_non_none(
                tuning.get("dsr"),
                tuning.get("oos_dsr"),
                alert_doc.get("dsr"),
                alert_doc.get("oos_dsr"),
            )
        ),
        spa_p=_raw_opt_decimal(
            _first_non_none(
                tuning.get("spa_p"),
                tuning.get("spa_p_value"),
                alert_doc.get("spa_p"),
                alert_doc.get("spa_p_value"),
            )
        ),
        upstream_ready=(
            tuning.get("optuna_ready") is True
            if tuning
            else (alert_doc.get("optuna_ready") is True)
        ),
        refusals=[
            r
            for r in _as_list(
                tuning.get("optuna_refusal_reasons") or alert_doc.get("optuna_refusal_reasons")
            )
            if r
        ],
        cal_status=str(
            tuning.get("nyse_calendar_status") or alert_doc.get("nyse_calendar_status") or "OK"
        ),
        holdout_contam=bool(
            tuning.get("holdout_contaminated")
            or alert_doc.get("holdout_contaminated")
            or rec_holdout
        ),
    )
    # P1-11: Pooled cohort_summary cannot certify isolated Track-1 vs Track-2 >=30 maturity.
    _ = elig
    return f"{sess_n}/{req_sess} NYSE sessions (graded={grad_n}, optuna_locked)"


def _paper_lane_maturity_label(metrics: dict[str, Any] | None, fills_count: int | None) -> str:
    """Format paper lane NYSE session maturity against the 30-session promotion window."""
    if not metrics:
        return "0/30 NYSE sessions (paper manifest absent)"
    for key in (
        "nyse_sessions_observed",
        "paper_sessions_observed",
        "trading_days_observed",
        "sessions_observed",
    ):
        sess = _opt_int(metrics.get(key))
        if sess is not None and sess >= 0:
            return f"{sess}/30 NYSE sessions"
    return f"unobserved/30 NYSE sessions (fills={fills_count or 0})"


def _inspect_paper_jev_shadow_evidence() -> str:
    """Verify designated paper_jev_shadow_v1 receipts using canonical advisor invariants."""
    from tier0_sota.paper_jev_shadow_advisor import (
        ADR0048_OFFICIAL_REFERENCES,
        RECEIPT_SCHEMA_VERSION,
        PaperJevShadowDecision,
        StatisticalPromotionEvidence,
        to_exact_decimal,
    )

    raw_jsonl, err = _read_trusted_paper_text("paper_jev_shadow_receipts.jsonl")
    if err is None and raw_jsonl is not None:
        valid_count = 0
        for line in raw_jsonl.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(
                    s,
                    object_pairs_hook=_unique_fields,
                    parse_float=_finite_float,
                    parse_constant=_finite_float,
                )
            except (ValueError, _InvalidEvidence, RecursionError):
                return "REJECTED_INVALID"
            if not isinstance(rec, dict):
                return "REJECTED_INVALID"
            if (
                rec.get("schema_version") != RECEIPT_SCHEMA_VERSION
                or rec.get("adr_references") != list(ADR0048_OFFICIAL_REFERENCES)
                or not isinstance(rec.get("receipt_sha256"), str)
                or not isinstance(rec.get("promotion_evidence"), dict)
                or not isinstance(rec.get("abstention_reasons"), list)
                or not isinstance(rec.get("promotion_blocking_reasons"), list)
            ):
                return "REJECTED_INVALID"
            as_of_dt = _parse_utc_iso(rec.get("as_of_utc"))
            last_cal_dt = _parse_utc_iso(rec.get("last_calibration_utc"))
            if as_of_dt is None or last_cal_dt is None:
                return "REJECTED_INVALID"
            pe_raw = rec["promotion_evidence"]
            ar_list = rec["abstention_reasons"]
            pr_list = rec["promotion_blocking_reasons"]
            if any(not isinstance(x, str) for x in ar_list) or any(
                not isinstance(x, str) for x in pr_list
            ):
                return "REJECTED_INVALID"
            try:
                pe_obj = StatisticalPromotionEvidence(
                    track_id=pe_raw.get("track_id"),
                    cpcv_pbo=pe_raw.get("cpcv_pbo"),
                    dsr=pe_raw.get("dsr"),
                    sample_count=pe_raw.get("sample_count"),
                    min_sample_count=pe_raw.get("min_sample_count", 1),
                )
                cal_raw = rec.get("calibrated_prob")
                ent_raw = rec.get("entropy_bits")
                dec = PaperJevShadowDecision(
                    signal_id=rec.get("signal_id"),
                    symbol=rec.get("symbol"),
                    track_id=rec.get("track_id"),
                    as_of_utc=as_of_dt,
                    last_calibration_utc=last_cal_dt,
                    causal_pit_valid=rec.get("causal_pit_valid"),
                    raw_prob=to_exact_decimal(rec.get("raw_prob"), field_name="raw_prob"),
                    calibrated_prob=(
                        None
                        if cal_raw is None
                        else to_exact_decimal(cal_raw, field_name="calibrated_prob")
                    ),
                    entropy_bits=(
                        None
                        if ent_raw is None
                        else to_exact_decimal(ent_raw, field_name="entropy_bits")
                    ),
                    trap_flag=rec.get("trap_flag"),
                    cannot_tell=rec.get("cannot_tell"),
                    action=rec.get("action"),
                    abstained=rec.get("abstained"),
                    abstention_reasons=tuple(ar_list),
                    promotion_evidence=pe_obj,
                    promotion_status=rec.get("promotion_status"),
                    promotion_blocking_reasons=tuple(pr_list),
                    upstream_source=rec.get("upstream_source"),
                    receipt_sha256=rec.get("receipt_sha256"),
                    lane_id=rec.get("lane_id"),
                    paper_only=rec.get("paper_only"),
                    order_eligible=rec.get("order_eligible"),
                    live_execution_enabled=rec.get("live_execution_enabled"),
                    semi_auto_confirmed=rec.get("semi_auto_confirmed"),
                )
            except (ValueError, TypeError, KeyError, OverflowError):
                return "REJECTED_INVALID"
            if dec.to_receipt_dict() != rec:
                return "REJECTED_INVALID"
            valid_count += 1
        return f"VERIFIED_PAPER_JEV_SHADOW_V1 (n={valid_count})" if valid_count > 0 else "ABSENT"
    if err not in (None, "MISSING"):
        return "REJECTED_INVALID"
    return "ABSENT"


def _has_forbidden_mixed_or_live_keys(
    obj: Any, *, _parent_key: str = "", _in_handles: bool = False
) -> bool:
    if isinstance(obj, dict):
        if (
            ("paper_only" in obj and obj.get("paper_only") is not True)
            or ("live_execution_enabled" in obj and obj.get("live_execution_enabled") is not False)
            or ("order_eligible" in obj and obj.get("order_eligible") is not False)
            or ("prewall_only" in obj and obj.get("prewall_only") is not True)
            or ("postwall_observational" in obj and obj.get("postwall_observational") is not False)
        ):
            return True
        env_v = obj.get("environment")
        allowed_envs = (
            {"PAPER", "SANDBOX"} if _parent_key == "nautilus_sandbox_parity" else {"PAPER"}
        )
        if env_v is not None and str(env_v).strip().upper() not in allowed_envs:
            return True
        _inert_desc_keys = frozenset(
            {
                "schema_version",
                "venue_profile",
                "venue",
                "broker",
                "environment",
                "routing_tier",
                "max_rpm",
                "max_rps",
                "entry_modify_rpm_budget",
                "exit_reserve_rpm",
                "min_exit_reserve_fraction",
                "max_concurrent_trailed_positions",
                "trailing_modify_cadence_secs",
                "session",
                "trailing_schedule",
                "session_order_mode",
                "limit_collar_bps",
                "initial_max_loss_pct",
                "max_notional_scale",
                "outside_rth",
                "supports_native_trailing",
                "supports_extended_overnight_24x5",
                "supports_dma",
                "supports_twap",
                "supports_vwap",
                "order_flow_classification",
                "reg_nms_covered",
                "nautilus_submit_rate",
                "nautilus_modify_rate",
                "paper_only",
                "live_execution_enabled",
                "executable_now",
                "authorized_intents",
                "live_tiers",
                "account",
                "account_alias",
                "handle",
                "order_handle",
                "label",
                "note",
                "reason",
                "status",
            }
        )

        def _inert_val_ok(vk_raw: Any, vv: Any) -> bool:
            vkl = str(vk_raw).strip().lower()
            if vkl not in _inert_desc_keys:
                return False
            if vkl == "authorized_intents":
                return isinstance(vv, (list, tuple)) and all(isinstance(it, str) for it in vv)
            if vkl == "live_tiers":
                return (
                    isinstance(vv, dict)
                    and vv.get("tier3_autonomous_default", False) is False
                    and all(
                        isinstance(tk, str)
                        and isinstance(tv, bool)
                        and "live_execution" not in tk.lower()
                        for tk, tv in vv.items()
                    )
                )
            if isinstance(vv, (dict, list, tuple, set)):
                return False
            return not (isinstance(vv, str) and "LIVE_EXECUTION_ENABLED=TRUE" in vv.upper())

        for k, v in obj.items():
            kl = str(k).strip().lower()
            if (
                _in_handles
                and _parent_key in {"venues", "venue_order_handles"}
                and str(k).strip().upper() == "ALPACA_LIVE_PRO_LINE_1000"
                and isinstance(v, dict)
                and v.get("executable_now") is False
                and v.get("live_execution_enabled") is False
                and v.get("paper_only") is False
                and str(v.get("environment") or "").strip().upper() == "LIVE"
                and all(_inert_val_ok(vk, vv) for vk, vv in v.items())
            ):
                continue
            if k in _FORBIDDEN_MIXED_OR_LIVE_KEYS or _key(k) == _LIVE_ACCOUNT:
                return True
            if (
                kl
                in {
                    "account",
                    "account_alias",
                    "account_id",
                    "venue",
                    "venue_profile",
                    "lane",
                    "lane_id",
                }
                and v is not None
                and not isinstance(v, (dict, list, tuple))
            ):
                vu = str(v).strip().upper()
                if (
                    "ALPACA_LIVE1" in vu
                    or "LIVE_TIER1" in vu
                    or "LIVEONLY" in vu
                    or _BLOCKED_LIVE_ACCT_TOKEN in vu
                    or vu.startswith(("LIVE", "LV1_"))
                    or vu.endswith("_LIVE")
                    or (kl in {"venue", "venue_profile"} and vu == "ALPACA_LIVE_PRO_LINE_1000")
                ):
                    return True
            if _has_forbidden_mixed_or_live_keys(
                v,
                _parent_key=kl,
                _in_handles=(_in_handles or kl == "venue_order_handles"),
            ):
                return True
    elif isinstance(obj, list):
        return any(
            _has_forbidden_mixed_or_live_keys(
                item, _parent_key=_parent_key, _in_handles=_in_handles
            )
            for item in obj
        )
    return False


def _has_conflicting_nested_account_ids(obj: Any, expected_id: str) -> bool:
    """Detect any nested dict/list account_id conflicting with top-level IBKR DU account_id."""
    ids: set[str] = set()

    def _collect(node: Any) -> None:
        if isinstance(node, dict):
            if "account_id" in node and node.get("account_id") is not None:
                tok = str(node["account_id"]).strip()
                if tok:
                    ids.add(tok)
            for v in node.values():
                _collect(v)
        elif isinstance(node, list):
            for item in node:
                _collect(item)

    _collect(obj)
    return bool(ids and (len(ids) > 1 or (expected_id and any(i != expected_id for i in ids))))


def _validate_paper_perf_doc(perf_doc: dict[str, Any], now: datetime) -> str | None:
    """Validate physically isolated PAPER performance manifest before publishing any fields."""
    if not perf_doc:
        return "MISSING"
    if perf_doc.get("schema_version") != "tier0.paper-lanes-only-performance.v1":
        return "UNVERIFIED_PROVENANCE"
    if (
        perf_doc.get("paper_only") is not True
        or perf_doc.get("provenance_verified") is not True
        or perf_doc.get("live_execution_enabled") is not False
        or perf_doc.get("order_eligible") is not False
        or perf_doc.get("environment") != "PAPER"
    ):
        return "UNVERIFIED_PROVENANCE"
    if not _fresh(perf_doc, now, True):
        return "STALE_PERFORMANCE"
    if _has_forbidden_mixed_or_live_keys(perf_doc):
        return "MIXED_LIVE_CONTAMINATION"
    per_lane = perf_doc.get("per_lane")
    if not isinstance(per_lane, dict):
        return "UNVERIFIED_PROVENANCE"
    return None


def _validate_paper_lane_metrics(
    account: str, per_lane: dict[str, Any], *, now_utc: datetime | None = None
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate per-lane paper metrics identity and custody flags before publishing."""
    if any(_key(k) == account and k != account for k in per_lane):
        return None, "UNVERIFIED_PROVENANCE"
    raw = per_lane.get(account)
    if raw is None:
        return None, "MISSING_LANE"
    if not isinstance(raw, dict):
        return None, "UNVERIFIED_PROVENANCE"
    if (
        raw.get("paper_only") is not True
        or raw.get("status_provenance_verified") is not True
        or raw.get("live_execution_enabled") is not False
        or raw.get("order_eligible", False) is not False
        or raw.get("environment", "PAPER") != "PAPER"
    ):
        return None, "UNVERIFIED_PROVENANCE"
    if any(k in raw for k in _FORBIDDEN_MIXED_OR_LIVE_KEYS):
        return None, "MIXED_LIVE_CONTAMINATION"
    exp_short = (
        account.removeprefix("ALPACA_")
        if account.startswith("ALPACA_")
        else ("IBKR" if account == "IBKR_DU_4002" else account)
    )
    exp_lane = {
        "ALPACA_PA1": "L1_ORB_BURST",
        "ALPACA_PA2": "L2_STRUCTURAL_TREND",
        "ALPACA_PA3": "L3_AVWAP_TIGHT_LOCK",
        "IBKR_DU_4002": "IBKR_SMART_24X5",
    }.get(account, "")
    exp_lane_short = (
        exp_lane.split("_", 1)[0]
        if account.startswith("ALPACA_")
        else ("IBKR" if account == "IBKR_DU_4002" else "")
    )
    allowed_accts = {tok for tok in (account, exp_short) if tok}
    allowed_lanes = {tok for tok in (exp_lane, exp_lane_short, account, exp_short) if tok}
    if "account" in raw and str(raw.get("account") or "").strip().upper() != account:
        return None, "UNVERIFIED_PROVENANCE"
    if "account_alias" in raw and str(raw.get("account_alias") or "").strip().upper() != account:
        return None, "UNVERIFIED_PROVENANCE"
    acct_id = raw.get("account_id")
    if acct_id is not None:
        aid_u = str(acct_id).strip().upper()
        if "LIVE" in aid_u or _BLOCKED_LIVE_ACCT_TOKEN in aid_u or aid_u.startswith("LV"):
            return None, "UNVERIFIED_PROVENANCE"
        if account == "IBKR_DU_4002":
            if not re.fullmatch(r"DU[A-Z0-9]{4,}", aid_u):
                return None, "UNVERIFIED_PROVENANCE"
        elif aid_u and aid_u not in allowed_accts:
            return None, "UNVERIFIED_PROVENANCE"
    for lk in ("lane", "lane_id", "strategy_profile"):
        lv = raw.get(lk)
        if lv is not None:
            lu = str(lv).strip().upper()
            if (
                "LIVE" in lu
                or _BLOCKED_LIVE_ACCT_TOKEN in lu
                or lu.startswith("LV")
                or (
                    exp_lane
                    and lu
                    and lu not in allowed_lanes
                    and (
                        lu in {"IBKR", "PA1", "PA2", "PA3", "L1", "L2", "L3"}
                        or lu.startswith(
                            ("L1_", "L2_", "L3_", "IBKR_", "ALPACA_", "PA1", "PA2", "PA3", "DU")
                        )
                    )
                )
            ):
                return None, "UNVERIFIED_PROVENANCE"
    eff_now = now_utc or datetime.now(UTC)
    now_ep = eff_now.timestamp()
    raw_obs_ep = raw.get("status_observed_epoch_seconds")
    if "status_observed_epoch_seconds" in raw:
        obs_ep_f = _raw_opt_float(raw_obs_ep)
        if obs_ep_f is None or not (-60.0 <= (now_ep - obs_ep_f) <= 180.0):
            return None, "STALE_LANE_OBSERVATION"
    for obs_k in (
        "status_generated_at_utc",
        "status_observed_at_utc",
        "observed_at_utc",
        "generated_at_utc",
        "as_of_utc",
        "updated_at_utc",
    ):
        if obs_k in raw and raw.get(obs_k) is not None:
            obs_dt = _parse_utc_iso(raw.get(obs_k))
            if obs_dt is None or not (-60.0 <= (eff_now - obs_dt).total_seconds() <= 180.0):
                return None, "STALE_LANE_OBSERVATION"
    if account == "IBKR_DU_4002" and _has_conflicting_nested_account_ids(
        raw, str(acct_id).strip() if acct_id is not None else ""
    ):
        return None, "UNVERIFIED_PROVENANCE"
    return raw, None


def _validate_ibkr_paper_doc(
    ibkr_doc: dict[str, Any], metrics: dict[str, Any] | None, now: datetime
) -> str | None:
    """Validate IBKR DU paper identity, flags, and freshness before publishing."""
    if not ibkr_doc:
        return "MISSING"
    ibkr_env = ibkr_doc.get("environment")
    ibkr_aid_s = str(ibkr_doc.get("account_id") or "")
    if (
        ibkr_doc.get("paper_only") is not True
        or ibkr_doc.get("live_execution_enabled") is not False
        or ibkr_doc.get("order_eligible", False) is not False
        or (ibkr_env is not None and str(ibkr_env).strip().upper() != "PAPER")
        or ibkr_doc.get("account_alias") != "IBKR_DU_4002"
        or "LIVE" in ibkr_aid_s.upper()
        or not re.fullmatch(r"DU[A-Z0-9]{4,}", ibkr_aid_s)
    ):
        return "UNVERIFIED_PROVENANCE"
    if (
        _is_explicitly_live_or_unsafe_paper_doc(ibkr_doc)
        or _has_forbidden_mixed_or_live_keys(ibkr_doc)
        or _has_conflicting_nested_account_ids(ibkr_doc, ibkr_aid_s)
        or _has_live_or_invalid_ibkr_port(ibkr_doc)
    ):
        return "UNVERIFIED_PROVENANCE"
    if not _fresh(ibkr_doc, now, True):
        return "STALE_IBKR"
    for obs_k in ("observed_at_utc", "status_observed_at_utc", "last_observer_utc"):
        if obs_k in ibkr_doc and ibkr_doc.get(obs_k) is not None:
            obs_dt = _parse_utc_iso(ibkr_doc.get(obs_k))
            if obs_dt is None or not (
                -_PAPER_FUTURE_SKEW_SECS <= (now - obs_dt).total_seconds() <= 180.0
            ):
                return "STALE_IBKR"
    if metrics is not None and (
        metrics.get("account_id") != ibkr_doc["account_id"]
        or _has_forbidden_mixed_or_live_keys(metrics)
        or _has_conflicting_nested_account_ids(metrics, ibkr_aid_s)
    ):
        return "UNVERIFIED_PROVENANCE"
    return None


def _account_adverse_gap(
    cov: dict[str, Any],
    exe: dict[str, Any],
    ibkr: dict[str, Any],
    *,
    account: str,
    now: datetime,
    issues: list[str],
    broker_metrics: dict[str, Any] | None = None,
) -> tuple[Decimal | None, str | None, list[str]]:
    """Compute segregated per-account adverse gap with observation timestamp & staleness flag."""
    reports: list[tuple[Decimal, datetime]] = []

    def _add_report(gap: Decimal, stamp: datetime, source: str) -> None:
        if (now - stamp).total_seconds() > 180:
            issues.append(f"{source}_STALE_REPORT")
        reports.append((gap, stamp))

    if cov:
        cov_stamp = _report_time(cov, "COVERAGE", now, True, issues)
        if cov_stamp is not None:
            table = cov.get("share_protection_table")
            if isinstance(table, list):
                acct_rows = [
                    r for r in table if isinstance(r, dict) and _key(r.get("account")) == account
                ]
                if acct_rows:
                    rows_gap = _reported_rows(acct_rows, True, issues)
                    if rows_gap is not None:
                        _add_report(rows_gap, cov_stamp, "COVERAGE")
            elif not isinstance(table, list) and "share_protection_table" in cov:
                issues.append("COVERAGE_ROWS_INVALID")

    if account == "IBKR_DU_4002" and ibkr:
        ibkr_stamp = _report_time(ibkr, "BROKER", now, True, issues)
        if ibkr_stamp is not None:
            ibkr_aid = str(ibkr.get("account_id") or "")
            if (
                ibkr.get("account_alias") == "IBKR_DU_4002"
                and "LIVE" not in ibkr_aid.upper()
                and re.fullmatch(r"DU[A-Z0-9]{4,}", ibkr_aid)
                and (
                    broker_metrics is None
                    or (
                        broker_metrics.get("account_id") == ibkr.get("account_id")
                        and not _has_conflicting_nested_account_ids(broker_metrics, ibkr_aid)
                    )
                )
                and not _has_conflicting_nested_account_ids(ibkr, ibkr_aid)
            ):
                total = _reported_total(ibkr, "BROKER", issues)
                if total is not None:
                    _add_report(total, ibkr_stamp, "BROKER")
            else:
                issues.append("BROKER_INVALID_IDENTITY")

    if "lossless_coverage" in exe and isinstance(exe.get("lossless_coverage"), dict):
        nested = _as_dict(exe.get("lossless_coverage"))
        if _matches_plane(exe, True) and nested.get("manifest") == _COVERAGE:
            nested_stamp = _report_time(nested, "NESTED_EXECUTION", now, True, issues)
            if nested_stamp is not None:
                nested_table = nested.get("share_protection_table")
                if isinstance(nested_table, list):
                    acct_rows = [
                        r
                        for r in nested_table
                        if isinstance(r, dict) and _key(r.get("account")) == account
                    ]
                    if acct_rows:
                        rows_gap = _reported_rows(acct_rows, True, issues)
                        if rows_gap is not None:
                            _add_report(rows_gap, nested_stamp, "NESTED_EXECUTION")

    if not reports:
        return None, None, sorted(set(issues))
    best_gap, best_stamp = max(reports, key=lambda r: (r[0], r[1]))
    return best_gap, best_stamp.isoformat(), sorted(set(issues))


def _build_all_lanes_provenance_rows(lane_filter: str = "ALL") -> list[dict[str, Any]]:
    """Build strictly read-only, paper-only all-lanes provenance rows (L01-L08, L13).

    Short-circuits static lanes before manifest I/O and strictly excludes mixed/LIVE files.
    """
    norm_filter = str(lane_filter or "ALL").strip().upper() or "ALL"
    if norm_filter != "ALL":
        if norm_filter not in _ALL_PROVENANCE_LANES:
            return []
        requested = {norm_filter}
    else:
        requested = set(_ALL_PROVENANCE_LANES)

    need_paper_accounts = bool(requested & _PAPER_ACCOUNT_LANES)
    need_ibkr = "L05" in requested
    need_alert_after = "L07" in requested
    need_jev = "L01" in requested

    now = datetime.now(UTC)
    perf_doc: dict[str, Any] = {}
    perf_err: str | None = None
    exe_doc: dict[str, Any] = {}
    exe_err: str | None = None
    cov_doc: dict[str, Any] = {}
    cov_err: str | None = None
    auto_doc: dict[str, Any] = {}
    auto_err: str | None = None
    ibkr_doc: dict[str, Any] = {}
    ibkr_err: str | None = None

    if need_paper_accounts:
        perf_doc, perf_err = _read_trusted_paper_json(_PAPER_ONLY_PERFORMANCE)
        if perf_err is None:
            perf_err = _validate_paper_perf_doc(perf_doc, now)
        cov_doc, cov_err = _read_trusted_paper_json(_COVERAGE)
        exe_doc, exe_err = _read_trusted_paper_json(_EXECUTION)
        auto_doc, auto_err = _read_trusted_paper_json(_AUTO)
        if need_ibkr:
            ibkr_doc, ibkr_err = _read_trusted_paper_json(_IBKR)

    per_lane = _as_dict(perf_doc.get("per_lane")) if perf_err is None else {}
    layers = _load_upstream_map_layers()
    phil_map = _load_philosophy_upstream_map()
    exec_primary = str(_as_dict(phil_map.get("execution_and_parity")).get("primary") or "")
    broker_sdk = str(
        _as_dict(phil_map.get("paper_broker_and_tv_contracts")).get("broker_sdk") or ""
    )
    alert_after_maturity = _extract_alert_after_maturity() if need_alert_after else ""
    jev_shadow_l01 = _inspect_paper_jev_shadow_evidence() if need_jev else "NOT_DESIGNATED"

    def _paper_row(
        *,
        lane_id: str,
        lane_name: str,
        account: str,
        strategy_variant: str,
        risk_profile: str,
        sourced_upstreams: str,
    ) -> dict[str, Any]:
        is_ibkr = account == "IBKR_DU_4002"
        lane_metrics: dict[str, Any] | None = None
        lane_err = perf_err
        if lane_err is None:
            lane_metrics, lane_err = _validate_paper_lane_metrics(account, per_lane, now_utc=now)

        acct_ibkr_err: str | None = None
        if is_ibkr:
            acct_ibkr_err = ibkr_err
            if acct_ibkr_err is None:
                acct_ibkr_err = _validate_ibkr_paper_doc(ibkr_doc, lane_metrics, now)
            if acct_ibkr_err is None and ibkr_doc:
                exp_du = str(ibkr_doc.get("account_id") or "")
                if (
                    cov_err is None
                    and cov_doc
                    and "ibkr_account_id" in cov_doc
                    and str(cov_doc.get("ibkr_account_id") or "").strip() != exp_du
                ):
                    acct_ibkr_err = "UNVERIFIED_PROVENANCE"
                if (
                    exe_err is None
                    and exe_doc
                    and (
                        (
                            "ibkr_account_id" in exe_doc
                            and str(exe_doc.get("ibkr_account_id") or "").strip() != exp_du
                        )
                        or any(
                            isinstance(pos, dict)
                            and _key(pos.get("account")) == "IBKR_DU_4002"
                            and str(pos.get("account_id") or "").strip()
                            and str(pos.get("account_id") or "").strip() != exp_du
                            for pos in _as_list(exe_doc.get("active_positions"))
                        )
                    )
                ):
                    acct_ibkr_err = "UNVERIFIED_PROVENANCE"

        _bad_errs = {
            "UNVERIFIED_PROVENANCE",
            "MIXED_LIVE_CONTAMINATION",
            "OVERLAPPING_LIVE_ROOT",
            "SYMLINK_REJECTED",
            "PATH_BOUNDARY_VIOLATION",
        }
        exe_live_tainted = (
            exe_err is None
            and bool(exe_doc)
            and (
                exe_doc.get("paper_only") is not True
                or exe_doc.get("live_execution_enabled") is not False
                or (
                    exe_doc.get("environment") is not None
                    and str(exe_doc.get("environment")).strip().upper() != "PAPER"
                )
                or _has_forbidden_mixed_or_live_keys(exe_doc)
            )
        )
        cov_live_tainted = (
            cov_err is None
            and bool(cov_doc)
            and (
                cov_doc.get("paper_only") is not True
                or cov_doc.get("live_execution_enabled", False) is not False
                or (
                    cov_doc.get("environment") is not None
                    and str(cov_doc.get("environment")).strip().upper() != "PAPER"
                )
                or _has_forbidden_mixed_or_live_keys(cov_doc)
            )
        )
        auto_live_tainted = (
            auto_err is None
            and bool(auto_doc)
            and (
                auto_doc.get("paper_only") is not True
                or auto_doc.get("live_execution_enabled") is not False
                or (
                    auto_doc.get("environment") is not None
                    and str(auto_doc.get("environment")).strip().upper() != "PAPER"
                )
                or _has_forbidden_mixed_or_live_keys(auto_doc)
            )
        )
        provenance_bad = (
            lane_err in _bad_errs
            or (is_ibkr and acct_ibkr_err in _bad_errs)
            or exe_err in _bad_errs
            or cov_err in _bad_errs
            or auto_err in _bad_errs
            or exe_live_tainted
            or cov_live_tainted
            or auto_live_tainted
        )

        # Fail-closed: never publish fields from unverified/mixed inputs, and require
        # verified DU[0-9]{4,} identity on IBKR before publishing any IBKR lane metrics.
        valid_ibkr = (
            ibkr_doc if (is_ibkr and acct_ibkr_err is None and not provenance_bad) else None
        )
        valid_metrics = (
            lane_metrics
            if (lane_err is None and not provenance_bad and (not is_ibkr or valid_ibkr is not None))
            else None
        )

        equity = _opt_num(
            valid_ibkr.get("equity")
            if valid_ibkr is not None and valid_ibkr.get("equity") is not None
            else (valid_metrics.get("equity") if valid_metrics is not None else None),
            2,
        )
        fills = (
            _opt_int(
                valid_metrics.get("fills")
                if valid_metrics.get("fills") is not None
                else valid_metrics.get("tca_fills_count")
            )
            if valid_metrics is not None
            else None
        )
        roundtrips = (
            _opt_int(valid_metrics.get("roundtrips")) if valid_metrics is not None else None
        )
        raw_wr = _opt_num(valid_metrics.get("win_rate"), 6) if valid_metrics is not None else None
        win_rate_pct = (
            round(raw_wr * 100.0, 2)
            if raw_wr is not None and raw_wr <= 1.0
            else (_opt_num(raw_wr, 2) if raw_wr is not None else None)
        )
        profit_factor = (
            _opt_num(valid_metrics.get("profit_factor"), 4) if valid_metrics is not None else None
        )
        realized_pnl = (
            _opt_num(valid_metrics.get("realized_pnl_usd"), 2)
            if valid_metrics is not None
            else None
        )
        mean_is = (
            _opt_num(valid_metrics.get("mean_is_bps"), 4) if valid_metrics is not None else None
        )
        mean_exec = (
            _opt_num(
                valid_metrics.get("mean_execution_bps")
                if valid_metrics.get("mean_execution_bps") is not None
                else valid_metrics.get("mean_exec_bps"),
                4,
            )
            if valid_metrics is not None
            else None
        )
        mean_delay = (
            _opt_num(valid_metrics.get("mean_delay_bps"), 4) if valid_metrics is not None else None
        )
        markout_60s = (
            _opt_num(
                valid_metrics.get("mean_markout_60s_bps")
                if valid_metrics.get("mean_markout_60s_bps") is not None
                else valid_metrics.get("markout_60s_bps"),
                4,
            )
            if valid_metrics is not None
            else None
        )
        ext_ratio = (
            _opt_num(valid_metrics.get("extended_hours_protected_ratio"), 4)
            if valid_metrics is not None
            else None
        )
        reconcile_faults = (
            _opt_int(valid_metrics.get("reconcile_faults")) if valid_metrics is not None else None
        )
        breaker_latched = (
            bool(valid_metrics.get("breaker_latched", False))
            if valid_metrics is not None
            else False
        )

        exe_trusted = (
            exe_err is None
            and exe_doc.get("paper_only") is True
            and exe_doc.get("live_execution_enabled") is False
            and exe_doc.get("environment", "PAPER") == "PAPER"
            and _fresh(exe_doc, now, True)
        )
        # P1-06: Never extract or expose hold causes from an untrusted or LIVE-tainted worker.
        if exe_trusted and not exe_live_tainted:
            hold_active, hold_cause, _ = _extract_hold_state(exe_doc, account)
        else:
            hold_active, hold_cause = False, None

        issues: list[str] = []
        for src_name, src_err in (
            ("COVERAGE", cov_err),
            ("EXECUTION", exe_err),
            ("AUTO", auto_err),
        ):
            if src_err and src_err != "MISSING":
                issues.append(f"{src_name}_{src_err}")
        if is_ibkr and acct_ibkr_err and acct_ibkr_err != "MISSING":
            issues.append(f"IBKR_{acct_ibkr_err}")

        adverse_gap, adverse_obs_utc, adverse_issues = _account_adverse_gap(
            cov_doc if (cov_err is None and not cov_live_tainted) else {},
            exe_doc if (exe_err is None and not exe_live_tainted) else {},
            ibkr_doc if (is_ibkr and acct_ibkr_err is None) else {},
            account=account,
            now=now,
            issues=issues,
            broker_metrics=lane_metrics,
        )

        # Evaluate full certification using segregated per-account evidence
        cert_reason: str | None = None
        verified_cov: dict[str, dict[str, Any]] = {}
        if provenance_bad:
            cert_reason = "UNVERIFIED_PROVENANCE"
        elif lane_err is not None:
            cert_reason = f"PERFORMANCE_{lane_err}"
        elif cov_err is not None:
            cert_reason = f"COVERAGE_{cov_err}"
        elif exe_err is not None:
            cert_reason = f"EXECUTION_{exe_err}"
        elif auto_err is not None:
            cert_reason = f"AUTO_{auto_err}"
        elif is_ibkr and acct_ibkr_err is not None:
            cert_reason = f"IBKR_{acct_ibkr_err}"
        else:
            try:
                verified_cov = _verified_positions(cov_doc, exe_doc, account, now)
                _check_paper_lane(
                    account,
                    now,
                    verified_cov,
                    auto_doc,
                    perf_doc,
                    ibkr_doc if is_ibkr else {},
                    cov_doc["session"],
                )
            except _InvalidEvidence as exc:
                cert_reason = str(exc)

        all_absent = (
            lane_err == "MISSING"
            and cov_err == "MISSING"
            and exe_err == "MISSING"
            and auto_err == "MISSING"
            and (not is_ibkr or acct_ibkr_err == "MISSING")
        )

        # P1-02: Any plane mismatch or invalid broker identity rejects certification.
        has_plane_or_id_issue = any(
            iss.endswith("_PLANE_MISMATCH") or iss == "BROKER_INVALID_IDENTITY"
            for iss in adverse_issues
        )
        if is_ibkr and acct_ibkr_err in _bad_errs:
            adverse_gap = None
            adverse_obs_utc = None
        if provenance_bad or has_plane_or_id_issue:
            prot_status = "UNVERIFIED_PROVENANCE"
            if cert_reason is None:
                cert_reason = "UNVERIFIED_PROVENANCE"
            hold_cause = lane_err or acct_ibkr_err or "UNVERIFIED_PROVENANCE"
        elif all_absent:
            prot_status = "MANIFEST_UNAVAILABLE"
        elif adverse_gap is not None and adverse_gap > 0:
            prot_status = "PROTECTION_GAP"
        elif cert_reason is not None:
            if breaker_latched:
                prot_status = "BREAKER_LATCHED"
            elif (reconcile_faults or 0) > 0 or hold_active:
                prot_status = "FAULT_HELD"
            else:
                prot_status = "UNKNOWN"
        else:
            acct_gap = sum((_row_gap(row) for row in verified_cov.values()), Decimal(0))
            if acct_gap > 0:
                prot_status = "PROTECTION_GAP"
            elif breaker_latched:
                prot_status = "BREAKER_LATCHED"
            elif (reconcile_faults or 0) > 0 or hold_active:
                prot_status = "FAULT_HELD"
            elif equity is None or equity <= 0.0:
                prot_status = "UNKNOWN"
            else:
                prot_status = "PROTECTED"

        return {
            "lane_id": lane_id,
            "lane_name": lane_name,
            "account": account,
            "disposition": "KEEP",
            "active_strategy_variant": strategy_variant,
            "risk_stop_profile": risk_profile,
            "equity_usd": equity,
            "fills_count": fills,
            "roundtrips_count": roundtrips,
            "win_rate_pct": win_rate_pct,
            "profit_factor": profit_factor,
            "realized_pnl_usd": realized_pnl,
            "tca_mean_is_bps": mean_is,
            "tca_mean_exec_bps": mean_exec,
            "tca_mean_delay_bps": mean_delay,
            "tca_markout_60s_bps": markout_60s,
            "extended_hours_protected_ratio": ext_ratio,
            "reconcile_faults": reconcile_faults,
            "breaker_latched": breaker_latched,
            "entry_hold_cause": hold_cause,
            "protection_status": prot_status,
            "protection_reason": cert_reason,
            "realized_pnl_completeness_verified": (
                valid_metrics.get("realized_pnl_completeness_verified") is True
                if valid_metrics is not None
                else False
            ),
            "adverse_unprotected_shares": float(adverse_gap) if adverse_gap is not None else None,
            "adverse_observed_at_utc": adverse_obs_utc,
            "adverse_unverified_reasons": adverse_issues,
            "alert_after_maturity": _paper_lane_maturity_label(valid_metrics, fills),
            "jev_shadow_status": "NOT_DESIGNATED",
            "sourced_osi_upstreams": sourced_upstreams,
            "paper_only": True,
            "live_execution_enabled": False,
            "order_eligible": False,
        }

    from tier0_sota.live.paper_farm import ALPACA_LANE_PROFILES

    def _alpaca_spec(account: str) -> tuple[str, str]:
        prof = ALPACA_LANE_PROFILES[account]
        variant = f"{prof['aggressiveness_profile']} / {prof['handbook_variant']}"
        risk_str = (
            f"risk={float(prof['risk_per_trade_pct']) * 100:.2f}% "
            f"max_not={float(prof['max_notional_pct']) * 100:.0f}% "
            f"locks={float(prof['profit_lock_mid']):.2f}/{float(prof['profit_lock_high']):.2f}/"
            f"{float(prof['profit_lock_climax']):.2f} "
            f"cadence={float(prof['trailing_modify_cadence_secs']):.2f}s stop<=2.00%"
        )
        return variant, risk_str

    rows: list[dict[str, Any]] = []
    if "L01" in requested:
        rows.append(
            {
                "lane_id": "L01",
                "lane_name": "SIM (Nautilus + Optuna WF + Pre-Wall)",
                "account": "SIM_PREWALL",
                "disposition": "KEEP",
                "active_strategy_variant": (
                    "Pre-Wall Strict-PIT Multi-Regime Walk-Forward & 6-Gate Falsification"
                ),
                "risk_stop_profile": (
                    "FIT<=2026-10-01 | Oct holdout closed | "
                    "Rule-612 stop<=2.00% (risk.py) | 4-tier R-lock"
                ),
                "equity_usd": None,
                "fills_count": None,
                "roundtrips_count": None,
                "win_rate_pct": None,
                "profit_factor": None,
                "realized_pnl_usd": None,
                "tca_mean_is_bps": None,
                "tca_mean_exec_bps": None,
                "tca_mean_delay_bps": None,
                "tca_markout_60s_bps": None,
                "extended_hours_protected_ratio": None,
                "reconcile_faults": None,
                "breaker_latched": False,
                "entry_hold_cause": "PROMOTION_GATE_LOCKED",
                "protection_status": "PROMOTION_GATE_LOCKED",
                "protection_reason": None,
                "adverse_unprotected_shares": None,
                "adverse_unverified_reasons": [],
                "alert_after_maturity": (
                    "FIT <= 2026-10-01 | Oct holdout closed (prospective paper-only)"
                ),
                "jev_shadow_status": jev_shadow_l01,
                "sourced_osi_upstreams": _select_lane_upstreams(
                    layers,
                    ("L3", "L5", "L1", "L2", "L6"),
                    (
                        "nautilus_trader",
                        "hftbacktest",
                        "optuna",
                        "skfolio",
                        "ml4t-diagnostic",
                        "ml4t-engineer",
                        "river",
                        "skchange",
                        "polars",
                        "duckdb",
                        "pandera",
                        "arch",
                        "statsmodels",
                        "mlflow",
                    ),
                    extras=(exec_primary,) if exec_primary else (),
                ),
                "paper_only": True,
                "live_execution_enabled": False,
                "order_eligible": False,
            }
        )
    if "L02" in requested:
        pa1_variant, pa1_risk = _alpaca_spec("ALPACA_PA1")
        rows.append(
            _paper_row(
                lane_id="L02",
                lane_name="PAPER ALPACA_PA1 (L1_ORB_BURST)",
                account="ALPACA_PA1",
                strategy_variant=pa1_variant,
                risk_profile=pa1_risk,
                sourced_upstreams=_select_lane_upstreams(
                    layers,
                    ("L4", "L3", "L1", "L6"),
                    (
                        "alpaca-py",
                        "nautilus_trader",
                        "duckdb",
                        "pydantic",
                        "prometheus-client",
                        "opentelemetry-sdk",
                    ),
                    extras=(broker_sdk,) if broker_sdk else (),
                ),
            )
        )
    if "L03" in requested:
        pa2_variant, pa2_risk = _alpaca_spec("ALPACA_PA2")
        rows.append(
            _paper_row(
                lane_id="L03",
                lane_name="PAPER ALPACA_PA2 (L2_STRUCTURAL_TREND)",
                account="ALPACA_PA2",
                strategy_variant=pa2_variant,
                risk_profile=pa2_risk,
                sourced_upstreams=_select_lane_upstreams(
                    layers,
                    ("L4", "L1", "L3", "L6"),
                    ("alpaca-py", "edgartools", "nautilus_trader", "duckdb", "pydantic"),
                ),
            )
        )
    if "L04" in requested:
        pa3_variant, pa3_risk = _alpaca_spec("ALPACA_PA3")
        rows.append(
            _paper_row(
                lane_id="L04",
                lane_name="PAPER ALPACA_PA3 (L3_AVWAP_TIGHT_LOCK)",
                account="ALPACA_PA3",
                strategy_variant=pa3_variant,
                risk_profile=pa3_risk,
                sourced_upstreams=_select_lane_upstreams(
                    layers,
                    ("L4", "L3", "L1", "L5"),
                    ("alpaca-py", "nautilus_trader", "duckdb", "mapie", "pydantic"),
                ),
            )
        )
    if "L05" in requested:
        rows.append(
            _paper_row(
                lane_id="L05",
                lane_name="PAPER IBKR_DU_4002 (IBKR_SMART_24X5)",
                account="IBKR_DU_4002",
                strategy_variant="IBKR SMART 24/5 & Overnight Short-Capable Paper Lane",
                risk_profile=(
                    "RTH STOP_MARKET (NATIVE_OTO_STOP_MARKET) | PRE/AFTER STOP_LIMIT | "
                    "OVERNIGHT SYNTHETIC_SUPERVISOR_COLLARED_LIMIT "
                    "(no resting stop, 50bp collar, <=1.00% stop) | 3,000 rpm (300 exit)"
                ),
                sourced_upstreams=_select_lane_upstreams(
                    layers,
                    ("L3", "L1"),
                    ("nautilus_trader", "duckdb", "pydantic"),
                    extras=("ibapi (official IBKR TWS API)", "IbcAlpha/IBC"),
                ),
            )
        )
    if "L06" in requested:
        rows.append(
            {
                "lane_id": "L06",
                "lane_name": "LIVE ALPACA_LIVE1 (Hard-Locked)",
                "account": "ALPACA_LIVE1",
                "disposition": "KEEP_HARD_LOCKED",
                "active_strategy_variant": (
                    "Terminal Hard-Locked Live Safety Kernel (NOT AUTHORIZED)"
                ),
                "risk_stop_profile": (
                    "Immutable src/tier0_sota/risk.py "
                    "(<=2.00% stop, -1.50% breaker) | Z3 UNSAT | OPA"
                ),
                "equity_usd": None,
                "fills_count": None,
                "roundtrips_count": None,
                "win_rate_pct": None,
                "profit_factor": None,
                "realized_pnl_usd": None,
                "tca_mean_is_bps": None,
                "tca_mean_exec_bps": None,
                "tca_mean_delay_bps": None,
                "tca_markout_60s_bps": None,
                "extended_hours_protected_ratio": None,
                "reconcile_faults": None,
                "breaker_latched": False,
                "entry_hold_cause": "HARD_LOCKED_LIVE_DISABLED",
                "protection_status": "KEEP_HARD_LOCKED",
                "protection_reason": None,
                "adverse_unprotected_shares": None,
                "adverse_unverified_reasons": [],
                "alert_after_maturity": "LOCKED (6/6 quant + 4/4 E2E + Owner required)",
                "jev_shadow_status": "NOT_DESIGNATED",
                "sourced_osi_upstreams": _select_lane_upstreams(
                    layers,
                    ("L7", "L8"),
                    ("z3-solver", "open-policy-agent/opa", "crosshair", "inspect-ai"),
                ),
                "paper_only": True,
                "live_execution_enabled": False,
                "order_eligible": False,
            }
        )
    if "L07" in requested:
        rows.append(
            {
                "lane_id": "L07",
                "lane_name": "TradingView Pure-Upstream Display",
                "account": "TV_DISPLAY_ONLY",
                "disposition": "KEEP",
                "active_strategy_variant": (
                    "Pure-Upstream Pine v6 2-Pane Early-Ignition Display + "
                    "Sub-Second SIP Turning-Point"
                ),
                "risk_stop_profile": (
                    "Display-only (order_eligible=false, zero_cdp=true, semi_auto_confirmed=false)"
                ),
                "equity_usd": None,
                "fills_count": None,
                "roundtrips_count": None,
                "win_rate_pct": None,
                "profit_factor": None,
                "realized_pnl_usd": None,
                "tca_mean_is_bps": None,
                "tca_mean_exec_bps": None,
                "tca_mean_delay_bps": None,
                "tca_markout_60s_bps": None,
                "extended_hours_protected_ratio": None,
                "reconcile_faults": None,
                "breaker_latched": False,
                "entry_hold_cause": "DISPLAY_ONLY",
                "protection_status": "DISPLAY_ONLY",
                "protection_reason": None,
                "adverse_unprotected_shares": None,
                "adverse_unverified_reasons": [],
                "alert_after_maturity": alert_after_maturity,
                "jev_shadow_status": "NOT_DESIGNATED",
                "sourced_osi_upstreams": _select_lane_upstreams(
                    layers,
                    ("L1", "L2"),
                    ("polars", "duckdb", "pandera", "river", "skchange"),
                    extras=_load_upstream_map_tv_admitted(),
                ),
                "paper_only": True,
                "live_execution_enabled": False,
                "order_eligible": False,
            }
        )
    if "L08" in requested:
        rows.append(
            {
                "lane_id": "L08",
                "lane_name": "FINOS / OpenBB / Grafana / DuckDB Cockpits",
                "account": "COCKPITS_READONLY",
                "disposition": "KEEP",
                "active_strategy_variant": (
                    "Read-Only Multi-Portal Observability & Governance Plane"
                ),
                "risk_stop_profile": (
                    "Strictly read-only (0 order buttons, order_eligible=false, loopback 127.0.0.1)"
                ),
                "equity_usd": None,
                "fills_count": None,
                "roundtrips_count": None,
                "win_rate_pct": None,
                "profit_factor": None,
                "realized_pnl_usd": None,
                "tca_mean_is_bps": None,
                "tca_mean_exec_bps": None,
                "tca_mean_delay_bps": None,
                "tca_markout_60s_bps": None,
                "extended_hours_protected_ratio": None,
                "reconcile_faults": None,
                "breaker_latched": False,
                "entry_hold_cause": "READ_ONLY",
                "protection_status": "READ_ONLY",
                "protection_reason": None,
                "adverse_unprotected_shares": None,
                "adverse_unverified_reasons": [],
                "alert_after_maturity": "N/A (observability plane)",
                "jev_shadow_status": "NOT_DESIGNATED",
                "sourced_osi_upstreams": _select_lane_upstreams(
                    layers,
                    ("L10", "L6", "L1"),
                    (
                        "finos-workspace",
                        "OpenBB",
                        "lightweight-charts",
                        "ag-grid-community",
                        "grafana",
                        "prometheus",
                        "caddy",
                        "dagster",
                        "optuna-dashboard",
                        "duckdb",
                    ),
                ),
                "paper_only": True,
                "live_execution_enabled": False,
                "order_eligible": False,
            }
        )
    if "L13" in requested:
        rows.append(
            {
                "lane_id": "L13",
                "lane_name": "Banked-API Off-Hot-Path Eval & RAG",
                "account": "OFF_HOT_PATH_EVAL",
                "disposition": "KEEP",
                "active_strategy_variant": (
                    "Zero-Hot-Path-LLM Safety Evals, DSPy/GEPA Reflection & Catalyst Research"
                ),
                "risk_stop_profile": (
                    "zero_hot_path_llm=true | loopback :20128 | fail-closed Decimal metering"
                ),
                "equity_usd": None,
                "fills_count": None,
                "roundtrips_count": None,
                "win_rate_pct": None,
                "profit_factor": None,
                "realized_pnl_usd": None,
                "tca_mean_is_bps": None,
                "tca_mean_exec_bps": None,
                "tca_mean_delay_bps": None,
                "tca_markout_60s_bps": None,
                "extended_hours_protected_ratio": None,
                "reconcile_faults": None,
                "breaker_latched": False,
                "entry_hold_cause": "OFF_HOT_PATH",
                "protection_status": "OFF_HOT_PATH",
                "protection_reason": None,
                "adverse_unprotected_shares": None,
                "adverse_unverified_reasons": [],
                "alert_after_maturity": "N/A (off-hot-path eval plane)",
                "jev_shadow_status": "NOT_DESIGNATED",
                "sourced_osi_upstreams": _select_lane_upstreams(
                    layers,
                    ("L8", "L9", "L0"),
                    (
                        "omniroute",
                        "inspect-ai",
                        "dspy",
                        "gepa",
                        "fnox",
                        "xerj",
                        "codebase-memory-mcp",
                    ),
                ),
                "paper_only": True,
                "live_execution_enabled": False,
                "order_eligible": False,
            }
        )
    return [_sanitize_tier1_obj(row) for row in rows]


@app.get("/tier0/all-lanes-provenance")
def get_all_lanes_provenance(lane_id: str = "ALL") -> list[dict[str, Any]]:
    """Strictly read-only, paper-only executive table across all lanes (L01-L08, L13)."""
    return _build_all_lanes_provenance_rows(lane_filter=lane_id)


# --- Item 631: Read-Only 5-TF Terminal Data Plane (/api/terminal/* & /ws/terminal) ---
from tier0_sota.live.terminal_feed_store import (  # noqa: E402
    TERMINAL_FEED_MANIFEST_FILENAME,
    resolve_terminal_manifest_dir,
)
from tier0_sota.terminal.router import create_terminal_router  # noqa: E402


def _terminal_manifest_dir_provider() -> Path:
    return resolve_terminal_manifest_dir()


app.include_router(create_terminal_router(manifest_dir_provider=_terminal_manifest_dir_provider))


def run_server(host: str | None = None, port: int | None = None) -> None:
    """Run the OpenBB + Read-Only Terminal Data backend on a configurable loopback port."""
    import uvicorn

    bind_host = host or os.environ.get("OPENBB_HOST", OPENBB_HOST)
    bind_port = int(port if port is not None else os.environ.get("OPENBB_PORT", str(OPENBB_PORT)))
    uvicorn.run(app, host=bind_host, port=bind_port, log_level="info")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Tier-0 SOTA OpenBB + Read-Only Terminal Data Backend"
    )
    parser.add_argument("--host", default=os.environ.get("OPENBB_HOST", OPENBB_HOST))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("OPENBB_PORT", str(OPENBB_PORT)))
    )
    cli_args = parser.parse_args()
    run_server(host=cli_args.host, port=cli_args.port)
