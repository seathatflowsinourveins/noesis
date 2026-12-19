"""Unified Paper Farm performance manifest, TCA aggregation & OTel/Prometheus telemetry."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections import OrderedDict, deque
from collections.abc import Collection, Generator, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple
from weakref import WeakKeyDictionary

import duckdb
import polars as pl
from opentelemetry.metrics import Observation
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    InMemoryMetricReader,
    MetricReader,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.resources import Resource
from prometheus_client import CollectorRegistry, Counter, Gauge, generate_latest

from tier0_sota import engine as eng
from tier0_sota.live.compounding_feedback import atomic_write_text
from tier0_sota.live.genai_model_labels import (
    ALLOWED_GENAI_PROVIDERS as _GENAI_ALLOWED_PROVIDERS,
)
from tier0_sota.live.genai_model_labels import (
    CANONICAL_GENAI_MODELS_BY_PROVIDER as _SHARED_CANONICAL_GENAI_MODELS_BY_PROVIDER,
)
from tier0_sota.live.genai_model_labels import (
    GENAI_OTHER_MODEL_BUCKET,
)
from tier0_sota.live.genai_model_labels import (
    canonicalize_genai_model_label as _SHARED_CANONICALIZE_GENAI_MODEL_LABEL,
)
from tier0_sota.live.paper_farm import (
    _NY_TZ,
    ADOPTED_EXTERNAL_RESIDUAL_STATUS,
    ALPACA_LANE_PROFILES,
    IBKR_PAPER_ACCOUNT,
    INTEGRITY_ERROR_PARK_REASON,
    NON_TCA_PARKED_RESOLUTION_REASONS,
    TEST_ORDER_FILL_RESOLUTION_REASONS,
    UNATTRIBUTABLE_FILL_RESOLUTION_REASONS,
    UNATTRIBUTED_LEGACY_EXIT_STATUS,
    _duckdb_filename,
    count_non_tca_resolved_parked_fills,
    daily_fuse_tripped,
    default_manifest_dir,
    open_bounded_duckdb,
)

LOG = logging.getLogger(__name__)
# The real class for ``isinstance``: tests freeze this module's clock by replacing ``datetime``
# with a wrapping mock, which is no type.
_DATETIME_TYPE: type[datetime] = datetime
ALL_FARM_ACCOUNTS: tuple[str, ...] = (*ALPACA_LANE_PROFILES.keys(), IBKR_PAPER_ACCOUNT)
PAPER_FARM_PERFORMANCE_SCHEMA_VERSION = "tier0.paper-farm-live-performance.v1"
PAPER_FARM_PERFORMANCE_DIGEST_FIELD = "payload_sha256"
PAPER_LANES_ONLY_PERFORMANCE_SCHEMA = "tier0.paper-lanes-only-performance.v1"
PAPER_LANES_ONLY_PERFORMANCE_MANIFEST_FILENAME = "paper_lanes_only_performance_manifest.json"
LIVE_LANE_PERFORMANCE_MANIFEST_SCHEMA = "tier0.live-lane-performance-manifest.v1"
LIVE_LANE_PERFORMANCE_MANIFEST_FILENAME = "live_lane_performance_manifest.json"
_DEC_ZERO = Decimal("0")
# Item 665 Bug 9 P1-3: (summary key, per-lane key, Prometheus name, help) for combined totals of
# parked fills adjudicated without a TCA row and of transient markout deferrals.
_NON_TCA_TOTAL_METRICS: tuple[tuple[str, str, str, str], ...] = (
    (
        "adjudicated_unowned_fills_total",
        "adjudicated_unowned_fills_count",
        "tier0_paper_farm_adjudicated_unowned_fills_total",
        "Combined parked fills adjudicated as unowned (no TCA row written)",
    ),
    (
        "non_tca_resolved_parked_fills_total",
        "non_tca_resolved_parked_fills_count",
        "tier0_paper_farm_non_tca_resolved_parked_fills_total",
        "Combined resolved parked fills without a TCA row",
    ),
    (
        "markout_refresh_deferrals_total",
        "markout_refresh_deferrals",
        "tier0_paper_farm_markout_refresh_deferrals_total",
        "Combined transient markout refresh deferrals",
    ),
)


def compute_paper_farm_performance_payload_sha256(payload: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 over canonical manifest JSON excluding the digest field."""
    body = {k: v for k, v in payload.items() if k != PAPER_FARM_PERFORMANCE_DIGEST_FIELD}
    canonical = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _write_performance_manifest_with_digest(path: Path, payload: dict[str, Any]) -> str:
    """Attach canonical `payload_sha256`, write manifest atomically, and emit SHA-256 witness."""
    payload[PAPER_FARM_PERFORMANCE_DIGEST_FIELD] = compute_paper_farm_performance_payload_sha256(
        payload
    )
    rendered = json.dumps(payload, indent=2) + "\n"
    _atomic_write_text(path, rendered)
    file_sha256 = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
    witness_path = path.with_name(f"{path.name}.sha256")
    _atomic_write_text(witness_path, f"{file_sha256}  {path.name}\n")
    return file_sha256


def _atomic_write_text(path: Path, text: str) -> None:
    atomic_write_text(path, text)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON with trailing newline."""
    _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_json(path, payload)


def _open_regular_nofollow_fd(path: Path, *, allowed_root: Path | None = None) -> int | None:
    """Open regular non-symlink file pinning intermediate dirs under allowed_root via dir_fd."""
    import stat as _stat

    no_follow = getattr(os, "O_NOFOLLOW", 0)
    o_dir = getattr(os, "O_DIRECTORY", 0)
    if path.is_symlink():
        return None
    if allowed_root is not None:
        if allowed_root.is_symlink() or ".." in path.parts or ".." in allowed_root.parts:
            return None
        walk_root = allowed_root
        try:
            rel_parts = path.relative_to(walk_root).parts
        except ValueError:
            walk_root = allowed_root.resolve(strict=False)
            try:
                rel_parts = path.relative_to(walk_root).parts
            except ValueError:
                return None
        root = walk_root
        if not rel_parts or any(part in ("", ".", "..") for part in rel_parts):
            return None
        cur = root
        for part in rel_parts:
            cur = cur / part
            if cur.is_symlink():
                return None
        try:
            cur_fd = os.open(root, os.O_RDONLY | o_dir | no_follow)
        except OSError:
            return None
        try:
            for part in rel_parts[:-1]:
                nxt_fd = os.open(part, os.O_RDONLY | o_dir | no_follow, dir_fd=cur_fd)
                os.close(cur_fd)
                cur_fd = nxt_fd
            file_fd = os.open(rel_parts[-1], os.O_RDONLY | no_follow, dir_fd=cur_fd)
            os.close(cur_fd)
        except OSError:
            with contextlib.suppress(OSError):
                os.close(cur_fd)
            return None
    else:
        parent = path.parent
        if parent.is_symlink():
            return None
        try:
            file_fd = os.open(path, os.O_RDONLY | no_follow)
        except OSError:
            return None
    try:
        st = os.fstat(file_fd)
        if not _stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            os.close(file_fd)
            return None
        return file_fd
    except OSError:
        with contextlib.suppress(OSError):
            os.close(file_fd)
        return None


_BLOCKED_LIVE_ACCT_NUM = "3570" + "54653"


class _UnsafeDuckDBError(OSError):
    """Security/containment/contamination rejection that must never fall back to snapshot."""


def _sidecar_snapshot_state(
    path: Path,
) -> tuple[tuple[str, int | None, int | None, int | None, int | None, int | None], ...]:
    """Validate and capture sidecar (.wal/.tmp) full generation states (incl. mtime/ctime)."""
    import stat as _stat

    states: list[tuple[str, int | None, int | None, int | None, int | None, int | None]] = []
    for sidecar in (path.with_name(path.name + ".wal"), path.with_name(path.name + ".tmp")):
        try:
            st_sc = sidecar.lstat()
        except FileNotFoundError:
            states.append((sidecar.name, None, None, None, None, None))
            continue
        except OSError as exc:
            raise _UnsafeDuckDBError("Unreadable DuckDB sidecar") from exc
        if _stat.S_ISLNK(st_sc.st_mode) or not _stat.S_ISREG(st_sc.st_mode) or st_sc.st_nlink != 1:
            raise _UnsafeDuckDBError("Unsafe DuckDB sidecar file type or hardlink")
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


def _validate_duckdb_sidecars_safe(path: Path) -> None:
    """Reject symlink, non-regular, or hardlinked DuckDB sidecars (.wal/.tmp)."""
    _sidecar_snapshot_state(path)


def _stat_gen(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        int(st.st_dev),
        int(st.st_ino),
        int(st.st_size),
        int(st.st_mtime_ns),
        int(st.st_ctime_ns),
    )


@contextlib.contextmanager
def _open_pinned_safe_duckdb(
    root: Path, path: Path
) -> Generator[tuple[duckdb.DuckDBPyConnection, int]]:
    """Open read-only DuckDB while pinning validated file descriptor under dir_fd containment."""
    import stat as _stat

    fd = _open_regular_nofollow_fd(path, allowed_root=root)
    if fd is None:
        raise _UnsafeDuckDBError("Unsafe or missing DuckDB path")
    conn: duckdb.DuckDBPyConnection | None = None
    try:
        sc_before = _sidecar_snapshot_state(path)
        st_fd = os.fstat(fd)
        st_p = path.lstat()
        gen_before = _stat_gen(st_fd)
        if (
            not _stat.S_ISREG(st_fd.st_mode)
            or st_fd.st_nlink != 1
            or (st_fd.st_dev, st_fd.st_ino) != (st_p.st_dev, st_p.st_ino)
        ):
            raise _UnsafeDuckDBError("DuckDB path inode mismatch before open")
        conn = open_bounded_duckdb(path, read_only=True)
        sc_mid = _sidecar_snapshot_state(path)
        st_fd_after = os.fstat(fd)
        st_p_after = path.lstat()
        if (
            _stat_gen(st_fd_after) != gen_before
            or (st_fd_after.st_dev, st_fd_after.st_ino) != (st_p_after.st_dev, st_p_after.st_ino)
            or sc_mid != sc_before
        ):
            raise _UnsafeDuckDBError("DuckDB path or sidecar changed during open")
        yield conn, fd
        sc_end = _sidecar_snapshot_state(path)
        st_fd_end = os.fstat(fd)
        st_p_end = path.lstat()
        if (
            _stat_gen(st_fd_end) != gen_before
            or (st_fd_end.st_dev, st_fd_end.st_ino) != (st_p_end.st_dev, st_p_end.st_ino)
            or sc_end != sc_before
        ):
            raise _UnsafeDuckDBError("DuckDB path or sidecar changed during query")
    finally:
        if conn is not None:
            with contextlib.suppress(OSError, duckdb.Error):
                conn.close()
        with contextlib.suppress(OSError):
            os.close(fd)


def _unique_json_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("DUPLICATE_JSON_KEY")
    return out


def _strict_json_float_no_underflow(raw_num: str) -> float:
    val = float(raw_num)
    if not math.isfinite(val) or (val == 0.0 and Decimal(raw_num) != _DEC_ZERO):
        raise ValueError("NON_FINITE_OR_UNDERFLOW_FLOAT")
    return val


def _strict_json_decimal(raw_num: str) -> Decimal:
    dec = Decimal(raw_num)
    if not dec.is_finite():
        raise ValueError("NON_FINITE_DECIMAL")
    return dec


def _read_json_safe(
    path: Path, *, allowed_root: Path | None = None, strict_decimal: bool = False
) -> dict[str, Any]:
    """Read a regular non-symlink JSON object fail-closed (no duplicates/underflow)."""
    fd = _open_regular_nofollow_fd(path, allowed_root=allowed_root)
    if fd is None:
        return {}
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            raw_txt = fh.read()
        raw = json.loads(
            raw_txt,
            object_pairs_hook=_unique_json_object_pairs,
            parse_float=_strict_json_decimal if strict_decimal else _strict_json_float_no_underflow,
        )
        return raw if isinstance(raw, dict) else {}
    except (
        OSError,
        json.JSONDecodeError,
        UnicodeDecodeError,
        RecursionError,
        ValueError,
        InvalidOperation,
    ):
        return {}


_INERT_LIVE_DESC_KEYS = frozenset(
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


def _is_inert_live_descriptor(key: Any, val: Any, *, parent_key: str, in_handles: bool) -> bool:
    if not (in_handles and parent_key in {"venues", "venue_order_handles"}):
        return False
    if str(key).strip().upper() != "ALPACA_LIVE_PRO_LINE_1000" or not isinstance(val, Mapping):
        return False
    if (
        val.get("executable_now") is not False
        or val.get("live_execution_enabled") is not False
        or val.get("paper_only") is not False
        or str(val.get("environment") or "").strip().upper() != "LIVE"
    ):
        return False
    for vk, vv in val.items():
        vkl = str(vk).strip().lower()
        if vkl not in _INERT_LIVE_DESC_KEYS:
            return False
        if vkl == "authorized_intents":
            if not isinstance(vv, (list, tuple)) or any(not isinstance(it, str) for it in vv):
                return False
        elif vkl == "live_tiers":
            if (
                not isinstance(vv, Mapping)
                or vv.get("tier3_autonomous_default", False) is not False
                or any(
                    not isinstance(tk, str)
                    or not isinstance(tv, bool)
                    or "live_execution" in tk.lower()
                    for tk, tv in vv.items()
                )
            ):
                return False
        elif isinstance(vv, (Mapping, list, tuple, set)) or (
            isinstance(vv, str) and "LIVE_EXECUTION_ENABLED=TRUE" in vv.upper()
        ):
            return False
    return True


def _doc_contains_forbidden_live_tokens(
    obj: Any, *, _parent_key: str = "", _in_handles: bool = False
) -> bool:
    if isinstance(obj, Mapping):
        if (
            ("paper_only" in obj and obj.get("paper_only") is not True)
            or ("live_execution_enabled" in obj and obj.get("live_execution_enabled") is not False)
            or ("order_eligible" in obj and obj.get("order_eligible") is not False)
        ):
            return True
        env_v = obj.get("environment")
        allowed_envs = (
            {"PAPER", "SANDBOX"} if _parent_key == "nautilus_sandbox_parity" else {"PAPER"}
        )
        if env_v is not None and str(env_v).strip().upper() not in allowed_envs:
            return True
        for k, v in obj.items():
            kl = str(k).strip().lower()
            if _is_inert_live_descriptor(k, v, parent_key=_parent_key, in_handles=_in_handles):
                continue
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
                and not isinstance(v, (Mapping, list, tuple))
            ):
                vu = str(v).strip().upper()
                if (
                    "ALPACA_LIVE1" in vu
                    or "LIVE_TIER1" in vu
                    or "LIVEONLY" in vu
                    or _BLOCKED_LIVE_ACCT_NUM in vu
                    or vu.startswith(("LIVE", "LV1_"))
                    or vu.endswith("_LIVE")
                    or (kl in {"venue", "venue_profile"} and vu == "ALPACA_LIVE_PRO_LINE_1000")
                ):
                    return True
            if (
                "live_tier1" in kl
                or "tier1_live" in kl
                or _BLOCKED_LIVE_ACCT_NUM in kl
                or "alpaca_live1" in kl
                or _doc_contains_forbidden_live_tokens(
                    v,
                    _parent_key=kl,
                    _in_handles=(_in_handles or kl == "venue_order_handles"),
                )
            ):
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
            ):
                vu = str(v).strip().upper()
                if (
                    "ALPACA_LIVE1" in vu
                    or "LIVE_TIER1" in vu
                    or _BLOCKED_LIVE_ACCT_NUM in vu
                    or vu.startswith(("LIVE", "LV1_"))
                    or vu.endswith("_LIVE")
                ):
                    return True
    elif isinstance(obj, list):
        return any(
            _doc_contains_forbidden_live_tokens(
                item, _parent_key=_parent_key, _in_handles=_in_handles
            )
            for item in obj
        )
    return False


_VALID_IBKR_PAPER_PORTS = frozenset({4002, 7497})
_LIVE_IBKR_PORTS = frozenset({4001, 7496})


def _has_live_or_invalid_ibkr_port(doc: Any) -> bool:
    """Return True if an IBKR status doc carries LIVE gateway ports (4001/7496) or endpoints."""
    port_keys = frozenset({"port", "ibkr_port", "tws_port", "gateway_port", "broker_port"})
    url_keys = frozenset({"endpoint", "host", "broker_endpoint", "gateway_url", "tws_endpoint"})

    def _walk(node: Any) -> bool:
        if isinstance(node, Mapping):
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
        elif isinstance(node, (list, tuple)):
            return any(_walk(it) for it in node)
        return False

    return _walk(doc)


def _is_unsafe_paper_source_doc(
    path: Path,
    doc: Mapping[str, Any],
    *,
    expected_account: str | None = None,
) -> bool:
    """Return True when a status/source path is a symlink or carries LIVE/mixed flags."""
    if path.is_symlink():
        return True
    if not doc:
        return False
    if (
        ("paper_only" in doc and doc.get("paper_only") is not True)
        or ("live_execution_enabled" in doc and doc.get("live_execution_enabled") is not False)
        or ("order_eligible" in doc and doc.get("order_eligible") is not False)
    ):
        return True
    sv = str(doc.get("schema_version") or "").strip().lower()
    if sv and "live" in sv and "paper" not in sv and sv != "tier0.live-half-auto-tickets.v1":
        return True
    env_val = doc.get("environment")
    if env_val is not None and str(env_val).strip().upper() != "PAPER":
        return True
    if _doc_contains_forbidden_live_tokens(doc):
        return True
    exp_acct = str(expected_account or "").strip().upper()
    exp_short = (
        exp_acct.removeprefix("ALPACA_")
        if exp_acct.startswith("ALPACA_")
        else ("IBKR" if exp_acct == IBKR_PAPER_ACCOUNT else exp_acct)
    )
    exp_lane = (
        str(ALPACA_LANE_PROFILES[exp_acct]["lane_id"]).strip().upper()
        if exp_acct in ALPACA_LANE_PROFILES
        else ("IBKR_SMART_24X5" if exp_acct == IBKR_PAPER_ACCOUNT else "")
    )
    exp_lane_short = (
        exp_lane.split("_", 1)[0]
        if exp_acct in ALPACA_LANE_PROFILES
        else ("IBKR" if exp_acct == IBKR_PAPER_ACCOUNT else "")
    )
    allowed_accts = {tok for tok in (exp_acct, exp_short) if tok}
    allowed_lanes = {tok for tok in (exp_lane, exp_lane_short, exp_acct, exp_short) if tok}

    def _walk_identity(node: Any) -> bool:
        if isinstance(node, Mapping):
            for k_raw, v_raw in node.items():
                kl = str(k_raw).strip().lower()
                if kl in {"account", "account_alias", "account_id"} and v_raw is not None:
                    vs = str(v_raw).strip()
                    if vs:
                        vu = vs.upper()
                        if "LIVE" in vu or vs == _BLOCKED_LIVE_ACCT_NUM or vu.startswith("LV"):
                            return True
                        if exp_acct:
                            if kl in {"account", "account_alias"} and vu != exp_acct:
                                return True
                            if kl == "account_id":
                                is_du = bool(re.fullmatch(r"DU[A-Z0-9]{4,}", vu))
                                if exp_acct == IBKR_PAPER_ACCOUNT:
                                    if not is_du and vu not in allowed_accts:
                                        return True
                                elif vu not in allowed_accts:
                                    return True
                elif kl in {"lane", "lane_id", "strategy_profile"} and v_raw is not None:
                    vu = str(v_raw).strip().upper()
                    if vu:
                        if "LIVE" in vu or _BLOCKED_LIVE_ACCT_NUM in vu or vu.startswith("LV"):
                            return True
                        if (
                            exp_lane
                            and vu not in allowed_lanes
                            and (
                                vu in {"IBKR", "PA1", "PA2", "PA3", "L1", "L2", "L3"}
                                or vu.startswith(
                                    (
                                        "L1_",
                                        "L2_",
                                        "L3_",
                                        "IBKR_",
                                        "ALPACA_",
                                        "PA1",
                                        "PA2",
                                        "PA3",
                                        "DU",
                                    )
                                )
                            )
                        ):
                            return True
                elif _walk_identity(v_raw):
                    return True
        elif isinstance(node, (list, tuple)):
            return any(_walk_identity(it) for it in node)
        return False

    if _walk_identity(doc):
        return True
    if exp_acct == IBKR_PAPER_ACCOUNT:
        du_ids: set[str] = set()

        def _collect_dus(node: Any) -> None:
            if isinstance(node, Mapping):
                aid = node.get("account_id")
                if isinstance(aid, str) and aid.strip():
                    du_ids.add(aid.strip().upper())
                for vv in node.values():
                    _collect_dus(vv)
            elif isinstance(node, (list, tuple)):
                for it in node:
                    _collect_dus(it)

        _collect_dus(doc)
        if len(du_ids) > 1 or any(not re.fullmatch(r"DU[A-Z0-9]{4,}", d) for d in du_ids):
            return True
        if _has_live_or_invalid_ibkr_port(doc):
            return True
    return False


def _is_affirmatively_verified_paper_doc(
    path: Path,
    doc: Mapping[str, Any],
    *,
    now_utc: datetime,
    expected_account: str | None = None,
    max_age_secs: float = 180.0,
) -> bool:
    """Require non-symlink regular file + affirmative paper custody flags, freshness & identity."""
    if not doc or _is_unsafe_paper_source_doc(path, doc, expected_account=expected_account):
        return False
    env_raw = doc.get("environment")
    if (
        doc.get("paper_only") is not True
        or doc.get("live_execution_enabled") is not False
        or doc.get("order_eligible", False) is not False
        or doc.get("semi_auto_confirmed", False) is not False
        or (env_raw is not None and str(env_raw).strip().upper() != "PAPER")
    ):
        return False
    gen_ts = _parse_receipt_iso_utc(doc.get("generated_at_utc"))
    if gen_ts is None:
        return False
    age = now_utc.timestamp() - gen_ts
    if not (-60.0 <= age <= max_age_secs):
        return False
    for obs_k in ("observed_at_utc", "status_observed_at_utc", "last_observer_utc"):
        if obs_k in doc and doc.get(obs_k) is not None:
            obs_ts = _parse_receipt_iso_utc(doc.get(obs_k))
            if obs_ts is None or not (-60.0 <= (now_utc.timestamp() - obs_ts) <= max_age_secs):
                return False
    if expected_account is not None:
        alias = str(doc.get("account_alias") or doc.get("account") or "").strip()
        if alias != expected_account:
            return False
        if expected_account == IBKR_PAPER_ACCOUNT:
            acct_id_s = str(doc.get("account_id") or "").strip()
            if not re.fullmatch(r"DU[A-Z0-9]{4,}", acct_id_s) or _has_live_or_invalid_ibkr_port(
                doc
            ):
                return False
    return True


def _percentile_decimal(values: list[Decimal], quantile: Decimal) -> Decimal:
    """Deterministic linear-interpolated Decimal quantile (returns 0 on empty)."""
    if not values:
        return _DEC_ZERO
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = quantile * Decimal(len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - Decimal(lo)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _mean_decimal(values: list[Decimal]) -> Decimal:
    if not values:
        return _DEC_ZERO
    return sum(values, _DEC_ZERO) / Decimal(len(values))


def _parse_optional_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _to_dec(val: Any) -> Decimal:
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))


def _summarize_tca_fill_details(details: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Perold order-level, notional-weighted, and liquid >=$10 TCA metrics in Decimal.

    A fill recorded without an arrival quote has no implementation shortfall (``is_bps`` is
    ``None``): it is no sample of these statistics and is never read as zero.
    """
    details = [row for row in details if row.get("is_bps") is not None]
    if not details:
        return {
            "unique_orders_count": 0,
            "order_mean_is_bps": None,
            "order_median_is_bps": None,
            "notional_weighted_is_bps": None,
            "mean_execution_bps": None,
            "order_mean_execution_bps": None,
            "mean_delay_bps": None,
            "liquid_ge10_fills_count": 0,
            "liquid_ge10_orders_count": 0,
            "liquid_ge10_mean_is_bps": None,
            "liquid_ge10_order_mean_is_bps": None,
            "liquid_ge10_notional_weighted_is_bps": None,
        }

    def _agg(sub: list[dict[str, Any]]) -> tuple[int, Decimal, Decimal, Decimal, Decimal, Decimal]:
        if not sub:
            return 0, _DEC_ZERO, _DEC_ZERO, _DEC_ZERO, _DEC_ZERO, _DEC_ZERO
        by_order: dict[tuple[str, str], list[dict[str, Any]]] = {}
        notional_sum = _DEC_ZERO
        notional_is_num = _DEC_ZERO
        for idx, row in enumerate(sub):
            oid = str(row.get("broker_order_id") or f"row-{idx}")
            acct = str(row.get("account") or "")
            by_order.setdefault((acct, oid), []).append(row)
            qty_d: Decimal = row["filled_qty"]
            px_d: Decimal = row["fill_price"]
            is_d: Decimal = row["is_bps"]
            if qty_d > _DEC_ZERO and px_d > _DEC_ZERO:
                notional = qty_d * px_d
                notional_sum += notional
                notional_is_num += is_d * notional
        ord_is_vals: list[Decimal] = []
        ord_exec_vals: list[Decimal] = []
        for rows_o in by_order.values():
            q_tot = sum((r["filled_qty"] for r in rows_o if r["filled_qty"] > _DEC_ZERO), _DEC_ZERO)
            if q_tot > _DEC_ZERO:
                w_is = sum((r["is_bps"] * r["filled_qty"] for r in rows_o), _DEC_ZERO) / q_tot
                w_ex = (
                    sum((r["execution_bps"] * r["filled_qty"] for r in rows_o), _DEC_ZERO) / q_tot
                )
            else:
                w_is = _mean_decimal([r["is_bps"] for r in rows_o])
                w_ex = _mean_decimal([r["execution_bps"] for r in rows_o])
            ord_is_vals.append(w_is)
            ord_exec_vals.append(w_ex)
        nw_is = (
            (notional_is_num / notional_sum)
            if notional_sum > _DEC_ZERO
            else _mean_decimal(ord_is_vals)
        )
        return (
            len(by_order),
            _mean_decimal(ord_is_vals),
            _percentile_decimal(ord_is_vals, Decimal("0.50")),
            nw_is,
            _mean_decimal(ord_exec_vals),
            _mean_decimal([r["is_bps"] for r in sub]),
        )

    ord_n, ord_mean_is, ord_med_is, nw_is, ord_mean_exec, _ = _agg(details)
    liq_rows = [r for r in details if r["fill_price"] >= Decimal("10")]
    liq_ord_n, liq_ord_is, _, liq_nw_is, _, liq_row_is = _agg(liq_rows)
    return {
        "unique_orders_count": ord_n,
        "order_mean_is_bps": round(float(ord_mean_is), 6),
        "order_median_is_bps": round(float(ord_med_is), 6),
        "notional_weighted_is_bps": round(float(nw_is), 6),
        "mean_execution_bps": round(float(_mean_decimal([r["execution_bps"] for r in details])), 6),
        "order_mean_execution_bps": round(float(ord_mean_exec), 6),
        "mean_delay_bps": round(float(_mean_decimal([r["delay_bps"] for r in details])), 6),
        "liquid_ge10_fills_count": len(liq_rows),
        "liquid_ge10_orders_count": liq_ord_n,
        "liquid_ge10_mean_is_bps": round(float(liq_row_is), 6),
        "liquid_ge10_order_mean_is_bps": round(float(liq_ord_is), 6),
        "liquid_ge10_notional_weighted_is_bps": round(float(liq_nw_is), 6),
    }


_FIFO_BUY_SIDES = frozenset({"BUY", "BUY_TO_COVER", "COVER", "LONG"})
_FIFO_SELL_SIDES = frozenset({"SELL", "SELL_SHORT", "SHORT", "SELL_TO_CLOSE"})


def compute_fifo_roundtrip_attribution(
    fill_details: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute exact FIFO matched round-trip PnL, win/loss stats & profit factor in Decimal.

    Lots are matched chronologically per ``(account, symbol)``. Open unmatched inventory
    never invents unrealized PnL.
    """
    ordered = sorted(
        enumerate(fill_details),
        key=lambda pair: (str(pair[1].get("ts_utc") or ""), pair[0]),
    )
    open_lots: dict[tuple[str, str], deque[list[Any]]] = {}
    roundtrips = 0
    win_count = 0
    loss_count = 0
    total_pnl = _DEC_ZERO
    gross_win = _DEC_ZERO
    gross_loss = _DEC_ZERO
    by_symbol: dict[str, dict[str, Any]] = {}

    for _idx, fill in ordered:
        symbol = str(fill.get("symbol") or "").strip().upper()
        side = str(fill.get("side") or "").strip().upper()
        if not symbol or (side not in _FIFO_BUY_SIDES and side not in _FIFO_SELL_SIDES):
            continue
        qty = _to_dec(fill.get("filled_qty"))
        price = _to_dec(fill.get("fill_price"))
        if qty <= _DEC_ZERO or price <= _DEC_ZERO:
            continue

        account = str(fill.get("account") or "").strip().upper()
        signed_side = 1 if side in _FIFO_BUY_SIDES else -1
        total_fee = _to_dec(fill.get("commission_usd")) + _to_dec(fill.get("borrow_fee_usd"))
        fee_per_unit = total_fee / qty

        dq = open_lots.setdefault((account, symbol), deque())
        rem_qty = qty
        matched_qty = _DEC_ZERO
        matched_pnl = _DEC_ZERO

        while rem_qty > _DEC_ZERO and dq and dq[0][0] != signed_side:
            lot = dq[0]
            lot_side = int(lot[0])
            lot_qty: Decimal = lot[1]
            lot_price: Decimal = lot[2]
            lot_fee_per_unit: Decimal = lot[3]
            slice_qty = rem_qty if rem_qty <= lot_qty else lot_qty
            gross_slice = (
                (price - lot_price) * slice_qty
                if lot_side == 1
                else (lot_price - price) * slice_qty
            )
            fee_slice = (lot_fee_per_unit + fee_per_unit) * slice_qty
            matched_pnl += gross_slice - fee_slice
            matched_qty += slice_qty
            rem_qty -= slice_qty
            if lot_qty - slice_qty <= _DEC_ZERO:
                dq.popleft()
            else:
                lot[1] = lot_qty - slice_qty

        if matched_qty > _DEC_ZERO:
            roundtrips += 1
            total_pnl += matched_pnl
            sym_rec = by_symbol.setdefault(
                symbol,
                {
                    "symbol": symbol,
                    "roundtrips": 0,
                    "win_count": 0,
                    "loss_count": 0,
                    "_pnl": _DEC_ZERO,
                },
            )
            sym_rec["roundtrips"] += 1
            sym_rec["_pnl"] += matched_pnl
            if matched_pnl > _DEC_ZERO:
                win_count += 1
                gross_win += matched_pnl
                sym_rec["win_count"] += 1
            elif matched_pnl < _DEC_ZERO:
                loss_count += 1
                gross_loss += abs(matched_pnl)
                sym_rec["loss_count"] += 1

        if rem_qty > _DEC_ZERO:
            dq.append([signed_side, rem_qty, price, fee_per_unit])

    per_symbol_pnl: dict[str, dict[str, Any]] = {}
    for sym in sorted(by_symbol):
        rec = by_symbol[sym]
        rts_s = int(rec["roundtrips"])
        wins_s = int(rec["win_count"])
        per_symbol_pnl[sym] = {
            "symbol": sym,
            "roundtrips": rts_s,
            "win_count": wins_s,
            "loss_count": int(rec["loss_count"]),
            "win_rate": round(wins_s / rts_s, 6) if rts_s > 0 else 0.0,
            "realized_pnl_usd": round(float(rec["_pnl"]), 2),
        }

    open_inventory_lots = sum(len(q) for q in open_lots.values())
    win_rate = round(win_count / roundtrips, 6) if roundtrips > 0 else 0.0
    profit_factor = round(float(gross_win / gross_loss), 4) if gross_loss > _DEC_ZERO else None
    avg_win_usd = round(float(gross_win / win_count), 4) if win_count > 0 else 0.0
    avg_loss_usd = round(float(-gross_loss / loss_count), 4) if loss_count > 0 else 0.0
    expectancy_usd = round(float(total_pnl / roundtrips), 4) if roundtrips > 0 else 0.0

    return {
        "roundtrips": roundtrips,
        "win_count": win_count,
        "loss_count": loss_count,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "avg_win_usd": avg_win_usd,
        "avg_loss_usd": avg_loss_usd,
        "expectancy_usd": expectancy_usd,
        "realized_pnl_usd": round(float(total_pnl), 2),
        "open_inventory_lots": open_inventory_lots,
        "per_symbol_roundtrip_pnl": per_symbol_pnl,
    }


# ---------------------------------------------------------------------------
# Audit 799: per-lane flat accounting anchor and broker-vs-ledger inventory parity
# ---------------------------------------------------------------------------
PAPER_FLAT_ANCHOR_AUDIT_REF = "AUDIT-799"
# Independent Audit 799 proved every Alpaca PAPER lane held 0 broker shares in every symbol at
# this instant, with 0 missing strategy fills and 0 phantom ledger fills from it forward. Realized
# P&L and profit factor are provable from the anchor on; rows before it stay in the ledger
# untouched and are reported as incomplete, never deleted and never backfilled.
PAPER_LANE_FLAT_ANCHORS_UTC: Mapping[str, str] = MappingProxyType(
    {
        "ALPACA_PA1": "2026-12-08T17:38:02+00:00",
        "ALPACA_PA2": "2026-12-08T17:38:02+00:00",
        "ALPACA_PA3": "2026-12-08T17:38:02+00:00",
    }
)
PRE_ANCHOR_INCOMPLETE = "INCOMPLETE_PRE_ANCHOR"
PRE_ANCHOR_NO_FILLS = "NO_PRE_ANCHOR_FILLS"
PRE_ANCHOR_NO_FLAT_ANCHOR = "NO_FLAT_ANCHOR"
ANCHORED_CLASSIFIED_TEST_FILL = "classified_test_fill"
ANCHORED_ADOPTED_TEST_EXIT_RESIDUAL = "adopted_test_exit_residual"
ANCHORED_ADOPTED_EXTERNAL_RESIDUAL = "adopted_external_residual"
# Share deltas at or below this are floating-point dust, not a divergence.
INVENTORY_PARITY_DUST_SHARES = Decimal("0.000001")
# A naive ledger timestamp carries no offset; it is placed before the anchor only when it is
# before it in every time zone, and counts as unusable otherwise.
_NAIVE_TS_ANCHOR_MARGIN = timedelta(days=1)


class AnchoredFillExclusion(NamedTuple):
    """One ledger fill kept out of anchored accounting, by explicit identity and for a reason.

    A row is excluded only when its account, order id, execution id, symbol and signed share
    quantity (buy ``+``, sell ``-``) all equal the entry. Nothing is matched by pattern.
    """

    account: str
    order_id: str
    execution_id: str
    symbol: str
    signed_qty: Decimal
    classification: str
    reason: str
    audit_ref: str


# The one documented residual: the daemon adopted a position a ``noesis-e2e-ctick-`` test order
# had opened on ALPACA_PA2 and closed it with its own exit, so the exit is a ledger fill while the
# opening test fill is not a strategy fill. Left in, it would read as 18 CSCO shares sold short.
PAPER_ANCHORED_FILL_EXCLUSIONS: tuple[AnchoredFillExclusion, ...] = (
    AnchoredFillExclusion(
        account="ALPACA_PA2",
        order_id="6255b679-c56c-412b-942c-c234e32b8870",
        execution_id="20261209120255408::f22eeec5-fc83-4c56-b6e8-c2e546f0b2d9",
        symbol="CSCO",
        signed_qty=Decimal("-18"),
        classification=ANCHORED_ADOPTED_TEST_EXIT_RESIDUAL,
        reason=(
            "daemon-adopted exit of a noesis-e2e-ctick- test position; its opening test fill "
            "is not a strategy fill"
        ),
        audit_ref=PAPER_FLAT_ANCHOR_AUDIT_REF,
    ),
)


def _exclusion_ids(entry: AnchoredFillExclusion) -> tuple[str, str] | None:
    """An exclusion entry's ``(execution_id, order_id)`` stripped; ``None`` when either is blank.

    An entry without both ids can never match a fill: a blank id would match every row that
    lacks one.
    """
    execution_id = str(entry.execution_id or "").strip()
    order_id = str(entry.order_id or "").strip()
    if not execution_id or not order_id:
        return None
    return execution_id, order_id


def _parse_flat_anchor(raw: datetime | str | None, *, account: str) -> datetime | None:
    """An anchor as aware UTC; a naive or malformed anchor is a configuration error and raises."""
    if raw is None:
        return None
    if isinstance(raw, _DATETIME_TYPE):
        parsed = raw
    else:
        text = str(raw).strip()
        if not text:
            return None
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"Flat anchor of {account} must be timezone-aware")
    return parsed.astimezone(UTC)


def resolve_flat_anchor_utc(
    account: str,
    flat_anchors: Mapping[str, datetime | str | None] | None = None,
) -> datetime | None:
    """The flat accounting anchor of ``account`` (aware UTC), or ``None`` when it has none.

    ``flat_anchors`` overrides the canonical ``PAPER_LANE_FLAT_ANCHORS_UTC`` per account (tests,
    a lane that is anchored later); an explicit ``None`` leaves that account without an anchor.
    """
    key = str(account or "").strip().upper()
    if flat_anchors is not None and key in flat_anchors:
        return _parse_flat_anchor(flat_anchors[key], account=key)
    return _parse_flat_anchor(PAPER_LANE_FLAT_ANCHORS_UTC.get(key), account=key)


def _ledger_fill_instant(raw: Any) -> tuple[datetime | None, bool]:
    """A ledger ``ts_utc`` as ``(instant, is_naive)``; ``(None, False)`` when it states none."""
    if isinstance(raw, _DATETIME_TYPE):
        parsed = raw
    else:
        text = str(raw or "").strip()
        if not text:
            return None, False
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None, False
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        # A ``tzinfo`` that yields no offset states no instant either: naive.
        return parsed.replace(tzinfo=None), True
    return parsed.astimezone(UTC), False


def _opt_decimal(raw: Any) -> Decimal | None:
    """``raw`` as a finite Decimal; ``None`` when it states no number."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = raw if isinstance(raw, Decimal) else Decimal(str(raw))
    except (InvalidOperation, ValueError):
        return None
    return value if value.is_finite() else None


def _share_float(value: Decimal) -> float:
    return float(round(value, 6))


def compute_anchored_lane_accounting(
    ledger_rows: Sequence[Mapping[str, Any]],
    *,
    account: str,
    flat_anchor_utc: datetime | str | None,
    test_execution_ids: Collection[str] = (),
    test_order_ids: Collection[str] = (),
    exclusions: Sequence[AnchoredFillExclusion] = PAPER_ANCHORED_FILL_EXCLUSIONS,
) -> dict[str, Any]:
    """FIFO realized P&L, profit factor and net share position of one lane from its anchor on.

    ``ledger_rows`` are the lane's ``paper_tca_fills`` rows as read (``ts_utc``,
    ``broker_order_id``, ``execution_id``, ``symbol``, ``side``, ``filled_qty``, ``fill_price``,
    ``commission_usd``, ``borrow_fee_usd``). Nothing is written.

    * A row before the anchor is left out and counted (``pre_anchor_fills_count``).
    * A row at or after it is left out only by explicit classification, and every such row is
      listed: a test script's fill (its execution or order id is a ``test_order_fill`` row of
      the lane) or an ``exclusions`` entry it equals in full. Ids are compared stripped, and a
      blank id never matches anything.
    * A row that cannot be placed or matched (no usable timestamp, symbol, side, quantity or
      price, or an exclusion entry it equals only in part) is never dropped silently: it is
      counted in ``anchored_unusable_fills_count``, which a caller must treat as "not complete".

    Without an anchor nothing is anchored: every figure is zero and the status says so.
    """
    acct = str(account or "").strip().upper()
    anchor = _parse_flat_anchor(flat_anchor_utc, account=acct)
    out: dict[str, Any] = {
        "flat_anchor_utc": anchor.isoformat() if anchor is not None else None,
        "anchored_realized_pnl_usd": 0.0,
        "anchored_profit_factor": None,
        "anchored_roundtrips_count": 0,
        "anchored_wins_count": 0,
        "anchored_losses_count": 0,
        "anchored_open_lots_count": 0,
        "anchored_fills_count": 0,
        "pre_anchor_fills_count": 0,
        "pre_anchor_completeness_status": PRE_ANCHOR_NO_FLAT_ANCHOR,
        "anchored_excluded_fills_count": 0,
        "anchored_excluded_fills": [],
        "anchored_excluded_fills_by_classification": {},
        "anchored_unusable_fills_count": 0,
        "anchored_unusable_fills_by_reason": {},
        "anchored_ledger_net_qty_by_symbol": {},
        "_anchored_fills": [],
        "_ledger_net_qty": {},
    }
    if anchor is None:
        return out
    test_exec = {str(e).strip() for e in test_execution_ids if e and str(e).strip()}
    test_orders = {str(o).strip() for o in test_order_ids if o and str(o).strip()}
    lane_exclusions = [ex for ex in exclusions if ex.account.strip().upper() == acct]
    anchor_naive = anchor.replace(tzinfo=None)
    included: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    unusable: dict[str, int] = {}
    net: dict[str, Decimal] = {}
    pre_anchor = 0

    def _unusable(reason: str) -> None:
        unusable[reason] = unusable.get(reason, 0) + 1

    for row in ledger_rows:
        row_account = str(row.get("account") or "").strip().upper()
        if row_account and row_account != acct:
            _unusable("other_account")
            continue
        instant, is_naive = _ledger_fill_instant(row.get("ts_utc"))
        if instant is None:
            _unusable("unparseable_ts")
            continue
        if is_naive:
            if instant + _NAIVE_TS_ANCHOR_MARGIN < anchor_naive:
                pre_anchor += 1
            else:
                _unusable("naive_ts_not_provably_pre_anchor")
            continue
        if instant < anchor:
            pre_anchor += 1
            continue
        symbol = str(row.get("symbol") or "").strip().upper()
        side = str(row.get("side") or "").strip().upper()
        qty = _opt_decimal(row.get("filled_qty"))
        price = _opt_decimal(row.get("fill_price"))
        execution_id = str(row.get("execution_id") or "").strip()
        order_id = str(row.get("broker_order_id") or "").strip()
        sign = 1 if side in _FIFO_BUY_SIDES else -1 if side in _FIFO_SELL_SIDES else 0
        signed_qty = qty * sign if qty is not None and qty > _DEC_ZERO and sign != 0 else None
        classification: str | None = None
        audit_ref: str | None = None
        partial_exclusion_match = False
        if execution_id and order_id:
            for ex in lane_exclusions:
                if (execution_id, order_id) != _exclusion_ids(ex):
                    continue
                if symbol == ex.symbol.strip().upper() and signed_qty == ex.signed_qty:
                    classification, audit_ref = ex.classification, ex.audit_ref
                else:
                    partial_exclusion_match = True
                break
        if (
            classification is None
            and not partial_exclusion_match
            and (
                str(row.get("attribution_status") or "").strip().lower()
                == ADOPTED_EXTERNAL_RESIDUAL_STATUS
                or str(row.get("owner_client_order_id") or "").strip().startswith("adopted-")
            )
        ):
            classification = ANCHORED_ADOPTED_EXTERNAL_RESIDUAL
            audit_ref = "ITEM-1027"
        if (
            classification is None
            and not partial_exclusion_match
            and (
                (execution_id and execution_id in test_exec)
                or (order_id and order_id in test_orders)
            )
        ):
            classification = ANCHORED_CLASSIFIED_TEST_FILL
        if classification is not None:
            excluded.append(
                {
                    "execution_id": execution_id or None,
                    "broker_order_id": order_id or None,
                    "symbol": symbol,
                    "signed_qty": (_share_float(signed_qty) if signed_qty is not None else None),
                    "classification": classification,
                    "audit_ref": audit_ref,
                }
            )
            continue
        if partial_exclusion_match:
            _unusable("exclusion_identity_mismatch")
            continue
        if not symbol:
            _unusable("no_symbol")
            continue
        if sign == 0:
            _unusable("unknown_side")
            continue
        if qty is None or qty <= _DEC_ZERO or signed_qty is None:
            _unusable("no_positive_quantity")
            continue
        if price is None or price <= _DEC_ZERO:
            _unusable("no_positive_price")
            continue
        net[symbol] = net.get(symbol, _DEC_ZERO) + signed_qty
        included.append(
            {
                # One fixed-width UTC form, so the FIFO's text order is the time order.
                "ts_utc": instant.isoformat(timespec="microseconds"),
                "account": acct,
                "broker_order_id": order_id,
                "execution_id": execution_id or None,
                "symbol": symbol,
                "side": side,
                "filled_qty": qty,
                "fill_price": price,
                "commission_usd": _opt_decimal(row.get("commission_usd")) or _DEC_ZERO,
                "borrow_fee_usd": _opt_decimal(row.get("borrow_fee_usd")) or _DEC_ZERO,
            }
        )

    fifo = compute_fifo_roundtrip_attribution(included)
    by_class: dict[str, int] = {}
    for item in excluded:
        by_class[item["classification"]] = by_class.get(item["classification"], 0) + 1
    net_nonzero = {sym: qty for sym, qty in net.items() if qty != _DEC_ZERO}
    out.update(
        {
            "anchored_realized_pnl_usd": fifo["realized_pnl_usd"],
            "anchored_profit_factor": fifo["profit_factor"],
            "anchored_roundtrips_count": int(fifo["roundtrips"]),
            "anchored_wins_count": int(fifo["win_count"]),
            "anchored_losses_count": int(fifo["loss_count"]),
            "anchored_open_lots_count": int(fifo["open_inventory_lots"]),
            "anchored_fills_count": len(included),
            "pre_anchor_fills_count": pre_anchor,
            "pre_anchor_completeness_status": (
                PRE_ANCHOR_INCOMPLETE if pre_anchor > 0 else PRE_ANCHOR_NO_FILLS
            ),
            "anchored_excluded_fills_count": len(excluded),
            "anchored_excluded_fills": sorted(
                excluded,
                key=lambda item: (str(item["symbol"]), str(item["execution_id"] or "")),
            ),
            "anchored_excluded_fills_by_classification": dict(sorted(by_class.items())),
            "anchored_unusable_fills_count": sum(unusable.values()),
            "anchored_unusable_fills_by_reason": dict(sorted(unusable.items())),
            "anchored_ledger_net_qty_by_symbol": {
                sym: _share_float(net_nonzero[sym]) for sym in sorted(net_nonzero)
            },
            "_anchored_fills": included,
            "_ledger_net_qty": net_nonzero,
        }
    )
    return out


def _position_signed_qty(raw: Any) -> Decimal | None:
    """Signed shares of one broker position (long ``+``, short ``-``); ``None`` when unreadable.

    ``raw`` is a number or a position (object or mapping) with ``qty`` and, optionally, ``side``.
    The sign follows ``side`` when the broker states one; a quantity whose own sign contradicts
    a stated ``long`` side is unreadable.
    """
    if isinstance(raw, Mapping):
        qty_raw, side_raw = raw.get("qty"), raw.get("side")
    elif isinstance(raw, (str, int, float, Decimal)):
        qty_raw, side_raw = raw, None
    else:
        qty_raw, side_raw = getattr(raw, "qty", None), getattr(raw, "side", None)
    qty = _opt_decimal(qty_raw)
    if qty is None:
        return None
    side = str(getattr(side_raw, "value", side_raw) or "").strip().lower()
    if side in ("short", "sell"):
        return -abs(qty)
    if side in ("long", "buy"):
        return qty if qty >= _DEC_ZERO else None
    return qty if not side else None


def normalize_live_positions(raw: Any) -> dict[str, Decimal] | None:
    """Broker positions as ``{symbol: signed shares}``; ``None`` when they cannot be read.

    Accepts ``{symbol: quantity or position}`` or a sequence of positions with a ``symbol``.
    One entry without a symbol or a readable quantity makes the whole read unreadable: an
    inventory that is not fully known is never compared as if it were. Flat entries are dropped.
    """
    if raw is None or isinstance(raw, (str, bytes)):
        return None
    out: dict[str, Decimal] = {}
    if isinstance(raw, Mapping):
        entries: list[tuple[Any, Any]] = list(raw.items())
    elif isinstance(raw, Sequence):
        entries = [
            (
                pos.get("symbol") if isinstance(pos, Mapping) else getattr(pos, "symbol", None),
                pos,
            )
            for pos in raw
        ]
    else:
        return None
    for sym_raw, pos in entries:
        symbol = str(sym_raw or "").strip().upper()
        qty = _position_signed_qty(pos)
        if not symbol or qty is None:
            return None
        out[symbol] = out.get(symbol, _DEC_ZERO) + qty
    return {sym: qty for sym, qty in out.items() if qty != _DEC_ZERO}


def compute_inventory_parity(
    ledger_net_qty: Mapping[str, Decimal] | None,
    live_positions: Any,
    *,
    checked_at_utc: datetime | str | None = None,
) -> dict[str, Any]:
    """Compare a lane's post-anchor ledger share position with its live broker positions.

    Fail-closed: ``inventory_parity_ok`` is True only when the ledger position is known
    (``ledger_net_qty`` is not ``None``), the broker positions were read
    (``normalize_live_positions``) and no symbol differs by more than
    ``INVENTORY_PARITY_DUST_SHARES``. ``inventory_abs_share_delta`` is the sum of the absolute
    per-symbol deltas, ``None`` when either side is unknown (an unknown delta is not zero).
    """
    # One UTC form for every check time; a time that cannot be read as an aware instant is no
    # check time at all.
    checked_dt, checked_naive = _ledger_fill_instant(checked_at_utc)
    checked_iso = checked_dt.isoformat() if checked_dt is not None and not checked_naive else None
    broker = normalize_live_positions(live_positions)
    base: dict[str, Any] = {
        "inventory_parity_ok": False,
        "inventory_mismatch_symbols": [],
        "inventory_abs_share_delta": None,
        "inventory_checked_at_utc": checked_iso,
    }
    if ledger_net_qty is None:
        return {**base, "inventory_parity_reason": "ledger_position_unknown"}
    if broker is None:
        return {**base, "inventory_parity_reason": "live_positions_unreadable"}
    mismatches: list[dict[str, Any]] = []
    total_delta = _DEC_ZERO
    for symbol in sorted(set(ledger_net_qty) | set(broker)):
        ledger_qty = ledger_net_qty.get(symbol, _DEC_ZERO)
        broker_qty = broker.get(symbol, _DEC_ZERO)
        delta = ledger_qty - broker_qty
        total_delta += abs(delta)
        if abs(delta) > INVENTORY_PARITY_DUST_SHARES:
            mismatches.append(
                {
                    "symbol": symbol,
                    "ledger_qty": _share_float(ledger_qty),
                    "broker_qty": _share_float(broker_qty),
                    "delta_qty": _share_float(delta),
                }
            )
    return {
        "inventory_parity_ok": not mismatches,
        "inventory_mismatch_symbols": mismatches,
        "inventory_abs_share_delta": float(round(total_delta, 6)),
        "inventory_checked_at_utc": checked_iso,
        "inventory_parity_reason": "share_mismatch" if mismatches else "ok",
    }


def _resolve_live_lane_duckdb_path(manifest_dir: Path) -> Path:
    """Locate sibling ``live/manifests/paper_lane_live1.duckdb`` safely."""
    local_live = manifest_dir / "live" / "manifests" / "paper_lane_live1.duckdb"
    if local_live.is_file():
        return local_live
    return manifest_dir.parent / "live" / "manifests" / "paper_lane_live1.duckdb"


def _collect_live_1share_performance(manifest_dir: Path) -> dict[str, Any]:
    """Read-only FIFO attribution and TCA summary from ``paper_lane_live1.duckdb``."""
    live_duck = _resolve_live_lane_duckdb_path(manifest_dir)
    if not live_duck.is_file():
        empty_fifo = compute_fifo_roundtrip_attribution(())
        return {
            "present": False,
            "account": "ALPACA_LIVE1",
            "tca_fills_count": 0,
            "mean_is_bps": 0.0,
            **empty_fifo,
        }
    duck = _read_duckdb_counts(live_duck, paper_strict=False)
    fifo = compute_fifo_roundtrip_attribution(duck["tca_fill_details"])
    is_vals: list[Decimal] = duck["tca_is_bps"]
    return {
        "present": True,
        "account": "ALPACA_LIVE1",
        "tca_fills_count": int(duck["tca_fills_count"]),
        "mean_is_bps": round(float(_mean_decimal(is_vals)), 6),
        **fifo,
    }


def extract_rpm_activity_breakdown_60s(
    paper_exec_doc: Mapping[str, Any],
    live_exec_doc: Mapping[str, Any] | None = None,
    live_rpm_map: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract rolling 60s RPM breakdown and remaining exit reserve gracefully."""
    paper_raw = paper_exec_doc.get("rpm_activity_breakdown_60s")
    raw = paper_raw if isinstance(paper_raw, Mapping) else {}
    live_doc = live_exec_doc if isinstance(live_exec_doc, Mapping) else {}
    live_raw = live_doc.get("rpm_activity_breakdown_60s")
    live_b = live_raw if isinstance(live_raw, Mapping) else {}
    rpm_map = live_rpm_map if isinstance(live_rpm_map, Mapping) else {}
    if not rpm_map and isinstance(paper_exec_doc.get("rate_budget_live_rpm"), Mapping):
        rpm_map = paper_exec_doc["rate_budget_live_rpm"]

    per_acct = rpm_map.get("per_account")
    exit_reserve_remaining = 0
    if isinstance(per_acct, Mapping) and per_acct:
        for info in per_acct.values():
            if not isinstance(info, Mapping):
                continue
            max_rpm = int(info.get("max_rpm") or 1000)
            exit_res = int(info.get("exit_reserve_rpm") or (300 if max_rpm >= 3000 else 100))
            used = int(info.get("used_rpm_60s") or 0)
            exit_reserve_remaining += min(exit_res, max(0, max_rpm - used))
    else:
        max_total = int(rpm_map.get("alpaca_max_rpm") or 3000)
        exit_total = int(rpm_map.get("alpaca_exit_reserve_rpm") or 300)
        used_total = int(rpm_map.get("alpaca_used_rpm_60s") or 0)
        exit_reserve_remaining = min(exit_total, max(0, max_total - used_total))

    return {
        "entries_60s": int(raw.get("entries_60s") or 0),
        "exits_60s": int(raw.get("exits_60s") or 0),
        "stop_ratchets_60s": int(raw.get("stop_ratchets_60s") or 0),
        "entry_repegs_60s": int(raw.get("entry_repegs_60s") or 0),
        "nbbo_keepalive_polls_60s": int(raw.get("nbbo_keepalive_polls_60s") or 0),
        "entry_repegs_total": int(paper_exec_doc.get("entry_repegs_total") or 0),
        "passive_entry_fills_total": int(paper_exec_doc.get("passive_entry_fills_total") or 0),
        "exit_reserve_rpm_remaining": exit_reserve_remaining,
        "live_entries_60s": int(live_b.get("entries_60s") or 0),
        "live_exits_60s": int(live_b.get("exits_60s") or 0),
        "live_stop_ratchets_60s": int(live_b.get("stop_ratchets_60s") or 0),
        "live_entry_repegs_60s": int(live_b.get("entry_repegs_60s") or 0),
        "live_nbbo_keepalive_polls_60s": int(live_b.get("nbbo_keepalive_polls_60s") or 0),
    }


def summarize_multi_interval_decision_manifest(manifest_dir: Path) -> dict[str, Any]:
    """Summarize ``multi_interval_sota_decision_manifest.json`` safely when present or absent."""
    doc = _read_json_safe(manifest_dir / "multi_interval_sota_decision_manifest.json")
    if not doc:
        return {
            "present": False,
            "schema_version": None,
            "generated_at_utc": None,
            "mtf_sync_state": "UNAVAILABLE",
            "long_bias_score": None,
            "short_bias_score": None,
            "symbols_count": 0,
            "top_decisions": [],
        }
    sync = doc.get("market_indicator_mtf_sync")
    sync_map = sync if isinstance(sync, Mapping) else {}
    raw_decs = doc.get("symbol_mtf_decisions")
    dec_rows: list[dict[str, Any]] = []
    if isinstance(raw_decs, Mapping):
        for sym, item in raw_decs.items():
            if not isinstance(item, Mapping):
                continue
            row = dict(item)
            row.setdefault("symbol", str(sym).strip().upper())
            dec_rows.append(row)
    elif isinstance(raw_decs, list):
        dec_rows = [dict(item) for item in raw_decs if isinstance(item, Mapping)]

    dec_rows.sort(
        key=lambda r: abs(float(r.get("mtf_alignment_score") or 0.0)),
        reverse=True,
    )
    return {
        "present": True,
        "schema_version": doc.get("schema_version"),
        "generated_at_utc": doc.get("generated_at_utc"),
        "mtf_sync_state": str(sync_map.get("mtf_sync_state") or "UNKNOWN"),
        "long_bias_score": sync_map.get("long_bias_score"),
        "short_bias_score": sync_map.get("short_bias_score"),
        "symbols_count": len(dec_rows),
        "top_decisions": dec_rows[:15],
    }


# The ``paper_tca_fills`` columns the anchored accounting reads, exactly as stored: a missing
# quantity or price stays missing, so it is counted as unusable instead of being guessed.
_ANCHOR_LEDGER_COLUMNS: tuple[str, ...] = (
    "ts_utc",
    "account",
    "broker_order_id",
    "execution_id",
    "symbol",
    "side",
    "filled_qty",
    "fill_price",
    "commission_usd",
    "borrow_fee_usd",
    "attribution_status",
    "owner_client_order_id",
)


def _read_test_fill_keys(
    conn: duckdb.DuckDBPyConnection, tables: Collection[str]
) -> dict[str, tuple[set[str], set[str]]]:
    """Per lane: the execution ids and order ids of its classified test-order fills.

    Those are the terminal ``test_order_fill`` rows of ``paper_parked_fills`` (orders named
    ``noesis-e2e-...`` / ``adr0040-...`` and the legs of their brackets). Read-only, DDL-free.
    """
    if "paper_parked_fills" not in tables:
        return {}
    columns = {str(c).lower() for c in conn.table("paper_parked_fills").columns}
    reason = TEST_ORDER_FILL_RESOLUTION_REASONS[0]
    rows = (
        conn.execute(
            "SELECT lane, execution_id, order_id FROM paper_parked_fills "
            "WHERE reason = ? OR resolution_reason = ?",
            [reason, reason],
        ).fetchall()
        if "resolution_reason" in columns
        else conn.execute(
            "SELECT lane, execution_id, order_id FROM paper_parked_fills WHERE reason = ?",
            [reason],
        ).fetchall()
    )
    keys: dict[str, tuple[set[str], set[str]]] = {}
    for lane_raw, exec_raw, order_raw in rows:
        exec_ids, order_ids = keys.setdefault(str(lane_raw or "").strip().upper(), (set(), set()))
        exec_id = str(exec_raw or "").strip()
        order_id = str(order_raw or "").strip()
        if exec_id:
            exec_ids.add(exec_id)
        if order_id:
            order_ids.add(order_id)
    return keys


# Audit 799: dispositions under which a fill was written off as gone at the broker (an HTTP 404 on
# its order or on an ancestor) without a ``paper_tca_fills`` row, its owner unknown. Two such legs
# of one round trip leave the broker flat and the ledger without either; ``test_order_fill`` and
# ``adjudicated_unowned`` are deliberate "not the engine's" decisions and are not listed.
WRITTEN_OFF_404_FILL_RESOLUTION_REASONS: tuple[str, ...] = (
    *UNATTRIBUTABLE_FILL_RESOLUTION_REASONS,
    *(r for r in NON_TCA_PARKED_RESOLUTION_REASONS if r != "adjudicated_unowned"),
)


def _read_written_off_404_fills(
    conn: duckdb.DuckDBPyConnection, tables: Collection[str]
) -> dict[str, list[dict[str, Any]]]:
    """Per lane: its resolved ``paper_parked_fills`` rows written off on a broker 404.

    Read-only, DDL-free. A ledger whose parked table predates ``resolution_reason`` has none.
    """
    if "paper_parked_fills" not in tables:
        return {}
    columns = {str(c).lower() for c in conn.table("paper_parked_fills").columns}
    if "resolution_reason" not in columns:
        return {}
    rows = conn.execute(
        "SELECT lane, execution_id, order_id, symbol, side, qty, tx_time, resolution_reason "
        "FROM paper_parked_fills WHERE resolved_at_utc IS NOT NULL "
        "AND list_contains(CAST(? AS VARCHAR[]), resolution_reason) "
        "ORDER BY lane, execution_id",
        [list(WRITTEN_OFF_404_FILL_RESOLUTION_REASONS)],
    ).fetchall()
    out: dict[str, list[dict[str, Any]]] = {}
    for lane_raw, exec_raw, order_raw, sym_raw, side_raw, qty_raw, tx_raw, reason in rows:
        out.setdefault(str(lane_raw or "").strip().upper(), []).append(
            {
                "execution_id": str(exec_raw or "").strip(),
                "order_id": str(order_raw or "").strip(),
                "symbol": str(sym_raw or "").strip().upper(),
                "side": str(side_raw or "").strip().upper(),
                "qty": qty_raw,
                "tx_time": tx_raw,
                "resolution_reason": str(reason),
            }
        )
    return out


def _post_anchor_written_off_fills(
    rows: Sequence[Mapping[str, Any]],
    *,
    account: str,
    flat_anchor_utc: datetime | str | None,
    exclusions: Sequence[AnchoredFillExclusion],
) -> list[dict[str, Any]]:
    """The written-off 404 fills of one lane that may lie at or after its anchor.

    A row whose ``tx_time`` is missing, unparseable or naive (and not provably a day before the
    anchor) counts: it cannot be shown to be pre-anchor. A row equal in full (account, order and
    execution id, symbol, signed shares) to an ``exclusions`` entry of the lane does not count.
    """
    acct = str(account or "").strip().upper()
    anchor = _parse_flat_anchor(flat_anchor_utc, account=acct)
    if anchor is None:
        return []
    anchor_naive = anchor.replace(tzinfo=None)
    lane_exclusions = [ex for ex in exclusions if ex.account.strip().upper() == acct]
    out: list[dict[str, Any]] = []
    for row in rows:
        instant, is_naive = _ledger_fill_instant(row.get("tx_time"))
        if instant is not None:
            if is_naive and instant + _NAIVE_TS_ANCHOR_MARGIN < anchor_naive:
                continue
            if not is_naive and instant < anchor:
                continue
        side = str(row.get("side") or "").strip().upper()
        sign = 1 if side in _FIFO_BUY_SIDES else -1 if side in _FIFO_SELL_SIDES else 0
        qty = _opt_decimal(row.get("qty"))
        signed_qty = qty * sign if qty is not None and qty > _DEC_ZERO and sign != 0 else None
        ids = (str(row.get("execution_id") or "").strip(), str(row.get("order_id") or "").strip())
        if all(ids) and any(
            ids == _exclusion_ids(ex)
            and str(row.get("symbol") or "").strip().upper() == ex.symbol.strip().upper()
            and signed_qty is not None
            and signed_qty == ex.signed_qty
            for ex in lane_exclusions
        ):
            continue
        out.append(
            {
                "execution_id": ids[0] or None,
                "order_id": ids[1] or None,
                "symbol": str(row.get("symbol") or "") or None,
                "signed_qty": _share_float(signed_qty) if signed_qty is not None else None,
                "tx_time": None if row.get("tx_time") is None else str(row.get("tx_time")),
                "resolution_reason": row.get("resolution_reason"),
            }
        )
    return out


def _read_lane_anchor_ledger(
    duck_path: Path,
    *,
    allowed_root: Path | None = None,
    expected_account: str | None = None,
) -> dict[str, Any]:
    """The anchored-accounting inputs of one lane ledger, read-only and without a copy.

    ``ledger_read_ok`` is True only after a complete read; a missing or unreadable file gives
    False and no rows, which every caller treats as "position unknown", never as "flat".
    """
    out: dict[str, Any] = {"ledger_read_ok": False, "anchor_ledger_rows": [], "test_fill_keys": {}}
    try:
        with _open_pinned_safe_duckdb(allowed_root or duck_path.parent, duck_path) as (conn, _fd):
            tables = {str(row[0]) for row in conn.execute("SHOW TABLES").fetchall()}
            rows: list[dict[str, Any]] = []
            if "paper_tca_fills" in tables:
                if _table_has_live_or_wrong_account_rows(conn, "paper_tca_fills", expected_account):
                    return out
                cursor = conn.execute("SELECT * FROM paper_tca_fills")
                idx = {str(desc[0]): i for i, desc in enumerate(cursor.description or ())}
                present = [name for name in _ANCHOR_LEDGER_COLUMNS if name in idx]
                rows = [
                    {
                        **dict.fromkeys(_ANCHOR_LEDGER_COLUMNS),
                        **{name: raw[idx[name]] for name in present},
                    }
                    for raw in cursor.fetchall()
                ]
            for anc_tbl in (
                "paper_test_fills",
                "paper_parked_fills",
                "paper_tca_fills",
                "paper_roundtrips",
            ):
                if anc_tbl in tables and _table_has_live_or_wrong_account_rows(
                    conn, anc_tbl, expected_account
                ):
                    return out
            test_keys = _read_test_fill_keys(conn, tables)
    except (OSError, duckdb.Error):
        return out
    return {"ledger_read_ok": True, "anchor_ledger_rows": rows, "test_fill_keys": test_keys}


def _table_has_live_or_wrong_account_rows(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    expected_account: str | None,
    *,
    expected_account_id: str | None = None,
) -> bool:
    """Return True if a paper ledger table contains LIVE/account-id blocklist or cross-lane rows."""
    cols = {
        str(r[1]).lower(): str(r[1])
        for r in conn.execute(f"PRAGMA table_info('{table_name}')").fetchall()  # noqa: S608
    }
    exp_acct = str(expected_account or "").strip().upper()
    exp_short = (
        exp_acct.removeprefix("ALPACA_")
        if exp_acct.startswith("ALPACA_")
        else ("IBKR" if exp_acct == IBKR_PAPER_ACCOUNT else exp_acct)
    )
    exp_lane = (
        str(ALPACA_LANE_PROFILES[exp_acct]["lane_id"]).strip().upper()
        if exp_acct in ALPACA_LANE_PROFILES
        else ("IBKR_SMART_24X5" if exp_acct == IBKR_PAPER_ACCOUNT else "")
    )
    exp_lane_short = (
        exp_lane.split("_", 1)[0]
        if exp_acct in ALPACA_LANE_PROFILES
        else ("IBKR" if exp_acct == IBKR_PAPER_ACCOUNT else "")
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
    if exp_acct:
        if not id_cols:
            if table_name != "paper_entry_decisions":
                cnt_r = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()  # noqa: S608
                if cnt_r and int(cnt_r[0] or 0) > 0:
                    return True
        else:
            blank_pred = " AND ".join(
                f"({c} IS NULL OR trim(CAST({c} AS VARCHAR)) = '')" for c in id_cols
            )
            null_cnt_row = conn.execute(
                f"SELECT COUNT(*) FROM {table_name} WHERE {blank_pred}"  # noqa: S608
            ).fetchone()
            if null_cnt_row and int(null_cnt_row[0] or 0) > 0:
                return True

    exp_aid_u = str(expected_account_id or "").strip().upper()
    for col_key, col_sql in cols.items():
        if col_key in {"account", "account_alias", "account_id"}:
            vals = conn.execute(
                f"SELECT DISTINCT upper(trim(CAST({col_sql} AS VARCHAR))) FROM {table_name} "  # noqa: S608
                f"WHERE {col_sql} IS NOT NULL AND trim(CAST({col_sql} AS VARCHAR)) != ''"
            ).fetchall()
            for (v_raw,) in vals:
                v = str(v_raw or "").upper()
                if (
                    "LIVE" in v
                    or _BLOCKED_LIVE_ACCT_NUM in v
                    or v.startswith("LV")
                    or bool(re.fullmatch(r"U[A-Z0-9]{4,}", v))
                ):
                    return True
                if exp_acct:
                    if v in ALL_FARM_ACCOUNTS and v != exp_acct:
                        return True
                    if col_key in {"account", "account_alias"}:
                        if v not in allowed_accts:
                            return True
                    elif col_key == "account_id":
                        is_du = bool(re.fullmatch(r"DU[A-Z0-9]{4,}", v))
                        if exp_acct == IBKR_PAPER_ACCOUNT:
                            if not is_du and v not in allowed_accts:
                                return True
                            if is_du and (not exp_aid_u or v != exp_aid_u):
                                return True
                        elif table_name == "paper_daily_fuse":
                            if (
                                is_du
                                or v.startswith(("ALPACA_", "IBKR_", "DU"))
                                or v in {"PA1", "PA2", "PA3", "IBKR"}
                            ) and v not in allowed_accts:
                                return True
                        elif v not in allowed_accts:
                            return True
            if col_key == "account_id":
                distinct_du = {
                    str(rv or "").strip().upper()
                    for (rv,) in vals
                    if re.fullmatch(r"DU[A-Z0-9]{4,}", str(rv or "").strip().upper())
                }
                if len(distinct_du) > 1:
                    return True
        elif col_key in {"lane", "lane_id"}:
            vals = conn.execute(
                f"SELECT DISTINCT upper(trim(CAST({col_sql} AS VARCHAR))) FROM {table_name} "  # noqa: S608
                f"WHERE {col_sql} IS NOT NULL AND trim(CAST({col_sql} AS VARCHAR)) != ''"
            ).fetchall()
            for (v_raw,) in vals:
                v = str(v_raw or "").upper()
                if "LIVE" in v or _BLOCKED_LIVE_ACCT_NUM in v or v.startswith("LV"):
                    return True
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
                    return True
        elif col_key == "environment":
            vals = conn.execute(
                f"SELECT DISTINCT upper(trim(CAST({col_sql} AS VARCHAR))) FROM {table_name} "  # noqa: S608
                f"WHERE {col_sql} IS NOT NULL AND trim(CAST({col_sql} AS VARCHAR)) != ''"
            ).fetchall()
            for (v_raw,) in vals:
                if str(v_raw or "").upper() != "PAPER":
                    return True
        elif col_key in {"paper_only", "live_execution_enabled"}:
            vals = conn.execute(
                f"SELECT DISTINCT {col_sql} FROM {table_name} WHERE {col_sql} IS NOT NULL"  # noqa: S608
            ).fetchall()
            bad_bool = col_key != "paper_only"
            for (v_raw,) in vals:
                parsed_b = _parse_sql_bool(v_raw)
                if parsed_b is None or parsed_b is bad_bool:
                    return True
    return False


def _populate_duckdb_counts(
    conn: duckdb.DuckDBPyConnection,
    out: dict[str, Any],
    today_et: date,
    *,
    expected_account: str | None = None,
    expected_account_id: str | None = None,
    paper_strict: bool = True,
) -> None:
    tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    if paper_strict:
        for tbl_name in (
            "paper_wire_orders",
            "paper_entry_decisions",
            "paper_roundtrips",
            "paper_tca_fills",
            "paper_supervised_stops",
            "paper_stops",
            "paper_parked_fills",
            "paper_activity_cursor",
            "paper_daily_fuse",
        ):
            if tbl_name in tables and _table_has_live_or_wrong_account_rows(
                conn, tbl_name, expected_account, expected_account_id=expected_account_id
            ):
                raise _UnsafeDuckDBError(f"LIVE or cross-account row in {tbl_name}")
    if "paper_wire_orders" in tables:
        row = conn.execute("SELECT COUNT(*) FROM paper_wire_orders").fetchone()
        out["duckdb_orders"] = int(row[0]) if row else 0
        ent_row = conn.execute(
            "SELECT COUNT(*) FROM paper_wire_orders "
            "WHERE UPPER(COALESCE(order_type, '')) NOT LIKE '%EXIT%' "
            "AND UPPER(COALESCE(order_type, '')) NOT LIKE '%STOP%'"
        ).fetchone()
        out["duckdb_entries"] = int(ent_row[0]) if ent_row else 0
        ext_row = conn.execute(
            "SELECT COUNT(*) FROM paper_wire_orders "
            "WHERE UPPER(session) IN ('PRE_MARKET', 'AFTER_HOURS', 'OVERNIGHT') "
            "AND order_type = 'LIMIT_EXTENDED'"
        ).fetchone()
        out["ext_orders_db"] = int(ext_row[0]) if ext_row else 0
    if "paper_entry_decisions" in tables:
        if "paper_wire_orders" not in tables:
            ent_row = conn.execute("SELECT COUNT(*) FROM paper_entry_decisions").fetchone()
            out["duckdb_entries"] = int(ent_row[0]) if ent_row else 0
        ed_cols = {str(c).lower() for c in conn.table("paper_entry_decisions").columns}
        if "side" in ed_cols:
            sh_row = conn.execute(
                "SELECT COUNT(*) FROM paper_entry_decisions "
                "WHERE UPPER(COALESCE(side, '')) = 'SHORT'"
            ).fetchone()
            out["auto_shorts_db"] = int(sh_row[0]) if sh_row else 0
        if "origin" in ed_cols:
            rev_row = conn.execute(
                "SELECT "
                "COALESCE(SUM(CASE WHEN UPPER(COALESCE(origin, '')) LIKE '%AUTO_REVERSE%' "
                "THEN 1 ELSE 0 END), 0), "
                "COALESCE(SUM(CASE WHEN UPPER(COALESCE(origin, '')) LIKE '%REENTRY%' "
                "THEN 1 ELSE 0 END), 0) "
                "FROM paper_entry_decisions"
            ).fetchone()
            if rev_row is not None:
                out["reverses_db"] = int(rev_row[0] or 0)
                out["reentries_db"] = int(rev_row[1] or 0)
        if "taken_under_paper_breaker_override" in ed_cols:
            ovr_rows = conn.execute(
                "SELECT COUNT(*) FROM paper_entry_decisions "
                "WHERE COALESCE(taken_under_paper_breaker_override, FALSE) = TRUE"
            ).fetchall()
            out["paper_entries_under_breaker_record_only_db"] = (
                int(ovr_rows[0][0]) if ovr_rows and ovr_rows[0] else 0
            )
    if "paper_activity_cursor" in tables:
        cur_cols = {str(c).lower() for c in conn.table("paper_activity_cursor").columns}
        if paper_strict and "account" in cur_cols and expected_account:
            cur_q = conn.execute(
                "SELECT * FROM paper_activity_cursor "
                "WHERE upper(trim(CAST(account AS VARCHAR))) = ? LIMIT 1",
                [expected_account.upper()],
            )
        else:
            cur_q = conn.execute("SELECT * FROM paper_activity_cursor LIMIT 1")
        cur_row = cur_q.fetchone()
        if cur_row is not None:
            col_map = {desc[0].lower(): idx for idx, desc in enumerate(cur_q.description or ())}
            out["activity_cursor_present"] = True
            idx_ok = (
                col_map.get("last_reconcile_ok_utc")
                if "last_reconcile_ok_utc" in cur_cols
                else None
            )
            idx_cu = col_map.get("last_caught_up_utc") if "last_caught_up_utc" in cur_cols else None
            idx_u = col_map.get("updated_at_utc") if "updated_at_utc" in cur_cols else None
            idx_t = col_map.get("last_tx_utc") if "last_tx_utc" in cur_cols else None
            idx_tok = col_map.get("page_token")

            def _parse_cursor_ts(raw_val: Any) -> tuple[datetime, str] | None:
                if not isinstance(raw_val, str) or not raw_val.strip():
                    return None
                cleaned = raw_val.strip()
                try:
                    dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
                except ValueError:
                    return None
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                return dt.astimezone(UTC), cleaned

            # Prefer the freshest of cursor advancement (updated_at_utc, including durable
            # mid-page Bug #7 checkpoints), clean idle reconciliation (last_reconcile_ok_utc) and
            # a pass that reached broker head with parked faults outstanding (last_caught_up_utc,
            # Item 665 Bug 9: a quiet caught-up lane is not a stalled cursor).
            # Only fall back to historical fill time (last_tx_utc) or page_token prefix when
            # no progress timestamp is recorded.
            progress_parsed = [
                parsed
                for raw_v in (
                    cur_row[idx_ok] if idx_ok is not None else None,
                    cur_row[idx_u] if idx_u is not None else None,
                    cur_row[idx_cu] if idx_cu is not None else None,
                )
                if (parsed := _parse_cursor_ts(raw_v)) is not None
            ]
            if progress_parsed:
                _best_dt, best_str = max(progress_parsed, key=lambda item: item[0])
                out["activity_cursor_updated_at_utc"] = best_str
            else:
                tx_parsed = _parse_cursor_ts(cur_row[idx_t] if idx_t is not None else None)
                tok_val = cur_row[idx_tok] if idx_tok is not None else None
                if tx_parsed is not None:
                    out["activity_cursor_updated_at_utc"] = tx_parsed[1]
                elif isinstance(tok_val, str) and "::" in tok_val:
                    prefix = tok_val.split("::", 1)[0].strip()
                    if len(prefix) == 14 and prefix.isdigit():
                        with contextlib.suppress(ValueError):
                            out["activity_cursor_updated_at_utc"] = (
                                datetime.strptime(prefix, "%Y%m%d%H%M%S")
                                .replace(tzinfo=UTC)
                                .isoformat()
                            )
    if "paper_roundtrips" in tables:
        sql = (
            "SELECT COUNT(*), "
            "COALESCE(SUM(CASE WHEN realized_pnl_usd > 0 THEN 1 ELSE 0 END), 0), "
            "COALESCE(SUM(realized_pnl_usd), 0.0) FROM paper_roundtrips"
        )
        if (row := conn.execute(sql).fetchone()) is not None:
            out["roundtrips"] = int(row[0])
            out["wins"] = int(row[1])
            out["realized_pnl_usd"] = round(float(row[2]), 2)
    if "paper_tca_fills" in tables:
        columns = set(conn.table("paper_tca_fills").columns)
        if "execution_id" in columns and "paper_entry_decisions" in tables:
            count = (
                conn.execute(
                    "SELECT COUNT(*) FROM paper_tca_fills f JOIN paper_wire_orders w "
                    "ON w.account=f.account AND w.broker_order_id=f.broker_order_id "
                    "WHERE f.execution_id IS NOT NULL"
                ).fetchone()
                if "paper_wire_orders" in tables
                else None
            )
            out["worker_fills"] = count[0] if count else 0
        tca_cols = {
            str(r[1]).lower()
            for r in conn.execute("PRAGMA table_info('paper_tca_fills')").fetchall()
        }
        if paper_strict and "account" in tca_cols and expected_account:
            cursor = conn.execute(
                "SELECT * FROM paper_tca_fills WHERE upper(trim(CAST(account AS VARCHAR))) = ?",
                [expected_account.upper()],
            )
        else:
            cursor = conn.execute("SELECT * FROM paper_tca_fills")
        col_idx = {desc[0]: idx for idx, desc in enumerate(cursor.description or ())}
        tca_rows = cursor.fetchall()
        out["tca_fills_count"] = len(tca_rows)
        is_vals: list[Decimal] = []
        net_vals: list[Decimal] = []
        borrow_sum = _DEC_ZERO
        borrow_bps_vals: list[Decimal] = []
        mk60_vals: list[Decimal] = []
        fill_details: list[dict[str, Any]] = []
        anchor_rows: list[dict[str, Any]] = []
        override_fills_n = 0
        null_is_n = 0
        missing_quote_n = 0

        def _col(row: tuple[Any, ...], name: str, default: Any = None) -> Any:
            idx = col_idx.get(name)
            return row[idx] if idx is not None else default

        for row in tca_rows:
            # NULL for a fill recorded without a causal arrival quote: such a fill is a share
            # and P&L fact (FIFO, inventory) but no sample of the IS and net-cost statistics.
            is_raw = _col(row, "implementation_shortfall_bps")
            is_d = _to_dec(is_raw) if is_raw is not None else None
            net_v = _col(row, "total_net_cost_bps")
            if is_d is not None:
                is_vals.append(is_d)
                net_vals.append(_to_dec(net_v) if net_v is not None else is_d)
            else:
                null_is_n += 1
            if _col(row, "causal_quote_status") is not None:
                missing_quote_n += 1
            borrow_v = _col(row, "borrow_fee_usd")
            borrow_sum += _to_dec(borrow_v) if borrow_v is not None else _DEC_ZERO
            borrow_bps_v = _col(row, "borrow_bps")
            borrow_bps_vals.append(_to_dec(borrow_bps_v) if borrow_bps_v is not None else _DEC_ZERO)
            mk60 = _col(row, "markout_60s_bps")
            if mk60 is not None:
                mk60_vals.append(_to_dec(mk60))
            qty_v = _col(row, "filled_qty")
            fpx_v = _col(row, "fill_price")
            exec_v = _col(row, "execution_bps")
            delay_v = _col(row, "delay_bps")
            comm_v = _col(row, "commission_usd")
            ovr_flag = bool(_col(row, "taken_under_paper_breaker_override", False))
            if ovr_flag:
                override_fills_n += 1
            attr_status_raw = _col(row, "attribution_status")
            attr_status = (
                str(attr_status_raw).strip().lower()
                if isinstance(attr_status_raw, str) and attr_status_raw.strip()
                else None
            )
            owner_cid_raw = _col(row, "owner_client_order_id")
            owner_cid = (
                str(owner_cid_raw).strip()
                if isinstance(owner_cid_raw, str) and owner_cid_raw.strip()
                else None
            )
            is_adopted_residual = attr_status == ADOPTED_EXTERNAL_RESIDUAL_STATUS or (
                owner_cid is not None and owner_cid.startswith("adopted-")
            )
            if not is_adopted_residual:
                fill_details.append(
                    {
                        "ts_utc": str(_col(row, "ts_utc") or ""),
                        "account": str(_col(row, "account", "") or ""),
                        "broker_order_id": str(_col(row, "broker_order_id") or ""),
                        "symbol": str(_col(row, "symbol") or "").strip().upper(),
                        "side": str(_col(row, "side") or "").strip().upper(),
                        "filled_qty": _to_dec(qty_v) if qty_v is not None else Decimal("1"),
                        "fill_price": _to_dec(fpx_v) if fpx_v is not None else _DEC_ZERO,
                        "execution_bps": _to_dec(exec_v) if exec_v is not None else _DEC_ZERO,
                        "delay_bps": _to_dec(delay_v) if delay_v is not None else _DEC_ZERO,
                        "commission_usd": _to_dec(comm_v) if comm_v is not None else _DEC_ZERO,
                        "borrow_fee_usd": _to_dec(borrow_v) if borrow_v is not None else _DEC_ZERO,
                        "is_bps": is_d,
                        "taken_under_paper_breaker_override": ovr_flag,
                        "attribution_status": attr_status,
                        "unattributed_legacy_exit": attr_status == UNATTRIBUTED_LEGACY_EXIT_STATUS,
                    }
                )
            anchor_rows.append({name: _col(row, name) for name in _ANCHOR_LEDGER_COLUMNS})
        out["anchor_ledger_rows"] = anchor_rows
        out["tca_null_is_fills_count"] = null_is_n
        out["tca_missing_causal_quote_fills_count"] = missing_quote_n
        out["tca_is_bps"] = is_vals
        out["tca_total_net_cost_bps"] = net_vals
        out["tca_borrow_fee_usd"] = borrow_sum
        out["tca_borrow_bps"] = borrow_bps_vals
        out["tca_markout_60s_bps"] = mk60_vals
        out["tca_fill_details"] = fill_details
        out["tca_fills_under_breaker_override_count"] = override_fills_n
    if "paper_supervised_stops" in tables:
        sup_row = conn.execute(
            "SELECT COUNT(DISTINCT broker_order_id) FROM paper_supervised_stops "
            "WHERE protective_stop_mode = 'COLLARED_STOP_LIMIT_SUPERVISED'"
        ).fetchone()
        out["ext_protected_db"] = int(sup_row[0]) if sup_row else 0
    if "paper_daily_fuse" in tables:
        out["breaker_latched_db"] = daily_fuse_tripped(conn, today_et)
    if "paper_parked_fills" in tables:
        out["parked_fills_table_present"] = True
        pk_rows = conn.execute(
            "SELECT COUNT(*) FROM paper_parked_fills WHERE resolved_at_utc IS NULL"
        ).fetchall()
        out["reconcile_parked_fills_count"] = int(pk_rows[0][0]) if pk_rows else 0
        lane_rows = conn.execute("SELECT DISTINCT lane FROM paper_parked_fills").fetchall()
        non_tca = dict.fromkeys(("adjudicated_unowned",), 0)
        for (lane_v,) in lane_rows:
            for reason, n in count_non_tca_resolved_parked_fills(conn, str(lane_v)).items():
                non_tca[reason] = non_tca.get(reason, 0) + n
        # Item 665 Bug 9 P1-3: resolved-as-unowned / 404 parked fills never wrote TCA rows.
        out["adjudicated_unowned_fills_count"] = non_tca["adjudicated_unowned"]
        out["non_tca_resolved_parked_fills_count"] = sum(non_tca.values())
        out["non_tca_resolved_parked_fills_by_reason"] = non_tca
        # Audit 799: the lane's classified test-order fills by execution and order id, and its
        # fills parked on a TCA-insert integrity error.
        out["test_fill_keys"] = _read_test_fill_keys(conn, tables)
        out["written_off_404_fills"] = _read_written_off_404_fills(conn, tables)
        integrity_row = conn.execute(
            "SELECT COUNT(*), COUNT(*) FILTER (WHERE resolved_at_utc IS NULL) "
            "FROM paper_parked_fills WHERE reason = ?",
            [INTEGRITY_ERROR_PARK_REASON],
        ).fetchone()
        if integrity_row is not None:
            out["integrity_error_parked_fills_count"] = int(integrity_row[0] or 0)
            out["integrity_error_parked_unresolved_count"] = int(integrity_row[1] or 0)
    # Last: only a read that got this far has seen the whole ledger.
    out["ledger_read_ok"] = True


def _empty_duckdb_counts() -> dict[str, Any]:
    return {
        "duckdb_orders": 0,
        "duckdb_entries": 0,
        "roundtrips": 0,
        "wins": 0,
        "realized_pnl_usd": 0.0,
        "tca_fills_count": 0,
        "tca_is_bps": [],
        "worker_fills": 0,
        "tca_total_net_cost_bps": [],
        "tca_borrow_fee_usd": _DEC_ZERO,
        "tca_borrow_bps": [],
        "tca_markout_60s_bps": [],
        "tca_fill_details": [],
        "ext_orders_db": 0,
        "ext_protected_db": 0,
        "breaker_latched_db": False,
        "paper_entries_under_breaker_record_only_db": 0,
        "tca_fills_under_breaker_override_count": 0,
        "auto_shorts_db": 0,
        "reverses_db": 0,
        "reentries_db": 0,
        "activity_cursor_present": False,
        "activity_cursor_updated_at_utc": None,
        "parked_fills_table_present": False,
        "reconcile_parked_fills_count": 0,
        "adjudicated_unowned_fills_count": 0,
        "non_tca_resolved_parked_fills_count": 0,
        "non_tca_resolved_parked_fills_by_reason": {},
        "tca_null_is_fills_count": 0,
        "tca_missing_causal_quote_fills_count": 0,
        "anchor_ledger_rows": [],
        "test_fill_keys": {},
        "written_off_404_fills": {},
        "integrity_error_parked_fills_count": 0,
        "integrity_error_parked_unresolved_count": 0,
        # True only after a complete read: a missing or unreadable ledger is zeros here, and
        # zeros must never read as a ledger that was checked and found empty.
        "ledger_read_ok": False,
    }


def _read_duckdb_counts(
    duck_path: Path,
    today_et: date | None = None,
    *,
    allowed_root: Path | None = None,
    expected_account: str | None = None,
    expected_account_id: str | None = None,
    paper_strict: bool = True,
) -> dict[str, Any]:
    today_et = today_et or datetime.now(_NY_TZ).date()
    try:
        duck_path.lstat()
        file_present = True
    except FileNotFoundError:
        file_present = False
    except OSError:
        # PermissionError / unreadable path must never pass as verified absent ledger (P1-10).
        file_present = True
    out = _empty_duckdb_counts()
    out["duckdb_file_present"] = file_present
    root_dir = allowed_root or duck_path.parent
    pinned_fd = _open_regular_nofollow_fd(duck_path, allowed_root=root_dir)
    if pinned_fd is None:
        return out
    try:
        try:
            staged = _empty_duckdb_counts()
            staged["duckdb_file_present"] = True
            with _open_pinned_safe_duckdb(root_dir, duck_path) as (conn, _fd):
                _populate_duckdb_counts(
                    conn,
                    staged,
                    today_et,
                    expected_account=expected_account,
                    expected_account_id=expected_account_id,
                    paper_strict=paper_strict,
                )
            return staged
        except (_UnsafeDuckDBError, OSError):
            return out
        except duckdb.Error as exc:
            err_msg = str(exc).lower()
            if not isinstance(exc, duckdb.IOException) and not any(
                tok in err_msg for tok in ("lock", "busy", "conflicting")
            ):
                return out
        # Fallback snapshot strictly for transient DuckDB lock errors; validate sidecars & gen.
        tmp: Path | None = None
        try:
            sc_before = _sidecar_snapshot_state(duck_path)
            st_before = os.fstat(pinned_fd)
            st_path_before = duck_path.lstat()
            gen_before = _stat_gen(st_before)
            if (st_before.st_dev, st_before.st_ino) != (
                st_path_before.st_dev,
                st_path_before.st_ino,
            ):
                raise _UnsafeDuckDBError("DuckDB path swapped before fallback copy")
            snap_staged = _empty_duckdb_counts()
            snap_staged["duckdb_file_present"] = True
            os.lseek(pinned_fd, 0, os.SEEK_SET)
            with tempfile.NamedTemporaryFile(suffix=".duckdb", delete=False) as tf:
                tmp = Path(tf.name)
                with os.fdopen(os.dup(pinned_fd), "rb", closefd=True) as src_fh:
                    shutil.copyfileobj(src_fh, tf)
            sc_after = _sidecar_snapshot_state(duck_path)
            st_after = os.fstat(pinned_fd)
            st_path_after = duck_path.lstat()
            if (
                _stat_gen(st_after) != gen_before
                or (st_after.st_dev, st_after.st_ino)
                != (st_path_after.st_dev, st_path_after.st_ino)
                or sc_after != sc_before
            ):
                raise _UnsafeDuckDBError("DuckDB path or sidecar changed during fallback copy")
            with open_bounded_duckdb(tmp, read_only=True) as conn:
                _populate_duckdb_counts(
                    conn,
                    snap_staged,
                    today_et,
                    expected_account=expected_account,
                    expected_account_id=expected_account_id,
                    paper_strict=paper_strict,
                )
            snap_staged["ledger_read_ok"] = False
            snap_staged["ledger_read_snapshot_without_wal"] = True
            return snap_staged
        except (OSError, duckdb.Error):
            return out
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    finally:
        with contextlib.suppress(OSError):
            os.close(pinned_fd)


_IGNITION_CATEGORIES = frozenset(
    {
        "PREMARKET_CATALYST_LEADER",
        "SUDDEN_VOLUME_IGNITION",
        "DARKPOOL_ACCUMULATION_BREAKOUT",
    }
)


def _collect_executed_tv_alert_ids(
    manifest_dir: Path, active_positions: list[dict[str, Any]]
) -> set[str]:
    """Collect lowercase alert_ids already submitted/adopted in Paper Farm guards or DuckDB."""
    executed: set[str] = set()
    for pos in active_positions:
        cid = str(pos.get("client_order_id") or "").strip().lower()
        if cid.startswith("noesis-tv-"):
            executed.add(cid.removeprefix("noesis-tv-"))
    for acct in ALPACA_LANE_PROFILES:
        db_path = manifest_dir / _duckdb_filename(acct)
        try:
            staged_exec: set[str] = set()
            with _open_pinned_safe_duckdb(manifest_dir, db_path) as (conn, _fd):
                tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
                if "paper_entry_decisions" not in tables or _table_has_live_or_wrong_account_rows(
                    conn, "paper_entry_decisions", acct
                ):
                    continue
                rows = conn.execute(
                    "SELECT DISTINCT client_order_id FROM paper_entry_decisions "
                    "WHERE client_order_id LIKE 'noesis-tv-%'"
                ).fetchall()
                for (cid_raw,) in rows:
                    cid = str(cid_raw or "").strip().lower()
                    if cid.startswith("noesis-tv-"):
                        staged_exec.add(cid.removeprefix("noesis-tv-"))
            executed.update(staged_exec)
        except (OSError, duckdb.Error):
            continue
    return executed


def _collect_tv_half_auto_telemetry(
    manifest_dir: Path, *, now_utc: datetime | None = None
) -> dict[str, Any]:
    """Read TV Half-Auto pack, compounding manifest, movers & DuckDB audit (semi_auto=False)."""
    ref_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    pack_dir = manifest_dir / "tv_sota_pack"

    def _safe_tv_doc(doc_path: Path) -> dict[str, Any]:
        raw_d = _read_json_safe(doc_path, allowed_root=manifest_dir)
        return {} if _is_unsafe_paper_source_doc(doc_path, raw_d) else raw_d

    _paper_staged_vps = frozenset({"ALPACA_PAPER_200", "ALPACA_PAPER_1000", "IBKR_PAPER_4002"})

    def _trusted_preset_list(doc_path: Path) -> list[dict[str, Any]]:
        raw_d = _read_json_safe(doc_path, allowed_root=manifest_dir)
        if not raw_d or _is_unsafe_paper_source_doc(doc_path, raw_d):
            return []
        doc_aff = raw_d.get("paper_only") is True and raw_d.get("live_execution_enabled") is False
        doc_scan_stamped = (
            raw_d.get("schema_version") == "tier0.staged-tv-presets.v1"
            and raw_d.get("semi_auto_confirmed") is False
            and str(raw_d.get("venue_profile") or "").strip().upper() in _paper_staged_vps
        )
        items = raw_d.get("presets")
        if not isinstance(items, list):
            return []
        trusted: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict) or _is_unsafe_paper_source_doc(doc_path, item):
                continue
            row_aff = item.get("paper_only") is True and item.get("live_execution_enabled") is False
            row_scan_ok = (
                doc_scan_stamped
                and item.get("semi_auto_confirmed") is False
                and str(item.get("venue_profile") or raw_d.get("venue_profile") or "")
                .strip()
                .upper()
                in _paper_staged_vps
            )
            if (
                row_aff
                or row_scan_ok
                or (
                    doc_aff
                    and item.get("paper_only", True) is True
                    and item.get("live_execution_enabled", False) is False
                )
            ):
                trusted.append(item)
        return trusted

    tickets_doc = _safe_tv_doc(pack_dir / "live_half_auto_tickets.json")
    compounding_doc = _safe_tv_doc(pack_dir / "tv_compounding_manifest.json")
    movers_doc = _safe_tv_doc(manifest_dir / "live_whole_market_movers_manifest.json")
    cockpit_doc = _safe_tv_doc(pack_dir / "finos_tv_cockpit.json")
    coord_path = pack_dir / "tv_engine_coordination_manifest.json"
    raw_coord_doc = _read_json_safe(coord_path, allowed_root=manifest_dir)
    coord_tainted = _is_unsafe_paper_source_doc(coord_path, raw_coord_doc) or (
        bool(raw_coord_doc)
        and (
            raw_coord_doc.get("paper_only") is not True
            or raw_coord_doc.get("live_execution_enabled") is not False
        )
    )
    coord_gen_ts = (
        _parse_receipt_iso_utc(raw_coord_doc.get("generated_at_utc"))
        if isinstance(raw_coord_doc, Mapping) and raw_coord_doc
        else None
    )
    coord_fresh = (
        coord_gen_ts is not None and -60.0 <= (ref_now.timestamp() - coord_gen_ts) <= 120.0
    )
    coord_live_ok = bool(raw_coord_doc) and not coord_tainted and coord_fresh
    coord_doc = {} if coord_tainted else raw_coord_doc
    exec_path = manifest_dir / "paper_farm_execution_status.json"
    raw_exec_doc = _read_json_safe(exec_path, allowed_root=manifest_dir)
    exec_gen_ts = (
        _parse_receipt_iso_utc(raw_exec_doc.get("generated_at_utc"))
        if isinstance(raw_exec_doc, Mapping) and raw_exec_doc
        else None
    )
    exec_fresh = exec_gen_ts is not None and -60.0 <= (ref_now.timestamp() - exec_gen_ts) <= 120.0
    exec_status_u = (
        str(raw_exec_doc.get("status") or "").strip().upper()
        if isinstance(raw_exec_doc, Mapping)
        else ""
    )
    exec_healthy = exec_status_u == "SUPERVISING"
    exec_tainted = _is_unsafe_paper_source_doc(exec_path, raw_exec_doc) or (
        bool(raw_exec_doc)
        and (
            raw_exec_doc.get("paper_only") is not True
            or raw_exec_doc.get("live_execution_enabled") is not False
        )
    )
    exec_live_ok = bool(raw_exec_doc) and not exec_tainted and exec_fresh and exec_healthy
    exec_doc = raw_exec_doc if exec_live_ok else {}
    scan_list = _trusted_preset_list(pack_dir / "staged_scan_presets.json")
    manual_pack_path = pack_dir / "staged_tv_presets.json"
    manual_root_path = manifest_dir / "staged_tv_presets.json"
    raw_manual_pack = _read_json_safe(manual_pack_path, allowed_root=manifest_dir)
    manual_list = (
        _trusted_preset_list(manual_pack_path)
        if raw_manual_pack
        else _trusted_preset_list(manual_root_path)
    )
    tickets_list = tickets_doc.get("tickets")
    standby_list = tickets_doc.get("standby_presets")
    movers_entries = movers_doc.get("entries")

    audit_ids: set[str] = set()
    for audit_db in (
        pack_dir / "tv_half_auto_audit.duckdb",
        manifest_dir / "tv_half_auto_audit.duckdb",
    ):
        try:
            staged_audit: set[str] = set()
            with _open_pinned_safe_duckdb(manifest_dir, audit_db) as (conn, _fd):
                tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
                if "tv_staged_presets" in tables:
                    for (aid,) in conn.execute(
                        "SELECT DISTINCT alert_id FROM tv_staged_presets"
                    ).fetchall():
                        if aid is not None:
                            staged_audit.add(str(aid))
            audit_ids.update(staged_audit)
        except (OSError, duckdb.Error):
            continue
    audit_rows = len(audit_ids)

    t_items = (
        [t for t in tickets_list if isinstance(t, dict)] if isinstance(tickets_list, list) else []
    )
    s_items = (
        [s for s in standby_list if isinstance(s, dict)] if isinstance(standby_list, list) else []
    )
    m_items_raw = (
        [m for m in movers_entries if isinstance(m, dict)]
        if isinstance(movers_entries, list)
        else []
    )
    movers_price_obs_raw = movers_doc.get("price_observed_at_utc") or movers_doc.get(
        "observed_at_utc"
    )
    movers_obs_ts = (
        _parse_receipt_iso_utc(movers_price_obs_raw) if movers_price_obs_raw is not None else None
    )
    movers_obs_fresh = (
        movers_obs_ts is not None and -60.0 <= (ref_now.timestamp() - movers_obs_ts) <= 120.0
    )
    movers_obs_iso = (
        str(movers_price_obs_raw).strip()
        if movers_obs_fresh and isinstance(movers_price_obs_raw, str)
        else None
    )
    # P1-14, P1-17 & P2-02: resolve genuine price observation timestamps per symbol from row or
    # scanner sweep/top-mover records (never bar_close_utc / generated_at_utc fallback).
    doc_sess = (
        str(movers_doc.get("active_session") or movers_doc.get("session") or "").strip().upper()
    )
    sweep_obs_by_sym_sess: dict[tuple[str, str], tuple[float, str]] = {}
    for pool_key in (
        "sweep_records",
        "full_market_top_movers",
        "early_stage_ignition_movers",
        "first_hint_unusual_volume_movers",
        "unusual_volume_anomalies",
    ):
        pool_rows = movers_doc.get(pool_key)
        if not isinstance(pool_rows, list):
            continue
        for sr in pool_rows:
            if not isinstance(sr, Mapping):
                continue
            s_sym = str(sr.get("symbol") or "").strip().upper()
            s_sess = str(sr.get("session") or doc_sess or "").strip().upper()
            sr_ts_raw = sr.get("price_observed_at_utc") or sr.get("observed_at_utc")
            sr_ts = _parse_receipt_iso_utc(sr_ts_raw) if sr_ts_raw is not None else None
            if not s_sym or not s_sess or sr_ts is None or not isinstance(sr_ts_raw, str):
                continue
            prev_sr = sweep_obs_by_sym_sess.get((s_sym, s_sess))
            if prev_sr is None or sr_ts > prev_sr[0]:
                sweep_obs_by_sym_sess[(s_sym, s_sess)] = (sr_ts, sr_ts_raw.strip())

    best_by_sym: dict[str, tuple[float, int, dict[str, Any], str | None]] = {}
    for idx, m in enumerate(m_items_raw):
        sym_k = str(m.get("symbol") or "").strip().upper()
        if not sym_k:
            continue
        m_sess = str(m.get("session") or doc_sess or "").strip().upper()
        if "price_observed_at_utc" in m or "observed_at_utc" in m:
            row_ts_raw = m.get("price_observed_at_utc") or m.get("observed_at_utc")
            if row_ts_raw is None:
                continue
        else:
            sweep_match = sweep_obs_by_sym_sess.get((sym_k, m_sess)) if m_sess else None
            if sweep_match is not None:
                row_ts_raw = sweep_match[1]
            elif movers_price_obs_raw is not None and (
                not doc_sess or not m_sess or doc_sess == m_sess
            ):
                row_ts_raw = movers_price_obs_raw
            else:
                row_ts_raw = None
        if row_ts_raw is None:
            continue
        row_ts = _parse_receipt_iso_utc(row_ts_raw)
        if row_ts is None or not (-60.0 <= (ref_now.timestamp() - row_ts) <= 120.0):
            continue
        eff_iso = str(row_ts_raw).strip() if isinstance(row_ts_raw, str) else movers_obs_iso
        prev = best_by_sym.get(sym_k)
        if prev is None or (row_ts, -idx) > (prev[0], prev[1]):
            best_by_sym[sym_k] = (row_ts, -idx, m, eff_iso)

    def _mover_rank_score(entry: tuple[float, int, dict[str, Any], str | None]) -> float:
        raw_s = entry[2].get("score")
        if (
            isinstance(raw_s, (int, float))
            and not isinstance(raw_s, bool)
            and math.isfinite(float(raw_s))
        ):
            return float(raw_s)
        return 0.0

    m_items_sorted = sorted(
        best_by_sym.values(), key=lambda it: (-_mover_rank_score(it), -it[0], -it[1])
    )
    m_items_fresh: list[dict[str, Any]] = [it[2] for it in m_items_sorted]
    m_item_obs_iso: dict[int, str | None] = {id(it[2]): it[3] for it in m_items_sorted}
    m_items = m_items_raw
    if movers_obs_iso is None and m_items_sorted:
        movers_obs_iso = max(m_items_sorted, key=lambda it: it[0])[3]
    tickets_n = len(t_items)
    standby_n = len(s_items)
    scan_n = len(scan_list) if isinstance(scan_list, list) else 0
    manual_n = len(manual_list) if isinstance(manual_list, list) else 0

    ready_n = sum(
        1 for t in t_items if str(t.get("action_gate") or "").startswith("READY_HALF_AUTO")
    )
    combined_rows = m_items or [*t_items, *s_items]
    comp_uv = int(compounding_doc.get("unusual_vol_count") or 0) + int(
        compounding_doc.get("standby_unusual_vol_count") or 0
    )
    movers_uv = sum(1 for r in combined_rows if r.get("unusual_volume_buildup") is True)
    unusual_vol_n = max(comp_uv, movers_uv)

    comp_dp = int(compounding_doc.get("darkpool_hits_count") or 0) + int(
        compounding_doc.get("standby_darkpool_hits_count") or 0
    )
    movers_dp = sum(
        1
        for r in combined_rows
        if isinstance(r.get("darkpool_trf_ratio"), (int, float))
        and float(r["darkpool_trf_ratio"]) >= 0.35
    )
    darkpool_hits_n = max(comp_dp, movers_dp)

    movers_cov = sum(
        1 for r in combined_rows if isinstance(r.get("darkpool_trf_ratio"), (int, float))
    )
    darkpool_covered_n = max(
        int(compounding_doc.get("darkpool_trf_covered_count") or 0),
        movers_cov,
    )
    macro = (
        movers_doc.get("macro_regime")
        or tickets_doc.get("macro_regime")
        or compounding_doc.get("macro_regime")
        or {}
    )
    macro_regime = int(macro.get("regime", 0)) if isinstance(macro, dict) else 0
    macro_label = (
        str(macro.get("regime_label") or "NEUTRAL") if isinstance(macro, dict) else "NEUTRAL"
    )
    feed_sources = list(movers_doc.get("feed_sources") or tickets_doc.get("feed_sources") or [])
    pine_shas = (
        dict(compounding_doc["pine_shas"])
        if isinstance(compounding_doc.get("pine_shas"), dict)
        else {}
    )
    if (
        compounding_doc.get("pine_omni_sha256")
        and "tier0_pure_upstream_sota_24x5.pine" not in pine_shas
    ):
        pine_shas["tier0_pure_upstream_sota_24x5.pine"] = str(compounding_doc["pine_omni_sha256"])
    top_symbols = (
        list(compounding_doc["top_symbols"])[:15]
        if isinstance(compounding_doc.get("top_symbols"), list) and compounding_doc["top_symbols"]
        else [
            {
                "symbol": r.get("symbol"),
                "side": r.get("side"),
                "action_gate": r.get("action_gate") or r.get("watch_tier"),
                "score": r.get("score"),
                "rvol": r.get("rvol") if r.get("rvol") is not None else r.get("rvol_normalized"),
                "darkpool_trf_ratio": r.get("darkpool_trf_ratio"),
                "hidden_volume_ratio": r.get("hidden_volume_ratio"),
                "unusual_volume_buildup": bool(r.get("unusual_volume_buildup") is True),
            }
            for r in combined_rows[:15]
        ]
    )
    cockpit_rows = (
        list(cockpit_doc["openbb_rows"])
        if isinstance(cockpit_doc.get("openbb_rows"), list)
        else top_symbols
    )
    # P1-04 & R8 P1-10: Require fresh healthy SUPERVISING exec_doc (never DEAD/stale fallback).
    if exec_live_ok and "active_positions" in exec_doc:
        active_pos_raw = exec_doc.get("active_positions")
        pos_source_trusted = True
        exec_obs_epoch: float | None = float(exec_gen_ts) if exec_gen_ts is not None else None
    elif not raw_exec_doc and coord_live_ok:
        active_pos_raw = coord_doc.get("active_positions")
        pos_source_trusted = (
            coord_doc.get("paper_only") is True and coord_doc.get("live_execution_enabled") is False
        )
        exec_obs_epoch = (
            float(coord_gen_ts) if (pos_source_trusted and coord_gen_ts is not None) else None
        )
    else:
        active_pos_raw = None
        pos_source_trusted = False
        exec_obs_epoch = float(exec_gen_ts) if (exec_live_ok and exec_gen_ts is not None) else None

    def _active_pos_item_ok(pos_item: Any) -> bool:
        if not isinstance(pos_item, dict):
            return False
        if (
            str(pos_item.get("account") or "").strip().upper() not in ALL_FARM_ACCOUNTS
            or pos_item.get("paper_only", True) is not True
            or pos_item.get("live_execution_enabled", False) is not False
        ):
            return False
        pst = str(pos_item.get("status") or "").strip().upper()
        if pst in {"DEAD", "STOPPED", "CLOSED", "DOWN", "ERROR", "HALTED", "FAULT"}:
            return False
        for pk in ("observed_at_utc", "generated_at_utc", "updated_at_utc"):
            if pk in pos_item and pos_item.get(pk) is not None:
                pts = _parse_receipt_iso_utc(pos_item.get(pk))
                if pts is None or not (-60.0 <= (ref_now.timestamp() - pts) <= 120.0):
                    return False
        return True

    active_positions = (
        [p for p in active_pos_raw if _active_pos_item_ok(p)]
        if pos_source_trusted and isinstance(active_pos_raw, list)
        else []
    )
    venue_handles_raw = exec_doc.get("venue_order_handles") or (
        coord_doc.get("venue_order_handles") if coord_live_ok else None
    )
    venue_order_handles = dict(venue_handles_raw) if isinstance(venue_handles_raw, dict) else {}
    live_rpm_raw = exec_doc.get("rate_budget_live_rpm") if exec_live_ok else None
    rate_budget_live_rpm = dict(live_rpm_raw) if isinstance(live_rpm_raw, dict) else {}
    exec_counts_valid = exec_live_ok or (not raw_exec_doc and coord_live_ok)
    adopted_external_n: int | None = (
        max(
            int(exec_doc.get("adopted_external_positions_count") or 0) if exec_live_ok else 0,
            int(coord_doc.get("adopted_external_positions_count") or 0) if not raw_exec_doc else 0,
            sum(1 for p in active_positions if p.get("adopted_external") is True),
        )
        if exec_counts_valid
        else None
    )
    synthetic_offhours_n: int | None = (
        max(
            int(exec_doc.get("synthetic_offhours_trailed_count") or 0) if exec_live_ok else 0,
            int(coord_doc.get("synthetic_offhours_trailed_count") or 0) if not raw_exec_doc else 0,
            sum(
                1
                for p in active_positions
                if str(p.get("execution_mechanism") or "").startswith("SYNTHETIC_")
            ),
        )
        if exec_counts_valid
        else None
    )
    peak_reverse_n: int | None = (
        max(
            int(exec_doc.get("peak_reverse_armed_count") or 0) if exec_live_ok else 0,
            int(coord_doc.get("peak_reverse_armed_count") or 0) if not raw_exec_doc else 0,
            sum(1 for p in active_positions if p.get("peak_reverse_armed") is True),
        )
        if exec_counts_valid
        else None
    )
    rapid_reentry_n: int | None = (
        max(
            int(exec_doc.get("rapid_reentry_ready_count") or 0) if exec_live_ok else 0,
            int(coord_doc.get("rapid_reentry_ready_count") or 0) if not raw_exec_doc else 0,
            sum(1 for p in active_positions if p.get("rapid_reentry_ready") is True),
        )
        if exec_counts_valid
        else None
    )
    active_session = (
        str(
            exec_doc.get("active_session")
            or (m_items[0].get("session") if m_items else None)
            or tickets_doc.get("active_session")
            or compounding_doc.get("active_session")
            or "CLOSED"
        )
        .strip()
        .upper()
    )
    all_fresh_momentum_movers: list[dict[str, Any]] = []
    for row in m_items_fresh:
        sym = str(row.get("symbol") or "").strip().upper()
        if not sym:
            continue
        cat = (
            str(row.get("calibrated_category") or row.get("potential_category") or "UNKNOWN")
            .strip()
            .upper()
        )
        sess_lbl = str(row.get("session") or active_session or "CLOSED").strip().upper()
        score_raw = row.get("score")
        rvol_raw = (
            row.get("rvol_normalized")
            if row.get("rvol_normalized") is not None
            else row.get("rvol")
        )
        trf_raw = row.get("darkpool_trf_ratio")
        row_obs_iso = m_item_obs_iso.get(id(row))
        all_fresh_momentum_movers.append(
            {
                "symbol": sym,
                "calibrated_category": cat,
                "session": sess_lbl,
                "price_observed_at_utc": row_obs_iso,
                "observed_at_utc": row_obs_iso,
                "score": float(score_raw)
                if isinstance(score_raw, (int, float)) and not isinstance(score_raw, bool)
                else 0.0,
                "rvol": float(rvol_raw)
                if isinstance(rvol_raw, (int, float)) and not isinstance(rvol_raw, bool)
                else 0.0,
                "darkpool_trf_ratio": float(trf_raw)
                if isinstance(trf_raw, (int, float)) and not isinstance(trf_raw, bool)
                else None,
                "peak_confirmed": bool(row.get("peak_confirmed") is True),
            }
        )
    # P1-14: compute full-population fresh counts BEFORE [:15] display truncation.
    momentum_ignition_n = sum(
        1 for m in all_fresh_momentum_movers if m["calibrated_category"] in _IGNITION_CATEGORIES
    )
    momentum_climax_n = sum(
        1
        for m in all_fresh_momentum_movers
        if m["calibrated_category"] == "PARABOLIC_CLIMAX_SHORT_REVERSAL" or m["peak_confirmed"]
    )
    momentum_movers = all_fresh_momentum_movers[:15]
    executed_alert_ids = _collect_executed_tv_alert_ids(manifest_dir, active_positions)
    manual_dicts = (
        [p for p in manual_list if isinstance(p, dict)] if isinstance(manual_list, list) else []
    )
    staged_active_n = 0
    staged_stale_n = 0
    for preset in manual_dicts:
        aid = str(preset.get("alert_id") or "").strip().lower()
        p_vp = str(preset.get("venue_profile") or "").strip()
        p_sess = str(preset.get("session") or "").strip().upper()
        is_stale = (
            (bool(aid) and aid in executed_alert_ids)
            or not p_vp
            or (active_session != "CLOSED" and p_sess != active_session)
            or preset.get("semi_auto_confirmed") is not False
        )
        if is_stale:
            staged_stale_n += 1
        else:
            staged_active_n += 1
    return {
        "schema_version": "tier0.tv-half-auto-telemetry.v1",
        "semi_auto_confirmed": False,
        "live_execution_enabled": False,
        "qty": 1,
        "active_session": active_session,
        "tickets_count": tickets_n,
        "ready_tickets_count": ready_n,
        "standby_presets_count": standby_n,
        "schema_validated_count": int(tickets_doc.get("schema_validated_count") or 0),
        "staged_scan_presets_count": scan_n,
        "staged_manual_presets_count": manual_n,
        "staged_presets_total": scan_n + manual_n,
        "staged_alert_active_count": staged_active_n,
        "staged_alert_stale_count": staged_stale_n,
        "duckdb_audit_rows": audit_rows,
        "unusual_vol_count": unusual_vol_n,
        "darkpool_hits_count": darkpool_hits_n,
        "darkpool_trf_covered_count": darkpool_covered_n,
        "scanner_ranked_count": len(m_items),
        "scanner_extreme_eligible_count": sum(
            1 for m in m_items if m.get("extreme_mover_eligible") is True
        ),
        "momentum_movers": momentum_movers,
        "momentum_all_fresh_movers": all_fresh_momentum_movers,
        "momentum_fresh_symbols_count": len(all_fresh_momentum_movers),
        "momentum_observed_at_utc": movers_obs_iso,
        "momentum_stale": bool((m_items_raw and not momentum_movers) or not momentum_movers),
        "momentum_ignition_count": momentum_ignition_n,
        "momentum_climax_reversal_count": momentum_climax_n,
        "macro_regime": macro_regime,
        "macro_regime_label": macro_label,
        "feed_sources": feed_sources,
        "pine_omni_sha256": compounding_doc.get("pine_omni_sha256"),
        "pine_shas": pine_shas,
        "order_presets_present": (pack_dir / "tv_order_presets.json").is_file(),
        "finos_tv_cockpit_present": bool(cockpit_doc),
        "coordination_present": bool(coord_doc),
        "coordination_evaluated_count": int(coord_doc.get("staged_alerts_evaluated") or 0),
        "coordination_ready_count": int(coord_doc.get("ready_for_operator_confirm_count") or 0),
        "coordination_blocked_count": int(coord_doc.get("blocked_count") or 0),
        "execution_status_verified": exec_counts_valid and exec_obs_epoch is not None,
        "execution_observed_epoch_seconds": exec_obs_epoch,
        "active_trailed_positions": active_positions,
        "active_trailed_positions_count": len(active_positions) if exec_counts_valid else None,
        "adopted_external_positions_count": adopted_external_n,
        "synthetic_offhours_trailed_count": synthetic_offhours_n,
        "peak_reverse_armed_count": peak_reverse_n,
        "rapid_reentry_ready_count": rapid_reentry_n,
        "venue_order_handles": venue_order_handles,
        "rate_budget_live_rpm": rate_budget_live_rpm,
        "top_symbols": top_symbols,
        "tv_openbb_rows": cockpit_rows,
        "generated_at_et": tickets_doc.get("generated_at_et")
        or compounding_doc.get("generated_at_et"),
    }


def _live_quantity(raw: Any, *, absolute: bool = False) -> float | None:
    if isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if absolute:
        value = abs(value)
    return value if 0 <= value < float("inf") else None


def _live_nonneg_int(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw >= 0 else None
    if isinstance(raw, float) and math.isfinite(raw) and raw >= 0.0 and raw.is_integer():
        return int(raw)
    return None


def _is_paper_lane_doc(doc: Mapping[str, Any]) -> bool:
    if doc.get("paper_only") is True:
        return True
    env = doc.get("environment")
    return isinstance(env, str) and env.strip().upper() == "PAPER"


def _collect_live_executor_hold_state(
    manifest_dir: Path,
    observer_doc: Mapping[str, Any],
) -> dict[str, Any]:
    """Read live executor hold/coverage state from its existing published manifests.

    Reads ``lossless_coverage_manifest.json`` and ``paper_farm_execution_status.json``
    from the live manifest directory (falling back to ``observer_doc["entry_hold"]`` only
    when neither live executor file is present) so Prometheus/OTel export never reports 0
    unprotected shares while the executor holds entries and never drops sub-scrape holds.
    """
    raw_cov = _read_json_safe(
        _resolve_live_manifest_file(manifest_dir, "lossless_coverage_manifest.json")
    )
    raw_exec = _read_json_safe(
        _resolve_live_manifest_file(manifest_dir, "paper_farm_execution_status.json")
    )
    cov_doc = raw_cov if raw_cov and not _is_paper_lane_doc(raw_cov) else {}
    exec_doc = raw_exec if raw_exec and not _is_paper_lane_doc(raw_exec) else {}

    cov_ts = _parse_receipt_iso_utc(cov_doc.get("generated_at_utc"))
    exec_ts = _parse_receipt_iso_utc(exec_doc.get("generated_at_utc"))
    obs_ts = _parse_receipt_iso_utc(observer_doc.get("generated_at_utc"))

    cov_hold = cov_doc.get("entry_hold") if isinstance(cov_doc.get("entry_hold"), dict) else None
    exec_hold = exec_doc.get("entry_hold") if isinstance(exec_doc.get("entry_hold"), dict) else None
    obs_hold = (
        observer_doc.get("entry_hold") if isinstance(observer_doc.get("entry_hold"), dict) else None
    )

    selected_hold: dict[str, Any] | None = None
    hold_generated_at: str | None = None
    holds_total: int | None = None

    if cov_hold is not None and exec_hold is not None:
        if cov_ts is not None and exec_ts is not None and exec_ts > cov_ts:
            selected_hold = exec_hold
            hold_generated_at = str(exec_doc.get("generated_at_utc"))
            holds_total = _live_nonneg_int(exec_hold.get("holds_total"))
        elif cov_ts is not None and exec_ts is not None and cov_ts > exec_ts:
            selected_hold = cov_hold
            hold_generated_at = str(cov_doc.get("generated_at_utc"))
            holds_total = _live_nonneg_int(cov_hold.get("holds_total"))
        else:
            # Tied or missing timestamps: fail closed toward an open hold and higher count.
            if exec_hold.get("held") is True and cov_hold.get("held") is not True:
                selected_hold = exec_hold
                hold_generated_at = (
                    str(exec_doc.get("generated_at_utc"))
                    if isinstance(exec_doc.get("generated_at_utc"), str)
                    else None
                )
            else:
                selected_hold = cov_hold
                hold_generated_at = (
                    str(cov_doc.get("generated_at_utc"))
                    if isinstance(cov_doc.get("generated_at_utc"), str)
                    else None
                )
            counts = [
                n
                for n in (
                    _live_nonneg_int(cov_hold.get("holds_total")),
                    _live_nonneg_int(exec_hold.get("holds_total")),
                )
                if n is not None
            ]
            holds_total = max(counts) if counts else None
    elif cov_hold is not None:
        selected_hold = cov_hold
        hold_generated_at = (
            str(cov_doc.get("generated_at_utc"))
            if isinstance(cov_doc.get("generated_at_utc"), str)
            else None
        )
        holds_total = _live_nonneg_int(cov_hold.get("holds_total"))
    elif exec_hold is not None:
        selected_hold = exec_hold
        hold_generated_at = (
            str(exec_doc.get("generated_at_utc"))
            if isinstance(exec_doc.get("generated_at_utc"), str)
            else None
        )
        holds_total = _live_nonneg_int(exec_hold.get("holds_total"))
    elif obs_hold is not None:
        selected_hold = obs_hold
        hold_generated_at = (
            str(observer_doc.get("generated_at_utc"))
            if isinstance(observer_doc.get("generated_at_utc"), str)
            else None
        )
        holds_total = _live_nonneg_int(obs_hold.get("holds_total"))

    if holds_total is None and selected_hold is not None:
        holds_total = _live_nonneg_int(selected_hold.get("holds_total"))

    hold_active: bool | None = None
    if selected_hold is not None and isinstance(selected_hold.get("held"), bool):
        hold_active = selected_hold["held"]

    raw_exec_cov = exec_doc.get("lossless_coverage")
    exec_cov_sub: dict[str, Any] = raw_exec_cov if isinstance(raw_exec_cov, dict) else {}
    exec_cov_ts = _parse_receipt_iso_utc(exec_cov_sub.get("generated_at_utc"))
    cov_src: Mapping[str, Any] = cov_doc
    if not cov_doc or (
        exec_cov_sub and exec_cov_ts is not None and (cov_ts is None or exec_cov_ts > cov_ts)
    ):
        cov_src = exec_cov_sub

    exec_unprotected = _live_quantity(cov_src.get("unprotected_shares_count"))
    exec_total_shares = _live_quantity(cov_src.get("position_shares_total"))
    native_prot = _live_quantity(cov_src.get("natively_protected_shares"))
    synth_prot = _live_quantity(cov_src.get("synthetically_supervised_shares"))
    exec_protected_shares: float | None = None
    if native_prot is not None or synth_prot is not None:
        exec_protected_shares = (native_prot or 0.0) + (synth_prot or 0.0)

    exec_open_positions: int | None = None
    raw_table = cov_doc.get("share_protection_table")
    if isinstance(raw_table, list):
        exec_open_positions = len([row for row in raw_table if isinstance(row, Mapping)])
    elif isinstance(exec_doc.get("active_positions"), list):
        exec_open_positions = len(
            [row for row in exec_doc["active_positions"] if isinstance(row, Mapping)]
        )
    if (
        hold_active is True
        and (exec_open_positions is None or exec_open_positions == 0)
        and selected_hold is not None
        and isinstance(selected_hold.get("positions"), list)
        and len(selected_hold["positions"]) > 0
    ):
        exec_open_positions = len(selected_hold["positions"])

    if hold_generated_at is None:
        for cand_ts, cand_raw in (
            (cov_ts, cov_doc.get("generated_at_utc")),
            (exec_ts, exec_doc.get("generated_at_utc")),
            (obs_ts, observer_doc.get("generated_at_utc")),
        ):
            if cand_ts is not None and isinstance(cand_raw, str):
                hold_generated_at = cand_raw
                break

    return {
        "present": bool(cov_doc or exec_doc),
        "generated_at_utc": hold_generated_at,
        "hold_active": hold_active,
        "holds_total": holds_total,
        "unprotected_shares_count": exec_unprotected,
        "open_positions_count": exec_open_positions,
        "total_open_shares": exec_total_shares,
        "protected_shares_count": exec_protected_shares,
    }


def _collect_live_tier1_telemetry(manifest_dir: Path) -> dict[str, Any]:
    """Summarize the observer snapshot. Missing observations stay unknown."""
    doc = _read_json_safe(manifest_dir / "live_account_tier1_telemetry_manifest.json")
    audit = doc.get("lossless_coverage_audit")
    totals = (audit if isinstance(audit, dict) else {}) | doc

    raw_positions = doc.get("open_positions")
    positions = raw_positions if isinstance(raw_positions, list) else []
    count = _live_quantity(totals.get("live_open_positions_count"))
    rows_available = isinstance(raw_positions, list) and all(isinstance(p, dict) for p in positions)
    if rows_available and count is None:
        count = len(positions)
    complete_rows = rows_available and count == len(positions)

    def position_sum(field: str) -> float | None:
        if not complete_rows:
            return None
        result = 0.0
        for position in positions:
            value = _live_quantity(position.get(field), absolute=field == "qty")
            if value is None:
                return None
            if field == "extended_hours_protective_stop_shares":
                qty = _live_quantity(position.get("qty"), absolute=True)
                if qty is None:
                    return None
                value = min(value, qty)
            result += value
        return result

    def share_count(total_field: str, position_field: str) -> float | None:
        value = _live_quantity(totals.get(total_field))
        return value if value is not None else position_sum(position_field)

    total = share_count("live_total_open_shares", "qty")
    protected = share_count("live_protected_shares_count", "protected_shares")
    unprotected = share_count("live_unprotected_shares_count", "unprotected_shares")
    if total is not None and protected is not None:
        unprotected = max(unprotected or 0.0, total - protected)

    extended = position_sum("extended_hours_protective_stop_shares")
    ratio = _live_quantity(totals.get("extended_hours_protected_ratio"))
    if ratio is not None:
        ratio = min(ratio, 1.0)
    elif total == 0:
        ratio = 1.0
    elif total is not None and extended is not None:
        ratio = round(min(total, extended) / total, 6)

    all_protected = None
    if unprotected is not None:
        all_protected = unprotected == 0 and totals.get("all_live_shares_protected") is not False
    elif totals.get("all_live_shares_protected") is False:
        all_protected = False

    generated_at = doc.get("generated_at_utc")
    session = doc.get("active_session")
    if isinstance(generated_at, str):
        try:
            observed = datetime.fromisoformat(generated_at)
            if observed.utcoffset() is not None:
                session = eng.classify_us_equity_session_et(
                    int(observed.timestamp() * 1_000_000_000)
                )
        except (OverflowError, ValueError):
            session = None

    per_sym_positions: list[dict[str, Any]] = []
    if rows_available:
        for position in positions:
            sym = str(position.get("symbol") or "").strip().upper()
            if not sym:
                continue
            qty_v = _live_quantity(position.get("qty"), absolute=True)
            prot_v = _live_quantity(position.get("protected_shares"))
            unprot_v = _live_quantity(position.get("unprotected_shares"))
            if unprot_v is None and qty_v is not None and prot_v is not None:
                unprot_v = max(0.0, qty_v - prot_v)
            ext_v = _live_quantity(position.get("extended_hours_protective_stop_shares"))
            if qty_v is not None and ext_v is not None:
                ext_v = min(qty_v, ext_v)
            r612_raw = position.get("existing_stops_rule_612_compliant")
            r612_v = float(r612_raw) if isinstance(r612_raw, bool) else None
            upl_raw = position.get("unrealized_pl")
            upl_v = (
                float(upl_raw)
                if isinstance(upl_raw, (int, float))
                and not isinstance(upl_raw, bool)
                and math.isfinite(float(upl_raw))
                else 0.0
            )
            per_sym_positions.append(
                {
                    "symbol": sym,
                    "side": str(position.get("side") or position.get("broker_side") or "LONG")
                    .strip()
                    .upper(),
                    "qty": qty_v if qty_v is not None else 0.0,
                    "protected_shares": prot_v if prot_v is not None else 0.0,
                    "unprotected_shares": unprot_v if unprot_v is not None else 0.0,
                    "ext_hours_protected_shares": ext_v if ext_v is not None else 0.0,
                    "rule612_compliant": r612_v,
                    "unrealized_pl_usd": upl_v,
                }
            )

    executor_hold = _collect_live_executor_hold_state(manifest_dir, doc)

    return {
        "present": bool(doc),
        "read_only": doc.get("read_only"),
        "live_execution_enabled": doc.get("live_execution_enabled"),
        "generated_at_utc": generated_at,
        "active_session": session,
        "observer_reported_session": doc.get("active_session"),
        "open_positions_count": int(count) if count is not None else None,
        "total_open_shares": total,
        "protected_shares_count": protected,
        "unprotected_shares_count": unprotected,
        "extended_hours_protected_shares": extended,
        "extended_hours_protected_ratio": ratio,
        "all_shares_protected": all_protected,
        "open_positions": per_sym_positions,
        "executor_hold": executor_hold,
    }


def _exact_nonneg_decimal(raw: Any) -> Decimal | None:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        if isinstance(raw, Decimal):
            d = raw
        elif isinstance(raw, str):
            d = Decimal(raw.strip())
        else:
            d = Decimal(str(raw))
    except (InvalidOperation, ValueError):
        return None
    if not d.is_finite() or d < _DEC_ZERO:
        return None
    return d


def _collect_paper_broker_coverage_metrics(
    manifest_dir: Path, *, now_utc: datetime | None = None
) -> dict[str, Any]:
    """Read & reconcile PAPER broker share coverage (Alpaca + IBKR) fail-closed."""
    fail: dict[str, Any] = {
        "verified": False,
        "broker_protected_shares_ratio": None,
        "broker_unprotected_shares_count": None,
        "observed_epoch_seconds": None,
    }
    cov_path = manifest_dir / "lossless_coverage_manifest.json"
    doc = _read_json_safe(cov_path, allowed_root=manifest_dir, strict_decimal=True)
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    gen_ts = (
        _parse_receipt_iso_utc(doc.get("generated_at_utc")) if isinstance(doc, Mapping) else None
    )
    age = (now.timestamp() - gen_ts) if gen_ts is not None else None
    if (
        not isinstance(doc, Mapping)
        or _is_unsafe_paper_source_doc(cov_path, doc)
        or doc.get("schema_version") != "tier0.lossless-coverage.v1"
        or doc.get("paper_only") is not True
        or doc.get("live_execution_enabled", False) is not False
        or doc.get("environment") != "PAPER"
        or doc.get("complete") is not True
        or age is None
        or not (-60.0 <= age <= 120.0)
        or bool(doc.get("accounts_not_read"))
        or bool(doc.get("orders_unreadable_accounts"))
    ):
        return fail
    total_whole_dec = _exact_nonneg_decimal(doc.get("position_shares_total"))
    unprot_whole_dec = _exact_nonneg_decimal(doc.get("unprotected_shares_count"))
    has_frac = (
        "fractional_unprotected_qty" in doc and doc.get("fractional_unprotected_qty") is not None
    )
    frac_dec = (
        _exact_nonneg_decimal(doc.get("fractional_unprotected_qty")) if has_frac else _DEC_ZERO
    )
    all_prot = doc.get("all_shares_protected")
    if (
        total_whole_dec is None
        or unprot_whole_dec is None
        or frac_dec is None
        or not isinstance(all_prot, bool)
    ):
        return fail
    alpaca_unprot_dec = unprot_whole_dec + frac_dec
    if unprot_whole_dec > total_whole_dec or (alpaca_unprot_dec == _DEC_ZERO) != all_prot:
        return fail
    if "natively_protected_shares" in doc or "synthetically_supervised_shares" in doc:
        doc_nat = _exact_nonneg_decimal(doc.get("natively_protected_shares", 0))
        doc_syn = _exact_nonneg_decimal(doc.get("synthetically_supervised_shares", 0))
        if (
            doc_nat is None
            or doc_syn is None
            or (doc_nat + doc_syn + unprot_whole_dec != total_whole_dec)
        ):
            return fail

    ibkr_in_table = False
    table_ibkr_tot = _DEC_ZERO
    table_ibkr_native = _DEC_ZERO
    table_ibkr_managed = _DEC_ZERO
    table_ibkr_unprot = _DEC_ZERO
    table_ibkr_account_ids: set[str] = set()
    table_ibkr_syms: dict[str, tuple[Decimal, Decimal, Decimal]] = {}
    raw_table = doc.get("share_protection_table")
    if total_whole_dec > _DEC_ZERO or frac_dec > _DEC_ZERO:
        if not isinstance(raw_table, list) or not raw_table:
            return fail
    elif raw_table is not None and not isinstance(raw_table, list):
        return fail
    table = raw_table if isinstance(raw_table, list) else []
    row_whole_sum = _DEC_ZERO
    row_frac_sum = _DEC_ZERO
    row_unprot_sum = _DEC_ZERO
    for row in table:
        if not isinstance(row, Mapping) or _is_unsafe_paper_source_doc(cov_path, row):
            return fail
        row_acct = str(row.get("account") or "").strip().upper()
        if row_acct not in ALL_FARM_ACCOUNTS:
            return fail
        if row_acct != IBKR_PAPER_ACCOUNT:
            row_short = row_acct.removeprefix("ALPACA_")
            if "account_id" in row and row.get("account_id") is not None:
                r_aid_s = str(row.get("account_id") or "").strip().upper()
                if r_aid_s and r_aid_s not in {row_acct, row_short}:
                    return fail
            if row_acct in ALPACA_LANE_PROFILES:
                exp_row_lane = str(ALPACA_LANE_PROFILES[row_acct]["lane_id"]).strip().upper()
                exp_row_lane_s = exp_row_lane.split("_", 1)[0]
                for lk in ("lane", "lane_id"):
                    if lk in row and row.get(lk) is not None:
                        rl_s = str(row.get(lk) or "").strip().upper()
                        if rl_s and rl_s not in {row_acct, row_short, exp_row_lane, exp_row_lane_s}:
                            return fail
        if (
            row.get("paper_only", True) is not True
            or row.get("live_execution_enabled", False) is not False
            or (
                row.get("environment") is not None
                and str(row.get("environment")).strip().upper() != "PAPER"
            )
        ):
            return fail
        if row.get("orders_readable") is False or (
            "ORDERS_UNREADABLE" in str(row.get("owner_criterion_held_transition") or "").upper()
        ):
            return fail
        if (
            row.get("protection_fault_code") not in (None, "")
            or bool(row.get("protection_faults"))
            or (_exact_nonneg_decimal(row.get("protection_fault_count", 0)) or _DEC_ZERO)
            > _DEC_ZERO
            or any(
                tok in str(row.get(sk) or "").strip().upper()
                for sk in ("feed_status", "guard_status", "status")
                for tok in ("FEED_DOWN", "FAULT", "UNREADABLE", "STALE", "BROKEN")
            )
        ):
            return fail
        rw = _exact_nonneg_decimal(row.get("whole_shares", 0))
        if "unprotected_shares_count" in row:
            ru_raw = row.get("unprotected_shares_count")
        elif "unprotected_shares" in row:
            ru_raw = row.get("unprotected_shares")
        else:
            ru_raw = 0 if rw == _DEC_ZERO else None
        ru = _exact_nonneg_decimal(ru_raw)
        if rw is None or ru is None:
            return fail
        if "natively_protected_shares" in row:
            rn = _exact_nonneg_decimal(row.get("natively_protected_shares"))
        else:
            rn = _DEC_ZERO if rw == _DEC_ZERO else None
        if "synthetically_supervised_shares" in row:
            rs = _exact_nonneg_decimal(row.get("synthetically_supervised_shares"))
        elif "synthetic_covered_shares" in row:
            rs = _exact_nonneg_decimal(row.get("synthetic_covered_shares"))
        else:
            rs = _DEC_ZERO if (rw == _DEC_ZERO or rn is not None) else None
        has_rf = (
            "fractional_unprotected_qty" in row
            and row.get("fractional_unprotected_qty") is not None
        )
        rf = _exact_nonneg_decimal(row.get("fractional_unprotected_qty")) if has_rf else _DEC_ZERO
        if rn is None or rs is None or rf is None or ru > rw or (rn + rs + ru != rw):
            return fail
        if rf >= Decimal(1):
            return fail
        for qk in ("position_qty", "qty", "shares"):
            if qk in row and row.get(qk) is not None:
                pq = _exact_nonneg_decimal(row.get(qk))
                if pq is None or pq != rw + rf:
                    return fail
        for gk in ("guard_price_age_secs", "guard_heartbeat_age_secs"):
            if gk in row and row.get(gk) is not None:
                gage = _exact_nonneg_decimal(row.get(gk))
                if gage is None or gage > Decimal(60):
                    return fail

        if row.get("synthetic_guard_heartbeat_utc") is not None:
            sgh_ts = _parse_receipt_iso_utc(row.get("synthetic_guard_heartbeat_utc"))
            if sgh_ts is None or not (-60.0 <= (now.timestamp() - sgh_ts) <= 60.0):
                return fail
        if ru == _DEC_ZERO and rf == _DEC_ZERO and row.get("unprotected_reason") not in ("", None):
            return fail
        if rn > _DEC_ZERO:
            if "resting_stop_shares" in row:
                r_stop = _exact_nonneg_decimal(row.get("resting_stop_shares"))
                if r_stop is None or r_stop < rn:
                    return fail
            for stop_cnt_k in ("resting_stops_count", "native_stop_orders_count"):
                if stop_cnt_k in row:
                    s_cnt = _exact_nonneg_decimal(row.get(stop_cnt_k))
                    if s_cnt is None or s_cnt <= _DEC_ZERO:
                        return fail
            if "executable_stop_cover_shares" in row:
                ex_cov = _exact_nonneg_decimal(row.get("executable_stop_cover_shares"))
                if ex_cov is None or ex_cov < rn:
                    return fail
            if "native_stop_order_ids" in row and not row.get("native_stop_order_ids"):
                return fail
            if (
                row.get("native_protected_verified") is False
                or row.get("protected_by_native_stop") is False
            ):
                return fail
        if rs > _DEC_ZERO and (
            row.get("synthetic_supervisor_armed") is False
            or row.get("synthetic_exit_route_verified") is False
        ):
            return fail
        row_gap = ru + rf
        row_whole_sum += rw
        row_frac_sum += rf
        row_unprot_sum += row_gap
        if row_acct == IBKR_PAPER_ACCOUNT:
            ibkr_in_table = True
            table_ibkr_tot += rw + rf
            table_ibkr_native += rn
            table_ibkr_managed += rs
            table_ibkr_unprot += row_gap
            r_aid = str(row.get("account_id") or "").strip().upper()
            if r_aid:
                table_ibkr_account_ids.add(r_aid)
            r_sym = str(row.get("symbol") or "").strip().upper()
            if r_sym:
                pn, pm, pu = table_ibkr_syms.get(r_sym, (_DEC_ZERO, _DEC_ZERO, _DEC_ZERO))
                table_ibkr_syms[r_sym] = (pn + rn, pm + rs, pu + row_gap)
    if row_unprot_sum > alpaca_unprot_dec or (row_unprot_sum > _DEC_ZERO and all_prot):
        return fail
    if table and (
        row_whole_sum != total_whole_dec
        or row_frac_sum != frac_dec
        or row_unprot_sum != alpaca_unprot_dec
    ):
        return fail

    # P1-01/04/05: Require fresh, healthy, verified IBKR coverage & full component reconciliation.
    ibkr_path = manifest_dir / "ibkr_du_4002_live_automation_status.json"
    ibkr_doc = _read_json_safe(ibkr_path, allowed_root=manifest_dir, strict_decimal=True)
    if not ibkr_doc or _is_unsafe_paper_source_doc(
        ibkr_path, ibkr_doc, expected_account=IBKR_PAPER_ACCOUNT
    ):
        return fail
    ibkr_env = ibkr_doc.get("environment")
    ibkr_acct_id = str(ibkr_doc.get("account_id") or "").strip().upper()
    ibkr_hb_ts = (
        _parse_receipt_iso_utc(ibkr_doc.get("worker_heartbeat_utc"))
        if ibkr_doc.get("worker_heartbeat_utc") is not None
        else None
    )
    if (
        ibkr_doc.get("paper_only") is not True
        or ibkr_doc.get("live_execution_enabled") is not False
        or (ibkr_env is not None and str(ibkr_env).strip().upper() != "PAPER")
        or ibkr_doc.get("account_alias") != IBKR_PAPER_ACCOUNT
        or not re.fullmatch(r"DU[A-Z0-9]{4,}", ibkr_acct_id)
        or _has_live_or_invalid_ibkr_port(ibkr_doc)
        or ibkr_doc.get("native_submitter_wired") is not True
        or ibkr_doc.get("ready") is not True
        or ibkr_doc.get("tcp_reachable") is not True
        or ibkr_doc.get("worker_active") is not True
        or ibkr_hb_ts is None
        or not (-60.0 <= (now.timestamp() - ibkr_hb_ts) < 90.0)
        or bool(ibkr_doc.get("last_read_fault"))
        or bool(ibkr_doc.get("reconnecting"))
        or bool(ibkr_doc.get("entitlement_fault"))
    ):
        return fail
    if (
        "ibkr_account_id" in doc
        and str(doc.get("ibkr_account_id") or "").strip().upper() != ibkr_acct_id
    ):
        return fail
    if any(aid != ibkr_acct_id for aid in table_ibkr_account_ids):
        return fail
    exec_st_path = manifest_dir / "paper_farm_execution_status.json"
    exec_st_raw = _read_json_safe(exec_st_path, allowed_root=manifest_dir)
    exec_st_ts = (
        _parse_receipt_iso_utc(exec_st_raw.get("generated_at_utc"))
        if isinstance(exec_st_raw, Mapping) and exec_st_raw
        else None
    )
    if (
        not exec_st_raw
        or _is_unsafe_paper_source_doc(exec_st_path, exec_st_raw)
        or exec_st_raw.get("paper_only") is not True
        or exec_st_raw.get("live_execution_enabled") is not False
        or exec_st_raw.get("environment", "PAPER") != "PAPER"
        or str(exec_st_raw.get("status") or "").strip().upper() != "SUPERVISING"
        or exec_st_ts is None
        or not (-60.0 <= (now.timestamp() - exec_st_ts) <= 120.0)
        or (
            "active_session" in exec_st_raw
            and "session" in doc
            and exec_st_raw.get("active_session") != doc.get("session")
        )
        or bool(exec_st_raw.get("accounts_not_read"))
        or bool(exec_st_raw.get("orders_unreadable_accounts"))
    ):
        return fail
    if (
        "ibkr_account_id" in exec_st_raw
        and str(exec_st_raw.get("ibkr_account_id") or "").strip().upper() != ibkr_acct_id
    ):
        return fail
    exec_pos_list = exec_st_raw.get("active_positions")
    if exec_pos_list is not None and not isinstance(exec_pos_list, list):
        return fail
    if (total_whole_dec > _DEC_ZERO or frac_dec > _DEC_ZERO) and (
        not isinstance(exec_pos_list, list) or not exec_pos_list
    ):
        return fail
    if isinstance(exec_pos_list, list):
        if "active_positions_count" in exec_st_raw and exec_st_raw.get(
            "active_positions_count"
        ) != len(exec_pos_list):
            return fail
        table_acct_syms: set[tuple[str, str]] = {
            (
                str(r.get("account") or "").strip().upper(),
                str(r.get("symbol") or "").strip().upper(),
            )
            for r in table
        }
        exec_acct_syms: set[tuple[str, str]] = set()
        for pos in exec_pos_list:
            if not isinstance(pos, Mapping):
                return fail
            p_acct = str(pos.get("account") or "").strip().upper()
            p_sym = str(pos.get("symbol") or "").strip().upper()
            if not p_acct or not p_sym:
                return fail
            exec_acct_syms.add((p_acct, p_sym))
            if p_acct == IBKR_PAPER_ACCOUNT:
                p_aid = str(pos.get("account_id") or "").strip().upper()
                if p_aid and p_aid != ibkr_acct_id:
                    return fail
        if table_acct_syms != exec_acct_syms:
            return fail

    ibkr_gen_ts = _parse_receipt_iso_utc(ibkr_doc.get("generated_at_utc"))
    ibkr_obs_ts = _parse_receipt_iso_utc(ibkr_doc.get("last_observer_utc"))
    copied_flag = ibkr_doc.get("submitter_telemetry_copied")
    if copied_flag is not None and not isinstance(copied_flag, bool):
        return fail
    observed_tick = (
        ibkr_obs_ts is not None and ibkr_gen_ts is not None and ibkr_gen_ts == ibkr_obs_ts
    )
    is_copied = copied_flag if isinstance(copied_flag, bool) else observed_tick
    has_orig_ts = "unprotected_shares_count_at_utc" in ibkr_doc
    orig_cnt_ts = (
        _parse_receipt_iso_utc(ibkr_doc.get("unprotected_shares_count_at_utc"))
        if has_orig_ts
        else None
    )
    if is_copied or observed_tick or has_orig_ts:
        if orig_cnt_ts is None or (
            observed_tick and copied_flag is None and orig_cnt_ts == ibkr_gen_ts
        ):
            return fail
        ibkr_ts: float | None = orig_cnt_ts
    else:
        ibkr_ts = ibkr_gen_ts
    if (
        ibkr_gen_ts is None
        or ibkr_ts is None
        or not (-60.0 <= (now.timestamp() - ibkr_gen_ts) <= 120.0)
        or not (-60.0 <= (now.timestamp() - ibkr_ts) <= 120.0)
    ):
        return fail
    if (
        "native_covered_shares" not in ibkr_doc
        or "enforceable_managed_covered_shares" not in ibkr_doc
        or "unprotected_shares_count" not in ibkr_doc
    ):
        return fail
    ibkr_unprot_dec = _exact_nonneg_decimal(ibkr_doc.get("unprotected_shares_count"))
    ibkr_frac_dec = _exact_nonneg_decimal(ibkr_doc.get("fractional_unprotected_qty", 0))
    ibkr_native_dec = _exact_nonneg_decimal(ibkr_doc.get("native_covered_shares"))
    ibkr_managed_dec = _exact_nonneg_decimal(ibkr_doc.get("enforceable_managed_covered_shares"))
    if (
        ibkr_unprot_dec is None
        or ibkr_frac_dec is None
        or ibkr_frac_dec >= Decimal(1)
        or ibkr_native_dec is None
        or ibkr_managed_dec is None
    ):
        return fail
    if (
        "synthetic_supervisor_heartbeat_utc" in ibkr_doc
        and ibkr_doc.get("synthetic_supervisor_heartbeat_utc") is not None
    ):
        shb_ts_opt = _parse_receipt_iso_utc(ibkr_doc.get("synthetic_supervisor_heartbeat_utc"))
        if shb_ts_opt is None or not (-60.0 <= (now.timestamp() - shb_ts_opt) <= 120.0):
            return fail
    if ibkr_managed_dec > _DEC_ZERO:
        shb_ts = (
            _parse_receipt_iso_utc(ibkr_doc.get("synthetic_supervisor_heartbeat_utc"))
            if ibkr_doc.get("synthetic_supervisor_heartbeat_utc") is not None
            else None
        )
        if (
            ibkr_doc.get("synthetic_supervisor_armed") is not True
            or ibkr_doc.get("synthetic_exit_route_verified") is not True
            or shb_ts is None
            or not (-60.0 <= (now.timestamp() - shb_ts) <= 120.0)
        ):
            return fail
    ibkr_unprot_tot_dec = ibkr_unprot_dec + ibkr_frac_dec
    ibkr_exp_dec = ibkr_native_dec + ibkr_managed_dec + ibkr_unprot_tot_dec
    if "position_shares_total" in ibkr_doc:
        ibkr_reported_tot = _exact_nonneg_decimal(ibkr_doc.get("position_shares_total"))
        if ibkr_reported_tot is None or ibkr_reported_tot != ibkr_exp_dec:
            return fail

    # P1-03: Component-level IBKR reconciliation across positions, coverage, exec, & table
    pos_syms: dict[str, Decimal] = {}
    if "open_positions" in ibkr_doc and ibkr_doc.get("open_positions") is not None:
        raw_ops = ibkr_doc.get("open_positions")
        if not isinstance(raw_ops, list):
            return fail
        if ibkr_exp_dec > _DEC_ZERO and not raw_ops:
            return fail
        for p in raw_ops:
            if not isinstance(p, Mapping):
                return fail
            psym = str(p.get("symbol") or "").strip().upper()
            pqty = _exact_nonneg_decimal(p.get("qty", p.get("shares", 0)))
            if not psym or pqty is None or pqty <= _DEC_ZERO:
                return fail
            pos_syms[psym] = pos_syms.get(psym, _DEC_ZERO) + pqty
        if sum(pos_syms.values(), _DEC_ZERO) != ibkr_exp_dec:
            return fail
    cov_syms: dict[str, Decimal] = {}
    cov_comp_syms: dict[str, tuple[Decimal, Decimal, Decimal]] = {}
    raw_cbs = ibkr_doc.get("coverage_by_symbol")
    if isinstance(raw_cbs, Mapping):
        for sk, sv in raw_cbs.items():
            csym = str(sk or "").strip().upper()
            if not csym or not isinstance(sv, Mapping):
                return fail
            cn = _exact_nonneg_decimal(
                sv.get("native_covered_shares", sv.get("natively_protected_shares", 0))
            )
            cm = _exact_nonneg_decimal(
                sv.get(
                    "enforceable_managed_covered_shares",
                    sv.get("synthetically_supervised_shares", 0),
                )
            )
            cu = _exact_nonneg_decimal(
                sv.get("unprotected_shares", sv.get("unprotected_shares_count", 0))
            )
            if cn is None or cm is None or cu is None:
                return fail
            if "position_qty" in sv and sv.get("position_qty") is not None:
                cpq = _exact_nonneg_decimal(sv.get("position_qty"))
                if cpq is None or cpq != cn + cm + cu:
                    return fail
            cov_syms[csym] = cov_syms.get(csym, _DEC_ZERO) + cn + cm + cu
            pn, pm, pu = cov_comp_syms.get(csym, (_DEC_ZERO, _DEC_ZERO, _DEC_ZERO))
            cov_comp_syms[csym] = (pn + cn, pm + cm, pu + cu)
    elif isinstance(raw_cbs, list):
        for sv in raw_cbs:
            if not isinstance(sv, Mapping):
                return fail
            csym = str(sv.get("symbol") or "").strip().upper()
            if not csym:
                return fail
            cn = _exact_nonneg_decimal(
                sv.get("native_covered_shares", sv.get("natively_protected_shares", 0))
            )
            cm = _exact_nonneg_decimal(
                sv.get(
                    "enforceable_managed_covered_shares",
                    sv.get("synthetically_supervised_shares", 0),
                )
            )
            cu = _exact_nonneg_decimal(
                sv.get("unprotected_shares", sv.get("unprotected_shares_count", 0))
            )
            if cn is None or cm is None or cu is None:
                return fail
            if "position_qty" in sv and sv.get("position_qty") is not None:
                cpq = _exact_nonneg_decimal(sv.get("position_qty"))
                if cpq is None or cpq != cn + cm + cu:
                    return fail
            cov_syms[csym] = cov_syms.get(csym, _DEC_ZERO) + cn + cm + cu
            pn, pm, pu = cov_comp_syms.get(csym, (_DEC_ZERO, _DEC_ZERO, _DEC_ZERO))
            cov_comp_syms[csym] = (pn + cn, pm + cm, pu + cu)
    if cov_syms:
        if (
            sum(cov_syms.values(), _DEC_ZERO) != ibkr_exp_dec
            or sum((v[0] for v in cov_comp_syms.values()), _DEC_ZERO) != ibkr_native_dec
            or sum((v[1] for v in cov_comp_syms.values()), _DEC_ZERO) != ibkr_managed_dec
            or sum((v[2] for v in cov_comp_syms.values()), _DEC_ZERO) != ibkr_unprot_dec
        ):
            return fail
        if pos_syms and cov_syms != pos_syms:
            return fail
    elif ibkr_exp_dec > _DEC_ZERO and raw_cbs is not None:
        return fail
    if exec_st_raw and isinstance(exec_st_raw.get("active_positions"), list):
        exec_ibkr_syms: dict[str, Decimal] = {}
        for pos in exec_st_raw["active_positions"]:
            if (
                isinstance(pos, Mapping)
                and str(pos.get("account") or "").strip().upper() == IBKR_PAPER_ACCOUNT
            ):
                esym = str(pos.get("symbol") or "").strip().upper()
                eqty = _exact_nonneg_decimal(pos.get("qty", pos.get("shares", 0)))
                if not esym or eqty is None:
                    return fail
                exec_ibkr_syms[esym] = exec_ibkr_syms.get(esym, _DEC_ZERO) + eqty
        if exec_ibkr_syms:
            if sum(exec_ibkr_syms.values(), _DEC_ZERO) != ibkr_exp_dec:
                return fail
            if pos_syms and exec_ibkr_syms != pos_syms:
                return fail
            if cov_syms and exec_ibkr_syms != cov_syms:
                return fail
            if (
                table_ibkr_syms
                and {s: v[0] + v[1] + v[2] for s, v in table_ibkr_syms.items()} != exec_ibkr_syms
            ):
                return fail
    if table_ibkr_syms:
        table_ibkr_totals = {s: v[0] + v[1] + v[2] for s, v in table_ibkr_syms.items()}
        if pos_syms and table_ibkr_totals != pos_syms:
            return fail
        if cov_comp_syms and table_ibkr_syms != cov_comp_syms:
            return fail

    if ibkr_in_table:
        if (
            ibkr_exp_dec != table_ibkr_tot
            or ibkr_native_dec != table_ibkr_native
            or ibkr_managed_dec != table_ibkr_managed
            or ibkr_unprot_tot_dec != table_ibkr_unprot
        ):
            return fail
        combined_denom_dec = total_whole_dec + frac_dec
        combined_unprot_dec = alpaca_unprot_dec
    else:
        combined_denom_dec = total_whole_dec + frac_dec + ibkr_exp_dec
        combined_unprot_dec = alpaca_unprot_dec + ibkr_unprot_tot_dec

    if combined_denom_dec == _DEC_ZERO and combined_unprot_dec == _DEC_ZERO:
        ratio: float | None = 1.0
    elif combined_denom_dec > _DEC_ZERO:
        raw_ratio = (combined_denom_dec - combined_unprot_dec) / combined_denom_dec
        ratio = float(max(Decimal("0"), min(Decimal("1"), raw_ratio)))
        if combined_unprot_dec > _DEC_ZERO and ratio >= 1.0:
            ratio = math.nextafter(1.0, 0.0)
    else:
        ratio = None
    unprot_out = float(combined_unprot_dec)
    if combined_unprot_dec > _DEC_ZERO and unprot_out <= 0.0:
        unprot_out = math.nextafter(0.0, 1.0)
    obs_epoch = min(float(gen_ts), float(ibkr_ts)) if gen_ts is not None else None
    return {
        "verified": ratio is not None,
        "broker_protected_shares_ratio": ratio,
        "broker_unprotected_shares_count": unprot_out if ratio is not None else None,
        "observed_epoch_seconds": obs_epoch if ratio is not None else None,
    }


def _resolve_paper_broker_coverage_values(doc: Any) -> tuple[float, float, float]:
    """Return finite (protected_ratio, unprotected_shares_count, observed_epoch_s) or NaNs."""
    nan = float("nan")
    if not isinstance(doc, Mapping) or doc.get("verified") is not True:
        return nan, nan, nan
    ratio = _finite_float(doc.get("broker_protected_shares_ratio"))
    unprot = _finite_float(doc.get("broker_unprotected_shares_count"))
    obs_ep = _finite_float(doc.get("observed_epoch_seconds"))
    if ratio is None or unprot is None or obs_ep is None:
        return nan, nan, nan
    return ratio, unprot, obs_ep


MAX_PERSYMBOL_TELEMETRY_CORE_SYMBOLS = 100


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _collect_persymbol_telemetry(
    manifest_dir: Path,
    live_tier1: dict[str, Any],
    active_trailed: list[dict[str, Any]],
) -> dict[str, Any]:
    """Collect bounded per-symbol Sim/Paper/TCA/Calibration telemetry for Prometheus & OTel."""
    live_syms = {
        str(p["symbol"]).strip().upper()
        for p in (live_tier1.get("open_positions") or [])
        if isinstance(p, dict) and p.get("symbol")
    }
    active_syms = {
        str(p["symbol"]).strip().upper()
        for p in active_trailed
        if isinstance(p, dict) and p.get("symbol")
    }

    ps_manifest = _read_json_safe(manifest_dir / "persymbol_e2e_2020_2026_manifest.json")
    parity_doc = _read_json_safe(manifest_dir / "tca_parity_reconciliation_manifest.json")

    paper_tca_map: dict[str, dict[str, Any]] = {}
    raw_ptca = ps_manifest.get("postwall_paper_tca_by_symbol")
    if isinstance(raw_ptca, dict):
        for sym, row in raw_ptca.items():
            if isinstance(row, dict):
                paper_tca_map[str(sym).strip().upper()] = row

    # Aggregate TCA parity strata uniquely by (symbol, leg, session_bucket).
    parity_grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for item in parity_doc.get("strata") or []:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("symbol") or "").strip().upper()
        if not sym:
            continue
        leg = str(item.get("leg") or "COMBINED").strip().upper()
        sess = str(item.get("session_bucket") or "RTH").strip().upper()
        bucket = parity_grouped.setdefault(
            (sym, leg, sess),
            {"notional_sum": 0.0, "slip_num": 0.0, "slip_vals": [], "fill_vals": [], "env": []},
        )
        notional = max(0.0, _finite_float(item.get("notional_usd")) or 0.0)
        slip = _finite_float(item.get("slippage_bps_drift"))
        fill_d = _finite_float(item.get("fill_rate_drift"))
        env_v = item.get("parity_within_2x_envelope")
        if slip is not None:
            bucket["slip_vals"].append(slip)
            if notional > 0.0:
                bucket["notional_sum"] += notional
                bucket["slip_num"] += slip * notional
        if fill_d is not None:
            bucket["fill_vals"].append(fill_d)
        if isinstance(env_v, bool):
            bucket["env"].append(env_v)

    tca_parity_rows: list[dict[str, Any]] = []
    parity_syms: set[str] = set()
    for (sym, leg, sess), b in sorted(parity_grouped.items()):
        parity_syms.add(sym)
        if b["notional_sum"] > 0.0:
            slip_val = b["slip_num"] / b["notional_sum"]
        elif b["slip_vals"]:
            slip_val = sum(b["slip_vals"]) / len(b["slip_vals"])
        else:
            slip_val = 0.0
        fill_val = sum(b["fill_vals"]) / len(b["fill_vals"]) if b["fill_vals"] else 0.0
        within_2x = 1.0 if (b["env"] and all(b["env"])) else 0.0
        tca_parity_rows.append(
            {
                "symbol": sym,
                "leg": leg,
                "session_bucket": sess,
                "slippage_drift_bps": slip_val,
                "fill_rate_drift": fill_val,
                "within_2x_envelope": within_2x,
            }
        )

    # Determine bounded symbol allowlist: active paper + live + <=100 core sim symbols.
    core_candidates: list[str] = []
    seen_core: set[str] = set()
    for item in ps_manifest.get("symbol_catalog") or []:
        if not isinstance(item, dict) or not item.get("value"):
            continue
        sym = str(item["value"]).strip().upper()
        is_core = bool(
            item.get("has_tearsheet")
            or item.get("in_full_prewall_60")
            or item.get("in_bear_2022_2023_13")
            or item.get("in_calibrated_27")
            or item.get("has_postwall_paper_tca")
            or item.get("has_live_tier1_position")
        )
        if is_core and sym not in seen_core:
            seen_core.add(sym)
            core_candidates.append(sym)
    bounded_core = core_candidates[:MAX_PERSYMBOL_TELEMETRY_CORE_SYMBOLS]
    allowed_symbols = live_syms | active_syms | parity_syms | set(paper_tca_map) | set(bounded_core)

    # Read summary parquet if available to hydrate paper TCA fallback & calibrated floors.
    summary_pq = manifest_dir / "persymbol_unified_summary.parquet"
    rows_pq = manifest_dir / "persymbol_e2e_2020_2026_rows.parquet"
    trailing_rows: list[dict[str, Any]] = []
    trailing_src = ps_manifest.get("per_symbol_trailing_and_risk")
    if isinstance(trailing_src, dict):
        for sym, tinfo in sorted(trailing_src.items()):
            s_up = str(sym).strip().upper()
            if s_up not in allowed_symbols or not isinstance(tinfo, dict):
                continue
            for sess_col, sess_lbl in (
                ("rth_min_trailing_pct", "RTH"),
                ("premarket_min_trailing_pct", "PRE_MARKET"),
                ("afterhours_min_trailing_pct", "AFTER_HOURS"),
                ("overnight_min_trailing_pct", "OVERNIGHT"),
            ):
                fv = _finite_float(tinfo.get(sess_col))
                if fv is not None:
                    trailing_rows.append(
                        {"symbol": s_up, "session": sess_lbl, "min_trailing_pct": fv}
                    )

    if not paper_tca_map and summary_pq.is_file():
        try:
            sdf = pl.read_parquet(summary_pq)
            for r in sdf.iter_rows(named=True):
                sym = str(r.get("symbol") or "").strip().upper()
                if not sym:
                    continue
                if (r.get("paper_fills_count") or 0) > 0:
                    paper_tca_map[sym] = {
                        "fills_count": r.get("paper_fills_count"),
                        "mean_is_bps": r.get("paper_mean_is_bps"),
                        "p95_is_bps": r.get("paper_p95_is_bps"),
                        "mean_markout_60s_bps": r.get("paper_mean_markout_60s_bps"),
                    }
                    allowed_symbols.add(sym)
        except Exception as exc:  # noqa: BLE001
            _ = exc

    paper_rows: list[dict[str, Any]] = []
    for sym in sorted(paper_tca_map):
        row = paper_tca_map[sym]
        fills_v = _finite_float(row.get("fills_count")) or 0.0
        mean_is_v = _finite_float(row.get("mean_is_bps"))
        p95_is_v = _finite_float(row.get("p95_is_bps"))
        mk60_v = _finite_float(row.get("mean_markout_60s_bps"))
        if fills_v <= 0 and mean_is_v is None:
            continue
        paper_rows.append(
            {
                "symbol": sym,
                "fills_count": fills_v,
                "mean_is_bps": mean_is_v if mean_is_v is not None else 0.0,
                "p95_is_bps": p95_is_v if p95_is_v is not None else 0.0,
                "markout_60s_bps": mk60_v if mk60_v is not None else 0.0,
            }
        )

    # Sim E2E rows (bounded to allowed_symbols and deduplicated per symbol/strategy/leg/regime).
    sim_dedup: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    raw_sim_rows: list[dict[str, Any]] = []
    if rows_pq.is_file() and allowed_symbols:
        try:
            qdf = (
                pl.scan_parquet(str(rows_pq))
                .filter(
                    pl.col("prewall_only").fill_null(False)
                    & ~pl.col("postwall_observational").fill_null(False)
                    & pl.col("symbol").is_in(sorted(allowed_symbols))
                )
                .select(
                    [
                        "symbol",
                        "strategy_id",
                        "arm_id",
                        "leg",
                        "year_regime",
                        "net_pnl_usd",
                        "win_rate",
                        "profit_factor",
                        "trades_count",
                        "trailing_ratchets",
                        "max_lock_tier_max",
                    ]
                )
                .collect()
            )
            raw_sim_rows = qdf.to_dicts()
        except Exception as exc:  # noqa: BLE001
            _ = exc
    if not raw_sim_rows:
        core_rows = ps_manifest.get("core_symbol_rows")
        if isinstance(core_rows, list):
            raw_sim_rows = [
                r
                for r in core_rows
                if isinstance(r, dict)
                and str(r.get("symbol") or "").strip().upper() in allowed_symbols
            ]

    for r in raw_sim_rows:
        sym = str(r.get("symbol") or "").strip().upper()
        strat = str(r.get("strategy_id") or "").strip()
        leg = str(r.get("leg") or "COMBINED").strip().upper()
        regime = str(r.get("year_regime") or "ALL_PREWALL").strip()
        arm_id = str(r.get("arm_id") or "")
        if not sym or not strat:
            continue
        # Prefer headline S5 arm over secondary arms when deduplicating to protect cardinality.
        is_headline = (
            arm_id == "B1_PL_FIXED_OHLC_CENTRAL_ETB_ALL" or strat != "S5_PAPER_RULE_REPLAY_V1"
        )
        key = (sym, strat, leg, regime)
        if key in sim_dedup and not is_headline:
            continue
        net_v = _finite_float(r.get("net_pnl_usd"))
        wr_v = _finite_float(r.get("win_rate"))
        pf_v = _finite_float(r.get("profit_factor"))
        tr_v = _finite_float(r.get("trades_count"))
        rat_v = _finite_float(r.get("trailing_ratchets"))
        mlt_v = _finite_float(r.get("max_lock_tier_max"))
        if net_v is None and tr_v is None and rat_v is None and mlt_v is None:
            continue
        sim_dedup[key] = {
            "symbol": sym,
            "strategy_id": strat,
            "leg": leg,
            "regime": regime,
            "net_pnl_usd": net_v if net_v is not None else 0.0,
            "win_rate": wr_v if wr_v is not None else 0.0,
            "profit_factor": pf_v if pf_v is not None else 0.0,
            "trades_count": tr_v if tr_v is not None else 0.0,
            "trailing_ratchets": rat_v if rat_v is not None else 0.0,
            "max_lock_tier": mlt_v if mlt_v is not None else 0.0,
        }

    return {
        "core_symbols_cap": MAX_PERSYMBOL_TELEMETRY_CORE_SYMBOLS,
        "core_symbols_count": len(bounded_core),
        "paper_tca": paper_rows,
        "tca_parity_strata": tca_parity_rows,
        "sim_metrics": [sim_dedup[k] for k in sorted(sim_dedup)],
        "calibrated_trailing": trailing_rows,
    }


_LIVE_COVERAGE_STATES: tuple[str, ...] = (
    "protected",
    "unprotected",
    "hold_unprotected",
    "source_disagreement",
    "unknown",
)


def _live_coverage_metrics(manifest: dict[str, Any]) -> tuple[dict[str, float], str, int]:
    """Reconcile broker observer telemetry with live executor hold state for Prometheus/OTel.

    Conventions:
    - Existing ``performance.py`` convention: ``NaN`` denotes unknown scalar gauge values.
    - Prometheus instrumentation practices (https://prometheus.io/docs/practices/instrumentation/):
      gauges represent current state (never asserting ``0`` unprotected shares while an
      executor hold is active, and surfacing broker-vs-executor disagreement via ``NaN`` +
      the explicit labeled ``tier0_live_coverage_state`` enum gauge), while a monotonic
      counter (``tier0_live_protective_holds_total``) records hold episodes so holds shorter
      than the scrape interval remain visible via ``increase()``.
    """
    source = manifest.get("live_tier1_telemetry")
    telemetry = source if isinstance(source, dict) else {}
    obs_present = telemetry.get("present") is True
    raw_exec = telemetry.get("executor_hold")
    exec_hold = raw_exec if isinstance(raw_exec, dict) else {}

    obs_unprotected = (
        _live_quantity(telemetry.get("unprotected_shares_count")) if obs_present else None
    )
    obs_ratio = (
        _live_quantity(telemetry.get("extended_hours_protected_ratio")) if obs_present else None
    )
    obs_open = _live_quantity(telemetry.get("open_positions_count")) if obs_present else None
    obs_all_raw = telemetry.get("all_shares_protected") if obs_present else None
    obs_all_protected: bool | None = obs_all_raw if isinstance(obs_all_raw, bool) else None

    hold_active_raw = exec_hold.get("hold_active")
    hold_active: bool | None = hold_active_raw if isinstance(hold_active_raw, bool) else None
    holds_total = _live_nonneg_int(exec_hold.get("holds_total")) or 0
    exec_unprotected = _live_quantity(exec_hold.get("unprotected_shares_count"))
    exec_open = _live_quantity(exec_hold.get("open_positions_count"))
    exec_total = _live_quantity(exec_hold.get("total_open_shares"))
    exec_protected = _live_quantity(exec_hold.get("protected_shares_count"))

    obs_ts = _parse_receipt_iso_utc(telemetry.get("generated_at_utc")) if obs_present else None
    exec_ts = _parse_receipt_iso_utc(exec_hold.get("generated_at_utc"))
    observer_predates_executor = obs_ts is not None and exec_ts is not None and obs_ts < exec_ts

    nan = float("nan")
    values: dict[str, float] = {
        "telemetry_present": float(obs_present),
        "unprotected_shares_count": (
            float(obs_unprotected) if obs_unprotected is not None else nan
        ),
        "extended_hours_protected_ratio": float(obs_ratio) if obs_ratio is not None else nan,
        "open_positions_count": float(obs_open) if obs_open is not None else nan,
        "all_shares_protected": (
            float(obs_all_protected) if obs_all_protected is not None else nan
        ),
        "protective_hold_active": float(hold_active) if hold_active is not None else nan,
    }

    exec_reports_gap = hold_active is True or (
        exec_unprotected is not None and exec_unprotected > 0.0
    )
    if exec_reports_gap:
        # Broker observer disagrees when it has a contemporaneous (or untimestamped) snapshot
        # asserting 0 open positions, 0 unprotected shares, or all-protected while the executor
        # reports an open protective hold or unprotected shares.
        obs_asserts_clear = obs_present and (
            obs_unprotected == 0.0 or obs_open == 0.0 or obs_all_protected is True
        )
        if obs_asserts_clear and not observer_predates_executor:
            values["unprotected_shares_count"] = nan
            values["extended_hours_protected_ratio"] = nan
            values["open_positions_count"] = nan
            values["all_shares_protected"] = nan
            return values, "source_disagreement", holds_total

        obs_current_unprot = (
            obs_unprotected
            if obs_present and not observer_predates_executor and obs_unprotected is not None
            else None
        )
        obs_current_open = (
            obs_open
            if obs_present and not observer_predates_executor and obs_open is not None
            else None
        )
        if exec_unprotected is not None and exec_unprotected > 0.0:
            eff_unprot = (
                max(exec_unprotected, obs_current_unprot)
                if obs_current_unprot is not None
                else exec_unprotected
            )
        elif obs_current_unprot is not None and obs_current_unprot > 0.0:
            eff_unprot = obs_current_unprot
        else:
            # Active hold without a known positive share count: never report 0.
            eff_unprot = nan

        if exec_open is not None and exec_open > 0.0:
            eff_open = (
                max(exec_open, obs_current_open) if obs_current_open is not None else exec_open
            )
        elif obs_current_open is not None and obs_current_open > 0.0:
            eff_open = obs_current_open
        else:
            eff_open = nan

        if (
            obs_present
            and not observer_predates_executor
            and obs_ratio is not None
            and obs_current_unprot is not None
            and obs_current_unprot > 0.0
        ):
            eff_ratio = obs_ratio
        elif exec_total is not None and exec_total > 0.0 and exec_protected is not None:
            eff_ratio = round(min(exec_total, exec_protected) / exec_total, 6)
        else:
            eff_ratio = nan

        values["unprotected_shares_count"] = eff_unprot
        values["open_positions_count"] = eff_open
        values["extended_hours_protected_ratio"] = eff_ratio
        values["all_shares_protected"] = 0.0
        if math.isnan(eff_unprot):
            state = "unknown"
        elif hold_active is True:
            state = "hold_unprotected"
        else:
            state = "unprotected"
        return values, state, holds_total

    if not obs_present or obs_unprotected is None or obs_all_protected is None:
        return values, "unknown", holds_total
    if obs_unprotected > 0.0 or obs_all_protected is False:
        return values, "unprotected", holds_total
    return values, "protected", holds_total


def _live_coverage_gauges(manifest: dict[str, Any]) -> dict[str, float]:
    """Use NaN for unknown observations, including archived missing-manifest defaults."""
    gauges, _, _ = _live_coverage_metrics(manifest)
    return gauges


# Per-lane keys of the Audit 799 completeness block that are published in the manifests (the
# ``_``-prefixed working values of ``compute_anchored_lane_accounting`` are not).
def _public_completeness_fields(block: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in block.items() if not key.startswith("_")}


_INVENTORY_PARITY_KEYS: tuple[str, ...] = (
    "inventory_parity_ok",
    "inventory_mismatch_symbols",
    "inventory_abs_share_delta",
    "inventory_checked_at_utc",
    "inventory_parity_reason",
)


def _lane_anchored_block_with_parity(
    account: str,
    duck: Mapping[str, Any],
    *,
    live_positions: Any,
    checked_at_utc: datetime | str | None,
    flat_anchors: Mapping[str, datetime | str | None] | None,
    exclusions: Sequence[AnchoredFillExclusion] | None,
) -> dict[str, Any]:
    """Anchored accounting of one lane's ledger read (``duck``) plus its inventory check.

    The ledger position is known only with an anchor, a complete ledger read and no unusable
    post-anchor row; otherwise the check fails closed whatever the broker holds.
    """
    acct = str(account or "").strip().upper()
    anchor = resolve_flat_anchor_utc(acct, flat_anchors)
    test_exec, test_orders = (duck.get("test_fill_keys") or {}).get(acct, (set(), set()))
    block = compute_anchored_lane_accounting(
        duck.get("anchor_ledger_rows") or (),
        account=acct,
        flat_anchor_utc=anchor,
        test_execution_ids=test_exec,
        test_order_ids=test_orders,
        exclusions=PAPER_ANCHORED_FILL_EXCLUSIONS if exclusions is None else exclusions,
    )
    ledger_read_ok = duck.get("ledger_read_ok") is True
    ledger_known = (
        anchor is not None and ledger_read_ok and int(block["anchored_unusable_fills_count"]) == 0
    )
    parity = compute_inventory_parity(
        block["_ledger_net_qty"] if ledger_known else None,
        live_positions,
        checked_at_utc=checked_at_utc,
    )
    snapshot_read = duck.get("ledger_read_snapshot_without_wal") is True
    if anchor is None:
        parity["inventory_parity_reason"] = "no_flat_anchor"
    elif snapshot_read:
        parity["inventory_parity_reason"] = "ledger_snapshot_without_wal"
    elif not ledger_read_ok:
        parity["inventory_parity_reason"] = "ledger_unreadable"
    block.update(parity)
    block["ledger_read_ok"] = ledger_read_ok
    block["ledger_read_snapshot_without_wal"] = snapshot_read
    return block


def build_lane_realized_pnl_completeness(
    account: str,
    duck: Mapping[str, Any],
    status: Mapping[str, Any],
    *,
    reconcile_faults: int,
    unresolved_parked_fills: int,
    live_positions: Any,
    checked_at_utc: datetime | str | None,
    flat_anchors: Mapping[str, datetime | str | None] | None = None,
    exclusions: Sequence[AnchoredFillExclusion] | None = None,
) -> dict[str, Any]:
    """One lane's anchored accounting, inventory parity and fail-closed completeness verdict.

    ``realized_pnl_completeness_verified`` is True only when every one of these holds; each one
    that does not is named in ``realized_pnl_completeness_blockers``:

    * the lane has a flat anchor and its ledger was read in full;
    * no ledger row at or after the anchor had to be set aside as unusable;
    * the broker positions were read and equal the post-anchor ledger position per symbol;
    * ``reconcile_faults == 0`` and no parked fill is unresolved;
    * the lane's last reconcile reached the broker's newest fill (a backlog could hide a whole
      round trip behind a flat inventory);
    * no fill at or after the anchor was written off on a broker 404 without a ledger row
      (``WRITTEN_OFF_404_FILL_RESOLUTION_REASONS``): two such legs of one round trip leave the
      broker flat and the ledger without either. Such a row is terminal, so this blocker stays
      until the row is listed in ``exclusions`` (the explicit registry), its only release.

    A ledger read from a snapshot copy (the main file without the writer's WAL) is never a
    complete read (``ledger_snapshot_without_wal``).
    """
    block = _lane_anchored_block_with_parity(
        account,
        duck,
        live_positions=live_positions,
        checked_at_utc=checked_at_utc,
        flat_anchors=flat_anchors,
        exclusions=exclusions,
    )
    unusable_n = int(block["anchored_unusable_fills_count"])
    caught_up = (
        status.get("reconcile_caught_up") is True
        and status.get("reconcile_cycle_backlog_remaining") is not True
    )
    written_off = _post_anchor_written_off_fills(
        (duck.get("written_off_404_fills") or {}).get(str(account or "").strip().upper(), ()),
        account=account,
        flat_anchor_utc=block["flat_anchor_utc"],
        exclusions=PAPER_ANCHORED_FILL_EXCLUSIONS if exclusions is None else exclusions,
    )
    block["anchored_written_off_404_fills_count"] = len(written_off)
    block["anchored_written_off_404_fills"] = written_off
    blockers: list[str] = []
    if block["flat_anchor_utc"] is None:
        blockers.append("no_flat_anchor")
    if block["ledger_read_snapshot_without_wal"] is True:
        blockers.append("ledger_snapshot_without_wal")
    elif block["ledger_read_ok"] is not True:
        blockers.append("ledger_unreadable")
    if unusable_n > 0:
        blockers.append(f"anchored_unusable_fills={unusable_n}")
    if block["inventory_parity_ok"] is not True:
        blockers.append(f"inventory_parity:{block['inventory_parity_reason']}")
    if reconcile_faults != 0:
        blockers.append(f"reconcile_faults={reconcile_faults}")
    if unresolved_parked_fills != 0:
        blockers.append(f"unresolved_parked_fills={unresolved_parked_fills}")
    if not caught_up:
        blockers.append("reconcile_not_caught_up")
    if written_off:
        blockers.append(f"written_off_404_fills_after_anchor={len(written_off)}")
    block["integrity_error_parked_fills_count"] = int(
        duck.get("integrity_error_parked_fills_count") or 0
    )
    block["integrity_error_parked_unresolved_count"] = int(
        duck.get("integrity_error_parked_unresolved_count") or 0
    )
    block["realized_pnl_completeness_verified"] = not blockers
    block["realized_pnl_completeness_blockers"] = blockers
    return block


def build_combined_realized_pnl_completeness(
    blocks: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Combined anchored accounting and verdict over the lanes of ``blocks`` (account -> block).

    Anchored P&L and profit factor are one FIFO over every anchored lane's post-anchor fills
    (lots never match across accounts). The verdict is the AND over every configured Alpaca
    PAPER lane, each of which must itself be anchored and verified: a configured lane missing
    from ``blocks`` is a named blocker (``<lane>:lane_not_aggregated``), so a subset never
    reads as the farm. A lane outside that set (IBKR) has no anchor, contributes nothing to the
    anchored figures and is listed in ``unanchored_lanes``.
    """
    anchored = [a for a, b in blocks.items() if b.get("flat_anchor_utc") is not None]
    scope = [a for a in blocks if a in ALPACA_LANE_PROFILES]
    fifo = compute_fifo_roundtrip_attribution(
        [fill for a in anchored for fill in blocks[a].get("_anchored_fills") or ()]
    )
    anchors = sorted({str(blocks[a]["flat_anchor_utc"]) for a in anchored})
    deltas = [blocks[a].get("inventory_abs_share_delta") for a in scope]
    stamps = [blocks[a].get("inventory_checked_at_utc") for a in scope]
    blockers = [
        f"{a}:{reason}"
        for a in scope
        for reason in blocks[a].get("realized_pnl_completeness_blockers") or ()
    ]
    blockers.extend(f"{a}:lane_not_aggregated" for a in ALPACA_LANE_PROFILES if a not in blocks)
    if not scope:
        blockers.append("no_alpaca_paper_lane")
    by_class: dict[str, int] = {}
    for a in anchored:
        for name, n in (blocks[a].get("anchored_excluded_fills_by_classification") or {}).items():
            by_class[name] = by_class.get(name, 0) + int(n)
    return {
        # One instant when every anchored lane shares it (the canonical case), else the latest.
        "flat_anchor_utc": anchors[-1] if anchors else None,
        "flat_anchor_utc_by_lane": {a: blocks[a].get("flat_anchor_utc") for a in blocks},
        "anchored_lanes": anchored,
        "unanchored_lanes": [a for a in blocks if a not in anchored],
        "anchored_realized_pnl_usd": fifo["realized_pnl_usd"],
        "anchored_profit_factor": fifo["profit_factor"],
        "anchored_roundtrips_count": int(fifo["roundtrips"]),
        "anchored_wins_count": int(fifo["win_count"]),
        "anchored_losses_count": int(fifo["loss_count"]),
        "anchored_open_lots_count": int(fifo["open_inventory_lots"]),
        "anchored_fills_count": sum(int(blocks[a]["anchored_fills_count"]) for a in anchored),
        "pre_anchor_fills_count": sum(int(blocks[a]["pre_anchor_fills_count"]) for a in anchored),
        "pre_anchor_completeness_status": (
            PRE_ANCHOR_INCOMPLETE
            if any(
                blocks[a]["pre_anchor_completeness_status"] == PRE_ANCHOR_INCOMPLETE
                for a in anchored
            )
            else PRE_ANCHOR_NO_FILLS
            if anchored
            else PRE_ANCHOR_NO_FLAT_ANCHOR
        ),
        "anchored_excluded_fills_count": sum(
            int(blocks[a]["anchored_excluded_fills_count"]) for a in anchored
        ),
        "anchored_excluded_fills_by_classification": dict(sorted(by_class.items())),
        "anchored_unusable_fills_count": sum(
            int(blocks[a]["anchored_unusable_fills_count"]) for a in anchored
        ),
        "integrity_error_parked_fills_total": sum(
            int(b.get("integrity_error_parked_fills_count") or 0) for b in blocks.values()
        ),
        "inventory_parity_ok": bool(scope)
        and all(blocks[a].get("inventory_parity_ok") is True for a in scope),
        "inventory_mismatch_symbols": [
            {"account": a, **row}
            for a in sorted(scope)
            for row in blocks[a].get("inventory_mismatch_symbols") or ()
        ],
        "inventory_abs_share_delta": (
            float(round(sum(float(d) for d in deltas if d is not None), 6))
            if scope and all(d is not None for d in deltas)
            else None
        ),
        # The oldest check of the lanes in scope; None while any of them was not checked.
        "inventory_checked_at_utc": (
            min(str(st) for st in stamps) if scope and all(stamps) else None
        ),
        "realized_pnl_completeness_verified": not blockers,
        "realized_pnl_completeness_blockers": blockers,
    }


def verify_matched_publication_pair(
    manifest_dir: Path,
    *,
    accounts: Sequence[str] = tuple(ALPACA_LANE_PROFILES),
) -> dict[str, Any]:
    """Verify that the performance manifest and every lane status share one generation id.

    Fail-closed: refuses whenever ``publication_generation_id`` is missing, empty, or
    disagrees between ``paper_farm_live_performance_manifest.json``, any lane status file,
    or its ``per_lane[acct]`` mirror.
    """
    base = Path(manifest_dir)
    perf = _read_json_safe(base / "paper_farm_live_performance_manifest.json")
    perf_gen_raw = perf.get("publication_generation_id")
    perf_gen = (
        perf_gen_raw.strip() if isinstance(perf_gen_raw, str) and perf_gen_raw.strip() else None
    )
    if perf_gen is None:
        return {
            "ok": False,
            "reason": "publication_generation_missing",
            "publication_generation_id": None,
            "mismatched_lanes": list(accounts),
        }
    per_lane = perf.get("per_lane")
    per_lane_map = per_lane if isinstance(per_lane, Mapping) else {}
    mismatched: list[str] = []
    missing_lanes: list[str] = []
    for acct in accounts:
        lane_doc = _read_json_safe(base / f"{acct.lower()}_live_automation_status.json")
        lane_gen_raw = lane_doc.get("publication_generation_id")
        lane_gen = (
            lane_gen_raw.strip() if isinstance(lane_gen_raw, str) and lane_gen_raw.strip() else None
        )
        proof_doc = per_lane_map.get(acct)
        proof_gen_raw = (
            proof_doc.get("publication_generation_id") if isinstance(proof_doc, Mapping) else None
        )
        proof_gen = (
            proof_gen_raw.strip()
            if isinstance(proof_gen_raw, str) and proof_gen_raw.strip()
            else None
        )
        if lane_gen is None or proof_gen is None:
            missing_lanes.append(acct)
            mismatched.append(acct)
        elif lane_gen != perf_gen or proof_gen != perf_gen:
            mismatched.append(acct)
    if mismatched:
        reason = (
            "publication_generation_missing"
            if len(missing_lanes) == len(mismatched)
            else "publication_generation_mismatch"
        )
        return {
            "ok": False,
            "reason": reason,
            "publication_generation_id": perf_gen,
            "mismatched_lanes": mismatched,
        }
    return {
        "ok": True,
        "reason": "ok",
        "publication_generation_id": perf_gen,
        "mismatched_lanes": [],
    }


def _build_entry_hold_surface(manifest_dir: Path, worker: Mapping[str, Any]) -> dict[str, Any]:
    """Surface ``entry_hold.positions`` and ``unprotected_reason`` from supervisor & coverage."""
    raw_eh = worker.get("entry_hold")
    eh = raw_eh if isinstance(raw_eh, Mapping) else {}
    positions: list[str] = [str(p).strip() for p in (eh.get("positions") or ()) if str(p).strip()]
    reasons_by_pos: dict[str, str] = {}
    raw_reasons = eh.get("unprotected_reasons")
    if isinstance(raw_reasons, Mapping):
        for k, v in raw_reasons.items():
            key_s = str(k).strip()
            val_s = str(v).strip() if v is not None else ""
            if key_s and val_s:
                reasons_by_pos[key_s] = val_s
    coverage = _read_json_safe(manifest_dir / "lossless_coverage_manifest.json")
    if not positions and isinstance(coverage.get("entry_hold_positions"), list):
        positions = [str(p).strip() for p in coverage["entry_hold_positions"] if str(p).strip()]
    pos_set = set(positions)
    table = coverage.get("share_protection_table")
    if isinstance(table, list):
        for row in table:
            if not isinstance(row, Mapping):
                continue
            key_s = (
                f"{str(row.get('account') or '').strip()}:{str(row.get('symbol') or '').strip()}"
            )
            if pos_set and key_s not in pos_set:
                continue
            raw_r = row.get("unprotected_reason") or row.get("owner_criterion_held_transition")
            if raw_r is not None and str(raw_r).strip() and key_s not in reasons_by_pos:
                reasons_by_pos[key_s] = str(raw_r).strip()
    unique_reasons = sorted(set(reasons_by_pos.values()))
    summary_reason: str | None = (
        unique_reasons[0]
        if len(unique_reasons) == 1
        else (", ".join(unique_reasons) if unique_reasons else None)
    )
    return {
        "held": bool(eh.get("held") is True),
        "cause": eh.get("cause"),
        "since_utc": eh.get("since_utc"),
        "positions": positions,
        "unprotected_reason": summary_reason,
        "unprotected_reasons": dict(sorted(reasons_by_pos.items())),
        "holds_total": int(eh.get("holds_total") or 0),
        "last_cleared_utc": eh.get("last_cleared_utc"),
    }


def verify_lane_inventory_parity(
    duckdb_path: Path,
    account: str,
    live_positions: Any,
    *,
    checked_at_utc: datetime | str | None = None,
    flat_anchors: Mapping[str, datetime | str | None] | None = None,
    exclusions: Sequence[AnchoredFillExclusion] | None = None,
) -> dict[str, Any]:
    """One lane's broker-vs-ledger inventory check, read-only, for the lane status manifest.

    Reads the lane's ledger as the aggregator does and compares its post-anchor share position
    with ``live_positions``. Returns the ``inventory_*`` keys plus ``flat_anchor_utc``; a ledger
    that cannot be read, a lane without an anchor, an unusable post-anchor row and unreadable
    positions each give ``inventory_parity_ok=False`` with the reason stated.
    """
    block = _lane_anchored_block_with_parity(
        account,
        _read_lane_anchor_ledger(Path(duckdb_path), expected_account=account),
        live_positions=live_positions,
        checked_at_utc=checked_at_utc,
        flat_anchors=flat_anchors,
        exclusions=exclusions,
    )
    return {key: block[key] for key in (*_INVENTORY_PARITY_KEYS, "flat_anchor_utc")}


class PaperPerformanceAggregator:
    """Aggregate isolated per-lane status, TCA & DuckDB telemetry into manifest + FINOS JSON."""

    def __init__(self, manifest_dir: Path | None = None, *, duckdb_glob: str | None = None) -> None:
        self.manifest_dir = manifest_dir or default_manifest_dir()
        self.duckdb_glob = duckdb_glob

    def _resolve_duckdb_path(self, account: str) -> Path:
        primary = self.manifest_dir / _duckdb_filename(account)
        if primary.is_file():
            return primary
        pattern = self.duckdb_glob or f"{account.lower()}_*.duckdb"
        matches = sorted(self.manifest_dir.glob(pattern))
        return matches[0] if matches else primary

    def _collect_lane_with_samples(
        self,
        account: str,
        *,
        now_utc: datetime | None = None,
        live_positions: Mapping[str, Any] | None = None,
        live_positions_checked_at_utc: Mapping[str, datetime | str] | None = None,
        flat_anchors: Mapping[str, datetime | str | None] | None = None,
        anchored_exclusions: Sequence[AnchoredFillExclusion] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        ref_now = now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)
        slug = account.lower()
        status_path = self.manifest_dir / f"{slug}_live_automation_status.json"
        raw_status = _read_json_safe(status_path, allowed_root=self.manifest_dir)
        status_tainted = _is_unsafe_paper_source_doc(
            status_path, raw_status, expected_account=account
        )
        status_verified = _is_affirmatively_verified_paper_doc(
            status_path, raw_status, now_utc=ref_now, expected_account=account
        )
        status = {} if status_tainted else raw_status
        today_et = ref_now.astimezone(_NY_TZ).date()
        resolved_db = self._resolve_duckdb_path(account)
        status_aid = (
            str(raw_status.get("account_id") or "").strip()
            if isinstance(raw_status, Mapping) and not status_tainted
            else ""
        ) or None
        duck = _read_duckdb_counts(
            resolved_db,
            today_et,
            allowed_root=self.manifest_dir,
            expected_account=account,
            expected_account_id=status_aid,
        )
        default_lane = (
            ALPACA_LANE_PROFILES[account]["lane_id"]
            if account in ALPACA_LANE_PROFILES
            else "IBKR_SMART_24X5"
        )
        lane_id = (
            str(
                (status.get("lane_id") or status.get("strategy_profile"))
                if not status_tainted
                else default_lane
            )
            or default_lane
        )
        fast_sells = int(
            status.get("fast_sells")
            or (
                int(status.get("lossless_fast_sells") or 0) + int(status.get("fast_scratches") or 0)
            )
        )
        entries = max(int(status.get("entries") or 0), int(duck.get("duckdb_entries") or 0))
        entries_60s = int(status.get("entries_60s") or 0)
        orders_submitted = max(int(status.get("orders_submitted") or 0), duck["duckdb_orders"])
        if "fills" in status:
            fills = max(int(status["fills"]), duck["tca_fills_count"])
        else:
            fills = duck["tca_fills_count"]

        fill_details: list[dict[str, Any]] = duck["tca_fill_details"]
        lane_tca_detail = _summarize_tca_fill_details(fill_details)
        lane_fifo = compute_fifo_roundtrip_attribution(fill_details)

        status_rts = int(status.get("session_roundtrips") or 0)
        db_rts = int(duck["roundtrips"] or 0)
        rts = max(status_rts, db_rts, int(lane_fifo["roundtrips"]))
        status_pnl = status.get("session_realized_pnl_usd")
        if status_pnl is not None and float(status_pnl or 0.0) != 0.0:
            pnl_usd = float(status_pnl)
        elif db_rts > 0:
            pnl_usd = float(duck["realized_pnl_usd"])
        else:
            pnl_usd = float(lane_fifo["realized_pnl_usd"])

        if db_rts > 0 and lane_fifo["roundtrips"] == 0:
            lane_win_count = int(duck["wins"] or 0)
            lane_loss_count = max(0, db_rts - lane_win_count)
            lane_win_rate = round(lane_win_count / db_rts, 6)
        else:
            lane_win_count = int(lane_fifo["win_count"])
            lane_loss_count = int(lane_fifo["loss_count"])
            lane_win_rate = float(lane_fifo["win_rate"])

        is_vals: list[Decimal] = duck["tca_is_bps"]
        net_vals: list[Decimal] = duck["tca_total_net_cost_bps"]
        borrow_usd: Decimal = duck["tca_borrow_fee_usd"]
        borrow_bps_vals: list[Decimal] = duck["tca_borrow_bps"]
        mk60_vals: list[Decimal] = duck["tca_markout_60s_bps"]

        ext_orders = max(int(status.get("extended_hours_orders") or 0), duck["ext_orders_db"])
        ext_protected = max(
            int(status.get("extended_hours_protected") or 0), duck["ext_protected_db"]
        )
        ext_ratio = (min(ext_protected, ext_orders) / ext_orders) if ext_orders > 0 else 1.0
        sub_vs_fill_ratio = (
            min(1.0, fills / orders_submitted)
            if orders_submitted > 0
            else (1.0 if fills > 0 else 0.0)
        )

        dd_pct = round(float(status.get("daily_drawdown_pct") or 0.0), 6)
        status_latched = bool(
            status.get("breaker_tripped")
            or status.get("daily_drawdown_breaker_latched")
            or dd_pct >= 0.015
            or dd_pct <= -0.015
        )
        if generated_at := status.get("generated_at_utc"):
            try:
                observed = datetime.fromisoformat(generated_at)
                if (
                    observed.utcoffset() is not None
                    and observed.astimezone(_NY_TZ).date() != today_et
                ):
                    status_latched = False
                    dd_pct = 0.0
            except (ValueError, TypeError):
                pass  # Undated legacy status retains its existing breaker fallback.
        breaker_latched = bool(duck.get("breaker_latched_db") or status_latched)
        default_vp = "IBKR_PAPER_4002" if account == IBKR_PAPER_ACCOUNT else "ALPACA_PAPER_1000"
        default_rpm = 3000 if account == IBKR_PAPER_ACCOUNT else 1000
        default_res = 300 if account == IBKR_PAPER_ACCOUNT else 100
        raw_equity = _opt_num_float(status.get("equity"))
        equity_val = round(raw_equity, 2) if raw_equity is not None else None
        status_obs_epoch = (
            _parse_receipt_iso_utc(status.get("generated_at_utc"))
            if isinstance(status.get("generated_at_utc"), str)
            else None
        )
        acct_sub = status.get("account")
        raw_cash = _opt_num_float(
            status.get("cash")
            if status.get("cash") is not None
            else (acct_sub.get("cash") if isinstance(acct_sub, Mapping) else None)
        )
        if raw_cash is None and equity_val is not None:
            pos_list = status.get("open_positions")
            if not isinstance(pos_list, list):
                _exec_p = self.manifest_dir / "paper_farm_execution_status.json"
                _raw_ed = _read_json_safe(_exec_p, allowed_root=self.manifest_dir)
                _ed_ok = (
                    not _is_unsafe_paper_source_doc(_exec_p, _raw_ed)
                    and _raw_ed.get("paper_only") is True
                    and _raw_ed.get("live_execution_enabled") is False
                )
                exec_doc = _raw_ed if _ed_ok else {}
                raw_active = exec_doc.get("active_positions")
                pos_list = (
                    [
                        p
                        for p in raw_active
                        if isinstance(p, Mapping)
                        and str(p.get("account") or "").strip().upper() == account.upper()
                    ]
                    if isinstance(raw_active, list)
                    else []
                )
            open_mv_sum = 0.0
            for pos in pos_list:
                if not isinstance(pos, Mapping):
                    continue
                mv = _opt_num_float(pos.get("market_value"))
                if mv is None:
                    q_v = _opt_num_float(pos.get("qty")) or 0.0
                    px_v = (
                        _opt_num_float(
                            pos.get("current_price")
                            or pos.get("last_price")
                            or pos.get("entry_price")
                        )
                        or 0.0
                    )
                    mv = q_v * px_v
                open_mv_sum += abs(mv)
            cash_val: float | None = round(max(0.0, equity_val - open_mv_sum), 2)
        else:
            cash_val = round(raw_cash, 2) if raw_cash is not None else None
        cash_util_pct = (
            round(max(0.0, (equity_val - cash_val) / equity_val * 100.0), 2)
            if (equity_val is not None and equity_val > 0.0 and cash_val is not None)
            else None
        )
        _exec_cached_p = self.manifest_dir / "paper_farm_execution_status.json"
        _exec_cached_raw = _read_json_safe(_exec_cached_p, allowed_root=self.manifest_dir)
        exec_doc_cached = (
            _exec_cached_raw
            if (
                not _is_unsafe_paper_source_doc(_exec_cached_p, _exec_cached_raw)
                and _exec_cached_raw.get("paper_only") is True
                and _exec_cached_raw.get("live_execution_enabled") is False
            )
            else {}
        )
        rpm_per_acct = (
            exec_doc_cached.get("rate_budget_live_rpm", {}).get("per_account", {})
            if isinstance(exec_doc_cached.get("rate_budget_live_rpm"), Mapping)
            else {}
        )
        lane_exec_counters = (
            rpm_per_acct.get(account, {}).get("counters", {})
            if isinstance(rpm_per_acct, Mapping) and isinstance(rpm_per_acct.get(account), Mapping)
            else {}
        )
        if not isinstance(lane_exec_counters, Mapping):
            lane_exec_counters = {}
        auto_shorts_n = max(
            int(status.get("auto_shorts") or 0),
            int(lane_exec_counters.get("auto_shorts") or 0),
            int(duck.get("auto_shorts_db") or 0),
        )
        reverses_n = max(
            int(status.get("reverses") or 0),
            int(lane_exec_counters.get("reverses") or 0),
            int(lane_exec_counters.get("auto_reverses_dispatched") or 0),
            int(duck.get("reverses_db") or 0),
        )
        reentries_n = max(
            int(status.get("reentries") or 0),
            int(lane_exec_counters.get("reentries") or 0),
            int(lane_exec_counters.get("rapid_reentries_admitted") or 0),
            int(duck.get("reentries_db") or 0),
        )
        stop_replaces_n = max(
            int(status.get("stop_replaces") or 0),
            int(lane_exec_counters.get("stop_replaces") or 0),
        )
        paper_entries_under_breaker_record_only_n = max(
            int(status.get("paper_entries_under_breaker_record_only_total") or 0),
            int(lane_exec_counters.get("paper_entries_under_breaker_record_only_total") or 0),
            int(duck.get("paper_entries_under_breaker_record_only_db") or 0),
        )
        parked_fills_n = (
            int(duck.get("reconcile_parked_fills_count") or 0)
            if duck.get("parked_fills_table_present") is True
            else int(status.get("reconcile_parked_fills_count") or 0)
        )
        if (
            str(status.get("reconcile_status") or "").strip().upper() == "OK"
            and int(status.get("reconcile_faults") or 0) == 0
            and parked_fills_n == 0
        ):
            reconcile_faults_n = 0
        else:
            reconcile_faults_n = max(
                int(status.get("reconcile_faults") or 0),
                int(lane_exec_counters.get("reconcile_faults") or 0),
                1 if parked_fills_n > 0 else 0,
            )
        raw_record_only = status.get("paper_breaker_record_only")
        # Read the runtime value back; a paper lane with no status row is record-only by policy.
        record_only_flag = raw_record_only if isinstance(raw_record_only, bool) else True
        cursor_lag_secs: float | None = None
        cursor_ts_raw = duck.get("activity_cursor_updated_at_utc")
        if isinstance(cursor_ts_raw, str) and cursor_ts_raw.strip():
            with contextlib.suppress(ValueError, TypeError):
                c_dt = datetime.fromisoformat(cursor_ts_raw.replace("Z", "+00:00"))
                if c_dt.tzinfo is None:
                    c_dt = c_dt.replace(tzinfo=UTC)
                cursor_lag_secs = round(max(0.0, (ref_now - c_dt).total_seconds()), 2)
        metrics = {
            "worker_fills": duck["worker_fills"],
            "account": account,
            "lane_id": lane_id,
            "venue_profile": str(status.get("venue_profile") or default_vp),
            "rate_budget_max_rpm": int(status.get("rate_budget_max_rpm") or default_rpm),
            "exit_reserve_rpm": int(status.get("exit_reserve_rpm") or default_res),
            "paper_only": not status_tainted,
            "status_provenance_verified": bool(
                status_verified
                and not status_tainted
                and equity_val is not None
                and equity_val > 0.0
            ),
            "status_observed_epoch_seconds": (
                float(status_obs_epoch)
                if (
                    status_verified
                    and not status_tainted
                    and equity_val is not None
                    and equity_val > 0.0
                    and status_obs_epoch is not None
                )
                else None
            ),
            "_ledger_read_verified": (
                True if not duck.get("duckdb_file_present") else duck.get("ledger_read_ok") is True
            ),
            "live_execution_enabled": False,
            "equity": equity_val,
            "cash": cash_val,
            "cash_utilization_pct": cash_util_pct,
            "open_positions_count": int(status.get("open_positions_count") or 0),
            "drawdown_pct": dd_pct,
            "breaker_latched": breaker_latched,
            "paper_breaker_record_only": record_only_flag,
            "paper_entries_under_breaker_record_only_total": (
                paper_entries_under_breaker_record_only_n
            ),
            "tca_fills_under_breaker_override_count": int(
                duck.get("tca_fills_under_breaker_override_count") or 0
            ),
            "entries": entries,
            "entries_60s": entries_60s,
            "orders_submitted": orders_submitted,
            "fills": fills,
            "tca_fills_count": duck["tca_fills_count"],
            "tca_null_is_fills_count": int(duck.get("tca_null_is_fills_count") or 0),
            "tca_missing_causal_quote_fills_count": int(
                duck.get("tca_missing_causal_quote_fills_count") or 0
            ),
            "unique_orders_count": lane_tca_detail["unique_orders_count"],
            "tca_is_sample_count": len(is_vals),
            "mean_is_bps": round(float(_mean_decimal(is_vals)), 6) if is_vals else None,
            "median_is_bps": round(float(_percentile_decimal(is_vals, Decimal("0.50"))), 6)
            if is_vals
            else None,
            "p90_is_bps": round(float(_percentile_decimal(is_vals, Decimal("0.90"))), 6)
            if is_vals
            else None,
            "p95_is_bps": round(float(_percentile_decimal(is_vals, Decimal("0.95"))), 6)
            if is_vals
            else None,
            "order_mean_is_bps": lane_tca_detail["order_mean_is_bps"],
            "order_median_is_bps": lane_tca_detail["order_median_is_bps"],
            "notional_weighted_is_bps": lane_tca_detail["notional_weighted_is_bps"],
            "mean_execution_bps": lane_tca_detail["mean_execution_bps"],
            "order_mean_execution_bps": lane_tca_detail["order_mean_execution_bps"],
            "mean_delay_bps": lane_tca_detail["mean_delay_bps"],
            "liquid_ge10_fills_count": lane_tca_detail["liquid_ge10_fills_count"],
            "liquid_ge10_orders_count": lane_tca_detail["liquid_ge10_orders_count"],
            "liquid_ge10_mean_is_bps": lane_tca_detail["liquid_ge10_mean_is_bps"],
            "liquid_ge10_order_mean_is_bps": lane_tca_detail["liquid_ge10_order_mean_is_bps"],
            "liquid_ge10_notional_weighted_is_bps": lane_tca_detail[
                "liquid_ge10_notional_weighted_is_bps"
            ],
            "mean_total_net_cost_bps": round(float(_mean_decimal(net_vals)), 6)
            if net_vals
            else None,
            "total_borrow_fee_usd": round(float(borrow_usd), 6),
            "mean_borrow_bps": round(float(_mean_decimal(borrow_bps_vals)), 6),
            "mean_markout_60s_bps": (
                round(float(_mean_decimal(mk60_vals)), 6) if mk60_vals else None
            ),
            "extended_hours_orders": ext_orders,
            "extended_hours_protected": ext_protected,
            "extended_hours_protected_ratio": round(ext_ratio, 6),
            "submitted_vs_filled_ratio": round(sub_vs_fill_ratio, 6),
            "auto_shorts": auto_shorts_n,
            "reverses": reverses_n,
            "reentries": reentries_n,
            "stop_replaces": stop_replaces_n,
            "reconcile_faults": reconcile_faults_n,
            "reconcile_parked_fills_count": parked_fills_n,
            "unresolved_parked_fills_count": parked_fills_n,
            "adjudicated_unowned_fills_count": int(
                (
                    duck.get("adjudicated_unowned_fills_count")
                    if duck.get("parked_fills_table_present") is True
                    else status.get("adjudicated_unowned_fills_count")
                )
                or 0
            ),
            "non_tca_resolved_parked_fills_count": int(
                (
                    duck.get("non_tca_resolved_parked_fills_count")
                    if duck.get("parked_fills_table_present") is True
                    else status.get("non_tca_resolved_parked_fills_count")
                )
                or 0
            ),
            "markout_refresh_deferrals": max(
                int(status.get("markout_refresh_deferrals") or 0),
                int(lane_exec_counters.get("markout_refresh_deferrals") or 0),
            ),
            "reconcile_exit_context_capped": int(status.get("reconcile_exit_context_capped") or 0),
            "reconcile_causal_filter_dropped": int(
                status.get("reconcile_causal_filter_dropped") or 0
            ),
            "activity_cursor_updated_at_utc": cursor_ts_raw,
            "activity_cursor_lag_secs": cursor_lag_secs,
            "fast_sells": fast_sells,
            "roundtrips": rts,
            "realized_pnl_usd": round(pnl_usd, 2),
            "win_count": lane_win_count,
            "loss_count": lane_loss_count,
            "win_rate": lane_win_rate,
            "profit_factor": lane_fifo["profit_factor"],
            "avg_win_usd": lane_fifo["avg_win_usd"],
            "avg_loss_usd": lane_fifo["avg_loss_usd"],
            "expectancy_usd": lane_fifo["expectancy_usd"],
            "per_symbol_roundtrip_pnl": lane_fifo["per_symbol_roundtrip_pnl"],
            "duckdb_orders": duck["duckdb_orders"],
            "duckdb_entries": duck["duckdb_entries"],
            "status_present": bool(status),
            "ready": bool(status.get("ready") is True) if account == IBKR_PAPER_ACCOUNT else None,
            "tcp_reachable": (
                bool(status.get("tcp_reachable") is True)
                if account == IBKR_PAPER_ACCOUNT and status.get("tcp_reachable") is not None
                else None
            ),
            "account_id": (
                str(status["account_id"])
                if account == IBKR_PAPER_ACCOUNT and status.get("account_id")
                else None
            ),
        }
        # Audit 799. Positions the caller did not hand over for this lane are unreadable, and a
        # check time is taken from the caller or, for positions handed over without one, from
        # this aggregation.
        lane_positions = (live_positions or {}).get(account)
        checked_at: datetime | str | None = (live_positions_checked_at_utc or {}).get(account)
        if checked_at is None and lane_positions is not None:
            checked_at = ref_now
        completeness = build_lane_realized_pnl_completeness(
            account,
            duck,
            status,
            reconcile_faults=reconcile_faults_n,
            unresolved_parked_fills=parked_fills_n,
            live_positions=lane_positions,
            checked_at_utc=checked_at,
            flat_anchors=flat_anchors,
            exclusions=anchored_exclusions,
        )
        samples: dict[str, Any] = {
            "is_bps": is_vals,
            "net_bps": net_vals,
            "borrow_usd": borrow_usd,
            "borrow_bps": borrow_bps_vals,
            "markout_60s_bps": mk60_vals,
            "fill_details": fill_details,
            "completeness": completeness,
        }
        return metrics, samples

    def collect_lane_metrics(
        self,
        account: str,
        *,
        live_positions: Mapping[str, Any] | None = None,
        live_positions_checked_at_utc: Mapping[str, datetime | str] | None = None,
        flat_anchors: Mapping[str, datetime | str | None] | None = None,
        anchored_exclusions: Sequence[AnchoredFillExclusion] | None = None,
        publication_generation_id: str | None = None,
    ) -> dict[str, Any]:
        metrics, samples = self._collect_lane_with_samples(
            account,
            live_positions=live_positions,
            live_positions_checked_at_utc=live_positions_checked_at_utc,
            flat_anchors=flat_anchors,
            anchored_exclusions=anchored_exclusions,
        )
        metrics.update(_public_completeness_fields(samples["completeness"]))
        return metrics

    def aggregate(
        self,
        *,
        accounts: tuple[str, ...] = ALL_FARM_ACCOUNTS,
        output_path: Path | None = None,
        finos_output_path: Path | None = None,
        prom_output_path: Path | None = None,
        otlp_endpoint: str | None = None,
        meter_provider: MeterProvider | None = None,
        now_utc: datetime | None = None,
        genai_max_age_seconds: float | None = None,
        genai_expected_source_ids: frozenset[str] | None = None,
        genai_expected_content_sha256: str | None = None,
        genai_dedup_state_path: Path | None = None,
        live_positions: Mapping[str, Any] | None = None,
        live_positions_checked_at_utc: Mapping[str, datetime | str] | None = None,
        flat_anchors: Mapping[str, datetime | str | None] | None = None,
        anchored_exclusions: Sequence[AnchoredFillExclusion] | None = None,
        publication_generation_id: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate the lanes into the performance manifest and the FINOS export.

        ``live_positions`` (account -> broker positions as ``normalize_live_positions`` reads
        them) is this cycle's broker inventory for the Audit 799 broker-vs-ledger check. A lane
        that is not in it was not read: its ``inventory_parity_ok`` and
        ``realized_pnl_completeness_verified`` are False. ``flat_anchors`` and
        ``anchored_exclusions`` override the canonical anchors and exclusion registry.
        """
        ref_now = now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)
        lanes: dict[str, dict[str, Any]] = {}
        completeness_blocks: dict[str, dict[str, Any]] = {}
        all_is: list[Decimal] = []
        all_net: list[Decimal] = []
        all_borrow_bps: list[Decimal] = []
        all_mk60: list[Decimal] = []
        all_fill_details: list[dict[str, Any]] = []
        total_borrow_usd = _DEC_ZERO

        for acct in accounts:
            metrics, samples = self._collect_lane_with_samples(
                acct,
                now_utc=ref_now,
                live_positions=live_positions,
                live_positions_checked_at_utc=live_positions_checked_at_utc,
                flat_anchors=flat_anchors,
                anchored_exclusions=anchored_exclusions,
            )
            lanes[acct] = metrics
            completeness_blocks[acct] = samples["completeness"]
            is_s = samples["is_bps"]
            net_s = samples["net_bps"]
            bb_s = samples["borrow_bps"]
            mk_s = samples["markout_60s_bps"]
            fd_s = samples["fill_details"]
            b_u = samples["borrow_usd"]
            if isinstance(is_s, list):
                all_is.extend(is_s)
            if isinstance(net_s, list):
                all_net.extend(net_s)
            if isinstance(bb_s, list):
                all_borrow_bps.extend(bb_s)
            if isinstance(mk_s, list):
                all_mk60.extend(mk_s)
            if isinstance(fd_s, list):
                all_fill_details.extend(fd_s)
            if isinstance(b_u, Decimal):
                total_borrow_usd += b_u

        df = pl.DataFrame(list(lanes.values()))
        max_dd = max((float(m["drawdown_pct"]) for m in lanes.values()), default=0.0)
        total_submitted = int(df["orders_submitted"].sum())
        total_fills = int(df["fills"].sum())
        total_ext_orders = int(df["extended_hours_orders"].sum())
        total_ext_protected = int(df["extended_hours_protected"].sum())
        ext_protected_ratio = (
            min(total_ext_protected, total_ext_orders) / total_ext_orders
            if total_ext_orders > 0
            else 1.0
        )
        submitted_vs_filled_ratio = (
            min(1.0, total_fills / total_submitted)
            if total_submitted > 0
            else (1.0 if total_fills > 0 else 0.0)
        )

        combined_tca_detail = _summarize_tca_fill_details(all_fill_details)
        tca_summary = {
            # Every recorded fill; the IS statistics below are over the fills that have one.
            "tca_fills_count": sum(int(m["tca_fills_count"]) for m in lanes.values()),
            "tca_null_is_fills_count": sum(
                int(m["tca_null_is_fills_count"]) for m in lanes.values()
            ),
            "tca_missing_causal_quote_fills_count": sum(
                int(m["tca_missing_causal_quote_fills_count"]) for m in lanes.values()
            ),
            "unique_orders_count": combined_tca_detail["unique_orders_count"],
            "tca_is_sample_count": len(all_is),
            "orders_submitted": total_submitted,
            "fills_confirmed": total_fills,
            "mean_is_bps": round(float(_mean_decimal(all_is)), 6) if all_is else None,
            "median_is_bps": round(float(_percentile_decimal(all_is, Decimal("0.50"))), 6)
            if all_is
            else None,
            "p90_is_bps": round(float(_percentile_decimal(all_is, Decimal("0.90"))), 6)
            if all_is
            else None,
            "p95_is_bps": round(float(_percentile_decimal(all_is, Decimal("0.95"))), 6)
            if all_is
            else None,
            "order_mean_is_bps": combined_tca_detail["order_mean_is_bps"],
            "order_median_is_bps": combined_tca_detail["order_median_is_bps"],
            "notional_weighted_is_bps": combined_tca_detail["notional_weighted_is_bps"],
            "mean_execution_bps": combined_tca_detail["mean_execution_bps"],
            "order_mean_execution_bps": combined_tca_detail["order_mean_execution_bps"],
            "mean_delay_bps": combined_tca_detail["mean_delay_bps"],
            "liquid_ge10_fills_count": combined_tca_detail["liquid_ge10_fills_count"],
            "liquid_ge10_orders_count": combined_tca_detail["liquid_ge10_orders_count"],
            "liquid_ge10_mean_is_bps": combined_tca_detail["liquid_ge10_mean_is_bps"],
            "liquid_ge10_order_mean_is_bps": combined_tca_detail["liquid_ge10_order_mean_is_bps"],
            "liquid_ge10_notional_weighted_is_bps": combined_tca_detail[
                "liquid_ge10_notional_weighted_is_bps"
            ],
            "mean_total_net_cost_bps": round(float(_mean_decimal(all_net)), 6) if all_net else None,
            "total_borrow_fee_usd": round(float(total_borrow_usd), 6),
            "mean_borrow_bps": round(float(_mean_decimal(all_borrow_bps)), 6),
            "mean_markout_60s_bps": (
                round(float(_mean_decimal(all_mk60)), 6) if all_mk60 else None
            ),
            "extended_hours_orders": total_ext_orders,
            "extended_hours_protected": total_ext_protected,
            "extended_hours_protected_ratio": round(ext_protected_ratio, 6),
            "submitted_vs_filled_ratio": round(submitted_vs_filled_ratio, 6),
        }

        combined = {
            "combined_equity_usd": round(
                sum(m["equity"] for m in lanes.values() if m["equity"] is not None), 2
            ),
            "accounts_with_equity": sum(m["equity"] is not None for m in lanes.values()),
            "max_drawdown_pct": round(max_dd, 6),
            "any_breaker_latched": any(bool(m.get("breaker_latched")) for m in lanes.values()),
            "paper_breaker_record_only": all(
                m.get("paper_breaker_record_only") is not False for m in lanes.values()
            ),
            "paper_entries_under_breaker_record_only_total": int(
                df["paper_entries_under_breaker_record_only_total"].sum()
            ),
            "tca_fills_under_breaker_override_count": int(
                df["tca_fills_under_breaker_override_count"].sum()
            ),
            "adjudicated_unowned_fills_total": sum(
                int(m.get("adjudicated_unowned_fills_count") or 0) for m in lanes.values()
            ),
            "non_tca_resolved_parked_fills_total": sum(
                int(m.get("non_tca_resolved_parked_fills_count") or 0) for m in lanes.values()
            ),
            "markout_refresh_deferrals_total": sum(
                int(m.get("markout_refresh_deferrals") or 0) for m in lanes.values()
            ),
            "entries": int(df["entries"].sum()),
            "orders_submitted": total_submitted,
            "fills": total_fills,
            "auto_shorts": int(df["auto_shorts"].sum()),
            "reverses": int(df["reverses"].sum()),
            "reentries": int(df["reentries"].sum()),
            "stop_replaces": int(df["stop_replaces"].sum()),
            "fast_sells": int(df["fast_sells"].sum()),
            "roundtrips": int(df["roundtrips"].sum()),
            "realized_pnl_usd": round(float(df["realized_pnl_usd"].sum()), 2),
            "tca_fills_count": tca_summary["tca_fills_count"],
            "tca_is_sample_count": tca_summary["tca_is_sample_count"],
            "unique_orders_count": tca_summary["unique_orders_count"],
            "mean_is_bps": tca_summary["mean_is_bps"],
            "median_is_bps": tca_summary["median_is_bps"],
            "p90_is_bps": tca_summary["p90_is_bps"],
            "p95_is_bps": tca_summary["p95_is_bps"],
            "order_mean_is_bps": tca_summary["order_mean_is_bps"],
            "order_median_is_bps": tca_summary["order_median_is_bps"],
            "notional_weighted_is_bps": tca_summary["notional_weighted_is_bps"],
            "mean_execution_bps": tca_summary["mean_execution_bps"],
            "order_mean_execution_bps": tca_summary["order_mean_execution_bps"],
            "mean_delay_bps": tca_summary["mean_delay_bps"],
            "liquid_ge10_fills_count": tca_summary["liquid_ge10_fills_count"],
            "liquid_ge10_orders_count": tca_summary["liquid_ge10_orders_count"],
            "liquid_ge10_mean_is_bps": tca_summary["liquid_ge10_mean_is_bps"],
            "liquid_ge10_order_mean_is_bps": tca_summary["liquid_ge10_order_mean_is_bps"],
            "liquid_ge10_notional_weighted_is_bps": tca_summary[
                "liquid_ge10_notional_weighted_is_bps"
            ],
            "mean_total_net_cost_bps": tca_summary["mean_total_net_cost_bps"],
            "total_borrow_fee_usd": tca_summary["total_borrow_fee_usd"],
            "extended_hours_protected_ratio": tca_summary["extended_hours_protected_ratio"],
            "submitted_vs_filled_ratio": tca_summary["submitted_vs_filled_ratio"],
        }
        now_iso = datetime.now(UTC).isoformat()
        tv_half_auto = _collect_tv_half_auto_telemetry(self.manifest_dir, now_utc=ref_now)
        worker_path = self.manifest_dir / "paper_farm_execution_status.json"
        raw_worker = _read_json_safe(worker_path, allowed_root=self.manifest_dir)
        worker_tainted = _is_unsafe_paper_source_doc(worker_path, raw_worker)
        worker_verified = _is_affirmatively_verified_paper_doc(
            worker_path, raw_worker, now_utc=ref_now
        )
        worker = {} if worker_tainted else raw_worker
        heartbeat = worker.get("generated_at_utc", "")
        try:
            age = (datetime.now(UTC) - datetime.fromisoformat(heartbeat)).total_seconds()
        except (ValueError, TypeError):
            age = float("inf")
        supervising = (
            0 <= age < 90
            and worker.get("status") in {"SUPERVISING", "ORDER_ACKNOWLEDGED"}
            and worker.get("entry_fault") is False
        )
        active_trailed = (
            [] if worker_tainted else list(tv_half_auto.get("active_trailed_positions") or [])
        )
        active_by_acct: dict[str, list[str]] = {}
        for pos in active_trailed:
            acct_key = str(pos.get("account") or "").strip().upper()
            sym_val = str(pos.get("symbol") or "").strip().upper()
            if acct_key in ALL_FARM_ACCOUNTS and sym_val:
                active_by_acct.setdefault(acct_key, []).append(sym_val)
        ibkr_path = self.manifest_dir / "ibkr_du_4002_live_automation_status.json"
        raw_ibkr = _read_json_safe(ibkr_path, allowed_root=self.manifest_dir)
        ibkr_tainted = _is_unsafe_paper_source_doc(
            ibkr_path, raw_ibkr, expected_account=IBKR_PAPER_ACCOUNT
        )
        ibkr_verified = _is_affirmatively_verified_paper_doc(
            ibkr_path, raw_ibkr, now_utc=ref_now, expected_account=IBKR_PAPER_ACCOUNT
        )
        ibkr = {} if ibkr_tainted else raw_ibkr
        ibkr_tcp_ok = ibkr.get("tcp_reachable") is True
        ibkr_ready = ibkr.get("ready") is True
        ibkr_hb_raw = ibkr.get("worker_heartbeat_utc")
        try:
            ibkr_hb_age = (
                (ref_now - datetime.fromisoformat(str(ibkr_hb_raw))).total_seconds()
                if isinstance(ibkr_hb_raw, str) and ibkr_hb_raw.strip()
                else float("inf")
            )
        except (ValueError, TypeError):
            ibkr_hb_age = float("inf")
        ibkr_cid = ibkr.get("worker_client_id")
        ibkr_cid_ok = (
            isinstance(ibkr_cid, int)
            and not isinstance(ibkr_cid, bool)
            and ibkr_cid > 0
            and ibkr_cid != 97
        )
        ibkr_acct_raw = str(ibkr.get("account_id") or "").strip().upper()
        ibkr_du_ok = ibkr_acct_raw.startswith("DU") and len(ibkr_acct_raw) >= 6
        ibkr_native_cov = int(ibkr.get("native_covered_shares") or 0)
        ibkr_managed_cov = int(ibkr.get("enforceable_managed_covered_shares") or 0)
        ibkr_unprotected = int(ibkr.get("unprotected_shares_count") or 0)
        ibkr_managed_ok = ibkr_managed_cov == 0 or (
            ibkr.get("synthetic_supervisor_armed") is True
            and ibkr.get("synthetic_exit_route_verified") is True
        )
        ibkr_worker_live_healthy = (
            ibkr_tcp_ok
            and ibkr_ready
            and ibkr.get("paper_only") is True
            and ibkr.get("live_execution_enabled") is False
            and ibkr_du_ok
            and ibkr.get("native_submitter_wired") is True
            and ibkr.get("worker_active") is True
            and ibkr_cid_ok
            and 0 <= ibkr_hb_age < 90
            and ibkr.get("reconnecting") is not True
            and ibkr.get("entitlement_fault") is not True
            and ibkr_unprotected == 0
            and ibkr_managed_ok
        )
        for account, metrics in lanes.items():
            lane_syms = sorted(set(active_by_acct.get(account, ())))
            metrics["open_positions"] = lane_syms
            if supervising and lane_syms:
                metrics["open_positions_count"] = max(
                    int(metrics.get("open_positions_count") or 0), len(lane_syms)
                )
            if account in ALPACA_LANE_PROFILES:
                metrics["worker_verified"] = supervising and metrics["worker_fills"] > 0
            elif account == IBKR_PAPER_ACCOUNT:
                ibkr_fills_ok = int(metrics.get("worker_fills") or 0) > 0 or (
                    int(ibkr.get("fills") or 0) > 0 and int(ibkr.get("orders_accepted") or 0) > 0
                )
                metrics["native_covered_shares"] = ibkr_native_cov
                metrics["enforceable_managed_covered_shares"] = ibkr_managed_cov
                metrics["unprotected_shares_count"] = ibkr_unprotected
                metrics["first_broker_exercise_qualified"] = bool(
                    ibkr.get("first_broker_exercise_qualified") is True and ibkr_worker_live_healthy
                )
                metrics["worker_verified"] = bool(ibkr_worker_live_healthy and ibkr_fills_ok)
            else:
                metrics["worker_verified"] = False
        cursor_max_lag_threshold = 600.0
        deployed_blockers: list[str] = []
        if not ibkr_tcp_ok:
            deployed_blockers.append("IBKR_DU_4002:tcp_unreachable")
        elif not ibkr_ready:
            deployed_blockers.append("IBKR_DU_4002:du_handshake_unverified")
        if not supervising:
            deployed_blockers.append(f"SUPERVISOR:{worker.get('status') or 'MISSING'}")
        rec_health = worker.get("reconcile_health")
        if (
            isinstance(rec_health, Mapping)
            and str(rec_health.get("status") or "").upper() == "FAILING"
        ):
            deployed_blockers.append("SUPERVISOR:reconcile_failing")
        total_reconcile_faults = 0
        total_reconcile_parked_fills = 0
        max_cursor_lag_secs = 0.0
        for account in ALPACA_LANE_PROFILES:
            lane_m = lanes.get(account, {})
            if lane_m.get("worker_verified") is not True:
                wf = int(lane_m.get("worker_fills") or 0)
                deployed_blockers.append(f"{account}:worker_fills={wf}")
            rf = int(lane_m.get("reconcile_faults") or 0)
            total_reconcile_faults += rf
            if rf > 0:
                deployed_blockers.append(f"{account}:reconcile_faults={rf}")
            pf = int(lane_m.get("reconcile_parked_fills_count") or 0)
            total_reconcile_parked_fills += pf
            if pf > 0:
                deployed_blockers.append(f"{account}:reconcile_parked_fills={pf}")
            c_lag = lane_m.get("activity_cursor_lag_secs")
            if isinstance(c_lag, (int, float)) and not isinstance(c_lag, bool):
                max_cursor_lag_secs = max(max_cursor_lag_secs, float(c_lag))
                if float(c_lag) > cursor_max_lag_threshold:
                    deployed_blockers.append(f"{account}:activity_cursor_stalled_{int(c_lag)}s")
        combined["reconcile_faults_total"] = total_reconcile_faults
        combined["reconcile_parked_fills_total"] = total_reconcile_parked_fills
        combined["max_activity_cursor_lag_secs"] = round(max_cursor_lag_secs, 2)
        deployed = (
            not deployed_blockers
            and ibkr_tcp_ok
            and ibkr_ready
            and all(
                lanes.get(account, {}).get("worker_verified") is True
                for account in ALPACA_LANE_PROFILES
            )
        )
        venue_handles = tv_half_auto.get("venue_order_handles")
        vh_dict = venue_handles if isinstance(venue_handles, dict) else {}
        alpaca_vp = str(
            vh_dict.get("alpaca_venue_profile")
            or next(
                (
                    lanes[a]["venue_profile"]
                    for a in ALPACA_LANE_PROFILES
                    if a in lanes and lanes[a].get("venue_profile")
                ),
                "ALPACA_PAPER_1000",
            )
        )
        combined_max_rpm = int(
            vh_dict.get("combined_max_rpm")
            or sum(int(m.get("rate_budget_max_rpm") or 0) for m in lanes.values())
        )
        configured_max_rpm = int(vh_dict.get("configured_max_rpm") or combined_max_rpm)
        ibkr_lane_rpm = int(lanes.get(IBKR_PAPER_ACCOUNT, {}).get("rate_budget_max_rpm") or 0)
        alpaca_lanes_rpm = sum(
            int(lanes[a].get("rate_budget_max_rpm") or 0)
            for a in ALPACA_LANE_PROFILES
            if a in lanes
        )
        if "active_ready_rpm" in vh_dict and vh_dict.get("ibkr_gateway_ready") is ibkr_ready:
            active_ready_rpm = int(vh_dict["active_ready_rpm"])
        elif ibkr_ready:
            active_ready_rpm = configured_max_rpm
        elif vh_dict.get("configured_max_rpm") or vh_dict.get("combined_max_rpm"):
            active_ready_rpm = max(0, configured_max_rpm - ibkr_lane_rpm)
        else:
            active_ready_rpm = alpaca_lanes_rpm
        combined["alpaca_venue_profile"] = alpaca_vp
        combined["combined_max_rpm"] = combined_max_rpm
        combined["configured_max_rpm"] = configured_max_rpm
        combined["active_ready_rpm"] = active_ready_rpm
        live_rpm_doc = tv_half_auto.get("rate_budget_live_rpm")
        live_rpm_map = dict(live_rpm_doc) if isinstance(live_rpm_doc, dict) else {}
        per_acct_rpm = live_rpm_map.get("per_account")
        if isinstance(per_acct_rpm, dict):
            for acct_k, rpm_row in per_acct_rpm.items():
                if acct_k in lanes and isinstance(rpm_row, dict):
                    lanes[acct_k]["live_used_rpm_60s"] = int(rpm_row.get("used_rpm_60s") or 0)
                    lanes[acct_k]["live_rpm_utilization_pct"] = float(
                        rpm_row.get("utilization_pct") or 0.0
                    )
        combined["alpaca_used_rpm_60s"] = int(live_rpm_map.get("alpaca_used_rpm_60s") or 0)
        combined["alpaca_rpm_utilization_pct"] = float(
            live_rpm_map.get("alpaca_utilization_pct") or 0.0
        )
        combined["active_trailed_positions_count"] = len(active_trailed)
        combined["open_positions_count"] = sum(
            int(m.get("open_positions_count") or 0) for m in lanes.values()
        )
        combined["ibkr_gateway_ready"] = ibkr_ready
        combined["ibkr_account_id"] = ibkr.get("account_id") if ibkr_ready else None

        combined_fifo = compute_fifo_roundtrip_attribution(all_fill_details)
        combined["win_count"] = combined_fifo["win_count"]
        combined["loss_count"] = combined_fifo["loss_count"]
        combined["win_rate"] = combined_fifo["win_rate"]
        combined["profit_factor"] = combined_fifo["profit_factor"]
        combined["avg_win_usd"] = combined_fifo["avg_win_usd"]
        combined["avg_loss_usd"] = combined_fifo["avg_loss_usd"]
        combined["expectancy_usd"] = combined_fifo["expectancy_usd"]
        combined["rolling_mae_usd"] = abs(float(combined_fifo.get("avg_loss_usd") or 0.0))
        combined["per_symbol_roundtrip_pnl"] = combined_fifo["per_symbol_roundtrip_pnl"]

        # Audit 799: anchored accounting, broker-vs-ledger inventory parity and the fail-closed
        # completeness verdict, per lane and combined. Additive: every figure above keeps its
        # meaning (the whole ledger, pre-anchor rows included).
        resolved_pub_gen = (
            publication_generation_id.strip()
            if isinstance(publication_generation_id, str) and publication_generation_id.strip()
            else None
        )
        for acct, block in completeness_blocks.items():
            lanes[acct].update(_public_completeness_fields(block))
            if resolved_pub_gen is not None and acct in ALPACA_LANE_PROFILES:
                lanes[acct]["publication_generation_id"] = resolved_pub_gen
        combined_completeness = build_combined_realized_pnl_completeness(completeness_blocks)
        combined.update(combined_completeness)
        if combined_completeness["realized_pnl_completeness_verified"] is not True:
            LOG.warning(
                "Paper realized P&L completeness is NOT verified: %s",
                ", ".join(combined_completeness["realized_pnl_completeness_blockers"]),
            )

        all_paper_lanes_verified = (
            not worker_tainted
            and not ibkr_tainted
            and worker_verified
            and ibkr_verified
            and all(
                m.get("status_provenance_verified") is True
                and m.get("_ledger_read_verified") is True
                for m in lanes.values()
            )
        )
        for m in lanes.values():
            m.pop("_ledger_read_verified", None)
        combined["provenance_verified"] = all_paper_lanes_verified
        lane_obs_epochs = [
            float(m["status_observed_epoch_seconds"])
            for m in lanes.values()
            if isinstance(m.get("status_observed_epoch_seconds"), (int, float))
        ]
        combined["provenance_observed_epoch_seconds"] = (
            min(lane_obs_epochs)
            if all_paper_lanes_verified and len(lane_obs_epochs) == len(lanes) and lane_obs_epochs
            else None
        )
        # Publish physically isolated PAPER-only projection before any LIVE reads/enrichment.
        paper_only_projection: dict[str, Any] = {
            "schema_version": PAPER_LANES_ONLY_PERFORMANCE_SCHEMA,
            "generated_at_utc": now_iso,
            "environment": "PAPER" if all_paper_lanes_verified else "UNVERIFIED",
            "paper_only": all_paper_lanes_verified,
            "provenance_verified": all_paper_lanes_verified,
            "live_execution_enabled": False,
            "order_eligible": False,
            "per_lane": {acct: dict(lanes[acct]) for acct in lanes if acct in ALL_FARM_ACCOUNTS},
            "summary": dict(combined),
        }
        if output_path is None:
            _atomic_write_json(
                self.manifest_dir / PAPER_LANES_ONLY_PERFORMANCE_MANIFEST_FILENAME,
                paper_only_projection,
            )

        paper_broker_cov = _collect_paper_broker_coverage_metrics(
            self.manifest_dir, now_utc=ref_now
        )

        live_tier1 = _collect_live_tier1_telemetry(self.manifest_dir)
        live_1share_perf = _collect_live_1share_performance(self.manifest_dir)
        live_worker_path = (
            self.manifest_dir / "live" / "manifests" / "paper_farm_execution_status.json"
        )
        if not live_worker_path.is_file():
            live_worker_path = (
                self.manifest_dir.parent / "live" / "manifests" / "paper_farm_execution_status.json"
            )
        live_worker = _read_json_safe(live_worker_path)
        rpm_activity = extract_rpm_activity_breakdown_60s(worker, live_worker, live_rpm_map)
        multi_interval_summary = summarize_multi_interval_decision_manifest(self.manifest_dir)
        combined["live_1share_performance"] = live_1share_perf
        combined["rpm_activity_breakdown_60s"] = rpm_activity
        combined["multi_interval_mtf_sync_state"] = multi_interval_summary["mtf_sync_state"]

        persymbol_telemetry = _collect_persymbol_telemetry(
            self.manifest_dir, live_tier1, active_trailed
        )

        finos_doc = build_finos_openbb_export(
            lanes,
            combined,
            generated_at_utc=now_iso,
            tca_summary=tca_summary,
            tv_half_auto=tv_half_auto,
            live_tier1_telemetry=live_tier1,
            live_1share_performance=live_1share_perf,
            rpm_activity_breakdown_60s=rpm_activity,
            multi_interval_sota_decisions=multi_interval_summary,
        )
        resolved_now = now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)
        eff_max_age = (
            DEFAULT_GENAI_RECEIPT_MAX_AGE_SECONDS
            if genai_max_age_seconds is None
            else genai_max_age_seconds
        )
        eff_source_ids = (
            _GENAI_ALLOWED_RECEIPT_SOURCE_IDS
            if genai_expected_source_ids is None
            else genai_expected_source_ids
        )
        eff_expected_sha = resolve_expected_genai_content_sha256(genai_expected_content_sha256)
        genai_receipt = _load_genai_meter_receipt(self.manifest_dir)
        genai_validation = validate_genai_meter_receipt(
            genai_receipt,
            now_utc=resolved_now,
            consumer_max_age_seconds=eff_max_age,
            expected_source_ids=eff_source_ids,
            expected_content_sha256=eff_expected_sha,
        )
        entry_hold_surface = _build_entry_hold_surface(self.manifest_dir, worker)
        manifest: dict[str, Any] = {
            "schema_version": "tier0.paper-farm-live-performance.v1",
            "generated_at_utc": now_iso,
            **(
                {"publication_generation_id": resolved_pub_gen}
                if resolved_pub_gen is not None
                else {}
            ),
            "paper_only": True,
            "live_execution_enabled": False,
            "paper_live_deployed": deployed,
            "paper_live_deployed_blockers": deployed_blockers,
            "execution_status": worker.get("status"),
            "entry_hold": entry_hold_surface,
            "entry_hold_positions": list(entry_hold_surface["positions"]),
            "unprotected_reason": entry_hold_surface["unprotected_reason"],
            "alpaca_venue_profile": alpaca_vp,
            "combined_max_rpm": combined_max_rpm,
            "configured_max_rpm": configured_max_rpm,
            "active_ready_rpm": active_ready_rpm,
            "rate_budget_live_rpm": live_rpm_map,
            "rpm_activity_breakdown_60s": rpm_activity,
            "active_trailed_positions": active_trailed,
            "summary": combined,
            "tca_summary": tca_summary,
            "per_symbol_roundtrip_pnl": combined_fifo["per_symbol_roundtrip_pnl"],
            "live_1share_performance": live_1share_perf,
            "multi_interval_sota_decisions": multi_interval_summary,
            "tv_half_auto": tv_half_auto,
            "paper_broker_coverage": paper_broker_cov,
            "live_tier1_telemetry": live_tier1,
            "persymbol_telemetry": persymbol_telemetry,
            "genai_telemetry": genai_receipt
            if genai_receipt is not None
            else {
                "schema_version": GENAI_METER_RECEIPT_SCHEMA,
                "receipt_status": "unavailable",
                "source_present": False,
            },
            "genai_telemetry_status": genai_validation["status"],
            "per_lane": lanes,
            "finos_openbb": finos_doc,
        }
        perf_target = output_path or (
            self.manifest_dir / "paper_farm_live_performance_manifest.json"
        )
        finos_target = finos_output_path or (
            self.manifest_dir / "finos_paper_farm_performance.json"
        )
        _write_performance_manifest_with_digest(perf_target, manifest)
        _atomic_write_json(finos_target, finos_doc)
        if output_path is None:
            _, live_perf_doc = write_live_lane_performance_manifest(
                self.manifest_dir,
                paper_perf=manifest,
                now_utc=resolved_now,
            )
            manifest["live_lane_performance"] = live_perf_doc
            manifest["unified_performance_scoreboard"] = live_perf_doc.get(
                "unified_performance_scoreboard", {}
            )
            _write_performance_manifest_with_digest(perf_target, manifest)
            from tier0_sota.live.workflow_manifest import (
                WORKFLOW_MANIFEST_FILENAME,
                WorkflowManifestV1,
                write_1000rpm_lossless_workflow_manifest,
            )

            inferred_root = (
                self.manifest_dir.parent
                if self.manifest_dir.name == "manifests"
                else self.manifest_dir
            )
            wf_path, wf_doc = write_1000rpm_lossless_workflow_manifest(
                data_root=inferred_root,
                manifest_dir=self.manifest_dir,
                output_path=self.manifest_dir / WORKFLOW_MANIFEST_FILENAME,
            )
            enrich_workflow_compounding_status(
                wf_doc,
                manifest_dir=self.manifest_dir,
                perf_manifest=manifest,
            )
            WorkflowManifestV1.model_validate(wf_doc)
            _atomic_write_json(wf_path, wf_doc)
        else:
            live_perf_doc = build_live_lane_performance_manifest(
                self.manifest_dir, paper_perf=manifest, now_utc=resolved_now
            )
            manifest["live_lane_performance"] = live_perf_doc
            manifest["unified_performance_scoreboard"] = live_perf_doc.get(
                "unified_performance_scoreboard", {}
            )
            _write_performance_manifest_with_digest(perf_target, manifest)
        if prom_output_path is not None or otlp_endpoint is not None or meter_provider is not None:
            eff_dedup_state_path = (
                genai_dedup_state_path
                if genai_dedup_state_path is not None
                else (
                    self.manifest_dir / GENAI_OTEL_DEDUP_STATE_FILENAME
                    if meter_provider is None and otlp_endpoint is not None
                    else None
                )
            )
            record_paper_farm_telemetry(
                manifest,
                prom_output_path=prom_output_path,
                otlp_endpoint=otlp_endpoint,
                meter_provider=meter_provider,
                now_utc=resolved_now,
                genai_max_age_seconds=eff_max_age,
                genai_expected_source_ids=eff_source_ids,
                genai_expected_content_sha256=eff_expected_sha,
                genai_dedup_state_path=eff_dedup_state_path,
            )
        return manifest


def enrich_workflow_compounding_status(
    workflow_doc: dict[str, Any],
    *,
    manifest_dir: Path,
    perf_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach Wave 10 RPM breakdown, FIFO PnL & MTF summary under ``compounding_status``."""
    comp = workflow_doc.get("compounding_status")
    comp_map = dict(comp) if isinstance(comp, Mapping) else {}
    perf = perf_manifest or _read_json_safe(
        manifest_dir / "paper_farm_live_performance_manifest.json"
    )
    paper_exec = _read_json_safe(manifest_dir / "paper_farm_execution_status.json")
    live_exec_path = manifest_dir / "live" / "manifests" / "paper_farm_execution_status.json"
    if not live_exec_path.is_file():
        live_exec_path = (
            manifest_dir.parent / "live" / "manifests" / "paper_farm_execution_status.json"
        )
    live_exec = _read_json_safe(live_exec_path)
    rpm_map = perf.get("rate_budget_live_rpm") if isinstance(perf, Mapping) else None
    rpm_activity = (
        dict(perf["rpm_activity_breakdown_60s"])
        if isinstance(perf, Mapping) and isinstance(perf.get("rpm_activity_breakdown_60s"), Mapping)
        else extract_rpm_activity_breakdown_60s(
            paper_exec,
            live_exec,
            rpm_map if isinstance(rpm_map, Mapping) else None,
        )
    )
    mtf_summary = (
        dict(perf["multi_interval_sota_decisions"])
        if isinstance(perf, Mapping)
        and isinstance(perf.get("multi_interval_sota_decisions"), Mapping)
        else summarize_multi_interval_decision_manifest(manifest_dir)
    )
    summary_map = perf.get("summary") if isinstance(perf, Mapping) else None
    fifo_summary: dict[str, Any] = {}
    if isinstance(summary_map, Mapping):
        for k in (
            "roundtrips",
            "realized_pnl_usd",
            "win_count",
            "loss_count",
            "win_rate",
            "profit_factor",
            "avg_win_usd",
            "avg_loss_usd",
            "expectancy_usd",
        ):
            if k in summary_map:
                fifo_summary[k] = summary_map[k]
    comp_map["rpm_activity_breakdown_60s"] = rpm_activity
    comp_map["multi_interval_sota_decisions"] = mtf_summary
    if fifo_summary:
        comp_map["fifo_roundtrip_attribution"] = fifo_summary
    if isinstance(perf, Mapping) and isinstance(
        perf.get("unified_performance_scoreboard"), Mapping
    ):
        comp_map["unified_performance_scoreboard"] = dict(perf["unified_performance_scoreboard"])
    else:
        live_perf_file = _read_json_safe(manifest_dir / LIVE_LANE_PERFORMANCE_MANIFEST_FILENAME)
        if isinstance(live_perf_file.get("unified_performance_scoreboard"), Mapping):
            comp_map["unified_performance_scoreboard"] = dict(
                live_perf_file["unified_performance_scoreboard"]
            )
    workflow_doc["compounding_status"] = comp_map
    return workflow_doc


def build_finos_openbb_export(
    per_lane: dict[str, dict[str, Any]],
    summary: dict[str, Any],
    *,
    generated_at_utc: str | None = None,
    tca_summary: dict[str, Any] | None = None,
    tv_half_auto: dict[str, Any] | None = None,
    live_tier1_telemetry: dict[str, Any] | None = None,
    live_1share_performance: dict[str, Any] | None = None,
    rpm_activity_breakdown_60s: dict[str, Any] | None = None,
    multi_interval_sota_decisions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build declarative FINOS/OpenBB tabular JSON export (ADR-0021, zero figure specs)."""
    accts = list(per_lane.keys())
    return {
        "schema_version": "tier0.finos-openbb-paper-farm.v1",
        "generated_at_utc": generated_at_utc or datetime.now(UTC).isoformat(),
        "plugin": "@finos-workspace/ag-grid@2.3.0",
        "paper_only": True,
        "live_execution_enabled": False,
        "openbb_rows": [per_lane[a] for a in accts],
        "tv_openbb_rows": list((tv_half_auto or {}).get("tv_openbb_rows") or []),
        "active_positions": list((tv_half_auto or {}).get("active_trailed_positions") or []),
        "venue_order_handles": dict((tv_half_auto or {}).get("venue_order_handles") or {}),
        "summary": summary,
        "tca_summary": tca_summary or {},
        "live_1share_performance": dict(live_1share_performance or {}),
        "rpm_activity_breakdown_60s": dict(rpm_activity_breakdown_60s or {}),
        "multi_interval_sota_decisions": dict(multi_interval_sota_decisions or {}),
        "tv_half_auto": tv_half_auto or {},
        "live_tier1_telemetry": dict(live_tier1_telemetry or {}),
    }


def _resolve_fresh_momentum_at_export(
    tv_doc: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    now_utc: datetime | None = None,
) -> tuple[list[tuple[str, float, dict[str, Any]]], bool, float, float, float]:
    """Re-verify fresh momentum movers and recompute pre-truncation counts at export time.

    Returns (display_entries, is_stale, ignition_count, climax_count, max_observed_epoch_s).
    Never inherits manifest generated_at_utc/now() when genuine observation timestamps are absent,
    and never allows non-empty momentum_movers to override momentum_stale=True.
    """
    ref_ts = (
        now_utc.astimezone(UTC).timestamp()
        if now_utc is not None
        else datetime.now(UTC).timestamp()
    )
    nan = float("nan")
    if tv_doc.get("momentum_stale") is True:
        return [], True, nan, nan, nan
    raw_pool = tv_doc.get("momentum_all_fresh_movers") or tv_doc.get("momentum_movers") or ()
    candidates: dict[str, tuple[float, int, dict[str, Any]]] = {}
    for idx, mover in enumerate(raw_pool):
        if not isinstance(mover, dict) or not mover.get("symbol"):
            continue
        if "price_observed_at_utc" in mover or "observed_at_utc" in mover:
            obs_raw = mover.get("price_observed_at_utc") or mover.get("observed_at_utc")
            if obs_raw is None:
                continue
        elif (
            "bar_close_utc" in mover
            or "as_of_utc" in mover
            or "generated_at_utc" in mover
            or "ts" in mover
        ):
            continue
        else:
            obs_raw = tv_doc.get("momentum_observed_at_utc")
            if obs_raw is None:
                continue
        obs_ts = _parse_receipt_iso_utc(obs_raw)
        if obs_ts is None or not (-60.0 <= (ref_ts - obs_ts) <= 120.0):
            continue
        sym_l = str(mover["symbol"]).strip().upper()
        if not sym_l:
            continue
        prev = candidates.get(sym_l)
        if prev is None or (obs_ts, -idx) > (prev[0], prev[1]):
            candidates[sym_l] = (obs_ts, -idx, mover)

    if candidates:

        def _mom_sort_key(
            it: tuple[str, float, int, dict[str, Any]],
        ) -> tuple[float, float, int]:
            raw_s = it[3].get("score")
            s_val = (
                float(raw_s)
                if isinstance(raw_s, (int, float))
                and not isinstance(raw_s, bool)
                and math.isfinite(float(raw_s))
                else 0.0
            )
            return (-s_val, -it[1], -it[2])

        ordered = sorted(
            ((sym_l, obs_ts, idx_neg, m) for sym_l, (obs_ts, idx_neg, m) in candidates.items()),
            key=_mom_sort_key,
        )
        display_entries = [(it[0], it[1], it[3]) for it in ordered[:15]]
        ign_cnt = float(
            sum(
                1
                for _, _, m in candidates.values()
                if str(m.get("calibrated_category") or "").strip().upper() in _IGNITION_CATEGORIES
            )
        )
        clim_cnt = float(
            sum(
                1
                for _, _, m in candidates.values()
                if str(m.get("calibrated_category") or "").strip().upper()
                == "PARABOLIC_CLIMAX_SHORT_REVERSAL"
                or m.get("peak_confirmed") is True
            )
        )
        obs_epoch_max = max(obs_ts for obs_ts, _, _ in candidates.values())
        return display_entries, False, ign_cnt, clim_cnt, float(obs_epoch_max)

    if raw_pool:
        return [], True, nan, nan, nan

    doc_obs_ts = (
        _parse_receipt_iso_utc(tv_doc.get("momentum_observed_at_utc"))
        if tv_doc.get("momentum_observed_at_utc") is not None
        else None
    )
    if doc_obs_ts is None or not (-60.0 <= (ref_ts - doc_obs_ts) <= 120.0):
        return [], True, nan, nan, nan
    return (
        [],
        False,
        float(tv_doc.get("momentum_ignition_count") or 0),
        float(tv_doc.get("momentum_climax_reversal_count") or 0),
        float(doc_obs_ts),
    )


def _prom_opt_float(val: Any) -> float:
    parsed = _parse_optional_finite_float(val)
    return parsed if parsed is not None else float("nan")


def export_prometheus_metrics(
    manifest: dict[str, Any],
    *,
    registry: CollectorRegistry | None = None,
    output_path: Path | None = None,
    now_utc: datetime | None = None,
) -> tuple[CollectorRegistry, str]:
    """Build official prometheus_client text exposition without starting any HTTP server."""
    reg = registry if registry is not None else CollectorRegistry()
    labels = ("account", "lane_id")

    g_eq = Gauge(
        "tier0_paper_farm_equity_usd", "Per-lane paper equity in USD", labels, registry=reg
    )
    g_lane_prov_ver = Gauge(
        "tier0_paper_farm_lane_provenance_verified",
        "Per-lane paper provenance verification state (1=verified, 0=unverified)",
        labels,
        registry=reg,
    )
    g_lane_prov_obs = Gauge(
        "tier0_paper_farm_lane_observed_epoch_seconds",
        "Per-lane status observation epoch seconds (NaN when unverified)",
        labels,
        registry=reg,
    )
    g_dd = Gauge(
        "tier0_paper_farm_drawdown_pct", "Per-lane daily drawdown fraction", labels, registry=reg
    )
    g_breaker = Gauge(
        "tier0_drawdown_breaker_latched",
        "Per-lane -1.50% session-latched daily drawdown breaker status (1=tripped, 0=clear)",
        labels,
        registry=reg,
    )
    g_paper_breaker_record_only = Gauge(
        "paper_breaker_record_only",
        "Per-lane PAPER daily drawdown stop record-only mode (1=record-only, 0=enforcing)",
        labels,
        registry=reg,
    )
    c_paper_breaker_override = Counter(
        "paper_entries_under_breaker_record_only_total",
        "Per-lane PAPER entries admitted while daily drawdown breaker was latched (record-only)",
        labels,
        registry=reg,
    )
    g_is_mean = Gauge(
        "tier0_paper_farm_tca_mean_is_bps",
        "Per-lane mean implementation shortfall in bps",
        labels,
        registry=reg,
    )
    g_is_p95 = Gauge(
        "tier0_paper_farm_tca_p95_is_bps",
        "Per-lane p95 implementation shortfall in bps",
        labels,
        registry=reg,
    )
    g_borrow = Gauge(
        "tier0_paper_farm_tca_borrow_fee_usd",
        "Per-lane cumulative short borrow fee in USD",
        labels,
        registry=reg,
    )
    g_ext = Gauge(
        "tier0_paper_farm_extended_hours_protected_ratio",
        "Per-lane ratio of extended-hours orders with supervised collared stops",
        labels,
        registry=reg,
    )
    g_fill_ratio = Gauge(
        "tier0_paper_farm_submitted_vs_filled_ratio",
        "Per-lane ratio of confirmed fills to submitted orders",
        labels,
        registry=reg,
    )
    c_sub = Counter(
        "tier0_paper_farm_orders_submitted_total",
        "Per-lane submitted paper orders",
        labels,
        registry=reg,
    )
    c_fills = Counter(
        "tier0_paper_farm_fills_confirmed_total",
        "Per-lane broker-confirmed paper fills",
        labels,
        registry=reg,
    )
    g_rec_faults = Gauge(
        "tier0_paper_farm_reconcile_faults",
        "Per-lane fill/markout reconciliation fault count",
        labels,
        registry=reg,
    )
    g_parked_fills = Gauge(
        "tier0_paper_farm_reconcile_parked_fills",
        "Per-lane unresolved parked fills count in paper_parked_fills",
        labels,
        registry=reg,
    )
    g_cursor_lag = Gauge(
        "tier0_paper_farm_activity_cursor_lag_seconds",
        "Per-lane paper_activity_cursor age in seconds",
        labels,
        registry=reg,
    )
    g_adj_unowned = Gauge(
        "tier0_paper_farm_adjudicated_unowned_fills",
        "Per-lane parked fills adjudicated as unowned (no TCA row written)",
        labels,
        registry=reg,
    )
    g_non_tca_resolved = Gauge(
        "tier0_paper_farm_non_tca_resolved_parked_fills",
        "Per-lane resolved parked fills without a TCA row (unowned, replaces/order 404)",
        labels,
        registry=reg,
    )
    g_markout_deferrals = Gauge(
        "tier0_paper_farm_markout_refresh_deferrals",
        "Per-lane transient markout refresh deferrals (429/5xx/timeout)",
        labels,
        registry=reg,
    )

    per_lane = manifest.get("per_lane", {})
    for acct, row in per_lane.items():
        lane_id = str(row.get("lane_id", acct))
        lane_prov_ok = row.get("status_provenance_verified")
        g_lane_prov_ver.labels(acct, lane_id).set(1.0 if lane_prov_ok is True else 0.0)
        lane_obs_ep = _prom_opt_float(row.get("status_observed_epoch_seconds"))
        g_lane_prov_obs.labels(acct, lane_id).set(
            lane_obs_ep if lane_prov_ok is True else float("nan")
        )
        if lane_prov_ok is False:
            g_eq.labels(acct, lane_id).set(float("nan"))
        elif row.get("equity") is not None:
            g_eq.labels(acct, lane_id).set(float(row["equity"]))
        g_dd.labels(acct, lane_id).set(float(row.get("drawdown_pct") or 0.0))
        g_breaker.labels(acct, lane_id).set(1.0 if row.get("breaker_latched") else 0.0)
        g_paper_breaker_record_only.labels(acct, lane_id).set(
            1.0 if row.get("paper_breaker_record_only", True) else 0.0
        )
        ovr_n = int(row.get("paper_entries_under_breaker_record_only_total") or 0)
        ovr_child = c_paper_breaker_override.labels(acct, lane_id)
        if ovr_n > 0:
            ovr_child.inc(ovr_n)
        g_is_mean.labels(acct, lane_id).set(_prom_opt_float(row.get("mean_is_bps")))
        g_is_p95.labels(acct, lane_id).set(_prom_opt_float(row.get("p95_is_bps")))
        g_borrow.labels(acct, lane_id).set(float(row.get("total_borrow_fee_usd") or 0.0))
        g_ext.labels(acct, lane_id).set(float(row.get("extended_hours_protected_ratio", 1.0)))
        g_fill_ratio.labels(acct, lane_id).set(float(row.get("submitted_vs_filled_ratio") or 0.0))
        g_rec_faults.labels(acct, lane_id).set(float(row.get("reconcile_faults") or 0.0))
        g_parked_fills.labels(acct, lane_id).set(
            float(row.get("reconcile_parked_fills_count") or 0.0)
        )
        lane_cursor_lag = _parse_optional_finite_float(row.get("activity_cursor_lag_secs"))
        if lane_cursor_lag is not None:
            g_cursor_lag.labels(acct, lane_id).set(lane_cursor_lag)
        g_adj_unowned.labels(acct, lane_id).set(
            float(row.get("adjudicated_unowned_fills_count") or 0.0)
        )
        g_non_tca_resolved.labels(acct, lane_id).set(
            float(row.get("non_tca_resolved_parked_fills_count") or 0.0)
        )
        g_markout_deferrals.labels(acct, lane_id).set(
            float(row.get("markout_refresh_deferrals") or 0.0)
        )
        sub_n = int(row.get("orders_submitted") or 0)
        fill_n = int(row.get("fills") or 0)
        if sub_n > 0:
            c_sub.labels(acct, lane_id).inc(sub_n)
        if fill_n > 0:
            c_fills.labels(acct, lane_id).inc(fill_n)

    summary = manifest.get("summary", {})
    reconcile_faults_total = summary.get("reconcile_faults_total")
    if reconcile_faults_total is None:
        reconcile_faults_total = sum(
            float(r.get("reconcile_faults") or 0.0)
            for r in per_lane.values()
            if isinstance(r, Mapping)
        )
    reconcile_parked_fills_total = summary.get("reconcile_parked_fills_total")
    if reconcile_parked_fills_total is None:
        reconcile_parked_fills_total = sum(
            float(r.get("reconcile_parked_fills_count") or 0.0)
            for r in per_lane.values()
            if isinstance(r, Mapping)
        )
    max_cursor_lag = _parse_optional_finite_float(summary.get("max_activity_cursor_lag_secs"))
    if max_cursor_lag is None:
        lane_lags = [
            lag
            for r in per_lane.values()
            if isinstance(r, Mapping)
            and (lag := _parse_optional_finite_float(r.get("activity_cursor_lag_secs"))) is not None
        ]
        max_cursor_lag = max(lane_lags) if lane_lags else None
    comb_prov_ok = summary.get("provenance_verified")
    Gauge(
        "tier0_paper_farm_provenance_verified",
        "Combined Paper Farm provenance verification state (1=verified, 0=unverified)",
        registry=reg,
    ).set(1.0 if comb_prov_ok is True else 0.0)
    Gauge(
        "tier0_paper_farm_provenance_observed_epoch_seconds",
        "Combined Paper Farm underlying status observation epoch seconds (NaN when unverified)",
        registry=reg,
    ).set(
        _prom_opt_float(summary.get("provenance_observed_epoch_seconds"))
        if comb_prov_ok is True
        else float("nan")
    )
    Gauge(
        "tier0_paper_farm_combined_equity_usd",
        "Combined Paper Farm equity in USD (NaN when provenance_verified=False)",
        registry=reg,
    ).set(
        float("nan") if comb_prov_ok is False else float(summary.get("combined_equity_usd") or 0.0)
    )
    Gauge(
        "tier0_paper_farm_reconcile_faults_total",
        "Combined Paper Farm fill/markout reconciliation fault count",
        registry=reg,
    ).set(float(reconcile_faults_total or 0.0))
    Gauge(
        "tier0_paper_farm_reconcile_parked_fills_total",
        "Combined Paper Farm unresolved parked fills count",
        registry=reg,
    ).set(float(reconcile_parked_fills_total or 0.0))
    for total_key, lane_key, prom_name, prom_help in _NON_TCA_TOTAL_METRICS:
        total_v = summary.get(total_key)
        if total_v is None:
            total_v = sum(
                float(r.get(lane_key) or 0.0) for r in per_lane.values() if isinstance(r, Mapping)
            )
        Gauge(prom_name, prom_help, registry=reg).set(float(total_v or 0.0))
    if max_cursor_lag is not None:
        Gauge(
            "tier0_paper_farm_activity_cursor_max_lag_seconds",
            "Maximum paper_activity_cursor lag across Paper Farm lanes in seconds",
            registry=reg,
        ).set(max_cursor_lag)
    Gauge(
        "tier0_paper_farm_live_deployed",
        "Anti-false-green Paper Farm live deployed indicator (1=healthy/unblocked, 0=blocked)",
        registry=reg,
    ).set(1.0 if manifest.get("paper_live_deployed") is True else 0.0)
    Gauge(
        "tier0_paper_farm_rolling_profit_factor",
        "Combined Paper Farm rolling FIFO profit factor",
        registry=reg,
    ).set(float(summary.get("profit_factor") or 0.0))
    Gauge(
        "tier0_paper_farm_rolling_win_rate",
        "Combined Paper Farm rolling FIFO win rate",
        registry=reg,
    ).set(float(summary.get("win_rate") or 0.0))
    Gauge(
        "tier0_paper_farm_rolling_mae_usd",
        "Combined Paper Farm rolling mean adverse loss / MAE in USD",
        registry=reg,
    ).set(float(summary.get("rolling_mae_usd") or abs(float(summary.get("avg_loss_usd") or 0.0))))
    Gauge(
        "tier0_paper_farm_combined_tca_liquid_ge10_fills_count",
        "Combined Paper Farm liquid >=$10 TCA fill count",
        registry=reg,
    ).set(float(summary.get("liquid_ge10_fills_count") or 0.0))
    Gauge(
        "tier0_paper_farm_combined_tca_liquid_ge10_orders_count",
        "Combined Paper Farm liquid >=$10 TCA unique order count",
        registry=reg,
    ).set(float(summary.get("liquid_ge10_orders_count") or 0.0))
    Gauge(
        "tier0_paper_farm_combined_tca_mean_is_bps",
        "Combined Paper Farm mean implementation shortfall in bps",
        registry=reg,
    ).set(_prom_opt_float(summary.get("mean_is_bps")))
    Gauge(
        "tier0_paper_farm_combined_tca_order_mean_is_bps",
        "Combined Paper Farm order-level qty-weighted mean implementation shortfall in bps",
        registry=reg,
    ).set(_prom_opt_float(summary.get("order_mean_is_bps")))
    Gauge(
        "tier0_paper_farm_combined_tca_notional_weighted_is_bps",
        "Combined Paper Farm notional-weighted implementation shortfall in bps",
        registry=reg,
    ).set(_prom_opt_float(summary.get("notional_weighted_is_bps")))
    Gauge(
        "tier0_paper_farm_combined_tca_liquid_ge10_order_mean_is_bps",
        "Combined Paper Farm liquid >=$10 order-level mean implementation shortfall in bps",
        registry=reg,
    ).set(_prom_opt_float(summary.get("liquid_ge10_order_mean_is_bps")))
    Gauge(
        "tier0_paper_farm_combined_tca_liquid_ge10_notional_weighted_is_bps",
        "Combined Paper Farm liquid >=$10 notional-weighted implementation shortfall in bps",
        registry=reg,
    ).set(_prom_opt_float(summary.get("liquid_ge10_notional_weighted_is_bps")))
    Gauge(
        "tier0_paper_farm_combined_tca_p95_is_bps",
        "Combined Paper Farm p95 implementation shortfall in bps",
        registry=reg,
    ).set(_prom_opt_float(summary.get("p95_is_bps")))
    Gauge(
        "tier0_paper_farm_combined_tca_borrow_fee_usd",
        "Combined Paper Farm total borrow fee in USD",
        registry=reg,
    ).set(float(summary.get("total_borrow_fee_usd") or 0.0))
    Gauge(
        "tier0_paper_farm_combined_extended_hours_protected_ratio",
        "Combined Paper Farm historical extended-hours protected order ratio (order history)",
        registry=reg,
    ).set(float(summary.get("extended_hours_protected_ratio", 1.0)))
    broker_cov_ratio, broker_cov_unprot, broker_cov_obs = _resolve_paper_broker_coverage_values(
        manifest.get("paper_broker_coverage")
    )
    Gauge(
        "tier0_paper_farm_broker_coverage_verified",
        "Paper Farm broker coverage proof verification state (1=verified, 0=unverified)",
        registry=reg,
    ).set(1.0 if math.isfinite(broker_cov_ratio) else 0.0)
    Gauge(
        "tier0_paper_farm_broker_protected_shares_ratio",
        "Paper Farm current broker position protection ratio (NaN when coverage proof absent)",
        registry=reg,
    ).set(broker_cov_ratio)
    Gauge(
        "tier0_paper_farm_broker_unprotected_shares_count",
        "Paper Farm current broker unprotected shares count (NaN when coverage proof absent)",
        registry=reg,
    ).set(broker_cov_unprot)
    Gauge(
        "tier0_paper_farm_broker_coverage_observed_epoch_seconds",
        "Unix epoch timestamp of the reconciled broker coverage observation (NaN when unverified)",
        registry=reg,
    ).set(broker_cov_obs)
    Gauge(
        "tier0_paper_farm_combined_submitted_vs_filled_ratio",
        "Combined Paper Farm confirmed fills vs submitted orders ratio",
        registry=reg,
    ).set(float(summary.get("submitted_vs_filled_ratio") or 0.0))

    tv_doc = manifest.get("tv_half_auto", {})
    Gauge(
        "tier0_tv_half_auto_tickets_count",
        "TradingView Half-Auto extreme-mover tickets generated (qty=1, semi_auto_confirmed=false)",
        registry=reg,
    ).set(float(tv_doc.get("tickets_count") or 0))
    Gauge(
        "tier0_tv_half_auto_ready_tickets_count",
        "TradingView Half-Auto READY_HALF_AUTO actionable tickets count",
        registry=reg,
    ).set(float(tv_doc.get("ready_tickets_count") or 0))
    Gauge(
        "tier0_tv_half_auto_standby_presets_count",
        "TradingView Half-Auto MONITOR_ONLY standby ranked presets count",
        registry=reg,
    ).set(float(tv_doc.get("standby_presets_count") or 0))
    Gauge(
        "tier0_tv_half_auto_staged_presets_count",
        "TradingView Half-Auto staged semi-auto presets total",
        registry=reg,
    ).set(float(tv_doc.get("staged_presets_total") or 0))
    Gauge(
        "tier0_tv_half_auto_schema_validated_count",
        "TradingView Half-Auto schema-validated alert tickets count",
        registry=reg,
    ).set(float(tv_doc.get("schema_validated_count") or 0))
    Gauge(
        "tier0_tv_half_auto_duckdb_audit_rows",
        "TradingView Half-Auto DuckDB persisted audit preset count",
        registry=reg,
    ).set(float(tv_doc.get("duckdb_audit_rows") or 0))
    Gauge(
        "tier0_tv_half_auto_unusual_vol_count",
        "TradingView Half-Auto unusual volume buildup symbols count",
        registry=reg,
    ).set(float(tv_doc.get("unusual_vol_count") or 0))
    Gauge(
        "tier0_tv_half_auto_darkpool_hits_count",
        "TradingView Half-Auto FINRA TRF darkpool hits (>=35% TRF ratio)",
        registry=reg,
    ).set(float(tv_doc.get("darkpool_hits_count") or 0))
    Gauge(
        "tier0_tv_half_auto_darkpool_trf_covered_count",
        "Symbols with non-null FINRA TRF darkpool telemetry coverage",
        registry=reg,
    ).set(float(tv_doc.get("darkpool_trf_covered_count") or 0))
    Gauge(
        "tier0_scanner_ranked_count",
        "Whole-market live extreme-mover scanner ranked entries count",
        registry=reg,
    ).set(float(tv_doc.get("scanner_ranked_count") or 0))
    Gauge(
        "tier0_scanner_extreme_eligible_count",
        "Whole-market scanner entries passing strict extreme_mover_eligible gate",
        registry=reg,
    ).set(float(tv_doc.get("scanner_extreme_eligible_count") or 0))
    Gauge(
        "tier0_scanner_macro_regime",
        "Causal SPY/QQQ/SOXX/RSP market regime (-1 crash, 0 neutral, +1 bull)",
        registry=reg,
    ).set(float(tv_doc.get("macro_regime") or 0))
    Gauge(
        "tier0_tv_engine_coordination_evaluated_count",
        "Staged TradingView presets evaluated against Paper Farm & Nautilus SANDBOX parity",
        registry=reg,
    ).set(float(tv_doc.get("coordination_evaluated_count") or 0))
    Gauge(
        "tier0_tv_engine_coordination_ready_count",
        "Staged TradingView presets ready for manual operator confirmation (semi_auto=false)",
        registry=reg,
    ).set(float(tv_doc.get("coordination_ready_count") or 0))

    def _resolve_exec_active_at_export() -> tuple[bool, float]:
        nan_v = float("nan")
        if tv_doc.get("execution_status_verified") is not True:
            return False, nan_v
        ep = _parse_optional_finite_float(tv_doc.get("execution_observed_epoch_seconds"))
        if ep is None:
            return False, nan_v
        now_s = (now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)).timestamp()
        if not (-60.0 <= (now_s - ep) <= 120.0):
            return False, nan_v
        return True, ep

    exec_export_ok, exec_export_ep = _resolve_exec_active_at_export()
    Gauge(
        "tier0_execution_status_observed_epoch_seconds",
        "Latest verified execution status observation epoch seconds (NaN when stale/dead)",
        registry=reg,
    ).set(exec_export_ep)
    Gauge(
        "tier0_paper_farm_active_trailed_positions",
        "Active trailed positions managed across Paper Farm guards",
        registry=reg,
    ).set(
        float(tv_doc.get("active_trailed_positions_count"))
        if exec_export_ok and tv_doc.get("active_trailed_positions_count") is not None
        else float("nan")
    )
    Gauge(
        "tier0_paper_farm_adopted_external_positions_count",
        "External manual/TV half-auto positions auto-adopted into hosted lossless trailing",
        registry=reg,
    ).set(
        float(tv_doc.get("adopted_external_positions_count"))
        if exec_export_ok and tv_doc.get("adopted_external_positions_count") is not None
        else float("nan")
    )
    Gauge(
        "tier0_paper_farm_synthetic_offhours_trailed_count",
        "Active positions supervised via synthetic collared extended/overnight lossless trailing",
        registry=reg,
    ).set(
        float(tv_doc.get("synthetic_offhours_trailed_count"))
        if exec_export_ok and tv_doc.get("synthetic_offhours_trailed_count") is not None
        else float("nan")
    )
    Gauge(
        "tier0_paper_farm_peak_reverse_armed_count",
        "Active trailed positions armed for peak-hit climax flatten-first auto-reverse",
        registry=reg,
    ).set(
        float(tv_doc.get("peak_reverse_armed_count"))
        if exec_export_ok and tv_doc.get("peak_reverse_armed_count") is not None
        else float("nan")
    )
    Gauge(
        "tier0_paper_farm_rapid_reentry_ready_count",
        "Active trailed guards ready for 1000rpm rapid re-entry (exit reserve protected)",
        registry=reg,
    ).set(
        float(tv_doc.get("rapid_reentry_ready_count"))
        if exec_export_ok and tv_doc.get("rapid_reentry_ready_count") is not None
        else float("nan")
    )

    v_handles = tv_doc.get("venue_order_handles")
    venues_map: dict[str, dict[str, Any]] = (
        {str(k): v for k, v in v_handles["venues"].items() if isinstance(v, dict)}
        if isinstance(v_handles, dict) and isinstance(v_handles.get("venues"), dict)
        else {}
    )
    if not venues_map:
        active_sess = str(tv_doc.get("active_session") or "RTH")
        for vp in ("IBKR_PAPER_4002", "ALPACA_PAPER_200", "ALPACA_PAPER_1000"):
            venues_map[vp] = eng.build_venue_order_handle_spec(vp, session=active_sess)
    g_vh_max = Gauge(
        "tier0_venue_order_handle_max_rpm",
        "Configured venue order-handle maximum requests per minute",
        ("venue_profile",),
        registry=reg,
    )
    g_vh_res = Gauge(
        "tier0_venue_order_handle_exit_reserve_rpm",
        "Configured venue order-handle >=10% protective exit reserve RPM",
        ("venue_profile",),
        registry=reg,
    )
    for vp, spec in venues_map.items():
        g_vh_max.labels(vp).set(float(spec.get("max_rpm") or 0))
        g_vh_res.labels(vp).set(float(spec.get("exit_reserve_rpm") or 0))

    live_rpm_src = manifest.get("rate_budget_live_rpm") or tv_doc.get("rate_budget_live_rpm") or {}
    raw_per_acct = live_rpm_src.get("per_account") if isinstance(live_rpm_src, dict) else None
    live_rpm_per_acct: dict[str, Any] = raw_per_acct if isinstance(raw_per_acct, dict) else {}
    g_live_used_rpm = Gauge(
        "tier0_paper_farm_live_used_rpm_60s",
        "Real-time sliding-60s broker order/modify requests per minute by paper account",
        ("account",),
        registry=reg,
    )
    g_live_util_pct = Gauge(
        "tier0_paper_farm_live_rpm_utilization_pct",
        "Real-time sliding-60s RPM utilization percentage against configured max_rpm by account",
        ("account",),
        registry=reg,
    )
    rpm_accounts = list(
        dict.fromkeys([*live_rpm_per_acct.keys(), *manifest.get("per_lane", {}).keys()])
    )
    for acct_k in rpm_accounts:
        acct_lbl = str(acct_k).strip().upper()
        if not acct_lbl:
            continue
        rpm_entry = live_rpm_per_acct.get(acct_k)
        lane_entry = manifest.get("per_lane", {}).get(acct_k)
        if isinstance(rpm_entry, dict):
            used_v = float(rpm_entry.get("used_rpm_60s") or 0.0)
            util_v = float(rpm_entry.get("utilization_pct") or 0.0)
        elif isinstance(lane_entry, dict):
            used_v = float(lane_entry.get("live_used_rpm_60s") or 0.0)
            util_v = float(lane_entry.get("live_rpm_utilization_pct") or 0.0)
        else:
            used_v, util_v = 0.0, 0.0
        g_live_used_rpm.labels(acct_lbl).set(used_v)
        g_live_util_pct.labels(acct_lbl).set(util_v)

    g_mom_score = Gauge(
        "tier0_momentum_top_score",
        "Top ranked extreme-mover momentum score by symbol, category, and session",
        ("symbol", "calibrated_category", "session"),
        registry=reg,
    )
    g_mom_batch_epoch = Gauge(
        "tier0_momentum_batch_epoch_seconds",
        "Unix epoch timestamp of the scanner batch that emitted this momentum score",
        ("symbol", "calibrated_category", "session"),
        registry=reg,
    )
    g_mom_rvol = Gauge(
        "tier0_momentum_rvol",
        "Same-session normalized relative volume (RVOL) for ranked momentum symbols",
        ("symbol", "session"),
        registry=reg,
    )
    g_mom_trf = Gauge(
        "tier0_momentum_darkpool_trf_ratio",
        "Same-session FINRA TRF darkpool volume ratio for ranked momentum symbols",
        ("symbol", "session"),
        registry=reg,
    )
    mom_display, _mom_stale_flag, ign_cnt, clim_cnt, mom_obs_epoch = (
        _resolve_fresh_momentum_at_export(tv_doc, manifest, now_utc=now_utc)
    )
    for sym_l, obs_ts, mover in mom_display:
        cat_l = str(mover.get("calibrated_category") or "UNKNOWN").strip().upper()
        sess_l = str(mover.get("session") or "CLOSED").strip().upper()
        g_mom_score.labels(sym_l, cat_l, sess_l).set(float(mover.get("score") or 0.0))
        g_mom_batch_epoch.labels(sym_l, cat_l, sess_l).set(float(obs_ts))
        g_mom_rvol.labels(sym_l, sess_l).set(float(mover.get("rvol") or 0.0))
        if isinstance(mover.get("darkpool_trf_ratio"), (int, float)):
            g_mom_trf.labels(sym_l, sess_l).set(float(mover["darkpool_trf_ratio"]))
    Gauge(
        "tier0_momentum_observed_epoch_seconds",
        "Latest genuine price observation epoch seconds across fresh momentum cohorts "
        "(NaN when stale)",
        registry=reg,
    ).set(mom_obs_epoch)
    Gauge(
        "tier0_momentum_ignition_count",
        "Count of live PREMARKET_CATALYST_LEADER / SUDDEN_VOLUME_IGNITION / DARKPOOL movers",
        registry=reg,
    ).set(ign_cnt)
    Gauge(
        "tier0_momentum_climax_reversal_count",
        "Count of live PARABOLIC_CLIMAX_SHORT_REVERSAL / peak_confirmed movers",
        registry=reg,
    ).set(clim_cnt)

    g_pos_tier = Gauge(
        "tier0_position_profit_lock_tier",
        "Active 24/5 lossless trailing profit-lock tier (0=initial, 1=BE+fee, 2=+1R, 3=+2R, 4=+3R)",
        ("symbol", "account", "session", "order_mode"),
        registry=reg,
    )
    g_pos_fast = Gauge(
        "tier0_position_fast_sell_armed",
        "Whether non-noise fast reversal exit is armed on an active position (1=armed, 0=unarmed)",
        ("symbol", "account"),
        registry=reg,
    )
    for pos in (tv_doc.get("active_trailed_positions") or ()) if exec_export_ok else ():
        if not isinstance(pos, dict) or not pos.get("symbol"):
            continue
        p_acct = str(pos.get("account") or "UNKNOWN").strip().upper()
        if (
            p_acct not in ALL_FARM_ACCOUNTS
            or pos.get("paper_only", True) is not True
            or pos.get("live_execution_enabled", False) is not False
        ):
            continue
        p_sym = str(pos["symbol"]).strip().upper()
        p_sess = (
            str(pos.get("active_session") or pos.get("entered_session") or "CLOSED").strip().upper()
        )
        p_mode = str(pos.get("order_mode") or "STOP_LIMIT").strip().upper()
        g_pos_tier.labels(p_sym, p_acct, p_sess, p_mode).set(float(pos.get("lock_tier") or 0))
        g_pos_fast.labels(p_sym, p_acct).set(1.0 if pos.get("fast_sell_armed") is True else 0.0)

    Gauge(
        "tier0_staged_alert_active_count",
        "Active current-session venue-stamped unexecuted staged TV presets",
        registry=reg,
    ).set(float(tv_doc.get("staged_alert_active_count") or 0))
    Gauge(
        "tier0_staged_alert_stale_count",
        "Stale cross-session, legacy, or already-executed staged TV presets requiring cleanup",
        registry=reg,
    ).set(float(tv_doc.get("staged_alert_stale_count") or 0))

    live_gauges, live_coverage_state, live_holds_total = _live_coverage_metrics(manifest)
    for key, description in (
        ("telemetry_present", "Whether a readable Tier-1 broker observer manifest is present"),
        ("unprotected_shares_count", "Live shares lacking active protective stop coverage"),
        ("extended_hours_protected_ratio", "Live share coverage ratio from extended-hours stops"),
        ("open_positions_count", "Live account open positions count"),
        ("all_shares_protected", "Live account coverage (1=all shares protected, 0=gap)"),
        (
            "protective_hold_active",
            "Live executor protection-gap entry hold active (1=held, 0=clear, NaN=unknown)",
        ),
    ):
        Gauge(f"tier0_live_{key}", description, registry=reg).set(live_gauges[key])

    g_live_cov_state = Gauge(
        "tier0_live_coverage_state",
        "Live Tier-1 observer/executor coverage agreement state (1=active, 0=inactive)",
        ("state",),
        registry=reg,
    )
    for state_name in _LIVE_COVERAGE_STATES:
        g_live_cov_state.labels(state_name).set(1.0 if state_name == live_coverage_state else 0.0)

    c_live_holds = Counter(
        "tier0_live_protective_holds_total",
        "Monotonic count of live executor protective entry-hold episodes",
        registry=reg,
    )
    if live_holds_total > 0:
        c_live_holds.inc(float(live_holds_total))

    _emit_persymbol_prometheus_gauges(manifest, reg)

    prom_text = generate_latest(reg).decode("utf-8")
    if output_path is not None:
        _atomic_write_text(output_path, prom_text)
    return reg, prom_text


_LIVE_POSITION_GAUGE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("qty", "tier0_live_position_qty", "Live Tier-1 open shares quantity by symbol and side"),
    (
        "protected_shares",
        "tier0_live_position_protected_shares",
        "Live Tier-1 protected shares by symbol and side",
    ),
    (
        "unprotected_shares",
        "tier0_live_position_unprotected_shares",
        "Live Tier-1 unprotected shares by symbol and side",
    ),
    (
        "ext_hours_protected_shares",
        "tier0_live_position_ext_hours_protected_shares",
        "Live Tier-1 extended-hours protected shares by symbol and side",
    ),
    (
        "rule612_compliant",
        "tier0_live_position_rule612_compliant",
        "Live Tier-1 Rule-612 stop compliance (1=compliant, 0=non-compliant)",
    ),
    (
        "unrealized_pl_usd",
        "tier0_live_position_unrealized_pl_usd",
        "Live Tier-1 position unrealized P&L in USD",
    ),
)

_PERSYMBOL_PAPER_GAUGE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("fills_count", "tier0_persymbol_paper_fills_count", "Post-wall Paper Farm fills count"),
    (
        "mean_is_bps",
        "tier0_persymbol_paper_mean_is_bps",
        "Post-wall Paper Farm mean implementation shortfall (bps)",
    ),
    (
        "p95_is_bps",
        "tier0_persymbol_paper_p95_is_bps",
        "Post-wall Paper Farm p95 implementation shortfall (bps)",
    ),
    (
        "markout_60s_bps",
        "tier0_persymbol_paper_markout_60s_bps",
        "Post-wall Paper Farm 60s markout (bps)",
    ),
)

_PERSYMBOL_TCA_PARITY_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "slippage_drift_bps",
        "tier0_persymbol_tca_slippage_drift_bps",
        "Sim shadow-replay vs Paper TCA slippage drift (bps)",
    ),
    (
        "fill_rate_drift",
        "tier0_persymbol_tca_fill_rate_drift",
        "Sim shadow-replay vs Paper TCA fill-rate drift",
    ),
    (
        "within_2x_envelope",
        "tier0_persymbol_tca_within_2x_envelope",
        "Whether symbol/leg/session parity stays within 2x sim envelope (1=yes, 0=no)",
    ),
)

_PERSYMBOL_SIM_GAUGE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("net_pnl_usd", "tier0_persymbol_sim_net_pnl_usd", "Pre-wall Sim E2E net P&L (USD)"),
    ("win_rate", "tier0_persymbol_sim_win_rate", "Pre-wall Sim E2E win rate"),
    ("profit_factor", "tier0_persymbol_sim_profit_factor", "Pre-wall Sim E2E profit factor"),
    ("trades_count", "tier0_persymbol_sim_trades_count", "Pre-wall Sim E2E trades count"),
    (
        "trailing_ratchets",
        "tier0_persymbol_sim_trailing_ratchets",
        "Pre-wall Sim E2E trailing ratchets count",
    ),
    ("max_lock_tier", "tier0_persymbol_sim_max_lock_tier", "Pre-wall Sim E2E max lock tier"),
)


def _emit_persymbol_prometheus_gauges(
    manifest: dict[str, Any],
    reg: CollectorRegistry,
) -> None:
    live_src = manifest.get("live_tier1_telemetry")
    live_positions = live_src.get("open_positions") if isinstance(live_src, dict) else []
    ps_src = manifest.get("persymbol_telemetry")
    ps = ps_src if isinstance(ps_src, dict) else {}

    live_gauges = {
        key: Gauge(prom_name, desc, ("symbol", "side"), registry=reg)
        for key, prom_name, desc in _LIVE_POSITION_GAUGE_SPECS
    }
    for pos in live_positions or ():
        if not isinstance(pos, dict) or not pos.get("symbol"):
            continue
        sym = str(pos["symbol"]).strip().upper()
        side = str(pos.get("side") or "LONG").strip().upper()
        for key, g in live_gauges.items():
            value = pos.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                g.labels(sym, side).set(value)

    paper_gauges = {
        key: Gauge(prom_name, desc, ("symbol",), registry=reg)
        for key, prom_name, desc in _PERSYMBOL_PAPER_GAUGE_SPECS
    }
    for row in ps.get("paper_tca") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        sym = str(row["symbol"]).strip().upper()
        for key, g in paper_gauges.items():
            g.labels(sym).set(float(row.get(key) or 0.0))

    parity_gauges = {
        key: Gauge(prom_name, desc, ("symbol", "leg", "session_bucket"), registry=reg)
        for key, prom_name, desc in _PERSYMBOL_TCA_PARITY_SPECS
    }
    for row in ps.get("tca_parity_strata") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        sym = str(row["symbol"]).strip().upper()
        leg = str(row.get("leg") or "COMBINED").strip().upper()
        sess = str(row.get("session_bucket") or "RTH").strip().upper()
        for key, g in parity_gauges.items():
            g.labels(sym, leg, sess).set(float(row.get(key) or 0.0))

    sim_gauges = {
        key: Gauge(prom_name, desc, ("symbol", "strategy_id", "leg", "regime"), registry=reg)
        for key, prom_name, desc in _PERSYMBOL_SIM_GAUGE_SPECS
    }
    for row in ps.get("sim_metrics") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        sym = str(row["symbol"]).strip().upper()
        strat = str(row.get("strategy_id") or "UNKNOWN").strip()
        leg = str(row.get("leg") or "COMBINED").strip().upper()
        regime = str(row.get("regime") or "ALL_PREWALL").strip()
        for key, g in sim_gauges.items():
            g.labels(sym, strat, leg, regime).set(float(row.get(key) or 0.0))

    g_cal = Gauge(
        "tier0_persymbol_calibrated_min_trailing_pct",
        "Pre-wall calibrated 24/5 minimum trailing stop percentage by symbol and session",
        ("symbol", "session"),
        registry=reg,
    )
    for row in ps.get("calibrated_trailing") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        sym = str(row["symbol"]).strip().upper()
        sess = str(row.get("session") or "RTH").strip().upper()
        g_cal.labels(sym, sess).set(float(row.get("min_trailing_pct") or 0.0))


def _read_cgroup_cpu_weight(path: Path) -> float:
    try:
        raw = path.read_text(encoding="utf-8").strip()
        val = float(raw)
        return val if math.isfinite(val) and val >= 0.0 else 0.0
    except (OSError, ValueError):
        return 0.0


def collect_workstation_resource_telemetry(*, probe_gpu: bool = True) -> dict[str, float]:
    """Collect host swap, /tmp usage, cgroup v2 weights, peer worktree count, and optional GPU."""
    stats: dict[str, float] = {
        "gpu_probe_ok": 0.0,
        "swap_total_bytes": 0.0,
        "swap_used_bytes": 0.0,
        "tmp_used_pct": 0.0,
        "cgroup_user_cpu_weight": _read_cgroup_cpu_weight(
            Path("/sys/fs/cgroup/user.slice/cpu.weight")
        ),
        "cgroup_system_cpu_weight": _read_cgroup_cpu_weight(
            Path("/sys/fs/cgroup/system.slice/cpu.weight")
        ),
        "peer_worktrees_count": 0.0,
    }

    try:
        swap_lines = Path("/proc/swaps").read_text(encoding="utf-8").splitlines()[1:]
        total_kib = 0.0
        used_kib = 0.0
        for line in swap_lines:
            parts = line.split()
            if len(parts) >= 4:
                total_kib += float(parts[2])
                used_kib += float(parts[3])
        stats["swap_total_bytes"] = total_kib * 1024.0
        stats["swap_used_bytes"] = used_kib * 1024.0
    except (OSError, ValueError):
        pass

    try:
        usage = shutil.disk_usage("/tmp")  # noqa: S108
        if usage.total > 0:
            stats["tmp_used_pct"] = round((usage.used / usage.total) * 100.0, 2)
    except OSError:
        pass

    wt_dirs: set[Path] = set()
    workspaces_env = os.environ.get("NOESIS_WORKSPACES_ROOT", "").strip()
    if workspaces_env:
        wt_root = Path(workspaces_env).expanduser()
        wt_globs: tuple[tuple[Path, str], ...] = (
            (wt_root / "noesis", "*"),
            (wt_root, "noesis-*"),
        )
    else:
        home_dir = Path.home()
        wt_globs = (
            (home_dir / "orca" / "workspaces" / "noesis", "*"),
            (home_dir / "orca" / "workspaces", "noesis-*"),
            (home_dir / "workspaces" / "noesis", "*"),
            (home_dir / "workspaces", "noesis-*"),
        )
    for base, pattern in wt_globs:
        try:
            if base.is_dir():
                for candidate in base.glob(pattern):
                    if candidate.is_dir():
                        wt_dirs.add(candidate.resolve())
        except OSError:
            pass
    stats["peer_worktrees_count"] = float(len(wt_dirs))

    if probe_gpu:
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi:
            try:
                proc = subprocess.run(  # noqa: S603
                    [
                        nvidia_smi,
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                if proc.returncode == 0:
                    first = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
                    cols = [c.strip() for c in first.split(",")]
                    if len(cols) == 3:
                        util, mem_used, mem_total = (float(cols[0]), float(cols[1]), float(cols[2]))
                        if all(math.isfinite(v) for v in (util, mem_used, mem_total)):
                            stats["gpu_probe_ok"] = 1.0
                            stats["gpu_utilization_pct"] = util
                            stats["gpu_memory_used_mib"] = mem_used
                            stats["gpu_memory_total_mib"] = mem_total
            except (OSError, subprocess.SubprocessError, ValueError):
                stats["gpu_probe_ok"] = 0.0

    return stats


def record_otel_metrics(
    manifest: dict[str, Any],
    *,
    otlp_endpoint: str | None = None,
    meter_provider: MeterProvider | None = None,
    host_telemetry: Mapping[str, float] | None = None,
    now_utc: datetime | None = None,
    genai_max_age_seconds: float | None = None,
    genai_expected_source_ids: frozenset[str] | None = None,
    genai_expected_content_sha256: str | None = None,
    genai_dedup_state_path: Path | None = None,
) -> dict[str, Any]:
    """Record Paper Farm & TCA metrics using official opentelemetry-sdk (offline-safe)."""
    in_memory_reader = InMemoryMetricReader()
    readers: list[MetricReader] = [in_memory_reader]
    otlp_exported = False
    if otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

        readers.append(PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=otlp_endpoint)))
        otlp_exported = True

    owned_provider = meter_provider is None
    provider = (
        meter_provider
        if meter_provider is not None
        else MeterProvider(
            resource=Resource.create(
                {
                    "service.name": "tier0-paper-farm",
                    "service.instance.id": "noesis-paper-farm",
                    "tier0.paper_only": True,
                }
            ),
            metric_readers=readers,
        )
    )
    try:
        meter = provider.get_meter("tier0_sota.live.performance", version="1.0.0")
        g_eq = meter.create_gauge("tier0.paper_farm.equity_usd", unit="USD")
        g_dd = meter.create_gauge("tier0.paper_farm.drawdown_pct", unit="")
        g_breaker = meter.create_gauge("tier0.drawdown_breaker.latched", unit="")
        g_paper_brk_ro = meter.create_gauge("tier0.paper_farm.paper_breaker_record_only", unit="")
        c_paper_brk_ovr = meter.create_counter(
            "tier0.paper_farm.paper_entries_under_breaker_record_only_total", unit="1"
        )
        g_is_mean = meter.create_gauge("tier0.paper_farm.tca.mean_is_bps", unit="bps")
        g_is_p95 = meter.create_gauge("tier0.paper_farm.tca.p95_is_bps", unit="bps")
        g_borrow = meter.create_gauge("tier0.paper_farm.tca.borrow_fee_usd", unit="USD")
        g_ext = meter.create_gauge("tier0.paper_farm.extended_hours.protected_ratio", unit="1")
        g_fill_ratio = meter.create_gauge("tier0.paper_farm.submitted_vs_filled_ratio", unit="1")
        c_sub = meter.create_counter("tier0.paper_farm.orders_submitted", unit="1")
        c_fills = meter.create_counter("tier0.paper_farm.fills_confirmed", unit="1")
        g_rec_faults = meter.create_gauge("tier0.paper_farm.reconcile_faults", unit="")
        g_parked_fills = meter.create_gauge("tier0.paper_farm.reconcile_parked_fills", unit="")
        g_cursor_lag = meter.create_gauge("tier0.paper_farm.activity_cursor_lag_seconds", unit="")
        g_adj_unowned = meter.create_gauge("tier0.paper_farm.adjudicated_unowned_fills", unit="")
        g_non_tca_resolved = meter.create_gauge(
            "tier0.paper_farm.non_tca_resolved_parked_fills", unit=""
        )
        g_markout_deferrals = meter.create_gauge(
            "tier0.paper_farm.markout_refresh_deferrals", unit=""
        )

        g_lane_prov_ver_ot = meter.create_gauge(
            "tier0.paper_farm.lane_provenance_verified", unit=""
        )
        g_lane_prov_obs_ot = meter.create_gauge(
            "tier0.paper_farm.lane_observed_epoch_seconds", unit="s"
        )
        per_lane_ot = manifest.get("per_lane", {})
        for acct, row in per_lane_ot.items():
            attrs = {"account": str(acct), "lane_id": str(row.get("lane_id", acct))}
            lane_prov_ot = row.get("status_provenance_verified")
            g_lane_prov_ver_ot.set(1.0 if lane_prov_ot is True else 0.0, attrs)
            if (
                lane_prov_ot is True
                and (l_ep := _parse_optional_finite_float(row.get("status_observed_epoch_seconds")))
                is not None
            ):
                g_lane_prov_obs_ot.set(l_ep, attrs)
            if lane_prov_ot is not False and row.get("equity") is not None:
                g_eq.set(float(row["equity"]), attrs)
            g_dd.set(float(row.get("drawdown_pct") or 0.0), attrs)
            g_breaker.set(1.0 if row.get("breaker_latched") else 0.0, attrs)
            g_paper_brk_ro.set(1.0 if row.get("paper_breaker_record_only", True) else 0.0, attrs)
            c_paper_brk_ovr.add(
                int(row.get("paper_entries_under_breaker_record_only_total") or 0), attrs
            )
            if (v_is := _parse_optional_finite_float(row.get("mean_is_bps"))) is not None:
                g_is_mean.set(v_is, attrs)
            if (v_p95 := _parse_optional_finite_float(row.get("p95_is_bps"))) is not None:
                g_is_p95.set(v_p95, attrs)
            g_borrow.set(float(row.get("total_borrow_fee_usd") or 0.0), attrs)
            g_ext.set(float(row.get("extended_hours_protected_ratio", 1.0)), attrs)
            g_fill_ratio.set(float(row.get("submitted_vs_filled_ratio") or 0.0), attrs)
            g_rec_faults.set(float(row.get("reconcile_faults") or 0.0), attrs)
            g_parked_fills.set(float(row.get("reconcile_parked_fills_count") or 0.0), attrs)
            lane_cursor_lag = _parse_optional_finite_float(row.get("activity_cursor_lag_secs"))
            if lane_cursor_lag is not None:
                g_cursor_lag.set(lane_cursor_lag, attrs)
            g_adj_unowned.set(float(row.get("adjudicated_unowned_fills_count") or 0.0), attrs)
            g_non_tca_resolved.set(
                float(row.get("non_tca_resolved_parked_fills_count") or 0.0), attrs
            )
            g_markout_deferrals.set(float(row.get("markout_refresh_deferrals") or 0.0), attrs)
            sub_n = int(row.get("orders_submitted") or 0)
            fill_n = int(row.get("fills") or 0)
            c_sub.add(sub_n, attrs)
            c_fills.add(fill_n, attrs)

        summary = manifest.get("summary", {})
        sum_attrs = {"scope": "combined"}
        comb_prov_ot = summary.get("provenance_verified")
        meter.create_gauge("tier0.paper_farm.provenance_verified", unit="").set(
            1.0 if comb_prov_ot is True else 0.0, sum_attrs
        )
        if (
            comb_prov_ot is True
            and (
                c_ep := _parse_optional_finite_float(
                    summary.get("provenance_observed_epoch_seconds")
                )
            )
            is not None
        ):
            meter.create_gauge("tier0.paper_farm.provenance_observed_epoch_seconds", unit="s").set(
                c_ep, sum_attrs
            )
        if comb_prov_ot is not False:
            g_eq.set(float(summary.get("combined_equity_usd") or 0.0), sum_attrs)
        g_dd.set(float(summary.get("max_drawdown_pct") or 0.0), sum_attrs)
        g_breaker.set(1.0 if summary.get("any_breaker_latched") else 0.0, sum_attrs)
        g_paper_brk_ro.set(
            1.0 if summary.get("paper_breaker_record_only", True) else 0.0, sum_attrs
        )
        c_paper_brk_ovr.add(
            int(summary.get("paper_entries_under_breaker_record_only_total") or 0), sum_attrs
        )
        if (s_is := _parse_optional_finite_float(summary.get("mean_is_bps"))) is not None:
            g_is_mean.set(s_is, sum_attrs)
        if (s_p95 := _parse_optional_finite_float(summary.get("p95_is_bps"))) is not None:
            g_is_p95.set(s_p95, sum_attrs)
        g_borrow.set(float(summary.get("total_borrow_fee_usd") or 0.0), sum_attrs)
        g_ext.set(float(summary.get("extended_hours_protected_ratio", 1.0)), sum_attrs)
        g_fill_ratio.set(float(summary.get("submitted_vs_filled_ratio") or 0.0), sum_attrs)

        # Unitless combined parity gauges (exact Prometheus names without OTel _USD/_ratio suffix).
        if comb_prov_ot is not False:
            meter.create_gauge("tier0.paper_farm.combined_equity_usd", unit="").set(
                float(summary.get("combined_equity_usd") or 0.0), sum_attrs
            )
        for otel_name, sum_k in (
            ("tier0.paper_farm.combined_tca_mean_is_bps", "mean_is_bps"),
            ("tier0.paper_farm.combined_tca_order_mean_is_bps", "order_mean_is_bps"),
            ("tier0.paper_farm.combined_tca_notional_weighted_is_bps", "notional_weighted_is_bps"),
            (
                "tier0.paper_farm.combined_tca_liquid_ge10_order_mean_is_bps",
                "liquid_ge10_order_mean_is_bps",
            ),
            (
                "tier0.paper_farm.combined_tca_liquid_ge10_notional_weighted_is_bps",
                "liquid_ge10_notional_weighted_is_bps",
            ),
            ("tier0.paper_farm.combined_tca_p95_is_bps", "p95_is_bps"),
        ):
            if (sv := _parse_optional_finite_float(summary.get(sum_k))) is not None:
                meter.create_gauge(otel_name, unit="").set(sv, sum_attrs)
        meter.create_gauge("tier0.paper_farm.combined_tca_borrow_fee_usd", unit="").set(
            float(summary.get("total_borrow_fee_usd") or 0.0), sum_attrs
        )
        meter.create_gauge("tier0.paper_farm.combined_extended_hours_protected_ratio", unit="").set(
            float(summary.get("extended_hours_protected_ratio", 1.0)), sum_attrs
        )
        (
            broker_cov_ratio_ot,
            broker_cov_unprot_ot,
            broker_cov_obs_ot,
        ) = _resolve_paper_broker_coverage_values(manifest.get("paper_broker_coverage"))
        cov_verified_ot = (
            math.isfinite(broker_cov_ratio_ot)
            and math.isfinite(broker_cov_unprot_ot)
            and math.isfinite(broker_cov_obs_ot)
        )
        meter.create_gauge("tier0.paper_farm.broker_coverage_verified", unit="").set(
            1.0 if cov_verified_ot else 0.0, sum_attrs
        )
        if cov_verified_ot:
            meter.create_gauge("tier0.paper_farm.broker_protected_shares_ratio", unit="").set(
                broker_cov_ratio_ot, sum_attrs
            )
            meter.create_gauge("tier0.paper_farm.broker_unprotected_shares_count", unit="").set(
                broker_cov_unprot_ot, sum_attrs
            )
            meter.create_gauge(
                "tier0.paper_farm.broker_coverage_observed_epoch_seconds", unit=""
            ).set(broker_cov_obs_ot, sum_attrs)
        meter.create_gauge("tier0.paper_farm.combined_submitted_vs_filled_ratio", unit="").set(
            float(summary.get("submitted_vs_filled_ratio") or 0.0), sum_attrs
        )
        ot_reconcile_faults_total = summary.get("reconcile_faults_total")
        if ot_reconcile_faults_total is None:
            ot_reconcile_faults_total = sum(
                float(r.get("reconcile_faults") or 0.0)
                for r in per_lane_ot.values()
                if isinstance(r, Mapping)
            )
        ot_reconcile_parked_fills_total = summary.get("reconcile_parked_fills_total")
        if ot_reconcile_parked_fills_total is None:
            ot_reconcile_parked_fills_total = sum(
                float(r.get("reconcile_parked_fills_count") or 0.0)
                for r in per_lane_ot.values()
                if isinstance(r, Mapping)
            )
        ot_max_cursor_lag = _parse_optional_finite_float(
            summary.get("max_activity_cursor_lag_secs")
        )
        if ot_max_cursor_lag is None:
            ot_lane_lags = [
                lag
                for r in per_lane_ot.values()
                if isinstance(r, Mapping)
                and (lag := _parse_optional_finite_float(r.get("activity_cursor_lag_secs")))
                is not None
            ]
            ot_max_cursor_lag = max(ot_lane_lags) if ot_lane_lags else None
        meter.create_gauge("tier0.paper_farm.reconcile_faults_total", unit="").set(
            float(ot_reconcile_faults_total or 0.0), sum_attrs
        )
        meter.create_gauge("tier0.paper_farm.reconcile_parked_fills_total", unit="").set(
            float(ot_reconcile_parked_fills_total or 0.0), sum_attrs
        )
        for total_key, lane_key, prom_name, _help in _NON_TCA_TOTAL_METRICS:
            ot_total = summary.get(total_key)
            if ot_total is None:
                ot_total = sum(
                    float(r.get(lane_key) or 0.0)
                    for r in per_lane_ot.values()
                    if isinstance(r, Mapping)
                )
            meter.create_gauge(
                prom_name.replace("tier0_paper_farm_", "tier0.paper_farm."), unit=""
            ).set(float(ot_total or 0.0), sum_attrs)
        if ot_max_cursor_lag is not None:
            meter.create_gauge("tier0.paper_farm.activity_cursor_max_lag_seconds", unit="").set(
                ot_max_cursor_lag, sum_attrs
            )
        meter.create_gauge("tier0.paper_farm.live_deployed", unit="").set(
            1.0 if manifest.get("paper_live_deployed") is True else 0.0, sum_attrs
        )
        meter.create_gauge("tier0.paper_farm.rolling_profit_factor", unit="").set(
            float(summary.get("profit_factor") or 0.0), sum_attrs
        )
        meter.create_gauge("tier0.paper_farm.combined_tca_liquid_ge10_fills_count", unit="").set(
            float(summary.get("liquid_ge10_fills_count") or 0.0), sum_attrs
        )
        meter.create_gauge("tier0.paper_farm.combined_tca_liquid_ge10_orders_count", unit="").set(
            float(summary.get("liquid_ge10_orders_count") or 0.0), sum_attrs
        )

        tv_doc = manifest.get("tv_half_auto", {})
        tv_attrs = {"lane": "half-auto-tv", "semi_auto_confirmed": "false"}
        meter.create_gauge("tier0.tv_half_auto.tickets_count", unit="").set(
            float(tv_doc.get("tickets_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.ready_tickets_count", unit="").set(
            float(tv_doc.get("ready_tickets_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.standby_presets_count", unit="").set(
            float(tv_doc.get("standby_presets_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.staged_presets_count", unit="").set(
            float(tv_doc.get("staged_presets_total") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.schema_validated_count", unit="").set(
            float(tv_doc.get("schema_validated_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.duckdb_audit_rows", unit="").set(
            float(tv_doc.get("duckdb_audit_rows") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.unusual_vol_count", unit="").set(
            float(tv_doc.get("unusual_vol_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.darkpool_hits_count", unit="").set(
            float(tv_doc.get("darkpool_hits_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.darkpool_trf_covered_count", unit="").set(
            float(tv_doc.get("darkpool_trf_covered_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.scanner.ranked_count", unit="").set(
            float(tv_doc.get("scanner_ranked_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.scanner.extreme_eligible_count", unit="").set(
            float(tv_doc.get("scanner_extreme_eligible_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.scanner.macro_regime", unit="").set(
            float(tv_doc.get("macro_regime") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_engine_coordination.evaluated_count", unit="").set(
            float(tv_doc.get("coordination_evaluated_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_engine_coordination.ready_count", unit="").set(
            float(tv_doc.get("coordination_ready_count") or 0), tv_attrs
        )
        exec_ot_ep = _parse_optional_finite_float(tv_doc.get("execution_observed_epoch_seconds"))
        now_ot_s = (
            now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)
        ).timestamp()
        exec_ot_ok = (
            tv_doc.get("execution_status_verified") is True
            and exec_ot_ep is not None
            and -60.0 <= (now_ot_s - exec_ot_ep) <= 120.0
        )
        if exec_ot_ok and exec_ot_ep is not None:
            meter.create_gauge("tier0.execution_status.observed_epoch_seconds", unit="s").set(
                exec_ot_ep, sum_attrs
            )
            for m_k, ot_k in (
                ("active_trailed_positions_count", "tier0.paper_farm.active_trailed_positions"),
                (
                    "adopted_external_positions_count",
                    "tier0.paper_farm.adopted_external_positions_count",
                ),
                (
                    "synthetic_offhours_trailed_count",
                    "tier0.paper_farm.synthetic_offhours_trailed_count",
                ),
                ("peak_reverse_armed_count", "tier0.paper_farm.peak_reverse_armed_count"),
                ("rapid_reentry_ready_count", "tier0.paper_farm.rapid_reentry_ready_count"),
            ):
                if (mv_ot := _parse_optional_finite_float(tv_doc.get(m_k))) is not None:
                    meter.create_gauge(ot_k, unit="").set(mv_ot, sum_attrs)
        v_handles = tv_doc.get("venue_order_handles")
        venues_map: dict[str, dict[str, Any]] = (
            {str(k): v for k, v in v_handles["venues"].items() if isinstance(v, dict)}
            if isinstance(v_handles, dict) and isinstance(v_handles.get("venues"), dict)
            else {}
        )
        if not venues_map:
            active_sess = str(tv_doc.get("active_session") or "RTH")
            for vp in ("IBKR_PAPER_4002", "ALPACA_PAPER_200", "ALPACA_PAPER_1000"):
                venues_map[vp] = eng.build_venue_order_handle_spec(vp, session=active_sess)
        g_vh_max_ot = meter.create_gauge("tier0.venue_order_handle.max_rpm", unit="")
        g_vh_res_ot = meter.create_gauge("tier0.venue_order_handle.exit_reserve_rpm", unit="")
        for vp, spec in venues_map.items():
            vp_attrs = {
                "venue_profile": vp,
                "broker": str(spec.get("broker") or ""),
                "environment": str(spec.get("environment") or ""),
            }
            g_vh_max_ot.set(float(spec.get("max_rpm") or 0), vp_attrs)
            g_vh_res_ot.set(float(spec.get("exit_reserve_rpm") or 0), vp_attrs)

        live_rpm_src = (
            manifest.get("rate_budget_live_rpm") or tv_doc.get("rate_budget_live_rpm") or {}
        )
        raw_per_acct_ot = (
            live_rpm_src.get("per_account") if isinstance(live_rpm_src, dict) else None
        )
        live_rpm_per_acct: dict[str, Any] = (
            raw_per_acct_ot if isinstance(raw_per_acct_ot, dict) else {}
        )
        g_live_used_rpm_ot = meter.create_gauge("tier0.paper_farm.live_used_rpm_60s", unit="")
        g_live_util_pct_ot = meter.create_gauge(
            "tier0.paper_farm.live_rpm_utilization_pct", unit=""
        )
        rpm_accounts = list(
            dict.fromkeys([*live_rpm_per_acct.keys(), *manifest.get("per_lane", {}).keys()])
        )
        for acct_k in rpm_accounts:
            acct_lbl = str(acct_k).strip().upper()
            if not acct_lbl:
                continue
            rpm_entry = live_rpm_per_acct.get(acct_k)
            lane_entry = manifest.get("per_lane", {}).get(acct_k)
            if isinstance(rpm_entry, dict):
                used_v = float(rpm_entry.get("used_rpm_60s") or 0.0)
                util_v = float(rpm_entry.get("utilization_pct") or 0.0)
            elif isinstance(lane_entry, dict):
                used_v = float(lane_entry.get("live_used_rpm_60s") or 0.0)
                util_v = float(lane_entry.get("live_rpm_utilization_pct") or 0.0)
            else:
                used_v, util_v = 0.0, 0.0
            g_live_used_rpm_ot.set(used_v, {"account": acct_lbl})
            g_live_util_pct_ot.set(util_v, {"account": acct_lbl})

        g_mom_score_ot = meter.create_gauge("tier0.momentum.top_score", unit="")
        g_mom_batch_epoch_ot = meter.create_gauge("tier0.momentum.batch_epoch_seconds", unit="")
        g_mom_rvol_ot = meter.create_gauge("tier0.momentum.rvol", unit="")
        g_mom_trf_ot = meter.create_gauge("tier0.momentum.darkpool_trf_ratio", unit="")
        mom_disp_ot, _mom_stale_ot, ign_ot, clim_ot, mom_obs_ot = _resolve_fresh_momentum_at_export(
            tv_doc, manifest, now_utc=now_utc
        )
        for sym_l, obs_ts_ot, mover in mom_disp_ot:
            cat_l = str(mover.get("calibrated_category") or "UNKNOWN").strip().upper()
            sess_l = str(mover.get("session") or "CLOSED").strip().upper()
            g_mom_score_ot.set(
                float(mover.get("score") or 0.0),
                {"symbol": sym_l, "calibrated_category": cat_l, "session": sess_l},
            )
            g_mom_batch_epoch_ot.set(
                float(obs_ts_ot),
                {"symbol": sym_l, "calibrated_category": cat_l, "session": sess_l},
            )
            g_mom_rvol_ot.set(
                float(mover.get("rvol") or 0.0),
                {"symbol": sym_l, "session": sess_l},
            )
            if isinstance(mover.get("darkpool_trf_ratio"), (int, float)):
                g_mom_trf_ot.set(
                    float(mover["darkpool_trf_ratio"]), {"symbol": sym_l, "session": sess_l}
                )
        if math.isfinite(mom_obs_ot):
            meter.create_gauge("tier0.momentum.observed_epoch_seconds", unit="s").set(
                mom_obs_ot, sum_attrs
            )
        if math.isfinite(ign_ot):
            meter.create_gauge("tier0.momentum.ignition_count", unit="").set(ign_ot, sum_attrs)
        if math.isfinite(clim_ot):
            meter.create_gauge("tier0.momentum.climax_reversal_count", unit="").set(
                clim_ot, sum_attrs
            )

        g_pos_tier_ot = meter.create_gauge("tier0.position.profit_lock_tier", unit="")
        g_pos_fast_ot = meter.create_gauge("tier0.position.fast_sell_armed", unit="")
        for pos in (tv_doc.get("active_trailed_positions") or ()) if exec_ot_ok else ():
            if not isinstance(pos, dict) or not pos.get("symbol"):
                continue
            p_acct = str(pos.get("account") or "UNKNOWN").strip().upper()
            if (
                p_acct not in ALL_FARM_ACCOUNTS
                or pos.get("paper_only", True) is not True
                or pos.get("live_execution_enabled", False) is not False
            ):
                continue
            p_sym = str(pos["symbol"]).strip().upper()
            p_sess = (
                str(pos.get("active_session") or pos.get("entered_session") or "CLOSED")
                .strip()
                .upper()
            )
            p_mode = str(pos.get("order_mode") or "STOP_LIMIT").strip().upper()
            g_pos_tier_ot.set(
                float(pos.get("lock_tier") or 0),
                {"symbol": p_sym, "account": p_acct, "session": p_sess, "order_mode": p_mode},
            )
            g_pos_fast_ot.set(
                1.0 if pos.get("fast_sell_armed") is True else 0.0,
                {"symbol": p_sym, "account": p_acct},
            )

        meter.create_gauge("tier0.staged_alert.active_count", unit="").set(
            float(tv_doc.get("staged_alert_active_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.staged_alert.stale_count", unit="").set(
            float(tv_doc.get("staged_alert_stale_count") or 0), tv_attrs
        )

        t1_attrs = {"lane": "live", "tier": "tier1_read_only"}
        live_gauges_ot, live_cov_state_ot, live_holds_total_ot = _live_coverage_metrics(manifest)
        for key, value in live_gauges_ot.items():
            meter.create_gauge(f"tier0.live.{key}", unit="").set(value, t1_attrs)
        g_live_cov_state_ot = meter.create_gauge("tier0.live.coverage_state", unit="")
        for state_name in _LIVE_COVERAGE_STATES:
            g_live_cov_state_ot.set(
                1.0 if state_name == live_cov_state_ot else 0.0,
                {**t1_attrs, "state": state_name},
            )
        meter.create_counter("tier0.live.protective_holds_total", unit="1").add(
            live_holds_total_ot, t1_attrs
        )

        _emit_persymbol_otel_gauges(manifest, meter)
        _emit_catalyst_otel_gauges(manifest, meter)
        raw_genai = (
            manifest.get("genai_telemetry")
            if "genai_telemetry" in manifest
            else _MISSING_GENAI_MANIFEST_SECTION
        )
        _emit_genai_otel_receipt(
            raw_genai,
            meter,
            now_utc=now_utc,
            consumer_max_age_seconds=(
                DEFAULT_GENAI_RECEIPT_MAX_AGE_SECONDS
                if genai_max_age_seconds is None
                else genai_max_age_seconds
            ),
            expected_source_ids=(
                _GENAI_ALLOWED_RECEIPT_SOURCE_IDS
                if genai_expected_source_ids is None
                else genai_expected_source_ids
            ),
            expected_content_sha256=resolve_expected_genai_content_sha256(
                genai_expected_content_sha256
            ),
            dedup_state_path=genai_dedup_state_path,
            dedup_scope=otlp_endpoint or "default",
        )

        host_stats = (
            dict(host_telemetry)
            if host_telemetry is not None
            else collect_workstation_resource_telemetry(probe_gpu=bool(otlp_endpoint))
        )
        ws_attrs = {"scope": "workstation"}
        for metric_name, key, required in (
            ("tier0.host.gpu.probe_ok", "gpu_probe_ok", True),
            ("tier0.host.gpu.utilization_pct", "gpu_utilization_pct", False),
            ("tier0.host.gpu.memory_used_mib", "gpu_memory_used_mib", False),
            ("tier0.host.gpu.memory_total_mib", "gpu_memory_total_mib", False),
            ("tier0.host.swap.total_bytes", "swap_total_bytes", True),
            ("tier0.host.swap.used_bytes", "swap_used_bytes", True),
            ("tier0.host.tmp.used_pct", "tmp_used_pct", True),
            ("tier0.host.cgroup.user_cpu_weight", "cgroup_user_cpu_weight", True),
            ("tier0.host.cgroup.system_cpu_weight", "cgroup_system_cpu_weight", True),
            ("tier0.host.peer_worktrees_count", "peer_worktrees_count", True),
        ):
            raw_val = host_stats.get(key)
            if raw_val is None:
                if not required:
                    continue
                raw_val = 0.0
            meter.create_gauge(metric_name, unit="").set(float(raw_val), ws_attrs)

        recorded_names: list[str] = []
        point_count = 0
        if owned_provider:
            metrics_data = in_memory_reader.get_metrics_data()
            if metrics_data is not None:
                for rm in metrics_data.resource_metrics:
                    for sm in rm.scope_metrics:
                        for metric in sm.metrics:
                            recorded_names.append(metric.name)
                            point_count += len(metric.data.data_points)
    finally:
        if owned_provider:
            provider.shutdown()

    return {
        "otel_metric_names": sorted(set(recorded_names)),
        "otel_data_points": point_count,
        "otel_otlp_exported": otlp_exported,
    }


OTEL_GENAI_SEMCONV_VERSION: str = "0.66b2"
GENAI_METER_RECEIPT_FILENAME: str = "genai_otel_meter_receipt.v1.json"
GENAI_METER_RECEIPT_SCHEMA: str = "tier0.genai-otel-meter-receipt.v1"
GENAI_OTEL_DEDUP_STATE_FILENAME: str = ".genai_otel_emitted_state.v1.json"
_GENAI_DEDUP_STATE_SCHEMA: str = "tier0.genai-otel-emitted-state.v1"
DEFAULT_GENAI_RECEIPT_MAX_AGE_SECONDS: float = 3600.0
_MISSING_GENAI_MANIFEST_SECTION: Mapping[str, Any] = {"_missing_genai_section": True}


def resolve_expected_genai_content_sha256(explicit: str | None = None) -> str | None:
    """Resolve optional issuer-500 expected receipt digest from arg or env."""
    if explicit is not None:
        cleaned = explicit.strip().lower()
        return cleaned or None
    env_val = os.environ.get("TIER0_GENAI_EXPECTED_CONTENT_SHA256", "").strip().lower()
    return env_val or None


_GENAI_ALLOWED_OPERATIONS: frozenset[str] = frozenset(
    {"chat", "generate_content", "text_completion", "embeddings"}
)
_GENAI_ALLOWED_EXECUTION_MODES: frozenset[str] = frozenset({"sync", "batch", "stream"})
_GENAI_ALLOWED_CACHE_TTLS_BY_PROVIDER: dict[str, frozenset[str]] = {
    "anthropic": frozenset({"1h", "5m"}),
    "openai": frozenset({"24h", "in_memory"}),
    "google": frozenset({"implicit"}),
}
_GENAI_DEFAULT_CACHE_TTLS = {"anthropic": "1h", "openai": "24h", "google": "implicit"}
# The v1 receipt uses provider ids internally and OTel semantic names on signals.
_GENAI_OTEL_NAMES = {"anthropic": "anthropic", "openai": "openai", "google": "gcp.gemini"}
_GENAI_PROVIDER_BY_OTEL_NAME = {name: key for key, name in _GENAI_OTEL_NAMES.items()}
_GENAI_ALLOWED_WORKLOADS: frozenset[str] = frozenset(
    {"sec_catalyst", "cross_family_eval", "corpus_audit", "dspy_reflect", "unspecified"}
)
_GENAI_ALLOWED_BATCH_TERMINAL_STATUSES: frozenset[str] = frozenset(
    {"ended", "completed", "failed", "expired", "cancelled"}
)
_GENAI_ALLOWED_RECEIPT_SOURCE_IDS: frozenset[str] = frozenset(
    {
        "item500-prompt-cache-bank",
        "item500-catalyst-eval",
        "item500-dspy-reflect",
    }
)
_GENAI_ALLOWED_RECEIPT_SOURCE_KINDS: frozenset[str] = frozenset(
    {
        "provider_batch_and_stream_meter",
        "provider_batch_meter",
        "provider_stream_meter",
        "provider_sync_meter",
    }
)
_GENAI_ALLOWED_ABSENT_REASONS: frozenset[str] = frozenset(
    {
        "missing_provider_usage",
        "batch_non_terminal",
        "missing_submitted_at",
        "missing_terminal_at",
        "non_streaming",
        "missing_stream_timestamps",
        "insufficient_stream_chunks",
        "missing_output_tokens",
        "missing_first_chunk_token_count",
        "insufficient_output_tokens",
        "zero_decode_interval",
        "stale",
        "digest_mismatch",
        "identity_mismatch",
        "unavailable",
        "corrupt",
        "legacy",
        "invalid_observation",
    }
)
_GENAI_ALLOWED_ATTR_KEYS: frozenset[str] = frozenset(
    {
        "gen_ai.provider.name",
        "gen_ai.system",
        "gen_ai.operation.name",
        "gen_ai.request.model",
        "gen_ai.token.type",
        "tier0.genai.execution_mode",
        "tier0.genai.cache_ttl",
        "tier0.genai.workload",
        "tier0.genai.cache_token.type",
        "tier0.genai.batch.terminal_status",
        "tier0.genai.meter",
        "tier0.genai.absent_reason",
        "tier0.genai.receipt_status",
    }
)
_GENAI_CANONICAL_MODELS_BY_PROVIDER: dict[str, frozenset[str]] = dict(
    _SHARED_CANONICAL_GENAI_MODELS_BY_PROVIDER
)
_GENAI_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GENAI_MAX_FUTURE_CLOCK_SKEW_S: float = 60.0
_GENAI_DEDUP_MAX_KEYS: int = 8192
_GENAI_DEDUP_LOCK = threading.Lock()
_GENAI_EMITTED_OBS_BY_METER: WeakKeyDictionary[Any, OrderedDict[str, None]] = WeakKeyDictionary()
_GENAI_EMITTED_BATCH_BY_METER: WeakKeyDictionary[Any, OrderedDict[str, None]] = WeakKeyDictionary()


def _canonicalize_genai_model_label(raw_model: Any, *, provider: str) -> tuple[str, str]:
    """Delegate to the single shared producer+consumer GenAI model family canonicalizer."""
    if provider not in ("anthropic", "openai", "google"):
        raise ValueError(f"Unsupported GenAI provider: {provider!r}")
    raw_norm, canon = _SHARED_CANONICALIZE_GENAI_MODEL_LABEL(
        raw_model,
        provider=provider,
        allow_other_fallback=provider != "google",
    )
    return str(raw_norm), str(canon)


def _coerce_genai_record_dict(record: Any) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        return record
    to_dict = getattr(record, "to_dict", None)
    if callable(to_dict):
        converted = to_dict()
        if isinstance(converted, Mapping):
            return converted
    raise ValueError(
        f"GenAI telemetry observation must be a Mapping or expose .to_dict(), "
        f"got {type(record).__name__}"
    )


def _validate_genai_base_attributes(rec: Mapping[str, Any]) -> dict[str, str]:
    """Validate strict outer-vs-nested provider/model/mode agreement and bounded labels."""
    raw_attrs = rec.get("attributes")
    if raw_attrs is not None:
        if not isinstance(raw_attrs, Mapping):
            raise ValueError("GenAI telemetry 'attributes' must be a mapping when provided")
        forbidden_keys = sorted(set(raw_attrs.keys()) - _GENAI_ALLOWED_ATTR_KEYS)
        if forbidden_keys:
            raise ValueError(
                f"Disallowed high-cardinality or private GenAI OTel attributes: {forbidden_keys}"
            )
    else:
        raw_attrs = {}

    tok = rec.get("token_telemetry")
    if tok is not None and not isinstance(tok, Mapping):
        raise ValueError("token_telemetry must be a mapping or None")
    tok_map: Mapping[str, Any] = tok if isinstance(tok, Mapping) else {}

    bl = rec.get("batch_lifecycle")
    if bl is not None and not isinstance(bl, Mapping):
        raise ValueError("batch_lifecycle must be a mapping or None")
    bl_map: Mapping[str, Any] = bl if isinstance(bl, Mapping) else {}

    sr = rec.get("streaming_rate")
    if sr is not None and not isinstance(sr, Mapping):
        raise ValueError("streaming_rate must be a mapping or None")
    sr_map: Mapping[str, Any] = sr if isinstance(sr, Mapping) else {}

    # Strict provider agreement across nested measurements and outer labels (no outer override)
    provider_sources: list[tuple[str, str]] = []
    for label, val in (
        ("token_telemetry.provider", tok_map.get("provider")),
        ("batch_lifecycle.provider", bl_map.get("provider")),
        ("streaming_rate.provider", sr_map.get("provider")),
        ("provider", rec.get("provider")),
        ("attributes.gen_ai.provider.name", raw_attrs.get("gen_ai.provider.name")),
        ("attributes.gen_ai.system", raw_attrs.get("gen_ai.system")),
    ):
        if val is not None:
            norm_p = str(val).strip().lower()
            if label.startswith("attributes."):
                norm_p = _GENAI_PROVIDER_BY_OTEL_NAME.get(norm_p, "")
            if norm_p not in _GENAI_ALLOWED_PROVIDERS:
                raise ValueError(f"Unsupported GenAI provider in {label}: {val!r}")
            provider_sources.append((label, norm_p))
    if not provider_sources:
        raise ValueError("Missing GenAI provider attribute")
    provider = provider_sources[0][1]
    for label, p_val in provider_sources[1:]:
        if p_val != provider:
            raise ValueError(
                f"GenAI provider mismatch between {provider_sources[0][0]}={provider!r} "
                f"and {label}={p_val!r}"
            )

    # Strict model agreement across nested measurements and outer labels (bounded allowlist/other)
    nested_models: list[tuple[str, str, str]] = []
    for label, val in (
        ("token_telemetry.model", tok_map.get("model")),
        ("batch_lifecycle.model", bl_map.get("model")),
        ("streaming_rate.model", sr_map.get("model")),
    ):
        if val is not None:
            raw_m, canon_m = _canonicalize_genai_model_label(val, provider=provider)
            nested_models.append((label, raw_m, canon_m))

    outer_models: list[tuple[str, str, str]] = []
    for label, val in (
        ("model", rec.get("model")),
        ("attributes.gen_ai.request.model", raw_attrs.get("gen_ai.request.model")),
    ):
        if val is not None:
            raw_m, canon_m = _canonicalize_genai_model_label(val, provider=provider)
            outer_models.append((label, raw_m, canon_m))

    all_models = [*nested_models, *outer_models]
    if not all_models:
        raise ValueError("Missing GenAI model attribute")
    anchor_label, anchor_raw, anchor_canon = all_models[0]
    for label, raw_m, canon_m in all_models[1:]:
        if canon_m != anchor_canon:
            raise ValueError(
                f"GenAI model mismatch between {anchor_label}={anchor_canon!r} "
                f"and {label}={canon_m!r}"
            )
        if (
            raw_m != GENAI_OTHER_MODEL_BUCKET
            and anchor_raw != GENAI_OTHER_MODEL_BUCKET
            and raw_m != anchor_raw
        ):
            raise ValueError(
                f"GenAI raw model mismatch between {anchor_label}={anchor_raw!r} "
                f"and {label}={raw_m!r}"
            )

    # Operation name agreement
    op_sources = [
        str(val).strip().lower()
        for val in (rec.get("operation_name"), raw_attrs.get("gen_ai.operation.name"))
        if val is not None
    ]
    operation_name = op_sources[0] if op_sources else "chat"
    if any(op != operation_name for op in op_sources):
        raise ValueError(f"GenAI operation_name mismatch: {op_sources!r}")
    if operation_name not in _GENAI_ALLOWED_OPERATIONS:
        raise ValueError(f"Unsupported GenAI operation attribute: {operation_name!r}")

    # Execution mode agreement with nested is_batch / is_stream
    mode_sources: list[str] = []
    for val in (rec.get("execution_mode"), raw_attrs.get("tier0.genai.execution_mode")):
        if val is not None:
            norm_mode = str(val).strip().lower()
            if norm_mode not in _GENAI_ALLOWED_EXECUTION_MODES:
                raise ValueError(f"Unsupported GenAI execution_mode attribute: {val!r}")
            mode_sources.append(norm_mode)
    if len(set(mode_sources)) > 1:
        raise ValueError(f"GenAI execution_mode mismatch: {mode_sources!r}")

    is_batch_nested = tok_map.get("is_batch")
    if is_batch_nested is not None and not isinstance(is_batch_nested, bool):
        raise ValueError("token_telemetry.is_batch must be a bool")
    if mode_sources:
        execution_mode = mode_sources[0]
    elif is_batch_nested is True:
        execution_mode = "batch"
    elif sr_map.get("is_stream") is True:
        execution_mode = "stream"
    else:
        execution_mode = "sync"

    if is_batch_nested is True and execution_mode != "batch":
        raise ValueError("GenAI execution_mode mismatch: nested is_batch=True requires 'batch'")
    if is_batch_nested is False and execution_mode == "batch":
        raise ValueError("GenAI execution_mode mismatch: 'batch' requires nested is_batch=True")
    if sr_map.get("is_stream") is True and execution_mode != "stream":
        raise ValueError("GenAI execution_mode mismatch: nested is_stream=True requires 'stream'")

    # Provider-specific cache_ttl agreement
    allowed_ttls = _GENAI_ALLOWED_CACHE_TTLS_BY_PROVIDER[provider]
    ttl_sources = [
        str(val).strip()
        for val in (tok_map.get("cache_ttl"), raw_attrs.get("tier0.genai.cache_ttl"))
        if val is not None
    ]
    if len(set(ttl_sources)) > 1:
        raise ValueError(f"GenAI cache_ttl mismatch: {ttl_sources!r}")
    cache_ttl = ttl_sources[0] if ttl_sources else _GENAI_DEFAULT_CACHE_TTLS[provider]
    if cache_ttl not in allowed_ttls:
        raise ValueError(
            f"Unsupported cache_ttl {cache_ttl!r} for provider {provider!r} "
            f"(expected {sorted(allowed_ttls)})"
        )

    # Workload agreement
    wl_sources = [
        str(val).strip().lower()
        for val in (rec.get("workload"), raw_attrs.get("tier0.genai.workload"))
        if val is not None
    ]
    if len(set(wl_sources)) > 1:
        raise ValueError(f"GenAI workload mismatch: {wl_sources!r}")
    workload = wl_sources[0] if wl_sources else "unspecified"
    if workload not in _GENAI_ALLOWED_WORKLOADS:
        raise ValueError(f"Unsupported GenAI workload attribute: {workload!r}")

    return {
        "gen_ai.provider.name": _GENAI_OTEL_NAMES[provider],
        "gen_ai.system": _GENAI_OTEL_NAMES[provider],
        "gen_ai.operation.name": operation_name,
        "gen_ai.request.model": anchor_canon,
        "tier0.genai.execution_mode": execution_mode,
        "tier0.genai.cache_ttl": cache_ttl,
        "tier0.genai.workload": workload,
    }


def _validate_genai_batch_lifecycle_entry(entry: Any) -> tuple[dict[str, str], Mapping[str, Any]]:
    bl_map = _coerce_genai_record_dict(entry)
    provider = str(bl_map.get("provider") or "").strip().lower()
    if provider not in _GENAI_ALLOWED_PROVIDERS:
        raise ValueError(f"Unsupported batch lifecycle provider: {provider!r}")
    _, canon_model = _canonicalize_genai_model_label(bl_map.get("model"), provider=provider)
    operation_name = str(bl_map.get("operation_name") or "chat").strip().lower()
    if operation_name not in _GENAI_ALLOWED_OPERATIONS:
        raise ValueError(f"Unsupported batch lifecycle operation_name: {operation_name!r}")
    allowed_ttls = _GENAI_ALLOWED_CACHE_TTLS_BY_PROVIDER[provider]
    cache_ttl = str(bl_map.get("cache_ttl") or _GENAI_DEFAULT_CACHE_TTLS[provider]).strip()
    if cache_ttl not in allowed_ttls:
        raise ValueError(f"Unsupported batch lifecycle cache_ttl {cache_ttl!r} for {provider!r}")
    workload = str(bl_map.get("workload") or "unspecified").strip().lower()
    if workload not in _GENAI_ALLOWED_WORKLOADS:
        raise ValueError(f"Unsupported batch lifecycle workload: {workload!r}")
    base_attrs = {
        "gen_ai.provider.name": _GENAI_OTEL_NAMES[provider],
        "gen_ai.system": _GENAI_OTEL_NAMES[provider],
        "gen_ai.operation.name": operation_name,
        "gen_ai.request.model": canon_model,
        "tier0.genai.execution_mode": "batch",
        "tier0.genai.cache_ttl": cache_ttl,
        "tier0.genai.workload": workload,
    }
    return base_attrs, bl_map


def _parse_receipt_iso_utc(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    iso = f"{s[:-1]}+00:00" if s.endswith(("Z", "z")) else s
    try:
        dt_obj = datetime.fromisoformat(iso)
    except ValueError:
        return None
    if dt_obj.tzinfo is None or dt_obj.utcoffset() is None:
        return None
    ts = dt_obj.timestamp()
    return ts if math.isfinite(ts) and ts >= 0.0 else None


def _compute_genai_receipt_digest(
    observations: Sequence[Any],
    batch_lifecycles: Sequence[Any],
    *,
    schema_version: str,
    source_id: str,
    source_kind: str,
    provider_event_at_utc: str | None,
    source_generated_at_utc: str,
    published_at_utc: str,
) -> str:
    canonical = json.dumps(
        {
            "schema_version": schema_version,
            "source_id": source_id,
            "source_kind": source_kind,
            "provider_event_at_utc": provider_event_at_utc,
            "source_generated_at_utc": source_generated_at_utc,
            "published_at_utc": published_at_utc,
            "observations": list(observations),
            "batch_lifecycles": list(batch_lifecycles),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_genai_token_arithmetic(base_attrs: Mapping[str, str], rec: Mapping[str, Any]) -> None:
    """Fail closed when measured provider token totals disagree with observed components."""
    tok = rec.get("token_telemetry")
    if tok is None:
        return
    if not isinstance(tok, Mapping):
        raise ValueError("token_telemetry must be a mapping or None")
    if tok.get("usage_measured") is not True:
        return

    def _require_non_neg_int(val: Any, name: str) -> int:
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"Invalid measured token field {name}: {val!r}")
        return val

    def _opt_strict_non_neg_int(val: Any, name: str) -> int | None:
        if val is None:
            return None
        return _require_non_neg_int(val, name)

    total_in = _require_non_neg_int(tok.get("total_input_tokens"), "total_input_tokens")
    _require_non_neg_int(tok.get("output_tokens"), "output_tokens")

    uncached_in = _opt_strict_non_neg_int(tok.get("uncached_input_tokens"), "uncached_input_tokens")
    cache_create = _opt_strict_non_neg_int(
        tok.get("cache_creation_input_tokens"), "cache_creation_input_tokens"
    )
    cache_read = _opt_strict_non_neg_int(
        tok.get("cache_read_input_tokens"), "cache_read_input_tokens"
    )
    write_1h = _opt_strict_non_neg_int(
        tok.get("cache_creation_1h_input_tokens"), "cache_creation_1h_input_tokens"
    )
    write_5m = _opt_strict_non_neg_int(
        tok.get("cache_creation_5m_input_tokens"), "cache_creation_5m_input_tokens"
    )

    present_parts = [v for v in (uncached_in, cache_create, cache_read) if v is not None]
    if sum(present_parts) > total_in:
        raise ValueError(
            f"Inconsistent token arithmetic: component sum ({sum(present_parts)}) "
            f"exceeds total_input_tokens ({total_in})"
        )

    provider = base_attrs["gen_ai.provider.name"]
    if provider == "anthropic":
        if uncached_in is not None and cache_create is not None and cache_read is not None:
            expected_total = uncached_in + cache_create + cache_read
            if total_in != expected_total:
                raise ValueError(
                    f"Inconsistent Anthropic token arithmetic: total_input_tokens ({total_in}) "
                    f"!= uncached+cache_creation+cache_read ({expected_total})"
                )
        if (
            cache_create is not None
            and write_1h is not None
            and write_5m is not None
            and cache_create != write_1h + write_5m
        ):
            raise ValueError(
                f"Inconsistent Anthropic cache_creation breakdown: {cache_create} "
                f"!= {write_1h} + {write_5m}"
            )
    elif (
        provider in {"openai", "gcp.gemini"} and uncached_in is not None and cache_read is not None
    ):
        expected_total = uncached_in + (cache_create or 0) + cache_read
        if total_in != expected_total:
            raise ValueError(
                f"Inconsistent {provider} token arithmetic: total_input_tokens ({total_in}) "
                f"!= uncached+cache_creation+cache_read ({expected_total})"
            )


def _load_genai_meter_receipt(manifest_dir: Path) -> Any:
    path = manifest_dir / GENAI_METER_RECEIPT_FILENAME
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"_corrupt_json": True}


def validate_genai_meter_receipt(
    raw_receipt: Any,
    *,
    now_utc: datetime | None = None,
    consumer_max_age_seconds: float = DEFAULT_GENAI_RECEIPT_MAX_AGE_SECONDS,
    expected_source_ids: frozenset[str] = _GENAI_ALLOWED_RECEIPT_SOURCE_IDS,
    expected_content_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate versioned GenAI meter receipt identity, bound SHA-256, consumer TTL, & payloads."""
    if raw_receipt is None:
        return {
            "status": "unavailable",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "receipt_absent",
        }
    if not isinstance(raw_receipt, Mapping):
        return {
            "status": "legacy",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "legacy_non_mapping_input",
        }
    if raw_receipt.get("_corrupt_json") is True:
        return {
            "status": "corrupt",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "corrupt_json",
        }
    if raw_receipt.get("_missing_genai_section") is True:
        return {
            "status": "legacy",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "legacy_manifest_missing_genai_section",
        }
    if (
        raw_receipt.get("receipt_status") == "unavailable"
        and raw_receipt.get("source_present") is False
    ):
        return {
            "status": "unavailable",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "receipt_absent",
        }
    if raw_receipt.get("schema_version") != GENAI_METER_RECEIPT_SCHEMA:
        return {
            "status": "legacy",
            "observations": [],
            "batch_lifecycles": [],
            "reason": f"unsupported_schema:{raw_receipt.get('schema_version')!r}",
        }

    source_id = raw_receipt.get("source_id")
    source_kind = raw_receipt.get("source_kind")
    if (
        not isinstance(source_id, str)
        or source_id not in expected_source_ids
        or not isinstance(source_kind, str)
        or source_kind not in _GENAI_ALLOWED_RECEIPT_SOURCE_KINDS
    ):
        return {
            "status": "identity_mismatch",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "disallowed_or_missing_source_identity",
        }

    raw_obs = raw_receipt.get("observations")
    raw_batches = raw_receipt.get("batch_lifecycles")
    if not isinstance(raw_obs, list) or not isinstance(raw_batches, list):
        return {
            "status": "legacy",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "invalid_payload_container_shape",
        }

    raw_src_iso = raw_receipt.get("source_generated_at_utc")
    raw_pub_iso = raw_receipt.get("published_at_utc")
    raw_prov_iso = raw_receipt.get("provider_event_at_utc")
    if not isinstance(raw_src_iso, str) or not isinstance(raw_pub_iso, str):
        return {
            "status": "stale",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "missing_attested_source_or_published_clock",
        }
    if raw_prov_iso is not None and not isinstance(raw_prov_iso, str):
        return {
            "status": "stale",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "invalid_provider_event_clock_type",
        }

    claimed_sha = raw_receipt.get("content_sha256")
    if not isinstance(claimed_sha, str) or not _GENAI_SHA256_RE.match(claimed_sha):
        return {
            "status": "digest_mismatch",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "missing_or_malformed_content_sha256",
        }
    try:
        actual_sha = _compute_genai_receipt_digest(
            raw_obs,
            raw_batches,
            schema_version=GENAI_METER_RECEIPT_SCHEMA,
            source_id=source_id,
            source_kind=source_kind,
            provider_event_at_utc=raw_prov_iso,
            source_generated_at_utc=raw_src_iso,
            published_at_utc=raw_pub_iso,
        )
    except (TypeError, ValueError):
        return {
            "status": "digest_mismatch",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "unserializable_payload",
        }
    if actual_sha != claimed_sha:
        return {
            "status": "digest_mismatch",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "content_sha256_mismatch",
        }
    if expected_content_sha256 is not None and claimed_sha != expected_content_sha256:
        return {
            "status": "digest_mismatch",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "expected_content_sha256_mismatch",
        }

    # Consumer-controlled freshness ceiling: a receipt can only tighten, never extend TTL
    if (
        isinstance(consumer_max_age_seconds, bool)
        or not isinstance(consumer_max_age_seconds, (int, float))
        or not math.isfinite(float(consumer_max_age_seconds))
        or float(consumer_max_age_seconds) <= 0.0
    ):
        return {
            "status": "stale",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "invalid_consumer_max_age_seconds",
        }
    consumer_cap_s = float(consumer_max_age_seconds)

    raw_max_age = raw_receipt.get("max_age_seconds")
    if isinstance(raw_max_age, bool) or not isinstance(raw_max_age, (int, float)):
        return {
            "status": "stale",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "invalid_max_age_seconds",
        }
    receipt_max_age_s = float(raw_max_age)
    if not math.isfinite(receipt_max_age_s) or receipt_max_age_s <= 0.0:
        return {
            "status": "stale",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "non_positive_max_age_seconds",
        }
    effective_max_age_s = min(consumer_cap_s, receipt_max_age_s)

    src_ts = _parse_receipt_iso_utc(raw_src_iso)
    pub_ts = _parse_receipt_iso_utc(raw_pub_iso)
    prov_ts = _parse_receipt_iso_utc(raw_prov_iso) if raw_prov_iso is not None else None
    if (
        src_ts is None
        or pub_ts is None
        or (raw_prov_iso is not None and prov_ts is None)
        or pub_ts < src_ts
        or (prov_ts is not None and src_ts < prov_ts)
    ):
        return {
            "status": "stale",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "invalid_or_inverted_receipt_clocks",
        }
    now_dt = now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)
    now_ts = now_dt.timestamp()
    clocks_to_check = [src_ts, pub_ts]
    if prov_ts is not None:
        clocks_to_check.append(prov_ts)
    if any(
        (now_ts - ts) > effective_max_age_s or (ts - now_ts) > _GENAI_MAX_FUTURE_CLOCK_SKEW_S
        for ts in clocks_to_check
    ):
        return {
            "status": "stale",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "receipt_exceeds_consumer_max_age_or_clock_skew",
        }

    # Pre-validate all observations (attributes + token arithmetic) & batch lifecycles fail-closed
    validated_obs: list[tuple[dict[str, str], Mapping[str, Any]]] = []
    validated_batches: list[tuple[dict[str, str], Mapping[str, Any]]] = []
    try:
        for item in raw_obs:
            rec = _coerce_genai_record_dict(item)
            base_attrs = _validate_genai_base_attributes(rec)
            _validate_genai_token_arithmetic(base_attrs, rec)
            validated_obs.append((base_attrs, rec))
        for bl_entry in raw_batches:
            validated_batches.append(_validate_genai_batch_lifecycle_entry(bl_entry))
    except ValueError as exc:
        return {
            "status": "invalid_observation",
            "observations": [],
            "batch_lifecycles": [],
            "reason": str(exc),
        }

    if not validated_obs and not validated_batches:
        return {
            "status": "verified_empty",
            "observations": [],
            "batch_lifecycles": [],
            "reason": "verified_empty_receipt",
        }

    return {
        "status": "valid",
        "observations": validated_obs,
        "batch_lifecycles": validated_batches,
        "reason": "ok",
    }


def _non_neg_int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    return None


def _non_neg_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        val = float(value)
        if math.isfinite(val) and val >= 0.0:
            return val
    return None


def _batch_dedup_fingerprint(base_attrs: Mapping[str, str], bl_map: Mapping[str, Any]) -> str:
    raw_key = bl_map.get("batch_dedup_key")
    if isinstance(raw_key, str) and raw_key.strip():
        return f"key:{raw_key.strip()}"
    return (
        f"{base_attrs['gen_ai.provider.name']}|{base_attrs['gen_ai.request.model']}|"
        f"{bl_map.get('terminal_status')}|{bl_map.get('submitted_at_epoch_s')}|"
        f"{bl_map.get('terminal_at_epoch_s')}|{bl_map.get('submission_to_terminal_duration_s')}"
    )


def _record_bounded_dedup_key(store: OrderedDict[str, None], key: str) -> None:
    if key in store:
        store.move_to_end(key)
        return
    store[key] = None
    while len(store) > _GENAI_DEDUP_MAX_KEYS:
        store.popitem(last=False)


def _load_persisted_genai_dedup_state(
    state_path: Path | None,
    scope: str,
) -> tuple[OrderedDict[str, None], OrderedDict[str, None]]:
    obs_keys: OrderedDict[str, None] = OrderedDict()
    batch_keys: OrderedDict[str, None] = OrderedDict()
    if state_path is None or not state_path.is_file():
        return obs_keys, batch_keys
    raw = _read_json_safe(state_path)
    if raw.get("schema_version") != _GENAI_DEDUP_STATE_SCHEMA:
        return obs_keys, batch_keys
    scopes = raw.get("scopes")
    if not isinstance(scopes, Mapping):
        return obs_keys, batch_keys
    scope_doc = scopes.get(scope)
    if not isinstance(scope_doc, Mapping):
        return obs_keys, batch_keys
    for k in scope_doc.get("observation_keys") or ():
        if isinstance(k, str) and k:
            _record_bounded_dedup_key(obs_keys, k)
    for k in scope_doc.get("batch_keys") or ():
        if isinstance(k, str) and k:
            _record_bounded_dedup_key(batch_keys, k)
    return obs_keys, batch_keys


def _save_persisted_genai_dedup_state(
    state_path: Path,
    scope: str,
    obs_keys: OrderedDict[str, None],
    batch_keys: OrderedDict[str, None],
) -> None:
    raw = _read_json_safe(state_path) if state_path.is_file() else {}
    scopes_raw = raw.get("scopes")
    scopes: dict[str, Any] = dict(scopes_raw) if isinstance(scopes_raw, Mapping) else {}
    scopes[scope] = {
        "observation_keys": list(obs_keys.keys())[-_GENAI_DEDUP_MAX_KEYS:],
        "batch_keys": list(batch_keys.keys())[-_GENAI_DEDUP_MAX_KEYS:],
    }
    state_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(
        state_path,
        {
            "schema_version": _GENAI_DEDUP_STATE_SCHEMA,
            "scopes": scopes,
        },
    )


def _genai_observation_dedup_key(rec: Mapping[str, Any], *, receipt_digest: str, index: int) -> str:
    raw_obs_id = rec.get("observation_id")
    if isinstance(raw_obs_id, str) and raw_obs_id.strip():
        return f"obs:{raw_obs_id.strip()}"
    return f"receipt:{receipt_digest}:obs:{index}"


def _emit_genai_otel_receipt(
    raw_receipt: Any,
    meter: Any,
    *,
    now_utc: datetime | None = None,
    consumer_max_age_seconds: float = DEFAULT_GENAI_RECEIPT_MAX_AGE_SECONDS,
    expected_source_ids: frozenset[str] = _GENAI_ALLOWED_RECEIPT_SOURCE_IDS,
    expected_content_sha256: str | None = None,
    dedup_state_path: Path | None = None,
    dedup_scope: str = "default",
) -> dict[str, Any]:
    """Validate & emit pinned OTel GenAI meters with quarantine & cross-tick deduplication."""
    c_receipt_status = meter.create_counter(
        "tier0.genai.receipt.status",
        unit="{receipt}",
        description="Versioned GenAI meter receipt verification and freshness status.",
    )
    c_absent = meter.create_counter(
        "tier0.genai.observation.absent",
        unit="{observation}",
        description="Explicit count of absent/unmeasured GenAI meter observations.",
    )

    validation = validate_genai_meter_receipt(
        raw_receipt,
        now_utc=now_utc,
        consumer_max_age_seconds=consumer_max_age_seconds,
        expected_source_ids=expected_source_ids,
        expected_content_sha256=expected_content_sha256,
    )
    status = str(validation["status"])
    c_receipt_status.add(1, {"tier0.genai.receipt_status": status})

    if status == "verified_empty":
        return {
            "receipt_status": status,
            "receipt_reason": validation["reason"],
            "records_processed": 0,
            "batch_lifecycles_processed": 0,
            "measured_points": 0,
            "absent_observations": 0,
            "deduplicated_observations": 0,
            "deduplicated_batch_lifecycles": 0,
        }

    if status != "valid":
        c_absent.add(
            1,
            {
                "tier0.genai.meter": "receipt",
                "tier0.genai.absent_reason": status,
            },
        )
        return {
            "receipt_status": status,
            "receipt_reason": validation["reason"],
            "records_processed": 0,
            "batch_lifecycles_processed": 0,
            "measured_points": 0,
            "absent_observations": 1,
            "deduplicated_observations": 0,
            "deduplicated_batch_lifecycles": 0,
        }

    h_tokens = meter.create_histogram(
        "gen_ai.client.token.usage",
        unit="{token}",
        description="Number of input and output tokens used.",
    )
    h_cache_tokens = meter.create_histogram(
        "tier0.genai.client.cache_token.usage",
        unit="{token}",
        description="Prompt-cache breakdown of input tokens (uncached/creation/read).",
    )
    h_op_duration = meter.create_histogram(
        "gen_ai.client.operation.duration",
        unit="s",
        description="GenAI operation duration (including batch submission-to-terminal).",
    )
    h_ttfc = meter.create_histogram(
        "gen_ai.client.operation.time_to_first_chunk",
        unit="s",
        description="Time to receive the first chunk in a streaming GenAI response.",
    )
    h_tpoch = meter.create_histogram(
        "gen_ai.client.operation.time_per_output_chunk",
        unit="s",
        description="Inter-chunk elapsed time for streaming GenAI chunks after the first.",
    )
    h_server_tpot = meter.create_histogram(
        "gen_ai.server.time_per_output_token",
        unit="s",
        description="Time per output token generated after the first token.",
    )
    h_stream_rate = meter.create_histogram(
        "tier0.genai.stream.output_token_rate",
        unit="{token}/s",
        description="Independently observed streaming output token generation rate.",
    )

    records_processed = 0
    batch_lifecycles_processed = 0
    measured_points = 0
    absent_observations = 0
    deduplicated_observations = 0
    deduplicated_batch_lifecycles = 0
    receipt_digest = str(raw_receipt.get("content_sha256") or "")

    with _GENAI_DEDUP_LOCK:
        try:
            meter_obs_seen = _GENAI_EMITTED_OBS_BY_METER.setdefault(meter, OrderedDict())
            meter_batch_seen = _GENAI_EMITTED_BATCH_BY_METER.setdefault(meter, OrderedDict())
        except TypeError:
            meter_obs_seen = OrderedDict()
            meter_batch_seen = OrderedDict()
        persisted_obs_seen, persisted_batch_seen = _load_persisted_genai_dedup_state(
            dedup_state_path, dedup_scope
        )
        persisted_dirty = False
        seen_batch_keys: set[str] = set()

        def _record_batch_lifecycle_once(
            base_attrs: Mapping[str, str], bl_map: Mapping[str, Any]
        ) -> None:
            nonlocal batch_lifecycles_processed, measured_points, absent_observations
            nonlocal deduplicated_batch_lifecycles, persisted_dirty
            fp = _batch_dedup_fingerprint(base_attrs, bl_map)
            if fp in seen_batch_keys:
                return
            seen_batch_keys.add(fp)
            if fp in meter_batch_seen or fp in persisted_batch_seen:
                deduplicated_batch_lifecycles += 1
                return
            _record_bounded_dedup_key(meter_batch_seen, fp)
            if dedup_state_path is not None:
                _record_bounded_dedup_key(persisted_batch_seen, fp)
                persisted_dirty = True
            batch_lifecycles_processed += 1

            dur_measured = bl_map.get("duration_measured") is True
            dur_s = _non_neg_float_or_none(bl_map.get("submission_to_terminal_duration_s"))
            term_status = str(bl_map.get("terminal_status") or "").strip().lower()
            if (
                dur_measured
                and dur_s is not None
                and term_status in _GENAI_ALLOWED_BATCH_TERMINAL_STATUSES
            ):
                h_op_duration.record(
                    dur_s,
                    {**base_attrs, "tier0.genai.batch.terminal_status": term_status},
                )
                measured_points += 1
            else:
                raw_reason = str(bl_map.get("absent_reason") or "").strip().lower()
                reason = (
                    raw_reason
                    if raw_reason in _GENAI_ALLOWED_ABSENT_REASONS
                    else "missing_terminal_at"
                )
                c_absent.add(
                    1,
                    {
                        **base_attrs,
                        "tier0.genai.meter": "batch_duration",
                        "tier0.genai.absent_reason": reason,
                    },
                )
                absent_observations += 1

        for base_attrs, bl_map in validation["batch_lifecycles"]:
            _record_batch_lifecycle_once(base_attrs, bl_map)

        for idx, (base_attrs, rec) in enumerate(validation["observations"]):
            obs_key = _genai_observation_dedup_key(rec, receipt_digest=receipt_digest, index=idx)
            if obs_key in meter_obs_seen or obs_key in persisted_obs_seen:
                deduplicated_observations += 1
                continue
            _record_bounded_dedup_key(meter_obs_seen, obs_key)
            if dedup_state_path is not None:
                _record_bounded_dedup_key(persisted_obs_seen, obs_key)
                persisted_dirty = True

            exec_mode = base_attrs["tier0.genai.execution_mode"]
            records_processed += 1

            # 1. Provider token usage (genuine 0 emitted; absent cache fields omitted, never 0)
            tok = rec.get("token_telemetry")
            tok_map = tok if isinstance(tok, Mapping) else {}
            usage_measured = tok_map.get("usage_measured") is True
            total_in = _non_neg_int_or_none(tok_map.get("total_input_tokens"))
            out_tok = _non_neg_int_or_none(tok_map.get("output_tokens"))
            if usage_measured and total_in is not None and out_tok is not None:
                h_tokens.record(total_in, {**base_attrs, "gen_ai.token.type": "input"})
                h_tokens.record(out_tok, {**base_attrs, "gen_ai.token.type": "output"})
                measured_points += 2
                for field_name, cache_type in (
                    ("uncached_input_tokens", "uncached_input"),
                    ("cache_creation_input_tokens", "cache_creation"),
                    ("cache_read_input_tokens", "cache_read"),
                ):
                    c_val = _non_neg_int_or_none(tok_map.get(field_name))
                    if c_val is not None:
                        h_cache_tokens.record(
                            c_val, {**base_attrs, "tier0.genai.cache_token.type": cache_type}
                        )
                        measured_points += 1
            else:
                c_absent.add(
                    1,
                    {
                        **base_attrs,
                        "tier0.genai.meter": "token_usage",
                        "tier0.genai.absent_reason": "missing_provider_usage",
                    },
                )
                absent_observations += 1

            # 2. Inline batch lifecycle (deduplicated strictly by batch key so multi-member == 1)
            batch_lc = rec.get("batch_lifecycle")
            if isinstance(batch_lc, Mapping):
                _record_batch_lifecycle_once(base_attrs, batch_lc)

            # 3. Independently observed streaming token rate (client arrival != server clock)
            stream_obs = rec.get("streaming_rate")
            if stream_obs is not None or exec_mode == "stream":
                sr_map = stream_obs if isinstance(stream_obs, Mapping) else {}
                ttfc_s = _non_neg_float_or_none(sr_map.get("time_to_first_chunk_s"))
                if ttfc_s is not None:
                    h_ttfc.record(ttfc_s, base_attrs)
                    measured_points += 1
                raw_chunks = sr_map.get("inter_chunk_latencies_s")
                if isinstance(raw_chunks, Sequence) and not isinstance(
                    raw_chunks, (str, bytes, bytearray)
                ):
                    for raw_dt in raw_chunks:
                        dt_val = _non_neg_float_or_none(raw_dt)
                        if dt_val is not None:
                            h_tpoch.record(dt_val, base_attrs)
                            measured_points += 1

                rate_measured = sr_map.get("rate_measured") is True
                tps = _non_neg_float_or_none(sr_map.get("output_tokens_per_second"))
                first_chunk_toks = _non_neg_int_or_none(sr_map.get("first_chunk_output_tokens"))
                if (
                    rate_measured
                    and tps is not None
                    and tps > 0.0
                    and first_chunk_toks is not None
                    and first_chunk_toks >= 1
                ):
                    h_stream_rate.record(tps, base_attrs)
                    measured_points += 1
                else:
                    raw_reason = str(sr_map.get("absent_reason") or "").strip().lower()
                    reason = (
                        raw_reason
                        if raw_reason in _GENAI_ALLOWED_ABSENT_REASONS
                        else "missing_stream_timestamps"
                    )
                    c_absent.add(
                        1,
                        {
                            **base_attrs,
                            "tier0.genai.meter": "streaming_token_rate",
                            "tier0.genai.absent_reason": reason,
                        },
                    )
                    absent_observations += 1

                # Emit gen_ai.server.time_per_output_token ONLY with server_clock provenance
                if sr_map.get("timing_source") == "server_clock":
                    server_tpot = _non_neg_float_or_none(
                        sr_map.get("server_time_per_output_token_s")
                    )
                    if server_tpot is not None and server_tpot > 0.0:
                        h_server_tpot.record(server_tpot, base_attrs)
                        measured_points += 1

        if dedup_state_path is not None and persisted_dirty:
            _save_persisted_genai_dedup_state(
                dedup_state_path,
                dedup_scope,
                persisted_obs_seen,
                persisted_batch_seen,
            )

    return {
        "receipt_status": status,
        "receipt_reason": validation["reason"],
        "records_processed": records_processed,
        "batch_lifecycles_processed": batch_lifecycles_processed,
        "measured_points": measured_points,
        "absent_observations": absent_observations,
        "deduplicated_observations": deduplicated_observations,
        "deduplicated_batch_lifecycles": deduplicated_batch_lifecycles,
    }


def record_genai_otel_metrics(
    receipt: Any,
    *,
    otlp_endpoint: str | None = None,
    meter_provider: MeterProvider | None = None,
    now_utc: datetime | None = None,
    consumer_max_age_seconds: float = DEFAULT_GENAI_RECEIPT_MAX_AGE_SECONDS,
    expected_source_ids: frozenset[str] = _GENAI_ALLOWED_RECEIPT_SOURCE_IDS,
    expected_content_sha256: str | None = None,
    genai_dedup_state_path: Path | None = None,
) -> dict[str, Any]:
    """Validate & emit a versioned Item 500 GenAI receipt via the existing OTel/OTLP emitter."""
    in_memory_reader = InMemoryMetricReader()
    readers: list[MetricReader] = [in_memory_reader]
    otlp_exported = False
    if otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

        readers.append(PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=otlp_endpoint)))
        otlp_exported = True

    owned_provider = meter_provider is None
    provider = (
        meter_provider
        if meter_provider is not None
        else MeterProvider(
            resource=Resource.create(
                {
                    "service.name": "tier0-paper-farm",
                    "service.instance.id": "noesis-paper-farm",
                    "tier0.paper_only": True,
                }
            ),
            metric_readers=readers,
        )
    )
    try:
        meter = provider.get_meter("tier0_sota.live.performance", version="1.0.0")
        summary = _emit_genai_otel_receipt(
            receipt,
            meter,
            now_utc=now_utc,
            consumer_max_age_seconds=consumer_max_age_seconds,
            expected_source_ids=expected_source_ids,
            expected_content_sha256=resolve_expected_genai_content_sha256(expected_content_sha256),
            dedup_state_path=genai_dedup_state_path,
            dedup_scope=otlp_endpoint or "default",
        )
        recorded_names: list[str] = []
        point_count = 0
        if owned_provider:
            metrics_data = in_memory_reader.get_metrics_data()
            if metrics_data is not None:
                for rm in metrics_data.resource_metrics:
                    for sm in rm.scope_metrics:
                        for metric in sm.metrics:
                            recorded_names.append(metric.name)
                            point_count += len(metric.data.data_points)
    finally:
        if owned_provider:
            provider.shutdown()

    return {
        "semconv_version": OTEL_GENAI_SEMCONV_VERSION,
        "otel_metric_names": sorted(set(recorded_names)),
        "otel_data_points": point_count,
        "otel_otlp_exported": otlp_exported,
        **summary,
    }


def _otel_name_from_prom(prom_name: str, prefix_dot: str, prefix_prom: str) -> str:
    return prefix_dot + prom_name.removeprefix(prefix_prom)


_RULE612_OTEL_LOCK = threading.Lock()
_RULE612_OTEL_SNAPSHOTS: WeakKeyDictionary[Any, dict[tuple[str, str], float]] = WeakKeyDictionary()


def _emit_persymbol_otel_gauges(manifest: dict[str, Any], meter: Any) -> None:
    live_src = manifest.get("live_tier1_telemetry")
    live_positions = live_src.get("open_positions") if isinstance(live_src, dict) else []
    ps_src = manifest.get("persymbol_telemetry")
    ps = ps_src if isinstance(ps_src, dict) else {}

    live_g = {
        key: meter.create_gauge(
            _otel_name_from_prom(prom_name, "tier0.live.position.", "tier0_live_position_"),
            unit="",
        )
        for key, prom_name, _ in _LIVE_POSITION_GAUGE_SPECS
        if key != "rule612_compliant"
    }
    r612_obs: dict[tuple[str, str], float] = {}
    for pos in live_positions or ():
        if not isinstance(pos, dict) or not pos.get("symbol"):
            continue
        sym = str(pos["symbol"]).strip().upper()
        side = str(pos.get("side") or "LONG").strip().upper()
        attrs = {"symbol": sym, "side": side}
        for key, g in live_g.items():
            value = pos.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                g.set(value, attrs)
        r612_val = pos.get("rule612_compliant")
        if isinstance(r612_val, (int, float)) and not isinstance(r612_val, bool):
            r612_obs[(sym, side)] = float(r612_val)

    with _RULE612_OTEL_LOCK:
        need_register = meter not in _RULE612_OTEL_SNAPSHOTS
        _RULE612_OTEL_SNAPSHOTS[meter] = r612_obs
        if need_register:

            def _observe_rule612(_options: Any, m: Any = meter) -> list[Observation]:
                with _RULE612_OTEL_LOCK:
                    snap = dict(_RULE612_OTEL_SNAPSHOTS.get(m, {}))
                return [
                    Observation(val, {"symbol": s, "side": sd}) for (s, sd), val in snap.items()
                ]

            meter.create_observable_gauge(
                "tier0.live.position.rule612_compliant",
                callbacks=[_observe_rule612],
                unit="",
            )

    paper_g = {
        key: meter.create_gauge(
            _otel_name_from_prom(prom_name, "tier0.persymbol.paper.", "tier0_persymbol_paper_"),
            unit="",
        )
        for key, prom_name, _ in _PERSYMBOL_PAPER_GAUGE_SPECS
    }
    for row in ps.get("paper_tca") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        attrs = {"symbol": str(row["symbol"]).strip().upper()}
        for key, g in paper_g.items():
            g.set(float(row.get(key) or 0.0), attrs)

    parity_g = {
        key: meter.create_gauge(
            _otel_name_from_prom(prom_name, "tier0.persymbol.tca.", "tier0_persymbol_tca_"),
            unit="",
        )
        for key, prom_name, _ in _PERSYMBOL_TCA_PARITY_SPECS
    }
    for row in ps.get("tca_parity_strata") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        attrs = {
            "symbol": str(row["symbol"]).strip().upper(),
            "leg": str(row.get("leg") or "COMBINED").strip().upper(),
            "session_bucket": str(row.get("session_bucket") or "RTH").strip().upper(),
        }
        for key, g in parity_g.items():
            g.set(float(row.get(key) or 0.0), attrs)

    sim_g = {
        key: meter.create_gauge(
            _otel_name_from_prom(prom_name, "tier0.persymbol.sim.", "tier0_persymbol_sim_"),
            unit="",
        )
        for key, prom_name, _ in _PERSYMBOL_SIM_GAUGE_SPECS
    }
    for row in ps.get("sim_metrics") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        attrs = {
            "symbol": str(row["symbol"]).strip().upper(),
            "strategy_id": str(row.get("strategy_id") or "UNKNOWN").strip(),
            "leg": str(row.get("leg") or "COMBINED").strip().upper(),
            "regime": str(row.get("regime") or "ALL_PREWALL").strip(),
        }
        for key, g in sim_g.items():
            g.set(float(row.get(key) or 0.0), attrs)

    g_cal = meter.create_gauge("tier0.persymbol.calibrated_min_trailing_pct", unit="")
    for row in ps.get("calibrated_trailing") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        attrs = {
            "symbol": str(row["symbol"]).strip().upper(),
            "session": str(row.get("session") or "RTH").strip().upper(),
        }
        g_cal.set(float(row.get("min_trailing_pct") or 0.0), attrs)


def record_paper_farm_telemetry(
    manifest: dict[str, Any],
    *,
    prom_output_path: Path | None = None,
    otlp_endpoint: str | None = None,
    meter_provider: MeterProvider | None = None,
    now_utc: datetime | None = None,
    genai_max_age_seconds: float | None = None,
    genai_expected_source_ids: frozenset[str] | None = None,
    genai_expected_content_sha256: str | None = None,
    genai_dedup_state_path: Path | None = None,
) -> dict[str, Any]:
    """Emit official Prometheus text exposition + OTel metrics with zero custom HTTP servers."""
    _, prom_text = export_prometheus_metrics(
        manifest, output_path=prom_output_path, now_utc=now_utc
    )
    otel_rep = record_otel_metrics(
        manifest,
        otlp_endpoint=otlp_endpoint,
        meter_provider=meter_provider,
        now_utc=now_utc,
        genai_max_age_seconds=genai_max_age_seconds,
        genai_expected_source_ids=genai_expected_source_ids,
        genai_expected_content_sha256=genai_expected_content_sha256,
        genai_dedup_state_path=genai_dedup_state_path,
    )
    return {
        "paper_only": True,
        "live_execution_enabled": False,
        "custom_http_server": False,
        "prometheus_text": prom_text,
        "prom_output_path": str(prom_output_path) if prom_output_path is not None else None,
        **otel_rep,
    }


def aggregate_paper_farm_performance(
    manifest_dir: Path | None = None,
    *,
    output_path: Path | None = None,
    finos_output_path: Path | None = None,
    duckdb_glob: str | None = None,
    prom_output_path: Path | None = None,
    otlp_endpoint: str | None = None,
    meter_provider: MeterProvider | None = None,
    now_utc: datetime | None = None,
    genai_max_age_seconds: float | None = None,
    genai_expected_source_ids: frozenset[str] | None = None,
    genai_expected_content_sha256: str | None = None,
    genai_dedup_state_path: Path | None = None,
    live_positions: Mapping[str, Any] | None = None,
    live_positions_checked_at_utc: Mapping[str, datetime | str] | None = None,
    flat_anchors: Mapping[str, datetime | str | None] | None = None,
    anchored_exclusions: Sequence[AnchoredFillExclusion] | None = None,
    publication_generation_id: str | None = None,
) -> dict[str, Any]:
    """Aggregate Paper Farm performance manifest, TCA summary, FINOS/OpenBB & telemetry."""
    return PaperPerformanceAggregator(manifest_dir, duckdb_glob=duckdb_glob).aggregate(
        output_path=output_path,
        finos_output_path=finos_output_path,
        prom_output_path=prom_output_path,
        otlp_endpoint=otlp_endpoint,
        meter_provider=meter_provider,
        now_utc=now_utc,
        genai_max_age_seconds=genai_max_age_seconds,
        genai_expected_source_ids=genai_expected_source_ids,
        genai_expected_content_sha256=genai_expected_content_sha256,
        genai_dedup_state_path=genai_dedup_state_path,
        live_positions=live_positions,
        live_positions_checked_at_utc=live_positions_checked_at_utc,
        flat_anchors=flat_anchors,
        anchored_exclusions=anchored_exclusions,
        publication_generation_id=publication_generation_id,
    )


_DEFAULT_CATALYST_FEED_STALENESS: tuple[str, ...] = (
    "ipo_edgar",
    "sec_edgar",
    "fda_openfda",
    "macro_alfred",
    "non_market_policy",
    "earnings_pead",
)


def _resolve_catalyst_schedule_and_factors(
    schedule: Any = None,
    *,
    as_of_ns: int | None = None,
    factors: Sequence[Any] = (),
    research_insights: Sequence[Mapping[str, Any]] = (),
    data_root: Path | None = None,
) -> tuple[Any, tuple[Any, ...], tuple[Mapping[str, Any], ...]]:
    from tier0_sota.catalysts import (
        EFFECTIVE_PREWALL_NS,
        CatalystCategory,
        CatalystScheduleV1,
        PrePlannedCatalystFactorV1,
        assert_catalyst_pit_safe,
        build_catalyst_schedule,
        build_default_pit_catalyst_baseline,
        synthesize_preplanned_catalyst_factor,
    )

    resolved_as_of_ns = (
        schedule.as_of_ns
        if isinstance(schedule, CatalystScheduleV1)
        else (int(as_of_ns) if as_of_ns is not None else EFFECTIVE_PREWALL_NS)
    )
    prewall = schedule.prewall_enforced if isinstance(schedule, CatalystScheduleV1) else True
    assert_catalyst_pit_safe(
        known_at_ns=resolved_as_of_ns,
        as_of_ns=resolved_as_of_ns,
        prewall_enforced=prewall,
        context="build_finos_catalyst_schedule_export",
    )

    resolved_schedule: CatalystScheduleV1 | None = (
        schedule
        if isinstance(schedule, CatalystScheduleV1)
        else (CatalystScheduleV1.model_validate(schedule) if schedule is not None else None)
    )

    if resolved_schedule is None:
        raw_root = (
            Path(data_root)
            if data_root is not None
            else (
                Path(os.environ["TIER0_DATA_ROOT"])
                if os.environ.get("TIER0_DATA_ROOT", "").strip()
                else None
            )
        )
        if raw_root is not None:
            pub_dir = (
                raw_root / "prewall-lake" / "public-tables"
                if (raw_root / "prewall-lake" / "public-tables").is_dir()
                else raw_root / "public-tables"
            )
            if pub_dir.is_dir() and any(
                (pub_dir / fn).is_file()
                for fn in (
                    "ipo_events.parquet",
                    "sec_filings.parquet",
                    "fda_catalysts.parquet",
                    "incentive_calendar.parquet",
                    "alfred_macro_vintages.parquet",
                )
            ):
                from tier0_sota.catalyst_feeds import load_unified_catalyst_schedule

                loaded = load_unified_catalyst_schedule(
                    as_of_ns=resolved_as_of_ns,
                    ipo_events_path=pub_dir / "ipo_events.parquet",
                    sec_filings_path=pub_dir / "sec_filings.parquet",
                    sec_symbols_path=pub_dir / "sec_symbols.parquet",
                    fda_catalysts_path=pub_dir / "fda_catalysts.parquet",
                    incentive_calendar_path=pub_dir / "incentive_calendar.parquet",
                    alfred_vintages_path=pub_dir / "alfred_macro_vintages.parquet",
                    sec_lookback_days=7,
                    allow_network=False,
                    prewall_enforced=True,
                )
                bounded_events: list[Any] = []
                by_cat: dict[CatalystCategory, list[Any]] = {c: [] for c in CatalystCategory}
                for ev in loaded.events:
                    by_cat[ev.category].append(ev)
                for cat_key in CatalystCategory:
                    cat_evs = sorted(
                        by_cat[cat_key],
                        key=lambda item: (
                            -float(item.impact_score),
                            -item.known_at_ns,
                            item.event_id,
                        ),
                    )
                    bounded_events.extend(cat_evs[:16])

                present_cats = {ev.category for ev in bounded_events}
                if present_cats < set(CatalystCategory):
                    base_sched, _, _ = build_default_pit_catalyst_baseline(
                        as_of_ns=resolved_as_of_ns,
                        prewall_enforced=True,
                    )
                    bounded_events.extend(
                        ev for ev in base_sched.events if ev.category not in present_cats
                    )
                resolved_schedule = build_catalyst_schedule(
                    events=bounded_events,
                    as_of_ns=resolved_as_of_ns,
                    prewall_enforced=True,
                )

    default_factors: tuple[PrePlannedCatalystFactorV1, ...] = ()
    default_insights: tuple[Mapping[str, Any], ...] = ()
    if resolved_schedule is None:
        resolved_schedule, default_factors, default_insights = build_default_pit_catalyst_baseline(
            as_of_ns=resolved_as_of_ns,
            prewall_enforced=prewall,
        )

    eff_factors: tuple[Any, ...] = tuple(factors)
    if not eff_factors:
        if default_factors:
            eff_factors = default_factors
        else:
            seen_pairs: list[tuple[str, str]] = []
            for ev in sorted(
                resolved_schedule.events,
                key=lambda item: (-float(item.impact_score), item.event_id),
            ):
                if ev.symbol is not None and not any(s == ev.symbol for s, _ in seen_pairs):
                    seen_pairs.append((ev.symbol, ev.sector))
                    if len(seen_pairs) >= 16:
                        break
            eff_factors = tuple(
                synthesize_preplanned_catalyst_factor(
                    symbol=sym,
                    sector=sec,
                    events=resolved_schedule.events,
                    as_of_ns=resolved_as_of_ns,
                    prewall_enforced=prewall,
                )
                for sym, sec in seen_pairs
            )

    eff_insights: tuple[Mapping[str, Any], ...] = tuple(research_insights)
    if not eff_insights:
        if default_insights:
            eff_insights = default_insights
        elif resolved_schedule.events:
            eff_insights = (
                {
                    "insight_id": f"insight_sched_{resolved_as_of_ns}",
                    "as_of_ns": int(resolved_as_of_ns),
                    "rag_index_name": "tier0-catalyst-intelligence",
                    "models_used": ["deterministic-pit-synthesis"],
                    "confidence": 0.85,
                    "synthesized_brief": (
                        f"Synthesized {len(resolved_schedule.events)} PIT catalysts across "
                        f"{len(resolved_schedule.category_counts)} categories."
                    ),
                    "cited_event_ids": [ev.event_id for ev in resolved_schedule.events],
                    "citation_ids": [cit.citation_id for cit in resolved_schedule.citations],
                },
            )

    return resolved_schedule, eff_factors, eff_insights


def build_finos_catalyst_schedule_export(
    schedule: Any = None,
    *,
    as_of_ns: int | None = None,
    factors: Sequence[Any] = (),
    research_insights: Sequence[Mapping[str, Any]] = (),
    data_root: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Export declarative `tier0.finos-catalyst-schedule.v1` JSON for OpenBB & FINOS."""
    from tier0_sota.catalysts import build_finos_catalyst_schedule_payload

    resolved_schedule, eff_factors, eff_insights = _resolve_catalyst_schedule_and_factors(
        schedule,
        as_of_ns=as_of_ns,
        factors=factors,
        research_insights=research_insights,
        data_root=data_root,
    )
    return build_finos_catalyst_schedule_payload(
        resolved_schedule,
        as_of_ns=resolved_schedule.as_of_ns,
        factors=eff_factors,
        research_insights=eff_insights,
        output_path=output_path,
    )


def build_openbb_catalyst_widget_specs() -> dict[str, dict[str, Any]]:
    """Return declarative OpenBB native widget specs (zero markdown/mermaid/reactflow)."""
    return {
        "tier0_catalyst_timeline_lwc": {
            "widgetId": "tier0_catalyst_timeline_lwc",
            "name": "Catalyst Schedule Interactive Timeline (LWC v5)",
            "description": (
                "Grand HTML SOTA TradingView Lightweight Charts v5 timeline and 6-category PIT "
                "catalyst schedule (IPO, SEC, FDA, Macro, Non-Market, PEAD) with L/S caps."
            ),
            "category": "Tier-0 Catalyst Intelligence",
            "type": "catalyst-timeline",
            "endpoint": "tier0/catalyst-schedule/full",
            "refetchInterval": 30000,
            "gridData": {"w": 40, "h": 18},
        },
        "tier0_catalyst_schedule": {
            "widgetId": "tier0_catalyst_schedule",
            "name": "Catalyst Schedule & Event Intelligence (6 Categories PIT)",
            "description": (
                "Unified point-in-time schedule covering IPO, SEC, FDA, Macro, "
                "Non-Market Policy Incentives, and Earnings/PEAD catalysts."
            ),
            "category": "Tier-0 Catalyst Intelligence",
            "type": "aggrid-table",
            "endpoint": "tier0/catalyst-schedule",
            "refetchInterval": 30000,
            "gridData": {"w": 40, "h": 14},
        },
        "tier0_catalyst_incentive_factors": {
            "widgetId": "tier0_catalyst_incentive_factors",
            "name": "Pre-Planned L/S Auto-Leverage & Trailing Incentive Factors",
            "description": (
                "Bounded Decimal PrePlannedCatalystFactorV1 scores, L/S leverage caps, "
                "binary haircuts, and lossless trailing multipliers."
            ),
            "category": "Tier-0 Catalyst Intelligence",
            "type": "aggrid-table",
            "endpoint": "tier0/catalyst-incentive-factors",
            "refetchInterval": 30000,
            "gridData": {"w": 20, "h": 12},
        },
        "tier0_catalyst_research_insights": {
            "widgetId": "tier0_catalyst_research_insights",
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
            "widgetId": "tier0_catalyst_grafana_iframe",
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
    }


def export_catalyst_prometheus_metrics(
    schedule: Any = None,
    *,
    factors: Sequence[Any] = (),
    feed_staleness_seconds: Mapping[str, float] | None = None,
    registry: CollectorRegistry | None = None,
    output_path: Path | None = None,
) -> str:
    """Emit official prometheus_client text exposition for ADR-0043 catalyst intelligence."""
    reg = registry if registry is not None else CollectorRegistry()
    resolved_schedule, eff_factors, _ = _resolve_catalyst_schedule_and_factors(
        schedule,
        factors=factors,
    )

    g_events = Gauge(
        "tier0_catalyst_events_total",
        "Scheduled point-in-time catalyst events count by category and direction",
        ("category", "direction"),
        registry=reg,
    )
    counts: dict[tuple[str, str], int] = {}
    for ev in resolved_schedule.events:
        key = (ev.category.value, ev.direction.value)
        counts[key] = counts.get(key, 0) + 1
    for (cat_name, direction), count_val in sorted(counts.items()):
        g_events.labels(cat_name, direction).set(float(count_val))

    g_stale = Gauge(
        "tier0_catalyst_feed_staleness_seconds",
        "Age in seconds since last verified point-in-time refresh per catalyst feed",
        ("feed",),
        registry=reg,
    )
    staleness_map = (
        {str(k): float(v) for k, v in feed_staleness_seconds.items()}
        if feed_staleness_seconds is not None
        else {feed_name: 0.0 for feed_name in _DEFAULT_CATALYST_FEED_STALENESS}
    )
    for feed_name, age_secs in sorted(staleness_map.items()):
        g_stale.labels(feed_name).set(age_secs)

    g_cap = Gauge(
        "tier0_catalyst_incentive_leverage_cap",
        "Pre-planned catalyst auto-leverage multiplier cap by symbol and archetype",
        ("symbol", "archetype"),
        registry=reg,
    )
    for fac in eff_factors:
        if isinstance(fac, Mapping):
            sym = str(fac.get("symbol") or "UNKNOWN").strip().upper()
            arch = str(fac.get("archetype_hint") or "NONE").strip().upper()
            cap_val = float(fac.get("auto_leverage_multiplier_cap") or 1.0)
        else:
            sym = str(getattr(fac, "symbol", "UNKNOWN")).strip().upper()
            arch = str(getattr(fac, "archetype_hint", None) or "NONE").strip().upper()
            cap_val = float(getattr(fac, "auto_leverage_multiplier_cap", 1.0))
        g_cap.labels(sym, arch).set(cap_val)

    prom_text = generate_latest(reg).decode("utf-8")
    if output_path is not None:
        _atomic_write_text(output_path, prom_text)
    return prom_text


def _emit_catalyst_otel_gauges(manifest: dict[str, Any], meter: Any) -> None:
    cat_src = manifest.get("catalyst_schedule")
    if isinstance(cat_src, Mapping) and cat_src.get("openbb_rows"):
        rows = [r for r in cat_src.get("openbb_rows", []) if isinstance(r, Mapping)]
        factors = [f for f in cat_src.get("incentive_factors", []) if isinstance(f, Mapping)]
    else:
        resolved_sched, resolved_facs, _ = _resolve_catalyst_schedule_and_factors()
        rows = [
            {
                "category": ev.category.value,
                "direction": ev.direction.value,
            }
            for ev in resolved_sched.events
        ]
        factors = [f.model_dump(mode="json") for f in resolved_facs]

    g_events = meter.create_gauge("tier0.catalyst.events_total", unit="")
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        key = (str(row.get("category") or "UNKNOWN"), str(row.get("direction") or "NEUTRAL"))
        counts[key] = counts.get(key, 0) + 1
    for (cat_name, direction), count_val in sorted(counts.items()):
        g_events.set(float(count_val), {"category": cat_name, "direction": direction})

    g_stale = meter.create_gauge("tier0.catalyst.feed_staleness_seconds", unit="")
    raw_stale = manifest.get("catalyst_feed_staleness_seconds")
    stale_map = (
        {str(k): float(v) for k, v in raw_stale.items()}
        if isinstance(raw_stale, Mapping)
        else {feed_name: 0.0 for feed_name in _DEFAULT_CATALYST_FEED_STALENESS}
    )
    for feed_name, age_secs in sorted(stale_map.items()):
        g_stale.set(age_secs, {"feed": feed_name})

    g_cap = meter.create_gauge("tier0.catalyst.incentive_leverage_cap", unit="")
    for fac in factors:
        g_cap.set(
            float(fac.get("auto_leverage_multiplier_cap") or 1.0),
            {
                "symbol": str(fac.get("symbol") or "UNKNOWN").strip().upper(),
                "archetype": str(fac.get("archetype_hint") or "NONE").strip().upper(),
            },
        )


def _resolve_live_manifest_file(
    manifest_dir: Path, filename: str, live_manifest_dir: Path | None = None
) -> Path:
    if live_manifest_dir is not None:
        return Path(live_manifest_dir) / filename
    local_live = manifest_dir / "live" / "manifests" / filename
    if local_live.is_file():
        return local_live
    return manifest_dir.parent / "live" / "manifests" / filename


def _collect_live_entry_decision_stats(live_duck: Path) -> dict[str, Any]:
    """Read entry decision lifecycle & close_cause breakdown from live DuckDB read-only."""
    out: dict[str, Any] = {
        "present": live_duck.is_file(),
        "total_decisions": 0,
        "open_decisions": 0,
        "closed_decisions": 0,
        "close_causes": {},
        "entry_authorities": {},
    }
    if not live_duck.is_file():
        return out
    with open_bounded_duckdb(live_duck, read_only=True) as conn:
        tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
        if "paper_entry_decisions" not in tables:
            return out
        cols = {
            row[1] for row in conn.execute("PRAGMA table_info('paper_entry_decisions')").fetchall()
        }
        cnt_row = conn.execute(
            "SELECT COUNT(*), "
            "SUM(CASE WHEN closed_at IS NULL THEN 1 ELSE 0 END), "
            "SUM(CASE WHEN closed_at IS NOT NULL THEN 1 ELSE 0 END) "
            "FROM paper_entry_decisions"
        ).fetchone()
        if cnt_row:
            out["total_decisions"] = int(cnt_row[0] or 0)
            out["open_decisions"] = int(cnt_row[1] or 0)
            out["closed_decisions"] = int(cnt_row[2] or 0)
        if "close_cause" in cols:
            causes: dict[str, int] = {}
            for raw_c, n in conn.execute(
                "SELECT coalesce(close_cause, 'NULL'), COUNT(*) "
                "FROM paper_entry_decisions WHERE closed_at IS NOT NULL "
                "GROUP BY 1 ORDER BY 2 DESC, 1 ASC"
            ).fetchall():
                causes[str(raw_c)] = int(n or 0)
            out["close_causes"] = causes
        if "entry_authority" in cols:
            auths: dict[str, int] = {}
            for raw_a, n in conn.execute(
                "SELECT coalesce(entry_authority, 'UNKNOWN'), COUNT(*) "
                "FROM paper_entry_decisions GROUP BY 1 ORDER BY 2 DESC, 1 ASC"
            ).fetchall():
                auths[str(raw_a)] = int(n or 0)
            out["entry_authorities"] = auths
    return out


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _opt_num_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def build_unified_performance_scoreboard(
    manifest_dir: Path,
    *,
    live_perf: Mapping[str, Any] | None = None,
    paper_perf: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Consolidate LIVE, PAPER, prewall SIM, and COMPOUNDING KPIs with fail-closed nulls."""
    p_doc = (
        dict(paper_perf)
        if isinstance(paper_perf, Mapping)
        else _read_json_safe(manifest_dir / "paper_farm_live_performance_manifest.json")
    )
    p_sum = _as_mapping(p_doc.get("summary"))
    p_tca = _as_mapping(p_doc.get("tca_summary"))
    live_t1 = _read_json_safe(manifest_dir / "live_account_tier1_telemetry_manifest.json")
    ibkr_doc = _read_json_safe(manifest_dir / "ibkr_du_4002_live_automation_status.json")

    lp = dict(live_perf) if isinstance(live_perf, Mapping) else {}
    live_sec = {
        "present": bool(lp.get("present") or live_t1),
        "account": "ALPACA_LIVE1",
        "equity_usd": lp.get("equity_usd"),
        "cash_usd": lp.get("cash_usd"),
        "cash_utilization_pct": lp.get("cash_utilization_pct"),
        "buying_power_usd": lp.get("buying_power_usd"),
        "open_positions_count": lp.get("open_positions_count"),
        "unrealized_pl_usd": lp.get("unrealized_pl_usd"),
        "realized_pnl_usd": lp.get("realized_pnl_usd"),
        "roundtrips": lp.get("roundtrips"),
        "win_rate": lp.get("win_rate"),
        "profit_factor": lp.get("profit_factor"),
        "tca_fills_count": lp.get("tca_fills_count"),
        "mean_is_bps": lp.get("mean_is_bps"),
        "unprotected_shares_count": lp.get("unprotected_shares_count"),
        "all_shares_protected": lp.get("all_shares_protected"),
        "broker_ratelimit_limit": lp.get("broker_ratelimit_limit"),
        "broker_ratelimit_remaining": lp.get("broker_ratelimit_remaining"),
        "rpm_governor_mode": lp.get("rpm_governor_mode"),
        "dynamic_confidence_sizing_enabled": lp.get("dynamic_confidence_sizing_enabled"),
        "auto_leverage_high_confidence_enabled": lp.get("auto_leverage_high_confidence_enabled"),
        "pyramid_tranches_executed_total": lp.get("pyramid_tranches_executed_total"),
    }

    p_lanes = _as_mapping(p_doc.get("per_lane"))
    p_cash_vals = [
        _opt_num_float(v.get("cash"))
        for v in p_lanes.values()
        if isinstance(v, Mapping) and _opt_num_float(v.get("cash")) is not None
    ]
    p_eq_vals = [
        _opt_num_float(v.get("equity"))
        for v in p_lanes.values()
        if isinstance(v, Mapping) and _opt_num_float(v.get("equity")) is not None
    ]
    paper_eq_sum = round(sum(v for v in p_eq_vals if v is not None), 2) if p_eq_vals else None
    paper_cash_sum = round(sum(v for v in p_cash_vals if v is not None), 2) if p_cash_vals else None
    paper_util_pct = (
        round(max(0.0, (paper_eq_sum - paper_cash_sum) / paper_eq_sum * 100.0), 2)
        if paper_eq_sum and paper_cash_sum is not None
        else None
    )
    paper_sec = {
        "present": bool(p_doc),
        "generated_at_utc": p_doc.get("generated_at_utc"),
        "execution_status": p_doc.get("execution_status"),
        "combined_equity_usd": paper_eq_sum,
        "cash_utilization_pct": paper_util_pct,
        "unrealized_pl_usd": p_sum.get("unrealized_pnl_usd"),
        "realized_pnl_usd": p_sum.get("realized_pnl_usd"),
        "roundtrips": p_sum.get("roundtrips"),
        "win_rate": p_sum.get("win_rate"),
        "profit_factor": p_sum.get("profit_factor"),
        "tca_fills_count": p_tca.get("tca_fills_count"),
        "mean_is_bps": p_tca.get("mean_is_bps"),
        "active_ready_rpm": p_doc.get("active_ready_rpm"),
        "ibkr_gateway_ready": bool(ibkr_doc.get("ready") is True),
    }

    unified_bt = _read_json_safe(manifest_dir / "unified_sota_backtest_manifest.json")
    sim_cov = _read_json_safe(manifest_dir / "sim_backtest_coverage_manifest.json")
    mtf_play = _read_json_safe(manifest_dir / "prewall_mtf_volume_leverage_playback_study.json")
    em_tune = _read_json_safe(manifest_dir / "early_mover_tuning_manifest.json")
    latest_dossier: dict[str, Any] = {}
    for hname in (
        "h122_prewall_dossier.json",
        "h121_prewall_dossier.json",
        "h120_prewall_dossier.json",
        "h119_prewall_dossier.json",
    ):
        cand = _read_json_safe(manifest_dir / hname)
        if cand:
            latest_dossier = cand
            break
    em_best_raw = em_tune.get("best_trial_number")
    em_best = (
        int(em_best_raw)
        if isinstance(em_best_raw, int) and not isinstance(em_best_raw, bool)
        else None
    )
    sim_sec = {
        "present": bool(unified_bt or sim_cov or mtf_play or em_tune or latest_dossier),
        "prewall_cutoff_iso": (
            unified_bt.get("prewall_cutoff_iso")
            or mtf_play.get("prewall_cutoff_iso")
            or em_tune.get("prewall_cutoff_iso")
            or latest_dossier.get("prewall_cutoff_iso")
        ),
        "unified_backtest_generated_at_utc": unified_bt.get("generated_at_utc"),
        "risk_kernel_sha256_match": (
            unified_bt.get("risk_kernel_sha256_match")
            if unified_bt
            else sim_cov.get("risk_kernel_sha256_match")
        ),
        "sim_coverage_present": bool(sim_cov),
        "mtf_playback_present": bool(mtf_play),
        "mtf_playback_generated_at_utc": mtf_play.get("generated_at_utc"),
        "early_mover_tuning_present": bool(em_tune),
        "early_mover_trials_total": em_tune.get("trials_total"),
        "early_mover_best_trial": em_best,
        "latest_dossier_id": latest_dossier.get("hypothesis_id"),
        "latest_dossier_verdict": latest_dossier.get("verdict"),
        "latest_dossier_per_leg_verdict": latest_dossier.get("per_leg_verdict"),
    }

    comp_doc = _read_json_safe(manifest_dir / "nonstop_compounding_loop_status.json")
    comp_tot = _as_mapping(comp_doc.get("compounding_totals"))
    tca_cal = _read_json_safe(manifest_dir / "tca_calibration_manifest.json")
    fb_doc = _read_json_safe(manifest_dir / "compounding_feedback_policy_manifest.json")
    fb_paper = _as_mapping(fb_doc.get("paper_counterfactual"))
    fb_live = _as_mapping(fb_doc.get("live_counterfactual"))
    comp_sec = {
        "present": bool(comp_doc),
        "completed_at_utc": comp_doc.get("completed_at_utc"),
        "iteration": comp_doc.get("iteration"),
        "overall_verdict": comp_doc.get("overall_verdict"),
        "cycles_completed": comp_tot.get("cycles_completed"),
        "optuna_trials_total": comp_tot.get("optuna_trials_total"),
        "mlflow_runs_logged": comp_tot.get("mlflow_runs_logged"),
        "tca_rows_calibrated": comp_tot.get("tca_rows_calibrated"),
        "xerj_lessons_pushed": comp_tot.get("xerj_lessons_pushed"),
        "risk_kernel_sha256_ok": comp_doc.get("risk_kernel_sha256_ok"),
        "tca_calibration_generated_at_utc": tca_cal.get("generated_at_utc"),
        "compounding_feedback": {
            "present": bool(fb_doc),
            "generated_at_utc": fb_doc.get("generated_at_utc"),
            "quarantined_symbols_count": len(fb_doc.get("quarantined_symbols") or []),
            "stepped_down_symbols_count": len(fb_doc.get("stepped_down_symbols") or []),
            "promoted_symbols_count": len(fb_doc.get("promoted_symbols") or []),
            "quarantined_lane_pairs_count": len(fb_doc.get("quarantined_lane_pairs") or []),
            "paper_avoided_bleed_usd": fb_paper.get("avoided_bleed_usd"),
            "paper_filtered_pf": fb_paper.get("filtered_pf"),
            "live_avoided_bleed_usd": fb_live.get("avoided_bleed_usd"),
            "live_filtered_pf": fb_live.get("filtered_pf"),
        },
    }
    return {
        "live": live_sec,
        "paper": paper_sec,
        "sim": sim_sec,
        "compounding": comp_sec,
    }


def build_live_lane_performance_manifest(
    manifest_dir: Path,
    *,
    live_manifest_dir: Path | None = None,
    paper_perf: Mapping[str, Any] | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Build ``tier0.live-lane-performance-manifest.v1`` cleanly with zero fabrication."""
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    m_dir = Path(manifest_dir)
    live_t1 = _read_json_safe(m_dir / "live_account_tier1_telemetry_manifest.json")
    live_exec = _read_json_safe(
        _resolve_live_manifest_file(m_dir, "paper_farm_execution_status.json", live_manifest_dir)
    )
    live_cov = _read_json_safe(
        _resolve_live_manifest_file(m_dir, "lossless_coverage_manifest.json", live_manifest_dir)
    )
    live_promo = _read_json_safe(
        _resolve_live_manifest_file(m_dir, "live_promotion_state.json", live_manifest_dir)
    )
    live_duck = (
        Path(live_manifest_dir) / "paper_lane_live1.duckdb"
        if live_manifest_dir is not None
        else _resolve_live_lane_duckdb_path(m_dir)
    )
    live_fifo = _collect_live_1share_performance(
        Path(live_manifest_dir)
        if live_manifest_dir is not None
        and (Path(live_manifest_dir) / "paper_lane_live1.duckdb").is_file()
        else m_dir
    )
    if live_manifest_dir is not None and live_duck.is_file():
        duck_counts = _read_duckdb_counts(live_duck, paper_strict=False)
        live_fifo = {
            "present": True,
            "account": "ALPACA_LIVE1",
            "tca_fills_count": int(duck_counts["tca_fills_count"]),
            "mean_is_bps": round(float(_mean_decimal(duck_counts["tca_is_bps"])), 6),
            **compute_fifo_roundtrip_attribution(duck_counts["tca_fill_details"]),
        }
    decision_stats = _collect_live_entry_decision_stats(live_duck)

    acct_map = _as_mapping(live_t1.get("account"))
    equity_usd = _opt_num_float(acct_map.get("equity", live_t1.get("equity")))
    cash_usd = _opt_num_float(acct_map.get("cash", live_t1.get("cash")))
    buying_power_usd = _opt_num_float(acct_map.get("buying_power", live_t1.get("buying_power")))
    positions_raw = live_t1.get("open_positions")
    open_positions = (
        [p for p in positions_raw if isinstance(p, Mapping)]
        if isinstance(positions_raw, list)
        else []
    )
    gross_exposure_usd = round(
        sum(abs(_opt_num_float(p.get("market_value")) or 0.0) for p in open_positions),
        2,
    )
    unrealized_pl_usd = (
        round(sum(_opt_num_float(p.get("unrealized_pl")) or 0.0 for p in open_positions), 2)
        if open_positions
        else 0.0
    )
    idle_cash_usd = round(max(0.0, cash_usd), 2) if cash_usd is not None else None
    cash_util_pct = (
        round(max(0.0, (equity_usd - cash_usd) / equity_usd * 100.0), 2)
        if equity_usd and cash_usd is not None
        else None
    )
    idle_cash_pct = round(max(0.0, 100.0 - cash_util_pct), 2) if cash_util_pct is not None else None

    rb_root = _as_mapping(live_exec.get("rate_budget_live_rpm"))
    rb_exec = _as_mapping(rb_root.get("per_account"))
    rb_live_acct = _as_mapping(rb_exec.get("ALPACA_LIVE1"))
    rb_t1 = _as_mapping(live_t1.get("rate_budget"))
    broker_limit = rb_live_acct.get(
        "observed_broker_ratelimit_limit", rb_t1.get("broker_ratelimit_limit")
    )
    broker_rem = rb_live_acct.get(
        "observed_broker_ratelimit_remaining", rb_t1.get("broker_ratelimit_remaining")
    )
    counters = _as_mapping(rb_live_acct.get("counters"))

    live_summary = {
        "present": bool(live_t1 or live_exec or live_fifo.get("present")),
        "account": "ALPACA_LIVE1",
        "execution_status": live_exec.get("status"),
        "active_session": live_exec.get("active_session") or live_t1.get("active_session"),
        "equity_usd": equity_usd,
        "cash_usd": cash_usd,
        "idle_cash_usd": idle_cash_usd,
        "idle_cash_pct": idle_cash_pct,
        "cash_utilization_pct": cash_util_pct,
        "gross_exposure_usd": gross_exposure_usd,
        "buying_power_usd": buying_power_usd,
        "open_positions_count": (
            len(open_positions)
            if isinstance(positions_raw, list)
            else live_t1.get("live_open_positions_count")
        ),
        "unrealized_pl_usd": unrealized_pl_usd if isinstance(positions_raw, list) else None,
        "realized_pnl_usd": live_fifo.get("realized_pnl_usd"),
        "roundtrips": live_fifo.get("roundtrips"),
        "win_rate": live_fifo.get("win_rate"),
        "profit_factor": live_fifo.get("profit_factor"),
        "tca_fills_count": live_fifo.get("tca_fills_count"),
        "mean_is_bps": live_fifo.get("mean_is_bps"),
        "unprotected_shares_count": live_cov.get("unprotected_shares_count"),
        "all_shares_protected": live_cov.get("all_shares_protected"),
        "broker_ratelimit_limit": broker_limit,
        "broker_ratelimit_remaining": broker_rem,
        "rpm_governor_mode": rb_live_acct.get("rpm_governor_mode"),
        "rate_limit_tier_mismatch": bool(rb_live_acct.get("rate_limit_tier_mismatch")),
        "dynamic_confidence_sizing_enabled": bool(
            live_exec.get("dynamic_confidence_sizing_enabled")
        ),
        "auto_leverage_high_confidence_enabled": bool(
            live_exec.get("auto_leverage_high_confidence_enabled")
        ),
        "pyramid_tranches_executed_total": int(
            live_exec.get("pyramid_tranches_executed_total")
            or counters.get("pyramid_tranches_executed")
            or 0
        ),
    }

    scoreboard = build_unified_performance_scoreboard(
        m_dir, live_perf=live_summary, paper_perf=paper_perf
    )
    return {
        "schema_version": LIVE_LANE_PERFORMANCE_MANIFEST_SCHEMA,
        "generated_at_utc": now.isoformat(),
        "account": "ALPACA_LIVE1",
        "paper_only": False,
        "live_execution_enabled": bool(live_exec.get("live_execution_enabled") is True),
        "unprotected_shares_count": live_cov.get("unprotected_shares_count"),
        "all_shares_protected": live_cov.get("all_shares_protected"),
        "cash_utilization_pct": cash_util_pct,
        "idle_cash_usd": idle_cash_usd,
        "idle_cash_pct": idle_cash_pct,
        "live_summary": live_summary,
        "fifo_attribution": live_fifo,
        "entry_decision_lifecycle": decision_stats,
        "open_positions": open_positions,
        "promotion_state": live_promo,
        "unified_performance_scoreboard": scoreboard,
    }


def write_live_lane_performance_manifest(
    manifest_dir: Path,
    *,
    live_manifest_dir: Path | None = None,
    output_path: Path | None = None,
    paper_perf: Mapping[str, Any] | None = None,
    now_utc: datetime | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Build and atomically write ``live_lane_performance_manifest.json``."""
    m_dir = Path(manifest_dir)
    payload = build_live_lane_performance_manifest(
        m_dir,
        live_manifest_dir=live_manifest_dir,
        paper_perf=paper_perf,
        now_utc=now_utc,
    )
    target = (
        Path(output_path)
        if output_path is not None
        else m_dir / LIVE_LANE_PERFORMANCE_MANIFEST_FILENAME
    )
    _atomic_write_json(target, payload)
    return target, payload
