"""Read-Only SOTA Post-Alert Performance & Whole-Universe Early Meta-Trend Cockpit Data Engine.

Pure-Python, testable, fail-closed data/view builders backing the native Marimo Operate-mode
cockpit (`docker/marimo/post_alert_sota_cockpit.py`):
  1. Early Meta-Trend Universe Ranker (Track 1 Technical Sector/Mid-Large vs Track 2 Small-Cap
     Early Extreme, `POST_INCENTIVE_CHASE_REJECT` badge, strictly post-decision optional MTF).
  2. After-Alert Performance & Compounding Monitor (`TRUE_EARLY_META_TREND` vs
     `POST_INCENTIVE_CHASE_TRAP` vs `FALSE_ALARM_NOISE`, `mature_n / 30` and
     `NYSE sessions / 20` promotion-gate progress via `pandas_market_calendars` NYSE 24x5
     sessions, Optuna WF / CPCV PBO gate status).
  3. Tiered Lossless Symbol Auto-Handle & Safety Telemetry (100% Rule-612 stop/tick/collar
     delegation to immutable `tier0_sota.risk` and `tier0_sota.engine`, zero duplicated math,
     read-only DuckDB lockdown, explicit `PAPER_ONLY / ORDER_ELIGIBLE=False` locks).
  4. Pure-Upstream TV Indicator-to-Layout Manifest & admitted `TradingView/ta/14` +
     `TradingView/RelativeValue/3` parity derived from `tv_indicator_layout_manifest.py` and
     `upstream-map.toml` (#462 Institutional 2-Pane).

Immutable safety invariants:
``paper_only=True``, ``live_execution_enabled=False``, ``semi_auto_confirmed=False``,
``order_eligible=False``, ``mac_broker_ports=0``, zero broker/network calls, zero raw secret
or broker account ID exposure, and verified immutable ``src/tier0_sota/risk.py`` SHA-256.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import hmac
import json
import math
import os
import re
import stat
import sys
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import duckdb
import pandas_market_calendars as mcal
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from tier0_sota import engine as _eng
from tier0_sota import risk as _risk
from tier0_sota.tv import post_alert_performance_monitor as _post_alert_monitor
from tier0_sota.tv import tv_indicator_layout_manifest as _tv_layout

SCHEMA_VERSION: Final[Literal["tier0.tv-post-alert-sota-cockpit.v1"]] = (
    "tier0.tv-post-alert-sota-cockpit.v1"
)
EXPECTED_RISK_KERNEL_SHA256: Final[str] = (
    "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
)

PAPER_ONLY: Final[Literal[True]] = True
LIVE_EXECUTION_ENABLED: Final[Literal[False]] = False
SEMI_AUTO_CONFIRMED: Final[Literal[False]] = False
ORDER_ELIGIBLE: Final[Literal[False]] = False
MAC_BROKER_PORTS: Final[Literal[0]] = 0

TRACK_1_TECHNICAL_SECTOR_MID_LARGE: Final[Literal["TRACK_1_TECHNICAL_SECTOR_MID_LARGE"]] = (
    "TRACK_1_TECHNICAL_SECTOR_MID_LARGE"
)
TRACK_2_SMALL_CAP_EARLY_EXTREME: Final[Literal["TRACK_2_SMALL_CAP_EARLY_EXTREME"]] = (
    "TRACK_2_SMALL_CAP_EARLY_EXTREME"
)
MIN_MATURE_N: Final[int] = 30
MIN_NYSE_SESSIONS: Final[int] = 20

# Institutional liquidity floors aligned with src/tier0_sota/live/scanner.py
TRACK_1_MIN_PRICE_USD: Final[float] = 10.0
TRACK_1_MIN_DOLLAR_VOL_USD: Final[float] = 15_000_000.0
TRACK_1_MAX_SPREAD_BPS: Final[float] = 18.0
DEFAULT_CHASE_DAILY_CHG_PCT: Final[float] = 12.0

_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_ZERO: Final[Decimal] = Decimal("0")
_DEFAULT_NATR_T1: Final[Decimal] = Decimal("0.0150")
_DEFAULT_NATR_T2: Final[Decimal] = Decimal("0.0450")
_MAX_ABS_INT: Final[int] = 1_000_000_000

_SIDE_MAP: Final[dict[str, Literal["LONG", "SHORT"]]] = {
    "BUY": "LONG",
    "LONG": "LONG",
    "SELL": "SHORT",
    "SHORT": "SHORT",
}

_ACCOUNT_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9])(?:ALPACA|IBKR)_[A-Z0-9_]+(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])(?:PA|DU)_?[0-9][0-9A-Z_]{0,14}(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])(?:U|F|I)[0-9]{6,10}(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])(?:AK|PK)[0-9A-Z]{16,28}(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])\d{8,12}(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_ALERT_ID_ACCOUNT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9])(?:ALPACA|IBKR)_[A-Z0-9_]+(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])(?:PA|DU)_?[0-9][0-9A-Z_]{0,14}(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])(?:U|F|I)[0-9]{6,10}(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])(?:AK|PK)[0-9A-Z]{16,28}(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_EMAIL_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# Official TradingView upstream catalog & post-#462 ta/14 status (layout manifest parity)
_OFFICIAL_TV_BUILTINS: Final[tuple[dict[str, str], ...]] = (
    {
        "component": "TradingView/ta/14",
        "kind": "Pine v6 Library",
        "status": "ADMITTED_ACTIVE",
        "license": "MPL-2.0",
        "pane_role": "Companion KAMA/ER + RVOL@Time (relativeVolume) + CVD (requestVolumeDelta)",
        "notes": (
            "Admitted in upstream-map.toml (57 exports); live in "
            f"{_tv_layout.V2_COMPANION_REL_PATH} (#462)"
        ),
    },
    {
        "component": "TradingView/RelativeValue/3",
        "kind": "Pine v6 Library",
        "status": "ADMITTED_ACTIVE",
        "license": "MPL-2.0",
        "pane_role": "Time-of-day cumulative series & averageAtTime normalization",
        "notes": "Admitted in upstream-map.toml (3 exports); active in #462 companion",
    },
    {
        "component": "TradingView/TechnicalRating/3",
        "kind": "Pine v6 Library",
        "status": "ADMITTED_ACTIVE",
        "license": "MPL-2.0",
        "pane_role": "Internal consensus telemetry (calcRatingAll + ratingStatus; non-blocking)",
        "notes": "Data Window / Screener export only (no extra execution lower sub-pane)",
    },
    {
        "component": "PineCoders/Time/5",
        "kind": "Pine v6 Library",
        "status": "ADMITTED_ACTIVE",
        "license": "MPL-2.0",
        "pane_role": "Session & bar-duration timing utilities (zero hand-rolled clocks)",
        "notes": "Admitted in upstream-map.toml; active in #462 companion",
    },
    {
        "component": "STD;VWAP",
        "kind": "Official TV Built-in",
        "status": "NATIVE_PANE_0",
        "license": "TradingView Built-in",
        "pane_role": "Single official Session VWAP + +/-1sigma bands (i_plot_vwap=false)",
        "notes": "Zero duplicate VWAP curves; companion keeps VWAP overlay opt-in off",
    },
    {
        "component": "Session Volume Profile (SVP)",
        "kind": "Official TV Built-in",
        "status": "NATIVE_PANE_0",
        "license": "TradingView Built-in",
        "pane_role": (
            f"Right-aligned auction balance POC/VAH/VAL (<={_tv_layout.MAX_SVP_WIDTH_PCT}% width)"
        ),
        "notes": "Zero custom Pine LOC; complements Python FINRA TRF off-exchange prints",
    },
    {
        "component": "STD;Volume",
        "kind": "Official TV Built-in",
        "status": "NATIVE_PANE_0",
        "license": "TradingView Built-in",
        "pane_role": (
            f"Native bottom volume overlay (<={_tv_layout.MAX_VOLUME_OVERLAY_HEIGHT_PCT}% height)"
        ),
        "notes": (
            "Keeps Pane 0 Candles unobstructed "
            f"(>={_tv_layout.MIN_PRICE_PANE_HEIGHT_PCT}% primary chart height)"
        ),
    },
    {
        "component": "STD;Volume%1Delta",
        "kind": "Official TV Built-in",
        "status": "NATIVE_PANE_1_SOLE_SUBPANE",
        "license": "TradingView Built-in",
        "pane_role": (
            f"Sole allowed execution lower sub-pane (<={_tv_layout.MAX_LOWER_SUBPANES} sub-pane)"
        ),
        "notes": "Leading intrabar buying vs selling delta histogram (#462 2-pane contract)",
    },
    {
        "component": "STD;Relative%1Volume%1at%1Time",
        "kind": "Official TV Built-in",
        "status": "SCREENER_OR_INTERNAL_ONLY",
        "license": "TradingView Built-in",
        "pane_role": "Excluded from execution lower sub-panes (computed via ta/14 relativeVolume)",
        "notes": "Prohibited as extra lower sub-pane under #462 Institutional 2-Pane contract",
    },
    {
        "component": "STD;Technical%1Ratings",
        "kind": "Official TV Built-in",
        "status": "SCREENER_OR_INTERNAL_ONLY",
        "license": "TradingView Built-in",
        "pane_role": "Excluded from execution lower sub-panes (computed via TechnicalRating/3)",
        "notes": "Prohibited as extra lower sub-pane under #462 Institutional 2-Pane contract",
    },
)

_TA14_UPGRADE_DIFF: Final[tuple[dict[str, str], ...]] = (
    {
        "library": "TradingView/ta",
        "current_pin": "v14 (2026-08-04, 57 exports)",
        "target_upgrade": "v14 (ADMITTED_ACTIVE)",
        "delta_summary": (
            "+10 exports vs v10: chandelier/2, er, kama, macd2, pmo, ppo/2, specialK, ulcerIndex"
        ),
        "migration_gate": "ADMITTED_ACTIVE_ON_MAIN",
        "verification_required": (
            f"Merged in #462 ({_tv_layout.V2_COMPANION_REL_PATH}, pine-ci + live TV v3.0)"
        ),
    },
    {
        "library": "TradingView/RelativeValue",
        "current_pin": "v3 (2024-11-26, 3 exports)",
        "target_upgrade": "v3 (ADMITTED_ACTIVE)",
        "delta_summary": "calcCumulativeSeries + averageAtTime for ToD dollar-volume normalization",
        "migration_gate": "ADMITTED_ACTIVE_ON_MAIN",
        "verification_required": "Admitted in upstream-map.toml & verified in #462 companion",
    },
    {
        "library": "PineCoders/Time",
        "current_pin": "v5 (ADMITTED_ACTIVE)",
        "target_upgrade": "v5 (ADMITTED_ACTIVE)",
        "delta_summary": (
            "secondsSince + timeFrom + formattedNoOfPeriods replacing hand-rolled clocks"
        ),
        "migration_gate": "ADMITTED_ACTIVE_ON_MAIN",
        "verification_required": "Admitted in upstream-map.toml & verified in #462 companion",
    },
    {
        "library": "TradingView/ValueAtTime",
        "current_pin": "Not yet admitted",
        "target_upgrade": "v2 (10 exports, live in STD;Performance)",
        "delta_summary": (
            "Official prior-close / open / period-offset lookup replacing custom trackers"
        ),
        "migration_gate": "OPTIONAL_POST_AB",
        "verification_required": (
            "Confirm zero lookahead on extended-hours boundaries before admission"
        ),
    },
    {
        "library": "TradingView/ZigZag",
        "current_pin": "Not yet admitted",
        "target_upgrade": "v9 (live in STD;Zig_Zag)",
        "delta_summary": "UDT swing pivots + leg volume (visual structure ONLY; lagging by depth)",
        "migration_gate": "DISPLAY_ONLY_NEVER_CAUSAL_ENTRY",
        "verification_required": (
            "Hard guard prohibiting pivot use in barstate.isconfirmed entry alerts"
        ),
    },
    {
        "library": "TradingView/PineSeeds",
        "current_pin": "FIREWALLED",
        "target_upgrade": "REJECTED (Suspended 2024-01-26)",
        "delta_summary": "EOD daily-only and halted by TradingView for new repositories",
        "migration_gate": "PERMANENTLY_REJECTED",
        "verification_required": "Use alpaca-py SIP/BOATS + native Pine Screener instead",
    },
)


_REQUIRED_COMPANION_PINS: Final[frozenset[str]] = frozenset(
    {
        "TradingView/ta/14",
        "TradingView/TechnicalRating/3",
        "TradingView/RelativeValue/3",
        "PineCoders/Time/5",
    }
)
_V2_COMPANION_MAX_REQUEST_CALLS: Final[int] = 2
_LEGACY_ALERTCONDITION_COUNT: Final[int] = 48
_LEGACY_RAW_ALERT_CALLS: Final[int] = 17
_RAW_ALERT_CALL_RE: Final[re.Pattern[str]] = re.compile(r"(?<![.\w])alert\s*\(")
_PINE_PIN_EXACT_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_]+/[A-Za-z0-9_]+/[0-9]+$")
_PINE_IMPORT_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*import\s+([A-Za-z0-9_]+/[A-Za-z0-9_]+/[0-9]+)"
    r"(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?\s*$"
)
_PINE_PLOT_CALL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![.\w])(plot|plotshape|plotchar|plotbar|plotcandle|plotarrow|bgcolor|barcolor|fill|alertcondition)\s*\("
)
_PINE_ALERTCONDITION_CALL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![.\w])(alertcondition)\s*\("
)
_PINE_PLOTSHAPE_CALL_RE: Final[re.Pattern[str]] = re.compile(r"(?<![.\w])(plotshape)\s*\(")
_PINE_PLOT_ONLY_CALL_RE: Final[re.Pattern[str]] = re.compile(r"(?<![.\w])(plot)\s*\(")
_PINE_INDICATOR_CALL_RE: Final[re.Pattern[str]] = re.compile(r"(?<![.\w])(indicator)\s*\(")
_PINE_REQ_CALL_RE: Final[re.Pattern[str]] = re.compile(r"(?<![.\w])(request\.[a-z_]+)\s*\(")
_PINE_SEC_CALL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![.\w])request\.security(?:_lower_tf)?\s*\("
)
_PINE_TECH_RATING_CALL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![.\w])[A-Za-z_][A-Za-z0-9_]*\.(?:ratingStatus|calcRatingAll|calcRatingMA|calcRatingOsc|supertrend)\s*\("
)
_PINE_LAGGING_EXPR_CALL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![.\w])(?:ta\.supertrend|request\.security(?:_lower_tf)?)\s*\("
)
_PINE_RVD_CALL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![.\w])(?:[A-Za-z_][A-Za-z0-9_]*\.)?(requestVolumeDelta)\s*\("
)
_MAX_TRUSTED_FILE_BYTES: Final[int] = 25_000_000
_MAX_TRUSTED_DB_BYTES: Final[int] = 100_000_000
_MAX_JSON_INT_TOKEN_LEN: Final[int] = 128
_VALID_SYMBOL_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Z0-9._-]{1,16}$")
_VALID_LOSSLESS_TIERS: Final[frozenset[str]] = frozenset(_post_alert_monitor.ALL_LOSSLESS_TIERS)
_DARWIN_ROOT_SYMLINK_TARGETS: Final[frozenset[str]] = (
    frozenset({"/private/var", "/private/tmp", "/private/etc"})
    if sys.platform == "darwin"
    else frozenset()
)
_PINE_PLOT_SLOT_WEIGHTS: Final[dict[str, int]] = {
    "plot": 1,
    "plotshape": 1,
    "plotchar": 1,
    "plotbar": 4,
    "plotcandle": 4,
    "plotarrow": 1,
    "bgcolor": 1,
    "barcolor": 1,
    "fill": 0,
    "alertcondition": 1,
}
_PINE_POS_COLOR_INDICES: Final[dict[str, frozenset[int]]] = {
    "plot": frozenset({2}),
    "plotshape": frozenset({4, 7}),
    "plotchar": frozenset({4, 7}),
    "plotarrow": frozenset({2, 3}),
    "plotbar": frozenset({5}),
    "plotcandle": frozenset({5, 6, 9}),
    "fill": frozenset({2, 4, 5}),
}
_PINE_CONST_COLOR_RE: Final[re.Pattern[str]] = re.compile(r"^(?:na|color\.[A-Za-z_][A-Za-z0-9_]*)$")
_BANNED_MAP_STATUS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:revoked|deprecated|archived|suspended|banned)\b", re.IGNORECASE
)
_EXPECTED_ALERT_CONTRACTS: Final[dict[str, tuple[str, str]]] = {
    "early_ign_long": ("PURE_UPSTREAM_EARLY_IGNITION_LONG", "BUY"),
    "early_ign_short": ("PURE_UPSTREAM_EARLY_IGNITION_SHORT", "SELL"),
    "chase_warn": ("PURE_UPSTREAM_CHASE_EXHAUSTION_WARN", "NONE"),
}
_ALLOWED_ALERT_SIGNAL_VARS: Final[frozenset[str]] = frozenset(_EXPECTED_ALERT_CONTRACTS.keys())
_EXPECTED_DISPLAY_ALERT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "signal",
        "symbol",
        "bar_confirmed",
        "side",
        "trigger_price",
        "qty",
        "paper_only",
        "semi_auto_confirmed",
        "order_eligible",
        "data_source",
    }
)
_PINE_KWARG_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)(.+)$", re.DOTALL
)
_TRIPLE_DQ: Final[str] = '"' * 3
_TRIPLE_SQ: Final[str] = "'" * 3
_ALLOWED_PERF_SCHEMAS: Final[frozenset[str]] = frozenset(
    {
        "tier0.paper-farm-live-performance.v1",
        "tier0.live-lane-performance-manifest.v1",
    }
)
_MATURE_CLASSIFICATIONS: Final[frozenset[str]] = frozenset(
    {
        "TRUE_EARLY_META_TREND",
        "EXTENDED_ENTRY_WINNER",
        "POST_INCENTIVE_CHASE_TRAP",
        "FALSE_ALARM_NOISE",
    }
)
_PERF_DIGEST_FIELD: Final[str] = "payload_sha256"
_MIDPOINT_SHADOW_SCHEMA_VERSION: Final[str] = "tier0.w39-midpoint-passive-shadow.v1"
_SHA256_WITNESS_RE: Final[re.Pattern[str]] = re.compile(r"^([0-9a-f]{64})\s+\*?([^\s/]+)\s*$")


def _strict_unique_json_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON object keys fail-closed."""
    result: dict[str, Any] = {}
    for key, val in items:
        if key in result:
            raise ValueError(f"duplicate_json_key:{key}")
        result[key] = val
    return result


def _strict_finite_json_float(token: str) -> float:
    """Reject non-finite JSON float tokens such as 1e999."""
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"non-finite:{token}")
    return val


def _strict_bounded_json_int(token: str) -> int:
    """Reject huge JSON integer tokens before arbitrary-precision float/str expansion."""
    if len(token) > _MAX_JSON_INT_TOKEN_LEN:
        raise ValueError("json_int_token_too_large")
    return int(token)


def _strict_loads_json(raw_text: str) -> Any:
    """Parse JSON strictly rejecting duplicate keys, NaN/Infinity, huge ints, and deep nesting."""
    try:
        return json.loads(
            raw_text,
            object_pairs_hook=_strict_unique_json_object,
            parse_int=_strict_bounded_json_int,
            parse_float=_strict_finite_json_float,
            parse_constant=lambda tok: (_ for _ in ()).throw(ValueError(f"non-finite:{tok}")),
        )
    except RecursionError as exc:
        raise ValueError("json_recursion_depth_exceeded") from exc


def _assert_no_symlink_ancestors(path: Path) -> None:
    """Reject symlink leaf or symlinked ancestor directories fail-closed."""
    p = Path(path)
    for probe in (p, Path(os.path.abspath(os.fspath(p)))):
        for ancestor in (probe, *probe.parents):
            if ancestor.is_symlink():
                if (
                    ancestor.parent == Path("/")
                    and os.path.realpath(ancestor) in _DARWIN_ROOT_SYMLINK_TARGETS
                ):
                    continue
                raise ValueError(f"symlink_refused:{path.name}")


def _open_pinned_dir_fd(dir_path: Path) -> int:
    """Open ``dir_path`` by walking each directory segment with ``O_DIRECTORY | O_NOFOLLOW``."""
    raw_str = os.fspath(dir_path)
    if not raw_str:
        raise ValueError("empty_directory_path")
    raw_dir = Path(raw_str)
    if ".." in raw_dir.parts:
        raise ValueError(f"parent_traversal_refused:{raw_dir.name}")
    for anc in (raw_dir, *raw_dir.parents):
        if anc.is_symlink() and not (
            anc.parent == Path("/") and os.path.realpath(anc) in _DARWIN_ROOT_SYMLINK_TARGETS
        ):
            raise ValueError(f"symlink_refused:{raw_dir.name}")
        if str(anc) and not anc.exists():
            raise FileNotFoundError(f"missing_directory:{anc.name}")
        if str(anc) and not anc.is_dir():
            raise ValueError(f"non_directory_component:{anc.name}")
    norm_dir = Path(os.path.abspath(raw_str))
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    parts = [seg for seg in norm_dir.parts if seg != "/"]
    cur_fd = os.open("/", os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        for idx, seg in enumerate(parts):
            if idx == 0 and f"/private/{seg}" in _DARWIN_ROOT_SYMLINK_TARGETS:
                top_p = Path(f"/{seg}")
                if top_p.is_symlink() and os.path.realpath(top_p) in _DARWIN_ROOT_SYMLINK_TARGETS:
                    priv_fd = os.open("private", dir_flags, dir_fd=cur_fd)
                    os.close(cur_fd)
                    cur_fd = priv_fd
            nxt_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt_fd
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def _read_exact_fd_bytes(fd: int, *, expected_size: int, max_bytes: int, label: str) -> bytes:
    """Read an open regular file descriptor completely until EOF, rejecting short reads."""
    with os.fdopen(fd, "rb") as handle:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = handle.read(min(65536, max_bytes - total + 1))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"file_too_large:{label}")
    data = b"".join(chunks)
    if len(data) != expected_size:
        raise ValueError(f"short_or_truncated_read:{label}")
    return data


def _read_regular_bytes_from_dir_fd(
    dir_fd: int, filename: str, *, max_bytes: int = _MAX_TRUSTED_FILE_BYTES
) -> bytes:
    """Open leaf from a pinned ``dir_fd`` with ``O_NOFOLLOW | O_NONBLOCK`` and read exact bytes."""
    fd = -1
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(filename, flags, dir_fd=dir_fd)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"non_regular_file:{filename}")
        if st.st_size > max_bytes:
            raise ValueError(f"file_too_large:{filename}")
        opened_fd = fd
        fd = -1
        return _read_exact_fd_bytes(
            opened_fd, expected_size=st.st_size, max_bytes=max_bytes, label=filename
        )
    finally:
        if fd >= 0:
            os.close(fd)


def _read_regular_bytes_strict(path: Path, *, max_bytes: int = _MAX_TRUSTED_FILE_BYTES) -> bytes:
    """Pin ancestors via ``dir_fd`` and open leaf with ``O_NOFOLLOW | O_NONBLOCK``."""
    target = Path(path)
    dir_fd = _open_pinned_dir_fd(target.parent)
    try:
        return _read_regular_bytes_from_dir_fd(dir_fd, target.name, max_bytes=max_bytes)
    finally:
        os.close(dir_fd)


def _stat_sig(st: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_nlink, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


@contextlib.contextmanager
def _open_duckdb_staged_readonly(db_path: Path):
    """Acquire coherent DuckDB + WAL snapshot via pinned ``dir_fd`` & verify WAL replay."""
    target = Path(db_path)
    dir_fd = _open_pinned_dir_fd(target.parent)
    file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    db_bytes = b""
    wal_bytes: bytes | None = None
    try:
        coherent = False
        for _attempt in range(3):
            fd = -1
            wal_fd = -1
            chk_fd = -1
            chk_wal = -1
            try:
                fd = os.open(target.name, file_flags, dir_fd=dir_fd)
                st_before = os.fstat(fd)
                if not stat.S_ISREG(st_before.st_mode):
                    raise ValueError("non_regular_duckdb")
                if st_before.st_nlink != 1:
                    raise ValueError("hardlinked_duckdb_refused")
                if st_before.st_size > _MAX_TRUSTED_DB_BYTES:
                    raise ValueError("duckdb_too_large")
                opened_db = fd
                fd = -1
                db_bytes = _read_exact_fd_bytes(
                    opened_db,
                    expected_size=st_before.st_size,
                    max_bytes=_MAX_TRUSTED_DB_BYTES,
                    label=target.name,
                )
                db_sha = hashlib.sha256(db_bytes).digest()

                wal_sig_before: tuple[int, int, int, int, int, int] | None = None
                wal_sha: bytes | None = None
                try:
                    wal_fd = os.open(f"{target.name}.wal", file_flags, dir_fd=dir_fd)
                    wal_st = os.fstat(wal_fd)
                    if not stat.S_ISREG(wal_st.st_mode) or wal_st.st_size > _MAX_TRUSTED_DB_BYTES:
                        raise ValueError("invalid_wal_file")
                    if wal_st.st_nlink != 1:
                        raise ValueError("hardlinked_wal_refused")
                    wal_sig_before = _stat_sig(wal_st)
                    opened_wal = wal_fd
                    wal_fd = -1
                    wal_bytes = _read_exact_fd_bytes(
                        opened_wal,
                        expected_size=wal_st.st_size,
                        max_bytes=_MAX_TRUSTED_DB_BYTES,
                        label=f"{target.name}.wal",
                    )
                    wal_sha = hashlib.sha256(wal_bytes).digest()
                except FileNotFoundError:
                    wal_bytes = None
                    wal_sig_before = None

                # Verify stat metadata AND SHA-256 content identity after reading.
                chk_fd = os.open(target.name, file_flags, dir_fd=dir_fd)
                st_after = os.fstat(chk_fd)
                if _stat_sig(st_after) != _stat_sig(st_before) or st_after.st_nlink != 1:
                    continue
                opened_chk = chk_fd
                chk_fd = -1
                chk_db_bytes = _read_exact_fd_bytes(
                    opened_chk,
                    expected_size=st_after.st_size,
                    max_bytes=_MAX_TRUSTED_DB_BYTES,
                    label=target.name,
                )
                if hashlib.sha256(chk_db_bytes).digest() != db_sha:
                    continue
                try:
                    chk_wal = os.open(f"{target.name}.wal", file_flags, dir_fd=dir_fd)
                    wal_st_after = os.fstat(chk_wal)
                    wal_sig_after = _stat_sig(wal_st_after)
                    if wal_sig_after != wal_sig_before or wal_st_after.st_nlink != 1:
                        continue
                    opened_chk_wal = chk_wal
                    chk_wal = -1
                    chk_wal_bytes = _read_exact_fd_bytes(
                        opened_chk_wal,
                        expected_size=wal_st_after.st_size,
                        max_bytes=_MAX_TRUSTED_DB_BYTES,
                        label=f"{target.name}.wal",
                    )
                    if hashlib.sha256(chk_wal_bytes).digest() != wal_sha:
                        continue
                except FileNotFoundError:
                    if wal_sig_before is not None:
                        continue
                coherent = True
                break
            finally:
                for leftover in (fd, wal_fd, chk_fd, chk_wal):
                    if leftover >= 0:
                        os.close(leftover)
        if not coherent:
            raise ValueError("duckdb_snapshot_inconsistent")
    finally:
        os.close(dir_fd)

    if wal_bytes:
        with tempfile.TemporaryDirectory(prefix="tier0_wal_probe_") as probe_dir:
            probe_p = Path(probe_dir)
            probe_db = probe_p / target.name
            probe_wal = probe_p / f"{target.name}.wal"
            probe_db.write_bytes(db_bytes)
            probe_wal.write_bytes(wal_bytes)
            with duckdb.connect(
                str(probe_db),
                read_only=False,
                config=_build_readonly_duckdb_config(temp_dir=probe_p),
            ) as pconn:
                wal_sz_row = pconn.execute("SELECT wal_size FROM pragma_database_size()").fetchone()
                wal_sz_str = str(wal_sz_row[0]).strip().lower() if wal_sz_row else ""
                if not wal_sz_str or wal_sz_str == "0 bytes":
                    raise ValueError("wal_replay_incomplete_or_corrupt")
                pconn.execute("CREATE TABLE __tier0_wal_integrity_probe (probe_id INTEGER)")
                if not probe_wal.is_file():
                    raise ValueError("wal_replay_incomplete_or_corrupt")
                wal_after_probe = probe_wal.read_bytes()
                if not wal_after_probe.startswith(wal_bytes) or len(wal_after_probe) <= len(
                    wal_bytes
                ):
                    raise ValueError("wal_tail_truncated_or_corrupt")

    with tempfile.TemporaryDirectory(prefix="tier0_ro_db_") as tmpdir:
        tmp_path = Path(tmpdir)
        staged_db = tmp_path / target.name
        staged_db.write_bytes(db_bytes)
        if wal_bytes is not None:
            tmp_path.joinpath(f"{target.name}.wal").write_bytes(wal_bytes)
        with duckdb.connect(
            str(staged_db),
            read_only=True,
            config=_build_readonly_duckdb_config(temp_dir=tmp_path),
        ) as conn:
            conn.execute("SET python_enable_replacements = false")
            conn.execute("SET lock_configuration = true")
            yield conn


def _compute_perf_payload_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 matching ``live/performance.py`` excluding ``payload_sha256``."""
    body = {k: v for k, v in payload.items() if k != _PERF_DIGEST_FIELD}
    canonical = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _parse_admitted_tv_libraries_strict_text(raw_text: str) -> frozenset[str]:
    """Parse admitted Pine library pins fail-closed from immutable upstream-map.toml text."""
    try:
        doc = tomllib.loads(raw_text)
    except (ValueError, tomllib.TOMLDecodeError, RecursionError) as exc:
        raise _tv_layout.UpstreamMapAdmissionError(f"Invalid upstream-map.toml: {exc}") from exc
    audit = doc.get("official_upstream_org_audit")
    if not isinstance(audit, Mapping):
        raise _tv_layout.UpstreamMapAdmissionError(
            "Missing [official_upstream_org_audit] in upstream-map.toml"
        )
    raw_admitted = audit.get("tradingview_active_admitted")
    if (
        not isinstance(raw_admitted, list)
        or not raw_admitted
        or not all(isinstance(entry, str) and entry.strip() for entry in raw_admitted)
    ):
        raise _tv_layout.UpstreamMapAdmissionError(
            "tradingview_active_admitted must be a non-empty list of non-empty strings"
        )
    admitted_pins: set[str] = set()
    for raw_entry in raw_admitted:
        entry = raw_entry.strip()
        if _BANNED_MAP_STATUS_RE.search(entry):
            raise _tv_layout.UpstreamMapAdmissionError(
                f"Disallowed status annotation in tradingview_active_admitted: {entry!r}"
            )
        if entry.startswith(("TradingView/", "PineCoders/")):
            if not _PINE_PIN_EXACT_RE.fullmatch(entry):
                raise _tv_layout.UpstreamMapAdmissionError(
                    f"Ambiguous or malformed Pine library pin: {entry!r}"
                )
            admitted_pins.add(entry)
    return frozenset(admitted_pins)


def _load_admitted_tv_libraries_strict(repo_root: Path) -> frozenset[str]:
    """Load admitted TradingView libraries fail-closed via a single descriptor O_NOFOLLOW read."""
    _assert_no_symlink_ancestors(repo_root)
    umap_path = repo_root / "upstream-map.toml"
    try:
        raw_text = _read_regular_bytes_strict(umap_path).decode("utf-8")
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise _tv_layout.UpstreamMapAdmissionError(f"Unreadable upstream-map.toml: {exc}") from exc
    return _parse_admitted_tv_libraries_strict_text(raw_text)


def _strip_pine_comments_and_strings(src: str) -> tuple[str, str]:
    """Single-pass Pine v6 lexer returning ``(comments_stripped, code_only)``.

    Supports Pine v6 single-line ``"..."`` / ``'...'`` and multiline triple-quoted string literals
    while stripping ``//`` line comments strictly outside strings.
    """
    comments_out: list[str] = []
    code_out: list[str] = []
    n = len(src)
    i = 0
    quote: str | None = None
    while i < n:
        ch = src[i]
        if quote is not None:
            if len(quote) == 3:
                if ch == "\\" and i + 1 < n:
                    comments_out.append(src[i : i + 2])
                    if src[i + 1] == "\n":
                        code_out.append("\n")
                    i += 2
                    continue
                if src[i : i + 3] == quote:
                    comments_out.append(quote)
                    code_out.append('""')
                    quote = None
                    i += 3
                    continue
                comments_out.append(ch)
                if ch == "\n":
                    code_out.append("\n")
                i += 1
                continue
            if ch == "\\" and i + 1 < n:
                comments_out.append(src[i : i + 2])
                i += 2
                continue
            if ch == quote:
                comments_out.append(ch)
                code_out.append('""')
                quote = None
                i += 1
                continue
            if ch == "\n":
                raise ValueError("Unclosed single-line Pine string literal")
            comments_out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if src[i : i + 3] in (_TRIPLE_DQ, _TRIPLE_SQ):
            quote = src[i : i + 3]
            comments_out.append(quote)
            i += 3
            continue
        if ch in ('"', "'"):
            quote = ch
            comments_out.append(ch)
            i += 1
            continue
        comments_out.append(ch)
        code_out.append(ch)
        i += 1
    if quote is not None:
        raise ValueError("Unclosed Pine string literal at EOF")
    return "".join(comments_out), "".join(code_out)


def _iter_executable_pine_calls(
    comments_stripped: str,
    call_re: re.Pattern[str],
) -> list[tuple[str, int, int]]:
    """Return ``(fn_name, call_start, open_paren_idx)`` strictly outside Pine string literals."""
    hits: list[tuple[str, int, int]] = []
    n = len(comments_stripped)
    i = 0
    quote: str | None = None
    while i < n:
        ch = comments_stripped[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if len(quote) == 3:
                if comments_stripped[i : i + 3] == quote:
                    quote = None
                    i += 3
                    continue
                i += 1
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if comments_stripped[i : i + 3] in (_TRIPLE_DQ, _TRIPLE_SQ):
            quote = comments_stripped[i : i + 3]
            i += 3
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            continue
        m = call_re.match(comments_stripped, i)
        if m:
            hits.append((m.group(1), m.start(), m.end() - 1))
            i = m.end()
            continue
        i += 1
    return hits


def _unquote_single_pine_string(lit: str) -> str | None:
    """Unquote one complete Pine string literal; return None on concatenation or syntax error."""
    if len(lit) >= 6 and lit[:3] in (_TRIPLE_DQ, _TRIPLE_SQ) and lit[-3:] == lit[:3]:
        q3 = lit[:3]
        inner = lit[3:-3]
        if q3 in inner:
            return None
        return inner
    if len(lit) < 2 or lit[0] not in ('"', "'") or lit[-1] != lit[0]:
        return None
    quote = lit[0]
    out: list[str] = []
    i = 1
    n = len(lit)
    while i < n - 1:
        ch = lit[i]
        if ch == "\\" and i + 1 < n - 1:
            nxt = lit[i + 1]
            out.append(nxt if nxt in ('"', "'", "\\") else f"\\{nxt}")
            i += 2
            continue
        if ch == quote:
            return None
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_balanced_call_args(src: str, open_paren_idx: int) -> tuple[str, int]:
    """Extract balanced parenthesized call arguments starting at ``(``."""
    depth = 0
    n = len(src)
    i = open_paren_idx
    quote: str | None = None
    while i < n:
        ch = src[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if len(quote) == 3:
                if src[i : i + 3] == quote:
                    quote = None
                    i += 3
                    continue
                i += 1
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if src[i : i + 3] in (_TRIPLE_DQ, _TRIPLE_SQ):
            quote = src[i : i + 3]
            i += 3
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return src[open_paren_idx + 1 : i], i + 1
        i += 1
    raise ValueError("Unbalanced parentheses in Pine call")


def _split_top_level_args(arg_str: str) -> list[str]:
    """Split comma-separated Pine call arguments respecting nesting and quotes."""
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    quote: str | None = None
    i = 0
    n = len(arg_str)
    while i < n:
        ch = arg_str[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                cur.append(arg_str[i : i + 2])
                i += 2
                continue
            if len(quote) == 3:
                if arg_str[i : i + 3] == quote:
                    cur.append(quote)
                    quote = None
                    i += 3
                    continue
                cur.append(ch)
                i += 1
                continue
            cur.append(ch)
            if ch == quote:
                quote = None
            i += 1
            continue
        if arg_str[i : i + 3] in (_TRIPLE_DQ, _TRIPLE_SQ):
            quote = arg_str[i : i + 3]
            cur.append(quote)
            i += 3
            continue
        if ch in ('"', "'"):
            quote = ch
            cur.append(ch)
        elif ch in "([":
            depth += 1
            cur.append(ch)
        elif ch in ")]":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _split_top_level_and_strict(expr: str) -> list[str] | None:
    """Split Pine bool expr on depth-0 ``and``; return None on depth-0 ``or``/``?``."""
    stripped = expr.strip()
    if not stripped:
        return None
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    i = 0
    n = len(stripped)
    while i < n:
        ch = stripped[i]
        if ch in "([":
            depth += 1
            cur.append(ch)
            i += 1
            continue
        if ch in ")]":
            depth -= 1
            if depth < 0:
                return None
            cur.append(ch)
            i += 1
            continue
        if depth == 0:
            if ch == "?":
                return None
            if (
                stripped[i : i + 2] == "or"
                and (i == 0 or not (stripped[i - 1].isalnum() or stripped[i - 1] == "_"))
                and (i + 2 == n or not (stripped[i + 2].isalnum() or stripped[i + 2] == "_"))
            ):
                return None
            if (
                stripped[i : i + 3] == "and"
                and (i == 0 or not (stripped[i - 1].isalnum() or stripped[i - 1] == "_"))
                and (i + 3 == n or not (stripped[i + 3].isalnum() or stripped[i + 3] == "_"))
            ):
                piece = "".join(cur).strip()
                if not piece:
                    return None
                parts.append(piece)
                cur = []
                i += 3
                continue
        cur.append(ch)
        i += 1
    if depth != 0:
        return None
    tail = "".join(cur).strip()
    if not tail:
        return None
    parts.append(tail)
    return parts


def _count_pine_plot_slots_strict(code_only: str) -> int:
    """Count Pine v6 plot slots across assigned/unassigned calls, plotarrow & all color params."""
    total = 0
    for match in _PINE_PLOT_CALL_RE.finditer(code_only):
        fn = match.group(1)
        args_text, _ = _extract_balanced_call_args(code_only, match.end() - 1)
        total += _PINE_PLOT_SLOT_WEIGHTS[fn]
        pos_color_indices = _PINE_POS_COLOR_INDICES.get(fn)
        if pos_color_indices is not None:
            args = _split_top_level_args(args_text)
            positional_idx = 0
            for arg in args:
                m_kw = _PINE_KWARG_RE.match(arg)
                if m_kw:
                    key = m_kw.group(1)
                    val = m_kw.group(2).strip()
                    if key in {
                        "color",
                        "textcolor",
                        "wickcolor",
                        "bordercolor",
                        "colorup",
                        "colordown",
                        "top_color",
                        "bottom_color",
                    } and not _PINE_CONST_COLOR_RE.fullmatch(val):
                        total += 1
                else:
                    if (
                        positional_idx in pos_color_indices
                        and arg
                        and not _PINE_CONST_COLOR_RE.fullmatch(arg)
                    ):
                        total += 1
                    positional_idx += 1
    return total


def _has_top_level_comma(expr: str) -> bool:
    """Return True if ``expr`` contains a comma at parenthesis/bracket depth 0."""
    depth = 0
    for ch in expr:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            return True
    return False


def _is_pine_block_header(stmt_text: str) -> bool:
    """Return True for control-flow or function headers whose indented lines are a body block."""
    s = stmt_text.strip()
    if re.match(r"^(?:if|else(?:\s+if)?|switch|for|while)\b", s) or "=>" in s:
        return True
    return bool(
        re.match(
            rf"^(?:{_PINE_QUAL_PREFIX}(?:[A-Za-z_][A-Za-z0-9_]*\s+)?|\[[^\]]+\]\s*=\s*)?"
            r"[A-Za-z_][A-Za-z0-9_]*\s*(?::=|=)\s*(?:if|switch|for|while)\b",
            s,
        )
        or re.match(r"^\[[^\]]+\]\s*=\s*(?:if|switch|for|while)\b", s)
    )


def _join_pine_logical_statements(code_only: str) -> list[tuple[int, str]]:
    """Join Pine v6 indented continuations without swallowing block bodies."""
    lines = code_only.splitlines()
    stmts: list[tuple[int, str]] = []
    cont_start_re = re.compile(r"^(?:\?|:|\)|\]|,|and\b|or\b|==|!=|<=|>=|<|>|\+|-|\*|/|%|\.(?!\d))")
    cont_end_re = re.compile(
        r"(?:\?|:|:=|=|==|!=|<=|>=|(?<![:=])<|(?<![=:-])>|\band|\bor|\bnot|\+|-|\*|/|%|,)$"
    )
    i = 0
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        base_indent = len(ln) - len(ln.lstrip(" \t"))
        parts = [ln.strip()]
        depth = sum(1 for c in ln if c in "([") - sum(1 for c in ln if c in ")]")
        j = i + 1
        while j < len(lines):
            nxt = lines[j]
            if not nxt.strip():
                j += 1
                continue
            nxt_s = nxt.strip()
            nxt_indent = len(nxt) - len(nxt.lstrip(" \t"))
            cur_tail = parts[-1].rstrip()
            if depth > 0 or (
                nxt_indent > base_indent
                and (
                    cont_start_re.match(nxt_s)
                    or (not cur_tail.endswith("=>") and cont_end_re.search(cur_tail))
                )
            ):
                parts.append(nxt_s)
                depth += sum(1 for c in nxt if c in "([") - sum(1 for c in nxt if c in ")]")
                j += 1
                continue
            break
        stmts.append((base_indent, " ".join(parts)))
        i = j
    return stmts


def _extract_toplevel_bool_decl(code_only: str, var_name: str) -> str | None:
    """Extract a single top-level ``bool <var_name> = <expr>`` without comma-statement packing."""
    decl_re = re.compile(rf"^bool\s+{re.escape(var_name)}\s*=\s*(.+)$")
    matched_exprs: list[str] = []
    for indent, stmt in _join_pine_logical_statements(code_only):
        if indent != 0:
            continue
        m = decl_re.match(stmt)
        if m:
            rhs = m.group(1).strip()
            if _has_top_level_comma(rhs):
                return None
            matched_exprs.append(rhs)
    if len(matched_exprs) != 1:
        return None
    if re.search(rf"(?m)^[ \t]+(?:bool\s+)?{re.escape(var_name)}\s*=", code_only):
        return None
    if re.search(rf"(?m)(?:,|\s)\b{re.escape(var_name)}\s*:?=", code_only) and not re.search(
        rf"(?m)^bool\s+{re.escape(var_name)}\s*=", code_only
    ):
        return None
    return matched_exprs[0]


_PINE_QUAL_PREFIX: Final[str] = (
    r"(?:(?:var|varip|series|simple|const)\s+)*"
    r"(?:(?:bool|int|float|string|color|label|line|box|table)\s+)?"
)


def _collect_pine_var_deps(code_only: str) -> dict[str, set[str]]:
    """Collect variable/function deps across wrapped conditions, switch, loops & arrays."""
    deps: dict[str, set[str]] = {}
    assign_re = re.compile(
        rf"^{_PINE_QUAL_PREFIX}(?:array<[^>]+>\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*"
        r"(?::=|\+=|-=|\*=|/=|%=|=)(?!=)\s*(.+)$"
    )
    fn_re = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*=>\s*(.*)$")
    arr_mod_re = re.compile(
        r"^(?:array\.(?:push|set|insert|unshift)\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*(.+)\)|"
        r"([A-Za-z_][A-Za-z0-9_]*)\.(?:push|set|insert|unshift)\s*\(\s*(.+)\))$"
    )
    raw_stmts = _join_pine_logical_statements(code_only)
    stmts: list[tuple[int, str]] = []
    for s_ind, s_txt in raw_stmts:
        for part_comma in _split_top_level_args(s_txt):
            if part_comma.strip():
                stmts.append((s_ind, part_comma.strip()))
    ctrl_stack: list[tuple[int, set[str], str]] = []
    idx = 0
    while idx < len(stmts):
        indent, stmt = stmts[idx]
        if not re.match(r"^(?:else\b|=>)", stmt):
            while ctrl_stack and indent <= ctrl_stack[-1][0]:
                ctrl_stack.pop()
        else:
            while ctrl_stack and indent < ctrl_stack[-1][0]:
                ctrl_stack.pop()

        m_ctrl_assign = re.match(
            rf"^{_PINE_QUAL_PREFIX}([A-Za-z_][A-Za-z0-9_]*)\s*(?::=|=)(?!=)\s*(if|switch|for|while)\b\s*(.+)$",
            stmt,
        )
        if m_ctrl_assign:
            lhs_ca, kw_ca, hdr_ca = (
                m_ctrl_assign.group(1),
                m_ctrl_assign.group(2),
                m_ctrl_assign.group(3),
            )
            hdr_toks_ca = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", hdr_ca))
            deps.setdefault(lhs_ca, set()).update(hdr_toks_ca)
            ctrl_stack.append((indent, hdr_toks_ca, f"assign:{lhs_ca}:{kw_ca}"))
            idx += 1
            continue

        m_ctrl = re.match(r"^(if|else\s+if|switch|for|while)\b\s*(.+)$", stmt)
        if m_ctrl and not stmt.startswith("if barstate.islast and i_show_card"):
            kw_c, hdr = m_ctrl.group(1), m_ctrl.group(2)
            hdr_toks = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", hdr))
            if kw_c.startswith("else") and ctrl_stack and ctrl_stack[-1][0] == indent:
                hdr_toks |= ctrl_stack.pop()[1]
            ctrl_stack.append((indent, hdr_toks, kw_c))
            idx += 1
            continue

        if re.match(r"^else\b", stmt) and ctrl_stack and ctrl_stack[-1][0] == indent:
            idx += 1
            continue

        # Inside a switch block: `case_expr => rhs` propagates switch head + case guard.
        in_switch = any(k == "switch" for _, _, k in ctrl_stack)
        if in_switch and "=>" in stmt and not fn_re.match(stmt):
            case_lhs, case_rhs = stmt.split("=>", 1)
            case_toks = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", case_lhs))
            ctrl_stack.append((indent, case_toks, "case"))
            stmt_inner = case_rhs.strip()
        else:
            stmt_inner = stmt

        ctrl_toks: set[str] = set()
        for _, c_toks, _ in ctrl_stack:
            ctrl_toks.update(c_toks)

        # Array mutation statements (`array.push(arr, v)` or `arr.set(i, v)`) taint `arr`.
        m_arr = arr_mod_re.match(stmt_inner)
        if m_arr:
            arr_name = m_arr.group(1) or m_arr.group(3)
            arr_args = m_arr.group(2) or m_arr.group(4) or ""
            arr_toks = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", arr_args)) | ctrl_toks
            deps.setdefault(arr_name, set()).update(arr_toks)
            idx += 1
            continue

        m_fn = fn_re.match(stmt_inner)
        if m_fn:
            fn_name = m_fn.group(1)
            fn_tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", m_fn.group(2))) | ctrl_toks
            j = idx + 1
            while j < len(stmts):
                nxt_ind, nxt_st = stmts[j]
                if nxt_ind <= indent:
                    break
                fn_tokens.update(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", nxt_st))
                j += 1
            deps.setdefault(fn_name, set()).update(fn_tokens)
            idx = j
            continue

        m_tup = re.match(r"^\[([^\]]+)\]\s*=\s*(.+)$", stmt_inner)
        if m_tup:
            lhs_vars = [
                v.strip() for v in m_tup.group(1).split(",") if v.strip() and v.strip() != "_"
            ]
            tup_rhs = m_tup.group(2).strip()
            rhs_toks = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", tup_rhs)) | ctrl_toks
            for lv in lhs_vars:
                deps.setdefault(lv, set()).update(rhs_toks)
            m_tup_ctrl = re.match(r"^(if|switch|for|while)\b\s*(.*)$", tup_rhs)
            if m_tup_ctrl and lhs_vars:
                ctrl_stack.append(
                    (indent, rhs_toks, f"assign:{','.join(lhs_vars)}:{m_tup_ctrl.group(1)}")
                )
            idx += 1
            continue

        m_asgn = assign_re.match(stmt_inner)
        if m_asgn:
            lhs = m_asgn.group(1)
            rhs_toks = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", m_asgn.group(2))) | ctrl_toks
            deps.setdefault(lhs, set()).update(rhs_toks)
        else:
            stmt_toks = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", stmt_inner)) | ctrl_toks
            for _, _, c_kind in ctrl_stack:
                if c_kind.startswith("assign:"):
                    for target_lhs in c_kind.split(":", 2)[1].split(","):
                        if target_lhs:
                            deps.setdefault(target_lhs, set()).update(stmt_toks)
        idx += 1
    return deps


def _collect_tainted_htf_roots(code_only: str) -> set[str]:
    """Seed HTF / TechnicalRating / supertrend variable taint independently of identifier names."""
    roots: set[str] = set()
    raw_stmts_r = _join_pine_logical_statements(code_only)
    stmts: list[tuple[int, str]] = []
    for s_ind_r, s_txt_r in raw_stmts_r:
        for part_cr in _split_top_level_args(s_txt_r):
            if part_cr.strip():
                stmts.append((s_ind_r, part_cr.strip()))
    for idx_r, (ind_r, stmt) in enumerate(stmts):
        lhs_list: list[str] = []
        rhs = ""
        m_tup = re.match(r"^\[([^\]]+)\]\s*=\s*(.+)$", stmt)
        if m_tup:
            lhs_list = [
                v.strip() for v in m_tup.group(1).split(",") if v.strip() and v.strip() != "_"
            ]
            rhs = m_tup.group(2)
        else:
            m_asgn = re.match(
                rf"^{_PINE_QUAL_PREFIX}([A-Za-z_][A-Za-z0-9_]*)\s*"
                r"(?::=|\+=|-=|\*=|/=|%=|=)(?!=)\s*(.+)$",
                stmt,
            )
            if m_asgn:
                lhs_list = [m_asgn.group(1)]
                rhs = m_asgn.group(2)
        if not lhs_list:
            continue
        rhs_chk = [rhs]
        if re.match(r"^(?:if|switch|for|while)\b", rhs.strip()):
            j_r = idx_r + 1
            while j_r < len(stmts) and stmts[j_r][0] > ind_r:
                rhs_chk.append(stmts[j_r][1])
                j_r += 1
        combined_rhs = " ".join(rhs_chk)
        if (
            _PINE_LAGGING_EXPR_CALL_RE.search(combined_rhs)
            or _PINE_TECH_RATING_CALL_RE.search(combined_rhs)
            or _tv_layout._LAGGING_MTF_HARD_GATE_RE.search(combined_rhs)
        ):
            roots.update(lhs_list)
    return roots


def _expr_depends_on_lagging_mtf(
    expr: str,
    deps: Mapping[str, set[str]],
    tainted_roots: set[str] | frozenset[str] = frozenset(),
) -> bool:
    """Return True if ``expr`` directly or transitively depends on HTF/ST/TR signals."""
    if (
        _tv_layout._LAGGING_MTF_HARD_GATE_RE.search(expr)
        or _PINE_LAGGING_EXPR_CALL_RE.search(expr)
        or _PINE_TECH_RATING_CALL_RE.search(expr)
    ):
        return True
    visited: set[str] = set()
    queue = list(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr))
    while queue:
        ident = queue.pop()
        if ident in visited:
            continue
        visited.add(ident)
        if ident in tainted_roots or _tv_layout._LAGGING_MTF_HARD_GATE_RE.search(ident):
            return True
        for nxt in deps.get(ident, ()):
            if nxt not in visited:
                queue.append(nxt)
    return False


def _verify_alertconditions_strict(comments_stripped: str, code_only: str) -> tuple[int, bool]:
    """Verify exact 3 executable confirmed-bar display-only alertcondition(...) calls & schemas."""
    exec_calls = _iter_executable_pine_calls(comments_stripped, _PINE_ALERTCONDITION_CALL_RE)
    if len(exec_calls) != 3:
        return len(exec_calls), False

    var_deps = _collect_pine_var_deps(code_only)
    tainted_roots = _collect_tainted_htf_roots(code_only)
    for raw_name in ("raw_ign_long", "raw_ign_short", "raw_chase_warn"):
        if re.search(rf"\b{raw_name}\s*(?::=|\+=|-=|\*=|/=|%=)", code_only):
            return len(exec_calls), False
        raw_expr = _extract_toplevel_bool_decl(code_only, raw_name)
        if raw_expr is None:
            return len(exec_calls), False
        conjuncts = _split_top_level_and_strict(raw_expr)
        if not conjuncts or "barstate.isconfirmed" not in conjuncts:
            return len(exec_calls), False
        if _expr_depends_on_lagging_mtf(raw_expr, var_deps, tainted_roots):
            return len(exec_calls), False

    expected_derivations = {
        "early_ign_long": "raw_ign_long",
        "early_ign_short": "raw_ign_short",
        "chase_warn": "raw_chase_warn",
    }
    for sig_var, raw_dep in expected_derivations.items():
        if re.search(rf"\b{sig_var}\s*(?::=|\+=|-=|\*=|/=|%=)", code_only):
            return len(exec_calls), False
        sig_expr = _extract_toplevel_bool_decl(code_only, sig_var)
        if sig_expr is None:
            return len(exec_calls), False
        sig_conjuncts = _split_top_level_and_strict(sig_expr)
        if not sig_conjuncts or raw_dep not in sig_conjuncts:
            return len(exec_calls), False
        if _expr_depends_on_lagging_mtf(sig_expr, var_deps, tainted_roots):
            return len(exec_calls), False

    seen_signals: set[str] = set()
    for _, call_start, open_paren_idx in exec_calls:
        if call_start > 0 and comments_stripped[call_start - 1] != "\n":
            return len(exec_calls), False
        try:
            args_text, _ = _extract_balanced_call_args(comments_stripped, open_paren_idx)
        except ValueError:
            return len(exec_calls), False
        args = _split_top_level_args(args_text)
        if len(args) != 3:
            return len(exec_calls), False
        cond_expr = args[0].strip()
        expected_contract = _EXPECTED_ALERT_CONTRACTS.get(cond_expr)
        if expected_contract is None:
            return len(exec_calls), False
        expected_title, expected_side = expected_contract
        kw: dict[str, str] = {}
        for arg in args[1:]:
            m_kw = _PINE_KWARG_RE.match(arg)
            if not m_kw:
                return len(exec_calls), False
            k_name = m_kw.group(1)
            if k_name not in {"title", "message"} or k_name in kw:
                return len(exec_calls), False
            kw[k_name] = m_kw.group(2).strip()
        title_val = _unquote_single_pine_string(kw.get("title", ""))
        msg_inner = _unquote_single_pine_string(kw.get("message", ""))
        if title_val != expected_title or msg_inner is None:
            return len(exec_calls), False
        if not re.search(r'"symbol"\s*:\s*"\{\{ticker\}\}"(?=\s*[,}])', msg_inner):
            return len(exec_calls), False
        if not re.search(r'"trigger_price"\s*:\s*\{\{close\}\}(?=\s*[,}])', msg_inner):
            return len(exec_calls), False
        rendered = msg_inner.replace("{{ticker}}", "NVDA", 1).replace("{{close}}", "142.50", 1)
        if "{{" in rendered or "}}" in rendered:
            return len(exec_calls), False
        try:
            payload = _strict_loads_json(rendered)
        except ValueError:
            return len(exec_calls), False
        if not isinstance(payload, dict) or set(payload.keys()) != _EXPECTED_DISPLAY_ALERT_KEYS:
            return len(exec_calls), False
        if (
            payload.get("schema_version") != "tier0.tv-display-alert.v1"
            or payload.get("signal") != expected_title
            or payload.get("symbol") != "NVDA"
            or payload.get("side") != expected_side
            or payload.get("trigger_price") != 142.5
            or payload.get("bar_confirmed") is not True
            or type(payload.get("qty")) is not int
            or payload.get("qty") != 1
            or payload.get("paper_only") is not True
            or payload.get("semi_auto_confirmed") is not False
            or payload.get("order_eligible") is not False
            or payload.get("data_source") != "tradingview_pine_v6"
        ):
            return len(exec_calls), False
        seen_signals.add(cond_expr)
    return len(exec_calls), seen_signals == _ALLOWED_ALERT_SIGNAL_VARS


def _is_pure_shifted_pine_operand(expr: str, shift_var: str) -> bool:
    """Verify ``expr`` is a balanced ``<ident_or_call>[<shift_var>]`` with no unshifted ops."""
    s = expr.strip()
    suffix = f"[{shift_var}]"
    if not s.endswith(suffix):
        return False
    base = s[: -len(suffix)].strip()
    if not base:
        return False
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", base):
        return True
    m_call = re.match(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\s*\(", base)
    if not m_call:
        return False
    depth = 0
    for idx in range(m_call.end() - 1, len(base)):
        ch = base[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx == len(base) - 1
    return False


def _verify_htf_request_causal_bindings(code_only: str) -> bool:
    """Verify every request.security* call binds [idx_htf] per output & [idx_cur] per result var."""
    all_assigns = re.findall(
        r"(?:^|[,\s])(?:int\s+)?(idx_(?:htf|cur))\s*(?::=|\+=|-=|\*=|/=|%=|=)(?!=)",
        code_only,
    )
    if sorted(all_assigns) != ["idx_cur", "idx_htf"]:
        return False
    logical_stmts = _join_pine_logical_statements(code_only)
    htf_stmts = [
        (ind, st)
        for ind, st in logical_stmts
        if re.match(r"^(?:int\s+)?idx_htf\s*(?::=|\+=|-=|\*=|/=|%=|=)(?!=)", st)
    ]
    cur_stmts = [
        (ind, st)
        for ind, st in logical_stmts
        if re.match(r"^(?:int\s+)?idx_cur\s*(?::=|\+=|-=|\*=|/=|%=|=)(?!=)", st)
    ]
    if len(htf_stmts) != 1 or len(cur_stmts) != 1:
        return False
    if htf_stmts[0][0] != 0 or cur_stmts[0][0] != 0:
        return False
    if not (
        re.fullmatch(
            r"int\s+idx_htf\s*=\s*barstate\.isrealtime\s*\?\s*1\s*:\s*0",
            " ".join(htf_stmts[0][1].split()),
        )
        and re.fullmatch(
            r"int\s+idx_cur\s*=\s*barstate\.isrealtime\s*\?\s*0\s*:\s*1",
            " ".join(cur_stmts[0][1].split()),
        )
    ):
        return False

    sec_matches = list(_PINE_SEC_CALL_RE.finditer(code_only))
    if not sec_matches:
        return False
    code_lines = code_only.splitlines()

    for m_sec in sec_matches:
        try:
            sec_args, sec_close_end = _extract_balanced_call_args(code_only, m_sec.end() - 1)
        except ValueError:
            return False
        arg_list = _split_top_level_args(sec_args)
        sec_kw: dict[str, str] = {}
        sec_pos: list[str] = []
        for sarg in arg_list:
            m_kw = _PINE_KWARG_RE.match(sarg)
            if m_kw:
                sec_kw[m_kw.group(1)] = m_kw.group(2).strip()
            else:
                sec_pos.append(sarg.strip())
        if (
            sec_kw.get("lookahead") != "barmerge.lookahead_off"
            or sec_kw.get("gaps") != "barmerge.gaps_off"
        ):
            return False

        def _ret_expr_is_causal(candidate_expr: str) -> bool:
            s_cand = " ".join(candidate_expr.split())
            s_cand = re.sub(r"\s*\[\s*idx_htf\s*\]", "[idx_htf]", s_cand)
            if not s_cand:
                return False
            if s_cand.startswith("[") and s_cand.endswith("]"):
                elems = _split_top_level_args(s_cand[1:-1])
                return bool(elems) and all(
                    _is_pure_shifted_pine_operand(el, "idx_htf") for el in elems
                )
            return _is_pure_shifted_pine_operand(s_cand, "idx_htf")

        expr_arg = sec_kw.get("expression") or (sec_pos[2] if len(sec_pos) >= 3 else "")
        if not expr_arg:
            return False
        ret_expr = " ".join(expr_arg.split())
        m_fn = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*\)", ret_expr)
        if m_fn:
            fn_name = m_fn.group(1)
            fn_block_lines: list[str] = []
            in_fn = False
            for ln in code_lines:
                if not in_fn:
                    m_hd = re.match(rf"^\s*{re.escape(fn_name)}\s*\(\s*\)\s*=>\s*(.*)$", ln)
                    if m_hd:
                        in_fn = True
                        if m_hd.group(1).strip():
                            fn_block_lines.append(f"    {m_hd.group(1).strip()}")
                    continue
                if ln.strip() and not ln[0].isspace():
                    break
                fn_block_lines.append(ln)
            if not fn_block_lines:
                return False
            fn_body_raw = _join_pine_logical_statements("\n".join(fn_block_lines))
            if not fn_body_raw:
                return False
            terminal_exprs: list[str] = []
            for idx_b, (ind_b, txt_b) in enumerate(fn_body_raw):
                norm_txt = re.sub(r"\s*\[\s*idx_htf\s*\]", "[idx_htf]", txt_b)
                if re.match(r"^(?:if|else\s+if)\b", norm_txt):
                    m_sel = re.match(r"^(?:if|else\s+if)\s+(.+)$", norm_txt)
                    if not m_sel:
                        return False
                    sel_expr = m_sel.group(1)
                    sel_terms = re.split(
                        r"\s*(?:and|or|==|!=|<=|>=|<|>|\+|-|\*|/|%|\(|\)|\?|:)\s*",
                        sel_expr,
                    )
                    for sterm in sel_terms:
                        s_t = sterm.strip()
                        if (
                            not s_t
                            or s_t in {"not", "true", "false", "na"}
                            or re.fullmatch(r"[+-]?\d+(?:\.\d+)?", s_t)
                        ):
                            continue
                        if (
                            not _is_pure_shifted_pine_operand(s_t, "idx_htf")
                            and s_t != "barstate.isrealtime"
                        ):
                            return False
                    continue
                if re.match(r"^else\b", norm_txt):
                    continue
                if re.match(r"^(?:switch|for|while)\b", norm_txt):
                    return False
                is_last = idx_b == len(fn_body_raw) - 1
                next_drops = not is_last and (
                    fn_body_raw[idx_b + 1][0] < ind_b
                    or bool(re.match(r"^else\b", fn_body_raw[idx_b + 1][1]))
                )
                if is_last or next_drops:
                    terminal_exprs.append(norm_txt)
            if not terminal_exprs or not all(_ret_expr_is_causal(te) for te in terminal_exprs):
                return False
        elif not _ret_expr_is_causal(ret_expr):
            return False

        call_line_idx = code_only[: m_sec.start()].count("\n")
        assigned_vars: list[str] = []
        for check_idx in (call_line_idx, call_line_idx - 1):
            if check_idx < 0:
                continue
            cand_ln = code_lines[check_idx]
            m_tuple = re.match(r"^\s*\[([^\]]+)\]\s*=", cand_ln)
            if m_tuple:
                assigned_vars = [
                    v.strip() for v in m_tuple.group(1).split(",") if v.strip() and v.strip() != "_"
                ]
                break
            m_single = re.match(
                r"^\s*(?:[A-Za-z_][A-Za-z0-9_]*\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=", cand_ln
            )
            if m_single and check_idx == call_line_idx:
                assigned_vars = [m_single.group(1)]
                break
        if not assigned_vars:
            return False
        tail_code = code_only[sec_close_end:]
        for var in assigned_vars:
            if re.search(rf"\b{re.escape(var)}\s*(?::=|\+=|-=|\*=|/=|%=|=)(?!=)", tail_code):
                return False
            uses = list(re.finditer(rf"\b{re.escape(var)}\b", tail_code))
            if not uses:
                return False
            for u in uses:
                if not tail_code[u.end() :].startswith("[idx_cur]"):
                    return False
    return True


def _extract_input_bool_default_false(
    comments_stripped: str, code_only: str, var_name: str
) -> bool:
    """Require exactly one top-level ``<var> = input.bool(false, ...)`` and 0 mutations."""
    if re.search(rf"\b{re.escape(var_name)}\s*(?::=|\+=|-=|\*=|/=|%=)", code_only):
        return False
    exec_inputs = _iter_executable_pine_calls(
        comments_stripped,
        re.compile(rf"(?<![.\w])({re.escape(var_name)})\s*=\s*input\.bool\s*\("),
    )
    if len(exec_inputs) != 1:
        return False
    # Also ensure no secondary assignment (in branch or duplicate top-level line) exists.
    all_assigns = re.findall(rf"(?<![.\w])({re.escape(var_name)})\s*=", code_only)
    if len(all_assigns) != 1:
        return False
    _, _, open_idx = exec_inputs[0]
    try:
        args_str, _ = _extract_balanced_call_args(comments_stripped, open_idx)
    except ValueError:
        return False
    args = _split_top_level_args(args_str)
    if not args:
        return False
    defval_expr: str | None = None
    pos_args: list[str] = []
    for a in args:
        m_kw = _PINE_KWARG_RE.match(a)
        if m_kw and m_kw.group(1) == "defval":
            defval_expr = m_kw.group(2).strip()
        elif not m_kw:
            pos_args.append(a.strip())
    chosen = defval_expr if defval_expr is not None else (pos_args[0] if pos_args else None)
    if chosen != "false":
        return False
    stmt_re = re.compile(
        rf"^(?:(?:var|varip|series|simple|const|bool)\s+)*{re.escape(var_name)}\s*=\s*(.+)$"
    )
    matched_rhs: list[str] = []
    for indent_b, stmt_b in _join_pine_logical_statements(comments_stripped):
        for sub_b in _split_top_level_args(stmt_b):
            m_b = stmt_re.match(sub_b.strip())
            if m_b:
                if indent_b != 0:
                    return False
                matched_rhs.append(m_b.group(1).strip())
    if len(matched_rhs) != 1:
        return False
    rhs_full = matched_rhs[0]
    while rhs_full.startswith("(") and rhs_full.endswith(")"):
        rhs_full = rhs_full[1:-1].strip()
    if not re.match(r"^input\.bool\s*\(", rhs_full):
        return False
    open_r = rhs_full.find("(")
    try:
        _, close_r = _extract_balanced_call_args(rhs_full, open_r)
    except ValueError:
        return False
    return rhs_full[close_r:].strip() == ""


def _var_depends_on_ident(
    target_expr: str, target_ident: str, var_deps: Mapping[str, set[str]]
) -> bool:
    """Return True if ``target_expr`` transitively depends on ``target_ident``."""
    visited: set[str] = set()
    queue = list(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", target_expr))
    while queue:
        ident = queue.pop()
        if ident in visited:
            continue
        visited.add(ident)
        if ident == target_ident:
            return True
        for nxt in var_deps.get(ident, ()):
            if nxt not in visited:
                queue.append(nxt)
    return False


_ZERO_SCALE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:(?<![\d.])0+(?:\.0+)?\s*\*|\*\s*0+(?:\.0+)?(?![\d.]))"
)


def _expr_has_trivial_self_cancel(expr: str) -> bool:
    """Detect degenerate self-canceling or constant arithmetic (x[1]-x[1], nz(x)-nz(x))."""
    compact = re.sub(r"\s+", "", expr)
    if _ZERO_SCALE_RE.search(expr):
        return True
    if re.search(r"([A-Za-z_][A-Za-z0-9_]*)[-/]\1(?![A-Za-z0-9_])", compact):
        return True
    py_expr = expr.strip()
    if any(kw in py_expr for kw in ("?", ":", " and ", " or ", " not ")):
        return False
    py_expr = re.sub(r"\bfloat\s*\(", "(", py_expr)
    atom_map: dict[str, str] = {}

    def _atom_sym(raw_tok: str) -> str:
        norm_tok = re.sub(r"\s+", "", raw_tok)
        if norm_tok not in atom_map:
            atom_map[norm_tok] = f"_pine_atom_{len(atom_map)}"
        return atom_map[norm_tok]

    _sub_atom_re = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\[[^\[\]]+\]")
    _call_atom_re = re.compile(
        r"\b(?:[A-Za-z_][A-Za-z0-9_]*\.)?[A-Za-z_][A-Za-z0-9_]*\s*\([^()]*\)"
    )
    for _ in range(8):
        nxt_py = _sub_atom_re.sub(lambda m: _atom_sym(m.group(0)), py_expr)
        nxt_py = _call_atom_re.sub(lambda m: _atom_sym(m.group(0)), nxt_py)
        if nxt_py == py_expr:
            break
        py_expr = nxt_py
    if "[" in py_expr or "]" in py_expr:
        return False
    try:
        parsed = ast.parse(py_expr, mode="eval")
    except SyntaxError:
        return False
    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.USub,
        ast.UAdd,
        ast.Name,
        ast.Load,
        ast.Constant,
    )
    names: set[str] = set()
    for node in ast.walk(parsed):
        if not isinstance(node, allowed_nodes):
            return False
        if isinstance(node, ast.Constant) and (
            isinstance(node.value, bool) or not isinstance(node.value, (int, float))
        ):
            return False
        if isinstance(node, ast.Name):
            if node.id in {"na", "true", "false"}:
                return False
            names.add(node.id)
    if not names:
        return True

    def _eval_node(node: ast.AST, env_map: Mapping[str, float]) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body, env_map)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            return float(env_map[node.id])
        if isinstance(node, ast.UnaryOp):
            val = _eval_node(node.operand, env_map)
            return -val if isinstance(node.op, ast.USub) else val
        if isinstance(node, ast.BinOp):
            left = _eval_node(node.left, env_map)
            right = _eval_node(node.right, env_map)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
        raise ValueError("unsupported AST node")

    try:
        vals: list[float] = []
        for idx_s in range(2):
            env = {n: (float(idx_s * 7 + (pos + 2) * 3.17)) for pos, n in enumerate(sorted(names))}
            vals.append(_eval_node(parsed, env))
        return all(math.isfinite(v) for v in vals) and abs(vals[0] - vals[1]) <= 1e-12
    except (KeyError, ValueError, ZeroDivisionError, OverflowError):
        return False


def _screener_expr_is_substantive(
    title: str, series_expr: str, var_deps: Mapping[str, set[str]], code_only: str
) -> bool:
    """Reject dummy/constant/self-canceling/unstandardized screener plot expressions."""
    s = series_expr.strip()
    if not s or re.fullmatch(
        r"(?:na|true|false|[+-]?\d+(?:\.\d+)?|float\(\s*(?:na|[+-]?\d+(?:\.\d+)?)\s*\))",
        s,
    ):
        return False
    if _expr_has_trivial_self_cancel(s):
        return False
    expected_roots: dict[str, frozenset[str]] = {
        "T0_TA14_EARLY_TURN_SIG": frozenset({"early_ign_long", "early_ign_short", "upstream_sig"}),
        "T0_TA14_VOL_DELTA": frozenset({"requestVolumeDelta", "cvd_val"}),
        "T0_TA14_RVOL_BURST": frozenset({"relativeVolume", "tv_rvol"}),
        "T0_TA14_VWAP_Z_DIST": frozenset({"vwap_val", "vwap_z", "vwap"}),
        "T0_TA14_TRACK_BADGE": frozenset(
            {"calcCumulativeSeries", "track_badge", "cum_vol", "dollar_vol"}
        ),
    }
    upstream_sources_by_title: dict[str, frozenset[str]] = {
        "T0_TA14_EARLY_TURN_SIG": frozenset(
            {"relativeVolume", "requestVolumeDelta", "vwap", "er", "kama"}
        ),
        "T0_TA14_VOL_DELTA": frozenset({"requestVolumeDelta"}),
        "T0_TA14_RVOL_BURST": frozenset({"relativeVolume"}),
        "T0_TA14_VWAP_Z_DIST": frozenset({"vwap"}),
        "T0_TA14_TRACK_BADGE": frozenset({"calcCumulativeSeries", "averageAtTime"}),
    }
    needed_roots = expected_roots.get(title)
    needed_sources = upstream_sources_by_title.get(title)
    if needed_roots is None or needed_sources is None:
        return False
    rhs_by_var: dict[str, list[str]] = {}
    asgn_scr_re = re.compile(
        rf"^{_PINE_QUAL_PREFIX}(?:[A-Za-z_][A-Za-z0-9_]*\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::=|=)(?!=)\s*(.+)$"
    )
    for _, raw_st_scr in _join_pine_logical_statements(code_only):
        for st_scr in _split_top_level_args(raw_st_scr):
            st_scr = st_scr.strip()
            if not st_scr:
                continue
            m_tup_s = re.match(r"^\[([^\]]+)\]\s*=\s*(.+)$", st_scr)
            if m_tup_s:
                for lv in m_tup_s.group(1).split(","):
                    lvs = lv.strip()
                    if lvs and lvs != "_":
                        rhs_by_var.setdefault(lvs, []).append(m_tup_s.group(2))
                continue
            m_as_s = asgn_scr_re.match(st_scr)
            if m_as_s:
                rhs_by_var.setdefault(m_as_s.group(1), []).append(m_as_s.group(2))

    def _expand_aliases(expr_raw: str) -> str:
        cur_e = expr_raw.strip()
        for _ in range(4):
            changed_a = False

            def _rep_alias(m_a: re.Match[str]) -> str:
                nonlocal changed_a
                tok_a = m_a.group(0)
                rhs_l = rhs_by_var.get(tok_a)
                if not rhs_l or len(rhs_l) != 1:
                    return tok_a
                r0 = rhs_l[0].strip()
                if re.search(rf"\b{re.escape(tok_a)}\b", r0):
                    return tok_a
                changed_a = True
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\[\]]+\])?", r0):
                    return r0
                return f"({r0})"

            nxt_e = re.sub(r"(?<![.\w])[A-Za-z_][A-Za-z0-9_]*(?!\s*\()", _rep_alias, cur_e)
            cur_e = nxt_e
            if not changed_a:
                break
        return cur_e

    if _expr_has_trivial_self_cancel(_expand_aliases(s)):
        return False
    visited: set[str] = set()
    queue = list(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", s))
    saw_root = False
    saw_source = False
    while queue:
        ident = queue.pop()
        if ident in visited:
            continue
        visited.add(ident)
        if ident in needed_roots:
            saw_root = True
        if ident in needed_sources:
            saw_source = True
        for rhs_item in rhs_by_var.get(ident, ()):
            if _expr_has_trivial_self_cancel(rhs_item) or _expr_has_trivial_self_cancel(
                _expand_aliases(rhs_item)
            ):
                return False
        for nxt in var_deps.get(ident, ()):
            if nxt not in visited:
                queue.append(nxt)
    if title == "T0_TA14_VWAP_Z_DIST":
        # VWAP Z-distance MUST depend on close and VWAP spread/stdev, never raw vwap_val.
        if re.sub(r"\s+", "", s) in {"vwap_val", "vwap", "float(vwap_val)"}:
            return False
        if "close" not in visited or not ({"vwap_sd", "vwap_u1"} & visited):
            return False
    return saw_root and saw_source


def _verify_display_guards_strict(
    comments_stripped: str, code_only: str
) -> tuple[bool, bool, bool, set[str]]:
    """Verify overlay=true, ``i_show_card`` guard, VWAP default-off, clean display, and screener."""
    ind_calls = _iter_executable_pine_calls(comments_stripped, _PINE_INDICATOR_CALL_RE)
    if len(ind_calls) != 1:
        return False, False, False, set()
    try:
        ind_args_txt, _ = _extract_balanced_call_args(comments_stripped, ind_calls[0][2])
    except ValueError:
        return False, False, False, set()
    overlay_ok = False
    for a in _split_top_level_args(ind_args_txt):
        m_kw = _PINE_KWARG_RE.match(a)
        if m_kw and m_kw.group(1) == "overlay":
            overlay_ok = m_kw.group(2).strip() == "true"
            break
    if not overlay_ok:
        return False, False, False, set()

    show_card_input = _extract_input_bool_default_false(comments_stripped, code_only, "i_show_card")
    show_card_guarded = False
    if show_card_input:
        card_lines = code_only.splitlines()
        # Collect any user functions that draw into a table (table.cell OR <tbl>.cell method).
        card_helper_fns: set[str] = {"f_row"}
        _cell_call_re = re.compile(r"(?<![.\w])[A-Za-z_][A-Za-z0-9_]*\.cell\s*\(")
        fn_bodies: dict[str, str] = {}
        i_fn = 0
        while i_fn < len(card_lines):
            ln_fn = card_lines[i_fn]
            m_fdef = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*=>\s*(.*)$", ln_fn)
            if m_fdef:
                fname = m_fdef.group(1)
                b_parts = [m_fdef.group(2)]
                j_fn = i_fn + 1
                while j_fn < len(card_lines):
                    nxt_fn = card_lines[j_fn]
                    if not nxt_fn.strip():
                        j_fn += 1
                        continue
                    if (len(nxt_fn) - len(nxt_fn.lstrip(" \t"))) == 0:
                        break
                    b_parts.append(nxt_fn.strip())
                    j_fn += 1
                fn_bodies[fname] = " ".join(b_parts)
                i_fn = j_fn
                continue
            i_fn += 1
        changed = True
        while changed:
            changed = False
            for fname, fbody in fn_bodies.items():
                if fname not in card_helper_fns and (
                    _cell_call_re.search(fbody)
                    or any(
                        re.search(rf"(?<![.\w]){re.escape(hf)}\s*\(", fbody)
                        for hf in card_helper_fns
                    )
                ):
                    card_helper_fns.add(fname)
                    changed = True

        if_stack: list[tuple[int, bool]] = []
        in_fn_def = False
        saw_card_row = False
        all_card_rows_guarded = True
        idx_ln = 0
        while idx_ln < len(card_lines):
            ln = card_lines[idx_ln]
            if not ln.strip():
                idx_ln += 1
                continue
            indent = len(ln) - len(ln.lstrip(" \t"))
            if in_fn_def and indent == 0:
                in_fn_def = False
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*=>", ln):
                in_fn_def = True
                idx_ln += 1
                continue
            if in_fn_def:
                idx_ln += 1
                continue
            while if_stack and indent <= if_stack[-1][0]:
                if_stack.pop()
            m_else = re.match(r"^\s*else(?:\s+if\s+(.+))?$", ln)
            if m_else:
                if_stack.append((indent, False))
                idx_ln += 1
                continue
            m_if = re.match(r"^\s*if\s+(.+)$", ln)
            if m_if:
                cond_parts = [m_if.group(1).strip()]
                cond_depth = sum(1 for c in cond_parts[0] if c in "([") - sum(
                    1 for c in cond_parts[0] if c in ")]"
                )
                _if_cstart = re.compile(
                    r"^(?:\?|:|\)|\]|,|and\b|or\b|==|!=|<=|>=|<|>|\+|-|\*|/|%|\.(?!\d))"
                )
                _if_cend = re.compile(
                    r"(?:\?|:|:=|=|==|!=|<=|>=|(?<![:=])<|(?<![=:-])>|\band|\bor|\bnot|\+|-|\*|/|%|,)$"
                )
                j_if = idx_ln + 1
                while j_if < len(card_lines):
                    nxt_if = card_lines[j_if]
                    if not nxt_if.strip():
                        j_if += 1
                        continue
                    nxt_indent = len(nxt_if) - len(nxt_if.lstrip(" \t"))
                    nxt_s = nxt_if.strip()
                    if cond_depth > 0 or (
                        nxt_indent > indent
                        and (_if_cstart.match(nxt_s) or _if_cend.search(cond_parts[-1].rstrip()))
                    ):
                        cond_parts.append(nxt_s)
                        cond_depth += sum(1 for c in nxt_if if c in "([") - sum(
                            1 for c in nxt_if if c in ")]"
                        )
                        j_if += 1
                        continue
                    break
                full_cond = " ".join(cond_parts)
                parsed_parts = _split_top_level_and_strict(full_cond)
                has_bypass_op = bool(re.search(r"\?|:", full_cond)) or bool(
                    re.search(r"\bor\b", full_cond)
                )
                has_dangling_op = parsed_parts is None or any(
                    _if_cend.search(cp.strip()) or _if_cstart.match(cp.strip())
                    for cp in parsed_parts
                )
                is_strict_card_guard = (
                    not has_bypass_op
                    and not has_dangling_op
                    and parsed_parts is not None
                    and "i_show_card" in parsed_parts
                )
                if_stack.append((indent, is_strict_card_guard))
                idx_ln = j_if
                continue
            is_card_draw = bool(
                re.search(r"(?<![.\w])[A-Za-z_][A-Za-z0-9_]*\.cell\s*\(", ln)
            ) or any(
                bool(re.search(rf"(?<![.\w]){re.escape(hf)}\s*\(", ln)) for hf in card_helper_fns
            )
            if is_card_draw:
                saw_card_row = True
                if not any(guarded for _, guarded in if_stack):
                    all_card_rows_guarded = False
                    break
            idx_ln += 1
        show_card_guarded = saw_card_row and all_card_rows_guarded

    # Resolve display.* aliases & evaluate display masks strictly (no status_line/all).
    display_vars: dict[str, str] = {}
    _disp_asgn_re = re.compile(
        rf"^{_PINE_QUAL_PREFIX}(?:[A-Za-z_][A-Za-z0-9_]*\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::=|=)(?!=)\s*(.+)$"
    )
    for _, st_d in _join_pine_logical_statements(code_only):
        m_da = _disp_asgn_re.match(st_d)
        if m_da:
            display_vars[m_da.group(1)] = m_da.group(2).strip()

    _SAFE_DISPLAY_FLAGS = frozenset(
        {"display.pane", "display.data_window", "display.price_scale", "display.none"}
    )

    def _is_safe_display_expr(expr: str, *, require_data_window: bool = False) -> bool:
        seen_d: set[str] = set()
        cur = expr.strip()
        for _ in range(8):
            if cur in display_vars and cur not in seen_d:
                seen_d.add(cur)
                cur = display_vars[cur]
            else:
                break
        toks = re.findall(r"display\.[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*", cur)
        # Only admit additive `+` combinations strictly over _SAFE_DISPLAY_FLAGS.
        stripped_d = cur.strip()
        if not stripped_d or any(op in stripped_d for op in ("-", "^", "|", "&", "?", ":")):
            return False
        parts_d = [p_d.strip() for p_d in stripped_d.split("+") if p_d.strip()]
        if not parts_d or not all(p_d in _SAFE_DISPLAY_FLAGS for p_d in parts_d):
            return False
        if "display.status_line" in toks or "display.all" in toks:
            return False
        if require_data_window:
            return "display.data_window" in parts_d
        return "display.pane" in parts_d or "display.data_window" in parts_d

    def _has_clean_display_kw(args_text: str, *, require_data_window: bool = False) -> bool:
        kw_display: str | None = None
        for a in _split_top_level_args(args_text):
            m_kw = _PINE_KWARG_RE.match(a)
            if m_kw and m_kw.group(1) == "display":
                kw_display = m_kw.group(2).strip()
                break
        if not kw_display:
            return False
        return _is_safe_display_expr(kw_display, require_data_window=require_data_window)

    _AUTH_SCREENER_TITLES = frozenset(
        col.plot_title for col in _tv_layout.get_screener_column_contract()
    )

    def _parse_plot_args_strict(
        pargs_in: str,
    ) -> tuple[str, str, str, str, str | None, list[str], dict[str, str]]:
        parts_p = _split_top_level_args(pargs_in)
        pos_p: list[str] = []
        kw_p: dict[str, str] = {}
        for a_p in parts_p:
            m_kp = _PINE_KWARG_RE.match(a_p)
            if m_kp:
                kw_p[m_kp.group(1)] = m_kp.group(2).strip()
            else:
                pos_p.append(a_p.strip())
        ser_p = kw_p.get("series") or (pos_p[0] if pos_p else "")
        ttl_raw = kw_p.get("title") or (pos_p[1] if len(pos_p) >= 2 else "")
        ttl_p = _unquote_single_pine_string(ttl_raw) or ""
        clr_p = (kw_p.get("color") or (pos_p[2] if len(pos_p) >= 3 else "")).strip()
        off_p = (kw_p.get("offset") or (pos_p[7] if len(pos_p) >= 8 else "0")).strip()
        disp_p = (
            kw_p.get("display") if "display" in kw_p else (pos_p[11] if len(pos_p) >= 12 else None)
        )
        return ser_p, ttl_p, clr_p, off_p, disp_p, pos_p, kw_p

    plot_vwap_input = _extract_input_bool_default_false(comments_stripped, code_only, "i_plot_vwap")
    var_deps_disp = _collect_pine_var_deps(code_only)
    plot_calls = _iter_executable_pine_calls(comments_stripped, _PINE_PLOT_ONLY_CALL_RE)
    vwap_call_args_list: list[str] = []
    extra_vwap_or_dirty = False
    exec_screener_titles: set[str] = set()
    seen_kama_count = 0
    seen_scr_titles: list[str] = []
    for _, _, open_idx in plot_calls:
        try:
            pargs, _ = _extract_balanced_call_args(comments_stripped, open_idx)
        except ValueError:
            return False, False, False, set()
        if not pargs.strip():
            continue
        series_expr, t_val, clr_val, off_val, disp_expr, pos_args, kw_map = _parse_plot_args_strict(
            pargs
        )
        if any("display.status_line" in pa or "display.all" in pa for pa in pos_args[1:]):
            extra_vwap_or_dirty = True
        if disp_expr is not None and not _is_safe_display_expr(disp_expr):
            extra_vwap_or_dirty = True
        if off_val not in {"0", "+0", "-0"}:
            extra_vwap_or_dirty = True

        is_kama = (
            series_expr == "tv_kama"
            and t_val == "Official ta/14 KAMA"
            and clr_val != "na"
            and off_val in {"0", "+0", "-0"}
            and (disp_expr is None or _is_safe_display_expr(disp_expr))
        )
        is_vwap = bool(re.fullmatch(r"i_plot_vwap\s*\?\s*vwap_val\s*:\s*na", series_expr)) and (
            t_val in {"", "Official Session VWAP"}
            and off_val in {"0", "+0", "-0"}
            and disp_expr is not None
            and _is_safe_display_expr(disp_expr)
        )
        is_screener = t_val in _AUTH_SCREENER_TITLES
        is_na_helper = clr_val == "na" and (disp_expr is None or _is_safe_display_expr(disp_expr))
        if is_kama:
            seen_kama_count += 1
        elif is_vwap:
            vwap_call_args_list.append(pargs)
        elif is_screener:
            seen_scr_titles.append(t_val)
            if (
                disp_expr is None
                or disp_expr.strip() != "display.data_window"
                or off_val not in {"0", "+0", "-0"}
                or not _screener_expr_is_substantive(t_val, series_expr, var_deps_disp, code_only)
            ):
                extra_vwap_or_dirty = True
            else:
                exec_screener_titles.add(t_val)
        elif not is_na_helper:
            extra_vwap_or_dirty = True
        if (
            (not is_screener)
            and (not is_vwap)
            and (
                _var_depends_on_ident(series_expr, "vwap_val", var_deps_disp)
                or _var_depends_on_ident(series_expr, "vwap", var_deps_disp)
            )
        ):
            extra_vwap_or_dirty = True
    if seen_kama_count != 1 or len(seen_scr_titles) != len(set(seen_scr_titles)):
        extra_vwap_or_dirty = True
    plot_vwap_default_false = (
        plot_vwap_input and len(vwap_call_args_list) == 1 and not extra_vwap_or_dirty
    )

    shape_like_calls = _iter_executable_pine_calls(
        comments_stripped,
        re.compile(r"(?<![.\w])(plotshape|plotchar|plotbar|plotcandle|plotarrow)\s*\("),
    )
    all_shape_like_args: list[str] = []
    plotshape_args_list: list[str] = []
    plotshape_series_seen: set[str] = set()
    for fn_name, _, open_idx in shape_like_calls:
        try:
            ps_args, _ = _extract_balanced_call_args(comments_stripped, open_idx)
        except ValueError:
            return False, False, False, set()
        all_shape_like_args.append(ps_args)
        ps_parts = _split_top_level_args(ps_args)
        ps_pos: list[str] = []
        ps_kw: dict[str, str] = {}
        for pa in ps_parts:
            m_pk = _PINE_KWARG_RE.match(pa)
            if m_pk:
                ps_kw[m_pk.group(1)] = m_pk.group(2).strip()
            else:
                ps_pos.append(pa.strip())
        ps_series = ps_kw.get("series") or (ps_pos[0] if ps_pos else "")
        if fn_name in {"plotbar", "plotcandle"} and (
            _var_depends_on_ident(ps_series, "vwap_val", var_deps_disp)
            or _var_depends_on_ident(ps_series, "vwap", var_deps_disp)
        ):
            extra_vwap_or_dirty = True
        if fn_name == "plotshape":
            plotshape_args_list.append(ps_args)
            expected_ps_meta: dict[str, tuple[str, str, str]] = {
                "early_ign_long": (
                    "Pure Upstream Early Ignition Long",
                    "shape.triangleup",
                    "location.belowbar",
                ),
                "early_ign_short": (
                    "Pure Upstream Early Ignition Short",
                    "shape.triangledown",
                    "location.abovebar",
                ),
                "chase_warn": (
                    "Pure Upstream Chase Exhaustion",
                    "shape.xcross",
                    "location.abovebar",
                ),
            }
            if ps_series not in expected_ps_meta or ps_series in plotshape_series_seen:
                extra_vwap_or_dirty = True
            else:
                plotshape_series_seen.add(ps_series)
                exp_title, exp_style, exp_loc = expected_ps_meta[ps_series]
                ps_title = _unquote_single_pine_string(ps_kw.get("title", "")) or (
                    _unquote_single_pine_string(ps_pos[1]) if len(ps_pos) >= 2 else ""
                )
                ps_style = ps_kw.get("style", "") or (ps_pos[2] if len(ps_pos) >= 3 else "")
                ps_loc = ps_kw.get("location", "") or (ps_pos[3] if len(ps_pos) >= 4 else "")
                ps_offset = (
                    ps_kw.get("offset") or (ps_pos[5] if len(ps_pos) >= 6 else "0")
                ).strip()
                if "display" not in ps_kw or "display.pane" not in ps_kw["display"]:
                    extra_vwap_or_dirty = True
                if (
                    ps_title != exp_title
                    or ps_style != exp_style
                    or ps_loc != exp_loc
                    or ps_offset not in {"0", "+0", "-0"}
                ):
                    extra_vwap_or_dirty = True
        else:
            extra_vwap_or_dirty = True

    clean_status_line = (
        not extra_vwap_or_dirty
        and len(plotshape_args_list) == len(_ALLOWED_ALERT_SIGNAL_VARS)
        and plotshape_series_seen == _ALLOWED_ALERT_SIGNAL_VARS
        and bool(vwap_call_args_list)
        and all(_has_clean_display_kw(a) for a in (*all_shape_like_args, *vwap_call_args_list))
    )
    return show_card_guarded, plot_vwap_default_false, clean_status_line, exec_screener_titles


class PineCompanionCockpitSummary(BaseModel):
    """Canonical #462 Pine v6 companion & Institutional 2-Pane summary from layout manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    script_path: str = _tv_layout.V2_COMPANION_REL_PATH
    loc: StrictInt = 0
    plot_slots: StrictInt = 0
    max_plot_slots: StrictInt = _tv_layout.V2_COMPANION_MAX_PLOT_SLOTS
    request_calls: StrictInt = 0
    alertcondition_count: StrictInt = 0
    raw_alert_calls: StrictInt | None = None
    show_card_default_false: StrictBool = False
    plot_vwap_default_false: StrictBool = False
    clean_status_line: StrictBool = False
    min_price_pane_height_pct: StrictInt = _tv_layout.MIN_PRICE_PANE_HEIGHT_PCT
    max_lower_subpanes: StrictInt = _tv_layout.MAX_LOWER_SUBPANES
    admitted_ta_pin: str = "UNKNOWN"
    cdp_token_count: StrictInt | None = None
    custom_block_count: StrictInt | None = None
    passes_v2_contract: StrictBool = False


def _unverified_pine_summary() -> PineCompanionCockpitSummary:
    """Return an explicitly unverified/failed summary without fabricating nominal values."""
    return PineCompanionCockpitSummary(
        loc=0,
        plot_slots=0,
        request_calls=0,
        alertcondition_count=0,
        raw_alert_calls=None,
        show_card_default_false=False,
        plot_vwap_default_false=False,
        clean_status_line=False,
        admitted_ta_pin="UNKNOWN",
        cdp_token_count=None,
        custom_block_count=None,
        passes_v2_contract=False,
    )


def _audit_pine_companion_from_bytes(
    companion_bytes: bytes,
    admitted_libs: frozenset[str],
    rel_display: str,
) -> PineCompanionCockpitSummary:
    """Perform single-pass immutable audit on Pine companion bytes (zero TOCTOU re-reads)."""
    try:
        raw_src = companion_bytes.decode("utf-8")
        comments_stripped, code_only = _strip_pine_comments_and_strings(raw_src)
    except (UnicodeDecodeError, ValueError):
        return _unverified_pine_summary()

    lines = raw_src.splitlines()
    loc = len(lines)
    non_empty_lines = [ln for ln in lines if ln.strip()]
    is_v6 = bool(non_empty_lines) and bool(re.fullmatch(r"//@version=6\s*", non_empty_lines[0]))

    paren_bal = 0
    brack_bal = 0
    for ch in code_only:
        if ch == "(":
            paren_bal += 1
        elif ch == ")":
            paren_bal -= 1
            if paren_bal < 0:
                return _unverified_pine_summary()
        elif ch == "[":
            brack_bal += 1
        elif ch == "]":
            brack_bal -= 1
            if brack_bal < 0:
                return _unverified_pine_summary()
    if paren_bal != 0 or brack_bal != 0:
        return _unverified_pine_summary()

    parsed_imports: list[tuple[str, str]] = []
    import_malformed = False
    code_lines_no_imports: list[str] = []
    for ln in code_only.splitlines():
        if re.match(r"^\s*import\b", ln):
            m_imp = _PINE_IMPORT_LINE_RE.match(ln)
            if not m_imp:
                import_malformed = True
            else:
                lib_id = m_imp.group(1)
                alias = m_imp.group(2) or lib_id.split("/")[1]
                parsed_imports.append((lib_id, alias))
        else:
            code_lines_no_imports.append(ln)
    body_no_imports = "\n".join(code_lines_no_imports)
    lib_ids = [lib_id for lib_id, _ in parsed_imports]
    aliases = [alias for _, alias in parsed_imports]
    imports_unique = len(lib_ids) == len(set(lib_ids)) and len(aliases) == len(set(aliases))

    unused_imports = False
    unverified_imports = False
    unverified_calls = False
    for lib_id, alias in parsed_imports:
        used_fns = sorted(
            set(
                re.findall(
                    rf"\b{re.escape(alias)}\.([A-Za-z_][A-Za-z0-9_]*)\s*\(",
                    body_no_imports,
                )
            )
        )
        if not used_fns:
            unused_imports = True
        if (
            lib_id in _tv_layout.BANNED_OR_NONEXISTENT_LIBRARIES
            or lib_id not in _tv_layout.VERIFIED_UPSTREAM_LIBRARY_EXPORTS
        ):
            unverified_imports = True
        else:
            allowed_fns = _tv_layout.VERIFIED_UPSTREAM_LIBRARY_EXPORTS[lib_id]
            if any(fn not in allowed_fns for fn in used_fns):
                unverified_calls = True

    exact_pins_ok = (
        not import_malformed
        and imports_unique
        and len(lib_ids) == len(_REQUIRED_COMPANION_PINS)
        and set(lib_ids) == _REQUIRED_COMPANION_PINS
        and _REQUIRED_COMPANION_PINS.issubset(admitted_libs)
        and not unused_imports
        and not unverified_imports
        and not unverified_calls
    )
    ta_pin = next((imp for imp in lib_ids if imp.startswith("TradingView/ta/")), "UNKNOWN")

    try:
        plot_slots = _count_pine_plot_slots_strict(code_only)
    except ValueError:
        return _unverified_pine_summary()

    exec_req_calls = _iter_executable_pine_calls(comments_stripped, _PINE_REQ_CALL_RE)
    only_approved_sec_calls = all(fn_n == "request.security" for fn_n, _, _ in exec_req_calls)
    req_calls = sum(1 for fn_n, _, _ in exec_req_calls if fn_n == "request.security")
    has_two_idx = only_approved_sec_calls and _verify_htf_request_causal_bindings(code_only)
    raw_alert_calls = len(_RAW_ALERT_CALL_RE.findall(code_only))
    ac_count, ac_payloads_ok = _verify_alertconditions_strict(comments_stripped, code_only)

    show_card_default_false, plot_vwap_default_false, clean_status_line, screener_titles = (
        _verify_display_guards_strict(comments_stripped, code_only)
    )
    expected_titles = {col.plot_title for col in _tv_layout.get_screener_column_contract()}
    screener_ok = expected_titles.issubset(screener_titles)

    has_lookahead_on = "barmerge.lookahead_on" in code_only
    str_const_vars: dict[str, str] = {}
    str_const_fns: dict[str, str] = {}

    def _eval_pine_str_expr(expr: str) -> str | None:
        s_ex = expr.strip()
        if not s_ex:
            return None
        plus_parts: list[str] = []
        buf_p: list[str] = []
        par_d = 0
        q_c: str | None = None
        esc_p = False
        for ch in s_ex:
            if q_c is not None:
                buf_p.append(ch)
                if esc_p:
                    esc_p = False
                elif ch == "\\":
                    esc_p = True
                elif ch == q_c:
                    q_c = None
                continue
            if ch in {'"', "'"}:
                q_c = ch
                buf_p.append(ch)
            elif ch in "([":
                par_d += 1
                buf_p.append(ch)
            elif ch in ")]":
                par_d = max(0, par_d - 1)
                buf_p.append(ch)
            elif ch == "+" and par_d == 0:
                plus_parts.append("".join(buf_p).strip())
                buf_p = []
            else:
                buf_p.append(ch)
        plus_parts.append("".join(buf_p).strip())
        out_parts: list[str] = []
        for part in plus_parts:
            uq = _unquote_single_pine_string(part)
            if uq is not None:
                out_parts.append(uq)
                continue
            m_call = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*\)", part)
            if m_call and m_call.group(1) in str_const_fns:
                out_parts.append(str_const_fns[m_call.group(1)])
                continue
            if part in str_const_vars:
                out_parts.append(str_const_vars[part])
                continue
            return None
        return "".join(out_parts)

    cs_lines = comments_stripped.splitlines()
    fn_bodies_str: dict[str, list[str]] = {}
    i_sf = 0
    while i_sf < len(cs_lines):
        ln_sf = cs_lines[i_sf]
        m_sf = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*\)\s*=>\s*(.*)$", ln_sf.strip())
        if m_sf:
            fn_n = m_sf.group(1)
            fn_b: list[str] = [m_sf.group(2).strip()] if m_sf.group(2).strip() else []
            b_ind = len(ln_sf) - len(ln_sf.lstrip(" \t"))
            j_sf = i_sf + 1
            while j_sf < len(cs_lines):
                nxt_sf = cs_lines[j_sf]
                if not nxt_sf.strip():
                    j_sf += 1
                    continue
                if len(nxt_sf) - len(nxt_sf.lstrip(" \t")) <= b_ind:
                    break
                fn_b.append(nxt_sf.strip())
                j_sf += 1
            fn_bodies_str[fn_n] = fn_b
            i_sf = j_sf
            continue
        i_sf += 1

    str_asgn_re = re.compile(
        r"^(?:(?:var|varip|series|simple|const)\s+)*(?:string\s+)?"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*(:=|\+=|=)(?!=)\s*(.+)$"
    )
    cand_1t_stmts = [
        sub_st.strip()
        for _, raw_st_1t in _join_pine_logical_statements(comments_stripped)
        for sub_st in _split_top_level_args(raw_st_1t)
        if sub_st.strip()
    ]
    _tf_raw_exprs: dict[str, list[str]] = {}
    for stmt_tf in cand_1t_stmts:
        m_stf = str_asgn_re.match(stmt_tf)
        if m_stf:
            lhs_tf = m_stf.group(1)
            op_tf = m_stf.group(2)
            rhs_tf = m_stf.group(3).strip()
            _tf_raw_exprs.setdefault(lhs_tf, [])
            if op_tf == "+=":
                if _tf_raw_exprs[lhs_tf]:
                    combined_rhs = f"{_tf_raw_exprs[lhs_tf][-1]} + {rhs_tf}"
                    _tf_raw_exprs[lhs_tf][-1] = combined_rhs
                if rhs_tf not in _tf_raw_exprs[lhs_tf]:
                    _tf_raw_exprs[lhs_tf].append(rhs_tf)
            elif rhs_tf not in _tf_raw_exprs[lhs_tf]:
                _tf_raw_exprs[lhs_tf].append(rhs_tf)
    for _pass in range(3):
        for fn_n, fn_b in fn_bodies_str.items():
            if any('"1T"' in bl or "'1T'" in bl for bl in fn_b):
                str_const_fns[fn_n] = "1T"
            elif len(fn_b) == 1:
                ev_fn = _eval_pine_str_expr(fn_b[0])
                if ev_fn is not None:
                    str_const_fns[fn_n] = ev_fn
        for lhs_s, rhs_list in _tf_raw_exprs.items():
            if any('"1T"' in rhs_s or "'1T'" in rhs_s for rhs_s in rhs_list):
                str_const_vars[lhs_s] = "1T"
            elif len(rhs_list) == 1:
                ev_s = _eval_pine_str_expr(rhs_list[0])
                if ev_s is not None:
                    str_const_vars[lhs_s] = ev_s

    def _verify_i_htf_tf_safe() -> bool:
        exprs = _tf_raw_exprs.get("i_htf_tf", [])
        if len(exprs) != 1:
            return False
        htf_calls = _iter_executable_pine_calls(
            comments_stripped,
            re.compile(r"\bi_htf_tf\s*=\s*(input\.timeframe)\s*\("),
        )
        if len(htf_calls) != 1:
            return False
        open_p = htf_calls[0][2]
        try:
            in_args_txt, close_p = _extract_balanced_call_args(comments_stripped, open_p)
        except ValueError:
            return False
        rhs_htf = exprs[0].strip()
        while rhs_htf.startswith("(") and rhs_htf.endswith(")"):
            rhs_htf = rhs_htf[1:-1].strip()
        if not re.match(r"^input\.timeframe\s*\(", rhs_htf) or close_p <= open_p:
            return False
        try:
            _, rhs_end = _extract_balanced_call_args(rhs_htf, rhs_htf.find("("))
        except ValueError:
            return False
        if rhs_htf[rhs_end:].strip() != "":
            return False
        if '"1T"' in in_args_txt.upper() or "'1T'" in in_args_txt.upper():
            return False
        in_parts = _split_top_level_args(in_args_txt)
        defval_s: str | None = None
        opts_raw: str | None = None
        pos_in: list[str] = []
        for a_in in in_parts:
            m_ki = _PINE_KWARG_RE.match(a_in)
            if m_ki and m_ki.group(1) == "defval":
                defval_s = m_ki.group(2).strip()
            elif m_ki and m_ki.group(1) == "options":
                opts_raw = m_ki.group(2).strip()
            elif not m_ki:
                pos_in.append(a_in.strip())
        if opts_raw is None and len(pos_in) >= 3 and pos_in[2].startswith("["):
            opts_raw = pos_in[2]
        if opts_raw is not None:
            inner_opts = opts_raw.strip()
            if inner_opts.startswith("[") and inner_opts.endswith("]"):
                inner_opts = inner_opts[1:-1]
            for opt_item in _split_top_level_args(inner_opts):
                opt_lit = _eval_pine_str_expr(opt_item)
                if opt_lit is not None and opt_lit.strip().upper() == "1T":
                    return False
        chosen_tf = defval_s if defval_s is not None else (pos_in[0] if pos_in else "")
        lit = _eval_pine_str_expr(chosen_tf)
        return lit is not None and lit.strip().upper() != "1T"

    _i_htf_tf_safe = _verify_i_htf_tf_safe()
    _SAFE_TF_INPUTS = (
        frozenset({"i_htf_tf", "timeframe.period"})
        if _i_htf_tf_safe
        else frozenset({"timeframe.period"})
    )

    def _strip_outer_parens(expr_s: str) -> str:
        s_out = expr_s.strip()
        while s_out.startswith("(") and s_out.endswith(")"):
            par_o = 0
            q_o: str | None = None
            enclosed = True
            for idx_o, ch_o in enumerate(s_out):
                if q_o is not None:
                    if ch_o == q_o and s_out[idx_o - 1] != "\\":
                        q_o = None
                    continue
                if ch_o in {'"', "'"}:
                    q_o = ch_o
                elif ch_o in "([":
                    par_o += 1
                elif ch_o in ")]":
                    par_o -= 1
                    if par_o == 0 and idx_o < len(s_out) - 1:
                        enclosed = False
                        break
            if not enclosed or par_o != 0:
                break
            s_out = s_out[1:-1].strip()
        return s_out

    def _collect_tf_branches_safe(expr_b: str, visited_b: frozenset[str] = frozenset()) -> bool:
        ex_b = _strip_outer_parens(expr_b)
        if not ex_b:
            return False
        if ex_b in _SAFE_TF_INPUTS:
            return True
        if ex_b in _tf_raw_exprs:
            if ex_b in visited_b:
                return False
            next_v = visited_b | {ex_b}
            return all(_collect_tf_branches_safe(rhs_e, next_v) for rhs_e in _tf_raw_exprs[ex_b])
        ev_b = _eval_pine_str_expr(ex_b)
        if ev_b is not None:
            return ev_b.strip().upper() != "1T"
        # Find the first top-level ternary `?` (outside quotes and parens) so
        # `cond ? then_ex : else_ex` checks BOTH branches fail-closed.
        q_pos = -1
        par_q = 0
        q_qt: str | None = None
        for idx_q, ch_q in enumerate(ex_b):
            if q_qt is not None:
                if ch_q == q_qt and ex_b[idx_q - 1] != "\\":
                    q_qt = None
                continue
            if ch_q in {'"', "'"}:
                q_qt = ch_q
            elif ch_q in "([":
                par_q += 1
            elif ch_q in ")]":
                par_q = max(0, par_q - 1)
            elif ch_q == "?" and par_q == 0:
                q_pos = idx_q
                break
        if q_pos > 0:
            # Find matching top-level `:` after `?`
            par_t = 0
            q_lit: str | None = None
            depth_q = 0
            for idx_t in range(q_pos, len(ex_b)):
                ch_t = ex_b[idx_t]
                if q_lit is not None:
                    if ch_t == q_lit and ex_b[idx_t - 1] != "\\":
                        q_lit = None
                    continue
                if ch_t in {'"', "'"}:
                    q_lit = ch_t
                elif ch_t in "([":
                    par_t += 1
                elif ch_t in ")]":
                    par_t = max(0, par_t - 1)
                elif ch_t == "?" and par_t == 0:
                    depth_q += 1
                elif ch_t == ":" and par_t == 0:
                    depth_q -= 1
                    if depth_q == 0:
                        b_true = ex_b[q_pos + 1 : idx_t].strip()
                        b_false = ex_b[idx_t + 1 :].strip()
                        return _collect_tf_branches_safe(
                            b_true, visited_b
                        ) and _collect_tf_branches_safe(b_false, visited_b)
            return False
        if ex_b in _tf_raw_exprs and ex_b not in visited_b:
            next_v = visited_b | {ex_b}
            return all(_collect_tf_branches_safe(rhs_e, next_v) for rhs_e in _tf_raw_exprs[ex_b])
        return False

    has_1t = False
    for fn_c, _, call_open_idx in (
        *exec_req_calls,
        *_iter_executable_pine_calls(comments_stripped, _PINE_RVD_CALL_RE),
    ):
        try:
            call_args_txt, _ = _extract_balanced_call_args(comments_stripped, call_open_idx)
        except ValueError:
            has_1t = True
            break
        parts_tf = _split_top_level_args(call_args_txt)
        pos_tf: list[str] = []
        kw_tf: dict[str, str] = {}
        for a_tf in parts_tf:
            m_kt = _PINE_KWARG_RE.match(a_tf)
            if m_kt:
                kw_tf[m_kt.group(1)] = m_kt.group(2).strip()
            else:
                pos_tf.append(a_tf.strip())
        if fn_c == "requestVolumeDelta":
            tf_exprs_to_chk = [
                kw_tf.get("lowerTimeframe") or (pos_tf[0] if pos_tf else ""),
            ]
            anchor_tf = kw_tf.get("anchorTimeframe") or (pos_tf[1] if len(pos_tf) >= 2 else None)
            if anchor_tf is not None:
                tf_exprs_to_chk.append(anchor_tf)
        else:
            tf_exprs_to_chk = [
                kw_tf.get("timeframe") or (pos_tf[1] if len(pos_tf) >= 2 else ""),
            ]
        if any(not _collect_tf_branches_safe(tfe) for tfe in tf_exprs_to_chk):
            has_1t = True
            break
        if '"1T"' in call_args_txt or "'1T'" in call_args_txt:
            has_1t = True
            break
        for raw_arg_tf in parts_tf:
            val_tf = (
                raw_arg_tf.split("=", 1)[1].strip()
                if _PINE_KWARG_RE.match(raw_arg_tf)
                else raw_arg_tf.strip()
            )
            ev_any_tf = _eval_pine_str_expr(val_tf)
            if ev_any_tf is not None and ev_any_tf.strip().upper() == "1T":
                has_1t = True
                break
        if has_1t:
            break
    has_varip = bool(re.search(r"\bvarip\b", code_only))
    has_confirmed = "barstate.isconfirmed" in code_only
    has_risk_dup = bool(_tv_layout._DUPLICATED_RISK_MATH_RE.search(code_only))
    has_clock = bool(_tv_layout._HAND_ROLLED_CLOCK_RE.search(code_only))
    var_deps_all = _collect_pine_var_deps(code_only)
    tainted_all = _collect_tainted_htf_roots(code_only)
    raw_ign_exprs = _tv_layout._RAW_IGNITION_LINE_RE.findall(code_only)
    mtf_delays_ignition = any(
        _expr_depends_on_lagging_mtf(expr, var_deps_all, tainted_all) for expr in raw_ign_exprs
    )

    _cdp_re = re.compile(
        r"(?:(?::9223\b)|127\.0\.0\.1:9223|localhost:9223|ws://|wss://|devtools|playwright|chromium|remote[-_]debugging)",
        re.IGNORECASE,
    )
    cdp_token_count = len(_cdp_re.findall(raw_src))
    _all_plot_exec = _iter_executable_pine_calls(comments_stripped, _PINE_PLOT_ONLY_CALL_RE)
    _auth_scr_titles_b = frozenset(
        col.plot_title for col in _tv_layout.get_screener_column_contract()
    )
    _visible_custom_plots = 0
    _seen_b_titles: set[str] = set()
    for _, _, _p_open in _all_plot_exec:
        try:
            _p_args, _ = _extract_balanced_call_args(comments_stripped, _p_open)
        except ValueError:
            _visible_custom_plots += 1
            continue
        _p_parts = _split_top_level_args(_p_args)
        _p_pos: list[str] = []
        _p_kw: dict[str, str] = {}
        for _pa in _p_parts:
            _pm = _PINE_KWARG_RE.match(_pa)
            if _pm:
                _p_kw[_pm.group(1)] = _pm.group(2).strip()
            else:
                _p_pos.append(_pa.strip())
        _p_ser = _p_kw.get("series") or (_p_pos[0] if _p_pos else "")
        _p_title = _unquote_single_pine_string(_p_kw.get("title", "")) or (
            _unquote_single_pine_string(_p_pos[1]) if len(_p_pos) >= 2 else ""
        )
        _p_clr = (_p_kw.get("color") or (_p_pos[2] if len(_p_pos) >= 3 else "")).strip()
        _p_off = (_p_kw.get("offset") or (_p_pos[7] if len(_p_pos) >= 8 else "0")).strip()
        _p_disp = (
            _p_kw.get("display")
            if "display" in _p_kw
            else (_p_pos[11] if len(_p_pos) >= 12 else None)
        )
        _off_ok = _p_off in {"0", "+0", "-0"}
        _disp_clean = _p_disp is None or (
            "display.status_line" not in _p_disp and "display.all" not in _p_disp
        )
        _has_na_color = _p_clr == "na" and _disp_clean
        _is_kama_b = (
            _p_ser == "tv_kama"
            and _p_title == "Official ta/14 KAMA"
            and _p_clr != "na"
            and _off_ok
            and _disp_clean
            and "KAMA" not in _seen_b_titles
        )
        _is_vwap_b = (
            bool(re.fullmatch(r"i_plot_vwap\s*\?\s*vwap_val\s*:\s*na", _p_ser))
            and _p_title in {"", "Official Session VWAP"}
            and _off_ok
            and _p_disp is not None
            and _disp_clean
            and "VWAP" not in _seen_b_titles
        )
        _is_scr_b = (
            _p_title in _auth_scr_titles_b
            and _off_ok
            and (_p_disp or "").strip() == "display.data_window"
            and _p_title not in _seen_b_titles
        )
        if _is_kama_b:
            _seen_b_titles.add("KAMA")
        elif _is_vwap_b:
            _seen_b_titles.add("VWAP")
        elif _is_scr_b:
            _seen_b_titles.add(_p_title)
        elif not _has_na_color:
            _visible_custom_plots += 1
    _all_shape_exec = _iter_executable_pine_calls(
        comments_stripped,
        re.compile(r"(?<![.\w])(plotshape|plotchar|plotbar|plotcandle|plotarrow)\s*\("),
    )
    _extra_paint_calls = _iter_executable_pine_calls(
        comments_stripped,
        re.compile(r"(?<![.\w])(barcolor|bgcolor|hline)\s*\("),
    )
    custom_block_count = (
        _visible_custom_plots
        + max(0, len(_all_shape_exec) - 3)
        + len(_extra_paint_calls)
        + int(bool(unverified_calls))
        + int(bool(has_risk_dup))
        + int(bool(has_clock))
    )
    slot_ceiling = min(
        _tv_layout.V2_COMPANION_MAX_PLOT_SLOTS,
        _tv_layout.TV_HARD_PLOT_SLOT_LIMIT,
    )
    passes = (
        cdp_token_count == 0
        and custom_block_count == 0
        and (
            is_v6
            and 0 < loc < _tv_layout.V2_COMPANION_MAX_LOC
            and 1 <= plot_slots <= slot_ceiling
            and 1 <= req_calls <= _V2_COMPANION_MAX_REQUEST_CALLS
            and exact_pins_ok
            and raw_alert_calls == 0
            and ac_count == 3
            and ac_payloads_ok
            and screener_ok
            and not has_lookahead_on
            and not has_1t
            and not has_varip
            and has_confirmed
            and has_two_idx
            and not mtf_delays_ignition
            and show_card_default_false
            and plot_vwap_default_false
            and clean_status_line
            and not has_risk_dup
            and not has_clock
        )
    )
    return PineCompanionCockpitSummary(
        script_path=rel_display,
        loc=loc,
        plot_slots=plot_slots,
        max_plot_slots=_tv_layout.V2_COMPANION_MAX_PLOT_SLOTS,
        request_calls=req_calls,
        alertcondition_count=ac_count,
        raw_alert_calls=raw_alert_calls,
        show_card_default_false=show_card_default_false,
        plot_vwap_default_false=plot_vwap_default_false,
        clean_status_line=clean_status_line,
        min_price_pane_height_pct=_tv_layout.MIN_PRICE_PANE_HEIGHT_PCT,
        max_lower_subpanes=_tv_layout.MAX_LOWER_SUBPANES,
        admitted_ta_pin=ta_pin,
        cdp_token_count=cdp_token_count,
        custom_block_count=custom_block_count,
        passes_v2_contract=passes,
    )


def load_pine_companion_summary(
    repo_root: Path | None = None,
    *,
    _admitted_libs_override: frozenset[str] | None = None,
) -> PineCompanionCockpitSummary:
    """Audit the live canonical #462 Pine companion via a single immutable byte read."""
    resolved = repo_root if repo_root is not None else Path(__file__).resolve().parents[3]
    companion_path = resolved / _tv_layout.V2_COMPANION_REL_PATH
    try:
        _assert_no_symlink_ancestors(resolved)
        companion_bytes = _read_regular_bytes_strict(companion_path)
        admitted_libs = (
            _admitted_libs_override
            if _admitted_libs_override is not None
            else _load_admitted_tv_libraries_strict(resolved)
        )
    except (OSError, ValueError, RecursionError, _tv_layout.UpstreamMapAdmissionError):
        return _unverified_pine_summary()
    try:
        rel_display = companion_path.resolve().relative_to(resolved.resolve()).as_posix()
    except ValueError:
        rel_display = companion_path.as_posix()
    return _audit_pine_companion_from_bytes(companion_bytes, admitted_libs, rel_display)


class RiskKernelImmutabilityError(RuntimeError):
    """Raised fail-closed when immutable ``src/tier0_sota/risk.py`` diverges."""


def verify_risk_kernel_sha256() -> str:
    """Verify loaded ``tier0_sota.risk`` file SHA-256 and runtime safety constants."""
    risk_file = getattr(_risk, "__file__", None)
    if not isinstance(risk_file, str) or not risk_file:
        raise RiskKernelImmutabilityError("Loaded tier0_sota.risk module has no __file__")
    target = Path(risk_file)
    try:
        risk_bytes = _read_regular_bytes_strict(target)
    except (OSError, ValueError) as exc:
        raise RiskKernelImmutabilityError(
            f"Risk kernel file invalid or symlink at {target}"
        ) from exc
    digest = hashlib.sha256(risk_bytes).hexdigest()
    if not hmac.compare_digest(digest, EXPECTED_RISK_KERNEL_SHA256):
        raise RiskKernelImmutabilityError(
            f"Risk kernel SHA-256 mismatch: expected {EXPECTED_RISK_KERNEL_SHA256}, got {digest}"
        )
    if (
        getattr(_risk, "MAX_STOP_LOSS_PCT", None) != Decimal("0.0200")
        or getattr(_risk, "MAX_STOP_LOSS_BPS", None) != 200
        or getattr(_risk, "DAILY_DRAWDOWN_BREAKER_PCT", None) != Decimal("0.0150")
    ):
        raise RiskKernelImmutabilityError(
            "Loaded tier0_sota.risk runtime constants diverged from immutable Tier-0 bounds"
        )
    return digest


def sanitize_display_text(raw: Any) -> str:
    """Strip any raw broker account IDs, API key prefixes, or email addresses before UI display."""
    text = str(raw) if raw is not None else ""
    text = _EMAIL_RE.sub("<REDACTED_EMAIL>", text)
    text = _ACCOUNT_ID_RE.sub("<REDACTED_ID>", text)
    return text


def normalize_side(raw: Any) -> Literal["LONG", "SHORT"] | None:
    """Normalize BUY/LONG -> LONG and SELL/SHORT -> SHORT; return None fail-closed on unknown."""
    if not isinstance(raw, str):
        return None
    return _SIDE_MAP.get(raw.strip().upper())


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    return value if type(value) is int else None


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return num if math.isfinite(num) else None


def _first_finite_float(row: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    """Return the first present finite float without skipping valid ``0.0`` values."""
    for key in keys:
        if key in row and row[key] is not None:
            parsed = _safe_float(row[key])
            if parsed is not None:
                return parsed
    return None


def _safe_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value).strip())
        if not dec.is_finite() or abs(dec.adjusted()) > 20:
            return None
    except (InvalidOperation, OverflowError, ValueError, Exception):
        return None
    return dec


def _safe_load_json_with_bytes(
    path: Path,
) -> tuple[dict[str, Any] | None, bytes | None, str | None]:
    """Load a regular JSON manifest via O_NOFOLLOW + fstat and return exact raw bytes."""
    try:
        _assert_no_symlink_ancestors(path)
    except ValueError:
        return None, None, f"symlink_refused:{path.name}"
    try:
        raw_bytes = _read_regular_bytes_strict(path)
        parsed = _strict_loads_json(raw_bytes.decode("utf-8"))
    except FileNotFoundError:
        return None, None, f"missing:{path.name}"
    except (OSError, UnicodeDecodeError, ValueError, RecursionError, OverflowError) as exc:
        return None, None, f"corrupt:{path.name}:{type(exc).__name__}"
    if not isinstance(parsed, dict):
        return None, None, f"invalid_root:{path.name}"
    return parsed, raw_bytes, None


def _safe_load_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Load a regular JSON manifest safely via descriptor acquisition; never raise."""
    parsed, _, err = _safe_load_json_with_bytes(path)
    return parsed, err


def _build_readonly_duckdb_config(
    temp_dir: Path | None = None,
) -> dict[str, str | bool | int | float | list[str]]:
    tmp = temp_dir if temp_dir is not None else Path(tempfile.gettempdir()) / "tier0-duckdb-tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    return {
        "enable_external_access": False,
        "threads": 2,
        "memory_limit": "256MB",
        "temp_directory": str(tmp),
    }


def _read_tv_audit_duckdb_stats(db_path: Path) -> dict[str, Any]:
    """Read-only, locked-down DuckDB summary of staged TV presets (pinned ``dir_fd``)."""
    try:
        with _open_duckdb_staged_readonly(db_path) as conn:
            tables = {str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()}
            if "tv_staged_presets" not in tables:
                return {
                    "present": False,
                    "staged_presets_total": None,
                    "distinct_symbols": None,
                    "semi_auto_confirmed_true": None,
                    "semi_auto_confirmed_null": None,
                    "error": "missing_table:tv_staged_presets",
                }
            row = conn.execute(
                "SELECT count(*), count(DISTINCT symbol), "
                "coalesce(sum(CASE WHEN semi_auto_confirmed IS TRUE THEN 1 ELSE 0 END), 0), "
                "coalesce(sum(CASE WHEN semi_auto_confirmed IS NULL THEN 1 ELSE 0 END), 0) "
                "FROM tv_staged_presets"
            ).fetchone()
            return {
                "present": True,
                "staged_presets_total": int(row[0]) if row else 0,
                "distinct_symbols": int(row[1]) if row else 0,
                "semi_auto_confirmed_true": int(row[2]) if row else 0,
                "semi_auto_confirmed_null": int(row[3]) if row else 0,
                "error": None,
            }
    except FileNotFoundError:
        return {
            "present": False,
            "staged_presets_total": None,
            "distinct_symbols": None,
            "semi_auto_confirmed_true": None,
            "semi_auto_confirmed_null": None,
            "error": "missing:tv_half_auto_audit.duckdb",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "present": False,
            "staged_presets_total": None,
            "distinct_symbols": None,
            "semi_auto_confirmed_true": None,
            "semi_auto_confirmed_null": None,
            "error": f"corrupt_duckdb:{type(exc).__name__}",
        }


def _quote_sql_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _read_sim_prewall_duckdb_stats(db_path: Path) -> dict[str, Any]:
    """Read-only summary of historical pre-wall CPCV folds & verified verdict outcomes."""
    try:
        with _open_duckdb_staged_readonly(db_path) as conn:
            meta_rows = conn.execute(
                "SELECT table_name, estimated_size FROM duckdb_tables()"
            ).fetchall()
            folds = 0
            verdicts = 0
            passed_verdicts = 0
            failed_verdicts = 0
            generic_folds = 0
            generic_folds_ok = True
            h109_folds = 0
            h109_folds_ok = True
            saw_generic_f = False
            saw_h109_f = False
            saw_generic_v = False
            saw_h109_v = False
            generic_v_ok = True
            h109_v_ok = True
            generic_passed = 0
            generic_failed = 0
            h109_passed = 0
            h109_failed = 0
            _FOLD_ID_RE = re.compile(r"^(?:(?:split|fold)[_-]?)?\d+$", re.IGNORECASE)
            _PASS_TOKS = {"PASS", "PASSED", "ACCEPTED", "OK", "ALL_6_GATES_PASSED"}
            for tbl_raw, _est_size in meta_rows:
                tbl_name = str(tbl_raw)
                low = tbl_name.lower()
                if low in {"cpcv_folds", "h109_cpcv_folds"}:
                    rel_c = conn.table(tbl_name)
                    f_cols = [str(col).lower() for col in rel_c.columns]
                    f_rows = rel_c.fetchall()
                    non_null_rows = [r for r in f_rows if any(v is not None for v in r)]
                    fold_row_ok = bool(f_rows) and len(non_null_rows) == len(f_rows)
                    split_col_idx = next(
                        (
                            i
                            for i, cn in enumerate(f_cols)
                            if cn in {"split_id", "split", "fold_id", "fold", "id"}
                        ),
                        None,
                    )
                    if split_col_idx is not None:
                        seen_splits: set[str] = set()
                        for r in non_null_rows:
                            sv = r[split_col_idx]
                            if sv is None or isinstance(sv, bool):
                                fold_row_ok = False
                            elif isinstance(sv, int):
                                if sv < 0:
                                    fold_row_ok = False
                                else:
                                    seen_splits.add(str(sv))
                            elif isinstance(sv, str) and _FOLD_ID_RE.fullmatch(sv.strip()):
                                seen_splits.add(sv.strip().lower())
                            else:
                                fold_row_ok = False
                        valid_cnt = len(seen_splits) if fold_row_ok else 0
                    else:
                        valid_cnt = len(non_null_rows) if fold_row_ok else 0
                    if "passed" in f_cols:
                        fp_idx = f_cols.index("passed")
                        if any(r[fp_idx] is not True for r in non_null_rows):
                            fold_row_ok = False
                            valid_cnt = 0
                    for f_st_col in ("status", "verdict"):
                        if f_st_col in f_cols:
                            fs_idx = f_cols.index(f_st_col)
                            if any(
                                str(r[fs_idx] or "").strip().upper() not in _PASS_TOKS
                                for r in non_null_rows
                            ):
                                fold_row_ok = False
                                valid_cnt = 0
                    if low == "h109_cpcv_folds":
                        saw_h109_f = True
                        h109_folds += valid_cnt
                        if not fold_row_ok:
                            h109_folds_ok = False
                    else:
                        saw_generic_f = True
                        generic_folds += valid_cnt
                        if not fold_row_ok:
                            generic_folds_ok = False
                elif low in {"six_gate_verdicts", "h109_six_gate_verdicts"}:
                    is_h109 = low == "h109_six_gate_verdicts"
                    if is_h109:
                        saw_h109_v = True
                    else:
                        saw_generic_v = True
                    rel_v = conn.table(tbl_name)
                    col_names = [str(col).lower() for col in rel_v.columns]
                    cols = {c: c for c in col_names}
                    rows_v = rel_v.fetchall()
                    verdicts += len(rows_v)
                    fam_ok = bool(rows_v)
                    gp_idx = col_names.index("gates_passed") if "gates_passed" in cols else -1
                    p_idx = col_names.index("passed") if "passed" in cols else -1
                    v_idx = col_names.index("verdict") if "verdict" in cols else -1
                    st_idx = col_names.index("status") if "status" in cols else -1
                    if "leg" in cols:
                        leg_idx = col_names.index("leg")
                        legs_seen = {str(r[leg_idx] or "").strip().upper() for r in rows_v}
                        if not {"LONG", "SHORT"}.issubset(legs_seen):
                            fam_ok = False
                    fam_pass = 0
                    fam_fail = 0
                    if p_idx < 0 and v_idx < 0:
                        fam_ok = False
                        fam_fail = max(1, len(rows_v))
                    else:
                        for r in rows_v:
                            gp_ok = gp_idx < 0 or (type(r[gp_idx]) is int and r[gp_idx] >= 6)
                            p_ok = p_idx < 0 or r[p_idx] is True
                            v_ok = True
                            if v_idx >= 0:
                                tok = str(r[v_idx] or "").strip().upper()
                                v_ok = tok in {"PASS", "PASSED", "ACCEPTED", "ALL_6_GATES_PASSED"}
                            st_ok = True
                            if st_idx >= 0:
                                st_tok = str(r[st_idx] or "").strip().upper()
                                st_ok = st_tok in _PASS_TOKS
                            if gp_ok and p_ok and v_ok and st_ok:
                                fam_pass += 1
                            else:
                                fam_fail += 1
                                fam_ok = False
                    passed_verdicts += fam_pass
                    failed_verdicts += fam_fail
                    if is_h109:
                        h109_passed += fam_pass
                        h109_failed += fam_fail
                        if not fam_ok:
                            h109_v_ok = False
                    else:
                        generic_passed += fam_pass
                        generic_failed += fam_fail
                        if not fam_ok:
                            generic_v_ok = False
            saw_generic = saw_generic_f or saw_generic_v
            saw_h109 = saw_h109_f or saw_h109_v
            generic_family_ok = (not saw_generic) or (
                saw_generic_f
                and saw_generic_v
                and generic_folds_ok
                and generic_folds > 0
                and generic_v_ok
                and generic_passed > 0
                and generic_failed == 0
            )
            h109_family_ok = (not saw_h109) or (
                saw_h109_f
                and saw_h109_v
                and h109_folds_ok
                and h109_folds > 0
                and h109_v_ok
                and h109_passed > 0
                and h109_failed == 0
            )
            folds = (
                h109_folds
                if saw_h109_v and not saw_generic_v
                else (
                    generic_folds
                    if saw_generic_v and not saw_h109_v
                    else generic_folds + h109_folds
                )
            )
            verdict_verified = bool(
                (saw_generic or saw_h109) and generic_family_ok and h109_family_ok
            )
            return {
                "present": True,
                "cpcv_folds": folds,
                "six_gate_verdicts": verdicts,
                "passed_verdicts": passed_verdicts,
                "failed_verdicts": failed_verdicts,
                "verdict_verified": verdict_verified,
                "error": None,
            }
    except FileNotFoundError:
        return {
            "present": False,
            "cpcv_folds": 0,
            "six_gate_verdicts": 0,
            "passed_verdicts": 0,
            "failed_verdicts": 0,
            "verdict_verified": False,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "present": False,
            "cpcv_folds": 0,
            "six_gate_verdicts": 0,
            "passed_verdicts": 0,
            "failed_verdicts": 0,
            "verdict_verified": False,
            "error": f"corrupt_duckdb:{type(exc).__name__}",
        }


def _classify_track(row: Mapping[str, Any]) -> str:
    """Separate Track 1 (Technical Sector/Mid-Large) vs Track 2 (Small-Cap Early Extreme).

    Fails closed to Track 2 whenever ``scanner.py`` institutional floors (price, dollar volume,
    spread, non-adverse-selection) are missing or breached.
    """
    if bool(row.get("adverse_selection_watch", False)):
        return TRACK_2_SMALL_CAP_EARLY_EXTREME
    px = _first_finite_float(row, ("last_price", "entry_price"))
    dvol = _first_finite_float(row, ("dollar_vol", "daily_dollar_vol"))
    if dvol is None:
        adv_shares = _first_finite_float(row, ("adv_20",))
        if adv_shares is not None and px is not None and px > 0:
            dvol = adv_shares * px
    spread = _first_finite_float(row, ("spread_bps",))

    # Fail closed to Track 2 unless all institutional floors are explicitly verified
    if px is None or px < TRACK_1_MIN_PRICE_USD:
        return TRACK_2_SMALL_CAP_EARLY_EXTREME
    if dvol is None or dvol < TRACK_1_MIN_DOLLAR_VOL_USD:
        return TRACK_2_SMALL_CAP_EARLY_EXTREME
    if spread is None or spread > TRACK_1_MAX_SPREAD_BPS:
        return TRACK_2_SMALL_CAP_EARLY_EXTREME

    explicit = str(row.get("track") or "").upper()
    if explicit in {TRACK_1_TECHNICAL_SECTOR_MID_LARGE, TRACK_2_SMALL_CAP_EARLY_EXTREME}:
        return explicit
    price_tier = str(row.get("price_tier") or "").upper()
    liq_tier = str(row.get("liquidity_tier") or "").upper()
    if (
        "PENNY" in price_tier
        or "SMALL" in price_tier
        or "SUB10" in price_tier
        or "THIN" in liq_tier
    ):
        return TRACK_2_SMALL_CAP_EARLY_EXTREME
    return TRACK_1_TECHNICAL_SECTOR_MID_LARGE


def _classify_chase_badge(row: Mapping[str, Any]) -> str:
    """Flag late/extended movers as POST_INCENTIVE_CHASE_REJECT vs EARLY_IGNITION_PASS."""
    if row.get("chase_rejected") is True or row.get("extended_chase_entry") is True:
        return "POST_INCENTIVE_CHASE_REJECT"
    stage = str(row.get("stage") or row.get("anomaly_stage") or "").upper()
    if "CHASE" in stage or "EXHAUST" in stage or "PARABOLIC" in stage:
        return "POST_INCENTIVE_CHASE_REJECT"
    daily_chg = _first_finite_float(row, ("daily_change_pct",))
    if (
        daily_chg is not None
        and abs(daily_chg) >= DEFAULT_CHASE_DAILY_CHG_PCT
        and row.get("pre_parabolic") is False
    ):
        return "POST_INCENTIVE_CHASE_REJECT"
    return "EARLY_IGNITION_PASS"


def _extract_mtf_badge(row: Mapping[str, Any]) -> str:
    """Strictly post-decision optional MTF agreement badge (never delays ignition)."""
    mtf_score = _first_finite_float(row, ("mtf_sync_score",))
    if mtf_score is not None:
        return (
            f"MTF_ALIGNED ({mtf_score:.2f})"
            if mtf_score >= 0.60
            else f"MTF_MIXED ({mtf_score:.2f})"
        )
    if row.get("mtf_aligned") is True:
        return "MTF_ALIGNED (post-decision)"
    if row.get("mtf_aligned") is False:
        return "MTF_DIVERGENT (non-blocking)"
    return "OPTIONAL_UNAVAILABLE"


def build_early_mover_ranker_df(
    movers_doc: Mapping[str, Any] | None,
    finos_tv_doc: Mapping[str, Any] | None = None,
) -> pl.DataFrame:
    """Build Track 1 / Track 2 whole-universe early meta-trend ranker Polars DataFrame."""
    schema: dict[str, Any] = {
        "rank": pl.Int64,
        "track": pl.String,
        "symbol": pl.String,
        "side": pl.String,
        "session": pl.String,
        "last_price": pl.Float64,
        "daily_chg_pct": pl.Float64,
        "rvol": pl.Float64,
        "ofi_pressure": pl.Float64,
        "spread_bps": pl.Float64,
        "chase_status": pl.String,
        "mtf_agreement": pl.String,
        "stage": pl.String,
    }
    raw_rows: list[Mapping[str, Any]] = []
    if isinstance(movers_doc, Mapping):
        for bucket in (
            "early_stage_ignition_movers",
            "first_hint_unusual_volume_movers",
            "full_market_top_movers",
            "entries",
        ):
            items = movers_doc.get(bucket)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, Mapping):
                        raw_rows.append(item)
    if not raw_rows and isinstance(finos_tv_doc, Mapping):
        items = finos_tv_doc.get("openbb_rows")
        if isinstance(items, list):
            for item in items:
                if isinstance(item, Mapping):
                    raw_rows.append(item)

    seen: set[str] = set()
    records: list[dict[str, Any]] = []
    for row in raw_rows:
        sym = _safe_symbol_validated(row.get("symbol"))
        if sym is None or sym in seen:
            continue
        seen.add(sym)
        norm_side = normalize_side(row.get("side"))
        side_str = norm_side if norm_side is not None else "UNKNOWN"
        rvol = _first_finite_float(row, ("rvol_5s", "rvol_normalized", "rvol", "relative_volume"))
        ofi = _first_finite_float(
            row, ("ofi_norm_5s", "one_sided_pressure", "order_flow_imbalance", "trade_imbalance_5s")
        )
        records.append(
            {
                "rank": len(records) + 1,
                "track": _classify_track(row),
                "symbol": sym,
                "side": side_str,
                "session": sanitize_display_text(row.get("session") or "RTH").upper(),
                "last_price": _first_finite_float(row, ("last_price", "entry_price")),
                "daily_chg_pct": _first_finite_float(row, ("daily_change_pct", "session_move_pct")),
                "rvol": rvol,
                "ofi_pressure": ofi,
                "spread_bps": _first_finite_float(row, ("spread_bps",)),
                "chase_status": _classify_chase_badge(row),
                "mtf_agreement": _extract_mtf_badge(row),
                "stage": sanitize_display_text(
                    row.get("stage") or row.get("anomaly_stage") or row.get("archetype") or "SCAN"
                ),
            }
        )
    if not records:
        return pl.DataFrame(schema=schema)
    df = pl.DataFrame(records, schema=schema)
    return (
        df.sort(
            by=["chase_status", "rvol", "ofi_pressure", "symbol"],
            descending=[False, True, True, False],
            nulls_last=True,
        )
        .drop("rank")
        .with_row_index("rank", offset=1)
        .with_columns(pl.col("rank").cast(pl.Int64))
    )


_TRACK_FILTER_ALIASES: Final[dict[str, str]] = {
    "All Tracks": "ALL",
    "ALL": "ALL",
    "Track 1: Mid/Large": TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    "T1": TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    "T1 Mid/Large": TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    TRACK_1_TECHNICAL_SECTOR_MID_LARGE: TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    "Track 2: Small-Cap": TRACK_2_SMALL_CAP_EARLY_EXTREME,
    "T2": TRACK_2_SMALL_CAP_EARLY_EXTREME,
    "T2 Small-Cap": TRACK_2_SMALL_CAP_EARLY_EXTREME,
    TRACK_2_SMALL_CAP_EARLY_EXTREME: TRACK_2_SMALL_CAP_EARLY_EXTREME,
}


def normalize_track_filter(raw: Any) -> str:
    """Normalize dropdown/label track selector variants cleanly into canonical track IDs."""
    tok = str(raw or "ALL").strip()
    return _TRACK_FILTER_ALIASES.get(tok, tok or "ALL")


def filter_early_mover_ranker_df(
    df: pl.DataFrame,
    *,
    track_filter: str = "ALL",
    hide_chase_rejected: bool = False,
    symbol_query: str = "",
) -> pl.DataFrame:
    """Apply interactive Operate-mode filters to the universe ranker DataFrame."""
    out = df
    norm_track = normalize_track_filter(track_filter)
    if norm_track in {TRACK_1_TECHNICAL_SECTOR_MID_LARGE, TRACK_2_SMALL_CAP_EARLY_EXTREME}:
        out = out.filter(pl.col("track") == norm_track)
    if hide_chase_rejected:
        out = out.filter(pl.col("chase_status") != "POST_INCENTIVE_CHASE_REJECT")
    q = symbol_query.strip().upper()
    if q:
        out = out.filter(pl.col("symbol").str.contains(q, literal=True))
    return out


class TrackPromotionProgress(BaseModel):
    """Per-track post-alert outcome counts and promotion-gate progress."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    track: str
    total_alerts: int
    mature_n: int
    mature_target: int = MIN_MATURE_N
    mature_progress_pct: float
    nyse_sessions_observed: int
    nyse_sessions_target: int = MIN_NYSE_SESSIONS
    nyse_sessions_progress_pct: float
    true_early_meta_trend: int
    extended_entry_winner: int = 0
    post_incentive_chase_trap: int
    false_alarm_noise: int
    pending_outcome: int
    mean_net_bps: str | None
    mean_mfe_bps: str | None
    mean_mae_bps: str | None
    mean_r_multiple: str | None
    real_sip_verified: bool = False
    dsr_value: float | None = None
    promotion_clearance_status: Literal["PAPER_SHADOW_ONLY", "PAPER_PROMOTION_ELIGIBLE"] = (
        "PAPER_SHADOW_ONLY"
    )
    promotion_gate_status: Literal["INSUFFICIENT_SAMPLE", "ELIGIBLE_FOR_AB_EVALUATION"]


@lru_cache(maxsize=1)
def _nyse_calendar() -> Any:
    return mcal.get_calendar("NYSE")


@lru_cache(maxsize=8)
def _nyse_valid_days_set(start_year: int, end_year: int) -> frozenset[date]:
    valid = _nyse_calendar().valid_days(
        start_date=f"{start_year}-01-01",
        end_date=f"{end_year}-12-31",
    )
    return frozenset(ts.date() for ts in valid)


def _nyse_24x5_session_date(ts_utc: datetime) -> date | None:
    """Map UTC instant to valid NYSE 24x5 trading session date (20:00 ET rollover).

    Rejects closed weekend (Fri 20:00 ET .. Sun 19:59 ET) and NYSE holiday timestamps fail-closed.
    """
    try:
        if ts_utc.year < 1970:
            return None
        cand = (ts_utc.astimezone(_NY_TZ) + timedelta(hours=4)).date()
    except (ValueError, OverflowError):
        return None
    valid_days = (
        _nyse_valid_days_set(2010, 2040)
        if 2010 <= cand.year <= 2038
        else _nyse_valid_days_set(cand.year - 1, cand.year + 1)
    )
    return cand if cand in valid_days else None


_ISO_UTC_STRICT_RE: Final[re.Pattern[str]] = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?"
    r"(?:([Zz])|([+-])(\d{2}):(\d{2}))$"
)


def _parse_aware_utc_ns(raw: Any) -> tuple[datetime, int] | None:
    """Strictly parse ISO-8601 tz-aware string or valid monitor int epoch to UTC ns."""
    if type(raw) is int:
        try:
            return _post_alert_monitor._parse_utc_dt_and_ns(raw, field_name="ts")
        except Exception:
            return None
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    if re.fullmatch(r"\d{10,19}", s):
        try:
            return _post_alert_monitor._parse_utc_dt_and_ns(int(s), field_name="ts")
        except Exception:
            return None
    m = _ISO_UTC_STRICT_RE.fullmatch(s)
    if m is None:
        return None
    frac_raw = m.group(7) or ""
    if len(frac_raw) > 9:
        return None
    if m.group(8) is None:
        off_hh = int(m.group(10))
        off_mm = int(m.group(11))
        if off_hh > 23 or off_mm > 59:
            return None
    norm = f"{s[:-1]}+00:00" if s.endswith(("Z", "z")) else s
    try:
        dt = datetime.fromisoformat(norm)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    try:
        utc_dt = dt.astimezone(UTC)
    except (ValueError, OverflowError):
        return None
    if utc_dt.year < 1900:
        return None
    sub_ns = int((frac_raw + "000000000")[:9]) if frac_raw else 0
    sec_epoch = int(utc_dt.replace(microsecond=0).timestamp())
    return utc_dt, sec_epoch * 1_000_000_000 + sub_ns


def _parse_aware_utc(raw: Any) -> datetime | None:
    parsed = _parse_aware_utc_ns(raw)
    return parsed[0] if parsed is not None else None


def _dt_to_ns(dt: datetime) -> int:
    utc_dt = dt.astimezone(UTC)
    return (
        int(utc_dt.replace(microsecond=0).timestamp()) * 1_000_000_000 + utc_dt.microsecond * 1000
    )


_VALID_TRACKS: Final[frozenset[str]] = frozenset(
    {TRACK_1_TECHNICAL_SECTOR_MID_LARGE, TRACK_2_SMALL_CAP_EARLY_EXTREME}
)
_MIN_EVAL_HORIZON_NS: Final[int] = 60 * 1_000_000_000


def _extract_realized_net_r(rec: Mapping[str, Any]) -> float | None:
    """Return canonical realized net ``r_multiple`` (no horizon or conflicting alias)."""
    has_r = "r_multiple" in rec and rec["r_multiple"] is not None
    has_net = "net_r_multiple" in rec and rec["net_r_multiple"] is not None
    r_val = _safe_float(rec.get("r_multiple")) if has_r else None
    net_val = _safe_float(rec.get("net_r_multiple")) if has_net else None
    if (has_r and r_val is None) or (has_net and net_val is None):
        return None
    if r_val is not None and net_val is not None and abs(r_val - net_val) > 1e-6:
        return None
    return r_val if r_val is not None else net_val


def _record_stop_geometry_valid(rec: Mapping[str, Any]) -> bool:
    """Verify stop_price, when present, lies on the causal loss side of entry_price."""
    norm_s = normalize_side(rec.get("side"))
    if norm_s is None:
        return False
    if "raw_side" in rec and rec["raw_side"] is not None:
        raw_norm = normalize_side(rec["raw_side"])
        if raw_norm is None or raw_norm != norm_s:
            return False
    entry_d = _safe_decimal(rec.get("entry_price"))
    if entry_d is None or entry_d <= _ZERO:
        return False
    if "stop_price" not in rec or rec["stop_price"] is None:
        return True
    stop_d = _safe_decimal(rec.get("stop_price"))
    if stop_d is None or stop_d <= _ZERO:
        return False
    return stop_d < entry_d if norm_s == "LONG" else stop_d > entry_d


def _record_has_valid_realized_outcome(rec: Mapping[str, Any]) -> bool:
    """Require complete side, entry_price, realized net/R, forward bars, & taxonomy consistency."""
    if not _record_stop_geometry_valid(rec):
        return False
    net_v = _first_finite_float(rec, ("net_bps",))
    if net_v is None:
        return False
    r_v = _extract_realized_net_r(rec)
    if r_v is None:
        return False
    if (net_v > 0.0 and r_v < 0.0) or (net_v < 0.0 and r_v > 0.0):
        return False
    fb = rec.get("forward_bars_evaluated")
    if type(fb) is not int or fb <= 0:
        return False
    if (
        "stopped_out" in rec
        and rec["stopped_out"] is False
        and rec.get("stop_exit_ts_utc") is not None
    ):
        return False
    if "stopped_out_before_be10bp" in rec and rec["stopped_out_before_be10bp"] is not None:
        so_pre = rec["stopped_out_before_be10bp"]
        if type(so_pre) is not bool:
            return False
        if so_pre and rec.get("stopped_out") is False:
            return False
    cls = str(rec.get("classification") or "").upper()
    has_ext_entry = "extended_chase_entry" in rec
    has_ext_legacy = "extended_chase" in rec
    ext_entry_v = rec.get("extended_chase_entry")
    ext_legacy_v = rec.get("extended_chase")
    if has_ext_entry and type(ext_entry_v) is not bool:
        return False
    if has_ext_legacy and type(ext_legacy_v) is not bool:
        return False
    if has_ext_entry and has_ext_legacy and ext_entry_v != ext_legacy_v:
        return False
    ext_flag: bool | None = (
        ext_entry_v if has_ext_entry else (ext_legacy_v if has_ext_legacy else None)
    )
    if cls in {"TRUE_EARLY_META_TREND", "EXTENDED_ENTRY_WINNER"}:
        if net_v <= 0.0 or r_v <= 0.0:
            return False
        if rec.get("stopped_out_before_be10bp") is True:
            return False
        if "mfe_r" in rec and rec["mfe_r"] is not None:
            mfe_r_v = _first_finite_float(rec, ("mfe_r",))
            if mfe_r_v is None or mfe_r_v < 1.0:
                return False
    if cls == "TRUE_EARLY_META_TREND":
        if ext_flag is True:
            return False
        if "mae_r" in rec and rec["mae_r"] is not None:
            mae_r_v = _first_finite_float(rec, ("mae_r",))
            if mae_r_v is None or mae_r_v < float(_post_alert_monitor._EARLY_META_MAX_ADVERSE_R):
                return False
    return not (cls == "EXTENDED_ENTRY_WINNER" and ext_flag is False)


def _format_valid_price_str(raw: Any) -> str:
    """Format strictly finite positive numeric entry_price or return ``N/A`` (no PII echo)."""
    dec = _safe_decimal(raw)
    if dec is None or dec <= _ZERO:
        return "N/A"
    s = str(raw).strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return s
    try:
        return format(dec.normalize(), "f")
    except (InvalidOperation, OverflowError, ValueError, Exception):
        return "N/A"


def _canon_price_key(raw: Any) -> str:
    """Return trailing-zero normalized Decimal string for dedup equality (`50.0` == `50.00`)."""
    p_str = _format_valid_price_str(raw)
    if p_str == "N/A":
        return "N/A"
    try:
        dec = Decimal(p_str).normalize()
        if abs(dec.adjusted()) > 20:
            return "N/A"
        sign, digits, exp = dec.as_tuple()
        if isinstance(exp, int):
            if exp >= 0:
                return f"{''.join(str(d) for d in digits)}{'0' * exp}"
            return str(dec)
    except (InvalidOperation, OverflowError, ValueError, Exception):
        return p_str
    return p_str


def _safe_symbol_validated(raw_sym: Any) -> str | None:
    if not isinstance(raw_sym, str):
        return None
    sym_s = raw_sym.strip().upper()
    if (
        not sym_s
        or not _VALID_SYMBOL_RE.fullmatch(sym_s)
        or _ACCOUNT_ID_RE.search(sym_s)
        or _EMAIL_RE.search(sym_s)
    ):
        return None
    return sym_s


_DEFAULT_MAX_EVAL_HORIZON_NS: Final[int] = 7 * 86_400 * 1_000_000_000


def _manifest_has_real_sip_provenance(doc: Mapping[str, Any] | None) -> bool:
    """Return True only when manifest carries positive non-synthetic real-SIP provenance."""
    if not isinstance(doc, Mapping):
        return False
    if doc.get("grading_mode") != "LIVE_RECORD_SHADOW":
        return False
    ing = doc.get("ingestion_summary")
    if isinstance(ing, Mapping):
        dr = ing.get("degraded_reasons")
        if isinstance(dr, list) and any("SYNTHETIC" in str(x).upper() for x in dr):
            return False
    top_dr = doc.get("degraded_reasons")
    if isinstance(top_dr, list) and any("SYNTHETIC" in str(x).upper() for x in top_dr):
        return False
    sp = doc.get("source_provenance")
    if not isinstance(sp, Mapping) or len(sp) == 0:
        return False
    _BAD_PROV_FLAGS = (
        "synthetic",
        "holdout_contaminated",
        "replay",
        "replayed",
        "iex",
        "simulated",
        "mock",
        "backtest",
        "delayed",
    )
    _BAD_PROV_SUBS = ("synthetic", "replay", "backtest", "simulated", "iex", "mock")

    def _has_bad_prov_flags_or_values(obj: Any) -> bool:
        if isinstance(obj, Mapping):
            for fk in _BAD_PROV_FLAGS:
                if fk in obj:
                    fv = obj[fk]
                    if fv is not False and fv is not None:
                        return True
            return any(_has_bad_prov_flags_or_values(v) for v in obj.values())
        if isinstance(obj, list):
            return any(_has_bad_prov_flags_or_values(v) for v in obj)
        if isinstance(obj, str):
            low_s = obj.strip().lower()
            return any(bt in low_s for bt in _BAD_PROV_SUBS)
        return False

    if _has_bad_prov_flags_or_values(sp):
        return False
    if isinstance(ing, Mapping) and (
        _has_bad_prov_flags_or_values(ing)
        or ing.get("holdout_contaminated_skipped_rows") not in (None, False)
    ):
        return False
    count_keys = (
        "snapshots_loaded",
        "forward_snapshots_loaded",
        "loaded_snapshots",
        "real_sip_snapshots",
        "snapshot_count",
        "rows",
        "raw_rows_seen",
    )
    for container in (ing if isinstance(ing, Mapping) else {}, sp):
        for ck in count_keys:
            if ck in container:
                cv = container[ck]
                if type(cv) is not int or cv <= 0:
                    return False
    real_sip_sources = {"alpaca_sip", "real_sip", "alpaca_real_sip"}
    disallowed_sources = {
        "iex",
        "alpaca_iex",
        "synthetic",
        "replay",
        "replayed",
        "mock",
        "backtest",
        "simulated",
    }
    sp_toks = [
        str(sp.get(k) or "").strip().lower()
        for k in ("data_source", "feed", "capture_feed", "source", "origin", "mode")
        if str(sp.get(k) or "").strip()
    ]
    if any(tok in disallowed_sources or "iex" in tok for tok in sp_toks):
        return False
    fwd = sp.get("forward_snapshots_file")
    if not isinstance(fwd, Mapping) or fwd.get("present") is not True:
        return False
    if _has_bad_prov_flags_or_values(fwd):
        return False
    for ck in count_keys:
        if ck in fwd:
            cv = fwd[ck]
            if type(cv) is not int or cv <= 0:
                return False
    if (
        "path" in fwd
        and fwd["path"] is not None
        and not (isinstance(fwd["path"], str) and fwd["path"].strip())
    ):
        return False
    if "sha256" in fwd:
        f_sha = fwd["sha256"]
        if not isinstance(f_sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", f_sha):
            return False
    loaded_n = next(
        (
            fwd.get(k)
            for k in (
                "snapshots_loaded",
                "forward_snapshots_loaded",
                "loaded_snapshots",
                "real_sip_snapshots",
                "snapshot_count",
                "rows",
            )
            if k in fwd
        ),
        None,
    )
    if type(loaded_n) is not int or loaded_n <= 0:
        return False
    fwd_toks = [
        str(fwd.get(k) or "").strip().lower()
        for k in ("source", "feed", "data_source", "capture_feed", "origin", "mode")
        if str(fwd.get(k) or "").strip()
    ]
    if any(tok in disallowed_sources or "iex" in tok for tok in fwd_toks):
        return False
    fwd_path_raw = fwd.get("path")
    fwd_path = fwd_path_raw.strip().lower() if isinstance(fwd_path_raw, str) else ""
    if fwd_path and any(b in fwd_path for b in _BAD_PROV_SUBS):
        return False
    all_toks = [*fwd_toks, *sp_toks]
    if all_toks and any(tok not in real_sip_sources for tok in all_toks):
        return False
    recs_sip = doc.get("records")
    if isinstance(recs_sip, list):
        for r_sip in recs_sip:
            if not isinstance(r_sip, Mapping):
                continue
            for fk in _BAD_PROV_FLAGS:
                if fk in r_sip and r_sip[fk] is not False and r_sip[fk] is not None:
                    return False
            for rk in (
                "source",
                "data_source",
                "feed",
                "capture_feed",
                "data_origin",
                "origin",
                "mode",
            ):
                rv = str(r_sip.get(rk) or "").strip().lower()
                if rv and (rv in disallowed_sources or any(b in rv for b in _BAD_PROV_SUBS)):
                    return False
    has_raw_seen = type(fwd.get("raw_rows_seen")) is int and int(fwd["raw_rows_seen"]) > 0
    if not has_raw_seen:
        return False
    if any(tok in real_sip_sources for tok in fwd_toks):
        return True
    fwd_sha = fwd.get("sha256")
    has_mon_sha = isinstance(fwd_sha, str) and bool(re.fullmatch(r"[0-9a-fA-F]{64}", fwd_sha))
    return bool(has_mon_sha and fwd_path and has_raw_seen)


def _record_is_mature_as_of(
    rec: Mapping[str, Any],
    eff_now_ns: int,
    *,
    min_horizon_ns: int = _MIN_EVAL_HORIZON_NS,
    max_horizon_ns: int | None = None,
    manifest_gen_ns: int | None = None,
) -> tuple[bool, bool, datetime | None, tuple[Any, ...] | None]:
    """Validate PIT visibility, track, session, horizon, outcome fields, & dedup key.

    Returns ``(is_visible_as_of, is_valid_mature, alert_dt_utc, dedup_key)``.
    Known non-holdout alerts remain visible in the denominator with ``is_valid_mature=False``
    whenever evaluations are post-generation, out-of-horizon, causal-rejected, or incomplete.
    """
    if _post_alert_monitor._record_touches_sealed_holdout(rec) or (
        "holdout_contaminated" in rec
        and rec["holdout_contaminated"] is not False
        and rec["holdout_contaminated"] is not None
    ):
        return False, False, None, None
    for h_ts_k in (
        "alert_ts_utc",
        "eval_ts_utc",
        "stop_exit_ts_utc",
        "signal_ts_utc",
        "bar_ts_utc",
    ):
        if rec.get(h_ts_k) is not None:
            hp = _parse_aware_utc_ns(rec.get(h_ts_k))
            if hp is not None and _post_alert_monitor._is_sealed_holdout_dt(hp[0]):
                return False, False, None, None
    raw_track = rec.get("track")
    if not isinstance(raw_track, str) or raw_track not in _VALID_TRACKS:
        return False, False, None, None
    sym_s = _safe_symbol_validated(rec.get("symbol"))
    if sym_s is None:
        return False, False, None, None
    raw_aid = rec.get("alert_id")
    if raw_aid is None:
        aid_key = sym_s
    elif isinstance(raw_aid, str):
        aid_key = raw_aid.strip()
        if not aid_key or _ALERT_ID_ACCOUNT_RE.search(aid_key) or _EMAIL_RE.search(aid_key):
            return False, False, None, None
    elif type(raw_aid) is int:
        aid_key = str(raw_aid)
    else:
        return False, False, None, None

    alert_parsed = _parse_aware_utc_ns(rec.get("alert_ts_utc"))
    if alert_parsed is None:
        return False, False, None, None
    alert_dt, alert_ns = alert_parsed
    if (
        alert_ns > eff_now_ns
        or (manifest_gen_ns is not None and alert_ns > manifest_gen_ns)
        or _post_alert_monitor._is_sealed_holdout_dt(alert_dt)
    ):
        return False, False, None, None
    if _nyse_24x5_session_date(alert_dt) is None:
        return False, False, None, None

    norm_side = normalize_side(rec.get("side"))
    # Physical event identity ignores alert_id copies while preserving distinct stops.
    dedup_key = (
        sym_s,
        alert_ns,
        norm_side or "UNKNOWN",
        _canon_price_key(rec.get("entry_price")),
        _canon_price_key(rec.get("stop_price")),
    )

    opt_ts_invalid = False
    sig_raw = rec.get("signal_ts_utc")
    if sig_raw is not None:
        sig_parsed = _parse_aware_utc_ns(sig_raw)
        if sig_parsed is None:
            opt_ts_invalid = True
        else:
            sig_dt, sig_ns = sig_parsed
            if _post_alert_monitor._is_sealed_holdout_dt(sig_dt):
                return False, False, None, None
            if (
                sig_ns > eff_now_ns
                or sig_ns > alert_ns
                or (manifest_gen_ns is not None and sig_ns > manifest_gen_ns)
            ):
                opt_ts_invalid = True
    bar_raw = rec.get("bar_ts_utc")
    if bar_raw is not None:
        bar_parsed = _parse_aware_utc_ns(bar_raw)
        if bar_parsed is None:
            opt_ts_invalid = True
        else:
            bar_dt, bar_ns = bar_parsed
            if _post_alert_monitor._is_sealed_holdout_dt(bar_dt):
                return False, False, None, None
            if bar_ns > eff_now_ns or (manifest_gen_ns is not None and bar_ns > manifest_gen_ns):
                opt_ts_invalid = True
    if opt_ts_invalid:
        return True, False, alert_dt, dedup_key

    if (
        bool(rec.get("causal_rejected"))
        or bool(str(rec.get("rejection_reason") or "").strip())
        or bool(str(rec.get("causal_rejection_reason") or "").strip())
        or bool(str(rec.get("pending_reason") or "").strip())
    ):
        return True, False, alert_dt, dedup_key

    cls = str(rec.get("classification") or "").upper()
    if cls not in _MATURE_CLASSIFICATIONS:
        return True, False, alert_dt, dedup_key

    eval_parsed = _parse_aware_utc_ns(rec.get("eval_ts_utc"))
    if eval_parsed is None:
        return True, False, alert_dt, dedup_key
    eval_dt, eval_ns = eval_parsed
    if _post_alert_monitor._is_sealed_holdout_dt(eval_dt):
        return False, False, None, None
    eff_max_h = max_horizon_ns if max_horizon_ns is not None else _DEFAULT_MAX_EVAL_HORIZON_NS
    if (
        eval_ns > eff_now_ns
        or (manifest_gen_ns is not None and eval_ns > manifest_gen_ns)
        or eval_ns < alert_ns + min_horizon_ns
        or eval_ns - alert_ns > eff_max_h
        or (bar_raw is not None and bar_parsed is not None and bar_parsed[1] > eval_ns)
    ):
        return True, False, alert_dt, dedup_key

    stop_exit_raw = rec.get("stop_exit_ts_utc")
    if stop_exit_raw is not None:
        stop_parsed = _parse_aware_utc_ns(stop_exit_raw)
        if stop_parsed is None:
            return True, False, alert_dt, dedup_key
        stop_dt, stop_ns = stop_parsed
        if _post_alert_monitor._is_sealed_holdout_dt(stop_dt):
            return False, False, None, None
        if (
            stop_ns > eff_now_ns
            or (manifest_gen_ns is not None and stop_ns > manifest_gen_ns)
            or stop_ns > eval_ns
            or stop_ns < alert_ns
        ):
            return True, False, alert_dt, dedup_key

    if not _record_has_valid_realized_outcome(rec):
        return True, False, alert_dt, dedup_key

    return True, True, alert_dt, dedup_key


def _verify_post_alert_manifest_provenance(
    post_alert_doc: Mapping[str, Any] | None,
    eff_now_ns: int,
) -> tuple[bool, int, int | None, int | None]:
    """Verify digest, mode, generation time, holdout purity across ALL records, & horizons."""
    if not isinstance(post_alert_doc, Mapping):
        return False, _MIN_EVAL_HORIZON_NS, None, None
    if not _post_alert_monitor.verify_manifest_sha256(post_alert_doc):
        return False, _MIN_EVAL_HORIZON_NS, None, None
    if post_alert_doc.get("grading_mode") != "LIVE_RECORD_SHADOW":
        return False, _MIN_EVAL_HORIZON_NS, None, None
    gen_parsed = _parse_aware_utc_ns(post_alert_doc.get("generated_at_utc"))
    if gen_parsed is None or gen_parsed[1] > eff_now_ns:
        return False, _MIN_EVAL_HORIZON_NS, None, None
    gen_ns = gen_parsed[1]

    tuning = post_alert_doc.get("compounding_tuning_signals")
    if not isinstance(tuning, Mapping) or type(tuning.get("holdout_contaminated")) is not bool:
        return False, _MIN_EVAL_HORIZON_NS, None, None
    if tuning.get("holdout_contaminated") is True:
        return False, _MIN_EVAL_HORIZON_NS, None, None

    # Holdout contamination in ANY record (including signal_ts_utc/bar_ts_utc) invalidates manifest.
    recs_raw = post_alert_doc.get("records")
    if isinstance(recs_raw, list):
        for rec in recs_raw:
            if not isinstance(rec, Mapping):
                continue
            if _post_alert_monitor._record_touches_sealed_holdout(rec) or (
                "holdout_contaminated" in rec
                and rec["holdout_contaminated"] is not False
                and rec["holdout_contaminated"] is not None
            ):
                return False, _MIN_EVAL_HORIZON_NS, None, None
            for ts_k in (
                "alert_ts_utc",
                "eval_ts_utc",
                "stop_exit_ts_utc",
                "signal_ts_utc",
                "bar_ts_utc",
            ):
                if rec.get(ts_k) is not None:
                    p_ts = _parse_aware_utc_ns(rec.get(ts_k))
                    if p_ts is not None and _post_alert_monitor._is_sealed_holdout_dt(p_ts[0]):
                        return False, _MIN_EVAL_HORIZON_NS, None, None

    min_h_ns = _MIN_EVAL_HORIZON_NS
    max_h_ns: int | None = _DEFAULT_MAX_EVAL_HORIZON_NS
    if "horizon_window" in post_alert_doc and post_alert_doc["horizon_window"] is not None:
        hw = post_alert_doc["horizon_window"]
        if not isinstance(hw, Mapping):
            return False, _MIN_EVAL_HORIZON_NS, None, None
        if "min_horizon_sec" in hw and hw["min_horizon_sec"] is not None:
            mh = hw["min_horizon_sec"]
            if type(mh) is not int or mh < 0:
                return False, _MIN_EVAL_HORIZON_NS, None, None
            min_h_ns = max(_MIN_EVAL_HORIZON_NS, mh * 1_000_000_000)
        if "max_horizon_sec" in hw and hw["max_horizon_sec"] is not None:
            xh = hw["max_horizon_sec"]
            if type(xh) is not int or xh <= 0 or xh * 1_000_000_000 < min_h_ns:
                return False, _MIN_EVAL_HORIZON_NS, None, None
            max_h_ns = xh * 1_000_000_000
    return True, min_h_ns, max_h_ns, gen_ns


def _deduplicate_post_alert_records(
    raw_recs: Sequence[Any],
    eff_now_ns: int,
    *,
    min_h_ns: int,
    max_h_ns: int | None,
    gen_ns: int | None,
) -> list[tuple[Mapping[str, Any], bool, datetime]]:
    """Order-independent deduplication by physical event identity; demotes conflicts."""

    def _outcome_sig(m: Mapping[str, Any]) -> tuple[Any, ...]:
        ev_p = _parse_aware_utc_ns(m.get("eval_ts_utc"))
        st_p = _parse_aware_utc_ns(m.get("stop_exit_ts_utc"))
        return (
            str(m.get("classification") or "").upper(),
            _first_finite_float(m, ("net_bps",)),
            _first_finite_float(m, ("mfe_bps", "full_horizon_mfe_bps")),
            _first_finite_float(m, ("mae_bps", "full_horizon_mae_bps")),
            _extract_realized_net_r(m),
            (
                m.get("stopped_out")
                if (m.get("stopped_out") is None or type(m.get("stopped_out")) is bool)
                else ("__INVALID__", repr(m.get("stopped_out")))
            ),
            ev_p[1] if ev_p is not None else None,
            st_p[1] if st_p is not None else None,
        )

    groups: dict[tuple[Any, ...], list[tuple[Mapping[str, Any], bool, datetime, str]]] = {}
    for rec in raw_recs:
        if not isinstance(rec, Mapping):
            continue
        visible, is_mature, dt_utc, dkey = _record_is_mature_as_of(
            rec,
            eff_now_ns,
            min_horizon_ns=min_h_ns,
            max_horizon_ns=max_h_ns,
            manifest_gen_ns=gen_ns,
        )
        if not visible or dt_utc is None or dkey is None:
            continue
        track_s = str(rec.get("track") or "")
        groups.setdefault(dkey, []).append((rec, is_mature, dt_utc, track_s))

    out: list[tuple[Mapping[str, Any], bool, datetime]] = []
    for dkey in sorted(groups.keys()):
        entries = groups[dkey]
        tracks_claimed = sorted({tr for _, _, _, tr in entries if tr})
        if len(tracks_claimed) > 1:
            dt_first = entries[0][2]
            for tr_c in tracks_claimed:
                rep = next(r for r, _, _, tr in entries if tr == tr_c)
                out.append((rep, False, dt_first))
            continue
        mature_entries = [e for e in entries if e[1]]
        if len(mature_entries) > 1:
            sigs = {_outcome_sig(e[0]) for e in mature_entries}
            if len(sigs) > 1:
                out.append((mature_entries[0][0], False, mature_entries[0][2]))
                continue
        chosen = mature_entries[0] if mature_entries else entries[0]
        out.append((chosen[0], chosen[1], chosen[2]))
    return out


def _count_distinct_ny_sessions_by_track(
    post_alert_doc: Mapping[str, Any] | None,
    *,
    now_utc: datetime | None = None,
) -> dict[str, int]:
    """Count distinct valid as-of NYSE 24x5 sessions among the deduplicated mature cohort."""
    eff_now_ns = _dt_to_ns((now_utc or datetime.now(UTC)).astimezone(UTC))
    by_track_dates: dict[str, set[date]] = {
        TRACK_1_TECHNICAL_SECTOR_MID_LARGE: set(),
        TRACK_2_SMALL_CAP_EARLY_EXTREME: set(),
    }
    manifest_ok, min_h_ns, max_h_ns, gen_ns = _verify_post_alert_manifest_provenance(
        post_alert_doc, eff_now_ns
    )
    if not manifest_ok or not isinstance(post_alert_doc, Mapping):
        return {k: 0 for k in by_track_dates}
    recs = post_alert_doc.get("records")
    if not isinstance(recs, list):
        return {k: 0 for k in by_track_dates}
    for rec, is_mature, dt_utc in _deduplicate_post_alert_records(
        recs, eff_now_ns, min_h_ns=min_h_ns, max_h_ns=max_h_ns, gen_ns=gen_ns
    ):
        if not is_mature:
            continue
        track = str(rec.get("track") or "")
        sess_d = _nyse_24x5_session_date(dt_utc)
        if sess_d is not None and track in by_track_dates:
            by_track_dates[track].add(sess_d)
    return {k: len(v) for k, v in by_track_dates.items()}


def build_post_alert_progress(
    post_alert_doc: Mapping[str, Any] | None,
    *,
    now_utc: datetime | None = None,
) -> tuple[list[TrackPromotionProgress], pl.DataFrame]:
    """Build verified Track 1/2 promotion-gate progress models and graded outcome table."""
    eff_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    eff_now_ns = _dt_to_ns(eff_now)
    manifest_verified, min_h_ns, max_h_ns, gen_ns = _verify_post_alert_manifest_provenance(
        post_alert_doc, eff_now_ns
    )
    real_sip_ok = manifest_verified and _manifest_has_real_sip_provenance(post_alert_doc)
    raw_recs = (
        post_alert_doc.get("records")
        if (
            manifest_verified
            and isinstance(post_alert_doc, Mapping)
            and isinstance(post_alert_doc.get("records"), list)
        )
        else None
    )
    dedup_recs = (
        _deduplicate_post_alert_records(
            raw_recs, eff_now_ns, min_h_ns=min_h_ns, max_h_ns=max_h_ns, gen_ns=gen_ns
        )
        if raw_recs is not None
        else []
    )
    as_of_recs: list[tuple[Mapping[str, Any], bool]] = [(r, mat) for r, mat, _ in dedup_recs]
    sessions_by_track: dict[str, set[date]] = {
        TRACK_1_TECHNICAL_SECTOR_MID_LARGE: set(),
        TRACK_2_SMALL_CAP_EARLY_EXTREME: set(),
    }
    for rec, is_mature, dt_utc in dedup_recs:
        if not is_mature:
            continue
        tr_k = str(rec.get("track") or "")
        sess_d = _nyse_24x5_session_date(dt_utc)
        if sess_d is not None and tr_k in sessions_by_track:
            sessions_by_track[tr_k].add(sess_d)

    def _mean_decimal_safe(vals: list[Decimal]) -> Decimal | None:
        if not vals:
            return None
        try:
            avg = sum(vals, _ZERO) / Decimal(len(vals))
            return avg if avg.is_finite() else None
        except (InvalidOperation, OverflowError, ValueError):
            return None

    def _fmt_mean_str(avg: Decimal | None) -> str | None:
        return f"{avg:.2f}" if avg is not None else None

    raw_tuning = (
        post_alert_doc.get("compounding_tuning_signals")
        if isinstance(post_alert_doc, Mapping)
        else None
    )
    tuning_map: Mapping[str, Any] = raw_tuning if isinstance(raw_tuning, Mapping) else {}
    has_bt_key = "by_track_signals" in tuning_map
    raw_bt = tuning_map.get("by_track_signals")
    bt_container_bad = has_bt_key and (not isinstance(raw_bt, Mapping) or len(raw_bt) == 0)
    by_track_tuning: Mapping[str, Any] = raw_bt if isinstance(raw_bt, Mapping) else {}
    if isinstance(raw_bt, Mapping) and not set(raw_bt.keys()).issubset(_VALID_TRACKS):
        bt_container_bad = True
    populated_tracks = [
        tr
        for tr in _VALID_TRACKS
        if any(mat and str(r.get("track") or "") == tr for r, mat in as_of_recs)
    ]

    def _strict_int_floor(cfg: Mapping[str, Any], key: str, default_v: int) -> tuple[bool, int]:
        if key not in cfg or cfg[key] is None:
            return True, default_v
        v = cfg[key]
        if type(v) is not int or v < 0:
            return False, default_v
        return True, max(default_v, v)

    def _strict_float_bound(
        cfg: Mapping[str, Any], key: str, default_v: float, *, take_max: bool
    ) -> tuple[bool, float]:
        if key not in cfg or cfg[key] is None:
            return True, default_v
        v = cfg[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return False, default_v
        fv = float(v)
        if not (0.0 <= fv <= 1.0):
            return False, default_v
        return True, (max(default_v, fv) if take_max else min(default_v, fv))

    progress_list: list[TrackPromotionProgress] = []
    for track_name in (TRACK_1_TECHNICAL_SECTOR_MID_LARGE, TRACK_2_SMALL_CAP_EARLY_EXTREME):
        if raw_recs is not None:
            t_pairs = [
                (r, mat)
                for r, mat in as_of_recs
                if str(r.get("track") or TRACK_1_TECHNICAL_SECTOR_MID_LARGE) == track_name
            ]
            t_recs = [r for r, _ in t_pairs]
            mature_recs = [r for r, mat in t_pairs if mat]
            total_alerts_n = len(t_recs)
            mature_n = len(mature_recs)
            c_true = sum(
                1
                for r in mature_recs
                if str(r.get("classification") or "").upper() == "TRUE_EARLY_META_TREND"
            )
            c_ext = sum(
                1
                for r in mature_recs
                if str(r.get("classification") or "").upper() == "EXTENDED_ENTRY_WINNER"
            )
            c_trap = sum(
                1
                for r in mature_recs
                if str(r.get("classification") or "").upper() == "POST_INCENTIVE_CHASE_TRAP"
            )
            c_noise = sum(
                1
                for r in mature_recs
                if str(r.get("classification") or "").upper() == "FALSE_ALARM_NOISE"
            )
            c_pend = total_alerts_n - mature_n
            net_decimals = [
                d
                for r in mature_recs
                if (v := _first_finite_float(r, ("net_bps",))) is not None
                and (d := _safe_decimal(v)) is not None
            ]
            mean_net_dec = _mean_decimal_safe(net_decimals)
            m_net = _fmt_mean_str(mean_net_dec)
            m_mfe = _fmt_mean_str(
                _mean_decimal_safe(
                    [
                        d
                        for r in mature_recs
                        if (v := _first_finite_float(r, ("mfe_bps", "full_horizon_mfe_bps")))
                        is not None
                        and (d := _safe_decimal(v)) is not None
                    ]
                )
            )
            m_mae = _fmt_mean_str(
                _mean_decimal_safe(
                    [
                        d
                        for r in mature_recs
                        if (v := _first_finite_float(r, ("mae_bps", "full_horizon_mae_bps")))
                        is not None
                        and (d := _safe_decimal(v)) is not None
                    ]
                )
            )
            m_r = _fmt_mean_str(
                _mean_decimal_safe(
                    [
                        d
                        for r in mature_recs
                        if (v := _extract_realized_net_r(r)) is not None
                        and (d := _safe_decimal(v)) is not None
                    ]
                )
            )
        else:
            t_recs = []
            mature_recs = []
            net_decimals = []
            mean_net_dec = None
            total_alerts_n = 0
            mature_n = 0
            c_true = c_ext = c_trap = c_noise = c_pend = 0
            m_net = m_mfe = m_mae = m_r = None

        sessions_n = len(sessions_by_track.get(track_name, set()))
        cov_ratio = (mature_n / float(total_alerts_n)) if total_alerts_n > 0 else 0.0
        # Evaluate gate using exact unrounded net mean rather than display-rounded 2dp string.
        mean_net_f = float(mean_net_dec) if mean_net_dec is not None else None
        chase_rate_f = (c_trap / float(mature_n)) if mature_n > 0 else None
        mono_obj = (
            _post_alert_monitor.compute_monotonic_optuna_objective_bps(mean_net_f, chase_rate_f)
            if mean_net_f is not None and chase_rate_f is not None
            else None
        )
        raw_ts_present = track_name in by_track_tuning
        raw_ts = by_track_tuning.get(track_name)
        track_sig_malformed = bt_container_bad or (
            raw_ts_present and not isinstance(raw_ts, Mapping)
        )
        t_sig: Mapping[str, Any] = raw_ts if isinstance(raw_ts, Mapping) else {}
        if isinstance(raw_ts, Mapping):
            if "track" in t_sig and t_sig["track"] is not None and t_sig["track"] != track_name:
                track_sig_malformed = True
            if "holdout_contaminated" in t_sig and t_sig["holdout_contaminated"] is not False:
                if t_sig["holdout_contaminated"] is not None:
                    track_sig_malformed = True
                if t_sig["holdout_contaminated"] is True:
                    track_sig_malformed = True
            if t_sig.get("holdout_contaminated") is True:
                track_sig_malformed = True
        top_track_tag = tuning_map.get("track")
        top_track_ok = top_track_tag is None or (
            isinstance(top_track_tag, str) and top_track_tag == track_name
        )
        single_pop = (
            not has_bt_key
            and top_track_ok
            and len(populated_tracks) == 1
            and populated_tracks[0] == track_name
        )
        has_track_sig = isinstance(raw_ts, Mapping)
        if track_sig_malformed or not (has_track_sig or single_pop):
            raw_pbo = None
        elif has_track_sig and "cpcv_pbo" in t_sig:
            raw_pbo = t_sig.get("cpcv_pbo")
        elif has_track_sig:
            raw_pbo = None
        else:
            raw_pbo = tuning_map.get("cpcv_pbo")

        def _finite_nonbool_float(v_in: Any) -> float | None:
            if v_in is None or isinstance(v_in, bool) or not isinstance(v_in, (int, float)):
                return None
            fv_in = float(v_in)
            return fv_in if math.isfinite(fv_in) else None

        pbo_f = _finite_nonbool_float(raw_pbo)
        top_pbo_raw = tuning_map.get("cpcv_pbo") if "cpcv_pbo" in tuning_map else None
        top_pbo_f = (
            _finite_nonbool_float(top_pbo_raw)
            if "cpcv_pbo" in tuning_map and top_pbo_raw is not None
            else None
        )
        ready_src = (
            {}
            if track_sig_malformed
            else (t_sig if has_track_sig else (tuning_map if single_pop else {}))
        )
        refusal_raw = ready_src.get("optuna_refusal_reasons")
        refusal_ok = (refusal_raw is None) or (
            isinstance(refusal_raw, list) and len(refusal_raw) == 0
        )
        top_refusal_raw = tuning_map.get("optuna_refusal_reasons")
        top_refusal_ok = (top_refusal_raw is None) or (
            isinstance(top_refusal_raw, list) and len(top_refusal_raw) == 0
        )
        ready_flag = ready_src.get("optuna_ready")
        top_ready_flag = tuning_map.get("optuna_ready") if "optuna_ready" in tuning_map else True
        declared_obj_ok = True
        for obj_src in (t_sig, tuning_map):
            if (
                "monotonic_optuna_objective_bps" in obj_src
                and obj_src["monotonic_optuna_objective_bps"] is not None
            ):
                ov = obj_src["monotonic_optuna_objective_bps"]
                if (
                    isinstance(ov, bool)
                    or not isinstance(ov, (int, float))
                    or not math.isfinite(float(ov))
                    or float(ov) <= 0.0
                ):
                    declared_obj_ok = False
        ok_n, eff_min_n = _strict_int_floor(tuning_map, "min_optuna_sample_size", MIN_MATURE_N)
        ok_n_t, eff_min_n = _strict_int_floor(t_sig, "min_mature_alerts", eff_min_n)
        ok_s, eff_min_sess = _strict_int_floor(tuning_map, "min_nyse_sessions", MIN_NYSE_SESSIONS)
        ok_c, eff_min_cov = _strict_float_bound(
            tuning_map,
            "min_coverage_ratio",
            _post_alert_monitor.DEFAULT_MIN_COVERAGE_RATIO,
            take_max=True,
        )
        ok_p, eff_max_pbo = _strict_float_bound(
            tuning_map,
            "max_cpcv_pbo",
            _post_alert_monitor.DEFAULT_MAX_CPCV_PBO_EXCLUSIVE,
            take_max=False,
        )
        decl_src_chk = t_sig if has_track_sig else (tuning_map if single_pop else {})
        decl_counts_ok = True
        for dk in ("usable_denominator", "mature_n"):
            if dk in decl_src_chk:
                dv = decl_src_chk[dk]
                if type(dv) is not int or dv < eff_min_n or dv <= 0:
                    decl_counts_ok = False
        for sk in ("nyse_sessions_observed", "sessions_observed"):
            if sk in decl_src_chk:
                sv = decl_src_chk[sk]
                if type(sv) is not int or sv < eff_min_sess or sv <= 0:
                    decl_counts_ok = False
        if "coverage_ratio" in decl_src_chk:
            cv_d = decl_src_chk["coverage_ratio"]
            if (
                isinstance(cv_d, bool)
                or not isinstance(cv_d, (int, float))
                or not math.isfinite(float(cv_d))
                or float(cv_d) < eff_min_cov
            ):
                decl_counts_ok = False
        thresholds_valid = (
            ok_n
            and ok_n_t
            and ok_s
            and ok_c
            and ok_p
            and eff_max_pbo > 0.0
            and not track_sig_malformed
            and decl_counts_ok
        )
        top_pbo_ok = True
        if "cpcv_pbo" in tuning_map and tuning_map.get("cpcv_pbo") is not None:
            top_pbo_ok = top_pbo_f is not None and 0.0 <= top_pbo_f < eff_max_pbo
        sig_not_refused = (
            not track_sig_malformed
            and ready_flag is True
            and top_ready_flag is True
            and refusal_ok
            and top_refusal_ok
            and top_pbo_ok
            and declared_obj_ok
        )

        def _extract_dsr_from_src(src_m: Mapping[str, Any]) -> float | None:
            has_oos = "oos_dsr" in src_m and src_m["oos_dsr"] is not None
            has_dsr = "dsr" in src_m and src_m["dsr"] is not None
            if not has_oos and not has_dsr:
                return None
            v_oos = _finite_nonbool_float(src_m["oos_dsr"]) if has_oos else None
            v_dsr = _finite_nonbool_float(src_m["dsr"]) if has_dsr else None
            if has_oos and v_oos is None:
                return None
            if has_dsr and v_dsr is None:
                return None
            if v_oos is not None and v_dsr is not None and abs(v_oos - v_dsr) > 1e-12:
                return None
            chosen_d = v_oos if has_oos else v_dsr
            if chosen_d is None or not (0.0 <= chosen_d <= 1.0):
                return None
            return chosen_d

        if track_sig_malformed:
            dsr_f = None
        elif has_track_sig:
            dsr_f = _extract_dsr_from_src(t_sig)
        elif single_pop:
            dsr_f = _extract_dsr_from_src(tuning_map)
        else:
            dsr_f = None
        ab_eligible = (
            manifest_verified
            and real_sip_ok
            and thresholds_valid
            and mature_n >= eff_min_n
            and sessions_n >= eff_min_sess
            and cov_ratio >= eff_min_cov
            and mean_net_f is not None
            and mean_net_f > 0.0
            and mono_obj is not None
            and mono_obj > 0.0
            and pbo_f is not None
            and 0.0 <= pbo_f < eff_max_pbo
            and sig_not_refused
        )
        promotion_cleared = ab_eligible and dsr_f is not None and dsr_f >= 0.95
        progress_list.append(
            TrackPromotionProgress(
                track=track_name,
                total_alerts=total_alerts_n,
                mature_n=mature_n,
                mature_target=eff_min_n,
                mature_progress_pct=(
                    round(min(100.0, (mature_n / eff_min_n) * 100.0), 1) if eff_min_n > 0 else 0.0
                ),
                nyse_sessions_observed=sessions_n,
                nyse_sessions_target=eff_min_sess,
                nyse_sessions_progress_pct=(
                    round(min(100.0, (sessions_n / eff_min_sess) * 100.0), 1)
                    if eff_min_sess > 0
                    else 0.0
                ),
                true_early_meta_trend=c_true,
                extended_entry_winner=c_ext,
                post_incentive_chase_trap=c_trap,
                false_alarm_noise=c_noise,
                pending_outcome=c_pend,
                mean_net_bps=m_net,
                mean_mfe_bps=m_mfe,
                mean_mae_bps=m_mae,
                mean_r_multiple=m_r,
                real_sip_verified=real_sip_ok,
                dsr_value=dsr_f,
                promotion_clearance_status=(
                    "PAPER_PROMOTION_ELIGIBLE" if promotion_cleared else "PAPER_SHADOW_ONLY"
                ),
                promotion_gate_status=(
                    "ELIGIBLE_FOR_AB_EVALUATION" if ab_eligible else "INSUFFICIENT_SAMPLE"
                ),
            )
        )

    rec_schema: dict[str, Any] = {
        "symbol": pl.String,
        "track": pl.String,
        "side": pl.String,
        "classification": pl.String,
        "entry_price": pl.String,
        "net_bps": pl.Float64,
        "mfe_bps": pl.Float64,
        "mae_bps": pl.Float64,
        "r_multiple": pl.Float64,
        "lossless_tier": pl.String,
        "alert_ts_utc": pl.String,
    }
    rows: list[dict[str, Any]] = []
    for rec, is_mature in as_of_recs:
        norm_s = normalize_side(rec.get("side"))
        cls_raw = str(rec.get("classification") or "PENDING_OUTCOME").upper()
        cls_safe = (
            cls_raw if is_mature and cls_raw in _MATURE_CLASSIFICATIONS else "PENDING_OUTCOME"
        )
        tier_raw = str(rec.get("highest_lossless_tier_reached") or "NONE").strip().upper()
        tier_safe = tier_raw if tier_raw in _VALID_LOSSLESS_TIERS else "NONE"
        dt_parsed = _parse_aware_utc_ns(rec.get("alert_ts_utc"))
        rows.append(
            {
                "symbol": _safe_symbol_validated(rec.get("symbol")) or "REDACTED",
                "track": str(rec.get("track") or ""),
                "side": norm_s if norm_s is not None else "UNKNOWN",
                "classification": cls_safe,
                "entry_price": _format_valid_price_str(rec.get("entry_price")),
                "net_bps": _first_finite_float(rec, ("net_bps",)) if is_mature else None,
                "mfe_bps": (
                    _first_finite_float(rec, ("mfe_bps", "full_horizon_mfe_bps"))
                    if is_mature
                    else None
                ),
                "mae_bps": (
                    _first_finite_float(rec, ("mae_bps", "full_horizon_mae_bps"))
                    if is_mature
                    else None
                ),
                "r_multiple": _extract_realized_net_r(rec) if is_mature else None,
                "lossless_tier": tier_safe if is_mature else "NONE",
                "alert_ts_utc": dt_parsed[0].isoformat() if dt_parsed is not None else "",
            }
        )
    records_df = pl.DataFrame(rows, schema=rec_schema) if rows else pl.DataFrame(schema=rec_schema)
    if records_df.height > 0:
        records_df = records_df.sort(
            by=["classification", "net_bps", "symbol"],
            descending=[False, True, False],
            nulls_last=True,
        )
    return progress_list, records_df


def build_optuna_cpcv_df(
    optuna_doc: Mapping[str, Any] | None,
    sim_db_stats: Mapping[str, Any],
    *,
    now_utc: datetime | None = None,
) -> pl.DataFrame:
    """Build Optuna Walk-Forward / CPCV PBO gate summary table."""
    schema: dict[str, Any] = {
        "study": pl.String,
        "mode": pl.String,
        "verdict": pl.String,
        "folds": pl.Int64,
        "baseline_net_bps": pl.Float64,
        "optuna_net_bps": pl.Float64,
        "optuna_pf": pl.Float64,
        "max_dd_bps": pl.Float64,
        "falsification_passed": pl.Boolean,
    }
    rows: list[dict[str, Any]] = []
    eff_now_ns_opt = _dt_to_ns((now_utc or datetime.now(UTC)).astimezone(UTC))
    if isinstance(optuna_doc, Mapping):
        doc_hs_p = _parse_aware_utc_ns(optuna_doc.get("holdout_start_utc"))
        doc_hs_bad = optuna_doc.get("holdout_start_utc") is not None and doc_hs_p is None
        all_study_hs: list[int] = [doc_hs_p[1]] if doc_hs_p is not None else []
        for _sn, _pl in optuna_doc.items():
            if (
                isinstance(_pl, Mapping)
                and "verdict" in _pl
                and _pl.get("holdout_start_utc") is not None
            ):
                _shp = _parse_aware_utc_ns(_pl.get("holdout_start_utc"))
                if _shp is not None:
                    all_study_hs.append(_shp[1])
        earliest_hs_ns = min(all_study_hs) if all_study_hs else None

        def _ts_clean_opt(raw_t: Any, *, hs_ns: int | None = None) -> bool:
            if raw_t is None:
                return True
            gp = _parse_aware_utc_ns(raw_t)
            cands_hs = [
                x
                for x in (earliest_hs_ns, doc_hs_p[1] if doc_hs_p is not None else None, hs_ns)
                if x is not None
            ]
            eff_hs = min(cands_hs) if cands_hs else None
            return (
                gp is not None
                and gp[1] <= eff_now_ns_opt
                and not _post_alert_monitor._is_sealed_holdout_dt(gp[0])
                and (eff_hs is None or gp[1] < eff_hs)
            )

        doc_gen_ok = (
            not doc_hs_bad
            and _ts_clean_opt(optuna_doc.get("generated_at_utc"))
            and _ts_clean_opt(optuna_doc.get("as_of_utc"))
        )
        doc_contam = (
            "holdout_contaminated" in optuna_doc
            and optuna_doc.get("holdout_contaminated") is not False
            and optuna_doc.get("holdout_contaminated") is not None
        )
        doc_refused = (
            ("optuna_ready" in optuna_doc and optuna_doc.get("optuna_ready") is not True)
            or ("accepted" in optuna_doc and optuna_doc.get("accepted") is not True)
            or ("passed" in optuna_doc and optuna_doc.get("passed") is not True)
            or bool(optuna_doc.get("optuna_refusal_reasons"))
            or bool(optuna_doc.get("refusal_reasons"))
        )
        for study_name, payload in sorted(optuna_doc.items()):
            if not isinstance(payload, Mapping) or "verdict" not in payload:
                continue
            raw_folds = payload.get("n_folds")
            if type(raw_folds) is int and 0 < raw_folds <= _MAX_ABS_INT:
                folds_n = raw_folds
                folds_ok = True
            else:
                folds_n = 0
                folds_ok = False
            st_hs_p = _parse_aware_utc_ns(payload.get("holdout_start_utc"))
            st_hs_bad = payload.get("holdout_start_utc") is not None and st_hs_p is None
            st_hs_ns = st_hs_p[1] if st_hs_p is not None else None
            st_gen_ok = (
                not st_hs_bad
                and _ts_clean_opt(payload.get("generated_at_utc"), hs_ns=st_hs_ns)
                and _ts_clean_opt(payload.get("as_of_utc"), hs_ns=st_hs_ns)
            )
            st_contam = (
                "holdout_contaminated" in payload
                and payload.get("holdout_contaminated") is not False
                and payload.get("holdout_contaminated") is not None
            )
            st_refused = (
                ("optuna_ready" in payload and payload.get("optuna_ready") is not True)
                or ("accepted" in payload and payload.get("accepted") is not True)
                or ("passed" in payload and payload.get("passed") is not True)
                or bool(payload.get("optuna_refusal_reasons"))
                or bool(payload.get("refusal_reasons"))
            )
            verdict_tok = str(payload.get("verdict") or "").strip().upper()
            verdict_ok = verdict_tok in {"ACCEPTED", "PASS", "PASSED", "VERIFIED"}
            base = (
                payload.get("baseline_oos")
                if isinstance(payload.get("baseline_oos"), Mapping)
                else {}
            )
            opt = (
                payload.get("optuna_oos") if isinstance(payload.get("optuna_oos"), Mapping) else {}
            )
            fals = (
                payload.get("falsification")
                if isinstance(payload.get("falsification"), Mapping)
                else {}
            )
            fals_contam = (
                "holdout_contaminated" in fals
                and fals.get("holdout_contaminated") is not False
                and fals.get("holdout_contaminated") is not None
            )
            fals_hs_p = _parse_aware_utc_ns(fals.get("holdout_start_utc"))
            fals_hs_bad = fals.get("holdout_start_utc") is not None and fals_hs_p is None
            fals_gen_ok = (
                not fals_hs_bad
                and _ts_clean_opt(
                    fals.get("generated_at_utc"),
                    hs_ns=fals_hs_p[1] if fals_hs_p is not None else st_hs_ns,
                )
                and _ts_clean_opt(
                    fals.get("as_of_utc"),
                    hs_ns=fals_hs_p[1] if fals_hs_p is not None else st_hs_ns,
                )
            )
            fals_refused = (
                fals_contam
                or not fals_gen_ok
                or ("accepted" in fals and fals.get("accepted") is not True)
                or ("optuna_ready" in fals and fals.get("optuna_ready") is not True)
                or any(
                    bool(fals.get(rk))
                    for rk in ("rejection_reasons", "refusal_reasons", "reasons", "error")
                )
            )
            prov_ok = (
                doc_gen_ok
                and st_gen_ok
                and not doc_contam
                and not st_contam
                and not doc_refused
                and not st_refused
                and not fals_refused
            )
            pass_row = bool(prov_ok and folds_ok and verdict_ok and fals.get("passed") is True)
            rows.append(
                {
                    "study": sanitize_display_text(study_name),
                    "mode": sanitize_display_text(payload.get("mode") or "unknown"),
                    "verdict": (
                        sanitize_display_text(payload.get("verdict") or "UNKNOWN")
                        if prov_ok
                        else "INVALID_PROVENANCE"
                    ),
                    "folds": folds_n,
                    "baseline_net_bps": _first_finite_float(base, ("net_expectancy_bps",)),
                    "optuna_net_bps": _first_finite_float(opt, ("net_expectancy_bps",)),
                    "optuna_pf": _first_finite_float(opt, ("net_profit_factor",)),
                    "max_dd_bps": _first_finite_float(opt, ("max_drawdown_bps",)),
                    "falsification_passed": pass_row,
                }
            )
    if not rows and sim_db_stats.get("present"):
        folds_db = int(sim_db_stats.get("cpcv_folds") or 0)
        passed_v = int(sim_db_stats.get("passed_verdicts") or 0)
        failed_v = int(sim_db_stats.get("failed_verdicts") or 0)
        db_verdict_ok = (
            sim_db_stats.get("verdict_verified") is True
            and folds_db > 0
            and passed_v > 0
            and failed_v == 0
        )
        rows.append(
            {
                "study": "sim_prewall_audit.duckdb",
                "mode": "prewall_cpcv_ledger",
                "verdict": f"{sim_db_stats.get('six_gate_verdicts', 0)} verdicts recorded",
                "folds": int(sim_db_stats.get("cpcv_folds") or 0),
                "baseline_net_bps": None,
                "optuna_net_bps": None,
                "optuna_pf": None,
                "max_dd_bps": None,
                "falsification_passed": db_verdict_ok,
            }
        )
    return pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)


def compute_rule612_symbol_preview(
    *,
    symbol: str,
    track: str,
    side: str,
    entry_price: Decimal,
    session: str = "RTH",
    natr_pct: Decimal | None = None,
) -> dict[str, str]:
    """Compute read-only Rule-612 stop/collar preview strictly via risk.py & engine.py."""
    verify_risk_kernel_sha256()
    norm_side = normalize_side(side)
    if norm_side is None:
        raise ValueError(f"Unsupported side for Rule-612 preview: {side!r}")
    if entry_price <= _ZERO:
        raise ValueError(f"entry_price must be > 0, got {entry_price}")
    eff_natr = (
        natr_pct
        if (natr_pct is not None and natr_pct > _ZERO)
        else (_DEFAULT_NATR_T1 if track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE else _DEFAULT_NATR_T2)
    )
    schedule_name, profiles = _eng.select_pooled_trailing_schedule(eff_natr)
    session_key = (
        session.upper()
        if session.upper() in {"PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"}
        else "RTH"
    )
    profile = _eng.get_session_protection_profile(session_key, profiles)
    entry_q = _risk.quantize_rule_612(entry_price, side=norm_side, is_stop=False)
    stop_q = _risk.compute_capped_stop_price(entry_q, norm_side)
    collar_pct = profile.limit_collar_pct
    if collar_pct > _ZERO:
        stop_limit_q = _eng.compute_collared_limit_price(stop_q, norm_side, collar_pct)
        collar_bps = str(int((collar_pct * Decimal("10000")).quantize(Decimal("1"))))
        exec_mode = f"STOP_LIMIT ({collar_bps}bp)"
    else:
        stop_limit_q = stop_q
        exec_mode = "STOP_MARKET (RTH 0bp)"
    stop_dist_pct = ((abs(entry_q - stop_q) / entry_q) * Decimal("100")).quantize(Decimal("0.01"))
    return {
        "symbol": sanitize_display_text(symbol).upper(),
        "track": track,
        "side": norm_side,
        "session": session_key,
        "entry_r612": str(entry_q),
        "capped_stop_r612": str(stop_q),
        "collared_limit_r612": str(stop_limit_q),
        "stop_dist_pct": f"{stop_dist_pct}% (<=2.00%)",
        "trailing_schedule": schedule_name,
        "order_mode": exec_mode,
        "protection_authority": "src/tier0_sota/risk.py",
    }


def build_lossless_tier_df(
    ranker_df: pl.DataFrame,
    perf_doc: Mapping[str, Any] | None = None,
) -> pl.DataFrame:
    """Build per-symbol read-only Rule-612 stop/collar tier table delegating strictly to risk.py."""
    schema: dict[str, Any] = {
        "symbol": pl.String,
        "track": pl.String,
        "side": pl.String,
        "session": pl.String,
        "entry_r612": pl.String,
        "capped_stop_r612": pl.String,
        "collared_limit_r612": pl.String,
        "stop_dist_pct": pl.String,
        "trailing_schedule": pl.String,
        "order_mode": pl.String,
        "protection_authority": pl.String,
    }
    ranker_track_by_sym: dict[str, str] = {
        str(r["symbol"]).upper(): str(r["track"])
        for r in ranker_df.to_dicts()
        if r.get("symbol") and r.get("track")
    }
    rows: list[dict[str, str]] = []
    seen: set[str] = set()

    if isinstance(perf_doc, Mapping) and isinstance(perf_doc.get("active_trailed_positions"), list):
        for pos in perf_doc["active_trailed_positions"]:
            if not isinstance(pos, Mapping):
                continue
            sym = sanitize_display_text(pos.get("symbol") or "").upper()
            px = _safe_decimal(pos.get("entry_price"))
            norm_side = normalize_side(pos.get("side"))
            if not sym or px is None or px <= _ZERO or norm_side is None or sym in seen:
                continue
            seen.add(sym)
            resolved_track = ranker_track_by_sym.get(sym) or _classify_track(pos)
            rows.append(
                compute_rule612_symbol_preview(
                    symbol=sym,
                    track=resolved_track,
                    side=norm_side,
                    entry_price=px,
                    session=str(pos.get("session") or "RTH"),
                )
            )

    for rec in ranker_df.head(15).to_dicts():
        sym = str(rec.get("symbol") or "").upper()
        px = _safe_decimal(rec.get("last_price"))
        norm_side = normalize_side(rec.get("side"))
        if not sym or px is None or px <= _ZERO or norm_side is None or sym in seen:
            continue
        seen.add(sym)
        rows.append(
            compute_rule612_symbol_preview(
                symbol=sym,
                track=str(rec.get("track") or TRACK_2_SMALL_CAP_EARLY_EXTREME),
                side=norm_side,
                entry_price=px,
                session=str(rec.get("session") or "RTH"),
            )
        )
    return pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)


def format_ranker_display_df(
    filtered_ranker_df: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, int], list[str]]:
    """Format Tab 1 ranker table, omitting ``ofi`` when 100% null to prevent empty-bar clutter."""
    has_non_null_ofi = (
        "ofi_pressure" in filtered_ranker_df.columns
        and filtered_ranker_df.height > 0
        and filtered_ranker_df["ofi_pressure"].null_count() < filtered_ranker_df.height
    )
    exprs: list[pl.Expr] = [
        pl.col("rank"),
        pl.when(pl.col("track") == TRACK_1_TECHNICAL_SECTOR_MID_LARGE)
        .then(pl.lit("T1"))
        .otherwise(pl.lit("T2"))
        .alias("trk"),
        pl.col("symbol"),
        pl.col("side"),
        pl.col("last_price").round(2).alias("price"),
        pl.col("daily_chg_pct").round(1).alias("chg_%"),
        pl.col("rvol").round(1).alias("rvol"),
    ]
    col_widths: dict[str, int] = {
        "rank": 46,
        "trk": 40,
        "symbol": 68,
        "side": 56,
        "price": 68,
        "chg_%": 58,
        "rvol": 52,
    }
    if has_non_null_ofi:
        exprs.append(pl.col("ofi_pressure").round(2).alias("ofi"))
        col_widths["ofi"] = 52
    exprs.extend(
        [
            pl.col("spread_bps").round(1).alias("spr_bp"),
            pl.when(pl.col("chase_status") == "POST_INCENTIVE_CHASE_REJECT")
            .then(pl.lit("CHASE_REJECT"))
            .otherwise(pl.lit("PASS"))
            .alias("chase"),
            pl.col("mtf_agreement").alias("mtf_post"),
            pl.col("session"),
        ]
    )
    col_widths.update(
        {
            "spr_bp": 60,
            "chase": 92,
            "mtf_post": 140,
            "session": 82,
        }
    )
    wrapped = ["chase", "mtf_post", "session"]
    return filtered_ranker_df.select(exprs), col_widths, wrapped


def build_tv_upstream_catalog_dfs(
    repo_root: Path | None = None,
    *,
    _admitted_libs_override: frozenset[str] | None = None,
    companion_verified: bool | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build fail-closed TradingView upstream indicator catalog & ta/14 status DataFrames."""
    admitted_libs: frozenset[str] = frozenset()
    if _admitted_libs_override is not None:
        admitted_libs = _admitted_libs_override
    elif repo_root is not None:
        try:
            admitted_libs = _load_admitted_tv_libraries_strict(repo_root)
        except (OSError, ValueError, RecursionError, _tv_layout.UpstreamMapAdmissionError):
            admitted_libs = frozenset()
    if companion_verified is None and repo_root is not None:
        companion_verified = load_pine_companion_summary(
            repo_root, _admitted_libs_override=admitted_libs
        ).passes_v2_contract

    catalog_rows: list[dict[str, str]] = []
    for item in _OFFICIAL_TV_BUILTINS:
        row = dict(item)
        if row["kind"] == "Pine v6 Library":
            if repo_root is None:
                row["status"] = (
                    "AUDIT_DRIFT" if companion_verified is False else "NOT_IN_UPSTREAM_MAP"
                )
                row["notes"] = (
                    "Companion audit unverified (AUDIT_DRIFT)"
                    if companion_verified is False
                    else "Repository upstream-map.toml unavailable or unverified (fail-closed)"
                )
            elif row["component"] in admitted_libs:
                row["status"] = "ADMITTED_IN_UPSTREAM_MAP"
                if companion_verified is False:
                    row["notes"] = (
                        "Admitted in upstream-map.toml (companion script unverified / AUDIT_DRIFT)"
                    )
            else:
                row["status"] = "NOT_IN_UPSTREAM_MAP"
                row["notes"] = "Not admitted in upstream-map.toml (fail-closed)"
        catalog_rows.append(row)

    diff_rows: list[dict[str, str]] = []
    for item in _TA14_UPGRADE_DIFF:
        row = dict(item)
        lib = row["library"]
        if repo_root is None:
            if lib in {"TradingView/ta", "TradingView/RelativeValue", "PineCoders/Time"}:
                row["current_pin"] = "Unverified"
                row["target_upgrade"] = "Pending repo/companion verification"
                row["migration_gate"] = (
                    "AUDIT_DRIFT"
                    if companion_verified is False
                    else "GATED_PENDING_UPSTREAM_MAP_BUMP"
                )
                row["verification_required"] = (
                    "Provide verified repo_root with admitted upstream-map.toml and valid companion"
                )
            diff_rows.append(row)
            continue
        if lib == "TradingView/ta":
            if "TradingView/ta/14" in admitted_libs:
                row["current_pin"] = "v14 (2026-08-04, 57 exports)"
                if companion_verified is False:
                    row["migration_gate"] = "ADMITTED_IN_MAP_COMPANION_DRIFT"
                    row["target_upgrade"] = "v14 (admitted in map; companion unverified)"
                    row["verification_required"] = (
                        "Admitted in upstream-map.toml; companion audit failed (AUDIT_DRIFT)"
                    )
                else:
                    row["migration_gate"] = "ADMITTED_ACTIVE_ON_MAIN"
            else:
                row["current_pin"] = (
                    "v10 (2025-04-24, 47 exports)"
                    if "TradingView/ta/10" in admitted_libs
                    else "Not yet admitted"
                )
                row["target_upgrade"] = "v14 (pending admission)"
                row["migration_gate"] = "GATED_PENDING_UPSTREAM_MAP_BUMP"
                row["verification_required"] = (
                    "Add TradingView/ta/14 to tradingview_active_admitted in upstream-map.toml"
                )
        elif lib == "TradingView/RelativeValue":
            if "TradingView/RelativeValue/3" in admitted_libs:
                row["current_pin"] = "v3 (2024-11-26, 3 exports)"
                if companion_verified is False:
                    row["migration_gate"] = "ADMITTED_IN_MAP_COMPANION_DRIFT"
                    row["target_upgrade"] = "v3 (admitted in map; companion unverified)"
                    row["verification_required"] = (
                        "Admitted in upstream-map.toml; companion audit failed (AUDIT_DRIFT)"
                    )
                else:
                    row["migration_gate"] = "ADMITTED_ACTIVE_ON_MAIN"
            else:
                row["current_pin"] = (
                    "Indirect via ta/10"
                    if "TradingView/ta/10" in admitted_libs
                    else "Not yet admitted"
                )
                row["target_upgrade"] = "v3 (pending admission)"
                row["migration_gate"] = "GATED_PENDING_UPSTREAM_MAP_BUMP"
                row["verification_required"] = (
                    "Add TradingView/RelativeValue/3 to tradingview_active_admitted "
                    "in upstream-map.toml"
                )
        elif lib == "PineCoders/Time":
            if "PineCoders/Time/5" in admitted_libs:
                if companion_verified is False:
                    row["current_pin"] = "v5 (admitted in map; companion unverified)"
                    row["migration_gate"] = "ADMITTED_IN_MAP_COMPANION_DRIFT"
                    row["target_upgrade"] = "v5 (admitted in map; companion unverified)"
                    row["verification_required"] = (
                        "Admitted in upstream-map.toml; companion audit failed (AUDIT_DRIFT)"
                    )
                else:
                    row["current_pin"] = "v5 (ADMITTED_ACTIVE)"
                    row["migration_gate"] = "ADMITTED_ACTIVE_ON_MAIN"
            else:
                row["current_pin"] = "Not yet admitted"
                row["target_upgrade"] = "v5 (pending admission)"
                row["migration_gate"] = "GATED_PENDING_UPSTREAM_MAP_BUMP"
                row["verification_required"] = (
                    "Add PineCoders/Time/5 to tradingview_active_admitted in upstream-map.toml"
                )
        diff_rows.append(row)

    return pl.DataFrame(catalog_rows), pl.DataFrame(diff_rows)


MIDPOINT_SHADOW_SCHEMA_VERSION: Final[Literal["tier0.w39-midpoint-passive-shadow.v1"]] = (
    "tier0.w39-midpoint-passive-shadow.v1"
)
TRACK1_EXECUTION_POLICY: Final[Literal["TRACK1_PASSIVE_ENTRY_FORBIDDEN"]] = (
    "TRACK1_PASSIVE_ENTRY_FORBIDDEN"
)
TRACK2_SHADOW_POLICY_ID: Final[Literal["E2_MID_15S_B0"]] = "E2_MID_15S_B0"
MIDPOINT_SHADOW_VERDICT: Final[Literal["HOLD_PAPER_DEFAULTS_FROZEN"]] = "HOLD_PAPER_DEFAULTS_FROZEN"


def _build_upstream_retirement_scoreboard_rows(
    pine: PineCompanionCockpitSummary,
) -> list[dict[str, str]]:
    """Build live Direct SOTA Upstream Legacy Retirement scoreboard from canonical #462 audit."""
    legacy_loc = 2771
    loc_delta = pine.loc - legacy_loc
    loc_pct_txt = "0.0%" if loc_delta == 0 else f"{(loc_delta / float(legacy_loc)) * 100.0:+.1f}%"
    legacy_slots = 142
    slots_delta = pine.plot_slots - legacy_slots
    slots_delta_txt = (
        "0 (0.00%)"
        if slots_delta == 0
        else f"{slots_delta:+d} ({(slots_delta / float(legacy_slots)) * 100.0:+.2f}%)"
    )
    legacy_req = 36
    req_delta = pine.request_calls - legacy_req
    req_delta_txt = (
        "0 (0.00%)"
        if req_delta == 0
        else f"{req_delta:+d} ({(req_delta / float(legacy_req)) * 100.0:+.2f}%)"
    )
    ac_reduction_ratio = (_LEGACY_ALERTCONDITION_COUNT - pine.alertcondition_count) / float(
        _LEGACY_ALERTCONDITION_COUNT
    )
    ac_pct_txt = (
        "0.00%"
        if pine.alertcondition_count == _LEGACY_ALERTCONDITION_COUNT
        else f"{-ac_reduction_ratio * 100.0:+.2f}%"
    )
    if pine.raw_alert_calls is None:
        raw_alert_target = "unverified alert()"
        raw_alert_pct_txt = "unverified"
    else:
        raw_alert_target = f"{pine.raw_alert_calls} alert()"
        raw_delta = pine.raw_alert_calls - _LEGACY_RAW_ALERT_CALLS
        raw_alert_pct_txt = (
            "0.00%"
            if raw_delta == 0
            else f"{(raw_delta / float(_LEGACY_RAW_ALERT_CALLS)) * 100.0:+.2f}%"
        )
    slot_ceiling = min(
        pine.max_plot_slots,
        _tv_layout.V2_COMPANION_MAX_PLOT_SLOTS,
        _tv_layout.TV_HARD_PLOT_SLOT_LIMIT,
    )
    audit_unverified = (
        not pine.passes_v2_contract and pine.loc == 0 and pine.admitted_ta_pin == "UNKNOWN"
    )
    loc_target = (
        "UNVERIFIED (audit failed)"
        if audit_unverified
        else f"{pine.loc} LOC ({pine.admitted_ta_pin}, #462)"
    )
    loc_delta_display = "unverified" if audit_unverified else f"{loc_pct_txt} ({pine.loc}/2,771)"
    slots_target = (
        "UNVERIFIED (audit failed)"
        if audit_unverified
        else f"{pine.plot_slots} / {_tv_layout.TV_HARD_PLOT_SLOT_LIMIT} (cap {slot_ceiling})"
    )
    req_target = (
        "UNVERIFIED (audit failed)"
        if audit_unverified
        else (
            f"{pine.request_calls} causal 2-idx HTF (cap {_V2_COMPANION_MAX_REQUEST_CALLS})"
            if pine.passes_v2_contract
            else f"{pine.request_calls} call(s) (UNVERIFIED / AUDIT_DRIFT)"
        )
    )
    layout_ok = (
        pine.passes_v2_contract
        and pine.show_card_default_false
        and pine.plot_vwap_default_false
        and pine.clean_status_line
        and _tv_layout.MIN_PRICE_PANE_HEIGHT_PCT <= pine.min_price_pane_height_pct <= 100
        and 0 <= pine.max_lower_subpanes <= _tv_layout.MAX_LOWER_SUBPANES
    )
    return [
        {
            "surface": "Pine v6 Companion LOC",
            "legacy_main": "2,771 LOC (4 files)",
            "direct_upstream_target": loc_target,
            "reduction_delta": loc_delta_display,
            "status": (
                "MERGED_462"
                if (
                    pine.passes_v2_contract
                    and pine.admitted_ta_pin == "TradingView/ta/14"
                    and 0 < pine.loc < _tv_layout.V2_COMPANION_MAX_LOC
                )
                else "AUDIT_DRIFT"
            ),
        },
        {
            "surface": "Runtime Plot Slots",
            "legacy_main": "142 gross (63/64 pk)",
            "direct_upstream_target": slots_target,
            "reduction_delta": "unverified" if audit_unverified else slots_delta_txt,
            "status": (
                "MERGED_462"
                if pine.passes_v2_contract and 1 <= pine.plot_slots <= slot_ceiling
                else "AUDIT_DRIFT"
            ),
        },
        {
            "surface": "Custom Indicator Blocks",
            "legacy_main": "22 custom blocks",
            "direct_upstream_target": (
                "UNVERIFIED (audit failed)"
                if audit_unverified or pine.custom_block_count is None
                else (
                    "0 custom indicators"
                    if (pine.custom_block_count == 0 and pine.passes_v2_contract)
                    else f"AUDIT_DRIFT ({pine.custom_block_count} extra custom blocks)"
                )
            ),
            "reduction_delta": (
                "unverified"
                if audit_unverified or pine.custom_block_count is None
                else (
                    "-22 (-100.0%)"
                    if (pine.custom_block_count == 0 and pine.passes_v2_contract)
                    else "audit_drift"
                )
            ),
            "status": (
                "W36A_PRUNED"
                if (
                    pine.custom_block_count == 0
                    and pine.passes_v2_contract
                    and not audit_unverified
                )
                else "AUDIT_DRIFT"
            ),
        },
        {
            "surface": "request.security* Calls",
            "legacy_main": "36 calls",
            "direct_upstream_target": req_target,
            "reduction_delta": "unverified" if audit_unverified else req_delta_txt,
            "status": (
                "MERGED_462"
                if (
                    pine.passes_v2_contract
                    and 1 <= pine.request_calls <= _V2_COMPANION_MAX_REQUEST_CALLS
                )
                else "AUDIT_DRIFT"
            ),
        },
        {
            "surface": "alertcondition / alert()",
            "legacy_main": "48 ac / 17 alert()",
            "direct_upstream_target": (
                "UNVERIFIED (audit failed)"
                if audit_unverified
                else (
                    f"{pine.alertcondition_count} display ac / {raw_alert_target}"
                    if pine.passes_v2_contract
                    else (
                        f"{pine.alertcondition_count} ac (UNVERIFIED / AUDIT_DRIFT) / "
                        f"{raw_alert_target}"
                    )
                )
            ),
            "reduction_delta": (
                "unverified" if audit_unverified else f"{ac_pct_txt} / {raw_alert_pct_txt}"
            ),
            "status": (
                "MERGED_462"
                if (
                    pine.passes_v2_contract
                    and pine.alertcondition_count == 3
                    and pine.raw_alert_calls == 0
                )
                else "AUDIT_DRIFT"
            ),
        },
        {
            "surface": "CDP :9223 Browser Hooks",
            "legacy_main": "Banned",
            "direct_upstream_target": (
                "UNVERIFIED (audit failed)"
                if audit_unverified or pine.cdp_token_count is None
                else (
                    "0 static CDP tokens in Pine (runtime not probed)"
                    if (pine.cdp_token_count == 0 and pine.passes_v2_contract)
                    else f"AUDIT_DRIFT ({pine.cdp_token_count} CDP token(s) in Pine)"
                )
            ),
            "reduction_delta": (
                "unverified"
                if audit_unverified or pine.cdp_token_count is None
                else (
                    "0 static CDP tokens"
                    if (pine.cdp_token_count == 0 and pine.passes_v2_contract)
                    else f"audit_drift ({pine.cdp_token_count} cdp)"
                )
            ),
            "status": (
                "STATIC_CONTRACT_OK"
                if (pine.cdp_token_count == 0 and pine.passes_v2_contract and not audit_unverified)
                else "AUDIT_DRIFT"
            ),
        },
        {
            "surface": "Live TV Layout 3 (#462)",
            "legacy_main": "ALPACA_LIVE1 + 3 leg",
            "direct_upstream_target": (
                "UNVERIFIED (audit failed)"
                if audit_unverified
                else (
                    f"2-Pane (>={pine.min_price_pane_height_pct}% Candles, "
                    f"<={pine.max_lower_subpanes} VolDelta) + Paper ($100k)"
                )
            ),
            "reduction_delta": (
                "i_show_card=unverified | clean_status=unverified"
                if audit_unverified
                else (
                    f"i_show_card={str(not pine.show_card_default_false).lower()} | "
                    f"clean_status={pine.clean_status_line}"
                )
            ),
            "status": "STATIC_CONTRACT_OK" if layout_ok else "AUDIT_DRIFT",
        },
        {
            "surface": "Rule-612 Risk Kernel",
            "legacy_main": "Dup in 3/4 Pine",
            "direct_upstream_target": (
                "UNVERIFIED (Pine audit failed)"
                if (audit_unverified or not pine.passes_v2_contract)
                else "risk.py (ad8071dc...)"
            ),
            "reduction_delta": (
                "unverified"
                if (audit_unverified or not pine.passes_v2_contract)
                else "0 Pine risk math"
            ),
            "status": (
                "KERNEL_SHA256_OK"
                if (pine.passes_v2_contract and not audit_unverified)
                else "AUDIT_DRIFT"
            ),
        },
    ]


class MidpointShadowStatus(BaseModel):
    """Read-only Track 1/2 execution asymmetry & W39D midpoint shadow telemetry summary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.w39-midpoint-passive-shadow.v1"] = MIDPOINT_SHADOW_SCHEMA_VERSION
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    track1_execution_policy: Literal["TRACK1_PASSIVE_ENTRY_FORBIDDEN"] = TRACK1_EXECUTION_POLICY
    track2_policy_id: Literal["E2_MID_15S_B0"] = TRACK2_SHADOW_POLICY_ID
    promotion_verdict: Literal["HOLD_PAPER_DEFAULTS_FROZEN"] = MIDPOINT_SHADOW_VERDICT
    # Verified Wave 38A pre-wall untouched 2026 OOS reference baseline (never live order auth)
    oos_paired_lift_bps: float = 13.54
    oos_paired_lift_ci95_low_bps: float = 1.83
    oos_paired_lift_ci95_high_bps: float = 23.61
    oos_fill_rate_pct: float = 67.2
    oos_effective_rt_cost_bps: float = 18.84
    oos_aggressive_rt_cost_bps: float = 33.30
    # Live opt-in shadow telemetry feed (fail-closed UNAVAILABLE when absent)
    live_feed_status: Literal["CONNECTED_READ_ONLY", "UNAVAILABLE"]
    live_feed_source: str | None
    live_events_total: int | None
    live_track1_blocked_n: int | None
    live_track2_evaluated_n: int | None
    live_strict_fill_rate_pct: float | None
    live_at_or_through_fill_rate_pct: float | None
    live_queue_illusion_pct: float | None
    live_mean_rt_cost_bps: float | None
    live_opt_in_disabled_n: int | None = None


def _read_midpoint_shadow_duckdb(db_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Read-only locked-down DuckDB summary of ``w39_midpoint_passive_shadow_telemetry``."""
    try:
        with _open_duckdb_staged_readonly(db_path) as conn:
            tables = {str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()}
            if "w39_midpoint_passive_shadow_telemetry" not in tables:
                return None, "missing_table:w39_midpoint_passive_shadow_telemetry"
            row = conn.execute(
                "SELECT "
                "count(*), "
                "coalesce(sum(CASE WHEN status = 'TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED' "
                "THEN 1 ELSE 0 END), 0), "
                "coalesce(sum(CASE WHEN status = 'TRACK2_SHADOW_EVALUATED' "
                "THEN 1 ELSE 0 END), 0), "
                "coalesce(sum(CASE WHEN status = 'SHADOW_OPT_IN_DISABLED' "
                "THEN 1 ELSE 0 END), 0), "
                "coalesce(sum(CASE WHEN status = 'TRACK2_SHADOW_EVALUATED' "
                "AND strict_through_filled THEN 1 ELSE 0 END), 0), "
                "coalesce(sum(CASE WHEN status = 'TRACK2_SHADOW_EVALUATED' "
                "AND at_or_through_filled THEN 1 ELSE 0 END), 0), "
                "avg(CASE WHEN status = 'TRACK2_SHADOW_EVALUATED' "
                "AND strict_through_filled THEN effective_rt_cost_bps END), "
                "coalesce(sum(CASE WHEN status = 'TRACK2_SHADOW_EVALUATED' "
                "AND strict_through_filled AND NOT at_or_through_filled THEN 1 ELSE 0 END), 0), "
                "coalesce(sum(CASE WHEN status IS NULL OR status NOT IN ("
                "'TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED', "
                "'TRACK2_SHADOW_EVALUATED', "
                "'SHADOW_OPT_IN_DISABLED') THEN 1 ELSE 0 END), 0), "
                "coalesce(sum(CASE WHEN status = 'TRACK2_SHADOW_EVALUATED' "
                "AND (strict_through_filled IS NULL "
                "OR at_or_through_filled IS NULL) THEN 1 ELSE 0 END), 0) "
                "FROM w39_midpoint_passive_shadow_telemetry"
            ).fetchone()
            if row is None:
                return None, None
            total = int(row[0] or 0)
            t1_blk = int(row[1] or 0)
            t2_eval = int(row[2] or 0)
            opt_dis = int(row[3] or 0)
            strict_n = int(row[4] or 0)
            aot_n = int(row[5] or 0)
            rt_cost = _safe_float(row[6])
            contradictory_rows = int(row[7] or 0)
            unknown_status_rows = int(row[8] or 0)
            unknown_fill_rows = int(row[9] or 0)
            if contradictory_rows > 0 or unknown_status_rows > 0 or unknown_fill_rows > 0:
                return None, f"corrupt_rows:{db_path.name}"
            strict_rate = round((strict_n / t2_eval) * 100.0, 2) if t2_eval > 0 else None
            aot_rate = round((aot_n / t2_eval) * 100.0, 2) if t2_eval > 0 else None
            illusion = (
                round(aot_rate - strict_rate, 2)
                if strict_rate is not None and aot_rate is not None
                else None
            )
            return (
                {
                    "source": db_path.name,
                    "total_events": total,
                    "track1_blocked_n": t1_blk,
                    "track2_evaluated_n": t2_eval,
                    "opt_in_disabled_n": opt_dis,
                    "strict_through_filled_n": strict_n,
                    "at_or_through_filled_n": aot_n,
                    "strict_fill_rate_pct": strict_rate,
                    "at_or_through_fill_rate_pct": aot_rate,
                    "queue_illusion_pct": illusion,
                    "mean_rt_cost_bps": (
                        round(rt_cost, 2) if (rt_cost is not None and strict_n > 0) else None
                    ),
                },
                None,
            )
    except FileNotFoundError:
        return None, None
    except Exception as exc:  # noqa: BLE001
        return None, f"corrupt:{db_path.name}:{type(exc).__name__}"


def _extract_strict_pct_metric(
    doc: Mapping[str, Any], pct_key: str, frac_keys: str | Sequence[str]
) -> tuple[bool, float | None, float | None]:
    """Validate pct and all fractional aliases if present, rejecting bool/NaN/conflicts."""
    f_keys = (frac_keys,) if isinstance(frac_keys, str) else tuple(frac_keys)
    vals: list[float] = []
    if pct_key in doc and doc[pct_key] is not None:
        raw_p = doc[pct_key]
        if isinstance(raw_p, bool) or not isinstance(raw_p, (int, float)):
            return False, None, None
        pv = float(raw_p)
        if not math.isfinite(pv) or not (0.0 <= pv <= 100.0):
            return False, None, None
        vals.append(pv)
    for fk in f_keys:
        if fk in doc and doc[fk] is not None:
            raw_f = doc[fk]
            if isinstance(raw_f, bool) or not isinstance(raw_f, (int, float)):
                return False, None, None
            fn = float(raw_f)
            if not math.isfinite(fn):
                return False, None, None
            fp = fn * 100.0
            if not math.isfinite(fp) or not (0.0 <= fp <= 100.0):
                return False, None, None
            vals.append(fp)
    if len(vals) >= 2 and (max(vals) - min(vals)) > 0.1:
        return False, None, None
    if not vals:
        return True, None, None
    chosen = vals[0]
    return True, chosen, round(chosen, 2)


def _nearest_integer_rate_matches(rate_pct: float, total_n: int) -> bool:
    """Verify ``rate_pct`` reconciles to an integer fill count in O(1) time."""
    if total_n <= 0:
        return rate_pct == 0.0
    k_est = round((rate_pct / 100.0) * total_n)
    for k in (k_est - 1, k_est, k_est + 1):
        if 0 <= k <= total_n and abs(round(k / total_n, 4) * 100.0 - rate_pct) <= 0.0500001:
            return True
    return False


def _validate_midpoint_metrics_mapping(
    summary: Mapping[str, Any],
) -> tuple[bool, int, int, int, int, float | None, float | None, float | None, float | None]:
    """Enforce fail-closed counts, filled denominators, disabled counts, & alias reconciliation."""
    raw_total = summary.get("total_events")
    raw_t1 = summary.get("track1_blocked_n")
    raw_t2 = summary.get("track2_evaluated_n")
    raw_opt_dis = summary.get("opt_in_disabled_n", 0)
    if (
        type(raw_total) is not int
        or type(raw_t1) is not int
        or type(raw_t2) is not int
        or type(raw_opt_dis) is not int
        or raw_total < 0
        or raw_t1 < 0
        or raw_t2 < 0
        or raw_opt_dis < 0
        or raw_total > _MAX_ABS_INT
        or raw_t1 + raw_t2 + raw_opt_dis != raw_total
    ):
        return False, 0, 0, 0, 0, None, None, None, None

    strict_n: int | None = None
    if "strict_through_filled_n" in summary and summary["strict_through_filled_n"] is not None:
        sn = summary["strict_through_filled_n"]
        if type(sn) is not int or sn < 0 or sn > raw_t2:
            return False, 0, 0, 0, 0, None, None, None, None
        strict_n = sn
    aot_n: int | None = None
    if "at_or_through_filled_n" in summary and summary["at_or_through_filled_n"] is not None:
        an = summary["at_or_through_filled_n"]
        if type(an) is not int or an < 0 or an > raw_t2:
            return False, 0, 0, 0, 0, None, None, None, None
        aot_n = an
    if strict_n is not None and aot_n is not None and strict_n > aot_n:
        return False, 0, 0, 0, 0, None, None, None, None

    ok_s, s_raw, strict_pct = _extract_strict_pct_metric(
        summary, "strict_fill_rate_pct", ("strict_through_fill_rate", "strict_fill_rate_frac")
    )
    ok_a, a_raw, aot_pct = _extract_strict_pct_metric(
        summary,
        "at_or_through_fill_rate_pct",
        ("at_or_through_fill_rate", "at_or_through_fill_rate_frac"),
    )
    ok_i, i_raw, illusion_pct = _extract_strict_pct_metric(
        summary,
        "queue_illusion_pct",
        ("queue_priority_fill_rate_illusion", "queue_illusion_frac"),
    )
    if not (ok_s and ok_a and ok_i):
        return False, 0, 0, 0, 0, None, None, None, None
    if s_raw is not None and a_raw is not None and s_raw > a_raw:
        return False, 0, 0, 0, 0, None, None, None, None
    if raw_t2 == 0 and (
        (s_raw is not None and s_raw > 0.0)
        or (a_raw is not None and a_raw > 0.0)
        or (i_raw is not None and i_raw > 0.0)
    ):
        return False, 0, 0, 0, 0, None, None, None, None
    if raw_t2 > 0:
        if s_raw is None or a_raw is None:
            return False, 0, 0, 0, 0, None, None, None, None
        if strict_n is not None:
            if abs((strict_n / raw_t2) * 100.0 - s_raw) > 0.1:
                return False, 0, 0, 0, 0, None, None, None, None
        elif not _nearest_integer_rate_matches(s_raw, raw_t2):
            return False, 0, 0, 0, 0, None, None, None, None
        if aot_n is not None:
            if abs((aot_n / raw_t2) * 100.0 - a_raw) > 0.1:
                return False, 0, 0, 0, 0, None, None, None, None
        elif not _nearest_integer_rate_matches(a_raw, raw_t2):
            return False, 0, 0, 0, 0, None, None, None, None
    if s_raw is not None and a_raw is not None:
        expected_ill = a_raw - s_raw
        if i_raw is not None and abs(i_raw - expected_ill) > 0.1:
            return False, 0, 0, 0, 0, None, None, None, None
        if illusion_pct is None:
            illusion_pct = round(expected_ill, 2)
    elif i_raw is not None:
        return False, 0, 0, 0, 0, None, None, None, None

    cost_vals: list[float] = []
    for rt_k in ("mean_effective_rt_cost_bps", "mean_rt_cost_bps", "effective_rt_cost_bps"):
        if rt_k in summary and summary[rt_k] is not None:
            rv = summary[rt_k]
            if (
                isinstance(rv, bool)
                or not isinstance(rv, (int, float))
                or not math.isfinite(float(rv))
            ):
                return False, 0, 0, 0, 0, None, None, None, None
            cost_vals.append(float(rv))
    if len(cost_vals) > 1 and max(cost_vals) - min(cost_vals) > 0.05:
        return False, 0, 0, 0, 0, None, None, None, None
    rt_cost = round(cost_vals[0], 2) if cost_vals else None
    zero_strict_fills = (raw_t2 == 0) or (strict_n == 0) or (s_raw is not None and s_raw == 0.0)
    if zero_strict_fills and (
        len(cost_vals) > 0
        or summary.get("strict_filled_e0_mean_net_bps") is not None
        or any(summary.get(ck) is not None for ck in ("strict_fill_cost", "strict_fill_cost_bps"))
    ):
        return False, 0, 0, 0, 0, None, None, None, None
    return True, raw_total, raw_t1, raw_t2, raw_opt_dis, strict_pct, aot_pct, illusion_pct, rt_cost


def _parse_midpoint_shadow_json(
    doc: Mapping[str, Any],
    source_name: str,
) -> dict[str, Any] | None:
    if doc.get("schema_version") != _MIDPOINT_SHADOW_SCHEMA_VERSION:
        return None
    summary = doc.get("summary") if isinstance(doc.get("summary"), Mapping) else doc
    if not isinstance(summary, Mapping):
        return None
    ok, raw_total, raw_t1, raw_t2, raw_opt_dis, strict_pct, aot_pct, illusion_pct, rt_cost = (
        _validate_midpoint_metrics_mapping(summary)
    )
    if not ok:
        return None
    return {
        "source": source_name,
        "total_events": raw_total,
        "track1_blocked_n": raw_t1,
        "track2_evaluated_n": raw_t2,
        "opt_in_disabled_n": raw_opt_dis,
        "strict_fill_rate_pct": strict_pct,
        "at_or_through_fill_rate_pct": aot_pct,
        "queue_illusion_pct": illusion_pct,
        "mean_rt_cost_bps": rt_cost,
    }


def build_midpoint_shadow_status(
    live_shadow_stats: Mapping[str, Any] | None = None,
) -> MidpointShadowStatus:
    """Build fail-closed ``MidpointShadowStatus`` separating OOS baseline from live feed."""
    if isinstance(live_shadow_stats, Mapping):
        ok, raw_total, raw_t1, raw_t2, raw_opt_dis, strict_pct, aot_pct, illusion_pct, rt_cost = (
            _validate_midpoint_metrics_mapping(live_shadow_stats)
        )
        if ok:
            return MidpointShadowStatus(
                live_feed_status="CONNECTED_READ_ONLY",
                live_feed_source=sanitize_display_text(live_shadow_stats.get("source") or "shadow"),
                live_events_total=raw_total,
                live_track1_blocked_n=raw_t1,
                live_track2_evaluated_n=raw_t2,
                live_opt_in_disabled_n=raw_opt_dis,
                live_strict_fill_rate_pct=strict_pct,
                live_at_or_through_fill_rate_pct=aot_pct,
                live_queue_illusion_pct=illusion_pct,
                live_mean_rt_cost_bps=rt_cost,
            )
    return MidpointShadowStatus(
        live_feed_status="UNAVAILABLE",
        live_feed_source=None,
        live_events_total=None,
        live_track1_blocked_n=None,
        live_track2_evaluated_n=None,
        live_strict_fill_rate_pct=None,
        live_at_or_through_fill_rate_pct=None,
        live_queue_illusion_pct=None,
        live_mean_rt_cost_bps=None,
    )


def build_midpoint_shadow_and_upstream_dfs(
    shadow_status: MidpointShadowStatus,
    *,
    pine_companion: PineCompanionCockpitSummary | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build Tab 5 Polars tables: Track 1/2 midpoint shadow asymmetry & #462 retirement board."""
    live_connected = shadow_status.live_feed_status == "CONNECTED_READ_ONLY"
    live_t1 = (
        f"{shadow_status.live_track1_blocked_n} blocked"
        if live_connected and shadow_status.live_track1_blocked_n is not None
        else "UNAVAILABLE"
    )
    if live_connected and shadow_status.live_track2_evaluated_n is not None:
        fill_txt = (
            f"{shadow_status.live_strict_fill_rate_pct:.1f}%"
            if shadow_status.live_strict_fill_rate_pct is not None
            else "N/A"
        )
        rt_txt = (
            f"{shadow_status.live_mean_rt_cost_bps:.2f}bp"
            if shadow_status.live_mean_rt_cost_bps is not None
            else "N/A"
        )
        live_t2 = f"n={shadow_status.live_track2_evaluated_n} | {fill_txt} | {rt_txt}"
    else:
        live_t2 = "UNAVAILABLE"

    verdict_badge = (
        "HOLD_FROZEN"
        if shadow_status.promotion_verdict == "HOLD_PAPER_DEFAULTS_FROZEN"
        else shadow_status.promotion_verdict
    )
    shadow_rows = [
        {
            "track": "T1 Mid/Large",
            "policy": shadow_status.track1_execution_policy,
            "oos_reference": "Aggressive-only (RIVN +648bp)",
            "live_shadow_feed": live_t1,
            "verdict": verdict_badge,
        },
        {
            "track": "T2 Small-Cap",
            "policy": shadow_status.track2_policy_id,
            "oos_reference": (
                f"+{shadow_status.oos_paired_lift_bps:.2f}bp "
                f"[+{shadow_status.oos_paired_lift_ci95_low_bps:.2f}, "
                f"+{shadow_status.oos_paired_lift_ci95_high_bps:.2f}] | "
                f"{shadow_status.oos_fill_rate_pct:.1f}% | "
                f"{shadow_status.oos_effective_rt_cost_bps:.2f}bp RT"
            ),
            "live_shadow_feed": live_t2,
            "verdict": verdict_badge,
        },
    ]
    pine = pine_companion if pine_companion is not None else _unverified_pine_summary()
    return pl.DataFrame(shadow_rows), pl.DataFrame(_build_upstream_retirement_scoreboard_rows(pine))


class SafetyTelemetry(BaseModel):
    """Immutable read-only safety lock summary displayed on every cockpit view."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.tv-post-alert-sota-cockpit.v1"] = SCHEMA_VERSION
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS
    risk_kernel_sha256: str
    risk_kernel_immutable_verified: Literal[True] = True
    protection_verified: bool
    unprotected_shares_count: int | None
    all_shares_protected: bool
    tv_audit_db_present: bool
    staged_presets_total: int | None
    staged_semi_auto_confirmed_true: int | None
    staged_semi_auto_confirmed_null: int | None = None
    data_root_status: str
    degraded_notices: tuple[str, ...]
    loaded_at_utc: str
    perf_generated_at_utc: str | None = None
    protection_expires_at_utc: str | None = None
    protection_freshness_ttl_secs: int = 900


class CockpitSnapshot(BaseModel):
    """Complete verified, read-only data bundle for the 4-view SOTA Marimo cockpit."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    safety: SafetyTelemetry
    ranker_df: pl.DataFrame
    track_progress: tuple[TrackPromotionProgress, ...]
    post_alert_records_df: pl.DataFrame
    optuna_cpcv_df: pl.DataFrame
    lossless_tier_df: pl.DataFrame
    tv_upstream_catalog_df: pl.DataFrame
    ta14_upgrade_diff_df: pl.DataFrame
    midpoint_shadow: MidpointShadowStatus
    midpoint_shadow_df: pl.DataFrame
    upstream_retirement_scoreboard_df: pl.DataFrame
    pine_companion: PineCompanionCockpitSummary = Field(default_factory=PineCompanionCockpitSummary)


_UNREACHABLE_LANE_STATUSES: frozenset[str] = frozenset(
    {"UNREACHABLE", "OFFLINE", "ERROR", "DOWN", "FAILED", "UNAVAILABLE", "DEGRADED", "UNKNOWN"}
)


def _discover_first_existing(candidates: Sequence[Path]) -> Path | None:
    for path in candidates:
        try:
            _assert_no_symlink_ancestors(path)
        except ValueError:
            return path
        if path.is_file():
            return path
    return None


def _validate_perf_manifest_integrity(
    perf_doc: Mapping[str, Any] | None,
    *,
    perf_path: Path | None,
    perf_raw_bytes: bytes | None,
    now_utc: datetime,
) -> tuple[bool, str | None]:
    """Validate performance manifest schema, freshness, payload_sha256, & O_NOFOLLOW witness."""
    if not isinstance(perf_doc, Mapping):
        return False, "missing_perf_doc"
    schema_v = perf_doc.get("schema_version")
    if not isinstance(schema_v, str) or schema_v not in _ALLOWED_PERF_SCHEMAS:
        return False, "invalid_perf_schema"
    gen_raw = perf_doc.get("generated_at_utc")
    if not isinstance(gen_raw, str) or not gen_raw.strip():
        return False, "missing_perf_generated_at_utc"
    gen_parsed = _parse_aware_utc_ns(gen_raw)
    if gen_parsed is None:
        return False, "invalid_perf_generated_at_utc"
    _, gen_ns = gen_parsed
    now_ns = _dt_to_ns(now_utc)
    if gen_ns > now_ns + 60_000_000_000:
        return False, "future_perf_generated_at_utc"
    if now_ns - gen_ns > 900_000_000_000:
        return False, "stale_perf_generated_at_utc"
    declared_sha = perf_doc.get(_PERF_DIGEST_FIELD)
    if not isinstance(declared_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", declared_sha):
        return False, "missing_or_malformed_payload_sha256"
    try:
        computed_sha = _compute_perf_payload_sha256(perf_doc)
    except (TypeError, ValueError, OverflowError):
        return False, "non_canonical_perf_payload"
    if not hmac.compare_digest(declared_sha, computed_sha):
        return False, "payload_sha256_mismatch"
    if perf_path is not None:
        witness_path = perf_path.with_name(f"{perf_path.name}.sha256")
        try:
            w_bytes = _read_regular_bytes_strict(witness_path)
        except FileNotFoundError:
            return False, "missing_perf_witness"
        except (OSError, ValueError):
            return False, "symlink_or_unreadable_perf_witness"
        if perf_raw_bytes is None:
            return False, "unreadable_perf_witness"
        try:
            w_text = w_bytes.decode("utf-8").strip()
        except UnicodeDecodeError:
            return False, "corrupt_perf_witness"
        m_w = _SHA256_WITNESS_RE.fullmatch(w_text)
        if not m_w or m_w.group(2) != perf_path.name:
            return False, "malformed_perf_witness"
        file_sha = hashlib.sha256(perf_raw_bytes).hexdigest()
        if not hmac.compare_digest(m_w.group(1), file_sha):
            return False, "perf_witness_sha256_mismatch"
    return True, None


def _entry_hold_flags_dirty(eh: Any) -> tuple[bool, bool]:
    """Return ``(is_valid_shape, is_dirty_hold)`` with strict boolean flags."""
    if eh is None:
        return True, False
    if not isinstance(eh, Mapping):
        return False, True
    if "held" in eh and type(eh.get("held")) is not bool:
        return False, True
    if "has_unprotected" in eh and type(eh.get("has_unprotected")) is not bool:
        return False, True
    dirty = (
        eh.get("held") is True
        or eh.get("has_unprotected") is True
        or bool(eh.get("positions"))
        or bool(eh.get("unprotected_reason"))
        or bool(eh.get("unprotected_reasons"))
    )
    return True, dirty


def _assess_perf_protection(
    perf_doc: Mapping[str, Any] | None,
    *,
    coverage_doc: Mapping[str, Any] | None = None,
    now_utc: datetime | None = None,
) -> tuple[bool, int | None, int | None, str | None]:
    """Evaluate paper-plane compatibility, complete lane coverage, & summed adverse counts.

    Returns ``(semantic_compatible, clean_verified_zero_or_pos, adverse_count, reason_code)``.
    """

    def _prot_flag_consistent(
        m: Mapping[str, Any] | None, count_val: int | None, *, require_flag: bool = False
    ) -> bool:
        if m is None:
            return not require_flag
        if "all_shares_protected" not in m:
            return not require_flag
        flag = m.get("all_shares_protected")
        if type(flag) is not bool:
            return False
        if flag is True:
            return count_val is None or count_val == 0
        return count_val is not None and count_val > 0

    def _parse_exact_nonneg_int_fields(
        m_obj: Mapping[str, Any], keys: tuple[str, ...]
    ) -> tuple[bool, int | None]:
        vals: list[int] = []
        for k in keys:
            if k in m_obj and m_obj[k] is not None:
                raw_v = m_obj[k]
                if type(raw_v) is int:
                    if raw_v < 0:
                        return False, None
                    vals.append(raw_v)
                else:
                    dec_v = _safe_decimal(raw_v)
                    if dec_v is None or dec_v < _ZERO or dec_v != dec_v.to_integral_value():
                        return False, None
                    vals.append(int(dec_v))
        if not vals:
            return True, None
        if len(set(vals)) != 1:
            return False, None
        return True, vals[0]

    def _share_protection_table_check(
        doc_map: Mapping[str, Any] | None,
    ) -> tuple[bool, int | None, str | None, dict[str, int], int]:
        if doc_map is None or "share_protection_table" not in doc_map:
            return True, None, None, {}, 0
        raw_tbl = doc_map.get("share_protection_table")
        if not isinstance(raw_tbl, list):
            return False, None, "invalid_share_protection_table", {}, 0
        tbl_unprot = 0
        by_acct: dict[str, int] = {}
        unattributed_tbl = 0
        first_err: str | None = None
        for row_t in raw_tbl:
            if not isinstance(row_t, Mapping):
                first_err = first_err or "invalid_share_protection_row"
                continue
            ru = row_t.get("unprotected_shares_count")
            row_adv = 0
            if type(ru) is not int or ru < 0:
                first_err = first_err or "invalid_share_protection_row_count"
            else:
                row_adv = ru
            if "all_shares_protected" in row_t and row_t.get("all_shares_protected") is not True:
                first_err = first_err or "share_protection_row_unprotected"
            r_eh_ok, r_eh_dirty = _entry_hold_flags_dirty(row_t.get("entry_hold"))
            if not r_eh_ok or r_eh_dirty:
                first_err = first_err or "share_protection_row_entry_hold"
            rf_raw = row_t.get("fractional_unprotected_qty")
            if rf_raw is not None:
                rf_dec = _safe_decimal(rf_raw)
                if rf_dec is None or rf_dec > _ZERO:
                    first_err = first_err or "share_protection_row_fractional_unprotected"
            for nk in (
                "synthetically_supervised_shares",
                "synthetic_shares",
                "process_only_armed_shares",
                "enforceable_managed_covered_shares",
            ):
                if nk in row_t and row_t[nk] is not None:
                    nv = row_t[nk]
                    if type(nv) is not int or nv > 0 or nv < 0:
                        first_err = first_err or "share_protection_row_non_native"
            r_mode = str(row_t.get("mode") or "").strip().upper()
            if r_mode.startswith("UNPROTECTED") or r_mode in {
                "SYNTHETIC_TICK_SUPERVISED",
                "NATIVE_PARTIAL",
            }:
                first_err = first_err or "share_protection_row_non_native"
            pos_ok_t, r_pos_int = _parse_exact_nonneg_int_fields(
                row_t, ("whole_shares", "position_shares", "shares", "qty", "position_qty")
            )
            if not pos_ok_t:
                first_err = first_err or "invalid_share_protection_row"
            nat_ok_t, r_nat = _parse_exact_nonneg_int_fields(
                row_t,
                (
                    "natively_protected_shares",
                    "native_protected_shares",
                    "native_shares",
                    "native_stop_qty",
                ),
            )
            if not nat_ok_t:
                first_err = first_err or "invalid_share_protection_row"
            elif r_pos_int is not None and r_pos_int > 0:
                if r_nat is None or r_nat != r_pos_int:
                    first_err = first_err or "share_protection_row_non_native"
                    if r_nat is not None and r_nat < r_pos_int:
                        row_adv = max(row_adv, r_pos_int - r_nat)
            elif r_nat is not None and r_pos_int == 0 and r_nat > 0:
                first_err = first_err or "invalid_share_protection_row"
            tbl_unprot += row_adv
            acct_raw = next(
                (
                    row_t[ak]
                    for ak in ("account", "account_id", "lane", "lane_id")
                    if ak in row_t and isinstance(row_t[ak], str) and row_t[ak].strip()
                ),
                None,
            )
            if acct_raw is not None:
                ak_u = acct_raw.strip().upper()
                by_acct[ak_u] = by_acct.get(ak_u, 0) + row_adv
            else:
                unattributed_tbl += row_adv
        if tbl_unprot > 0:
            return (
                False,
                tbl_unprot,
                first_err or "share_protection_row_unprotected",
                by_acct,
                unattributed_tbl,
            )
        if first_err is not None:
            return False, None, first_err, by_acct, unattributed_tbl
        return True, None, None, by_acct, unattributed_tbl

    if not isinstance(perf_doc, Mapping):
        cov_adv_only: int | None = None
        if isinstance(coverage_doc, Mapping):
            cands_m: list[int] = []
            cu = coverage_doc.get("unprotected_shares_count")
            if type(cu) is int and cu > 0:
                cands_m.append(cu)
            _, c_tu, _, _, _ = _share_protection_table_check(coverage_doc)
            if c_tu is not None and c_tu > 0:
                cands_m.append(c_tu)
            if cands_m:
                cov_adv_only = max(cands_m)
        return False, None, cov_adv_only, "missing_perf_doc"

    top_compat = (
        perf_doc.get("schema_version") == "tier0.paper-farm-live-performance.v1"
        and perf_doc.get("paper_only") is True
        and perf_doc.get("live_execution_enabled") is False
        and "per_lane" in perf_doc
    )

    root_val: int | None = None
    root_bad = False
    if "unprotected_shares_count" in perf_doc and perf_doc["unprotected_shares_count"] is not None:
        rv = perf_doc["unprotected_shares_count"]
        if type(rv) is int and rv >= 0:
            root_val = rv
        else:
            root_bad = True
    root_prot_ok = _prot_flag_consistent(perf_doc, root_val)

    from tier0_sota.live.paper_farm import ALPACA_LANE_PROFILES, IBKR_PAPER_ACCOUNT

    expected_paper_lanes = frozenset((*ALPACA_LANE_PROFILES.keys(), IBKR_PAPER_ACCOUNT))

    llp_raw = perf_doc.get("live_lane_performance")
    llp_bad = llp_raw is not None and not isinstance(llp_raw, Mapping)
    llp_map = llp_raw if isinstance(llp_raw, Mapping) else None

    sum_raw = perf_doc.get("summary")
    sum_bad = sum_raw is not None and not isinstance(sum_raw, Mapping)
    sum_map = sum_raw if isinstance(sum_raw, Mapping) else None

    llp_is_live_lane = llp_map is not None and (
        llp_map.get("account") == "ALPACA_LIVE1"
        or llp_map.get("schema_version") == "tier0.live-lane-performance-manifest.v1"
        or llp_map.get("paper_only") is False
    )
    llp_compat = llp_map is None or (
        llp_map.get("schema_version") == "tier0.live-lane-performance-manifest.v1"
        and llp_map.get("paper_only") is False
        and llp_map.get("live_execution_enabled") is False
        and "per_lane" not in llp_map
        and ("account" not in llp_map or llp_map.get("account") == "ALPACA_LIVE1")
        and (
            "all_shares_protected" not in llp_map
            or type(llp_map.get("all_shares_protected")) is bool
        )
    )

    llp_val: int | None = None
    if llp_map is not None and "unprotected_shares_count" in llp_map:
        raw_l = llp_map.get("unprotected_shares_count")
        if type(raw_l) is int and raw_l >= 0:
            llp_val = raw_l
        elif raw_l is not None:
            llp_bad = True
    llp_prot_ok = _prot_flag_consistent(llp_map, llp_val)

    sum_val: int | None = None
    if sum_map is not None and "unprotected_shares_count" in sum_map:
        raw_s = sum_map.get("unprotected_shares_count")
        if type(raw_s) is int and raw_s >= 0:
            sum_val = raw_s
        else:
            sum_bad = True
    sum_prot_ok = _prot_flag_consistent(sum_map, sum_val)

    cov_val: int | None = None
    cov_bad = False
    cov_prot_ok = True
    cov_hold_dirty = False
    cov_frac_bad = False
    cov_native_ok = True
    cov_tbl_unprot: int | None = None
    cov_tbl_by_acct: dict[str, int] = {}
    cov_tbl_unattr = 0
    if isinstance(coverage_doc, Mapping):
        if coverage_doc.get("_invalid_coverage_envelope") is True:
            cov_bad = True
        perf_pub_has = "publication_generation_id" in perf_doc
        cov_pub_has = "publication_generation_id" in coverage_doc
        perf_pub_raw = perf_doc.get("publication_generation_id")
        cov_pub_raw = coverage_doc.get("publication_generation_id")
        if (
            (perf_pub_has and (not isinstance(perf_pub_raw, str) or not perf_pub_raw.strip()))
            or (cov_pub_has and (not isinstance(cov_pub_raw, str) or not cov_pub_raw.strip()))
            or (perf_pub_has != cov_pub_has)
            or (
                isinstance(perf_pub_raw, str)
                and isinstance(cov_pub_raw, str)
                and perf_pub_raw.strip() != cov_pub_raw.strip()
            )
        ):
            cov_bad = True
        perf_ts_p = _parse_aware_utc_ns(perf_doc.get("generated_at_utc"))
        cov_ts_p = _parse_aware_utc_ns(coverage_doc.get("generated_at_utc"))
        if (
            perf_ts_p is not None
            and cov_ts_p is not None
            and abs(perf_ts_p[1] - cov_ts_p[1]) > 15_000_000_000
        ):
            cov_bad = True
        rate_b = coverage_doc.get("rate_budget")
        frac_raw = coverage_doc.get("fractional_unprotected_qty")
        frac_dec = None
        if (
            isinstance(frac_raw, str)
            and "_" not in frac_raw
            and frac_raw == frac_raw.strip()
            and frac_raw
        ):
            try:
                cand_fd = Decimal(frac_raw)
                if cand_fd.is_finite() and cand_fd >= _ZERO:
                    frac_dec = cand_fd
            except (InvalidOperation, ValueError):
                frac_dec = None
        if (
            coverage_doc.get("schema_version") != "tier0.lossless-coverage.v1"
            or coverage_doc.get("environment") != "PAPER"
            or coverage_doc.get("paper_only") is not True
            or (
                "live_execution_enabled" in coverage_doc
                and coverage_doc.get("live_execution_enabled") is not False
            )
            or coverage_doc.get("complete") is not True
            or coverage_doc.get("accounts_not_read") != []
            or coverage_doc.get("orders_unreadable_accounts") != []
            or not isinstance(rate_b, Mapping)
            or set(rate_b.keys()) != set(ALPACA_LANE_PROFILES.keys())
            or not isinstance(coverage_doc.get("entry_hold_positions"), list)
            or frac_dec is None
        ):
            cov_bad = True
        if (
            isinstance(coverage_doc.get("entry_hold_positions"), list)
            and len(coverage_doc["entry_hold_positions"]) > 0
        ):
            cov_hold_dirty = True
        cov_eh_ok, cov_eh_dirty = _entry_hold_flags_dirty(coverage_doc.get("entry_hold"))
        if not cov_eh_ok or cov_eh_dirty:
            cov_hold_dirty = True
        if frac_dec is not None and frac_dec > _ZERO:
            cov_frac_bad = True
        raw_c = coverage_doc.get("unprotected_shares_count")
        if type(raw_c) is int and raw_c >= 0:
            cov_val = raw_c
        else:
            cov_bad = True
        cov_prot_ok = _prot_flag_consistent(coverage_doc, cov_val, require_flag=True)
        cov_tbl_ok, cov_tbl_unprot, _, cov_tbl_by_acct, cov_tbl_unattr = (
            _share_protection_table_check(coverage_doc)
        )
        if not cov_tbl_ok:
            cov_bad = True
        pos_tot_ok, pos_tot_raw = _parse_exact_nonneg_int_fields(
            coverage_doc,
            (
                "position_shares_total",
                "whole_shares",
                "position_shares",
                "position_qty",
                "open_shares_total",
                "shares_total",
            ),
        )
        nat_tot_ok, nat_tot_raw = _parse_exact_nonneg_int_fields(
            coverage_doc,
            (
                "natively_protected_shares",
                "native_protected_shares",
                "native_covered_shares",
                "native_shares",
            ),
        )
        syn_tot_raw = coverage_doc.get("synthetically_supervised_shares")
        proc_tot_raw = coverage_doc.get("process_only_armed_shares")
        if not pos_tot_ok or not nat_tot_ok:
            cov_bad = True
            cov_native_ok = False
        for share_v in (syn_tot_raw, proc_tot_raw):
            if share_v is not None and (type(share_v) is not int or share_v < 0):
                cov_bad = True
        if isinstance(syn_tot_raw, int) and syn_tot_raw > 0:
            cov_native_ok = False
        if isinstance(proc_tot_raw, int) and proc_tot_raw > 0:
            cov_native_ok = False
        if type(pos_tot_raw) is int and type(nat_tot_raw) is int and nat_tot_raw > pos_tot_raw:
            cov_bad = True
            cov_native_ok = False
        if (
            isinstance(pos_tot_raw, int)
            and not isinstance(pos_tot_raw, bool)
            and pos_tot_raw > 0
            and (
                not isinstance(nat_tot_raw, int)
                or isinstance(nat_tot_raw, bool)
                or nat_tot_raw != pos_tot_raw
            )
        ):
            cov_native_ok = False

    eh_valid, eh_dirty = _entry_hold_flags_dirty(perf_doc.get("entry_hold"))
    entry_hold_pos = perf_doc.get("entry_hold_positions")
    top_unprot_reason = perf_doc.get("unprotected_reason")
    blockers = perf_doc.get("paper_live_deployed_blockers")
    exec_st = str(perf_doc.get("execution_status") or "").strip().upper()
    top_open_pos = perf_doc.get("open_positions")
    has_blockers = (blockers is not None and not isinstance(blockers, list)) or (
        isinstance(blockers, list) and len(blockers) > 0
    )
    bad_exec_status = bool(exec_st) and exec_st in _UNREACHABLE_LANE_STATUSES
    extra_hold_dirty = (
        not eh_valid
        or eh_dirty
        or (isinstance(entry_hold_pos, list) and len(entry_hold_pos) > 0)
        or (isinstance(top_unprot_reason, str) and bool(top_unprot_reason.strip()))
    )

    mandatory_lane_bool_keys = (
        "paper_only",
        "live_execution_enabled",
        "status_present",
        "worker_verified",
    )
    strict_bool_required_keys = (
        *mandatory_lane_bool_keys,
        "all_shares_protected",
        "entry_fault",
        "reconnecting",
        "entitlement_fault",
    )
    # Real live/performance.py emits ready=None and tcp_reachable=None for Alpaca lanes.
    nullable_bool_lane_keys = ("ready", "tcp_reachable", "du_handshake_ok")

    lane_compat = True
    lane_reason: str | None = None
    explicit_non_alpaca_sum = 0
    explicit_alpaca_sum = 0
    has_non_alpaca_explicit = False
    alpaca_explicit_n = 0
    alpaca_cov_n = 0
    alpaca_acct_adv: dict[str, int] = {}
    other_acct_adv: dict[str, int] = {}
    per_lane = perf_doc.get("per_lane")
    if not isinstance(per_lane, Mapping) or len(per_lane) == 0:
        lane_compat = False
        lane_reason = "missing_per_lane_coverage"
    else:
        seen_lane_keys = {str(k) for k in per_lane}
        if any("LIVE" in lk.upper() for lk in seen_lane_keys):
            lane_compat = False
            lane_reason = "live_lane_in_paper_per_lane"
        elif not expected_paper_lanes.issubset(seen_lane_keys):
            lane_compat = False
            lane_reason = "incomplete_paper_lane_roster"
        declared_lane_gens: set[str] = set()
        missing_lane_gen = False
        root_gen_has = "publication_generation_id" in perf_doc
        root_gen_raw = perf_doc.get("publication_generation_id")
        root_gen_ok = isinstance(root_gen_raw, str) and bool(root_gen_raw.strip())
        if root_gen_has and not root_gen_ok:
            lane_compat = False
            lane_reason = lane_reason or "invalid_root_publication_generation"

        for lane_name, lane_obj in per_lane.items():
            if not isinstance(lane_obj, Mapping):
                lane_compat = False
                lane_reason = lane_reason or "invalid_lane_entry"
                continue
            lane_name_u = str(lane_name).upper()
            is_alpaca_lane = lane_name_u in ALPACA_LANE_PROFILES or "ALPACA" in lane_name_u
            bad_bool_key = False
            for mbk in mandatory_lane_bool_keys:
                if mbk not in lane_obj or type(lane_obj.get(mbk)) is not bool:
                    bad_bool_key = True
                    break
            if not bad_bool_key:
                for bk in strict_bool_required_keys:
                    if bk in lane_obj and type(lane_obj.get(bk)) is not bool:
                        bad_bool_key = True
                        break
            if "publication_generation_id" in lane_obj:
                lg_raw = lane_obj.get("publication_generation_id")
                if not isinstance(lg_raw, str) or not lg_raw.strip():
                    lane_compat = False
                    lane_reason = lane_reason or "invalid_lane_publication_generation"
                else:
                    declared_lane_gens.add(lg_raw.strip())
                    if root_gen_ok and lg_raw.strip() != str(root_gen_raw).strip():
                        lane_compat = False
                        lane_reason = lane_reason or "lane_publication_generation_mismatch"
                    elif not root_gen_ok and len(declared_lane_gens) > 1:
                        lane_compat = False
                        lane_reason = lane_reason or "mixed_lane_publication_generations"
            else:
                missing_lane_gen = True
            if not bad_bool_key and not is_alpaca_lane:
                for ibk in ("ready", "tcp_reachable"):
                    if ibk not in lane_obj or type(lane_obj.get(ibk)) is not bool:
                        bad_bool_key = True
                        break
            if not bad_bool_key:
                for nbk in nullable_bool_lane_keys:
                    if nbk in lane_obj:
                        nb_val = lane_obj.get(nbk)
                        if is_alpaca_lane:
                            if nb_val is not None and type(nb_val) is not bool:
                                bad_bool_key = True
                                break
                        elif type(nb_val) is not bool:
                            bad_bool_key = True
                            break
            if bad_bool_key:
                lane_compat = False
                lane_reason = lane_reason or "incomplete_or_invalid_lane_fields"
            if (
                not is_alpaca_lane
                and isinstance(lane_obj.get("enforceable_managed_covered_shares"), int)
                and lane_obj.get("enforceable_managed_covered_shares", 0) > 0
            ):
                cov_native_ok = False

            # Per-lane scoped sibling-coverage flag (no cross-iteration taint).
            lane_uses_cov = False
            if "unprotected_shares_count" in lane_obj:
                lu = lane_obj.get("unprotected_shares_count")
                if type(lu) is int and lu >= 0:
                    if is_alpaca_lane:
                        alpaca_explicit_n += 1
                        explicit_alpaca_sum += lu
                        alpaca_acct_adv[lane_name_u] = max(alpaca_acct_adv.get(lane_name_u, 0), lu)
                    else:
                        has_non_alpaca_explicit = True
                        explicit_non_alpaca_sum += lu
                        other_acct_adv[lane_name_u] = max(other_acct_adv.get(lane_name_u, 0), lu)
                else:
                    lane_compat = False
                    lane_reason = lane_reason or "invalid_lane_unprotected_count"
            else:
                if (
                    is_alpaca_lane
                    and lane_obj.get("paper_only", True) is True
                    and cov_val is not None
                    and not cov_bad
                    and cov_prot_ok
                ):
                    lane_uses_cov = True
                    alpaca_cov_n += 1
                else:
                    lane_compat = False
                    lane_reason = lane_reason or "missing_lane_unprotected_count"

            if (
                lane_obj.get("status_present") is False
                or lane_obj.get("worker_verified") is False
                or lane_obj.get("ready") is False
                or lane_obj.get("tcp_reachable") is False
                or lane_obj.get("du_handshake_ok") is False
                or lane_obj.get("entry_fault") is True
                or lane_obj.get("reconnecting") is True
                or lane_obj.get("entitlement_fault") is True
            ):
                lane_compat = False
                lane_reason = lane_reason or "incomplete_lane_worker_status"
            if (
                "status" in lane_obj
                and str(lane_obj.get("status") or "").strip().upper() in _UNREACHABLE_LANE_STATUSES
            ):
                lane_compat = False
                lane_reason = lane_reason or "unreachable_lane_status"
            if ("paper_only" in lane_obj and lane_obj.get("paper_only") is not True) or (
                "live_execution_enabled" in lane_obj
                and lane_obj.get("live_execution_enabled") is not False
            ):
                lane_compat = False
                lane_reason = lane_reason or "unsafe_lane_flags"
            if "all_shares_protected" in lane_obj:
                lu_chk = lane_obj.get("unprotected_shares_count")
                lu_int = lu_chk if type(lu_chk) is int and lu_chk >= 0 else None
                if not _prot_flag_consistent(lane_obj, lu_int):
                    lane_compat = False
                    lane_reason = lane_reason or (
                        "lane_protection_contradiction"
                        if lane_obj.get("all_shares_protected") is True
                        else "lane_not_all_protected"
                    )
            elif (
                lane_obj.get("open_positions") is not None
                and not (
                    isinstance(lane_obj.get("open_positions"), list)
                    and len(lane_obj["open_positions"]) == 0
                )
                and not lane_uses_cov
            ):
                lane_compat = False
                lane_reason = lane_reason or "open_positions_unverified"
            if not is_alpaca_lane:
                has_op_key = "open_positions" in lane_obj
                op_list = lane_obj.get("open_positions")
                if has_op_key and op_list is not None and not isinstance(op_list, list):
                    cov_native_ok = False
                    lane_compat = False
                    lane_reason = lane_reason or "invalid_ibkr_open_positions_type"
                op_cnt_raw = lane_obj.get("open_positions_count")
                if op_cnt_raw is not None and (type(op_cnt_raw) is not int or op_cnt_raw < 0):
                    lane_compat = False
                    lane_reason = lane_reason or "invalid_ibkr_open_positions_count"
                elif (
                    isinstance(op_cnt_raw, int)
                    and isinstance(op_list, list)
                    and len(op_list) != op_cnt_raw
                ) or (
                    isinstance(op_cnt_raw, int) and op_cnt_raw > 0 and not isinstance(op_list, list)
                ):
                    lane_compat = False
                    lane_reason = lane_reason or "ibkr_open_positions_count_mismatch"
                ibkr_nat_ok, ibkr_nat = _parse_exact_nonneg_int_fields(
                    lane_obj,
                    (
                        "native_covered_shares",
                        "natively_protected_shares",
                        "native_protected_shares",
                        "native_shares",
                    ),
                )
                ibkr_tot_ok, ibkr_open_tot = _parse_exact_nonneg_int_fields(
                    lane_obj,
                    (
                        "open_shares_total",
                        "position_shares_total",
                        "shares_total",
                        "whole_shares",
                        "position_qty",
                    ),
                )
                if not ibkr_nat_ok or not ibkr_tot_ok:
                    cov_native_ok = False
                    lane_compat = False
                    lane_reason = lane_reason or "invalid_ibkr_share_totals"
                if (not isinstance(op_list, list) or len(op_list) == 0) and (
                    (ibkr_open_tot is not None and ibkr_open_tot > 0)
                    or (ibkr_nat is not None and ibkr_nat > 0 and ibkr_open_tot == 0)
                ):
                    cov_native_ok = False
                    lane_compat = False
                    lane_reason = lane_reason or "ibkr_open_position_missing_native_stop"
                if isinstance(op_list, list) and len(op_list) > 0:
                    dict_ops = [op for op in op_list if isinstance(op, Mapping)]
                    if dict_ops and len(dict_ops) == len(op_list):
                        sum_op_q = 0
                        sum_op_nat = 0
                        all_have_q = True
                        for op in dict_ops:
                            op_q_ok, op_q = _parse_exact_nonneg_int_fields(
                                op, ("whole_shares", "shares", "qty", "position_qty")
                            )
                            op_n_ok, op_nat_raw = _parse_exact_nonneg_int_fields(
                                op,
                                (
                                    "native_stop_qty",
                                    "natively_protected_shares",
                                    "native_protected_shares",
                                    "native_shares",
                                ),
                            )
                            if not op_q_ok or not op_n_ok:
                                cov_native_ok = False
                                lane_compat = False
                                lane_reason = (
                                    lane_reason or "ibkr_open_position_missing_native_stop"
                                )
                                continue
                            if op_q is None:
                                all_have_q = False
                            else:
                                sum_op_q += op_q
                            if op_nat_raw is not None:
                                sum_op_nat += op_nat_raw
                            if (
                                op.get("has_native_stop") is False
                                or op_nat_raw is None
                                or op_nat_raw <= 0
                                or (op_q is not None and op_nat_raw != op_q)
                            ):
                                cov_native_ok = False
                                lane_compat = False
                                lane_reason = (
                                    lane_reason or "ibkr_open_position_missing_native_stop"
                                )
                        if (
                            ibkr_open_tot is not None and all_have_q and sum_op_q != ibkr_open_tot
                        ) or (ibkr_nat is not None and ibkr_nat != sum_op_nat):
                            cov_native_ok = False
                            lane_compat = False
                            lane_reason = lane_reason or "ibkr_open_position_missing_native_stop"
                    elif dict_ops or (
                        type(ibkr_nat) is not int
                        or ibkr_nat <= 0
                        or (type(ibkr_open_tot) is int and ibkr_nat < ibkr_open_tot)
                    ):
                        cov_native_ok = False
                        lane_compat = False
                        lane_reason = lane_reason or "ibkr_open_position_missing_native_stop"
                    if isinstance(ibkr_open_tot, int) and (
                        ibkr_nat is None or ibkr_nat < ibkr_open_tot
                    ):
                        cov_native_ok = False
                        lane_compat = False
                        lane_reason = lane_reason or "ibkr_open_position_missing_native_stop"
            leh_ok, leh_dirty = _entry_hold_flags_dirty(lane_obj.get("entry_hold"))
            if not leh_ok or leh_dirty:
                lane_compat = False
                lane_reason = lane_reason or "lane_entry_hold_active"
        if (root_gen_ok or declared_lane_gens) and missing_lane_gen:
            lane_compat = False
            lane_reason = lane_reason or "incomplete_lane_publication_generation"

    # Reconcile Alpaca explicit counts + sibling lossless_coverage_manifest without double-counting.
    alpaca_part: int | None = None
    if alpaca_cov_n > 0:
        if cov_val is not None and not cov_bad and cov_prot_ok:
            if explicit_alpaca_sum > cov_val:
                cov_bad = True
                lane_reason = lane_reason or "alpaca_lane_exceeds_sibling_coverage"
            alpaca_part = max(explicit_alpaca_sum, cov_val)
    elif alpaca_explicit_n > 0:
        alpaca_part = explicit_alpaca_sum
        if cov_val is not None and cov_val != explicit_alpaca_sum:
            cov_bad = True
            lane_reason = lane_reason or "alpaca_explicit_vs_sibling_coverage_conflict"

    paper_lane_total: int | None = None
    if has_non_alpaca_explicit and alpaca_part is not None:
        paper_lane_total = explicit_non_alpaca_sum + alpaca_part
    elif has_non_alpaca_explicit or alpaca_part is not None:
        paper_lane_total = explicit_non_alpaca_sum + (alpaca_part or 0)

    agg_paper_vals = [v for v in (root_val, sum_val) if v is not None]
    if llp_map is not None and not llp_is_live_lane and llp_val is not None:
        agg_paper_vals.append(llp_val)
    top_conflict = len(set(agg_paper_vals)) > 1
    if (
        lane_compat
        and paper_lane_total is not None
        and agg_paper_vals
        and any(av != paper_lane_total for av in agg_paper_vals)
    ):
        lane_compat = False
        lane_reason = lane_reason or "lane_vs_summary_unprotected_mismatch"

    live_lane_adverse = (llp_val is not None and llp_val > 0) or (
        llp_map is not None and llp_map.get("all_shares_protected") is False
    )

    if isinstance(top_open_pos, list) and len(top_open_pos) > 0 and paper_lane_total is None:
        lane_compat = False
        lane_reason = lane_reason or "top_open_positions_unverified"

    perf_tbl_ok, perf_tbl_unprot, perf_tbl_reason, perf_tbl_by_acct, perf_tbl_unattr = (
        _share_protection_table_check(perf_doc)
    )
    alp_accts = set(alpaca_acct_adv)
    oth_accts = set(other_acct_adv)
    for _tbl_map in (perf_tbl_by_acct, cov_tbl_by_acct):
        for _ak in _tbl_map:
            if _ak in ALPACA_LANE_PROFILES or "ALPACA" in _ak:
                alp_accts.add(_ak)
            else:
                oth_accts.add(_ak)
    alpaca_reconciled_by_acct = sum(
        max(
            alpaca_acct_adv.get(a, 0),
            perf_tbl_by_acct.get(a, 0),
            cov_tbl_by_acct.get(a, 0),
        )
        for a in alp_accts
    )
    other_reconciled_by_acct = sum(
        max(
            other_acct_adv.get(a, 0),
            perf_tbl_by_acct.get(a, 0),
            cov_tbl_by_acct.get(a, 0),
        )
        for a in oth_accts
    )
    alpaca_adv_cands = [
        x
        for x in (
            alpaca_reconciled_by_acct + cov_tbl_unattr,
            explicit_alpaca_sum,
            cov_val,
            cov_tbl_unprot,
        )
        if x is not None and x > 0
    ]
    alpaca_adv_sum = max(alpaca_adv_cands) if alpaca_adv_cands else 0
    ibkr_adv_sum = max(other_reconciled_by_acct, explicit_non_alpaca_sum)
    combined_broker_adv = alpaca_adv_sum + ibkr_adv_sum + perf_tbl_unattr
    adverse_totals = [
        x
        for x in (
            paper_lane_total,
            combined_broker_adv,
            explicit_non_alpaca_sum + explicit_alpaca_sum,
            root_val,
            sum_val,
            llp_val if not llp_is_live_lane else None,
            cov_val,
            cov_tbl_unprot,
            perf_tbl_unprot,
        )
        if x is not None and x > 0
    ]
    adverse_count = max(adverse_totals) if adverse_totals else None

    effective_total = paper_lane_total
    no_cov_adverse = cov_val is None or cov_val == 0
    semantic_ok = (
        top_compat
        and llp_compat
        and not root_bad
        and not llp_bad
        and not sum_bad
        and not cov_bad
        and perf_tbl_ok
        and cov_native_ok
        and not cov_hold_dirty
        and not cov_frac_bad
        and not top_conflict
        and root_prot_ok
        and llp_prot_ok
        and sum_prot_ok
        and cov_prot_ok
        and no_cov_adverse
        and not live_lane_adverse
        and not has_blockers
        and not bad_exec_status
        and not extra_hold_dirty
        and lane_compat
        and (effective_total is not None)
    )
    reason: str | None = None
    if not top_compat or not llp_compat:
        reason = "incompatible_perf_safety_flags"
    elif has_blockers or bad_exec_status:
        reason = "paper_live_deployed_blockers_or_status"
    elif not cov_native_ok:
        reason = "synthetic_only_or_missing_native_stop_coverage"
    elif not perf_tbl_ok:
        reason = perf_tbl_reason or "share_protection_table_violation"
    elif extra_hold_dirty or cov_hold_dirty or cov_frac_bad:
        reason = "entry_hold_or_unprotected_reason_active"
    elif root_bad or llp_bad or sum_bad or cov_bad or top_conflict:
        reason = lane_reason or "conflicting_unprotected_counts"
    elif (
        not root_prot_ok
        or not llp_prot_ok
        or not sum_prot_ok
        or not cov_prot_ok
        or not no_cov_adverse
        or live_lane_adverse
    ):
        reason = "all_shares_protected_false"
    elif lane_reason:
        reason = lane_reason
    elif effective_total is None:
        reason = "missing_unprotected_shares_count"
    return semantic_ok, effective_total if semantic_ok else None, adverse_count, reason


def build_cockpit_snapshot(
    data_root: Path | None = None,
    *,
    repo_root: Path | None = None,
    now_utc: datetime | None = None,
) -> CockpitSnapshot:
    """Load all local/manifest/DuckDB data fail-closed into a read-only ``CockpitSnapshot``."""
    risk_sha = verify_risk_kernel_sha256()
    effective_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    ts_utc = effective_now.isoformat()
    degraded: list[str] = []

    if data_root is None:
        env_root = os.environ.get("TIER0_DATA_ROOT", "").strip()
        resolved_data = Path(env_root) if env_root else None
    else:
        resolved_data = Path(data_root)

    manifests_dir = (
        resolved_data / "manifests"
        if resolved_data is not None and (resolved_data / "manifests").is_dir()
        else resolved_data
    )

    movers_doc: dict[str, Any] | None = None
    finos_tv_doc: dict[str, Any] | None = None
    perf_doc: dict[str, Any] | None = None
    coverage_doc: dict[str, Any] | None = None
    perf_path_found: Path | None = None
    perf_raw_bytes: bytes | None = None
    post_alert_doc: dict[str, Any] | None = None
    optuna_doc: dict[str, Any] | None = None
    tv_db_stats: dict[str, Any] = {
        "present": False,
        "staged_presets_total": None,
        "distinct_symbols": None,
        "semi_auto_confirmed_true": None,
        "error": "missing:tv_half_auto_audit.duckdb",
    }
    sim_db_stats: dict[str, Any] = {
        "present": False,
        "cpcv_folds": 0,
        "six_gate_verdicts": 0,
        "error": None,
    }
    live_shadow_stats: dict[str, Any] | None = None

    if manifests_dir is None or not manifests_dir.is_dir():
        data_root_status = "DEGRADED_NO_DATA_ROOT"
        degraded.append(
            "No manifest directory configured or found; set TIER0_DATA_ROOT to a local "
            "read-only manifests folder to populate live movers and post-alert tables."
        )
    else:
        data_root_status = "CONNECTED_READ_ONLY"
        movers_path = _discover_first_existing(
            [manifests_dir / "live_whole_market_movers_manifest.json"]
        )
        if movers_path is not None:
            movers_doc, err = _safe_load_json(movers_path)
            if err:
                degraded.append(err)
        else:
            degraded.append("missing:live_whole_market_movers_manifest.json")

        finos_path = _discover_first_existing(
            [
                manifests_dir / "tv_sota_pack" / "finos_tv_cockpit.json",
                manifests_dir / "finos_tv_cockpit.json",
            ]
        )
        if finos_path is not None:
            finos_tv_doc, err = _safe_load_json(finos_path)
            if err:
                degraded.append(err)

        # Pin manifests_dir ONCE across sibling coverage & perf reads (zero cross-file TOCTOU).
        cov_sc_bytes: bytes | None = None
        cov_sc_err = False
        perf_sc_bytes: bytes | None = None
        perf_sc_err: str | None = None
        try:
            shared_dir_fd = _open_pinned_dir_fd(manifests_dir)
        except (OSError, ValueError):
            shared_dir_fd = -1
        if shared_dir_fd >= 0:
            try:
                cov_name = "lossless_coverage_manifest.json"
                try:
                    cov_raw_b = _read_regular_bytes_from_dir_fd(shared_dir_fd, cov_name)
                    loaded_cov_raw = _strict_loads_json(cov_raw_b.decode("utf-8"))
                    if not isinstance(loaded_cov_raw, dict):
                        degraded.append(f"invalid_root:{cov_name}")
                        coverage_doc = {"_invalid_coverage_envelope": True}
                    else:
                        try:
                            cov_sc_bytes = _read_regular_bytes_from_dir_fd(
                                shared_dir_fd, f"{cov_name}.sha256", max_bytes=4096
                            )
                        except FileNotFoundError:
                            cov_sc_bytes = None
                        except (OSError, ValueError):
                            cov_sc_err = True
                        cov_sidecar_ok = not cov_sc_err
                        if cov_sc_bytes is not None:
                            try:
                                sc_txt = cov_sc_bytes.decode("utf-8").strip()
                                m_cov_w = _SHA256_WITNESS_RE.fullmatch(sc_txt)
                                if (
                                    not m_cov_w
                                    or m_cov_w.group(2) != cov_name
                                    or not hmac.compare_digest(
                                        m_cov_w.group(1), hashlib.sha256(cov_raw_b).hexdigest()
                                    )
                                ):
                                    cov_sidecar_ok = False
                            except UnicodeDecodeError:
                                cov_sidecar_ok = False
                        cov_ts_raw = loaded_cov_raw.get("generated_at_utc")
                        cov_parsed = _parse_aware_utc_ns(cov_ts_raw)
                        now_eff_ns = _dt_to_ns(effective_now)
                        if not cov_sidecar_ok:
                            degraded.append("lossless_coverage_sidecar_mismatch")
                            coverage_doc = {**loaded_cov_raw, "_invalid_coverage_envelope": True}
                        elif (
                            cov_parsed is not None
                            and 0 <= (now_eff_ns - cov_parsed[1]) <= 5_000_000_000
                        ):
                            coverage_doc = loaded_cov_raw
                        else:
                            degraded.append("stale_or_invalid_lossless_coverage")
                            coverage_doc = {**loaded_cov_raw, "_invalid_coverage_envelope": True}
                except FileNotFoundError:
                    pass
                except (
                    OSError,
                    UnicodeDecodeError,
                    ValueError,
                    RecursionError,
                    OverflowError,
                ) as exc:
                    degraded.append(f"corrupt:{cov_name}:{type(exc).__name__}")
                    coverage_doc = {"_invalid_coverage_envelope": True}

                perf_name = "paper_farm_live_performance_manifest.json"
                perf_cand = manifests_dir / perf_name
                try:
                    perf_raw_bytes = _read_regular_bytes_from_dir_fd(shared_dir_fd, perf_name)
                    parsed_perf = _strict_loads_json(perf_raw_bytes.decode("utf-8"))
                    if isinstance(parsed_perf, dict):
                        perf_doc = parsed_perf
                        perf_path_found = perf_cand
                    else:
                        degraded.append(f"invalid_root:{perf_name}")
                    try:
                        perf_sc_bytes = _read_regular_bytes_from_dir_fd(
                            shared_dir_fd, f"{perf_name}.sha256", max_bytes=4096
                        )
                    except FileNotFoundError:
                        perf_sc_err = "missing_perf_witness"
                    except (OSError, ValueError):
                        perf_sc_err = "symlink_or_unreadable_perf_witness"
                except FileNotFoundError:
                    degraded.append(f"missing:{perf_name}")
                except (
                    OSError,
                    UnicodeDecodeError,
                    ValueError,
                    RecursionError,
                    OverflowError,
                ) as exc:
                    degraded.append(f"corrupt:{perf_name}:{type(exc).__name__}")
            finally:
                os.close(shared_dir_fd)

        post_alert_path = _discover_first_existing(
            [
                manifests_dir / "w33_power_hour_alert_after_manifest.json",
                manifests_dir / "w30_live_alert_after_performance_manifest.json",
                manifests_dir / "alert_after_performance_manifest.json",
            ]
        )
        if post_alert_path is not None:
            post_alert_doc, err = _safe_load_json(post_alert_path)
            if err:
                degraded.append(err)
        else:
            degraded.append("missing:post_alert_performance_manifest")

        optuna_path = _discover_first_existing(
            [
                manifests_dir / "w28_optuna_e2e_summary.json",
                manifests_dir / "optuna_e2e_summary.json",
            ]
        )
        if optuna_path is not None:
            optuna_doc, err = _safe_load_json(optuna_path)
            if err:
                degraded.append(err)

        tv_db_path = _discover_first_existing(
            [
                manifests_dir / "tv_sota_pack" / "tv_half_auto_audit.duckdb",
                manifests_dir / "tv_half_auto_audit.duckdb",
            ]
        )
        if tv_db_path is not None:
            tv_db_stats = _read_tv_audit_duckdb_stats(tv_db_path)
            if tv_db_stats.get("error"):
                degraded.append(f"tv_audit_db:{tv_db_stats['error']}")
        else:
            degraded.append("missing:tv_half_auto_audit.duckdb")

        sim_db_path = _discover_first_existing(
            [
                manifests_dir / "paper_farm_ui" / "sim_prewall_audit.duckdb",
                manifests_dir / "sim_prewall_audit.duckdb",
            ]
        )
        if sim_db_path is not None:
            sim_db_stats = _read_sim_prewall_duckdb_stats(sim_db_path)

        shadow_json_path = _discover_first_existing(
            [
                manifests_dir / "w39_midpoint_passive_shadow_manifest.json",
                manifests_dir / "w39_midpoint_passive_shadow_summary.json",
            ]
        )
        if shadow_json_path is not None:
            shadow_doc, err = _safe_load_json(shadow_json_path)
            if err:
                degraded.append(err)
            elif shadow_doc is not None:
                parsed_shadow = _parse_midpoint_shadow_json(shadow_doc, shadow_json_path.name)
                if parsed_shadow is not None:
                    live_shadow_stats = parsed_shadow
                else:
                    degraded.append(f"invalid_schema:{shadow_json_path.name}")
        else:
            shadow_db_path = _discover_first_existing(
                [manifests_dir / "w39_midpoint_passive_shadow.duckdb"]
            )
            if shadow_db_path is not None:
                parsed_db, db_err = _read_midpoint_shadow_duckdb(shadow_db_path)
                if db_err:
                    degraded.append(db_err)
                elif parsed_db is not None:
                    live_shadow_stats = parsed_db

    if (
        manifests_dir is not None
        and manifests_dir.is_dir()
        and perf_sc_err is not None
        and perf_doc is not None
    ):
        perf_integrity_ok, perf_integrity_err = False, perf_sc_err
    elif (
        manifests_dir is not None
        and manifests_dir.is_dir()
        and perf_sc_bytes is not None
        and perf_path_found is not None
        and perf_raw_bytes is not None
        and isinstance(perf_doc, Mapping)
    ):
        try:
            w_text = perf_sc_bytes.decode("utf-8").strip()
            m_w = _SHA256_WITNESS_RE.fullmatch(w_text)
            file_sha = hashlib.sha256(perf_raw_bytes).hexdigest()
            if not m_w or m_w.group(2) != perf_path_found.name:
                perf_integrity_ok, perf_integrity_err = False, "malformed_perf_witness"
            elif not hmac.compare_digest(m_w.group(1), file_sha):
                perf_integrity_ok, perf_integrity_err = False, "perf_witness_sha256_mismatch"
            else:
                perf_integrity_ok, perf_integrity_err = _validate_perf_manifest_integrity(
                    perf_doc,
                    perf_path=None,
                    perf_raw_bytes=perf_raw_bytes,
                    now_utc=effective_now,
                )
        except UnicodeDecodeError:
            perf_integrity_ok, perf_integrity_err = False, "corrupt_perf_witness"
    else:
        perf_integrity_ok, perf_integrity_err = _validate_perf_manifest_integrity(
            perf_doc,
            perf_path=perf_path_found,
            perf_raw_bytes=perf_raw_bytes,
            now_utc=effective_now,
        )
    perf_semantic_ok, verified_unprot, adverse_unprot, perf_semantic_err = _assess_perf_protection(
        perf_doc, coverage_doc=coverage_doc
    )
    perf_trusted = perf_integrity_ok and perf_semantic_ok

    ranker_df = build_early_mover_ranker_df(movers_doc, finos_tv_doc)
    track_progress, post_alert_records_df = build_post_alert_progress(
        post_alert_doc, now_utc=effective_now
    )
    if (
        post_alert_doc is not None
        and not _verify_post_alert_manifest_provenance(post_alert_doc, _dt_to_ns(effective_now))[0]
    ):
        degraded.append("post_alert_manifest_unverified")
    optuna_cpcv_df = build_optuna_cpcv_df(optuna_doc, sim_db_stats, now_utc=effective_now)
    lossless_tier_df = build_lossless_tier_df(
        ranker_df,
        perf_doc if (perf_trusted and verified_unprot == 0 and not adverse_unprot) else None,
    )

    effective_repo = repo_root if repo_root is not None else Path(__file__).resolve().parents[3]
    shared_admitted_libs: frozenset[str] = frozenset()
    try:
        shared_admitted_libs = _load_admitted_tv_libraries_strict(effective_repo)
    except (OSError, ValueError, RecursionError, _tv_layout.UpstreamMapAdmissionError):
        shared_admitted_libs = frozenset()
    pine_companion = load_pine_companion_summary(
        effective_repo,
        _admitted_libs_override=shared_admitted_libs,
    )
    tv_catalog_df, ta14_diff_df = build_tv_upstream_catalog_dfs(
        effective_repo,
        _admitted_libs_override=shared_admitted_libs,
        companion_verified=pine_companion.passes_v2_contract,
    )
    midpoint_shadow = build_midpoint_shadow_status(live_shadow_stats)
    midpoint_shadow_df, retirement_board_df = build_midpoint_shadow_and_upstream_dfs(
        midpoint_shadow,
        pine_companion=pine_companion,
    )

    if adverse_unprot is not None and adverse_unprot > 0:
        unprotected: int | None = adverse_unprot
        all_protected = False
        protection_verified = perf_trusted
        if not protection_verified:
            if perf_integrity_err:
                degraded.append(f"unverified_protection:{perf_integrity_err}")
            elif perf_semantic_err:
                degraded.append(f"unverified_protection:{perf_semantic_err}")
        degraded.append(f"adverse_unprotected_shares_reported:{adverse_unprot}")
    elif perf_trusted and verified_unprot == 0:
        unprotected = 0
        protection_verified = True
        all_protected = True
    else:
        unprotected = None
        protection_verified = False
        all_protected = False
        if perf_doc is not None:
            if perf_integrity_err:
                degraded.append(f"unverified_protection:{perf_integrity_err}")
            elif perf_semantic_err:
                degraded.append(f"unverified_protection:{perf_semantic_err}")

    tv_present = bool(tv_db_stats.get("present"))
    raw_staged_total = tv_db_stats.get("staged_presets_total")
    raw_semi_true = tv_db_stats.get("semi_auto_confirmed_true")
    raw_semi_null = tv_db_stats.get("semi_auto_confirmed_null")
    if tv_present and type(raw_semi_true) is int and raw_semi_true > 0:
        degraded.append("observed_db_semi_auto_confirmed_true")
    if tv_present and type(raw_semi_null) is int and raw_semi_null > 0:
        degraded.append("observed_db_semi_auto_confirmed_null")
    perf_gen_dt = (
        _parse_aware_utc(perf_doc.get("generated_at_utc"))
        if isinstance(perf_doc, Mapping)
        else None
    )
    cov_gen_dt = (
        _parse_aware_utc(coverage_doc.get("generated_at_utc"))
        if isinstance(coverage_doc, Mapping)
        and coverage_doc.get("_invalid_coverage_envelope") is not True
        else None
    )
    perf_gen_iso = perf_gen_dt.isoformat() if perf_gen_dt is not None else None
    prot_expiries: list[datetime] = []
    if protection_verified and perf_gen_dt is not None:
        prot_expiries.append(perf_gen_dt + timedelta(seconds=900))
    if protection_verified and cov_gen_dt is not None:
        prot_expiries.append(cov_gen_dt + timedelta(seconds=5))
    min_exp_dt = min(prot_expiries) if prot_expiries else None
    prot_expires_iso = min_exp_dt.isoformat() if min_exp_dt is not None else None
    prot_ttl_secs = 5 if cov_gen_dt is not None else 900
    safety = SafetyTelemetry(
        risk_kernel_sha256=risk_sha,
        protection_verified=protection_verified,
        unprotected_shares_count=unprotected,
        all_shares_protected=all_protected,
        tv_audit_db_present=tv_present,
        staged_presets_total=(
            raw_staged_total if tv_present and type(raw_staged_total) is int else None
        ),
        staged_semi_auto_confirmed_true=(
            raw_semi_true if tv_present and type(raw_semi_true) is int else None
        ),
        staged_semi_auto_confirmed_null=(
            raw_semi_null if tv_present and type(raw_semi_null) is int else None
        ),
        data_root_status=data_root_status,
        degraded_notices=tuple(degraded),
        loaded_at_utc=ts_utc,
        perf_generated_at_utc=perf_gen_iso,
        protection_expires_at_utc=prot_expires_iso,
        protection_freshness_ttl_secs=prot_ttl_secs,
    )

    return CockpitSnapshot(
        safety=safety,
        ranker_df=ranker_df,
        track_progress=tuple(track_progress),
        post_alert_records_df=post_alert_records_df,
        optuna_cpcv_df=optuna_cpcv_df,
        lossless_tier_df=lossless_tier_df,
        tv_upstream_catalog_df=tv_catalog_df,
        ta14_upgrade_diff_df=ta14_diff_df,
        midpoint_shadow=midpoint_shadow,
        midpoint_shadow_df=midpoint_shadow_df,
        upstream_retirement_scoreboard_df=retirement_board_df,
        pine_companion=pine_companion,
    )
